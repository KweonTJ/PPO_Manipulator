"""Verify paired MuJoCo runs, reduce episode and optimizer logs, and draw the experimental figures."""

import argparse
import csv
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/omx_parameter_mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#234D70", "#CF6235", "#087E70", "#8061A2"]
INK, MUTED = "#152F40", "#536B78"
TERMS = {
    "stale_rgb_target": "접근 중 RGB 관측 만료",
    "phase_timeout": "단계 시간 초과",
    "arm_collision": "팔 충돌",
    "object_dropped": "물체 낙하",
    "unsafe_rgb_replan": "RGB 재계획 경로 거부",
    "rotation_height_drift": "회전 중 높이 이탈",
    "non_target_displaced": "비선택 물체 이동",
    "wrong_object_contact": "다른 물체와 접촉",
    "episode_timeout": "에피소드 시간 초과",
    "success": "성공",
}


def read_json(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_csv(path, monitor=False):
    with path.open(newline="") as file:
        if monitor:
            assert file.readline().startswith("#")
        return list(csv.DictReader(file))


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    measured = [value for value in values if value is not None]
    return float(np.mean(measured)) if measured else None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_result(group, reference, boot):
    change = np.array(
        [
            [int(a["success"]) - int(b["success"]) for a, b in zip(gr, ref, strict=True)]
            for gr, ref in zip(group, reference, strict=True)
        ]
    )
    reward = np.array(
        [
            [
                float(a["episode_return"]) - float(b["episode_return"])
                for a, b in zip(gr, ref, strict=True)
            ]
            for gr, ref in zip(group, reference, strict=True)
        ]
    )
    delta_times = [
        float(a["seconds"]) - float(b["seconds"])
        for gr, ref in zip(group, reference, strict=True)
        for a, b in zip(gr, ref, strict=True)
        if a["success"] == b["success"] == "1"
    ]

    def interval(arr):
        per_layout = arr.mean(axis=0)
        return np.quantile(per_layout[boot].mean(axis=1), [0.025, 0.975]).tolist()

    return dict(
        delta_success_pp=float(change.mean() * 100),
        success_pp_ci95=interval(change * 100),
        delta_return=float(reward.mean()),
        return_ci95=interval(reward),
        gained=int((change == 1).sum()),
        lost=int((change == -1).sum()),
        unchanged=int((change == 0).sum()),
        pairwise_both_success_n=len(delta_times),
        pairwise_both_success_delta_s=mean(delta_times),
        pairwise_faster=sum(t < -0.001 for t in delta_times),
        pairwise_slower=sum(t > 0.001 for t in delta_times),
        pairwise_tied=sum(abs(t) <= 0.001 for t in delta_times),
    )


def numeric_series(log, field):
    return [float(row[field]) if row.get(field) not in (None, "") else np.nan for row in log]


def build(run, scale_run):
    plan = read_json(run / "plan.json")
    meta = read_json(run / "run.json")
    assert meta["status"] == "completed" and digest(ROOT / plan["parent"]) == plan["parent_sha256"]
    conditions, seeds, layouts = (
        list(plan["conditions"]),
        plan["training_seeds"],
        plan["evaluation_seeds"],
    )
    assert (
        conditions[0] == "base" and len(layouts) == len(set(layouts)) and len(seeds) == len(set(seeds))
    )
    group, all_rows, model_rows, training_logs, training_layouts = {}, [], [], {}, {}
    training_rows = []
    initial_policy_hashes, final_policy_hashes, hashes = set(), set(), {s: set() for s in layouts}
    for cond in conditions:
        group[cond] = []
        training_logs[cond] = []
        for seed in seeds:
            directory = run / cond / str(seed)
            train = read_json(directory / "training.json")
            assert read_json(directory / "status.json")["stage"] == "completed"
            assert (
                train["steps"] == plan["timesteps_per_model"]
                and train["parent_sha256"] == plan["parent_sha256"]
            )
            assert train["effective_ppo"] == plan["common_ppo"] | plan["conditions"][cond]["override"]
            assert train["policy_zip_sha256"] == digest(directory / "policy.zip")
            initial_policy_hashes.add(train["initial_weights_sha256"])
            final_policy_hashes.add(train["weights_sha256"])
            train_layout = read_json(directory / "initial_training_layouts.json")
            if seed in training_layouts:
                assert train_layout == training_layouts[seed]
            training_layouts[seed] = train_layout
            runs = read_csv(directory / "evaluation.csv")
            assert [int(r["eval_seed"]) for r in runs] == layouts
            for row in runs:
                assert int(row["training_seed"]) == seed and row["condition"] == cond
                assert row["success"] in ("0", "1") and (row["success"] == "1") == (
                    row["failure_reason"] == ""
                )
                assert int(row["grasped"]) >= int(row["placed"]) >= int(row["success"])
                assert abs(float(row["seconds"]) - int(row["steps"]) * 0.02) < 1e-7
                assert np.isfinite(
                    [
                        float(row[k])
                        for k in ("seconds", "episode_return", "action_rms", "clip_fraction")
                    ]
                ).all()
                hashes[int(row["eval_seed"])].add(row["initial_condition_sha256"])
            group[cond].append(runs)
            all_rows.extend(runs)
            progress = read_csv(directory / "metrics/progress.csv")
            steps = [int(float(r["time/total_timesteps"])) for r in progress]
            rollout_size = train["n_envs"] * train["effective_ppo"]["n_steps"]
            assert steps == list(range(rollout_size, plan["timesteps_per_model"] + 1, rollout_size))
            monitor = [
                r
                for p in sorted(directory.glob("env_*.monitor.csv"))
                for r in read_csv(p, monitor=True)
            ]
            n_success = sum(r["is_success"] in ("True", "1", "1.0") for r in monitor)
            final = train.get("last_update_metrics")
            if final is None:
                # SB3 saves the policy after the final update, but dumps its logger before it.
                # For runs without a final logger snapshot, only recover directly stored metrics.
                import torch
                with ZipFile(directory / "policy.zip") as archive, archive.open("policy.pth") as stream:
                    final_std = float(torch.load(stream, map_location="cpu", weights_only=True)["log_std"].exp().mean())
                final = {"train/n_updates": train["optimizer_updates_at_end"], "train/std": final_std}
            update_keys = [k for k in progress[-1] if k.startswith("train/")]
            updates = float(final["train/n_updates"]) - train["optimizer_updates_at_start"]
            assert updates == len(steps) * train["effective_ppo"]["n_epochs"]
            # SB3 dumps its CSV immediately before training on the current rollout.
            # Use the next row for that update and the saved logger state for the last one.
            aligned = []
            for row, update in zip(progress, [*progress[1:], final], strict=True):
                item = {
                    "condition": cond,
                    "training_seed": seed,
                    "time/total_timesteps": int(row["time/total_timesteps"]),
                }
                item.update((k, v) for k, v in row.items() if k.startswith("rollout/"))
                item.update((k, float(update[k]) if update.get(k) is not None else None) for k in update_keys)
                aligned.append(item)
            training_logs[cond].append(aligned)
            training_rows.extend(aligned)

            def update_avg(field):
                vals = [float(r[field]) for r in progress if r.get(field)]
                if field in final:
                    vals.append(float(final[field]))
                assert len(vals) == len(steps) - (field not in final)
                return mean(vals)

            totals = Counter(r["failure_reason"] or "success" for r in runs)
            model_rows.append(
                dict(
                    condition=cond,
                    training_seed=seed,
                    model=str((directory / "policy.zip").relative_to(ROOT)),
                    model_sha256=train["policy_zip_sha256"],
                    training_steps=steps[-1],
                    training_episodes=len(monitor),
                    training_successes=n_success,
                    training_success_rate=n_success / len(monitor),
                    evaluation_episodes=len(runs),
                    successes=totals["success"],
                    success_pct=100 * totals["success"] / len(runs),
                    mean_return=mean([float(r["episode_return"]) for r in runs]),
                    mean_abs_action=mean([float(r["mean_abs_action"]) for r in runs]),
                    policy_approx_kl=update_avg("train/approx_kl"),
                    policy_clip_fraction=update_avg("train/clip_fraction"),
                    average_policy_gradient_loss=update_avg("train/policy_gradient_loss"),
                    average_value_loss=update_avg("train/value_loss"),
                    final_policy_std=float(final["train/std"]),
                    final_value_loss=final.get("train/value_loss"),
                    final_explained_variance=final.get("train/explained_variance"),
                    outcomes=dict(totals),
                )
            )
    assert len(initial_policy_hashes) == 1 and len(final_policy_hashes) == len(model_rows)
    assert all(len(values) == 1 for values in hashes.values())
    assert set(plan["training_seeds"]).isdisjoint(layouts)
    common = [
        s
        for i, s in enumerate(layouts)
        if all(rowset[i]["success"] == "1" for cond in conditions for rowset in group[cond])
    ]
    for model in model_rows:
        rec = group[model["condition"]][seeds.index(model["training_seed"])]
        model["common_success_seconds"] = mean(
            [float(r["seconds"]) for r in rec if int(r["eval_seed"]) in common]
        )
    target_layouts = Counter(int(r["target_id"]) for r in group["base"][0])
    stats = {}
    boot = np.random.default_rng(41827).integers(0, len(layouts), size=(20000, len(layouts)))
    for cond in conditions:
        rec = [r for li in group[cond] for r in li]
        models = [m for m in model_rows if m["condition"] == cond]
        counts = Counter(r["failure_reason"] or "success" for r in rec)
        stats[cond] = dict(
            label=plan["conditions"][cond]["label"],
            n=len(rec),
            successes=counts["success"],
            success_pct=100 * counts["success"] / len(rec),
            successes_by_training_seed=[m["successes"] for m in models],
            outcomes=dict(counts),
            failure_by_phase=dict(Counter(r["final_phase"] for r in rec if r["success"] == "0")),
            success_by_target={
                str(id_): [
                    sum(int(r["success"]) for r in rec if int(r["target_id"]) == id_),
                    n * len(seeds),
                ]
                for id_, n in target_layouts.items()
            },
            return_all=mean([float(r["episode_return"]) for r in rec]),
            return_success=mean([float(r["episode_return"]) for r in rec if r["success"] == "1"]),
            return_failure=mean([float(r["episode_return"]) for r in rec if r["success"] == "0"]),
            grasped=sum(int(r["grasped"]) for r in rec),
            placed=sum(int(r["placed"]) for r in rec),
            common_success_seconds=mean(
                [float(r["seconds"]) for r in rec if int(r["eval_seed"]) in common]
            ),
            mean_abs_action=mean([float(r["mean_abs_action"]) for r in rec]),
            action_clip_fraction=mean([float(r["clip_fraction"]) for r in rec]),
            mean_kl=mean([r["policy_approx_kl"] for r in models]),
            mean_ppo_clip_fraction=mean([r["policy_clip_fraction"] for r in models]),
            mean_final_std=mean([r["final_policy_std"] for r in models]),
            mean_policy_gradient_loss=mean([r["average_policy_gradient_loss"] for r in models]),
            mean_value_loss=mean([r["average_value_loss"] for r in models]),
            mean_final_value_loss=mean([r["final_value_loss"] for r in models]),
            mean_final_explained_variance=mean([r["final_explained_variance"] for r in models]),
            training_successes=sum(m["training_successes"] for m in models),
            training_episodes=sum(m["training_episodes"] for m in models),
            paired=paired_result(group[cond], group["base"], boot),
        )
    scale = read_json(scale_run / "summary.json")
    assert read_json(scale_run / "metadata.json")["status"] == "completed"
    scale_rows = read_csv(scale_run / "episodes.csv")
    assert len(scale_rows) == len(layouts) * 3
    for row in scale_rows:
        assert row["initial_condition_sha256"] in hashes[int(row["seed"])]
    archive = {int(r["seed"]): r for r in scale_rows if float(r["residual_scale"]) == 0.12}
    assert set(archive) == set(layouts)
    archived_path = ROOT / read_json(ROOT / plan["evaluation_plan"])["model"]
    assert digest(archived_path) == read_json(scale_run / "metadata.json")["model_sha256"]
    first_model = run / "base" / str(seeds[0]) / "policy.zip"
    with ZipFile(archived_path) as archived_zip, ZipFile(first_model) as repeated_zip:
        payloads = {
            name: {
                "archived_sha256": hashlib.sha256(archived_zip.read(name)).hexdigest(),
                "retrained_sha256": hashlib.sha256(repeated_zip.read(name)).hexdigest(),
            }
            for name in ("policy.pth", "policy.optimizer.pth")
        }
    overlap = group["base"][0]
    archived_agreement = sum(
        (r["success"] == "1") == (archive[int(r["eval_seed"])]["cycle_success"] == "True")
        for r in overlap
    )
    archive_max_return_delta = max(
        abs(float(r["episode_return"]) - float(archive[int(r["eval_seed"])]["total_reward"]))
        for r in overlap
    )
    archive_max_time_delta = max(
        abs(float(r["seconds"]) - float(archive[int(r["eval_seed"])]["cycle_time_s"])) for r in overlap
    )
    parent_dir = run / "parent_reference"
    parent_rows = read_csv(parent_dir / "evaluation.csv")
    assert (
        read_json(parent_dir / "status.json")["stage"] == "completed"
        and [int(r["eval_seed"]) for r in parent_rows] == layouts
    )
    assert digest(parent_dir / "policy.zip") == plan["parent_sha256"]
    assert all(r["initial_condition_sha256"] in hashes[int(r["eval_seed"])] for r in parent_rows)
    parent_outcomes = Counter(r["failure_reason"] or "success" for r in parent_rows)
    parent_summary = dict(
        episodes=len(parent_rows),
        successes=parent_outcomes["success"],
        outcomes=dict(parent_outcomes),
        mean_return=mean([float(r["episode_return"]) for r in parent_rows]),
        v6_training_steps=0,
    )
    info = dict(
        run_id=run.name,
        scale_run_id=scale_run.name,
        training_seeds=seeds,
        layouts=layouts,
        model_count=len(model_rows),
        training_steps_per_model=plan["timesteps_per_model"],
        total_training_steps=plan["timesteps_per_model"] * len(model_rows),
        evaluation_episodes=len(all_rows),
        distinct_layouts=len(layouts),
        common_layouts_all_models=common,
        initial_policy_weights_sha256=next(iter(initial_policy_hashes)),
        distinct_trained_policies=len(final_policy_hashes),
        paired_initial_conditions_verified=True,
        bootstrap="20,000 percentile resamples of 50 evaluation layouts, all three fitted seeds held together/fixed",
        archive_base_first_seed_comparison=dict(
            training_seed=seeds[0],
            model_payloads=payloads,
            same_success_count=archived_agreement,
            max_reward_difference=archive_max_return_delta,
            max_time_difference_s=archive_max_time_delta,
        ),
        stats=stats,
        models=model_rows,
        archived_scale_study=scale,
        frozen_parent_reference=parent_summary,
    )
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    dump(out / "summary.json", info)
    save_csv(out / "all_evaluations.csv", all_rows)
    save_csv(out / "training_rollouts.csv", training_rows)
    save_csv(
        out / "model_results.csv",
        [{**r, "outcomes": json.dumps(r["outcomes"], sort_keys=True)} for r in model_rows],
    )
    save_csv(
        out / "paired_contrasts.csv",
        [dict(condition=cond, **stats[cond]["paired"]) for cond in conditions],
    )
    save_csv(
        out / "settings_summary.csv",
        [
            {k: v for k, v in (dict(condition=cond) | item).items() if isinstance(v, (int, float, str))}
            for cond, item in stats.items()
        ],
    )
    return info, group, training_logs


def figures(info, group, training_logs):
    destination = ROOT / "image/parameter_study" / info["run_id"]
    destination.mkdir(parents=True, exist_ok=True)
    fontpath = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    from matplotlib import font_manager

    matplotlib.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=fontpath).get_name(),
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.edgecolor": "#ADC1C9",
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.fonttype": "path",
        }
    )
    stats = info["stats"]
    conds = list(stats)
    labels = ["기본", "학습률 ×2", "할인율 0.98", "엔트로피 ×10"]
    seeds = info["training_seeds"]

    def frame(title, subtitle, size=(12.4, 6.1)):
        f = plt.figure(figsize=size, layout=None)
        f.text(0.075, 0.945, title, fontsize=21, weight="bold", color=INK, va="top")
        if info["run_id"].startswith("openai_gym_omx_"):
            f.text(0.965, 0.98, "OpenAI Gym 0.26.2", fontsize=9, color=MUTED, va="top", ha="right")
        f.text(0.075, 0.867, subtitle, fontsize=11, color=MUTED, va="top")
        return f

    def output(f, name):
        for ext in ("png", "svg"):
            f.savefig(destination / f"{name}.{ext}", dpi=170, facecolor="white")
        plt.close(f)

    f = frame(
        "학습 설정별 픽앤플레이스 성공률",
        "점 하나는 학습 시드 한 개로 만든 모델의 평가 50회 결과다. 검은 선은 세 모델의 평균이다.",
    )
    a = f.add_axes([0.09, 0.17, 0.865, 0.61])
    x = np.arange(4)
    a.set_axisbelow(True)
    a.grid(axis="y", alpha=0.2)
    for j, (cond, color) in enumerate(zip(conds, COLORS)):
        values = np.array(stats[cond]["successes_by_training_seed"]) * 100 / info["distinct_layouts"]
        a.vlines(j, np.min(values), np.max(values), color=color, alpha=0.5, lw=2)
        for k, (v, marker) in enumerate(zip(values, ["o", "s", "^"])):
            a.scatter(
                j + (k - 1) * 0.065, v, marker=marker, color=color, edgecolor="white", s=82, zorder=4
            )
        m = values.mean()
        a.hlines(m, j - 0.22, j + 0.22, lw=2.5, color=INK, zorder=3)
        a.text(j + 0.24, m, f"{m:.1f}%", ha="left", va="center", weight="bold", color=INK, fontsize=10)
    low = min(r["success_pct"] for r in info["models"])
    lower = max(0, (int(low) // 10) * 10 - 5)
    a.set_ylim(lower, 102)
    a.set_yticks(range(lower, 101, 5))
    a.set_xlim(-0.46, 3.64)
    a.set_xticks(x, labels)
    a.set_ylabel("평가 성공률 (%)")
    a.legend(
        handles=[
            Line2D([], [], marker=m, color=MUTED, ls="", label=f"학습 시드 {s}")
            for m, s in zip(["o", "s", "^"], seeds)
        ],
        ncols=3,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
    )
    output(f, "model_success")
    f = frame(
        "기본 설정과 같은 배치에서 얼마나 달라졌나",
        "성공률과 보상은 전체 평가를 사용했다. 시간은 12개 모델이 모두 성공한 배치에서 비교했다.",
    )
    axes = f.subplots(1, 3)
    f.subplots_adjust(left=0.12, right=0.97, top=0.75, bottom=0.18, wspace=0.47)
    for ax, metric, title in zip(
        axes,
        ["delta_success_pp", "delta_return", "time"],
        ["성공률 차이 (%p)", "누적 보상 차이", "완료 시간 차이 (초)"],
    ):
        for j, c in enumerate(conds[1:]):
            result = stats[c]["paired"]
            if metric == "time":
                if not info["common_layouts_all_models"]:
                    continue
                value = stats[c]["common_success_seconds"] - stats["base"]["common_success_seconds"]
            else:
                value = result[metric]
                ci = result["success_pp_ci95" if metric == "delta_success_pp" else "return_ci95"]
                ax.hlines(j, *ci, color=COLORS[j + 1], lw=2.3)
            ax.scatter(value, j, color=COLORS[j + 1], s=69, zorder=3)
            ax.annotate(
                f"{value:+.3f}" if metric == "time" else f"{value:+.2f}",
                (value, j),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
        ax.axvline(0, ls="--", lw=1, color=MUTED)
        ax.set_yticks(range(3), labels[1:] if ax is axes[0] else [])
        ax.set_ylim(2.6, -0.6)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.17)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.margins(x=0.25)
    f.text(
        0.075,
        0.045,
        f'가로선은 50개 배치를 짝지어 재표집한 95% 구간이다. 시간 비교에 포함된 공통 성공 배치는 {len(info["common_layouts_all_models"])}개다.',
        color=MUTED,
    )
    output(f, "paired_differences")
    f = frame(
        "어떤 배치에서 작업이 실패했나",
        "열은 같은 초기 배치, 행은 독립적으로 추가 학습한 PPO 모델이다. 색은 한 에피소드의 최종 결과다.",
        (12.8, 7),
    )
    outcomes = sorted(
        {r["failure_reason"] for gr in group.values() for li in gr for r in li if r["failure_reason"]}
    )
    codes = ["success", *outcomes]
    palette = ["#DCEDE9", "#DB825E", "#7B6FA2", "#BD9C57", "#3B7184", "#96486B", "#617C51"]
    indexed = [
        [codes.index(r["failure_reason"] or "success") for r in rowset]
        for c in conds
        for rowset in group[c]
    ]
    ax = f.add_axes([0.17, 0.22, 0.79, 0.55])
    ax.imshow(
        indexed,
        cmap=ListedColormap(palette[: len(codes)]),
        aspect="auto",
        interpolation="nearest",
        vmin=-0.5,
        vmax=len(codes) - 0.5,
    )
    ax.set_yticks(range(len(indexed)), [f"{lb}   {s}" for lb in labels for s in seeds], fontsize=9)
    ticks = [0, 9, 19, 29, 39, 49]
    ax.set_xticks(ticks, [info["layouts"][i] for i in ticks])
    ax.set_xlabel("평가 시드")
    for k in range(3, 12, 3):
        ax.axhline(k - 0.5, color="white", lw=3)
    f.legend(
        handles=[Patch(facecolor=co, label=TERMS.get(n, n)) for n, co in zip(codes, palette)],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.047),
        frameon=False,
        ncols=min(4, len(codes)),
        fontsize=10,
    )
    output(f, "layout_outcomes")
    panel_sets = [
        (
            "training_curves",
            "추가 학습 200,704스텝의 변화",
            "선은 세 학습 시드의 평균이다. 보상·성공률은 최근 완료된 최대 100개 학습 에피소드의 통계다.",
            [
                ("rollout/ep_rew_mean", "학습 에피소드 평균 누적 보상"),
                ("rollout/success_rate", "학습 에피소드 성공률 (%)"),
                ("train/approx_kl", "정책 갱신량 (근사 KL)"),
                ("train/std", "탐험 분포의 평균 표준편차"),
            ],
        ),
        (
            "ppo_loss_curves",
            "정책과 가치 함수는 학습 중 어떻게 변했나",
            "각 선은 세 학습 시드의 평균이다. 손실과 설명 분산을 실제 PPO 갱신 시점에 맞춰 표시했다.",
            [
                ("train/policy_gradient_loss", "정책 손실"),
                ("train/value_loss", "가치 함수 손실 (로그 눈금)"),
                ("train/explained_variance", "가치 추정 설명 분산"),
                ("train/entropy_loss", "엔트로피 손실"),
            ],
        ),
    ]
    for name, title, subtitle, metrics in panel_sets:
        f = frame(title, subtitle, (13, 8))
        axes = f.subplots(2, 2)
        f.subplots_adjust(left=0.085, right=0.97, top=0.785, bottom=0.14, wspace=0.24, hspace=0.5)
        for ax, (key, display) in zip(axes.flat, metrics):
            for label, color, cond in zip(labels, COLORS, conds):
                logs = training_logs[cond]
                x = np.array(numeric_series(logs[0], "time/total_timesteps")) / 1000
                y = np.array([numeric_series(entries, key) for entries in logs])
                valid = np.isfinite(y).all(axis=0)
                mean_y = y[:, valid].mean(axis=0)
                if key == "rollout/success_rate":
                    mean_y *= 100
                ax.plot(x[valid], mean_y, lw=1.7, color=color, label=label)
            if key == "train/value_loss":
                ax.set_yscale("log")
            ax.set_title(display, loc="left", fontsize=12)
            ax.set_xlabel("추가 학습 스텝 (천)")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.grid(alpha=0.18)
        f.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False)
        output(f, name)
    scale = info["archived_scale_study"]
    f = frame(
        "기존 v6에서 보정 강도만 바꾼 결과",
        "정책 가중치는 고정했다. 각 계수에서 같은 50개 배치를 사용했다.",
    )
    axes = f.subplots(1, 3)
    f.subplots_adjust(left=0.075, right=0.97, top=0.745, bottom=0.22, wspace=0.35)
    ticks = [f'{r["residual_scale"]:.2f}' for r in scale["conditions"]]
    for ax, (k, title) in zip(
        axes,
        [
            ("success_rate", "성공률 (%)"),
            ("common_success_mean_time_s", "공통 성공 완료 시간 (초)"),
            ("mean_total_reward", "평균 누적 보상"),
        ],
    ):
        vals = [r[k] * (100 if k == "success_rate" else 1) for r in scale["conditions"]]
        ax.bar(ticks, vals, color=["#8499A4", "#3B8098", "#146B70"], width=0.61)
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.set_xlabel("평가 시 보정 계수")
        ax.set_ylim(0, max(vals) * 1.18)
        for i, v in enumerate(vals):
            ax.text(
                i,
                v + max(vals) * 0.025,
                f"{v:.0f}%" if k == "success_rate" else f"{v:.2f}",
                ha="center",
                weight="bold",
                color=INK,
            )
    f.text(
        0.075,
        0.07,
        f'완료 시간은 세 조건이 모두 성공한 {scale["common_success_n"]}개 배치의 물리 시간이다. 0.00은 MuJoCo 내부 기준 경로에 영벡터를 입력한다.',
        color=MUTED,
    )
    output(f, "frozen_residual_scale")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("scale_run", type=Path)
    args = parser.parse_args()
    info, group, logs = build(args.sweep.resolve(), args.scale_run.resolve())
    figures(info, group, logs)
    print(
        json.dumps(
            {
                k: [v["successes"], v["common_success_seconds"], v["return_all"]]
                for k, v in info["stats"].items()
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
