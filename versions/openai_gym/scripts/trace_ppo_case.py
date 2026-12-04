"""Trace one paired evaluation where a PPO setting changes an approach failure into a success or vice versa."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/omx_parameter_mpl")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/omx_train_ws"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from stable_baselines3 import PPO


def main(run):
    torch.set_num_threads(1)
    if run.name.startswith("openai_gym_omx_"):
        from openai_gym_env import make_omx as make_env
    else:
        from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env as make_env
    plan = json.loads((run / "plan.json").read_text())
    order = list(plan["conditions"])
    # Complete earlier training seeds before choosing an example from a later seed.
    chosen = None
    for seed in sorted(plan["training_seeds"]):
        cases = {}
        for key in order:
            directory = run / key / str(seed)
            assert json.loads((directory / "status.json").read_text())["stage"] == "completed"
            with (directory / "evaluation.csv").open(newline="") as f:
                cases[key] = {int(r["eval_seed"]): r for r in csv.DictReader(f)}
            assert set(cases[key]) == set(plan["evaluation_seeds"])
        for evalseed in sorted(plan["evaluation_seeds"]):
            base = cases["base"][evalseed]
            for key in order[1:]:
                alt = cases[key][evalseed]
                if alt["success"] != base["success"] and "stale_rgb_target" in (
                    alt["failure_reason"],
                    base["failure_reason"],
                ):
                    chosen = (seed, evalseed, key, {"base": base, key: alt})
                    break
            if chosen:
                break
        if chosen:
            break
    if chosen is None:
        print("No discordant stale-observation case.")
        return
    seed, evalseed, cond, chosen_rows = chosen
    stats = {}
    records = []
    for key, expected in chosen_rows.items():
        d = run / key / str(seed)
        policy = PPO.load(d / "policy.zip", device="cpu")
        env = make_env(d / "config.yaml")
        try:
            obs, info = env.reset(seed=evalseed)
            ret = 0.0
            for j in range(env.cfg["max_episode_steps"] + 1):
                last_time = float(env.cache_time[env.selected])
                age = float(env.data.time - last_time) if np.isfinite(last_time) else None
                row = dict(
                    condition=key,
                    training_seed=seed,
                    eval_seed=evalseed,
                    call=j + 1,
                    time_s=float(env.data.time),
                    phase=env.phase.name,
                    cache_age_s=age,
                    valid=int(env.vis_valid[env.selected]),
                    visible=int(env.visible[env.selected]),
                    waypoint=int(env.waypoint),
                )
                obs, reward, term, trunc, info = env.step(policy.predict(obs, deterministic=True)[0])
                ret += reward
                records.append(row)
                if term or trunc:
                    break
            assert (
                bool(info["is_success"]) == (expected["success"] == "1")
                and info["failure_reason"] == expected["failure_reason"]
                and abs(float(env.data.time) - float(expected["seconds"])) < 1e-8
                and abs(ret - float(expected["episode_return"])) < 1e-8
            )
            reach = [r["time_s"] for r in records if r["condition"] == key and r["phase"] == "REACH"]
            leave = next(
                (
                    r["time_s"]
                    for r in records
                    if r["condition"] == key
                    and reach
                    and r["time_s"] > reach[-1]
                    and r["phase"] != "REACH"
                ),
                None,
            )
            stats[key] = dict(
                first_post_reach_s=leave,
                reach_duration_s=(
                    (leave if leave is not None else float(env.data.time)) - reach[0] if reach else None
                ),
                success=bool(info["is_success"]),
                reason=info["failure_reason"],
                terminal_phase=info["phase"],
                time_s=float(env.data.time),
                return_sum=ret,
                last_recorded_age_s=age,
                last_recorded_cache_valid=bool(row["valid"]),
                first_reach_s=next(
                    (r["time_s"] for r in records if r["condition"] == key and r["phase"] == "REACH"),
                    None,
                ),
                age_gate_s=env.cfg["perception"]["pose_max_age_before_reach_s"],
            )
        finally:
            env.close()
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    with_path = out / "case_trace.csv"
    with with_path.open("w", newline="") as f:
        w = csv.DictWriter(f, records[0].keys())
        w.writeheader()
        w.writerows(records)
    meta = dict(
        training_seed=seed,
        eval_seed=evalseed,
        condition=cond,
        selection="first by training seed, evaluation seed, condition order among paired success vs stale_rgb_target changes",
        matched_stored_outcomes_and_returns=True,
        traces=stats,
        trace_sha256=hashlib.sha256(with_path.read_bytes()).hexdigest(),
    )
    (out / "case_trace.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(
                fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
            ).get_name(),
            "svg.fonttype": "path",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.71, bottom=0.21, wspace=0.16, left=0.08, right=0.965)
    fig.text(
        0.075,
        0.95,
        "같은 물체 배치에서 목표 관측이 만료된 순간",
        va="top",
        size=21,
        weight="bold",
        color="#193644",
    )
    fig.text(
        0.075,
        0.835,
        f"학습 시드 {seed} · 평가 배치 {evalseed} · 연한 배경은 접근 단계(REACH), 점선은 이 단계의 15초 제한이다.",
        size=11,
        color="#506675",
    )
    for axis, key, color in zip(axes, ("base", cond), ("#205570", "#C05A32")):
        rows = [r for r in records if r["condition"] == key]
        t = np.array([r["time_s"] for r in rows])
        ages = [r["cache_age_s"] if r["cache_age_s"] is not None else np.nan for r in rows]
        reached = np.array([r["phase"] == "REACH" for r in rows])
        if reached.any():
            axis.axvspan(t[reached][0], t[reached][-1], color="#DDEBE7", zorder=0)
        axis.plot(t, ages, color=color, lw=1.8)
        axis.axhline(15, color="#514B55", ls="--", lw=1)
        axis.set_xlabel("시뮬레이션 물리 시간 (초)")
        axis.set_title(
            plan["conditions"][key]["label"]
            + " · "
            + ("작업 성공" if stats[key]["success"] else "접근 중 관측 만료"),
            loc="left",
            fontsize=12,
            weight="bold",
        )
        axis.grid(axis="y", alpha=0.2)
        if not stats[key]["success"]:
            axis.scatter(t[-1], ages[-1], color=color, zorder=4, s=43)
    axes[0].set_ylabel("마지막 목표 관측 이후 경과 시간 (초)")
    fig.text(
        0.077,
        0.04,
        "관측을 새로 얻으면 경과 시간이 내려간다. 접근 이외 단계에서는 15초 선을 넘더라도 이 종료 규칙이 적용되지 않는다.",
        size=10,
        color="#506675",
    )
    dest = ROOT / "image/parameter_study" / run.name
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(dest / f"case_observation_age.{ext}", dpi=170)
    plt.close(fig)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
