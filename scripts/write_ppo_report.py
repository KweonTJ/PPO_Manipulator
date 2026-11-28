"""Produce the Korean report from verified results of the paired parameter experiment."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAIL = {
    "stale_rgb_target": "접근 중 RGB 관측 만료",
    "phase_timeout": "단계 시간 초과",
    "arm_collision": "팔 충돌",
    "unsafe_rgb_replan": "재계획 경로 거부",
    "rotation_height_drift": "회전 높이 초과",
    "wrong_object_contact": "다른 물체와 접촉",
    "non_target_displaced": "비선택 물체 이동",
    "object_dropped": "물체 낙하",
    "episode_timeout": "전체 시간 초과",
}


def fmt(x, n=2):
    return "해당 없음" if x is None else f"{x:.{n}f}"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def write(run):
    d = json.loads((run / "analysis/summary.json").read_text())
    a = d["stats"]
    keys = list(a)
    base = a["base"]
    models = d["models"]
    seeds = d["training_seeds"]
    common = len(d["common_layouts_all_models"])
    n = len(d["layouts"])
    out = ROOT / "reports/PPO_PARAMETER_ANALYSIS.md"
    rel = "../" + str(run.relative_to(ROOT))
    fig = f"../image/parameter_study/{run.name}"
    scale = d["archived_scale_study"]
    sc = scale["conditions"]
    arc = d["archive_base_first_seed_comparison"]

    same_payloads = all(
        v["archived_sha256"] == v["retrained_sha256"] for v in arc["model_payloads"].values()
    )
    reproducibility = (
        "두 모델 파일 내부의 정책·가치 가중치와 옵티마이저 저장 데이터도 바이트 단위로 일치했다."
        if same_payloads
        else "두 파일 내부의 정책과 옵티마이저 데이터 해시를 집계 JSON에 남겼다."
    )

    def ref(file, label):
        return f"[{label}]({rel}/analysis/{file})"

    def diff(c, key):
        return a[c][key] - base[key]

    def trends(c):
        v = a[c]["paired"]
        return f"성공률 차이는 {v['delta_success_pp']:+.1f}%p였다. 기본에서 실패했던 경우 {v['gained']}건이 성공으로 바뀌었고 기본에서 성공했던 경우 {v['lost']}건이 실패로 바뀌었다."

    best = max(v["successes"] for v in a.values())
    leaders = "·".join(v["label"] for v in a.values() if v["successes"] == best)
    ranking = sorted(a.items(), key=lambda item: -item[1]["successes"])
    allreasons = sorted(
        {reason for v in a.values() for reason in v["outcomes"] if reason != "success"},
        key=lambda r: -sum(v["outcomes"].get(r, 0) for v in a.values()),
    )
    exp = table(
        ["PPO 설정", "학습률", "할인율 γ", "엔트로피 계수", "비교 질문"],
        [
            ["기본 설정", "0.00015", "0.995", "0.002", "기존 v6와 같은 PPO 설정"],
            ["학습률 2배", "**0.00030**", "0.995", "0.002", "더 큰 가중치 갱신이 도움이 되는가"],
            [
                "할인율 0.98",
                "0.00015",
                "**0.980**",
                "0.002",
                "가까운 시점의 보상에 더 무게를 두면 어떻게 되는가",
            ],
            [
                "엔트로피 계수 10배",
                "0.00015",
                "0.995",
                "**0.020**",
                "훈련 중 탐험을 더 장려하면 어떻게 되는가",
            ],
        ],
    )
    main = table(
        ["설정", "성공 / 150", "성공률", "평균 누적 보상", "공통 성공 시간", "집기 / 배치"],
        [
            [
                v["label"],
                f"{v['successes']}/150",
                f"{v['success_pct']:.1f}%",
                fmt(v["return_all"]),
                fmt(v["common_success_seconds"], 3) + "초",
                f"{v['grasped']} / {v['placed']}",
            ]
            for v in a.values()
        ],
    )
    each = table(
        [
            "설정",
            "학습 시드",
            "학습 성공 / 완료",
            "평가 성공 / 50",
            "평균 누적 보상",
            "공통 성공 시간",
            "저장 모델",
        ],
        [
            [
                a[m["condition"]]["label"],
                m["training_seed"],
                f"{m['training_successes']}/{m['training_episodes']}",
                f"{m['successes']}/{n}",
                fmt(m["mean_return"]),
                fmt(m["common_success_seconds"], 3) + "초",
                f"[PPO ZIP](../{m['model']})",
            ]
            for m in models
        ],
    )
    pairs = table(
        [
            "설정",
            "성공률 차이 [%p] · 95% 구간",
            "보상 차이 · 95% 구간",
            "실패→성공 / 성공→실패",
            "양쪽 성공 쌍의 시간 차이",
        ],
        [
            [
                a[c]["label"],
                f"{a[c]['paired']['delta_success_pp']:+.1f} [{a[c]['paired']['success_pp_ci95'][0]:+.1f}, {a[c]['paired']['success_pp_ci95'][1]:+.1f}]",
                f"{a[c]['paired']['delta_return']:+.2f} [{a[c]['paired']['return_ci95'][0]:+.2f}, {a[c]['paired']['return_ci95'][1]:+.2f}]",
                f"{a[c]['paired']['gained']} / {a[c]['paired']['lost']}",
                f"{a[c]['paired']['pairwise_both_success_delta_s']:+.3f}초 (n={a[c]['paired']['pairwise_both_success_n']})",
            ]
            for c in keys[1:]
        ],
    )
    fails = table(
        ["설정", *[FAIL.get(r, r) for r in allreasons], "ID 1 성공", "ID 2 성공"],
        [
            [
                v["label"],
                *[v["outcomes"].get(r, 0) for r in allreasons],
                *["%d/%d" % tuple(v["success_by_target"][id_]) for id_ in ("1", "2")],
            ]
            for v in a.values()
        ],
    )
    diags = table(
        [
            "설정",
            "학습 성공률¹",
            "평균 근사 KL",
            "갱신 clip 비율",
            "최종 행동 σ",
            "평가 평균 행동 절댓값²",
        ],
        [
            [
                v["label"],
                f"{100*v['training_successes']/v['training_episodes']:.1f}%",
                fmt(v["mean_kl"], 5),
                f"{v['mean_ppo_clip_fraction']*100:.2f}%",
                fmt(v["mean_final_std"], 3),
                fmt(v["mean_abs_action"], 3),
            ]
            for v in a.values()
        ],
    )
    critic = table(
        ["설정", "정책 손실 평균", "가치 손실 평균", "마지막 가치 손실", "마지막 설명 분산"],
        [
            [
                v["label"],
                fmt(v["mean_policy_gradient_loss"], 5),
                fmt(v["mean_value_loss"], 3),
                fmt(v["mean_final_value_loss"], 3),
                fmt(v["mean_final_explained_variance"], 4),
            ]
            for v in a.values()
        ],
    )
    scale_table = table(
        ["평가 시 보정 계수", "성공 / 50", "실패", "공통 성공 시간", "평균 누적 보상"],
        [
            [
                fmt(q["residual_scale"]),
                f"{q['successes']}/{q['episodes']}",
                ", ".join(
                    FAIL.get(k, k) + " " + str(v) + "회"
                    for k, v in q["outcomes"].items()
                    if k != "success"
                )
                or "0회",
                fmt(q["common_success_mean_time_s"], 3) + "초",
                fmt(q["mean_total_reward"]),
            ]
            for q in sc
        ],
    )
    uncertainty = []
    positive = []
    for c in keys[1:]:
        low, high = a[c]["paired"]["success_pp_ci95"]
        what = (
            "0을 포함한다"
            if low <= 0 <= high
            else ("전체가 0보다 낮다" if high < 0 else "전체가 0보다 높다")
        )
        uncertainty.append(f"{a[c]['label']}의 성공률 차이 구간은 {what}.")
        if low > 0:
            positive.append(a[c]["label"])
    evidence = (
        "기본 대비 성공률 차이의 95% 구간 전체가 양수였던 설정은 " + "·".join(positive) + " 조건이었다."
        if positive
        else "기본 대비 성공률이 더 높다고 95% 배치 재표집 구간에서 확인된 변경 설정은 없었다."
    )
    parent = d["frozen_parent_reference"]
    parent_pct = 100 * parent["successes"] / parent["episodes"]
    parent_gap = 100 * best / 150 - parent_pct
    parent_comparison = (
        f"추가 학습 전에는 같은 환경에서 {parent['successes']}/50회({parent_pct:.1f}%) 성공했다. "
        f"추가 학습한 네 설정 중 가장 높은 평균과의 관측 차이는 {parent_gap:+.1f}%p였다. "
        "시작 정책은 하나이고 각 설정은 세 번 학습했으므로 비교의 반복 단위도 함께 봐야 한다."
    )

    def differences_by_seed(condition):
        return [
            v - b
            for v, b in zip(
                a[condition]["successes_by_training_seed"],
                base["successes_by_training_seed"],
                strict=True,
            )
        ]

    lr_diffs = differences_by_seed("lr_high")
    paired_seed_text = (
        "학습률 2배의 기본 대비 성공 횟수 변화는 "
        + ", ".join(f"학습 시드 {seed}에서 {n:+d}회" for seed, n in zip(seeds, lr_diffs, strict=True))
        + "였다."
    )
    if min(lr_diffs) < 0 < max(lr_diffs):
        paired_seed_text += " 같은 학습률 변경이 학습 시드에 따라 반대 방향으로 작용했다."
    gamma_diffs = differences_by_seed("gamma_low")
    paired_seed_text += (
        " 할인율 0.98의 대응 차이는 같은 시드 순서로 "
        + "·".join(f"{n:+d}" for n in gamma_diffs)
        + "회였다."
    )
    case_text = ""
    casefile = run / "analysis/case_trace.json"
    if casefile.exists():
        case = json.loads(casefile.read_text())
        st = case["traces"]
        failed = next(k for k, v in st.items() if not v["success"])
        okay = next(k for k, v in st.items() if v["success"])
        c = st[failed]
        other = st[okay]
        case_text = f"### 같은 배치에서 갈라진 한 사례\n\n학습 시드 {case['training_seed']}, 평가 시드 {case['eval_seed']}에서 **{a[failed]['label']} 모델**은 {c['time_s']:.2f}초에 접근 중 정지했다. 마지막 목표 관측 후 {c['last_recorded_age_s']:.2f}초가 경과했고 접근 단계 허용치는 {c['age_gate_s']:.0f}초였다. **{a[okay]['label']} 모델**은 같은 배치에서 {other['time_s']:.2f}초에 운반과 복귀를 마쳤다. 기본과 변경 설정 사이에 성공과 관측 만료가 갈린 쌍 중 학습 시드, 평가 시드, 설정 순으로 첫 사례를 택했다. 재실행한 두 결과와 누적 보상이 원래 평가 행과 일치했다. [관측 경과 시간 곡선]({fig}/case_observation_age.png) · {ref('case_trace.csv','스텝별 원자료')}\n\n"
        if other.get("first_post_reach_s") is not None and c.get("reach_duration_s") is not None:
            case_text += (
                f"실패한 모델이 접근 단계에 머문 시간은 {c['reach_duration_s']:.2f}초였다. "
                f"성공한 모델은 같은 단계에 {other['reach_duration_s']:.2f}초 머물고 물리 시간 "
                f"{other['first_post_reach_s']:.2f}초에 다음 단계로 넘어갔다. "
                "관측 만료 검사는 접근 단계에 적용되므로 이 단계에서 빠져나온 시점이 두 결과를 이해하는 단서다.\n\n"
            )
        video_meta = run / "analysis/case_video.json"
        if video_meta.exists():
            video = json.loads(video_meta.read_text())
            assert (
                video["matched_stored_success_time_return"] and video["eval_seed"] == case["eval_seed"]
            )
            case_text += (
                f"두 정책을 같은 카메라와 물리 시간축에서 다시 실행했다. 종료된 쪽은 마지막 화면을 유지한다. "
                f"이 배치에서의 결과와 전체 150회에서의 성공률을 함께 보면 한 사례가 얼마나 대표적인지 판단할 수 있다. "
                f"[두 모델의 MuJoCo 동영상](../{video['video']}) · {ref('case_video.json','영상 검증 기록')}\n\n"
            )
    out.write_text(f"""# PPO 하이퍼파라미터별 실험 결과

**{leaders}의 평균 성공률이 {100*best/150:.1f}%({best}/150회)로 가장 높았다.** 같은 체크포인트에서 시작한 12개 모델을 같은 50개 선반 배치에 놓고 확인한 결과다. 기본 PPO는 {base['successes']}/150회 성공했다. 기존 배포 v6의 보정 강도만 바꾼 실험에서는 보정 0.00과 0.06이 각각 {sc[0]['successes']}/50회, 0.12가 {sc[2]['successes']}/50회 성공했다. 새로 학습한 정책의 결과와 기존 정책의 보정 강도 효과를 각각 아래에 제시한다.

## 어떤 값을 어떻게 바꿨나

{exp}

각 설정을 학습 시드 642·1642·2642에서 한 번씩 실행했다. 12개 모델 모두 동일한 v5 400,000스텝 체크포인트의 정책·가치 가중치와 옵티마이저 상태를 이어받았다. 매번 v6에서 **200,704스텝**을 추가 학습했다. 전체 추가 학습량은 **{d['total_training_steps']:,}스텝**이다. 각 학습 시드에서 네 설정의 첫 네 환경 배치와 관측이 같은지 해시로 확인했다. 이후 정책에 따라 방문 상태와 경험은 달라질 수 있다.

관측 69개, 연속 행동 4개, Actor와 Critic 각각 128–128 Tanh, 제어 간격 0.02초, 잔차 계수 0.12, 환경 보상을 고정했다. PPO는 환경 4개 × rollout 512로 2,048개 전이를 모아 배치 256, epoch 5로 학습했다. 모델당 98회 rollout, 3,920회 미니배치 갱신이다. GAE λ 0.95, 정책 clip 0.20, value 계수 0.50, 최대 경사 노름 0.50을 공통으로 썼다. `PPO.load`에 변경값을 명시했고, 롤아웃 버퍼의 γ와 재저장한 모델의 유효 설정까지 검사했다. [실험 설정](../configs/v6_ppo_sweep.json) · [학습·평가 코드](../scripts/run_ppo_sweep.py) · [PPO 구현 문서](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)

평가는 저장한 모델을 다시 불러 결정론적 행동으로 실행했다. 평가 시드 9000~9049의 목표 ID, 두 물체의 위치·방향과 받침 높이, 초기 관절 상태, 초기 관측의 해시가 12개 모델 사이에서 일치했다. **600회**는 50개 배치를 반복한 횟수다. 배치 단위의 고유 표본 수는 50개다. 성공은 지정 물체 집기·회전·배치 후 시작 자세 복귀까지다.

## 설정별 평가 결과

{main}

시간은 12개 정책이 **모두 성공한 {common}개 배치**에서 계산한 MuJoCo 물리 시간이다. 설정당 {common}개 배치 × 3개 학습 시드에 같은 가중치를 부여했다. 평균 누적 보상에는 실패도 포함한다. 집기와 배치를 달성한 횟수는 각각 환경의 `grasped`와 `placed`를 집계했다. {ref('settings_summary.csv','집계 CSV')}\n\n![학습 설정별 성공률]({fig}/model_success.png)

### 저장 모델 12개의 결과

{each}

학습 성공은 탐험 행동으로 진행해 종료된 에피소드의 기록이다. 평가 성공은 고정된 50개 배치에서 평균 행동으로 재실행한 기록이다. 각 모델 폴더에 `config.yaml`, 4개 `monitor.csv`, `metrics/progress.csv`, `training.json`, `evaluation.csv`가 함께 있다. {ref('model_results.csv','모델 해시와 전체 모델별 결과')}

## 같은 배치에서 달라진 결과

{pairs}

할인율 0.98에서 기본 설정의 실패 {a["gamma_low"]["paired"]["gained"]}회가 성공으로 바뀌었고 반대 전환은 {a["gamma_low"]["paired"]["lost"]}회였다. 두 설정이 모두 성공한 {a["gamma_low"]["paired"]["pairwise_both_success_n"]}쌍에서는 변경 모델이 평균 {a["gamma_low"]["paired"]["pairwise_both_success_delta_s"]:+.3f}초, 12개 모델 공통 배치에서는 {diff("gamma_low","common_success_seconds"):+.3f}초 차이를 보였다. 이번 평가에서 눈에 띄는 변화는 완료 시간보다 성공한 작업 수에 있었다.

차이는 변경 설정에서 기본 PPO를 뺀 값이다. 실패→성공과 성공→실패는 같은 학습 시드·같은 평가 배치에서 짝지어 셌다. 이 표의 시간은 **비교하는 두 정책이 모두 성공한 쌍**을 사용하므로 앞 표의 공통 배치와 분모가 다르다. 음수면 변경 설정이 더 빨랐다.

95% 구간은 평가 배치 50개를 복원추출해 20,000번 계산한 백분위 구간이다. 한 배치에 연결된 세 학습 시드와 모든 설정은 함께 재표집했다. 이 구간은 이번에 만든 세 모델씩을 고정했을 때 배치 구성에 따른 변동을 나타낸다. 새로운 학습 시드에 대해서는 위의 모델별 차이를 함께 봐야 한다. {' '.join(uncertainty)} [차이와 구간 그림]({fig}/paired_differences.png) · {ref('paired_contrasts.csv','대응 비교 CSV')}

{paired_seed_text}

## 정책의 변화와 실패 원인

{diags}

¹ 종료된 학습 에피소드의 합계로 계산했다. ² 평가에서 네 관절에 대해 정책이 출력한 정규화 행동의 절댓값을 한 에피소드 안에서 평균하고, 다시 에피소드들을 평균했다. 관절에 실제 적용되는 각도는 잔차 계수·마스크·제한을 거친다. 근사 KL과 clip 비율은 모델별 98개 갱신의 평균이고, σ는 마지막 갱신의 행동 분포 표준편차다.

- **학습률을 두 배로 올렸을 때** 평균 근사 KL은 {base['mean_kl']:.5f}에서 {a['lr_high']['mean_kl']:.5f}, clip 비율은 {100*base['mean_ppo_clip_fraction']:.1f}%에서 {100*a['lr_high']['mean_ppo_clip_fraction']:.1f}%로 변했다. {trends('lr_high')} 정책이 한 번에 얼마나 크게 바뀌었는지와 현장 과제의 성공 여부는 서로 다른 측정값이다.
- **할인율을 0.995에서 0.98로 낮췄을 때** 100스텝(2초) 뒤 보상의 현재 가중치는 0.606에서 0.133으로 줄었다. 같은 원시 보상을 사용했지만 학습 중 가치 목표가 더 가까운 시점에 무게를 두게 된다. {trends('gamma_low')} 평균 누적 보상 차이는 {diff('gamma_low','return_all'):+.2f}점이었다. 평가 표의 보상은 두 설정에 모두 동일한 비할인 합이다.
- **엔트로피 계수를 열 배로 올렸을 때** 최종 탐험 표준편차는 기본 {base['mean_final_std']:.3f}에서 {a['entropy_high']['mean_final_std']:.3f}으로 변했다. {trends('entropy_high')} 이 설정은 학습 시 탐험에 작용한다. 평가 때는 각 모델의 평균 행동을 사용했다.

### Actor와 Critic의 학습 지표

{critic}

정책 손실과 가치 손실은 모델당 98회 갱신, 설정당 세 모델의 평균이다. 마지막 두 열은 각 모델의 마지막 rollout에서 기록한 값의 평균이다. 할인율 0.98에서는 미래 보상의 가중치와 Critic의 학습 목표가 함께 바뀐다. 이 때문에 가치 손실 크기를 작업 성공률의 순위로 해석할 수 없다. 설명 분산은 rollout의 보상 목표 변동을 관측 당시의 가치 예측이 얼마나 설명했는지 보여준다. [정책·가치·엔트로피 손실과 설명 분산 전체 곡선]({fig}/ppo_loss_curves.png)

### 작업 종료 원인

{fails}

실패 코드는 환경이 동작을 종료한 지점을 기록한다. `stale_rgb_target`은 접근 시점에 목표 관측이 유효하지 않거나 마지막 관측이 너무 오래된 경우고, `phase_timeout`은 한 단계가 지정된 스텝 한도에 도달한 경우다. 보정이 경로나 단계 체류 시간을 바꾸면 재관측 기회도 달라질 수 있다. 실패 코드만으로 카메라 자체의 고장이나 개별 물체 위치의 인과 효과를 확정할 수는 없다. [배치 50개 × 모델 12개 결과 지도]({fig}/layout_outcomes.png) · [학습 곡선 네 패널]({fig}/training_curves.png)

{case_text}## 같은 배포 모델에서 보정 강도만 바꾼 결과

{scale_table}

이 150회는 기존 v6 가중치를 그대로 사용했다. 세 조건이 모두 성공한 {scale['common_success_n']}개 배치에서 0.12는 0.00보다 평균 {sc[2]['common_success_mean_delta_s']:+.3f}초, 0.06은 {sc[1]['common_success_mean_delta_s']:+.3f}초 걸렸다. 시드 9002에서는 0.12가 두 약한 조건의 시간 초과를 해결했지만, 다른 여섯 배치에서는 접근 중 RGB 관측 만료로 끝났다. 0.00과 0.06의 성공·실패 배치는 동일했다. 0.00에서는 영벡터를 넣으므로 행동 비용도 0이 된다. 누적 보상이 큰 데에는 이 차이도 포함된다. [보정 강도 그림]({fig}/frozen_residual_scale.png) · [150회 원본](../data/runs/{d['scale_run_id']}/episodes.csv)

추가 학습을 시작하기 전의 v5 체크포인트 자체도 **같은 v6 환경·계수 0.12·50개 배치**에서 시험했다. {parent_comparison} 시작 정책의 전체 평균 누적 보상은 {parent['mean_return']:.2f}점이었다. [시작 정책 평가 50행]({rel}/parent_reference/evaluation.csv)

기존 v6와 같은 설정·시드 642로 새로 만든 기본 모델을 확인했다. 같은 50개 배치에서 성공 여부가 {arc['same_success_count']}/50회 일치했고, 누적 보상과 작업 시간의 최대 절대 차이는 각각 {arc['max_reward_difference']:.6g}점과 {arc['max_time_difference_s']:.6g}초였다. {reproducibility} 기존 v6는 이 재현 점검과 보정 강도 평가에 사용했으며, 설정별 평균은 새로 학습한 세 모델로 계산했다.

## 발표에서 내릴 수 있는 결론

이번 배치에서 **{leaders}**의 성공률이 가장 높았다. 설정별 범위는 {ranking[-1][1]['success_pct']:.1f}~{ranking[0][1]['success_pct']:.1f}%였다. {evidence} 해석 범위는 하나의 부모 정책에서 분기한 세 학습 시드와 같은 50개 배치다. 기존 배포 모델에서는 보정 강도 0.12가 0.06에서 성공한 배치 여섯 개에서 관측 만료로 멈췄다.

실물 비교 영상은 운영자가 확인한 기본 `mp_control`과 PPO 촬영본을 사용했다. 물체·카메라·배치가 달라 실물에서 새 설정의 우열을 정량 비교하려면 별도 반복 실험이 필요하다. 실제 하드웨어 성공 로그와 시연은 기존 배포 v6 자료이며 이번 12개 모델의 성능 수치는 MuJoCo 값이다. [실물 비교 영상](../video/comparison/mp_control_vs_ppo_hardware.mp4) · [시뮬레이션과 실물 제어의 차이](SIM_TO_REAL_CONTROL.md)

## 원시 결과와 재현

- {ref('all_evaluations.csv','모델 평가 600행')} · {ref('training_rollouts.csv','12개 모델의 학습 기록 1,176행')} · {ref('summary.json','모든 집계와 공통 성공 배치 목록')} · [계획·모델·학습 로그]({rel}/)
- [결과 및 그림 생성 코드](../scripts/analyze_ppo_sweep.py) · [실험 보고서 생성 코드](../scripts/write_ppo_report.py) · [관측 69개·보상·PPO 설정 가이드](RL_TRAINING_GUIDE.md)

학습 기록 CSV의 한 행은 한 모델이 전이 2,048개를 수집하고 PPO 갱신을 마친 시점이다. SB3의 원본 CSV는 갱신 전에 저장되므로 다음 행의 최적화 지표를 수집 시점에 맞췄다. 마지막 갱신은 모델 저장 직전의 로그에서 복원했다. 첫 에피소드가 종료되기 전의 에피소드 평균은 빈칸으로 남겼다.

```bash
# 보관된 원시 기록으로 집계·그래프·사례·보고서를 다시 생성한다.
PY=/home/ktj/omx_train_ws/.venv/bin/python
RUN={str(run.relative_to(ROOT))}
SCALE=data/runs/{d['scale_run_id']}
"$PY" scripts/analyze_ppo_sweep.py "$RUN" "$SCALE"
"$PY" scripts/trace_ppo_case.py "$RUN"
# 아래는 두 모델의 비교 영상까지 다시 그릴 때 실행한다.
"$PY" scripts/record_ppo_case.py "$RUN"
"$PY" scripts/write_ppo_report.py "$RUN"
```

처음부터 재실행하려면 `scripts/run_ppo_sweep.py --workers 4`를 같은 Python으로 실행한다. 모델과 평가 CSV가 새 실행 폴더에 쌓인다. `scripts/evaluate_parent_reference.py <새 실행 폴더>`로 시작 정책을 평가하고 `scripts/evaluate_v6.py --full`로 보정 강도별 평가 폴더를 만든다. 위의 `RUN`과 `SCALE`을 새 경로로 바꾸면 해당 기록을 집계할 수 있다. 중단된 학습은 같은 학습 명령 뒤에 `--resume <실행 폴더>`를 붙여 이어간다.
""")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    write(parser.parse_args().run.resolve())
