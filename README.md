# OpenMANIPULATOR-X 강화학습 과제

이 프로젝트에서 만드는 **PPT, 영상, 이미지, 그래프, CSV, 로그, 모델, 프로그램 소스는 모두 이 폴더(`/home/ktj/RL_Project`) 아래에 저장한다.** 기존 작업공간은 원본으로 보존한다.

주제는 **PPO 학습 설정과 관절 보정 크기에 따른 OpenMANIPULATOR-X 픽앤플레이스 성능**이다.
`Project.pdf` 마지막 수정안에 따라 v6를 중심으로 학습, 시뮬레이션 평가, 실물 시연을 연결한다.

## 제출 자료

MuJoCo에서 **할인율 0.98이 148/150회(98.7%)**로 가장 많이 성공했다. 기본 설정은 127/150회(84.7%)였다. 같은 배치와 학습 시드에서 기본 정책의 실패 21회가 성공으로 바뀌었다. 12개 모델이 공통으로 성공한 29개 배치의 시간은 두 설정 모두 약 28초였다. [모델별 결과와 분석](reports/PPO_PARAMETER_ANALYSIS.md)

| 열어볼 파일 | 담긴 내용 |
|---|---|
| [발표용 PowerPoint](ppt/OMX_PPO_실험결과.pptx) · [슬라이드 안내](ppt/발표_구성.md) · [슬라이드 이미지](image/presentation/) | 문제 정의, 상태·행동·보상, 정책과 가치 함수, 실험 결과, 시뮬레이션과 실물 영상 |
| [PPO 설정별 종합 분석](reports/PPO_PARAMETER_ANALYSIS.md) | 기본 PPO, 학습률 2배, 할인율 0.98, 엔트로피 계수 10배의 모델별 차이와 불확실성 |
| [설정별 성공률](image/parameter_study/ppo_sweep_20261128T103424_115948Z/model_success.png) · [12개 모델의 전체 학습 곡선](image/parameter_study/ppo_sweep_20261128T103424_115948Z/training_curves.png) | 세 학습 시드의 결과와 200,704스텝 전체의 보상·성공률·정책 변화 |
| [학습 이력과 설정 방법](reports/RL_TRAINING_GUIDE.md) · [v5에서 v6까지의 전체 학습 그래프](image/training/full_history/v6_full_lineage.png) | 배포 모델이 이어받은 단계와 기존 v0~v6 학습 실행 8개 |
| [실물 mp_control 대 PPO 영상](video/comparison/mp_control_vs_ppo_hardware.mp4) · [MuJoCo 정책 영상](video/mujoco/v6_mujoco_demo_20261128T100440_575507Z/v6_ppo_seed8000.mp4) | PowerPoint 13장과 11장에 각각 내장한 오프라인 MP4 |
| [같은 배치에서 달라진 두 모델의 영상](video/mujoco/ppo_sweep_20261128T103424_115948Z/ppo_setting_case.mp4) · [목표 관측 경과 시간](image/parameter_study/ppo_sweep_20261128T103424_115948Z/case_observation_age.png) | 새로 학습한 두 PPO 모델의 성공과 정지가 갈린 장면. 16장에 내장 |
| [모델별 결과 12행](data/runs/ppo_sweep_20261128T103424_115948Z/analysis/model_results.csv) · [평가 600행](data/runs/ppo_sweep_20261128T103424_115948Z/analysis/all_evaluations.csv) · [학습 1,176행](data/runs/ppo_sweep_20261128T103424_115948Z/analysis/training_rollouts.csv) | 모델 파일 경로, 설정, 물리 시간, 누적 보상, 실패 원인과 rollout별 기록 |

## 자료 위치

| 폴더 | 내용 | 현재 상태 |
|---|---|---|
| [ppt](ppt/) | 발표 파일과 슬라이드별 안내 | 편집 가능한 표·차트와 내장 동영상 |
| [video](video/) | 실물 영상, `mujoco/`의 PPO 시뮬레이션, `comparison/`의 비교 영상 | 각 영상에 제어기와 실행 환경 표시 |
| [image](image/) | 실물 썸네일, 기존 시뮬레이션 이미지, 학습 그래프 | PNG·SVG 학습 그래프 생성 |
| [data/existing](data/existing/) | v6 학습·평가·실물 기록, export, 별도 v2 참고 결과 | 기존 자료 복사 및 체크섬 검증 |
| [data/runs](data/runs/) | 이 과제에서 다시 학습한 정책과 평가 | 실행마다 고유한 UTC `run_id` 사용 |
| [source](source/) | 독립 실행용 MuJoCo 환경·장면과 로봇 패키지 복사본 | 원본 파일 보존 |
| [configs](configs/) | PPO 변경 설정, 보정 계수, 시드 목록, 모델 경로 | 동일 조건 비교 설정 |
| [scripts](scripts/) | 자료 수집, 평가, 학습 그래프 생성 코드 | 아래 실행 방법 참고 |
| [reports](reports/) | [프로젝트 설계](reports/PROJECT_PLAN.md), 출처와 검증 기록 | 실제 소스 기준 작성 |
| [reference](reference/) | 제공 PDF와 과제 안내 이미지 | 원본 복사 |

## 발표를 뒷받침하는 원자료

- [학습 그래프 PNG](image/training/v6_adaptation_curve.png), [SVG](image/training/v6_adaptation_curve.svg)
- [실물 시연 1](video/final_demo_01.mp4), [실물 시연 2](video/final_demo_02.mp4)
- [v6 PPO MuJoCo 시뮬레이션 영상](video/mujoco/v6_mujoco_demo_20261128T100440_575507Z/v6_ppo_seed8000.mp4): 30.56초, 1280×720, 25fps, seed 8000의 전체 작업 성공 시연
- [MuJoCo 단계별 요약 이미지](image/mujoco/v6_mujoco_demo_20261128T100440_575507Z/overview.png), [영상 검증 기록](reports/MUJOCO_VIDEO_VALIDATION.md)
- [파일별 원본 경로·크기·SHA-256 검증 기록](data/transfer_manifest.json)
- [v6 학습 원본 CSV](data/existing/v6_training/metrics/progress.csv)
- [기존 최종 정책 평가 7/10 기록](data/existing/v6_preflight/final_8000_eval_10.json)
- [최종 v6의 전체 학습 계보 그래프](image/training/full_history/v6_full_lineage.png): v5 400,000 + v6 200,704스텝
- [v5 전체 학습 그래프](image/training/full_history/v5_full_training.png), [모든 버전의 보상](image/training/full_history/all_versions_returns.png)·[성공률](image/training/full_history/all_versions_success_rates.png)
- [Policy·Value·PPO 진단 그래프](image/training/full_history/ppo_optimization_metrics.png), [State·Reward·Policy·Value 및 설정 가이드](reports/RL_TRAINING_GUIDE.md)
- [MuJoCo와 실물 제어 차이](reports/SIM_TO_REAL_CONTROL.md), [설명 이미지](image/explanations/sim_real_control_comparison.png), [PPO 구조 이미지](image/explanations/ppo_state_policy_value.png)

## 전체 학습 기록과 설명 자료

v0~v6의 학습 8개 회차에서 기존 로그를 수집했다. 중단된 v2 회차도 중단 상태로 표시한다. v5는 1,001,472스텝까지 학습했지만, 최종 v6가 이어받은 것은 그중 400,000스텝 체크포인트다. 최종 v6의 계보는 여기에 추가 200,704스텝을 더한 600,704스텝으로 그린다. [학습 목록](reports/training_history_index.json)과 [추가 복사 검증 기록](data/training_history/transfer_manifest.json)을 보관한다.

설정 가이드는 관측 69차원·행동 4차원·보상 항·Actor와 Critic·실제 PPO 설정 및 적용 위치를 설명한다. 시뮬레이션과 실물의 제어 차이 설명에는 코드 근거와 발표 문안을 포함했다. 전체 그래프·설명 그림은 PNG와 SVG로 저장했다.

## 비교 영상과 시뮬레이션 영상

[실물 비교 MP4](video/comparison/mp_control_vs_ppo_hardware.mp4)는 촬영자가 지정한 6월의 기본 `mp_control`과 11월의 `mp_control` + PPO 시나리오 A를 나란히 보여준다. 편집한 48초 동안 물체가 들리는 장면을 기준으로 1배속 재생한다. 물체·초기 배치·카메라가 달라 실물 제어기의 속도와 성공률은 이 영상만으로 정량 비교할 수 없다. [원본과 구간 정보](video/comparison/README.md)

[실물 관절 명령 비교 MP4](video/comparison/mp_control_vs_ppo_robot_commands.mp4)에는 별도 성공 회차에서 전송된 41개 구간의 기준 목표와 PPO 목표를 담았다. [관절 명령 원자료](video/comparison/robot_command_samples.csv)

추가로 **학습된 v6 PPO 모델을 MuJoCo에서 실제 추론하여 실행한 시뮬레이션 영상**을 포함한다. 이 영상에는 MuJoCo 실행임을 표시하고, 물체 인식·집기·운반·배치·복귀를 보여준다. 영상은 `video/mujoco/`, 단계별 이미지는 `image/mujoco/`, 설정·행동·관절 상태·성공 판정·체크섬은 `data/runs/`의 같은 `run_id`로 저장한다.

MuJoCo 정책 시연은 `v6_mujoco_demo_20261128T100440_575507Z` 회차에서 생성·검증했다. 물리 시간 30.50초, 인코딩 영상 30.56초이며, 1,525개 제어 스텝의 기록이 기존 동일 seed 평가와 일치한다. 시연용으로 선택한 성공 회차이며, 다회 평가의 성공률을 대신하지 않는다.

`final_demo_01.mp4`와 `final_demo_02.mp4`는 모두 PPO를 켜고 촬영한 11월 시연이다. 6월의 기본 제어기 원본은 `video/original/KakaoTalk_20260616_151305719.mp4`다. MuJoCo 영벡터 조건에는 환경 내부 기준 경로를 사용한다.

## 실행 방법

현재 호스트에서 검증에 사용하는 Python은 `/home/ktj/omx_train_ws/.venv/bin/python`이다. 모델, 환경 코드, 장면, 입력 로그 및 출력은 이 프로젝트 안에 있다. 다른 컴퓨터에서는 복사된 `source/omx_train_ws/uv.lock`와 `reports/environment_packages.json`을 참고하여 실행 환경을 준비한다. 이 복사본은 전체 과거 작업공간을 대체하는 범용 ROS 배포 패키지가 아니다.

```bash
cd /home/ktj/RL_Project

# 기존 로그에서 학습 그래프 생성
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python scripts/plot_training.py

# 모든 버전의 기록과 v5→v6 학습 계보 그래프 생성
python3 scripts/collect_training_history.py
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python scripts/plot_training_history.py

# 실물 제어 차이와 PPO 구조 설명 이미지 생성
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python scripts/plot_project_explanations.py

# 학습된 v6 PPO의 MuJoCo 동작 영상과 단계별 이미지 생성
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python scripts/record_mujoco_demo.py

# 환경 API 및 2개 시드 × 3개 보정 계수의 실행 확인
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python scripts/evaluate_v6.py --check-env

# 본 평가: 50개 시드 × 3개 보정 계수 = 150 에피소드
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python scripts/evaluate_v6.py --full
```

보정 강도 본 평가 150회를 완료했다. 보정 0.00·0.06·0.12에서 각각 49·49·44회 성공했고, 세 조건이 모두 성공한 배치는 43개였다. [원시 150행](data/runs/v6_full_20261128T102433_207734Z/episodes.csv) · [집계](data/runs/v6_full_20261128T102433_207734Z/summary.json)

평가 폴더에는 조건별 설정 YAML, 개별 CSV·JSONL, 집계 JSON, 모델 해시와 패키지 버전을 저장한다. 세 조건의 초기 배치·대상 ID·관절 상태·관측값 일치를 검사하며, 시간은 시뮬레이션 물리 시간으로 계산한다. 모든 조건에서 성공한 같은 시드만 시간 비교에 사용한다.

## 실험 재현과 검증

정량 집계에는 [공식 실험 폴더](data/runs/ppo_sweep_20261128T103424_115948Z/)에서 학습과 50회 평가를 끝낸 모델만 사용한다. 앞선 중단 실행은 별도 폴더에 보관했다. 체크포인트에서 재개한 8,192스텝의 정책 가중치는 연속 실행과 비트 단위로 일치했다. [재개 검증](data/runs/ppo_sweep_20261128T103424_115948Z/checkpoint_replay_verification.json)

[실험 설정](data/runs/ppo_sweep_20261128T103424_115948Z/plan.json)에는 학습 시드 3개, 평가 시드 50개, 부모 체크포인트 해시와 변경값이 들어 있다. [실험 분석](reports/PPO_PARAMETER_ANALYSIS.md) 마지막 절의 명령으로 보관된 데이터의 표와 그림을 재생성할 수 있다. 처음부터 다시 학습할 때에는 `scripts/run_ppo_sweep.py --workers 4`를 실행한다.

[학습·평가 코드](scripts/run_ppo_sweep.py) · [MuJoCo 환경과 장면](source/omx_train_ws/) · [실물 기본 제어기와 PPO 릴레이 소스](source/robot_packages/) · [원본 과제안](reference/Project.pdf) · [제출 파일 검증](data/runs/ppo_sweep_20261128T103424_115948Z/analysis/delivery_validation.json)

v6는 Gymnasium API로 구성한 고정 베이스 커스텀 MuJoCo 환경이다. 시뮬레이션의 보정 0.00은 내부 기준 경로를 그대로 따르는 실험이다. 실물 기본 `mp_control`의 결과는 촬영본과 ROS 제어 기록에서 확인할 수 있다. [실물과 시뮬레이션 제어 차이](reports/SIM_TO_REAL_CONTROL.md)

기존 v2 비교 결과와 후속 v6 결과에는 서로 다른 환경·정책을 사용했다. 과거 v6의 7/10 평가는 시드 8000~8009, 새 비교 평가는 시드 9000~9049를 사용한다. 이번 설정별 성공률은 MuJoCo 평가값이다. [평가 설계](reports/PROJECT_PLAN.md) · [Gymnasium 커스텀 환경](https://gymnasium.farama.org/introduction/create_custom_env/) · [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
