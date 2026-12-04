# Gymnasium 1.3.0 · OMX 로봇팔 선반 실험

이 폴더는 2026년 11월 28일 진행한 OMX/TurtleBot3 실험의 Gymnasium 제출본이다. 같은 선반 배치를 사용하는 4개 PPO 설정과 3개 학습 시드의 정책·학습 로그·평가·발표 자료를 포함한다.

| 자료 | 내용 |
|---|---|
| [발표용 PowerPoint](ppt/OMX_Gymnasium_실험결과.pptx) · [슬라이드 안내](ppt/발표_구성.md) | Gymnasium으로 수행한 수업 프로젝트와 실물 시연 |
| [설정별 평가와 분석](reports/PPO_PARAMETER_ANALYSIS.md) · [설정 방법](reports/RL_TRAINING_GUIDE.md) | 상태·행동·보상·정책·가치 함수와 PPO 실험 |
| [기존 12개 정책과 원자료](data/runs/ppo_sweep_20261128T103424_115948Z/) · [보정 계수 평가](data/runs/v6_full_20261128T102433_207734Z/) | 체크포인트, 학습 로그, 600회 평가와 보정 강도 150회 |
| [설정별 전체 학습 곡선](image/parameter_study/ppo_sweep_20261128T103424_115948Z/training_curves.png) · [이전 버전을 포함한 학습 이력](image/training/full_history/) | Gymnasium 학습 기록에서 계산한 그래프 |
| [MuJoCo 성공 시연](video/mujoco/v6_mujoco_demo_20261128T100440_575507Z/v6_ppo_seed8000.mp4) · [두 정책의 시뮬레이션 비교](video/mujoco/ppo_sweep_20261128T103424_115948Z/ppo_setting_case.mp4) · [실물 제어기 비교](video/comparison/mp_control_vs_ppo_hardware.mp4) | Gymnasium에서 렌더링한 MuJoCo 영상과 운영자가 확인한 공통 실물 기록 |

## 환경과 로봇

MuJoCo 3.10.0에서 물리를 2 ms씩 적분하고 20 ms마다 팔에 새 목표를 적용했다. 보관한 Python 실행 환경은 3.11.15이며 로봇 워크스페이스는 ROS 2 Humble을 사용한다. [장비·소프트웨어 기록](source/omx_train_ws/runtime.json) · [시뮬레이터 제어·감지 설정](source/omx_train_ws/configs/omx_turtlebot3_v6.yaml)

[Gymnasium 환경 구현](source/omx_train_ws/envs/) · [MJCF 장면과 메시](source/omx_train_ws/assets/mjcf/omx_turtlebot3_v6/) · [URDF·Xacro·카메라 보정](source/omx_train_ws/assets/mjcf/omx_turtlebot3_v6/source/) · [ROS 로봇 패키지](source/robot_packages/) · [로봇 소스 이력](source/robot_provenance.json)

[Gymnasium 설치 파일](source/gymnasium/wheels/) · [기존 프로젝트 의존성 잠금 파일](source/omx_train_ws/uv.lock) · [실행 패키지 목록](source/omx_train_ws/python-packages.txt) · [환경 단독 실행 확인](reports/environment_smoke.json) · [파일 체크섬](SHA256SUMS)

이 폴더에서 다음 명령을 실행한다. 별도 컴퓨터에서는 Python 3.11과 [학습 의존성](source/omx_train_ws/requirements-train.txt)을 사용한다.

```bash
/home/ktj/omx_train_ws/.venv/bin/python scripts/inspect_omx_env.py --seed 9000 --steps 5
/home/ktj/omx_train_ws/.venv/bin/python scripts/replay_omx_policy.py --condition gamma_low --training-seed 642 --layout 9000
/home/ktj/omx_train_ws/.venv/bin/python scripts/run_ppo_sweep.py --workers 4
/home/ktj/omx_train_ws/.venv/bin/python scripts/evaluate_v6.py --full
```
