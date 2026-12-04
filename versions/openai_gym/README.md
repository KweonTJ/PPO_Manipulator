# OpenAI Gym 0.26.2 · OMX 로봇팔 선반 실험

TurtleBot3 베이스와 OpenMANIPULATOR-X로 두 선반 물체 중 지정된 하나를 운반차에 놓고 복귀한다. 이 폴더의 물리 환경은 원본 `gym.Env`이며 `gym.make("OMXShelf-v0")`로 실행한다. 기존 v5 400,000스텝 모델을 공통 출발점으로 사용해 여기서 12개 PPO 정책을 새로 학습했다.

| 자료 | 내용 |
|---|---|
| [발표용 PowerPoint](ppt/OMX_OpenAI_Gym_실험결과.pptx) | 문제 정의, 학습, 평가와 실물 제어 설명. 슬라이드 11·13·16에 오프라인 영상 내장 |
| [OpenAI Gym 실험 결과](reports/OPENAI_GYM_OMX.md) · [모델 설정 방법](reports/RL_TRAINING_GUIDE.md) | 평가 600회, 초기 정책 50회, 보정 계수 실험 150회 |
| [재학습한 12개 정책과 학습·평가 원자료](data/runs/openai_gym_omx_20261203T192544_252990Z/) | 각 설정과 학습 시드 폴더에 policy.zip, config.yaml, rollout 로그, evaluation.csv 보관 |
| [네 설정의 학습 그래프](image/parameter_study/openai_gym_omx_20261203T192544_252990Z/training_curves.png) · [사전학습부터 전체 이력](image/openai_gym/training_history.png) | 98개 rollout의 추가 학습과 부모 가중치의 분기점 |
| [로봇팔 성공 시연](video/mujoco/openai_gym_omx_20261203T192544_252990Z/openai_gym_omx.mp4) · [같은 배치의 두 정책](video/mujoco/openai_gym_omx_20261203T192544_252990Z/ppo_setting_case.mp4) | 이 버전에서 저장한 모델로 다시 실행한 MuJoCo 영상 |
| [실물 mp_control과 PPO 비교](video/comparison/mp_control_vs_ppo_hardware.mp4) · [촬영 원본](video/original/) | 운영자가 제어기를 확인한 공통 실물 기록. 12개 재학습 모델의 지표는 시뮬레이션에서 측정 |

## 재현에 필요한 환경과 로봇

MuJoCo 3.10.0에서 물리를 2 ms씩 적분하고 20 ms마다 팔에 새 목표를 적용했다. 학습 PC는 Ubuntu 22.04.5, Intel Core i7-13700H였고 Python 3.11.15에서 CPU로 학습했다. 실물 로봇의 제어 소스는 ROS 2 Humble 기준이다. [실행 환경 기록](source/omx_train_ws/runtime.json)

- [OpenAI Gym 환경 구현](source/omx_train_ws/envs/) · [MuJoCo 장면과 STL 메시](source/omx_train_ws/assets/mjcf/omx_turtlebot3_v6/) · [URDF, Xacro, 카메라 보정 YAML](source/omx_train_ws/assets/mjcf/omx_turtlebot3_v6/source/) · [물리·감지·제어 설정](source/omx_train_ws/configs/omx_turtlebot3_v6.yaml)
- [ROS 로봇 소스](source/robot_packages/) · [가져온 패키지와 원래 로컬 워크스페이스](source/robot_provenance.json) · [MuJoCo와 실물 제어 차이](reports/SIM_TO_REAL_CONTROL.md)
- [Gym 설치 파일](source/openai_gym/wheels/) · [공식 소스와 해시](source/openai_gym/upstream.json) · [환경 의존성](source/omx_train_ws/requirements-env.txt) · [학습 의존성](source/omx_train_ws/requirements-train.txt) · [실행 당시 패키지 전체 목록](source/omx_train_ws/python-packages.txt)
- [학습·평가 시드와 설정](configs/v6_ppo_sweep.json) · [v5 초기 체크포인트](data/training_history/checkpoints/omx_turtlebot3_v5_400000_steps.zip) · [환경 단독 실행 기록](reports/environment_smoke.json) · [파일 체크섬](SHA256SUMS)

## 이 컴퓨터에서 실행

이 폴더를 작업 디렉터리로 사용한다. 첫 명령은 프로젝트에 이미 설치된 과학 계산 환경을 사용해 로봇팔을 5스텝 움직이는 시뮬레이션이다.

```bash
/home/ktj/omx_train_ws/.venv/bin/python scripts/inspect_omx_env.py --seed 9000 --steps 5
/home/ktj/omx_train_ws/.venv/bin/python scripts/replay_omx_policy.py --condition gamma_low --training-seed 642 --layout 9000
/home/ktj/omx_train_ws/.venv/bin/python scripts/run_openai_gym_omx.py --workers 8
/home/ktj/omx_train_ws/.venv/bin/python scripts/evaluate_v6.py --openai-gym --full
```

두 번째 명령은 저장된 Actor만 PyTorch로 읽어 원본 Gym에서 임무를 끝까지 실행하고, 보관한 평가 행과 대조한다. [단독 정책 재생 결과](reports/standalone_policy_replay.json)

다른 컴퓨터에서는 Python 3.11 환경에 `requirements-train.txt`의 패키지를 설치한다. 원본 Gym만 오프라인으로 추가할 때는 `python -m pip install --no-index --no-deps --target .venv/openai_gym_pkgs source/openai_gym/wheels/*.whl`을 사용한다. 환경 단독 실행에는 Gymnasium을 불러오지 않는다. PPO 학습에서는 Stable-Baselines3 2.9.0이 요구하는 입력 형식으로 Box를 변환하고, 실제 reset과 step은 원본 Gym에 전달한다. [환경 등록 코드](scripts/openai_gym_env.py) · [학습기 연결 코드](scripts/ppo_optimizer_env.py)
