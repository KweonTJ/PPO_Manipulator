# State, reward, policy, value와 PPO 설정 방법

배포한 v6 모델을 예로 들어 관측·보상·정책·가치 함수와 설정 위치를 설명한다. 같은 부모 모델에서 학습률, 할인율, 엔트로피 계수를 바꾼 실험은 설정마다 세 개의 학습 시드와 같은 50개 평가 배치를 사용한다. [설정별 실험 분석](PPO_PARAMETER_ANALYSIS.md) · [12개 모델의 설정과 원시 기록](../data/runs/ppo_sweep_20261128T103424_115948Z/)

## 전체 학습 그래프를 보는 방법

| 자료 | 해석 |
|---|---|
| [최종 v6의 전체 계보](../image/training/full_history/v6_full_lineage.png) | v5 처음부터 400,000스텝까지와 v6 추가 200,704스텝. 총 600,704스텝의 계보 |
| [v5 전체 학습](../image/training/full_history/v5_full_training.png) | v5는 자체적으로 1,001,472스텝까지 계속 학습. 400,000 이후 구간은 최종 v6의 부모 학습에 더하지 않음 |
| [모든 버전의 보상](../image/training/full_history/all_versions_returns.png) | 기본 버전부터 v6까지 보관된 8개 실행. 중단된 v2 실행도 포함 |
| [모든 버전의 학습 성공률](../image/training/full_history/all_versions_success_rates.png) | 각 실행의 학습 중 통계. 독립 평가 성공률과 구분 |
| [PPO 정책·가치함수 진단](../image/training/full_history/ppo_optimization_metrics.png) | policy loss, value loss, entropy loss, explained variance, KL, clip fraction |

그래프와 같은 이름의 SVG도 함께 저장했다. [전체 계보 그래프의 CSV](../image/training/full_history/v6_full_lineage_metrics.csv), [학습 목록](training_history_index.json), [복사 검증 기록](../data/training_history/transfer_manifest.json)을 보관한다.

전체 계보는 부모 ZIP 내부의 `num_timesteps=400000`과 v6 메타데이터의 부모 SHA-256을 확인해 구성했다. v5 로그는 2,048스텝 간격이라 부모 구간의 마지막 보상 기록은 399,360스텝이다. 400,000스텝 값을 임의로 보간하지 않았다. v5에서 v6로 넘어가면 속도 프로파일과 통계 버퍼가 달라지므로 그래프 선을 이어 붙이지 않고 경계를 표시했다.

버전별 환경은 관측·행동 차원과 과제 조건이 다르다. 버전별 보상 수치를 그대로 순위로 해석하지 않는다. 여기의 `omx_turtlebot3_v2` 학습 기록과 `data/existing/v2_reference`의 과거 팔 제어 비교 자료도 구분한다.

새로 학습한 12개 모델의 [보상·성공률·정책 갱신 전체 곡선](../image/parameter_study/ppo_sweep_20261128T103424_115948Z/training_curves.png)과 [Actor·Critic 손실과 설명 분산](../image/parameter_study/ppo_sweep_20261128T103424_115948Z/ppo_loss_curves.png)은 네 설정을 같은 학습 스텝에서 비교한다.

## 각 용어의 역할

| 용어 | 뜻 | 이 프로젝트에서의 형태 | 설정·학습 위치 |
|---|---|---|---|
| State / observation | 행동 결정에 사용하는 현재 정보 | 정책은 전체 물리 상태 대신 69차원 관측을 받음 | 환경의 `_observation()`과 `observation_space` |
| Action | 정책이 고르는 제어 입력 | 4개 관절의 정규화된 보정 행동 | 환경 `action_space`, 보정 계수와 제어 식 |
| Reward | 한 스텝 행동에 대한 학습 점수 | 오차 감소·단계 진전·성공 보상과 행동·실패 비용 | 환경의 `_arm_step()` |
| Policy / Actor | 관측에서 행동 분포를 만드는 함수 `π(a|o)` | 69 → 128 → 128 → 4, 은닉 활성화 Tanh | 네트워크 구조는 설정, 가중치는 PPO로 학습 |
| Value / Critic | 현재 관측에서 앞으로 받을 할인 누적 보상의 기대값 추정 `V(o)` | 69 → 128 → 128 → 1, Actor와 별도 MLP | 구조·손실 계수는 설정, 예측값은 학습 |
| Hyperparameter | 학습 과정과 모델 구조를 정하는 값 | 학습률, 할인율, rollout 길이, batch, epoch 등 | PPO 생성·불러오기 인자와 환경 설정 |

State, reward, policy, value를 모두 같은 종류의 하이퍼파라미터로 취급하면 혼동이 생긴다. 관측·행동·보상은 문제 설계이고, 정책과 가치함수의 가중치는 학습 결과다. 학습률이나 은닉층 크기 등이 사람이 정하는 설정이다.

## 관측 69차원의 실제 구성

| 인덱스, 0부터 | 내용 | 차원 |
|---|---|---|
| 0–3 | 관절 위치 | 4 |
| 4–7 | 관절 속도 × 0.1 | 4 |
| 8–9 | 그리퍼 위치 | 2 |
| 10–12 | EEF 위치 | 3 |
| 13–16 | 현재 목표 관절 위치 | 4 |
| 17–25 | 작업 단계 one-hot | 9 |
| 26 | 경유점 진행률 | 1 |
| 27–32 | 관측된 물체 두 개의 위치 | 6 |
| 33–34 | 관측 유효 여부 | 2 |
| 35–36 | 선택한 물체 one-hot | 2 |
| 37–39 | 선택 물체 위치 | 3 |
| 40–42 | 선택 물체와 EEF 위치 차이 | 3 |
| 43–45 | 배치 목표 위치 | 3 |
| 46–47 | 양쪽 손가락 접촉·적재면 접촉 | 2 |
| 48–51 | 이전 행동 | 4 |
| 52–59 | 물체 자세 quaternion | 8 |
| 60–61 | PnP 재투영 오차 | 2 |
| 62 | 마지막 경로 계획 후 시간, 최대 40초 | 1 |
| 63–64 | 인식 단계 one-hot | 2 |
| 65–66 | 현재 보이는지 여부 | 2 |
| 67–68 | 물체별 관측 age / 40 | 2 |

관측을 바꿀 때는 학습과 배포의 순서·단위·정규화도 같이 바꿔야 한다. 같은 69차원이어도 의미가 바뀌면 호환되는 입력이 아니다. 차원이나 네트워크 구조를 바꾸면 기존 체크포인트를 그대로 불러올 수 없을 수 있다. 현재 ROS 관측에서 시뮬레이션과 다른 슬롯은 [제어 차이 설명](SIM_TO_REAL_CONTROL.md)에 정리했다.

관측 하나를 추가할 때는 `OmxTurtlebot3V5Env.OBS_FIELDS`의 항목과 `_observation()`에서 이어 붙이는 배열을 같은 순서로 고친다. 환경은 각 항목의 길이 합으로 `observation_space`를 만든다. 예를 들어 마커 관측 경과 시간을 입력할 때는 초 단위 값과 정책에 넘기는 정규화 값의 관계를 기록한다. 현재 실물 릴레이는 유한한 69개 값만 수신하므로 입력 차원을 바꾼 모델을 실물에 이식하려면 관측 생성기·릴레이·ONNX 입력 명세에도 같은 변경을 반영해야 한다. [환경 코드](../source/omx_train_ws/envs/omx_turtlebot3_v5_env.py) · [실물 릴레이](../source/robot_packages/omx_turtlebot3_control_cpp/src/ros_policy_relay.cpp)

## 보상 설계와 읽는 방법

v6가 사용하는 기본 보상은 다음과 같다.

```text
r = 5 × (이전 관절 오차 - 현재 관절 오차)
    - 0.005
    - 0.003 × ||action||²
    - 0.002 × ||action - previous_action||²
```

추가로 경유점 진전에 +1, 일반 단계 완료에 +8, 전체 성공에 +50을 준다. 충돌·낙하·회전 중 높이 이탈 등은 -15, 비유한 물리는 -20, 시간 초과는 -5이며 일부 조기 종료 분기는 별도의 -20을 반환한다. 상세 조건과 중첩 우선순위는 환경 소스가 기준이다.

이 구성은 목표로 가까워지는 행동에 점수를 주고, 행동 크기·급변·긴 소요 시간을 비용으로 둔다. 성공과 안전 조건은 최종 결과에도 반영한다. 보상 계수를 바꿀 때는 각 항의 실제 크기를 로그로 확인하고, 성공률과 실패 종류를 함께 본다. 누적 보상이 높아져도 배치 성공이 늘었다고 바로 결론 내릴 수 없다.

현재 비용은 보정 계수 적용 전 행동에 걸린다. 0.00의 영벡터 기준 제어와 PPO 비교에서 평균 보상은 이 비용 차이도 포함한다. `rollout/ep_rew_mean`은 한 에피소드 보상을 단순 합한 값들의 이동 평균이며, Critic의 할인 미래 보상 추정값과 동일하지 않다.

계수를 고를 때는 한 스텝에서 각 항이 실제로 얼마인지 계산해 볼 수 있다. 목표 오차가 그대로이고 이벤트도 없을 때, 직전 행동이 영벡터이고 이번 행동이 `[1, 0, 0, 0]`이면 보상은 −0.005 − 0.003 − 0.002 = −0.010이다. 같은 조건에서 이번 행동도 영벡터면 −0.005다. 보상식을 바꾼 실험을 서로 비교할 때는 동일한 판정 기준의 전체 작업 성공률과 시간도 함께 기록한다.

## Policy와 Value가 학습되는 과정

Actor는 관측을 받아 4차원 Gaussian 행동 분포를 만든다. 학습 중에는 분포에서 행동을 뽑아 경험을 수집한다. 현재 시연·평가는 결정론적으로 평균 행동을 사용하고 행동 공간 범위로 클립한다. 은닉층의 Tanh와 출력 행동 범위 제한은 구분해야 한다. 저장 모델의 `squash_output`은 false다.

Critic은 관측마다 숫자 하나를 출력한다. 이 값은 성공 확률이 아니라 앞으로 받을 할인 보상의 추정이다. PPO는 실제 rollout 보상과 Critic 예측으로 GAE advantage를 계산하고, 예상보다 좋았던 행동의 확률을 높이는 방향으로 Actor를 갱신한다. Critic은 rollout에서 만든 return target에 맞춰 학습한다. 실물 ONNX export는 행동을 만드는 Actor이며 Critic이 모터 명령을 생성하지 않는다. [SB3 정책 네트워크 설명](https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html), [PPO 논문](https://arxiv.org/abs/1707.06347).

이 구현에서 최소화하는 손실은 `policy_loss + ent_coef × entropy_loss + vf_coef × value_loss`이다. Actor가 어떤 평균 행동을 낼지와 Critic이 미래 보상을 얼마나 잘 예측하는지는 각각 다른 출력과 손실을 갖는다. 새 네트워크를 구성할 때 `policy_kwargs.net_arch`의 층 크기를 정하고, Critic 오차의 학습 비중은 `vf_coef`로 정한다. 이번 실험에서 은닉층과 `vf_coef=0.5`는 공통값이었다. [정책과 가치 모델의 실제 사양](ppo_model_spec.json) · [SB3 PPO 구현](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/ppo/ppo.html)

## 실제 하이퍼파라미터와 설정 의미

| 항목 | v5 시작 학습 | v6 추가 학습 | 설정 의미와 조정할 때 볼 것 |
|---|---|---|---|
| learning_rate | 0.0003 | 0.00015 | 한 번의 가중치 갱신 크기. 불안정·과도한 KL이면 낮추는 실험을 고려 |
| gamma | 0.995 | 0.995 | 미래 보상의 할인. 에피소드 시간과 지연 보상 길이를 함께 고려 |
| gae_lambda | 0.95 | 0.95 | advantage 추정에서 편향·분산의 절충 |
| clip_range | 0.2 | 0.2 | 확률비의 clipped 목적함수 범위. 행동 보정 계수 0.12와 다른 개념 |
| n_envs | 4 | 4 | 동시에 경험을 모으는 환경 수 |
| n_steps | 512 | 512 | 각 환경에서 한 rollout 동안 모으는 스텝 수 |
| batch_size | 256 | 256 | 한 미니배치의 샘플 수 |
| n_epochs | 5 | 5 | 같은 rollout을 다시 사용하는 학습 횟수 |
| ent_coef | 0.002 | 0.002 | 탐색을 유지하는 entropy 항의 비중 |
| vf_coef | 0.5 | 0.5 | Critic 손실의 비중. 저장 모델에서 확인한 기본값 |
| max_grad_norm | 0.5 | 0.5 | gradient norm 클리핑. 저장 모델에서 확인한 기본값 |
| 은닉층 | [128,128] | [128,128] | Actor와 Critic 각각 두 층. 활성화 Tanh |
| 학습 seed | 542 | 642 | 재현용 난수 설정. 평가 seed와 별도로 관리 |
| 실행 장치 | CPU | CPU | 실제 학습 메타데이터 기준 |

이 설정에서 rollout은 `4 × 512 = 2,048` transition이다. batch 256이므로 epoch당 미니배치 8개, epoch 5개로 rollout당 미니배치 갱신 40회가 된다. 요청한 추가 학습 200,000스텝도 완전한 rollout 단위로 수집하면서 200,704스텝까지 실행됐다. 부모 단계의 학습량과 추가 학습량은 따로 기록한다.

제어 주기로 할인율을 해석할 수 있다. `k`스텝 뒤 보상의 가중치는 `γᵏ`다. 1스텝이 0.02초일 때 2초 뒤 보상의 가중치는 γ=0.995에서 0.606, γ=0.98에서 0.133이다. 보상 가중치가 절반이 되는 물리 시간은 각각 약 2.77초와 0.69초다. 각 환경의 512스텝 rollout은 10.24초 분량의 전이이며, 경계에서 에피소드가 계속되면 Critic의 가치 추정을 다음 보상의 추정에 사용한다.

같은 부모 가중치에서 학습률 0.00015와 0.00030을 직접 비교했다. 각 설정으로 세 번씩 다시 학습한 뒤 평가 성공률과 근사 KL, clip 비율을 함께 계산했다. [실험 분석](PPO_PARAMETER_ANALYSIS.md) · [PPO 설정의 공식 정의](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html#parameters)

## 그래프별 확인 항목

| 그래프·로그 | 의미 | 해석할 때 주의할 점 |
|---|---|---|
| episode return | 학습 중 평균 에피소드 누적 보상 | 보상 설계·행동 비용·에피소드 길이가 함께 반영됨 |
| success_rate | 최근 학습 에피소드들의 성공 비율 | 별도 seed의 평가 성공률과 구분 |
| ep_len_mean | 평균 에피소드 길이 | 실패로 일찍 끝나도 짧아지므로 성공률과 함께 확인 |
| policy_gradient_loss | Actor 목적함수에서 계산한 로그 값 | 낮을수록 정확하다는 분류 모델 accuracy 해석을 적용하지 않음 |
| value_loss | return target과 Critic 예측의 오차 | 보상 스케일에 민감. 절대값만으로 다른 버전을 비교하지 않음 |
| explained_variance | 가치 예측의 설명력 | 1에 가까울수록 좋고, 0은 상수 예측과 비슷한 설명력. 음수도 가능 |
| entropy_loss | 정책 분포의 entropy 관련 손실 | SB3 부호를 확인. 성공률과 같은 의미가 아님 |
| approx_kl / clip_fraction | 정책 갱신의 변화 크기·클립 정도 | 급증하면 학습률·epoch 등과 함께 점검 |

학습 보상이나 value loss가 단조롭게 좋아져야 하는 것은 아니다. 본 과제의 결론에는 별도 seed에서의 작업 성공률·공통 성공 시간·실패 원인을 함께 사용한다. 실제 설치된 SB3 2.9.0의 학습·로그 코드를 확인했고, 학습 손실 로그가 rollout 행과 완전히 같은 시점의 정책 상태를 뜻한다고 가정하지 않는다.

## 설정을 바꾸는 실제 순서

초기부터 학습 성공률이 높은 이유도 설명한다. 이 환경은 룰베이스 기준 경로가 전체 작업 절차를 제공하고, PPO는 제한된 보정을 학습한다. 높은 초기 성공률을 PPO가 모든 집기 절차를 처음부터 배운 증거로 해석하지 않는다. 보정의 기여도는 별도의 기준 제어 비교로 확인한다.

1. 현재 관측·행동·보상과 성공 기준을 먼저 고정하고 기준 결과를 저장한다.
2. 실험별 config 사본과 고유 run_id를 만들고 한 번에 바꾸는 값을 기록한다. 학습 seed와 고정된 평가 seed 목록을 보관한다.
3. 보상 계수는 현재 환경 Python 코드, 제어 주기·보정 계수는 환경 YAML, PPO 설정은 학습 생성자 또는 불러오기 인자에서 관리한다.
4. 설정 파일만 보고 적용됐다고 판단하지 않고, 학습 시작 시 실제 모델의 `learning_rate`, `gamma`, `n_steps` 등과 네트워크를 저장한다.
5. 같은 평가 조건으로 성공률·시간·실패를 비교한다. 튜닝을 반복할 때는 튜닝에 사용한 seed와 최종 평가 seed를 구분한다.

원본 학습 스크립트의 `--init-model` 경로는 `PPO.load(..., learning_rate=...)`로 **학습률만 명시적으로 덮어쓴다.** 따라서 원본 환경 YAML에서 `gamma`, `batch_size`, `n_steps`를 수정해도 체크포인트의 값으로 학습할 수 있다. 이번 실험의 [학습 진입점](../scripts/run_ppo_sweep.py)은 [실험 설정 JSON](../configs/v6_ppo_sweep.json)의 공통값과 조건별 변경값을 병합해 `PPO.load`에 전달한다. 로드 직후와 평가 직전에 실제 값과 rollout 버퍼의 할인율을 검사한다.

직접 PPO를 구성할 때 아래처럼 인자를 전달할 수 있다. `vec_env`는 준비된 병렬 환경이다. 이어서 학습할 때는 체크포인트와 환경의 관측·행동 차원 및 네트워크 구조가 맞아야 한다.

```python
ppo_args = dict(
    learning_rate=1.5e-4, gamma=0.995, gae_lambda=0.95,
    n_steps=512, batch_size=256, n_epochs=5,
    clip_range=0.2, ent_coef=0.002, vf_coef=0.5,
    max_grad_norm=0.5, device="cpu",
)
# 처음부터 학습
model = PPO("MlpPolicy", vec_env,
            policy_kwargs=dict(net_arch=[128, 128]), **ppo_args)
# 또는 호환 체크포인트에서 이어 학습
model = PPO.load(checkpoint_path, env=vec_env, **ppo_args)
print(model.learning_rate, model.gamma, model.n_steps, model.policy)
```

```bash
cd /home/ktj/RL_Project
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python \
  scripts/run_ppo_sweep.py --workers 4
```

학습 로그와 그림만 추가 정리하려면 다음을 실행한다.

```bash
python3 scripts/collect_training_history.py
PYTHONDONTWRITEBYTECODE=1 /home/ktj/omx_train_ws/.venv/bin/python scripts/plot_training_history.py
```

근거: [v6 환경 설정](../source/omx_train_ws/configs/omx_turtlebot3_v6.yaml), [학습 진입점](../source/omx_train_ws/train/train_omx_turtlebot3_v6.py), [v5 환경 보상·관측](../source/omx_train_ws/envs/omx_turtlebot3_v5_env.py), [관측 슬롯](../data/existing/v6_export/manifest.json), [저장 모델 설정 검사](ppo_model_spec.json), [학습 계보](training_history_index.json).
