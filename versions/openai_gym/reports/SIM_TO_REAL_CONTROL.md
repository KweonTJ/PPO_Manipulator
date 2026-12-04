# MuJoCo와 실물에서 팔 제어가 다른 이유

여기서 실물과 비교한 가중치는 촬영 때 배포한 기존 v6 체크포인트다. 이번 OpenAI Gym 시연에는 할인율 0.98로 추가 학습한 정책을 사용했고, 그 정책의 성공률과 소요 시간은 MuJoCo에서 측정했다. [새 정책의 평가 결과](OPENAI_GYM_OMX.md)

확인일: 2026-11-28. 설명 대상은 현재 보관한 MuJoCo v6 환경과, 실물 성공 기록에서 사용하는 `ros_policy_pick_place.launch.py` / `ros_policy_relay_cpp` 배포 경로다. 같은 저장소의 다른 직접 제어 노드까지 모두 같은 방식이라고 일반화하지 않는다.

## 발표에서 전달할 핵심

**같은 v6 정책 가중치를 사용하지만, 기준 경로를 만드는 방법과 정책 보정을 명령에 반영하는 방법이 다르다.** 따라서 영상에서 팔이 접히는 모양, 이동 경로, 구간별 속도가 달라질 수 있다. 일반적인 시뮬레이터 물리 오차와 함께, 이 프로젝트의 구체적인 제어 구현 차이를 설명해야 한다.

| 항목 | MuJoCo 학습·시연 | 실물 ROS 배포 |
|---|---|---|
| 기준 경로 | 물체 위치에서 IK로 집기·수직 들기·몸쪽 후퇴·운반·배치 경유점 생성 | 실물 `mp_control` 기준 경로와 저장된 집기 관절 자세 사용 |
| 들기·내리기 | `lift → pre → outside → carry` 경유점 후 적재면 위 경유점으로 전개 | 성공 구성은 joint2를 -0.55 rad 들어 올리고 joint4를 연동. 별도 joint3 안쪽 접기는 0. 회전 후 집기 때 측정한 joint2·3·4 자세를 복원 |
| PPO 보정 | 20 ms마다 기준 증분에 보정 행동을 더해 다음 관절 목표를 누적 갱신 | 수신한 기준 trajectory 구간의 목표 위치에 제한된 보정 오프셋을 더함. 유사 경로의 재전송 간격도 제한 |
| 명령 실행 | 위치 서보 모델과 2 ms 물리 적분 10회 | 시간 지정 ROS trajectory, 실제 관절 제어기와 모터, 관절 피드백 |
| 관측 | 합성 마커 모서리/PnP 대리 센서, 물리 접촉 비트, 환경 내부 단계·경유점 | 실제 카메라 ArUco와 관절 피드백, `mp_control` 상태문에서 단계 추정. 현재 ROS observer는 접촉 비트 두 개를 false로 전달 |
| 좌표·제한 | MuJoCo 관절과 모델의 동작 범위 | raw joint3 이동량 변환, 실물 인터페이스 관절 범위·전송 속도·입력 유효시간 검사 |

## 왜 실물에 이 구성을 사용했는가

실물 성공 기록에는 기존 하드웨어 드라이버가 OpenCR 통신을 담당하고, `mp_control` 기준 경로에 C++ ONNX relay가 보정을 더한다고 명시돼 있다. 이 배포 구성은 이미 사용하는 하드웨어 인터페이스와 실물 동작 경로를 재사용하면서 학습된 보정을 연결한다. **기존 실물 제어와의 연결을 위해 별도 실행 경로를 사용한 구조**로 설명할 수 있다. 이는 코드와 검증 기록에서 확인한 구성에 대한 해석이며, 모든 개발 당시 의사결정을 기록한 문서가 있다는 뜻은 아니다.

MuJoCo에서는 물체·관절·접촉을 시뮬레이터에서 계산할 수 있다. 실물에는 카메라 좌표와 관절 명령 인터페이스, 시간 지정 경로와 피드백을 연결해야 한다. 현재 배포는 시뮬레이션의 전체 제어 루프를 동일하게 옮긴 구성과 차이가 있다.

## 실제 코드에서 확인한 차이

MuJoCo에서는 다음 식으로 관절 목표를 갱신한다.

```text
reference = (goal - arm_target) / max(joint_step, max_abs(goal - arm_target))
delta = joint_step * clip(reference + residual_scale * action, -1, 1)
arm_target = clip(arm_target + delta, joint_limits)
```

v6는 일반 이동에서 `joint_step`을 1.2배로 하고 보정 계수를 나누어 절대 보정 범위를 보존한다. 정밀 구간은 기존 속도다. 실제 시연 스크립트는 이 환경에 0.02초마다 정책 행동을 입력한다.

실물 relay에서는 기준 trajectory를 받을 때 정책을 추론하고, 각 점에 다음 오프셋을 적용한다.

```text
command_point = clamp(nominal_point + 0.012 * 0.12 * masked_action, joint_limits)
```

이 식은 기본적으로 구간 목표에 대한 오프셋이다. MuJoCo의 매 스텝 목표 누적 갱신과 같은 식으로 해석하면 안 된다. 또한 목표 변화가 0.01 rad를 넘거나 이전 구간 시간이 지나야 유사 명령을 다시 전송한다. 소스의 50 ms 타이머는 입력 만료 감시이며 고정된 PPO 제어 주기를 증명하지 않는다. ROS observer의 관측 생성 타이머는 50 ms다.

실물 로그의 한 실제 전송에서는 joint4의 기준 목표 `-1.627554`에 행동 `1.0`의 보정 `0.00144 rad`가 더해져 `-1.626114`가 기록됐다. 다음 추론에는 `executed=0`이 있어, 추론 횟수와 실제 전송 횟수가 같지 않음을 확인할 수 있다.

실물 성공 구성에서 `hold_joint4_during_extension`은 false이며, joint4는 들기 동작의 피치 보상에 연동된다. 과거 손목 고정 시험 문서를 최종 성공 구성의 설명으로 사용하지 않는다.

## 가중치와 관측을 구분해서 설명하기

학습 ZIP과 export의 원본 ZIP SHA-256은 `6d8fc7f6607cc49a654dc577260e61947aa9e1b8fe23f6160330c15e0558c8c1`로 일치했다. ONNX의 SHA-256은 `fe3656701f104022872ad804ac120496c4b31de8cf9e7c3a2f94250e4ceef00c`이며, 보관한 실물 actor와 일치했다. export 기록의 973개 벡터 비교에서 최대 절대 출력 오차는 약 `6.56e-7`이다. 이것은 정해진 입력 벡터에서의 추론 일치 검사다.

69차원이라는 입력 형식이 같아도 실제 값과 의미가 완전히 일치하는 것은 아니다. 현재 ROS observer는 경유점 진행률을 0, recognition stage를 0, 양쪽 접촉 비트를 false로 넣는다. 시뮬레이션에서는 실제 환경 단계·경유점·접촉 값이 들어간다. 같은 정책도 다른 관측을 받으면 다른 행동을 낼 수 있으며, 같은 행동이라도 기준 경로와 적용 시점이 다르면 같은 동작을 보장하지 않는다.

## 물리 오차에 관해 말할 수 있는 범위

MuJoCo 장면에는 위치 서보 이득, 힘 제한, 관절 감쇠와 접촉·마찰 값이 설정돼 있다. 실제 모터 응답·통신 지연·부하·백래시·마찰이 이 모델과 다를 가능성도 있다. 하지만 이번 자료에서 이 요인별 기여도를 따로 측정하지 않았으므로, 특정 동작 차이를 전부 백래시나 모터 성능 탓으로 단정하지 않는다.

MuJoCo의 액추에이터와 접촉 모델, ROS의 trajectory 보간은 서로 다른 실행 모델임을 설명하는 공식 근거가 있다. 실제 보간 종류는 명령 필드와 제어기 설정에 따라 달라지므로 이 로봇의 모든 구간을 특정 차수의 spline이라고 단정하지 않는다. [MuJoCo 계산 모델](https://mujoco.readthedocs.io/en/stable/computation/index.html#actuation-model), [ROS 2 Humble trajectory 표현](https://control.ros.org/humble/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html).

## 40초 발표 문안

“MuJoCo와 실제 로봇은 같은 v6 정책을 사용하지만, 팔을 움직이는 기준 경로와 보정 적용 방식이 다릅니다. MuJoCo에서는 IK 경유점을 따라 20밀리초마다 다음 목표를 갱신합니다. 실물에서는 기존 mp_control 경로에 학습된 보정을 더하고, ROS 제어기로 시간 지정 경로를 실행합니다. 특히 들기와 내리기는 실물에서 확인한 관절 자세를 기준으로 구성했습니다. 카메라와 접촉 정보도 완전히 같지 않아 팔의 경로와 속도가 달라집니다. 따라서 이번 실물 결과는 기존 제어에 학습된 보정을 연결한 사례로 설명하고, 두 영상의 시간 차이만으로 정책 성능을 직접 비교하지 않겠습니다.”

## 파일 근거

| 근거 | 파일 |
|---|---|
| MuJoCo 경로·행동 반영·접촉 판정 | [v5 환경](../source/omx_train_ws/envs/omx_turtlebot3_v5_env.py), [v6 속도 처리](../source/omx_train_ws/envs/omx_turtlebot3_v6_env.py) |
| 실물 보정·전송 간격·좌표 변환 | [C++ relay](../source/robot_packages/omx_turtlebot3_control_cpp/src/ros_policy_relay.cpp) |
| 실물 관측 구성 | [ROS observer](../source/robot_packages/omx_turtlebot3_runtime/omx_turtlebot3_runtime/ros_policy_observer.py), [69차원 구성 함수](../source/robot_packages/omx_turtlebot3_runtime/omx_turtlebot3_runtime/core.py) |
| 실물 들기·관절 복원과 성공 설정 | [mp_control 코드](../source/robot_packages/mp_control/src/mp_control_node.cpp), [실물 성공 기록](../source/robot_packages/omx_turtlebot3_control_cpp/docs/robot_validation_20261123_lift.md) |
| 원본 모델과 ONNX 추론 검사 | [export manifest](../data/existing/v6_export/manifest.json) |
| 실제 명령 예시 | [실물 relay 로그](../data/existing/robot_lift_verified/experiments/lift_near_id0_20261123_0320/mission/ros/ros_policy_relay_cpp_8490_1795371598084.log) |

11월 24일 제공 영상의 모든 설정이 11월 23일 검증 회차와 같다는 주장은 하지 않는다. 같은 조건의 `mp_control` 대 PPO 비교는 각각의 설정·로그가 확인된 영상으로 구성한다.
