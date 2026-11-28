# 비교 영상과 MuJoCo 시연 제작 기준

사용자 지정: 강화학습 모델과 기본 룰베이스 `mp_control`을 비교하고, MuJoCo에서 학습된 모델이 동작하는 시뮬레이션 영상도 발표에 포함한다. 모든 결과물은 이 프로젝트 폴더에 저장한다.

## 주 비교 영상

| 항목 | 왼쪽 | 오른쪽 |
|---|---|---|
| 조건 | 룰베이스 기본 mp_control | mp_control + PPO v6 |
| 제어기 | 실제 `mp_control_node` 기본 기준 제어 | 같은 `mp_control` 기준 제어와 학습된 v6 정책 보정 |
| 학습 정책 | 비활성 | `actor.onnx`로 추론 |
| 촬영 장면 | 6월 영상의 긴 상자 집기 | 11월 영상 시나리오 A의 파란 블록 집기 |

실물 배포 코드에서 확인한 RL 경로는 `source/robot_packages/omx_turtlebot3_runtime/launch/ros_policy_pick_place.launch.py`와 `source/robot_packages/omx_turtlebot3_control_cpp/src/ros_policy_relay.cpp`이다. 룰베이스 원본은 `source/robot_packages/mp_control/`이다. 두 촬영본은 물체와 구도가 다르며, 해당 영상과 시각이 일치하는 관절 로그는 확인되지 않았다. 관절 보정량은 아래의 별도 실물 로그에서 측정했다.

[실물 비교 영상](../video/comparison/mp_control_vs_ppo_hardware.mp4)을 촬영자가 지정한 원본으로 편집했다. 6월의 기본 `mp_control`과 11월의 PPO 시나리오 A를 물체가 들리는 장면에 맞춰 1배속으로 재생한다. 왼쪽은 세로로 긴 상자, 오른쪽은 파란 블록이다. 물체와 초기 배치, 카메라가 달라 실물의 처리 시간 차이를 정책 효과로 계산할 수 없다. 두 11월 카카오톡 파일은 모두 PPO 시연이다. [원본·구간·시간축·유튜브 링크](../video/comparison/README.md)

[실물 명령 로그 영상](../video/comparison/mp_control_vs_ppo_robot_commands.mp4)은 11월 23일의 별도 성공 회차에서 실제 전송한 구간의 기준값과 보정 후 목표값을 비교한다. 기록된 82회 추론 중 41개를 전송했다. 전송한 관절 목표의 마지막 점에서 최대 1.440 mrad 차이를 관찰했다. [관절별 측정값](../video/comparison/robot_command_samples.csv)

## 추가 MuJoCo 정책 시연

`scripts/record_mujoco_demo.py`는 복사된 최종 v6 정책을 불러 실제 MuJoCo 물리 환경에서 추론하고, 전체 에피소드를 녹화한다. 정책 경로·설정·소스 해시, seed, 매 스텝의 행동·관절·보상, 최종 환경 판정과 영상 프레임 시각을 남긴다. 렌더링은 물리 제어 주기 0.02초를 유지하고, 두 스텝마다 영상 프레임을 저장하여 25fps의 1배속으로 만든다. 마지막 프레임의 반올림 오차는 2프레임 이내로 검증한다.

- 영상: `video/mujoco/<run_id>/v6_ppo_seed8000.mp4`
- 이미지: `image/mujoco/<run_id>/`
- 원시 결과·프레임 시각·로그·설정·체크섬: `data/runs/<run_id>/`

기본 seed 8000은 이미 성공을 관찰한 시연용 에피소드다. 성공률은 별도 다회 평가로 계산한다. 영상에 MuJoCo와 학습된 residual PPO임을 표시한다. 정책 관측은 마커 모서리 투영과 PnP 대리 센서를 이용하며, 실제 카메라 검출기 성능을 검증하는 영상으로 설명하지 않는다.

`evaluate_v6.py`의 `residual_scale=0` 실험은 MuJoCo 환경 내부의 기준 경로를 사용하는 보정 기여도 실험이다. 이것만으로 ROS `mp_control_node`를 실행한 기준 영상이 확보된 것으로 간주하지 않는다.

## 발표에서 제어 차이를 설명하는 위치

MuJoCo 영상 다음에 [제어 차이 설명](SIM_TO_REAL_CONTROL.md)과 [요약 그림](../image/explanations/sim_real_control_comparison.png)을 넣는다. 기준 경로·PPO 보정 적용 시점·ROS trajectory·관측 슬롯의 차이를 설명한다. 두 환경의 영상 시간을 직접 비교한 값을 정책 기여도로 해석하지 않는다.

## 새로 학습한 두 정책을 같은 배치에서 재생한 영상

학습 시드 642, 평가 배치 9000에서 기본 PPO는 21.72초에 목표 관측 만료로 멈췄다. 학습률을 0.00015에서 0.00030으로 높인 모델은 28.92초에 배치와 복귀를 마쳤다. 두 모델의 물체 배치·목표·초기 관절·관측 해시와 카메라를 맞춰 재생했고, 각 모델의 최종 판정·물리 시간·누적 보상이 원래 평가와 일치했다. 기본 정책의 접근 단계 체류 시간은 15.22초, 변경한 정책은 3.46초였다. 15초 만료 기준은 마지막으로 목표를 관측한 시각부터 계산한다.

이 영상은 두 정책의 결과가 갈린 첫 배치를 보여준다. PPT 16장에 내장했다. 화면 하단의 두 시계는 물리 시간이고, 먼저 종료한 모델은 마지막 장면을 유지한다. 프레임 749개를 H.264로 인코딩해 25fps, 29.96초로 저장하고 전체 디코딩을 확인했다. [두 정책의 동영상](../video/mujoco/ppo_sweep_20261128T103424_115948Z/ppo_setting_case.mp4) · [대표 프레임](../image/mujoco/ppo_sweep_20261128T103424_115948Z/ppo_setting_case.png) · [영상·정책·배치 검증](../data/runs/ppo_sweep_20261128T103424_115948Z/analysis/case_video.json)
