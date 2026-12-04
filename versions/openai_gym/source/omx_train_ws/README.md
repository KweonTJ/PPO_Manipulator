# OpenAI Gym용 OMX MuJoCo 환경

`envs/`의 7개 Python 모듈은 선반 과제의 v6 구현과 그 구현이 참조하는 이전 클래스다. v6가 사용하는 기반 클래스의 Gym import를 원본 `gym`으로 바꿨다. 같은 디렉터리의 [v6 YAML](configs/omx_turtlebot3_v6.yaml)과 [scene.xml](assets/mjcf/omx_turtlebot3_v6/scene.xml)이 실제 실행 입력이다.

| 경로 | 보관 내용 |
|---|---|
| [envs](envs/) | 관측, 보상, 작업 단계, 카메라 추정과 제어 |
| [assets/mjcf/omx_turtlebot3_v6/meshes](assets/mjcf/omx_turtlebot3_v6/meshes/) | 팔·그리퍼·차체를 구성하는 STL 메시 |
| [assets/mjcf/omx_turtlebot3_v6/source](assets/mjcf/omx_turtlebot3_v6/source/) | 원본 URDF/Xacro, 선반 형상과 카메라 보정값 |
| [런타임 정보](runtime.json) · [환경 패키지](requirements-env.txt) | Python과 물리 엔진 버전, 환경 실행 의존성 |
| [실물 로봇 ROS 패키지](../robot_packages/) | mp_control, 정책 릴레이, bringup, 하드웨어, 기구 모델과 비전 노드 |

프로젝트 루트의 [실행 예시](../../README.md)에서 환경만 확인하거나 저장된 정책으로 작업 전체를 재생할 수 있다.
