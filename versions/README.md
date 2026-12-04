# OMX 로봇팔 실험 자료

| 폴더 | 열어볼 자료 |
|---|---|
| [OpenAI Gym 0.26.2](openai_gym/README.md) | 원본 `gym.make("OMXShelf-v0")`로 다시 학습·평가한 모델, 장면, 영상과 발표 |
| [Gymnasium 1.3.0](gymnasium/README.md) | 이전에 실행한 Gymnasium 환경, 모델, 평가와 발표 |
| [두 버전 비교](comparison/README.md) | 환경 설정과 배치를 고정한 뒤 두 실행의 600개 결과를 짝지어 대조한 표 |

각 배포 폴더의 `source/omx_train_ws`에는 해당 시뮬레이터가 있고, `source/robot_packages`에는 실제 로봇 소스가 있다. 두 버전에서 공통으로 사용한 v5 초기 가중치와 촬영 당시의 실물 영상도 각 폴더에 포함했다.

두 폴더의 시뮬레이션 자산 31개 파일 및 ROS 로봇 소스 2,217개 파일의 해시가 각각 일치한다. 저장 정책은 각 버전의 환경 패키지만 불러와 같은 배치에서 재생했다. [환경·로봇·발표 파일 검증 기록](comparison/release_validation.json)
