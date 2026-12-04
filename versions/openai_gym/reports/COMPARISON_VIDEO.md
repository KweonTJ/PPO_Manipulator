# OMX 로봇팔 비교 영상

[실물 mp_control 대 PPO 비교](../video/comparison/mp_control_vs_ppo_hardware.mp4)에서 왼쪽은 6월 기본 mp_control 촬영본, 오른쪽은 11월 mp_control에 기존 v6 PPO 보정을 켠 촬영본이다. 물체와 촬영일이 달라 두 영상은 각 제어기의 시연으로 해석한다. [촬영 원본](../video/original/) · [실물 명령 비교](../video/comparison/mp_control_vs_ppo_robot_commands.mp4) · [MuJoCo와 실물 팔 제어의 차이](SIM_TO_REAL_CONTROL.md)

[OpenAI Gym 성공 시연](../video/mujoco/openai_gym_omx_20261203T192544_252990Z/openai_gym_omx.mp4)은 할인율 0.98, 학습 시드 642, 배치 9000의 재실행이다. 물체를 놓고 시작 자세로 돌아오는 데 29.02초가 걸렸다.

[OpenAI Gym 설정별 비교 영상](../video/mujoco/openai_gym_omx_20261203T192544_252990Z/ppo_setting_case.mp4)은 학습·평가 시드와 카메라를 고정하고 두 PPO 정책을 실행했다. [프레임·결과 대조 기록](../data/runs/openai_gym_omx_20261203T192544_252990Z/analysis/case_video.json)에서 모델 해시, 성공, 물리 시간과 보상을 확인할 수 있다.
