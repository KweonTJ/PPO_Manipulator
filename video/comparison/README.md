# 실물 제어기 비교 영상

[실물 촬영 비교 MP4](mp_control_vs_ppo_hardware.mp4)에서 왼쪽은 6월의 기본 `mp_control`, 오른쪽은 11월의 `mp_control` + PPO 시나리오 A다. 촬영자가 제어기와 원본 파일을 지정했다. 물체를 들어 올리는 장면을 약 17초에 맞췄으며 상자와 블록, 로봇 초기 배치, 카메라 구도가 서로 다르다. 영상의 시간은 원본 재생 시간이다.

[6월 원본](../original/KakaoTalk_20260616_151305719.mp4)의 75~121초, [11월 원본](../original/KakaoTalk_20261124_102736920.mp4)의 44~86초를 사용했다. 우측은 원본의 시나리오 A 실물 카메라만 잘라냈다. 두 장면을 1배속으로 재생하고 선택 구간이 끝난 쪽은 마지막 화면을 유지한다. 출력은 1280×720, 25fps, 48초다. [편집 기준과 체크섬](physical_comparison.json) · [기본 제어기 유튜브 촬영본](https://youtu.be/wjoOCyJBLjs)

[실물 명령 비교 MP4](mp_control_vs_ppo_robot_commands.mp4)는 별도의 11월 23일 실험 로그에서 가져왔다. 같은 회차에 기록된 전송 이벤트 41개에서 릴레이 좌표 변환을 거친 기준 목표각과 PPO 보정 후 목표각을 나란히 표시한다. 마지막 궤적점의 최대 보정은 1.440 mrad였다. [이벤트 82개의 원시 수치](robot_command_samples.csv) · [기록 출처](robot_commands.json)
