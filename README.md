# Look At Me — 스마트 노트북 거치대

웹캠으로 얼굴과 손을 인식해 거치대의 높이, 회전, 기울기를 제어하는 5인 팀 프로젝트입니다. 팀장을 맡아 개발 일정을 관리하고, 카메라 영상 인식과 Arduino 명령 연동을 구현했습니다.

## 작동 방식

- **자동 모드**에서 웹캠으로 얼굴을 추적하고 거리와 각도를 기준으로 위치를 조정합니다.
- **제스처 모드**에서 엄지, 손바닥, 주먹 등의 동작으로 거치대를 조작합니다.
- Python 프로그램은 인식 상태를 화면에 표시하고 시리얼 통신으로 Arduino에 명령을 전달합니다.

## 구성 및 실행

1. Arduino IDE에서 [arduino_stand.ino](arduino_stand/arduino_stand.ino)를 열어 보드에 업로드합니다.
2. 웹캠과 Arduino를 연결하고, 실행 환경의 시리얼 포트를 [main.py](python_vision/main.py)에서 확인합니다.
3. 저장소 루트에서 다음 명령을 실행합니다.

```bash
python -m pip install -r python_vision/requirements.txt
python python_vision/main.py
```

하드웨어에는 높이 조절용 N20 모터, 회전용 NEMA17 스텝 모터, 기울기 조절용 MG90S 서보 모터를 사용했습니다.
