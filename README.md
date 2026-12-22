# air-tmp

overview 카메라로 큐브를 찾아 OMX 로봇 팔을 그 위로 옮기는 프로그램. 다른 저장소에 의존하지 않음.

| 실행 | 하는 일 | 로봇 |
|---|---|---|
| `./calib.py` / `--save` | 마커로 카메라 위치 보정 (검사 / `config.yaml`에 저장) | 안 움직임 |
| `./detect.py` | 큐브와 그릇 좌표 출력, `out/detect.png` 저장 | 안 움직임 |
| `./goto.py --watch` | 관절 각도와 좌표를 계속 표시 | 읽기만 |
| `./goto.py --release` | 토크 풀기 (팔을 받치고) | 처짐 |
| `./sim.py` | 브라우저에서 시뮬 팔과 그리퍼를 직접 조종하고, 카메라와 장면을 정해 `sim.yaml`에, 블럭에 대한 시작 자세를 `config.yaml`에 저장 (화면은 `sim.html`) | 필요 없음 |
| `./gen.py -n 5 --video ~/a.mp4` | `sim.yaml` 설정으로 시뮬 집기 시연을 만들어 `data/`에 저장 | 필요 없음 |
| `./collect.py ~/air-final-dataset -n 500` | 시뮬 집기 시연을 모아 LeRobot 데이터셋으로 저장 | 필요 없음 |
| `./train.py ~/air-final-dataset --out models/grasp_wrist` | grasp 모델 학습 (실시간 그래프: http://127.0.0.1:8766) | 필요 없음 |
| `./evaluate.py models/grasp_w2` | 시뮬에서 집기 성공률 측정 | 필요 없음 |
| `./reach.py` | 전역 카메라 화면에 블럭을 놓아도 되는 곳(초록)과 IK가 안 풀리는 곳(빨강)을 표시 (`out/reach.png`) | 필요 없음 (전역 카메라만) |
| `./goto.py --demo` | `start`를 입력하면 블럭 집기 -> 그릇에 넣기를 계속 반복. 실패하면 홈으로 가면서 다음 블럭을 찾아 바로 이어서 | 필요 |
| `./goto.py --general` | `--demo`와 같지만 블럭을 집을 때마다 그릇을 다시 찾음. 안 보이면 블럭을 쥔 채 홈으로 가서 다시 찾음 | 필요 |
| `./goto.py --debug` | `grasp`에서 모델이 예측할 때마다 내용을 표시하고 1초 기다린 뒤 움직임 (`--demo`와 같이 쓸 수 있음) | 움직임 |
| `./goto.py --dataset` | 실물 시연 모으기: 블럭 위까지 자동, 집기는 리더암으로 조종하며 녹화 (`~/air-real-dataset`) | 필요 (리더암도) |
| `./record.py ~/air-real-dataset --to ~/air-real-lerobot` | 찍은 시연을 LeRobot 데이터셋으로 변환 | 필요 없음 |
| `./held_data.py ~/air-held-dataset -n 4000` | 집었는지 (1 / 0) 판단하는 모델의 학습 영상을 시뮬에서 만듦 | 필요 없음 |
| `./held_train.py ~/air-held-dataset --out models/held_v2` | 그 모델 학습 (작은 MLP, 실시간 그래프) | 필요 없음 |
| `./goto.py --sim` | MuJoCo 창에서 실행 | 필요 없음 |
| `./goto.py` | 실물 이동. `block` = 큐브 윗면 9 cm 위, 3 cm 앞으로, `grasp` = 학습된 모델로 집기, `bowl` = 켤 때 찾아 저장한 그릇 위 자세로 (옮겼으면 `bowl new`) | 움직임 |

- `config.yaml`: 카메라, 보정 결과, 로봇, 속도, 안전 간격, 큐브. `marker.yaml`: 마커 위치
- 좌표: 원점 = 베이스 중심의 테이블 윗면, +x 로봇 정면, +y 로봇 왼쪽, +z 위
- 설치: `./setup.sh` (PC와 Jetson 공용)
- `policy.py`: grasp 모델 실행. 기본 모델 `models/grasp_w2/`는 저장소에 없고 `setup.sh`가 허깅페이스(비공개, 먼저 `.venv/bin/hf auth login`)에서 받음. 로그인 없이 쓰려면 `config.yaml`의 `policy.path`를 저장소에 든 `models/grasp_w1`로 바꿀 것. 둘 다 LeRobot ACT 체크포인트 (손목 카메라만 사용, 시뮬 데이터로만 학습, 약 200 MB). `models/grasp_v3/`는 이전 모델 (지금 코드에서는 안 씀)
- 학습: `collect.py` (시뮬 데이터 만들기) -> `train.py` (학습, 그래프는 `watch.py`) -> `evaluate.py` (시뮬 성공률)
- `grasp`를 실행하면 모델이 본 화면이 `out/grasp_first.png`, `out/grasp.mp4`에 남음
- `robot/model/`: ROBOTIS open_manipulator의 OMX 모델 (LICENSE.ROBOTIS)

## Jetson Orin에서 실행

**JetPack 7.2 이상을 권장.** 아래 절차는 x86 PC에서만 시험했고 Orin 실물에서는 아직 확인하지 않음.

```bash
sudo apt update && sudo apt install -y git curl libegl1 libgl1 v4l-utils ffmpeg
git clone https://github.com/jaehaha/air-tmp.git && cd air-tmp
./setup.sh                 # 마지막 줄에서 모델 실행 장치(cuda / cpu)와 추론 시간 확인
```

1. 로봇 USB와 카메라 2대를 연결. `v4l2-ctl --list-devices`로 번호를 보고 `ffplay /dev/video0`으로 어느 카메라인지 확인한 뒤 `config.yaml`의 `overview.device`, `wrist.device`를 맞춤
2. 카메라나 로봇을 옮겼으면 마커를 놓고 `./calib.py`, 맞으면 `./calib.py --save`
3. `./detect.py`로 블럭과 그릇 확인 (`out/detect.png`)
4. `./goto.py --watch`로 관절 값 확인 후 `./goto.py`

| JetPack | torch | 모델 실행 |
|---|---|---|
| 7.2 이상 (R39, CUDA 13.2) | 2.12.1+cu132 | GPU |
| 6.x (R36, CUDA 12.6) | 2.10.0+cu126 | CPU일 가능성이 큼 (Python 3.12용 Orin 빌드가 없음) |

`calib.py`, `detect.py`, `goto.py`의 이동 명령은 GPU가 필요 없음. 모델을 쓰는 `grasp`만 해당.

### Jetson 문제 해결
- `import torch`에서 `libcudss`, `libnvpl` 오류 (JetPack 7.2): `sudo apt install -y nvpl libcudss0-cuda-13` 후 `./setup.sh` 재실행
- `/dev/video2 영상이 끊겼어요`: 두 카메라가 같은 USB 허브를 써서 대역폭이 모자람 (`sudo dmesg | grep bandwidth`). 다른 USB 컨트롤러의 포트로 옮김. Jetson 개발 키트는 USB-A 포트끼리 내부 허브를 공유할 수 있으니 USB-C 포트도 시도
- 포트 권한 오류: `sudo usermod -aG dialout,video $USER` 후 다시 로그인

## 현재 한계
- `grasp` 모델은 시뮬 데이터로만 학습함 (시뮬 성공률: grasp_w2와 grasp_w3 90%, 600회 / grasp_w1 78%, 300회). 둘은 실물에서 아직 시험하지 않음. grasp_w1은 실물에서 블럭까지 다가가지만 쥐다가 놓친 기록이 있음
- 충돌 검사는 테이블, 로봇 자신, 찾은 그릇만 앎. 카메라 거치대와 전선은 모름
