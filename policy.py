"""학습된 grasp 모델(ACT) 실행. goto.py의 grasp 명령이 사용합니다.

모델 입력: 손목 영상 (카메라에서 나온 방향 그대로), 관절 5개 [rad] + 그리퍼 (1 열림 .. 0 닫힘). 전역 카메라는 쓰지 않습니다.
모델 출력: 같은 단위의 관절 / 그리퍼 목표. 한 번에 chunk를 예측해 앞의 n_action개를 쓰고 다시 예측합니다.
설정은 config.yaml의 policy, wrist."""
import json
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2
import numpy as np

from robot.planner import PlanError

HERE = Path(__file__).resolve().parent
CAM = "observation.images.wrist"
CLOSED = 0.1                    # 그리퍼 명령이 이보다 작으면 닫는 중


class PolicyError(Exception):
    pass


def pick_device(torch):
    """is_available()이 참이어도 GPU용 코드가 없는 torch일 수 있어 (Jetson) 실제 연산으로 확인."""
    if not torch.cuda.is_available():
        return "cpu"
    try:
        x = torch.randn(1, 3, 64, 64, device="cuda")
        y = torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device="cuda")).flatten(1)
        if torch.isfinite(y @ y.T).all().item():
            return "cuda"
        why = "계산 결과가 이상함"
    except RuntimeError as e:
        why = str(e).splitlines()[0]
    print(f"[참고] GPU를 쓸 수 없어 모델을 CPU로 돌려요 ({why})")
    return "cpu"


class Act:
    """LeRobot ACT 체크포인트 (train.py가 만든 것)."""

    def __init__(self, path, n_action=0):
        path = HERE / path
        if not (path / "model.safetensors").exists():
            raise PolicyError(f"모델이 없어요: {path}. ./setup.sh를 실행하세요")
        c = json.loads((path / "config.json").read_text())
        shapes = {k: tuple(v["shape"]) for k, v in c["input_features"].items()}
        if c["type"] != "act" or set(shapes) != {CAM, "observation.state"} or shapes["observation.state"] != (6,) \
                or tuple(c["output_features"]["action"]["shape"]) != (6,):
            raise PolicyError(f"이 프로그램이 지원하지 않는 모델 입출력이에요: {c['type']}, {shapes}")
        try:
            import torch
            from lerobot.policies.act.modeling_act import ACTPolicy
            from lerobot.policies.factory import make_pre_post_processors
        except ImportError as e:
            raise PolicyError(f"추론 패키지가 없어요 ({e}). ./setup.sh를 실행하세요") from e
        self.torch, self.hw = torch, shapes[CAM][1:]
        self.dev = pick_device(torch)
        self.net = ACTPolicy.from_pretrained(str(path)).to(self.dev).eval()
        self.pre, self.post = make_pre_post_processors(self.net.config, pretrained_path=str(path),
                                                       preprocessor_overrides={"device_processor": {"device": self.dev}})
        self.n = min(n_action or self.net.config.n_action_steps, self.net.config.chunk_size)
        self.chunk(np.zeros((480, 640, 3), np.uint8), np.zeros(6))                            # 첫 추론은 느려서 미리 한 번

    def resize(self, img):
        return cv2.resize(img, self.hw[::-1], interpolation=cv2.INTER_AREA)

    def chunk(self, img, state):
        """손목 영상 (RGB) + 상태 6개 -> (chunk, 6) 목표."""
        t = self.torch
        b = {CAM: t.from_numpy(self.resize(img)).to(self.dev).permute(2, 0, 1)[None].float() / 255,
             "observation.state": t.from_numpy(np.asarray(state, np.float32)).to(self.dev)[None]}
        with t.inference_mode():
            return self.post(self.net.predict_action_chunk(self.pre(b)))[0].float().cpu().numpy().astype(float)


class Stream:
    """카메라를 계속 읽어 항상 최신 프레임(BGR)을 돌려줌."""

    def __init__(self, cam):
        self.name, self.cap = cam["device"], cv2.VideoCapture(cam["device"], cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise PolicyError(f"카메라를 열 수 없어요: {self.name}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam["fourcc"]))
        for k, v in ((cv2.CAP_PROP_FRAME_WIDTH, cam["width"]), (cv2.CAP_PROP_FRAME_HEIGHT, cam["height"]), (cv2.CAP_PROP_FPS, cam["fps"])):
            self.cap.set(k, v)
        self.frame, self.t, self.on = None, 0.0, True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        t0 = time.time()
        while time.time() - t0 < 1.0 or (self.frame is None and time.time() - t0 < 5):     # 1초 = 자동 노출 안정화
            time.sleep(0.05)
        try:
            shape = self.get().shape[1::-1]
            if shape != (cam["width"], cam["height"]):
                raise PolicyError(f"{self.name} 영상 크기가 설정과 달라요: {shape}")
        except PolicyError:
            self.close()
            raise

    def _loop(self):
        while self.on:
            ok, f = self.cap.read()
            if ok:
                self.frame, self.t = f, time.time()
            else:
                time.sleep(0.01)

    def get(self):
        if self.frame is None or time.time() - self.t > 0.5:
            raise PolicyError(f"{self.name} 영상이 끊겼어요")
        return self.frame

    def close(self):
        self.on = False
        self.thread.join(2)
        self.cap.release()


class WristCamera:
    """실물 손목 카메라. get()은 왜곡을 편 영상 (BGR, 카메라에서 나온 방향 그대로)."""

    def __init__(self, cfg):
        w = cfg["wrist"]
        fx, fy, cx, cy = w["K"]
        self.K, self.dist = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.asarray(w["dist"], float)
        self.T_tcp_cam, self.s = np.asarray(w["T_tcp_cam"], float), Stream(w)

    def get(self):
        img = self.s.get()
        return cv2.undistort(img, self.K, self.dist) if self.dist.any() else img.copy()

    def close(self):
        self.s.close()


class Grasp:
    """arm.servo에 넘기는 제어기: 모델 -> 다 닫으면 닫은 채로 정해진 동작으로 들어 올림 (쥐었는지는 판단하지 않음)."""

    def __init__(self, act, cam, arm, pc, log=None, on_lift=None):
        self.act, self.cam, self.arm, self.pc, self.log = act, cam, arm, pc, log
        self.plan, self.i, self.n_closed, self.script, self.k = [], 0, 0, None, 0
        self.prev, self.on_lift = None, on_lift                      # on_lift(끝 관절) = 들어 올리기 시작할 때 부름
        self.wait, self.hold, self.n_pred = round(pc.get("wait_s", 0) * arm.mo["hz"]), 0, 0      # --debug: 예측한 뒤 기다릴 주기 수, 남은 수, 예측 횟수
        self.sub = max(1, round(arm.mo["hz"] / pc["hz"]))              # 모델 한 스텝을 모터 명령 몇 번에 나눠 보낼지
        self.j, self.a0, self.a1 = self.sub, None, None                 # 지금 나눠 보내는 스텝: 몇 번째, 시작, 끝

    def predict(self, q, grip):
        self.plan, self.i = self.act.chunk(self.cam.get()[..., ::-1], np.append(q, grip)), 0
        if self.wait:
            self.hold, self.n_pred = self.wait, self.n_pred + 1
            end = self.plan[min(self.act.n, len(self.plan)) - 1]
            print(f"  [debug] 추론 {self.n_pred}: TCP ({', '.join(f'{v * 1000:.0f}' for v in self.arm.kin.fk(q)[0])}) -> "
                  f"({', '.join(f'{v * 1000:.0f}' for v in self.arm.kin.fk(end[:5])[0])}) mm, 그리퍼 {grip:.2f} -> {end[5]:.2f}. "
                  f"{self.wait / self.arm.mo['hz']:.1f}초 뒤 실행", flush=True)
        return self.plan

    def picture(self):
        """모델이 보는 크기의 영상, BGR."""
        return self.act.resize(self.cam.get())

    def _rise(self, q, height):
        """수직으로 들어 올리는 경로. 팔이 거의 다 뻗어 못 올라가면 높이를 줄임."""
        for h in (height, height * 2 / 3, height / 3):
            try:
                return self.arm.planner.line_seg(q, self.arm.kin.fk(q)[0] + [0, 0, h], self.pc["lift_speed"])
            except PlanError as e:
                err = e
        raise err

    def __call__(self, q, grip):
        """현재 관절, 그리퍼 -> (관절 목표, 그리퍼 목표) 또는 None (끝)."""
        still = self.prev is not None and abs(grip - self.prev) * self.arm.mo["hz"] < 0.05
        self.prev, self.k = grip, self.k + 1
        if self.script is None and self.n_closed >= self.pc["closed_steps"] and still:
            print(f"  다 닫았어요. 들어 올림 (그리퍼 {grip:.2f})", flush=True)
            path = self._rise(self.arm.start(), self.pc["lift"])
            if self.on_lift:
                self.on_lift(path[-1])
            self.script = [(p, 0.0) for p in path] + [(path[-1], 0.0)] * (self.arm.mo["hz"] // 2)
        if self.log and self.k % 3 == 1:
            try:
                self.log.write(self.picture())
            except PolicyError:                    # 정해진 동작은 카메라 없이도 끝까지 함
                pass
        if self.script is not None:
            if not self.script:
                return None
            return self.script.pop(0)
        if self.j >= self.sub:
            if self.i >= min(self.act.n, len(self.plan)):
                self.predict(q, grip)
            if self.hold:                                               # --debug: 마지막 명령 그대로 기다림
                self.hold -= 1
                return self.arm.start(), self.arm.grip
            self.a0 = np.append(self.arm.start(), self.arm.grip) if self.a1 is None else self.a1
            self.a1, self.i, self.j = self.plan[self.i], self.i + 1, 0
        self.j += 1
        a = self.a0 + (self.a1 - self.a0) * self.j / self.sub
        if a[5] < CLOSED:
            self.n_closed += 1
        else:
            self.n_closed = 0
        return a[:5], float(np.clip(a[5], 0, 1))
