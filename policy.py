"""학습된 grasp 모델(ACT) 실행. goto.py의 grasp 명령이 사용합니다.

모델 입력: overview / 손목 영상, 두 영상에서의 목표 큐브 마스크, 관절 5개 [rad] + 그리퍼 (1 열림 .. 0 닫힘)
모델 출력: 같은 단위의 관절 / 그리퍼 목표. 한 번에 chunk를 예측해 앞의 n_action_steps개를 쓰고 다시 예측합니다.
마스크는 큐브의 베이스 좌표를 각 카메라에 투영해서 만듭니다 (색을 쓰지 않음). 그리퍼가 닫힌 뒤에는 큐브가
손에 붙어 움직인다고 보고 투영합니다. 설정은 config.yaml의 policy, wrist."""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import calib
from detect import corners
from robot.planner import PlanError

HERE = Path(__file__).resolve().parent
IMAGES = [f"observation.images.{k}" for k in ("overview", "wrist", "overview_mask", "wrist_mask")]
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
    """LeRobot ACT 체크포인트."""

    def __init__(self, path):
        path = HERE / path
        if not (path / "model.safetensors").exists():
            raise PolicyError(f"모델이 없어요: {path}")
        c = json.loads((path / "config.json").read_text())
        shapes = {k: tuple(v["shape"]) for k, v in c["input_features"].items()}
        if c["type"] != "act" or set(shapes) != {*IMAGES, "observation.state"} or shapes["observation.state"] != (6,) \
                or tuple(c["output_features"]["action"]["shape"]) != (6,):
            raise PolicyError(f"이 프로그램이 지원하지 않는 모델 입출력이에요: {c['type']}, {shapes}")
        meta = path / "air_pnp_train.json"
        if meta.exists() and json.loads(meta.read_text())["config"].get("relative_actions"):
            raise PolicyError("상대 동작(relative_actions) 모델은 지원하지 않아요")
        try:
            import torch
            from lerobot.policies.act.modeling_act import ACTPolicy
            from lerobot.policies.factory import make_pre_post_processors
        except ImportError as e:
            raise PolicyError(f"추론 패키지가 없어요 ({e}). ./setup.sh를 실행하세요") from e
        self.torch, self.hw = torch, shapes[IMAGES[0]][1:]
        self.dev = pick_device(torch)
        self.net = ACTPolicy.from_pretrained(str(path)).to(self.dev).eval()
        self.pre, self.post = make_pre_post_processors(self.net.config, pretrained_path=str(path),
                                                       preprocessor_overrides={"device_processor": {"device": self.dev}})
        self.n = self.net.config.n_action_steps
        blank = np.zeros((*self.hw, 3), np.uint8)
        self.chunk({**{k: blank for k in IMAGES}, "observation.state": np.zeros(6)})          # 첫 추론은 느려서 미리 한 번

    def chunk(self, obs):
        """관측 -> (chunk, 6) 목표."""
        t = self.torch
        b = {k: t.from_numpy(np.ascontiguousarray(obs[k])).to(self.dev).permute(2, 0, 1)[None].float() / 255 for k in IMAGES}
        b["observation.state"] = t.from_numpy(np.asarray(obs["observation.state"], np.float32)).to(self.dev)[None]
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


class RealCameras:
    """실물 overview + 손목 카메라. get()은 왜곡을 펴고, overview는 학습 때의 카메라 시점으로 변환한 영상 (BGR).

    변환은 테이블 평면 기준이라 테이블 위로 솟은 팔은 조금 기울어져 보임."""

    def __init__(self, cfg):
        ov, w = calib.load_camera(calib.HERE / "config.yaml"), cfg["wrist"]
        if ov["T_old"] is None:
            raise PolicyError("overview 카메라 보정이 없어요. ./calib.py --save를 먼저 하세요")
        mat = lambda k: np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]])
        plane = lambda K, T: K @ T[:3][:, [0, 1, 3]]                   # 테이블 (x, y, 1) -> 화면
        self.raw = {"overview": (ov["K"], ov["dist"]), "wrist": (mat(w["K"]), np.asarray(w["dist"], float))}
        self.K = {"overview": mat(cfg["policy"]["train_overview_K"]), "wrist": mat(w["K"])}
        self.T_ov, self.T_tcp_cam = np.asarray(cfg["policy"]["train_overview_T"], float), np.asarray(w["T_tcp_cam"], float)
        self.H = plane(self.K["overview"], self.T_ov) @ np.linalg.inv(plane(ov["K"], ov["T_old"]))
        self.flip = bool(w["rotate_180"])
        self.s = {"overview": Stream(ov["cam"])}
        try:
            self.s["wrist"] = Stream(w)
        except PolicyError:
            self.close()
            raise

    def get(self):
        out = {k: cv2.undistort(s.get(), *self.raw[k]) for k, s in self.s.items()}
        out["overview"] = cv2.warpPerspective(out["overview"], self.H, out["overview"].shape[1::-1])
        return out

    def close(self):
        for s in self.s.values():
            s.close()


class Observer:
    """카메라 + 관절 -> 모델 입력."""

    def __init__(self, cams, kin, hw, cube, size):
        self.cams, self.kin, self.hw = cams, kin, hw
        self.box = corners(cube.x, cube.y, cube.yaw, size)             # 큐브 꼭짓점 8개 (베이스 기준)
        self.held = None                                                # 닫힌 순간 손 기준 꼭짓점
        self.last = None

    def close_on_cube(self, q):
        if self.held is None:
            p, R = self.kin.fk(q)
            self.held = (self.box - p) @ R

    def open(self):
        self.held = None

    def _mask(self, T, K, wh, pts):
        P = pts @ T[:3, :3].T + T[:3, 3]
        m = np.zeros(wh[::-1], np.uint8)
        if (P[:, 2] > 0.01).all():
            uv = P[:, :2] / P[:, 2:] * (K[0, 0], K[1, 1]) + (K[0, 2], K[1, 2])
            uv = np.clip(uv, -5000, 5000)
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 255, shift=4)
        return m

    def __call__(self, q, grip):
        c, (p, R) = self.cams, self.kin.fk(q)
        pts = self.box if self.held is None else self.held @ R.T + p
        T_base_tcp = np.eye(4)
        T_base_tcp[:3, :3], T_base_tcp[:3, 3] = R, p
        T = {"overview": c.T_ov, "wrist": np.linalg.inv(T_base_tcp @ c.T_tcp_cam)}
        obs, wh = {"observation.state": np.append(q, grip)}, self.hw[::-1]
        for k, img in c.get().items():
            m = self._mask(T[k], c.K[k], img.shape[1::-1], pts)
            if k == "wrist" and c.flip:
                img, m = img[::-1, ::-1], m[::-1, ::-1]
            obs[f"observation.images.{k}"] = cv2.resize(img, wh, interpolation=cv2.INTER_AREA)[..., ::-1]
            m = (cv2.resize(m, wh, interpolation=cv2.INTER_AREA) > 127).astype(np.uint8) * 255
            obs[f"observation.images.{k}_mask"] = np.repeat(m[..., None], 3, 2)
        self.last = obs
        return obs

    def picture(self):
        """모델이 보는 영상 (초록 = 마스크 윤곽), BGR."""
        out = []
        for k in ("overview", "wrist"):
            im = self.last[f"observation.images.{k}"][..., ::-1].copy()
            cs, _ = cv2.findContours(self.last[f"observation.images.{k}_mask"][..., 0].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            out.append(cv2.drawContours(im, cs, -1, (0, 255, 0), 1))
        return np.hstack(out)


class Grasp:
    """arm.servo에 넘기는 제어기: 모델 -> 닫힘 확인 -> 정해진 동작으로 들어 올림 (못 쥐었으면 열고 올라감)."""

    def __init__(self, act, obs, arm, pc, log=None):
        self.act, self.obs, self.arm, self.pc, self.log = act, obs, arm, pc, log
        self.plan, self.i, self.n_closed, self.script, self.k = [], 0, 0, None, 0
        self.prev, self.result = None, None

    def first(self, q, grip):
        """첫 예측 (움직이지 않음)."""
        self.plan, self.i = self.act.chunk(self.obs(q, grip)), 0
        return self.plan

    def _rise(self, q, height):
        """수직으로 들어 올리는 경로. 팔이 거의 다 뻗어 못 올라가면 높이를 줄임."""
        for h in (height, height * 2 / 3, height / 3):
            try:
                return self.arm.planner.line_seg(q, self.arm.kin.fk(q)[0] + [0, 0, h])
            except PlanError as e:
                err = e
        raise err

    def __call__(self, q, grip):
        """현재 관절, 그리퍼 -> (관절 목표, 그리퍼 목표) 또는 None (끝)."""
        still = self.prev is not None and abs(grip - self.prev) * self.arm.mo["hz"] < 0.05
        self.prev, self.k = grip, self.k + 1
        if self.script is None and self.n_closed >= self.pc["closed_steps"] and still:
            lo, hi = self.pc["held_range"]
            held = lo < grip <= hi
            print(f"  {'큐브를 쥔 것 같아요. 들어 올림' if held else '빈손이거나 잘못 쥐었어요. 열고 올라감'} (그리퍼 {grip:.2f})", flush=True)
            up = self.arm.start()
            path = self._rise(up, self.pc["lift" if held else "retreat"])
            wait = [] if held else [(up, 0.5)] * (self.arm.mo["hz"] // 2)
            self.script = wait + [(p, 0.0 if held else 0.5) for p in path]
            self.script += [self.script[-1]] * (self.arm.mo["hz"] // 2)
            self.result = "held" if held else "missed"
            if not held:
                self.obs.open()
        if self.log and self.k % 3 == 1:
            try:
                if self.script is not None:
                    self.obs(q, grip)
                self.log.write(self.obs.picture())
            except PolicyError:                    # 정해진 동작은 카메라 없이도 끝까지 함
                pass
        if self.script is not None:
            if not self.script:
                if self.result == "held" and not self.pc["held_range"][0] < grip:
                    self.result = "dropped"
                return None
            return self.script.pop(0)
        if self.i >= min(self.act.n, len(self.plan)):
            self.plan, self.i = self.act.chunk(self.obs(q, grip)), 0
        a = self.plan[self.i]
        self.i += 1
        if a[5] < CLOSED:
            self.obs.close_on_cube(q)
            self.n_closed += 1
        else:
            self.n_closed = 0
        return a[:5], float(np.clip(a[5], 0, 1))
