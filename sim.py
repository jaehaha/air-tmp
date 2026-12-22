#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """시뮬에서 팔과 그리퍼를 직접 조종하고, 카메라와 장면을 정합니다.

    ./sim.py              브라우저에 화면을 띄움 (로봇, 카메라 불필요. Ctrl-C = 끝)
    ./sim.py --no-open    주소만 출력

블럭은 무작위 위치에 놓이고, 팔은 goto.py의 block과 같은 자세로 바로 갑니다. 그 뒤로는 물리 계산을 하므로
그리퍼로 블럭을 집고 들 수 있습니다. 테이블, 그릇, 로봇 자신에 부딪히는 명령은 보내지 않습니다.
'저장'을 누르면
  - 카메라와 장면: sim.yaml
  - 블럭에 대한 지금 팔의 자세: config.yaml의 cube (above, ahead, side, tilt_deg, roll_deg). 이후 모든 블럭 위치의 시작 자세가 되고,
    goto.py의 block (실물 포함)과 gen.py도 이 자세를 씁니다. 바꾸기 전 파일은 .bak으로 남깁니다.
sim.yaml의 K, T는 OpenCV 방식 (x 오른쪽, y 아래, z 앞).
손목 영상은 실물 카메라가 주는 그대로의 방향 (거꾸로 달려 있어 손가락이 위에서 내려옴). 모델에도 이대로 넣습니다."""
import argparse
import base64
import json
import os
import queue
import re
import shutil
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np
import yaml

from robot import config
from robot.kinematics import Kinematics
from robot.planner import PlanError, Planner, start_point
from robot.sim import SUBSTEPS, build_model

OUT = config.ROOT / "sim.yaml"
W, H = 640, 480
CV = np.diag([1.0, -1, -1])                                             # MuJoCo 카메라 축 <-> OpenCV
# 모든 각도가 0일 때의 카메라 축 (열 = 화면 오른쪽, 아래, 앞)
DOWN = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, -1]])                   # 전역: 바로 아래를 봄 (화면 아래 = +x), 베이스 기준
ALONG = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])                 # 손목: 손가락과 나란히 앞을 봄, link5 기준
SCENE_KEYS = ("x", "y", "yaw", "tilt", "height", "ahead", "side", "roll")
ENV = {"table": "#9e8061", "cube": "#ff800d", "light": 100, "angle": 0, "table_x": 700, "table_y": 800, "bowl": 1, "bowl_x": 100, "bowl_y": 190}
JOG = {"roll": 60, "tilt": 30}                                          # 회전 조종 속도 [deg/s]
JOINT_SPEED = 1.0                                                       # 관절 슬라이더를 따라가는 속도 [rad/s]
GRIP_SPEED = 1.5                                                        # 그리퍼 0..1 기준 초당
TILT_MAX = 75
FLIP = np.diag([-1.0, -1, 1])                                           # 손목 카메라는 180도 돌려 달려 있음
CAM_KEYS = ("x", "y", "z", "pitch", "yaw", "roll", "fov")
STRIP = (90, 45, 0, -12)                                                # 손목 화면을 볼 높이 (블럭 윗면에서 TCP까지 mm). -12 = 집는 순간


def rot(a, b, c):
    """Rx(a) Ry(b) Rz(c) [deg]."""
    (sa, sb, sc), (ca, cb, cc) = np.sin(np.deg2rad([a, b, c])), np.cos(np.deg2rad([a, b, c]))
    return (np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
            @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]))


def unrot(R):
    return np.rad2deg([np.arctan2(-R[1, 2], R[2, 2]), np.arcsin(np.clip(R[0, 2], -1, 1)), np.arctan2(-R[0, 1], R[0, 0])])


def inv(T):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = T[:3, :3].T, -T[:3, :3].T @ T[:3, 3]
    return out


def focal(fov):
    return H / 2 / np.tan(np.deg2rad(fov) / 2)


def centered(R, K):
    """주점이 화면 중앙이 아닌 카메라 -> 화면 중앙을 똑바로 보는 카메라의 회전과 세로 화각."""
    fx, fy, cx, cy = K
    a, b = np.rad2deg(np.arctan((H / 2 - cy) / fy)), np.rad2deg(np.arctan((W / 2 - cx) / fx))
    return R @ rot(-a, b, 0), float(np.rad2deg(2 * np.arctan(H / 2 / fy)))


class Studio:
    def __init__(self, extra=None):
        self.cfg = config.load()
        self.m = build_model(self.cfg, extra)
        self.d, self.ds, r = mujoco.MjData(self.m), mujoco.MjData(self.m), self.cfg["robot"]     # 조종 중인 상태, 작은 화면용 자세
        self.kin = Kinematics(r["joint_min"], r["joint_max"])
        self.planner = Planner(self.kin, r["home"], self.cfg["motion"], self.cfg["bowl"])
        self.col, self.hz = self.planner.col, self.cfg["motion"]["hz"]
        self.qadr = [self.m.joint(f"joint{i + 1}").qposadr[0] for i in range(5)]
        self.gadr = [self.m.joint(f"gripper_joint_{i}").qposadr[0] for i in (1, 2)]
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = W, H
        self.r = mujoco.Renderer(self.m, H, W)
        self.cube_geom, self.bowl_id = int(self.m.body("cube").geomadr[0]), self.m.body("bowl").id
        self.light0 = [a.copy() for a in (self.m.light_diffuse, self.m.light_pos, self.m.light_dir, self.m.vis.headlight.ambient, self.m.vis.headlight.diffuse)]
        self.env = None
        self.poses, self.rng, self.strip = {}, np.random.default_rng(), []
        self.set_env(ENV)
        self.set_joints(self.d, r["home"])
        self.T_l5_tcp = inv(self.body("link5")) @ self.tcp(r["home"])
        self.presets = {"real": self.real(), "train": self.train()}
        if OUT.exists():
            self.presets["saved"] = yaml.safe_load(OUT.read_text())["settings"]
        self.teleport(r["home"])

    # ---- 자세
    def set_joints(self, d, q):
        d.qpos[self.qadr], d.qpos[self.gadr] = q, (0.5, -0.5)
        mujoco.mj_forward(self.m, d)

    def body(self, name):
        T, b = np.eye(4), self.d.body(name)
        T[:3, :3], T[:3, 3] = b.xmat.reshape(3, 3), b.xpos
        return T

    def tcp(self, q):
        T = np.eye(4)
        T[:3, 3], T[:3, :3] = self.kin.fk(q)
        return T

    def pose(self, s, height):
        """home에서 block을 실행했을 때 도착하는 자세 (goto.py와 같은 계획 함수). 반환: 관절, 기울기 또는 None.

        손목 회전 관절은 정해진 각도(home + roll)라 블럭 회전(yaw)과는 무관."""
        key = (s["x"], s["y"], s["tilt"], height, s["ahead"], s["side"], s["roll"])
        if key not in self.poses:
            if len(self.poses) > 500:
                self.poses.clear()
            home = self.cfg["robot"]["home"]
            p = start_point(s["x"] / 1000, s["y"] / 1000, self.cfg["cube"]["size"], height / 1000, s["ahead"] / 1000, s["side"] / 1000)
            try:
                q = self.planner.plan(home, p, None, 0.5, range(int(s["tilt"]), -1, -5), home[4] + np.deg2rad(s["roll"]))[0][-1][1][-1]
                self.poses[key] = q, float(round(np.rad2deg(self.kin.tilt(q))))
            except PlanError:
                self.poses[key] = None
        return self.poses[key]

    def descend(self, s, q, tilt):
        """시작 자세에서 블럭까지 곧게 내려가는 동안, STRIP의 높이마다의 자세 (안 닿으면 None)."""
        out, yaw = [], self.kin.yaw(q)
        for h in STRIP:
            left = np.clip((h - STRIP[-1]) / max(s["height"] - STRIP[-1], 1), 0, 1)                # 1 = 시작, 0 = 집는 곳
            p = start_point(s["x"] / 1000, s["y"] / 1000, self.cfg["cube"]["size"], h / 1000, s["ahead"] / 1000 * left, s["side"] / 1000 * left)
            r = self.kin.ik(p, yaw, q, np.deg2rad(tilt), restarts=1)
            out.append(r.q if r.success else None)
        return out

    def random(self, s):
        """무작위 블럭 위치로 바꾸고 그 위로 이동. 지금 기울기로 갈 수 있고 집는 높이까지 IK 해가 있는 곳만."""
        c, e = s["scene"], self.env
        for _ in range(200):
            x, y, yaw = (round(float(self.rng.uniform(*b))) for b in ((80, 350), (-250, 250), (-45, 45)))
            if not 120 <= np.hypot(x, y) <= 340 - c["ahead"] or (e["bowl"] and np.hypot(e["bowl_x"] - x, e["bowl_y"] - y) < 90):
                continue
            if x > e["table_x"] - 220 or abs(y) > e["table_y"] / 2 - 20:
                continue
            new = {**c, "x": x, "y": y, "yaw": yaw}
            got = self.pose(new, c["height"])
            if got and got[1] == int(c["tilt"]) and all(q is not None for q in self.descend(new, *got)):
                self.reset({**s, "scene": new})
                return {"x": x, "y": y, "yaw": yaw}
        raise ValueError("이 기울기와 높이로 갈 수 있는 위치를 찾지 못했어요")

    def reset(self, s):
        """블럭을 놓고 팔을 그 위의 자세로 바로 옮김."""
        self.set_env(s["env"])
        got = self.pose(s["scene"], s["scene"]["height"])
        self.put_cube(self.d, s["scene"])
        self.teleport(got[0] if got else self.cfg["robot"]["home"])
        if got is None:
            raise ValueError("이 위치에는 팔이 안 닿아요")
        return {}

    def home(self, s):
        self.teleport(self.cfg["robot"]["home"])
        self.at_home = True
        return {}

    def put_cube(self, d, s):
        a, j = np.deg2rad(s["yaw"]), self.m.joint("cube")
        d.qpos[j.qposadr[0]:][:7] = [s["x"] / 1000, s["y"] / 1000, self.cfg["cube"]["size"] / 2, np.cos(a / 2), 0, 0, np.sin(a / 2)]
        d.qvel[j.dofadr[0]:][:6] = 0

    def relative(self, s):
        """블럭에 대한 지금 팔 목표의 자세 (mm, 도). 블럭이 놓은 자리에서 움직였으면 None."""
        xy, at = np.array([s["x"], s["y"]]), self.d.body("cube").xpos * 1000
        if np.linalg.norm(at - [*xy, self.cfg["cube"]["size"] * 500]) > 5:
            return None
        p, u = self.kin.fk(self.goal)[0] * 1000, xy / max(np.hypot(*xy), 1e-6)
        d = p[:2] - xy
        out = {"tilt": np.rad2deg(self.kin.tilt(self.goal)), "height": p[2] - self.cfg["cube"]["size"] * 1000, "ahead": d @ u,
               "side": d @ [-u[1], u[0]], "roll": np.rad2deg(self.goal[4] - self.cfg["robot"]["home"][4])}
        return {k: int(round(float(v))) for k, v in out.items()}

    def save_start(self, s):
        """지금 팔 자세를 block의 도착 자세로 config.yaml에 저장. 반환: 새 값 또는 None, 알릴 말."""
        new = self.relative(s)
        if self.at_home:
            return None, "팔이 처음 자세라 시작 자세는 그대로 뒀어요"
        if new is None:
            return None, "블럭이 움직여서 시작 자세는 그대로 뒀어요"
        if not (0 <= new["height"] <= 200 and max(abs(new["ahead"]), abs(new["side"])) <= 100 and 0 <= new["tilt"] <= 60):
            return None, "팔이 블럭에서 너무 멀거나 기울기가 커서 시작 자세는 그대로 뒀어요"
        size, seed, reach = self.cfg["cube"]["size"], self.goal.copy(), []
        for r in range(12, 35):                                         # 정면의 블럭 거리 [cm]마다 갈 수 있는지
            p = start_point(r / 100, 0.0, size, new["height"] / 1000, new["ahead"] / 1000, new["side"] / 1000)
            got = self.kin.ik(p, None, np.r_[np.arctan2(p[1], p[0]), seed[1:]], np.deg2rad(new["tilt"]), restarts=1)
            if got.success:
                z, hit = self.col.check(got.q, 0.5)
                if z >= self.cfg["motion"]["table_clear"] and not hit:
                    reach.append(r)
        if not reach:
            return None, "다른 블럭 위치에서는 이 자세로 갈 수 없어 시작 자세는 그대로 뒀어요"
        cube = {"above": new["height"] / 1000, "ahead": new["ahead"] / 1000, "side": new["side"] / 1000, "tilt_deg": new["tilt"], "roll_deg": new["roll"]}
        text = config.CONFIG.read_text()
        i = text.index("\ncube:")
        j = text.index("\nbowl:", i)
        part = text[i:j]
        for k, v in cube.items():
            part, n = re.subn(rf"(?m)^(  {k}: *[^\s#]+ *)(?=#)", lambda m: f"  {k}: {v} ".ljust(len(m[0])), part)
            if n != 1:
                raise ValueError(f"config.yaml의 cube.{k}를 찾지 못했어요")
        if text[i:j] != part and any(self.cfg["cube"][k] != v for k, v in cube.items()):
            shutil.copy2(config.CONFIG, f"{config.CONFIG}.bak.{time.strftime('%Y%m%d_%H%M%S')}")
            config.CONFIG.write_text(text[:i] + part + text[j:])
        self.cfg["cube"].update(cube)
        return new, f"시작 자세: 앞 {new['ahead']}, 왼쪽 {new['side']}, 위 {new['height']} mm, 기울기 {new['tilt']}°. 정면 {min(reach)}~{max(reach)} cm에서 가능"

    def start(self):
        c = self.cfg["cube"]
        return {"tilt": c["tilt_deg"], "height": round(c["above"] * 1000), "ahead": round(c["ahead"] * 1000), "side": round(c["side"] * 1000), "roll": c["roll_deg"]}

    # ---- 조종
    def teleport(self, q):
        """팔을 순간이동시키고 그리퍼를 엶."""
        self.d.qvel[:] = 0
        self.set_joints(self.d, q)
        self.goal, self.grip, self.to_q, self.to_grip = np.array(q, float), 0.5, None, 0.5
        self.line_, self.last, self.until, self.note, self.at_home = None, None, 0.0, "", False
        self.d.ctrl[:] = [*self.goal, self.grip]
        mujoco.mj_step(self.m, self.d, nstep=SUBSTEPS * 10)

    def blocked(self, q):
        """이 관절 목표로 가면 안 되는 이유 또는 None. 이미 닿아 있으면 벗어나는 쪽은 허용."""
        g, low = float(self.d.qpos[self.gadr[0]]), self.cfg["motion"]["table_clear"]
        (z0, hit0), (z, hit) = self.col.check(self.goal, g), self.col.check(q, g)
        if z < low and z < z0:
            return "테이블에 닿아 더 내려갈 수 없어요"
        if hit and not hit0:
            return "그릇에 부딪혀요" if "bowl" in hit else "로봇끼리 부딪혀요"
        return None

    def jog(self, keys, speed, dt):
        """누르고 있는 방향으로 목표를 조금 옮김. x, y, z는 베이스 기준."""
        if self.line_ is None:                                          # 목표 위치와 기울기를 따로 기억해 옆으로 밀리지 않게
            self.line_ = self.kin.fk(self.goal)[0], self.kin.tilt(self.goal)
        p = self.line_[0] + np.array([keys["x"], keys["y"], keys["z"]]) * speed / 1000 * dt
        tilt = self.line_[1] + keys["tilt"] * np.deg2rad(JOG["tilt"]) * dt
        q = self.goal.copy()
        if any(keys[k] for k in ("x", "y", "z", "tilt")):
            if not -5 <= np.rad2deg(tilt) <= TILT_MAX:
                return "더 기울일 수 없어요"
            r = self.kin.ik(p, None, self.goal, tilt, restarts=0)
            if not r.success or np.abs(r.q - self.goal).max() > 0.2:
                return "팔이 더 닿지 않아요"
            q = r.q
        q[4] = np.clip(q[4] + keys["roll"] * np.deg2rad(JOG["roll"]) * dt, self.kin.lo[4], self.kin.hi[4])
        why = self.blocked(q)
        if why is None:
            self.goal, self.line_ = q, (p, tilt)
        return why

    def tick(self, keys, speed):
        """제어 주기 한 번 (1 / hz 초): 목표를 옮기고 물리를 진행."""
        dt, why = 1 / self.hz, None
        self.at_home = self.at_home and not any(keys.values()) and self.to_q is None
        if any(keys.values()):
            self.to_q, why = None, self.jog(keys, speed, dt)
        elif self.to_q is not None:
            gap = self.to_q - self.goal
            n = np.abs(gap).max() / (JOINT_SPEED * dt)
            q = self.goal + gap / max(n, 1)
            why = self.blocked(q)
            if why is None:
                self.goal, self.line_ = q, None
            if why or n <= 1:
                self.to_q = None
        self.note = why or self.note
        self.grip += float(np.clip(self.to_grip - self.grip, -GRIP_SPEED * dt, GRIP_SPEED * dt))
        self.d.ctrl[:] = [*self.goal, self.grip]
        mujoco.mj_step(self.m, self.d, nstep=SUBSTEPS)

    def step(self, s):
        """조종 명령을 받아 지난 시간만큼 진행하고 화면을 그림."""
        now, keys = time.perf_counter(), s["keys"]
        self.set_env(s["env"])
        if s["q"] is not None:
            self.to_q, self.note = np.clip(np.deg2rad(s["q"]), self.kin.lo, self.kin.hi), ""
        if s["grip"] is not None:
            self.to_grip = s["grip"]
        if any(keys.values()):
            self.note = ""
        if any(keys.values()) or s["q"] is not None or s["grip"] is not None or self.to_q is not None or s["touch"]:
            self.until = now + 1.5                                      # 멈춘 뒤 흔들림이 가라앉을 때까지 더 진행
        moving = now < self.until
        if moving:
            n = 1 if self.last is None else int(np.clip(round((now - self.last) * self.hz), 1, 5))
            for _ in range(n):
                self.tick(keys, s["speed"])
        self.last = now if moving else None
        return self.render(s) | {"moving": moving}

    # ---- 장면
    def set_env(self, e):
        if e == self.env:
            return
        m, rgb = self.m, lambda h: [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        t = m.geom("table").id
        m.geom_rgba[t, :3], m.geom_rgba[self.cube_geom, :3] = rgb(e["table"]), rgb(e["cube"])
        m.geom_size[t, :2] = e["table_x"] / 2000, e["table_y"] / 2000
        m.geom_pos[t, 0] = e["table_x"] / 2000 - 0.2                     # 로봇 뒤쪽 끝은 고정
        m.geom_rbound[t], m.geom_aabb[t, 3:] = np.linalg.norm(m.geom_size[t]), m.geom_size[t]
        k, a = e["light"] / 100, np.deg2rad(e["angle"])
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        c = np.array([0.15, 0, 0])
        diffuse, pos, direction, amb, head = self.light0
        m.light_diffuse[:], m.light_pos[:], m.light_dir[:] = np.clip(diffuse * k, 0, 1), (pos - c) @ R.T + c, direction @ R.T
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = np.clip(amb * k, 0, 1), np.clip(head * k, 0, 1)
        at = (e["bowl_x"] / 1000, e["bowl_y"] / 1000) if e["bowl"] else (0, 9)
        m.body_pos[self.bowl_id][:2] = at
        self.col.set_bowl(*at)
        self.env = dict(e)
        self.poses.clear()
        mujoco.mj_forward(m, self.d)

    # ---- 카메라: 화면의 설정값 <-> 4x4
    def cam_T(self, name, c):
        """전역: 카메라 -> 베이스, 손목: 카메라 -> link5."""
        T, p = np.eye(4), np.array([c["x"], c["y"], c["z"]]) / 1000
        T[:3, :3] = (DOWN if name == "overview" else ALONG) @ rot(c["pitch"] * (1 if name == "overview" else -1), c["yaw"], c["roll"])
        if name == "wrist":
            T[:3, :3] = T[:3, :3] @ FLIP
        T[:3, 3] = p if name == "overview" else self.T_l5_tcp[:3, 3] + [-p[0], p[1], p[2]]
        return T

    def cam_params(self, name, T, fov):
        p = T[:3, 3] if name == "overview" else (T[:3, 3] - self.T_l5_tcp[:3, 3]) * [-1, 1, 1]
        ang = unrot(DOWN.T @ T[:3, :3] if name == "overview" else ALONG.T @ T[:3, :3] @ FLIP)
        if name == "wrist":
            ang[0] = -ang[0]                                            # 화면에는 손가락 쪽으로 꺾인 각도를 양수로
        return {k: round(float(v), 1) + 0.0 for k, v in zip(CAM_KEYS, (*p * 1000, *ang, fov))}

    def real(self):
        """config.yaml에 있는 실제 카메라."""
        ov, w = self.cfg["overview"], self.cfg["wrist"]
        To = inv(np.array(ov["T_world_cam"], float))
        To[:3, :3], fo = centered(To[:3, :3], ov["K"])
        Tw = self.T_l5_tcp @ np.array(w["T_tcp_cam"], float)
        Tw[:3, :3], fw = centered(Tw[:3, :3], w["K"])
        return {"overview": self.cam_params("overview", To, fo), "wrist": self.cam_params("wrist", Tw, fw)}

    def train(self):
        """grasp_v3를 학습한 시뮬의 카메라 (손목 영상 방향만 지금 실물에 맞춰 돌림)."""
        out = {}
        for k in ("overview", "wrist"):
            T, c = np.eye(4), self.d.camera(k)
            T[:3, :3], T[:3, 3] = c.xmat.reshape(3, 3) @ CV @ (FLIP if k == "wrist" else np.eye(3)), c.xpos
            out[k] = self.cam_params(k, T if k == "overview" else inv(self.body("link5")) @ T, float(self.m.camera(k).fovy[0]))
        return out

    def set_cams(self, s):
        for k in ("overview", "wrist"):
            T, c, q = self.cam_T(k, s[k]), self.m.camera(k), np.zeros(4)
            mujoco.mju_mat2Quat(q, (T[:3, :3] @ CV).ravel())
            c.pos[:], c.quat[:], c.fovy[:] = T[:3, 3], q, s[k]["fov"]

    # ---- 그리기
    def shot(self, d, cam):
        self.r.update_scene(d, camera=cam)
        return self.r.render()[..., ::-1].copy()

    def seen(self, d, cam):
        """블럭이 화면에 보이는 비율: 가리는 것과 화면 끝이 없을 때의 넓이 대비 [%]."""
        self.r.enable_segmentation_rendering()
        try:
            self.r.update_scene(d, camera=cam)
            n = int((self.r.render()[..., 0] == self.cube_geom).sum())
        finally:
            self.r.disable_segmentation_rendering()
        c, half = d.camera(cam), self.cfg["cube"]["size"] / 2
        b = d.body("cube")
        pts = b.xpos + half * np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) @ b.xmat.reshape(3, 3).T
        P = (pts - c.xpos) @ (c.xmat.reshape(3, 3) @ CV)
        if (P[:, 2] < 0.005).any():
            return 0
        uv = P[:, :2] / P[:, 2:] * focal(float(self.m.camera(cam).fovy[0]))
        return int(round(min(100 * n / max(cv2.contourArea(cv2.convexHull(uv.astype(np.float32))), 1), 100)))

    def view3d(self, v):
        """둘러보기 화면. 카메라 위치와 보는 범위를 선으로 표시 (파랑 = 전역, 빨강 = 손목)."""
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.2, 0, 0.15), v["dist"], v["az"], v["el"]
        self.r.update_scene(self.d, camera=cam)
        for k, far, rgba in (("overview", None, (0.2, 0.5, 1, 1)), ("wrist", 0.12, (1, 0.25, 0.2, 1))):
            c, f = self.d.camera(k), focal(float(self.m.camera(k).fovy[0]))
            R = c.xmat.reshape(3, 3) @ CV
            rays = np.array([[u, w, f] for u, w in ((-W / 2, -H / 2), (W / 2, -H / 2), (W / 2, H / 2), (-W / 2, H / 2))]) / f @ R.T
            far_ = [far or (min(-c.xpos[2] / r[2], 1.5) if r[2] < -1e-3 else 1.5) for r in rays]
            ends = [c.xpos + r * t for r, t in zip(rays, far_)]
            for a, b in [(c.xpos, e) for e in ends] + [(ends[i], ends[(i + 1) % 4]) for i in range(4)]:
                self.line(a, b, 0.0012, rgba)
            self.line(c.xpos - R[:, 2] * 0.02, c.xpos, 0.01, rgba)
        return self.r.render()[..., ::-1].copy()

    def line(self, a, b, width, rgba):
        s = self.r.scene
        if s.ngeom < s.maxgeom:
            g = s.geoms[s.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
            s.ngeom += 1

    def render(self, s):
        jpg = lambda im: "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
        self.set_cams(s)
        mujoco.mj_camlight(self.m, self.d)
        out = {}
        if s["touch"]:                                                  # 카메라나 장면이 바뀐 때만 다시 그림
            out["strip"], got = [], self.pose(s["scene"], s["scene"]["height"])
            self.put_cube(self.ds, s["scene"])
            for h, q in zip(STRIP, self.descend(s["scene"], *got) if got else [None] * 4):
                if q is not None:
                    self.set_joints(self.ds, q)
                out["strip"].append({"h": h, "seen": self.seen(self.ds, "wrist") if q is not None else 0, "img": None if q is None else
                                     jpg(cv2.resize(self.shot(self.ds, "wrist"), (W // 2, H // 2), interpolation=cv2.INTER_AREA))})
        for k in ("overview", "wrist"):
            out[k] = {"img": jpg(self.shot(self.d, k)), "seen": self.seen(self.d, k)}
        out["view"] = jpg(self.view3d(s["view"]))
        q, g, z = self.d.qpos[self.qadr], float(self.d.qpos[self.gadr[0]]), float(self.d.body("cube").xpos[2])
        lo, hi = self.cfg["policy"]["held_range"]
        out["arm"] = {"q": np.rad2deg(q).round(1).tolist(), "grip": round(g * 100), "tcp": (self.kin.fk(q)[0] * 1000).round().tolist(),
                      "tilt": round(float(np.rad2deg(self.kin.tilt(q)))), "note": self.note, "rel": self.relative(s["scene"]), "lift": round((z - self.cfg["cube"]["size"] / 2) * 1000),
                      "held": bool(self.to_grip < lo < g < hi and z > self.cfg["cube"]["size"] / 2 + 0.005)}
        T = self.cam_T("overview", s["overview"])
        f = T[:3, 2]
        out["aim"] = [round(float(v) * 1000) for v in (T[:3, 3] - f * T[2, 3] / f[2])[:2]] if f[2] < -1e-3 else None
        return out

    def save(self, s):
        start, note = self.save_start(s["scene"])
        s["scene"].update(self.start())
        num = lambda a: [[round(float(v), 6) for v in r] for r in a]
        keep = {"scene": {k: float(s["scene"][k]) for k in SCENE_KEYS}, "env": s["env"],
                **{c: {k: float(s[c][k]) for k in CAM_KEYS} for c in ("overview", "wrist")}}
        K = {c: [round(float(focal(keep[c]["fov"])), 3)] * 2 + [W / 2, H / 2] for c in ("overview", "wrist")}
        data = {"saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "width": W, "height": H,
                "overview": {"K": K["overview"], "T_world_cam": num(inv(self.cam_T("overview", keep["overview"])))},
                "wrist": {"K": K["wrist"], "T_tcp_cam": num(inv(self.T_l5_tcp) @ self.cam_T("wrist", keep["wrist"]))},
                "settings": keep}
        head = ("# ./sim.py가 저장한 시뮬 카메라와 장면 설정 (데이터 생성용). K = [fx, fy, cx, cy], 길이 m\n"
                "# overview.T_world_cam: 베이스 -> 카메라, wrist.T_tcp_cam: 카메라 -> TCP. settings = 화면의 값 (mm, 도, %)\n")
        if OUT.exists():
            shutil.copy2(OUT, f"{OUT}.bak.{time.strftime('%Y%m%d_%H%M%S')}")
        OUT.write_text(head + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=200))
        self.presets["saved"] = keep
        return {"path": str(OUT), "saved_at": data["saved_at"], "start": start, "note": note}


def check(s):
    """브라우저에서 온 값 확인."""
    def num(d, keys):
        for k in keys:
            d[k] = float(d[k])
            if not np.isfinite(d[k]):
                raise ValueError(f"{k} 값이 잘못됐어요")
    num(s["scene"], SCENE_KEYS)
    num(s["overview"], CAM_KEYS)
    num(s["wrist"], CAM_KEYS)
    num(s["view"], ("dist", "az", "el"))
    num(s["keys"], ("x", "y", "z", "roll", "tilt"))
    num(s, ("speed",))
    s["env"] = {k: s["env"][k] for k in ENV}
    num(s["env"], [k for k in ENV if k not in ("table", "cube")])
    for k in ("table", "cube"):
        if len(s["env"][k]) != 7 or s["env"][k][0] != "#":
            raise ValueError("색 값이 잘못됐어요")
        int(s["env"][k][1:], 16)
    for c in ("overview", "wrist"):
        s[c]["fov"] = min(max(s[c]["fov"], 5), 150)
    s["scene"]["tilt"], s["speed"] = min(max(s["scene"]["tilt"], 0), 60), min(max(s["speed"], 1), 150)
    s["keys"] = {k: min(max(v, -1), 1) for k, v in s["keys"].items() if k in ("x", "y", "z", "roll", "tilt")}
    for k in ("table_x", "table_y"):
        s["env"][k] = min(max(s["env"][k], 300), 1500)
    s["q"], s["grip"], s["touch"] = s.get("q"), s.get("grip"), bool(s.get("touch"))
    if s["q"] is not None:
        s["q"] = np.asarray(s["q"], float)
        if s["q"].shape != (5,) or not np.isfinite(s["q"]).all():
            raise ValueError("관절 값이 잘못됐어요")
    if s["grip"] is not None:
        s["grip"] = min(max(float(s["grip"]), 0), 1)
    return s


PAGE = (config.ROOT / "sim.html").read_text()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-open", action="store_true", help="브라우저를 자동으로 열지 않음")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    st, todo = Studio(), queue.Queue()                                  # 계산과 그리기는 메인 스레드에서만
    calls = {"/step": st.step, "/random": st.random, "/reset": st.reset, "/home": st.home, "/save": st.save}
    r = st.cfg["robot"]
    data = {"presets": st.presets, "env": ENV, "limits": np.rad2deg([r["joint_min"], r["joint_max"]]).round().T.tolist()}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/":
                return self.reply(b"", "text/plain", 404)
            self.reply(PAGE.replace("__DATA__", json.dumps(data | {"start": st.start()}).replace("<", "\\u003c")).encode(), "text/html")

        def do_POST(self):
            if self.path not in calls or self.headers.get("Content-Type") != "application/json":
                return self.reply(b"", "text/plain", 404)
            job = {"fn": calls[self.path], "body": self.rfile.read(int(self.headers["Content-Length"])), "done": threading.Event()}
            todo.put(job)
            job["done"].wait()
            try:
                self.reply(job["out"], *(("text/plain", 400) if job["bad"] else ()))
            except (BrokenPipeError, ConnectionResetError):              # 탭을 닫음
                pass

        def log_message(self, *_):
            pass

    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)       # 이 컴퓨터에서만 접속 가능
    except OSError:
        raise SystemExit(f"포트 {a.port}을 이미 쓰고 있어요. sim.py가 켜져 있지 않은지 보거나 --port로 바꾸세요")
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{a.port}"
    print(f"카메라 설정 화면: {url}   (Ctrl-C = 끝)", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        while True:
            try:
                job = todo.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                out = job["fn"](check(json.loads(job["body"])))
                job["out"], job["bad"] = json.dumps(out).encode(), False
                if job["fn"] == st.save:
                    print(f"저장: {out['path']}", flush=True)
            except (ValueError, KeyError, TypeError) as e:
                job["out"], job["bad"] = str(e).encode(), True
            finally:
                job.setdefault("out", b"error"), job.setdefault("bad", True)
                job["done"].set()
    except KeyboardInterrupt:
        print("\n끝")


if __name__ == "__main__":
    main()
