"""MuJoCo 시뮬레이터: OmxMotors와 같은 사용법 (deg, %). 화면이 있으면 창에 실시간으로 보여줌."""
import os
import threading
import time

import cv2
import mujoco
import numpy as np
import yaml

from detect import Bowl, Cube

from .config import MODEL, ROOT

SUBSTEPS = 17
MARKER = 0.058                          # 베이스에 붙인 마커 중심 x (marker.yaml)


def build_model(cfg, extra=None):
    """extra: 장면에 물체를 더 넣는 함수 (MjSpec을 받음)."""
    s = mujoco.MjSpec.from_file(str(MODEL / "omx_f.xml"))
    s.option.timestep = 1 / (cfg["motion"]["hz"] * SUBSTEPS)
    for g in list(s.geoms):
        if list(g.rgba) == [1.0, 0.0, 0.0, 1.0] and not g.contype:     # 모델에 붙은 빨간 표시 상자
            s.delete(g)
        elif g.rgba[0] == 0.2:
            g.rgba = [0.25, 0.25, 0.27, 1]
    r = cfg["robot"]
    for i in range(5):
        s.joint(f"joint{i + 1}").range = [r["joint_min"][i], r["joint_max"][i]]
    s.joint("gripper_joint_1").range, s.joint("gripper_joint_2").range = [0, 1], [-1, 0]
    s.option.noslip_iterations = 3                                     # 쥔 큐브가 미끄러지지 않게
    for name in ("link6", "link7"):                                    # 손가락 마찰
        for g in s.body(name).geoms:
            if g.contype:
                g.friction, g.condim = [1.5, 0.02, 0.001], 4
    scene(s, cfg["cube"]["size"], cfg["bowl"])
    if extra:
        extra(s)
    return s.compile()


def look_at(cam, pos, to, up):
    f = np.subtract(to, pos) / np.linalg.norm(np.subtract(to, pos))
    x = np.cross(f, up) / np.linalg.norm(np.cross(f, up))
    cam.alt.type, cam.alt.xyaxes = mujoco.mjtOrientation.mjORIENTATION_XYAXES, [*x, *np.cross(x, f)]


def scene(s, size, bowl):
    """grasp 모델을 학습한 시뮬 장면과 같은 테이블 / 조명 / 카메라 + 블럭 하나, 그릇 하나."""
    w, B = s.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    s.visual.headlight.ambient, s.visual.headlight.diffuse, s.visual.headlight.specular = [0.25] * 3, [0.35] * 3, [0] * 3
    s.visual.quality.shadowsize, s.stat.center, s.stat.extent = 4096, [0.15, 0, 0.1], 0.8
    s.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[0.35, 0.35, 0.38], rgb2=[0.30, 0.30, 0.33], width=256, height=256)
    s.add_material(name="floor", textures=["", "floor"], texrepeat=[6, 6], texuniform=True)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.05], pos=[0, 0, -0.75], material="floor")
    w.add_geom(name="table", type=B, size=[0.35, 0.4, 0.02], pos=[0.15, 0, -0.02], rgba=[0.62, 0.50, 0.38, 1], friction=[1, 0.01, 0.0005])
    w.add_light(pos=[0.3, 0.4, 1.2], dir=[-0.15, -0.35, -1], castshadow=True, diffuse=[0.65, 0.65, 0.62], specular=[0.1] * 3, cutoff=60, exponent=1)
    w.add_light(pos=[0.6, -0.4, 0.9], dir=[-0.5, 0.4, -1], castshadow=False, diffuse=[0.30, 0.30, 0.32], specular=[0] * 3, cutoff=70)
    b = w.add_body(name="cube", pos=[0.17, -0.06, size / 2])
    b.add_freejoint(name="cube")
    b.add_geom(type=B, size=[size / 2] * 3, mass=0.01, rgba=[1, 0.5, 0.05, 1], friction=[1, 0.01, 0.0005], condim=4, solref=[0.01, 1], priority=1)
    t, n, h = 0.004, 24, bowl["height"]                                  # 벽 두께, 옆면 조각 수
    rb, rt = bowl["bottom_diameter"] / 2 - t / 2, bowl["top_diameter"] / 2 - t / 2        # 벽 두께의 가운데
    b, brown = w.add_body(name="bowl", pos=[0.10, 0.19, 0]), [0.40, 0.26, 0.13, 1]
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[rb + t / 2, t / 2, 0], pos=[0, 0, t / 2], rgba=brown)
    flare = np.arctan2(rt - rb, h)
    for a in 2 * np.pi * np.arange(n) / n:                             # 기울어진 옆면 조각
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)]), np.array([np.cos(flare / 2), 0, np.sin(flare / 2), 0]))
        b.add_geom(type=B, size=[t / 2, np.pi * (rt + t) / n + 0.001, h / np.cos(flare) / 2],
                   pos=[(rb + rt) / 2 * np.cos(a), (rb + rt) / 2 * np.sin(a), h / 2], quat=q, rgba=brown)
    look_at(w.add_camera(name="overview", pos=[0.596, -0.004, 0.843], fovy=50), [0.596, -0.004, 0.843], [0.181, -0.003, 0.159], [0, 0, 1])
    look_at(s.body("link5").add_camera(name="wrist", pos=[0.045, 0, 0.072], fovy=85), [0.045, 0, 0.072], [0.13, 0, -0.005], [1, 0, 0])


def props(s, tips=True):
    """실물에만 있던 것: 반투명 손가락 끝 (tips), 베이스의 ArUco 마커 (보이기만 하고 부딪히지 않음)."""
    look, box = dict(contype=0, conaffinity=0, mass=0), mujoco.mjtGeom.mjGEOM_BOX
    for name, k in (("link6", 1), ("link7", -1)) if tips else ():
        a = -k * np.deg2rad(24)
        s.body(name).add_geom(name=f"tip_{name}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[0.018, 0.0065, 0.0125], pos=[0.052, -0.002 * k, 0],
                              quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], rgba=[0.85, 0.88, 0.9, 0.6], **look)
    w, cell = s.worldbody, 0.05 / 6
    w.add_geom(name="mark_plate", type=box, size=[0.035, 0.035, 0.0015], pos=[MARKER, 0, 0.0015], rgba=[0.95, 0.95, 0.95, 1], **look)
    w.add_geom(name="mark_black", type=box, size=[0.025, 0.025, 0.0001], pos=[MARKER, 0, 0.0031], rgba=[0.03, 0.03, 0.03, 1], **look)
    bits = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 0, 6)
    for r, c in np.argwhere(bits > 0):
        w.add_geom(name=f"mark_{r}{c}", type=box, size=[cell / 2, cell / 2, 0.0001], pos=[MARKER + 0.025 - (r + 0.5) * cell, 0.025 - (c + 0.5) * cell, 0.0033],
                   rgba=[0.95, 0.95, 0.95, 1], **look)


def real_look(m):
    """grasp 모델의 학습 데이터(collect.py)처럼: 흰 테이블, 그림자 없음."""
    m.geom_rgba[m.geom("table").id, :3], m.light_castshadow[:] = 0.88, 0


class SimCamera:
    """policy.WristCamera와 같은 사용법. 카메라는 sim.yaml에 저장한 것 (없으면 config.yaml의 wrist)."""

    def __init__(self, sim, kin, cfg):
        self.sim, self.r, m, d = sim, mujoco.Renderer(sim.m, 480, 640), sim.m, mujoco.MjData(sim.m)
        saved = ROOT / "sim.yaml"
        w = yaml.safe_load(saved.read_text())["wrist"] if saved.exists() else cfg["wrist"]
        fx, fy, cx, cy = w["K"]
        self.K, self.T_tcp_cam = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.array(w["T_tcp_cam"], float)
        d.qpos[sim.qadr] = cfg["robot"]["home"]
        mujoco.mj_forward(m, d)
        T_l5, T_tcp, b, c, quat = np.eye(4), np.eye(4), d.body("link5"), m.camera("wrist"), np.zeros(4)
        T_l5[:3, :3], T_l5[:3, 3] = b.xmat.reshape(3, 3), b.xpos
        T_tcp[:3, 3], T_tcp[:3, :3] = kin.fk(cfg["robot"]["home"])
        T = np.linalg.inv(T_l5) @ T_tcp @ self.T_tcp_cam
        mujoco.mju_mat2Quat(quat, (T[:3, :3] @ np.diag([1.0, -1, -1])).ravel())             # OpenCV -> MuJoCo 카메라 축
        c.pos[:], c.quat[:], c.fovy[:] = T[:3, 3], quat, np.rad2deg(2 * np.arctan(240 / fy))
        mujoco.mj_forward(m, sim.d)

    def get(self):
        self.r.update_scene(self.sim.d, camera="wrist")
        return self.r.render()[..., ::-1].copy()

    def close(self):
        self.r.close()


class SimMotors:
    realtime = False                        # 스텝마다 물리를 직접 진행

    def __init__(self, cfg):
        self.cfg, self.m = cfg, build_model(cfg, props)
        real_look(self.m)
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(f"joint{i + 1}").qposadr[0] for i in range(5)]
        self.gadr = [self.m.joint(f"gripper_joint_{i}").qposadr[0] for i in (1, 2)]
        self.d.qpos[self.qadr], self.d.qpos[self.gadr] = cfg["robot"]["home"], (0.5, -0.5)
        self.d.ctrl[:] = [*cfg["robot"]["home"], 0.5]
        mujoco.mj_forward(self.m, self.d)
        mujoco.mj_step(self.m, self.d, nstep=SUBSTEPS * 15)
        self.viewer, self.threads, self.due = None, [], 0.0

    def place_cube(self, x, y, yaw):
        """블럭을 테이블의 이 위치로 옮김."""
        j = self.m.joint("cube")
        self.d.qpos[j.qposadr[0]:][:7] = [x, y, self.cfg["cube"]["size"] / 2, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.qvel[j.dofadr[0]:][:6] = 0
        mujoco.mj_forward(self.m, self.d)

    def place_bowl(self, x, y):
        self.m.body_pos[self.m.body("bowl").id][:2] = x, y
        mujoco.mj_forward(self.m, self.d)

    def bowl(self):
        x, y, _ = self.d.body("bowl").xpos
        return Bowl(x, y, 1.0, None)

    def cube(self):
        d = self.d.body("cube")
        yaw = np.arctan2(d.xmat[3], d.xmat[0])
        return Cube(d.xpos[0], d.xpos[1], (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4, 1.0, None)

    def _pct(self, grip):
        r = self.cfg["robot"]
        return r["gripper_closed_pct"] + grip * (r["gripper_open_pct"] - r["gripper_closed_pct"])

    def read(self):
        r = self.cfg["robot"]
        return np.rad2deg((self.d.qpos[self.qadr] - r["offset"]) / r["sign"]), self._pct(self.d.qpos[self.gadr[0]])

    def grip_goal(self):
        return self._pct(self.d.ctrl[5])

    def write(self, arm_deg, grip_pct):
        r = self.cfg["robot"]
        self.d.ctrl[:5] = r["sign"] * np.deg2rad(arm_deg) + r["offset"]
        self.d.ctrl[5] = (grip_pct - r["gripper_closed_pct"]) / (r["gripper_open_pct"] - r["gripper_closed_pct"])
        mujoco.mj_step(self.m, self.d, nstep=SUBSTEPS)
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()
            dt, now = 1 / self.cfg["motion"]["hz"], time.perf_counter()
            self.due = self.due + dt if self.due > now - dt else now + dt
            time.sleep(max(self.due - now, 0))

    def show(self):
        """MuJoCo 창을 띄움. 못 띄우면 이유를 돌려줌."""
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return "화면이 없어 MuJoCo 창 없이 진행해요"
        import glfw
        import mujoco.viewer
        if not glfw.init():                                  # 여기서 안 거르면 뷰어가 프로그램을 통째로 종료함
            return "화면에 연결할 수 없어 MuJoCo 창 없이 진행해요"
        before = set(threading.enumerate())
        self.viewer = v = mujoco.viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
        with v.lock():
            v.cam.lookat[:], v.cam.distance, v.cam.azimuth, v.cam.elevation = (0.1, 0, 0.08), 0.8, 150, -25
        v.sync()
        self.threads = [t for t in threading.enumerate() if t not in before]

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            for t in self.threads:                           # 창 스레드가 끝나기 전에 종료하면 세그폴트
                t.join(5)
