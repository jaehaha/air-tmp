"""FK / IK (numpy). model/kinematics.json = omx_f.xml에서 뽑은 관절 체인과 TCP.

TCP는 두 손가락 사이의 잡는 점. IK 목표 = TCP 위치 + 그리퍼 기울기 tilt (0 = 수직 아래, + = 손끝이 베이스 바깥쪽을 향함)
(+ 선택: 손가락이 벌어지는 방향 yaw. 안 주면 손목 회전 관절은 q_init의 각도 그대로)."""
import json
from dataclasses import dataclass

import numpy as np

from .config import MODEL


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    pos_err: float      # [m]
    ang_err: float      # [rad]


def quat2mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def axis_angle(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


class Kinematics:
    def __init__(self, joint_min, joint_max):
        c = json.loads((MODEL / "kinematics.json").read_text())
        rng = np.asarray(c["joint_range"], float)
        self.joints = list(c["arm_joints"])
        self.n = len(self.joints)
        self.lo, self.hi = np.maximum(rng[:, 0], joint_min), np.minimum(rng[:, 1], joint_max)
        self.approach, self.closing = np.asarray(c["approach_axis"], float), np.asarray(c["closing_axis"], float)
        self._bodies = [(b["parent"], np.asarray(b["pos"], float), quat2mat(b["quat"]),
                         [(j["index"], np.asarray(j["pos"], float), np.asarray(j["axis"], float), j["qpos0"])
                          for j in b["joints"]]) for b in c["bodies"]]
        s = c["site"]
        self._tcp = s["body"], np.asarray(s["pos"], float), quat2mat(s["quat"])

    def _forward(self, q):
        """TCP 위치, 회전, 관절 축의 월드 위치와 방향."""
        pos, mat, anchors, axes = [], [], np.zeros((self.n, 3)), np.zeros((self.n, 3))
        for parent, bp, bR, joints in self._bodies:
            pp, pR = (np.zeros(3), np.eye(3)) if parent < 0 else (pos[parent], mat[parent])
            p, R = pp + pR @ bp, pR @ bR
            for k, jp, ax, q0 in joints:
                anchors[k], axes[k] = p + R @ jp, R @ ax
                R = R @ axis_angle(ax, q[k] - q0)
                p = anchors[k] - R @ jp
            pos.append(p)
            mat.append(R)
        b, tp, tR = self._tcp
        return pos[b] + mat[b] @ tp, mat[b] @ tR, anchors, axes

    def fk(self, q):
        """TCP 위치 [m], 회전 행렬 (베이스 좌표계)."""
        return self._forward(np.asarray(q, float))[:2]

    def yaw(self, q):
        c = self.fk(q)[1] @ self.closing
        return float(np.arctan2(c[1], c[0]))

    def tilt(self, q):
        """그리퍼가 수직 아래에서 바깥쪽으로 기운 각도 [rad]. 팔은 베이스 회전 방향의 수직면 안에서만 기울 수 있음."""
        a = self.fk(q)[1] @ self.approach
        return float(np.arctan2(a[0] * np.cos(q[0]) + a[1] * np.sin(q[0]), -a[2]))

    def ik(self, target, yaw=None, q_init=None, tilt=0.0, restarts=6, pos_tol=2e-4, ang_tol=2e-3):
        target = np.asarray(target, float)
        mid = np.clip(np.zeros(self.n), self.lo, self.hi)
        mid[0] = np.clip(np.arctan2(target[1], target[0]), self.lo[0], self.hi[0])
        seeds = ([] if q_init is None else [np.asarray(q_init, float)]) + [mid]
        rng = np.random.default_rng(0)                    # 같은 입력이면 항상 같은 해
        for _ in range(restarts):
            s = rng.uniform(np.maximum(self.lo, -1.6), np.minimum(self.hi, 1.6))
            s[0] = mid[0]
            seeds.append(s)
        if yaw is None and q_init is not None:            # 방향을 안 정하면 손목 회전은 q_init의 각도 그대로
            for s in seeds[1:]:
                s[-1] = seeds[0][-1]
        best = None
        for s in seeds:
            r = self._solve(s, target, yaw, tilt, pos_tol, ang_tol)
            if r.success:
                return r
            if best is None or r.pos_err + 0.05 * r.ang_err < best.pos_err + 0.05 * best.ang_err:
                best = r
        return best

    def _solve(self, q, target, yaw, tilt, pos_tol, ang_tol, iters=200, damping=1e-3, w_ang=0.3):
        """Damped least squares."""
        q = np.clip(q, self.lo, self.hi)
        for it in range(iters + 1):
            p, R, anchors, axes = self._forward(q)
            a = R @ self.approach
            want_a = np.array([np.sin(tilt) * np.cos(q[0]), np.sin(tilt) * np.sin(q[0]), -np.cos(tilt)])
            e_pos, e_ang = target - p, np.cross(a, want_a)
            if yaw is not None:
                d = np.array([np.cos(yaw), np.sin(yaw), 0.0])          # 위에서 본 방향이 yaw이고 a와 수직인 축
                d[2] = (want_a @ d) / np.cos(tilt)
                c, want = R @ self.closing, d / np.linalg.norm(d)
                e_ang = e_ang + np.cross(c, want if c @ want >= 0 else -want)      # 두 손가락은 대칭
            pe, ae = np.linalg.norm(e_pos), np.linalg.norm(e_ang)
            ok = pe < pos_tol and ae < ang_tol and a @ want_a > 0
            if ok or it == iters:
                return IKResult(q, bool(ok), float(pe), float(ae))
            Jp, Jr = np.cross(axes, p - anchors).T, axes.T
            if yaw is None:
                Jr = (np.eye(3) - np.outer(a, a)) @ Jr
            J = np.vstack([Jp, w_ang * Jr])
            if yaw is None:
                J[:, -1] = 0                              # 손목 회전은 위치와 기울기에 거의 무관 (TCP가 축에서 1.6 mm): 쓰지 않고 고정
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), np.r_[e_pos, w_ang * e_ang])
            q = np.clip(q + dq * min(1.0, 0.3 / max(np.linalg.norm(dq), 1e-12)), self.lo, self.hi)
