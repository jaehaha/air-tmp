"""충돌 없는 경로 계획: 수직으로 들어 올림 -> 목표 위로 이동 -> 수직으로 내려감.

충돌 검사 대상은 테이블(z = 0), 로봇 자신, 위치를 아는 그릇 하나. 큐브 같은 다른 물건은 모름."""
import mujoco
import numpy as np

from .config import MODEL


class PlanError(Exception):
    pass


def min_jerk(n):
    """0 -> 1 로 부드럽게 가는 값 n개 (0 제외, 1 포함). 최고 속도 = 평균의 1.875배."""
    t = np.linspace(0, 1, n + 1)[1:]
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def start_point(x, y, size, above, ahead, side=0.0):
    """block의 TCP 목표 [m]: 블럭 윗면 + above, 베이스에서 블럭으로 뻗는 방향으로 ahead만큼 더 앞, side만큼 왼쪽
    (goto.py, sim.py, gen.py가 같이 씀)."""
    c, s = np.array([x, y]) / max(np.hypot(x, y), 1e-6)
    return np.array([x + ahead * c - side * s, y + ahead * s + side * c, size + above])


class Collision:
    """로봇 메시(볼록 껍질)와 테이블 평면, 그릇(속이 찬 원기둥)."""

    def __init__(self, kin, self_clear, bowl):
        s = mujoco.MjSpec.from_file(str(MODEL / "omx_f.xml"))
        b = s.worldbody.add_body(name="bowl", mocap=True, pos=[0, 0, -9])          # 위치를 알기 전에는 멀리 치워둠
        b.add_geom(name="bowl", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[bowl["top_diameter"] / 2, bowl["height"] / 2, 0])
        self.m = s.compile()
        self.bowl_h, self.bowl_clear, self.bowl_geom = bowl["height"], bowl["clear"], self.m.geom("bowl").id
        self.d = mujoco.MjData(self.m)
        self.self_clear = self_clear
        self.m.geom_margin[:] = self_clear
        self.m.geom_margin[self.bowl_geom] = self.bowl_clear
        self.arm = [self.m.joint(j).qposadr[0] for j in kin.joints]
        self.fingers = [self.m.joint(f"gripper_joint_{i}").qposadr[0] for i in (1, 2)]
        base = self.m.body("link0").id
        self.verts = {}
        for g in range(self.m.ngeom):
            if self.m.geom_contype[g] and self.m.geom_bodyid[g] != base:
                i = self.m.geom_dataid[g]
                if i < 0:
                    continue
                self.verts[g] = self.m.mesh_vert[self.m.mesh_vertadr[i]:][:self.m.mesh_vertnum[i]]

    def set_bowl(self, x, y):
        self.d.mocap_pos[0] = x, y, self.bowl_h / 2

    def check(self, q, grip):
        """(테이블 간격 [m], 부딪히는 부품 쌍 또는 None)"""
        self.d.qpos[self.arm] = q
        self.d.qpos[self.fingers] = grip, -grip
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        z = min((v @ self.d.geom_xmat[g].reshape(3, 3)[2]).min() + self.d.geom_xpos[g][2] for g, v in self.verts.items())
        for c in self.d.contact[:self.d.ncon]:
            names = tuple(self.m.body(self.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            if c.dist < (self.bowl_clear if "bowl" in names else self.self_clear) and set(names) != {"bowl", "link0"}:
                return z, names
        return z, None


class Planner:
    def __init__(self, kin, home, motion, bowl):
        self.kin, self.home, self.mo = kin, np.asarray(home, float), motion
        self.col = Collision(kin, motion["self_clear"], bowl)

    def _steps(self, seconds):
        return max(int(round(seconds * self.mo["hz"])), 2)

    # ------------------------------------------------------------ 구간 만들기
    def joint_seg(self, q0, q1, speed):
        n = self._steps(np.abs(q1 - q0).max() / speed * 1.875)
        return q0 + min_jerk(n)[:, None] * (q1 - q0)

    def line_seg(self, q0, p1, speed=None):
        """TCP 직선 이동 (방향 유지). speed [m/s] = 최고 속도 (기본: line_speed)."""
        p0, yaw, tilt, q, out = self.kin.fk(q0)[0], self.kin.yaw(q0), self.kin.tilt(q0), q0, []
        for s in min_jerk(self._steps(np.linalg.norm(p1 - p0) / (speed or self.mo["line_speed"]) * 1.875)):
            r = self.kin.ik(p0 + s * (p1 - p0), yaw, q, tilt, restarts=0, pos_tol=2e-5, ang_tol=2e-4)
            if not r.success:
                raise PlanError("직선 이동 중 팔이 닿지 않는 구간이 있어요")
            q = r.q
            out.append(q)
        return np.array(out)

    def goal_q(self, p, yaw, q_init, tilt):
        r = self.kin.ik(p, yaw, q_init, tilt, restarts=2)
        if not r.success:
            raise PlanError(f"({', '.join(f'{v * 1000:.0f}' for v in p)}) mm에 닿을 수 없어요")
        return r.q

    # ------------------------------------------------------------ 검사
    def verify(self, q0, qs, grip, transit):
        """구간 전체를 검사하고 테이블과의 최소 간격을 돌려줌."""
        path = np.vstack([q0, qs])
        dq = np.abs(np.diff(path, axis=0)).max()
        if dq > self.mo["max_joint_vel"] / self.mo["hz"]:
            raise PlanError("관절이 너무 빨리 움직여야 하는 구간이 있어요 (특이 자세 근처)")
        lo, hi = np.minimum(self.kin.lo, q0), np.maximum(self.kin.hi, q0)       # 한계 밖에서 시작하면 돌아오기만
        if (qs < lo - 1e-6).any() or (qs > hi + 1e-6).any():
            raise PlanError("관절 한계를 넘어요")
        step = max(int(0.02 / max(dq, 1e-6)), 1)                             # 관절 0.02 rad마다
        res = [self.col.check(path[i], grip) for i in sorted({*range(0, len(path), step), len(path) - 1})]
        near = True                                                          # 그릇 가까이에서 시작하면 위로 벗어나는 것만 허용
        for i, (h, hit) in enumerate(res):
            near = near and bool(hit) and "bowl" in hit and (i == 0 or h > res[i - 1][0] - 1e-4) and i < len(res) - 1
            if hit and not near:
                raise PlanError("그릇에 너무 가까워요" if "bowl" in hit else f"로봇끼리 부딪혀요 ({hit[0]} - {hit[1]})")
        z = np.array([r[0] for r in res])
        clear = self.mo["table_clear"]
        need = max(min(self.mo["transit_clear"], z[0], z[-1]) - 1e-3, clear) if transit else clear
        if z[-1] < clear:
            raise PlanError(f"목표에서 손끝이 테이블에 닿아요 (간격 {z[-1] * 1000:.0f} mm). z를 높이세요")
        if z[1:].min() < min(need, z[0] + 1e-4):                             # 낮게 시작했으면 더 내려가지만 않게
            raise PlanError(f"이동 중 테이블에 너무 가까워요 (간격 {z.min() * 1000:.0f} mm)")
        return z[1:].min()

    # ------------------------------------------------------------ 계획
    def plan(self, q0, target, yaw, grip, tilts=None, roll=None, speed=None):
        """[(이름, 관절 경로)], 테이블 최소 간격. target None = 홈. tilts = 시도할 기울기 [deg] 순서 (기본: 수직부터).

        yaw None = 손목 회전 관절(그리퍼 바로 앞)을 블럭 면에 맞춰 돌리지 않음. 도착 각도는 roll [rad], 안 주면 지금 각도
        (goto.py의 block과 sim.py는 home의 각도를 줌: 어디서 출발해도 같은 시작 자세).
        speed = 옆으로 이동할 때의 관절 속도 [rad/s] (기본: 홈은 home_speed, 나머지는 joint_speed)."""
        q0 = np.asarray(q0, float)
        errs, reached = [], False
        speed = speed or self.mo["home_speed" if target is None else "joint_speed"]
        if target is None:
            tilts = (0,)
        elif tilts is None:
            tilts = range(0, int(self.mo["max_tilt_deg"]) + 1, 5)
        for deg in tilts:
            tilt = np.deg2rad(deg)
            if target is not None and not self.kin.ik(target, yaw, q0, tilt, restarts=2).success:
                continue
            reached = True
            for lift in (True, False):
                for via_home in (False, True):
                    for tz in self.mo["transit_z"]:
                        try:
                            return self._route(q0, target, yaw, tilt, grip, lift, via_home, tz, roll, speed)
                        except PlanError as e:
                            errs.append(str(e))
        if not reached:
            raise PlanError(f"({', '.join(f'{v * 1000:.0f}' for v in target)}) mm에는 그리퍼 기울기 "
                            f"{min(tilts)}~{max(tilts)}도로 닿을 수 없어요")
        raise PlanError("안전한 경로를 찾지 못했어요: " + " / ".join(dict.fromkeys(errs)))

    def plan_joints(self, q0, goal, grip, name):
        """정해진 관절 자세(goal)로 가는 [(이름, 관절 경로)], 테이블 최소 간격. home처럼 IK를 풀지 않고 home_speed로 감."""
        errs, goal = [], np.asarray(goal, float)
        for lift in (True, False):
            for via_home in (False, True):
                for tz in self.mo["transit_z"]:
                    q, segs = np.asarray(q0, float), []
                    p, now = self.kin.fk(q)[0], self.kin.tilt(q)
                    try:
                        if lift and p[2] < tz - 0.005 and -np.deg2rad(5) < now < np.deg2rad(self.mo["max_tilt_deg"] + 5):
                            segs.append(("들어 올림", self.line_seg(q, np.r_[p[:2], tz]), False))
                            q = segs[-1][1][-1]
                        if via_home:
                            segs.append(("홈으로", self.joint_seg(q, self.home, self.mo["home_speed"]), True))
                            q = self.home
                        segs.append((name, self.joint_seg(q, goal, self.mo["home_speed"]), True))
                        clear, q = [], np.asarray(q0, float)
                        for _, qs, transit in segs:
                            clear.append(self.verify(q, qs, grip, transit))
                            q = qs[-1]
                        return [s[:2] for s in segs], min(clear)
                    except PlanError as e:
                        errs.append(str(e))
        raise PlanError("안전한 경로를 찾지 못했어요: " + " / ".join(dict.fromkeys(errs)))

    def _route(self, q, target, yaw, tilt, grip, lift, via_home, tz, roll, speed):
        segs, clear = [], []

        def add(name, qs, transit):
            nonlocal q
            clear.append(self.verify(q, qs, grip, transit))
            segs.append((name, qs))
            q = qs[-1]

        def seed():                                                          # IK 시작값. yaw를 안 정하면 손목 회전은 이 값에 머묾
            return q if yaw is not None or roll is None else np.r_[q[:-1], roll]
        p, now = self.kin.fk(q)[0], self.kin.tilt(q)
        down = -np.deg2rad(5) < now < np.deg2rad(self.mo["max_tilt_deg"] + 5)
        if target is not None and abs(now - tilt) < np.deg2rad(5) and np.linalg.norm(target - p) < 0.03:       # 가까우면 바로
            add("직선 이동", self.line_seg(q, target) if yaw is None and roll is None
                else self.joint_seg(q, self.goal_q(target, yaw, seed(), tilt), speed), False)
            return segs, min(clear)
        if lift and down and p[2] < tz - 0.005:
            add("들어 올림", self.line_seg(q, np.r_[p[:2], tz]), False)
        if via_home or target is None:
            add("홈으로", self.joint_seg(q, self.home, speed), True)
        if target is not None:
            hover = np.r_[target[:2], max(tz, target[2])]
            add("목표 위로 이동", self.joint_seg(q, self.goal_q(hover, yaw, seed(), tilt), speed), True)
            if hover[2] > target[2] + 1e-4:
                add("내려감", self.line_seg(q, target), False)
        return segs, min(clear)
