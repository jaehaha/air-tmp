"""팔 제어: 관절 단위(rad) 변환, 안전 필터, 경로 실행. 모터(OmxMotors)와 시뮬(SimMotors) 공용."""
import signal
import time

import numpy as np

from .kinematics import Kinematics
from .planner import Planner

TURN = 2 * np.pi * 4096 / 4095          # 모터 한 바퀴 (LeRobot 각도 단위 기준)
TRACK_STEPS = 5          # 연속으로 이만큼 못 따라가면 정지


def describe(kin, q):
    p = kin.fk(q)[0] * 1000
    return (f"현재 좌표: x {p[0]:.1f}, y {p[1]:.1f}, z {p[2]:.1f} mm, yaw {np.rad2deg(kin.yaw(q)):.0f}°, "
            f"기울기 {np.rad2deg(kin.tilt(q)):.0f}°  "
            f"(관절 {np.round(np.rad2deg(q), 1).tolist()}°)")


class Arm:
    def __init__(self, cfg, motors):
        self.r, self.mo, self.motors = cfg["robot"], cfg["motion"], motors
        self.kin = Kinematics(self.r["joint_min"], self.r["joint_max"])
        self.planner = Planner(self.kin, self.r["home"], self.mo, cfg["bowl"])
        self.dt = 1 / self.mo["hz"]
        self.bowl = self.bowl_q = None      # 저장한 그릇 위치와 그 위의 관절 자세 (goto.py)
        self.moved, self.bowl_err = 0.0, ""
        self.general = False                # 그릇을 볼 때마다 새 위치로 바꿈 (goto.py --general)
        self.held = None                    # 마지막 grasp에서 집었는지 (1 / 0, 모르면 None)
        self.grip = None                    # 그리퍼 명령 (1 열림 .. 0 닫힘)
        self.stop = False
        self._t = None
        self._cmd = None                    # 마지막으로 보낸 관절 명령
        self._turn = None                   # 모터가 센 바퀴 수 (전원/모드가 바뀌면 달라짐)

    # ------------------------------------------------------------ 상태
    def joints(self):
        q = self.r["sign"] * np.deg2rad(self.motors.read()[0]) + self.r["offset"]
        if self._turn is None:                               # -180..180도가 되는 바퀴 수
            self._turn = TURN * np.round(q / TURN)
        return q - self._turn

    def enable(self):
        """모터 설정 + 토크. 모터 재시작과 모드 변경으로 바퀴 수가 달라질 수 있어 다시 셈."""
        self.motors.enable()
        self._turn = self._cmd = None
        self.joints()

    def start(self):
        """다음 이동의 시작 관절. 처짐이 쌓이지 않게, 팔이 그대로 있으면 마지막 명령에서 이어감."""
        q = self.joints()
        return q if self._cmd is None or np.abs(self._cmd - q).max() > 0.1 else self._cmd.copy()

    def tcp(self):
        return self.kin.fk(self.joints())[0]

    def take_over(self):
        """지금 그리퍼 명령을 이어받음 (쥔 물체를 놓치지 않게)."""
        r = self.r
        g = (self.motors.grip_goal() - r["gripper_closed_pct"]) / (r["gripper_open_pct"] - r["gripper_closed_pct"])
        self.grip = float(np.clip(g, 0, 1))

    # ------------------------------------------------------------ 명령
    def _send(self, q, grip):
        r, self._cmd = self.r, np.array(q)
        self.motors.write(np.rad2deg((q + self._turn - r["offset"]) / r["sign"]),
                          r["gripper_closed_pct"] + grip * (r["gripper_open_pct"] - r["gripper_closed_pct"]))

    def _pace(self):
        if not self.motors.realtime:
            return
        now = time.perf_counter()
        if self._t is None or now > self._t + self.dt:       # 처음이거나 밀렸으면 다시 맞춤
            self._t = now
        self._t += self.dt
        time.sleep(max(self._t - now, 0))

    def run(self, segs, grip=None, grip_after=0.0):
        """[(이름, 관절 경로)] 실행. 반환: 멈춘 이유 또는 None (정상 도착). grip은 경로를 grip_after (0..1)만큼 간 뒤부터 움직임."""
        grip = self.grip if grip is None else float(np.clip(grip, 0, 1))
        wait = int(grip_after * sum(len(q) for _, q in segs))
        dq, dg, up = (self.mo[k] * self.dt for k in ("max_joint_vel", "max_gripper_rate", "grip_open_rate"))
        last, bad, self.stop, self._t = self.start(), 0, False, None
        lo, hi = np.minimum(self.kin.lo, last), np.maximum(self.kin.hi, last)      # 접힌 자세에서 시작하는 경우
        old = signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        try:
            for name, qs in [*segs, (None, np.repeat(segs[-1][1][-1:], self.mo["hz"] // 2, 0))]:     # 끝에서 0.5초 유지
                if name:
                    print(f"  {name} ({len(qs) * self.dt:.1f}초)", flush=True)
                for q in qs:
                    if self.stop:
                        return self.halt("Ctrl-C")
                    if (q < lo - 0.01).any() or (q > hi + 0.01).any():
                        return self.halt("관절 한계를 넘는 명령")
                    last = last + np.clip(q - last, -dq, dq)
                    wait -= 1
                    if wait < 0:
                        self.grip += float(np.clip(grip - self.grip, -dg, up))
                    self._send(last, self.grip)
                    self._pace()
                    bad = bad + 1 if np.abs(last - self.joints()).max() > self.mo["track_err"] else 0
                    if bad >= TRACK_STEPS:
                        return self.halt("팔이 명령을 따라가지 못함 (무언가에 걸렸을 수 있음)")
        except Exception:
            self.halt("오류")
            raise
        finally:
            signal.signal(signal.SIGINT, old)

    def state(self):
        """측정한 관절, 그리퍼 (1 열림 .. 0 닫힘)."""
        r = self.r
        return self.joints(), float((self.motors.read()[1] - r["gripper_closed_pct"]) / (r["gripper_open_pct"] - r["gripper_closed_pct"]))

    def servo(self, control, seconds, center, radius, patient=False):
        """control(관절, 그리퍼) -> (관절 목표, 그리퍼 목표) 또는 None(끝)을 주기마다 실행. 반환: 멈춘 이유 또는 None.

        run과 같은 안전 한계에 더해, 테이블 / 자기 충돌 / center에서 옆으로 radius를 넘는 명령은 보내지 않고 제자리 유지.
        patient = 금지된 쪽으로 계속 가려고 해도 멈추지 않고 기다림 (사람이 조종할 때)."""
        dq, dg = self.mo["max_joint_vel"] * self.dt, self.mo["max_gripper_rate"] * self.dt
        last, bad, blocked, self.stop, self._t = self.start(), 0, 0, False, None
        old = signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        try:
            for _ in range(int(seconds * self.mo["hz"])):
                q, g = self.state()
                bad = bad + 1 if np.abs(last - q).max() > self.mo["track_err"] else 0
                if bad >= TRACK_STEPS:
                    return self.halt("팔이 명령을 따라가지 못함 (무언가에 걸렸을 수 있음)")
                out = control(q, g)
                if self.stop:
                    return self.halt("Ctrl-C")
                if out is None:
                    return None
                if not np.isfinite(out[0]).all() or not np.isfinite(out[1]):
                    return self.halt("모델 출력이 숫자가 아님")
                new = last + np.clip(np.clip(out[0], self.kin.lo, self.kin.hi) - last, -dq, dq)
                self.grip += float(np.clip(np.clip(out[1], 0, 1) - self.grip, -dg, dg))
                (z0, _), (z, hit) = self.planner.col.check(last, g), self.planner.col.check(new, g)
                off0, off = (np.linalg.norm(self.kin.fk(v)[0][:2] - center) for v in (last, new))
                if hit or (z < self.mo["table_clear"] and z <= z0) or (off > radius and off >= off0):
                    blocked += 1
                    if blocked > self.mo["hz"] and not patient:
                        return self.halt("모델이 1초 넘게 금지된 쪽으로 가려고 함 ("
                                         + ("그릇에 부딪힘" if hit and "bowl" in hit else "로봇끼리 부딪힘" if hit else "테이블에 닿음" if z < self.mo["table_clear"] else "블럭에서 너무 멀어짐") + ")")
                else:
                    last, blocked = new, 0
                self._send(last, self.grip)
                self._pace()
            return self.halt(f"{seconds}초 안에 끝나지 않음")
        except BaseException:
            self.halt("오류")
            raise
        finally:
            signal.signal(signal.SIGINT, old)

    def halt(self, why):
        """지금 자세로 정지. 그리퍼 명령은 유지."""
        self._send(self.joints(), self.grip)
        return why
