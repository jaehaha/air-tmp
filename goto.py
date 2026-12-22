#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """베이스 기준 좌표를 입력하면 충돌 없는 경로를 계획해 팔(TCP)을 그 위치로 옮깁니다.

    ./goto.py                 실물 로봇. 이동할 때마다 계획을 보여주고 y를 눌러야 움직임
    ./goto.py --sim           MuJoCo 창에서 실행 (로봇 불필요, 확인 없이 바로 움직임)
    ./goto.py --release       실물의 토크 풀기 (팔이 처지니 손으로 받칠 것)
    ./goto.py --watch         실물의 관절 각도와 좌표를 계속 표시 (읽기 전용, 팔을 손으로 움직이며 확인)

입력:  x y z          목표 [mm], 예: 180 0 100
       x y z yaw      그리퍼가 벌어지는 방향까지 지정 [deg] (0 = x축, 90 = y축)
       block          카메라로 블럭을 찾아 그 위(윗면 + 6 cm)로 이동. 손끝을 앞쪽으로 45도 기울임. block 2 = 두 번째 블럭
       grasp          학습된 모델로 블럭을 집음. 블럭 위가 아니면 먼저 block을 실행. grasp 2 = 두 번째 블럭
       bowl           그릇을 찾아 테두리 중심의 8 cm 위로 이동 (그리퍼 각도는 자유, 그리퍼는 그대로 쥔 채)
       home / open / close / where
       release        토크를 풀고 종료.  q = 토크를 켠 채 종료

원점 = 베이스 중심의 테이블 윗면, +x 로봇 정면, +y 로봇 왼쪽, +z 위 (calib.py와 같음).
TCP는 두 손가락 사이의 잡는 점이고 (손끝은 그보다 약 17 mm 아래), 그리퍼는 수직 아래를 봅니다.
수직으로 안 닿는 곳은 바깥쪽으로 필요한 만큼만 기울입니다 (최대 config.yaml의 max_tilt_deg).
이동 중 Ctrl-C = 그 자리에 정지. 설정은 config.yaml.
충돌 검사 대상은 테이블, 로봇 자신, 카메라로 찾은 그릇입니다. 큐브, 카메라 거치대 같은 물건은 모릅니다."""
import argparse
import os
import sys
import time

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")      # 화면이 없을 때 시뮬 카메라 그리기 (mujoco를 부르기 전에)

import cv2
import numpy as np

import calib
import detect
import policy
from robot import config
from robot.arm import Arm, describe
from robot.omx import MotorError, OmxMotors
from robot.planner import PlanError
from robot.sim import SimCameras, SimMotors

GRIP_OPEN, GRIP_CLOSED = 0.5, 0.0        # 0.5 = 손끝 간격 약 6 cm


def yes(msg):
    return input(f"{msg} y를 누르세요 > ").strip().lower() == "y"


def start_real(arm):
    """연결 -> 좌표 확인 -> 토크. 사용자가 확인하지 않으면 모터에 아무것도 쓰지 않고 False."""
    m = arm.motors
    m.open()
    print(describe(arm.kin, arm.joints()))
    if not yes("위 좌표가 실제 그리퍼 위치와 맞는지 자로 확인하세요 (다르면 움직이면 안 됨). 맞으면"):
        return False
    if m.holding():
        print("토크가 켜진 상태를 그대로 이어받았어요")
    else:
        while True:
            z, hit = arm.planner.col.check(arm.joints(), 0.5)
            if not hit and z > arm.mo["table_clear"]:
                break
            if not yes("팔이 접혀 있어 안전하게 출발할 수 없어요. 손으로 팔을 들어 펴고 (그리퍼가 아래를 보게)"):
                return False
        print(describe(arm.kin, arm.joints()))
        if not yes("모터를 설정하는 동안 토크가 꺼져 팔이 처져요. 팔을 손으로 받치고"):
            return False
        arm.enable()
        print("토크를 켰어요. 천천히 손을 떼세요")
    return True


def go(arm, target, yaw, confirm, tilts=None):
    segs, clear = arm.planner.plan(arm.start(), target, yaw, arm.grip, tilts)
    tilt = np.rad2deg(arm.kin.tilt(segs[-1][1][-1]))
    print(f"계획: {' -> '.join(n for n, _ in segs)}, {sum(len(q) for _, q in segs) * arm.dt:.1f}초, "
          f"테이블과 최소 간격 {clear * 1000:.0f} mm, 그리퍼 기울기 {tilt:.0f}°")
    if confirm and not yes("주변에 물건과 손이 없으면"):
        print("취소했어요")
        return False
    why = arm.run(segs)
    print(describe(arm.kin, arm.joints()))
    if why:
        print(f"[정지] {why}")
    elif target is not None:
        print(f"도착. 목표와의 차이 {np.linalg.norm(arm.tcp() - target) * 1000:.1f} mm (관절 값으로 계산)")
    return not why


def look(arm):
    """블럭 목록, 그릇 또는 None. 찾은 그릇은 장애물로 기억 (이후의 모든 이동이 피해 감)."""
    sim, real = isinstance(arm.motors, SimMotors), os.path.exists(arm.cfg["overview"]["device"])
    if sim and not real:
        print("[참고] overview 카메라가 없어 시뮬레이터 안의 블럭과 그릇 위치를 그대로 써요")
        cubes, bowl = [arm.motors.cube()], arm.motors.bowl()
    else:
        try:
            cubes, bowl = detect.look()
        except calib.CalibError as e:
            raise PlanError(str(e)) from e
    if bowl:
        arm.bowl = bowl
        arm.planner.col.set_bowl(bowl.x, bowl.y)
        if sim and real:
            arm.motors.place_bowl(bowl.x, bowl.y)
    return cubes, bowl


def find_block(arm, k):
    cubes, _ = look(arm)
    if len(cubes) < k:
        raise PlanError(f"{k}번 블럭이 없어요")
    c = cubes[k - 1]
    if isinstance(arm.motors, SimMotors) and os.path.exists(arm.cfg["overview"]["device"]):      # 실물 카메라로 본 블럭을 시뮬에도 놓음
        arm.motors.place_cube(c.x, c.y, c.yaw)
    print(f"블럭 {k}: ({c.x * 1000:.0f}, {c.y * 1000:.0f}) mm")
    return c


def go_bowl(arm, confirm):
    """그릇 테두리 중심의 위로 이동. 그리퍼 각도는 자유: 관절을 가장 적게 움직이는 기울기부터 시도."""
    _, bowl = look(arm)
    if not bowl:
        if arm.bowl is None:
            raise PlanError("그릇을 찾지 못했어요. 팔이 가리고 있으면 home으로 비킨 뒤 다시 하세요")
        bowl = arm.bowl
        print("[주의] 지금은 그릇이 안 보여 마지막으로 찾은 위치를 써요. 그릇을 옮겼다면 취소하세요")
    bc, q = arm.cfg["bowl"], arm.start()
    target = np.array([bowl.x, bowl.y, bc["height"] + bc["above"]])
    print(f"그릇 위로: ({', '.join(f'{v * 1000:.0f}' for v in target)}) mm")
    turn = {}
    for deg in range(0, int(arm.mo["max_tilt_deg"]) + 1, 5):
        r = arm.kin.ik(target, None, q, np.deg2rad(deg), restarts=2)
        if r.success:
            turn[deg] = np.abs(r.q - q).max()
    if not turn:
        raise PlanError("그릇이 너무 멀거나 가까워 닿을 수 없어요. 그릇을 옮기세요")
    go(arm, target, None, confirm, sorted(turn, key=turn.get))


def go_above(arm, c, confirm, tilt):
    """블럭 위로 이동. 손끝을 tilt [deg]만큼 바깥쪽으로 기울이고 (안 닿으면 5도씩 세움) 블럭 면에 맞춰 돌림.

    도착하면 arm.cube에 블럭을 기억."""
    arm.cube, cube = None, arm.cfg["cube"]
    target = np.array([c.x, c.y, cube["size"] + cube["above"]])
    print(f"블럭 위로: ({', '.join(f'{v * 1000:.0f}' for v in target)}) mm")
    err, q = None, arm.start()
    turns = sorted((c.yaw + i * np.pi / 2 for i in range(2)), key=lambda y: abs(arm.kin.ik(target, y, q, np.deg2rad(tilt)).q[4]))
    for yaw in turns:                                     # 면 방향 두 가지 중 손목을 덜 비트는 쪽부터 (모델이 학습한 자세)
        try:
            if go(arm, target, yaw, confirm, range(tilt, -1, -5)):
                arm.cube = c
            return
        except PlanError as e:
            err = err or e
    raise err


def load_model(arm):
    print("grasp 모델을 불러오는 중...", flush=True)
    t = time.time()
    arm.act = policy.Act(arm.cfg["policy"]["path"])
    print(f"모델 준비 완료 ({arm.act.dev}, {time.time() - t:.1f}초)")


def grasp(arm, k, confirm):
    """블럭 위에서 학습된 모델을 실행해 집음."""
    pc, cc = arm.cfg["policy"], arm.cfg["cube"]
    above = arm.cube and np.linalg.norm(arm.tcp() - [arm.cube.x, arm.cube.y, cc["size"] + cc["above"]]) < 0.015
    if k or not above or abs(arm.kin.tilt(arm.start())) > np.deg2rad(3):          # 모델은 수직 자세만 학습했음
        go_above(arm, find_block(arm, k or 1) if k or not above else arm.cube, confirm, 0)
        if arm.cube is None:
            return
    c = arm.cube
    r = np.hypot(c.x, c.y)
    if not pc["radius"][0] <= r <= pc["radius"][1] or abs(arm.kin.tilt(arm.start())) > np.deg2rad(3):
        raise PlanError(f"블럭이 베이스에서 {r * 100:.1f} cm에 있어요. 모델은 {pc['radius'][0] * 100:.1f}~{pc['radius'][1] * 100:.1f} cm에서 "
                        "그리퍼를 수직으로 한 자세만 학습했어요. 블럭을 옮기세요")
    if abs(arm.grip - GRIP_OPEN) > 0.02:
        set_grip(arm, GRIP_OPEN)
    cams = log = None
    try:
        if arm.act is None:
            load_model(arm)
        cams = SimCameras(arm.motors, arm.kin) if isinstance(arm.motors, SimMotors) else policy.RealCameras(arm.cfg)
        obs = policy.Observer(cams, arm.kin, arm.act.hw, c, cc["size"])
        out = calib.HERE / "out"
        out.mkdir(exist_ok=True)
        log = cv2.VideoWriter(str(out / "grasp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), arm.mo["hz"] / 3, (2 * arm.act.hw[1], arm.act.hw[0]))
        ctl = policy.Grasp(arm.act, obs, arm, pc, log)
        plan = ctl.first(*arm.state())
        cv2.imwrite(str(out / "grasp_first.png"), obs.picture())
        p = np.array([arm.kin.fk(a[:5])[0] for a in plan])
        low = p[p[:, 2].argmin()]
        miss = np.hypot(low[0] - c.x, low[1] - c.y)
        print(f"모델의 첫 예측 ({len(plan) * arm.dt:.0f}초): 높이 {low[2] * 1000:.0f} mm까지 내려가고, 그때 블럭 중심에서 옆으로 {miss * 1000:.0f} mm")
        if miss > 0.035 or low[2] > 0.05:
            print("[주의] 블럭 쪽으로 제대로 내려가지 않는 예측이에요. 카메라 화면이 학습 때와 달라 모델이 헷갈린 것일 수 있어요")
        if not obs.last["observation.images.wrist_mask"].any():
            print("[주의] 지금 위치에서는 블럭이 손목 카메라 화면 밖이에요")
        print(f"모델이 보는 화면: {out / 'grasp_first.png'}")
        if confirm and not yes("모델이 팔을 직접 움직여요. Ctrl-C로 멈출 수 있게 준비하고"):
            print("취소했어요")
            return
        arm.cube = None
        try:
            why = arm.servo(ctl, pc["timeout_s"], np.array([c.x, c.y]), pc["max_offset"])
        except (policy.PolicyError, PlanError) as e:
            why = str(e)
        print(describe(arm.kin, arm.joints()))
        result = {"held": "집기 성공 (그리퍼 위치로 판단)", "dropped": "들어 올리다 놓쳤어요", "missed": "못 집었어요"}
        print(f"[정지] {why}" if why else result[ctl.result])
        print(f"녹화: {out / 'grasp.mp4'}")
    except policy.PolicyError as e:
        raise PlanError(str(e)) from e
    finally:
        if log is not None:
            log.release()
        if cams is not None:
            cams.close()


def release(arm):
    """토크 풀기. 풀었으면 True."""
    if not yes("토크를 풀면 팔이 바로 처져요. 팔을 손으로 받치고"):
        print("토크를 그대로 뒀어요")
        return False
    arm.motors.release()
    print("토크를 풀었어요. 팔을 천천히 내려놓으세요")
    return True


def watch(arm):
    """관절 값만 계속 읽어서 표시. 모터에는 아무것도 쓰지 않음."""
    arm.motors.open()
    print("팔을 손으로 움직여 보세요 (Ctrl-C = 끝)")
    while True:
        print("\r" + describe(arm.kin, arm.joints()) + "   ", end="", flush=True)
        time.sleep(0.1)


def set_grip(arm, g):
    q = arm.start()
    for v in np.linspace(arm.grip, g, 6):
        z, hit = arm.planner.col.check(q, v)
        if z < arm.mo["table_clear"] or hit:
            raise PlanError("그 자세에서 그리퍼를 움직이면 부딪혀요. 먼저 팔을 올리세요")
    why = arm.run([("그리퍼", np.repeat(q[None], arm.mo["hz"] // 2, 0))], grip=g)
    if why:
        print(f"[정지] {why}")


def command(arm, line, cube, confirm):
    """한 줄 실행. False = 종료."""
    w = line.replace(",", " ").lower().split()
    if w and w[0] in ("q", "quit", "exit"):
        return False
    if w == ["where"]:
        print(describe(arm.kin, arm.joints()))
    elif w and w[0] == "grasp" and (len(w) == 1 or (len(w) == 2 and w[1].isdigit() and int(w[1]) > 0)):
        grasp(arm, int(w[1]) if len(w) == 2 else 0, confirm)
    elif w == ["bowl"]:
        go_bowl(arm, confirm)
    elif w == ["release"]:
        if not confirm:
            raise PlanError("release는 실물에서만 써요")
        return not release(arm)
    elif w == ["home"]:
        go(arm, None, None, confirm)
    elif w == ["open"]:
        set_grip(arm, GRIP_OPEN)
    elif w == ["close"]:
        set_grip(arm, GRIP_CLOSED)
    elif w and w[0] == "block" and (len(w) == 1 or (len(w) == 2 and w[1].isdigit() and int(w[1]) > 0)):
        go_above(arm, find_block(arm, int(w[1]) if len(w) == 2 else 1), confirm, int(cube["tilt_deg"]))
    elif w:
        try:
            v = [float(s) for s in w]
        except ValueError:
            v = []
        if len(v) not in (3, 4) or not np.isfinite(v).all():
            raise PlanError("입력 형식: x y z [yaw] (mm, deg) 또는 block / grasp / bowl / home / open / close / where / release / q")
        go(arm, np.array(v[:3]) / 1000, np.deg2rad(v[3]) if len(v) == 4 else None, confirm)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="실물 대신 MuJoCo 창에서 실행")
    ap.add_argument("--watch", action="store_true", help="실물 관절 값을 읽기만 해서 표시")
    ap.add_argument("--release", action="store_true", help="실물의 토크 풀기")
    a = ap.parse_args()
    if a.sim and (a.watch or a.release):
        ap.error("--watch와 --release는 실물에서만 써요")
    motors = None
    try:
        cfg = config.load()
        motors = SimMotors(cfg) if a.sim else OmxMotors(cfg["robot"]["port"])
        arm = Arm(cfg, motors)
        arm.cfg, arm.cube, arm.act, arm.bowl = cfg, None, None, None    # 위에 가 있는 블럭, 불러온 모델, 찾은 그릇
        if a.watch:
            watch(arm)
        if a.release:
            motors.open_port()
            release(arm)
            return
        try:
            load_model(arm)                 # 토크를 켜기 전에 미리
        except policy.PolicyError as e:
            print(f"[참고] {e}\n  grasp 외의 기능은 쓸 수 있어요")
        print(f"[{'시뮬레이터 (MuJoCo)' if a.sim else '실물 로봇'}]")
        if a.sim:
            note = motors.show()
            if note:
                print(f"[참고] {note}")
            print(describe(arm.kin, arm.joints()))
        elif not start_real(arm):
            print("모터를 건드리지 않고 종료해요")
            return
        arm.take_over()
        while True:
            x, y, z = arm.tcp() * 1000
            try:
                if not command(arm, input(f"\n[현재 {x:.0f} {y:.0f} {z:.0f}] 좌표 x y z [yaw] mm "
                                          "(block/grasp/bowl/home/open/close/where/release/q) > "), cfg["cube"], confirm=not a.sim):
                    break
            except PlanError as e:
                print(f"[안 움직임] {e}")
    except (KeyboardInterrupt, EOFError):
        print("\n종료해요")
    except (config.ConfigError, MotorError) as e:
        sys.exit(f"[중단] {e}")
    finally:
        if motors is not None:
            motors.close()                  # 실물은 토크를 켠 채 자세 유지


if __name__ == "__main__":
    main()
