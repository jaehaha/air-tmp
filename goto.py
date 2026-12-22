#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """베이스 기준 좌표를 입력하면 충돌 없는 경로를 계획해 팔(TCP)을 그 위치로 옮깁니다.

    ./goto.py                 실물 로봇. 명령을 입력하면 확인 없이 바로 움직임 (켤 때 좌표와 토크만 y로 확인)
    ./goto.py --sim           MuJoCo 창에서 실행 (로봇 불필요)
    ./goto.py --demo          start를 입력하면 블럭 집기 -> 그릇에 넣기를 계속 반복 (Ctrl-C = 정지).
                              실패하면 홈으로 가면서 다음 블럭을 찾고 경로를 계산해 바로 이어서 함
    ./goto.py --general       --demo와 같지만, 블럭을 집을 때마다 그릇을 다시 찾아 그 위치로 감 (그릇을 옮겨도 됨).
                              그릇이 안 보이면 블럭을 쥔 채 home으로 비켜서 다시 찾음
    ./goto.py --debug         grasp에서 모델이 예측할 때마다 내용을 표시하고 1초 기다린 뒤 움직임 (--demo, --general, --sim과 같이 쓸 수 있음)
    ./goto.py --dataset       실물 시연 모으기: block까지 자동으로 가고, 리더암으로 집는 것을 ~/air-real-dataset에 녹화 (--dataset 폴더)
    ./goto.py --release       실물의 토크 풀기 (팔이 처지니 손으로 받칠 것)
    ./goto.py --watch         실물의 관절 각도와 좌표를 계속 표시 (읽기 전용, 팔을 손으로 움직이며 확인)

입력:  x y z          목표 [mm], 예: 180 0 100
       x y z yaw      그리퍼가 벌어지는 방향까지 지정 [deg] (0 = x축, 90 = y축)
       block          카메라로 블럭을 찾아 그 위(윗면 + 9 cm, 3 cm 앞)로 이동. 손끝을 앞쪽으로 45도 기울임. block 2 = 두 번째 블럭
                      (손목 회전 모터는 home의 각도 그대로: 블럭 면에 맞춰 돌리지 않음)
       grasp          학습된 모델로 블럭을 집음. 블럭 위가 아니면 먼저 block을 실행. grasp 2 = 두 번째 블럭
       bowl           그릇 테두리 중심의 8 cm 위로 이동 (그리퍼는 그대로 쥔 채). 켤 때 찾아 저장한 관절 자세를 home처럼 씀
                      그릇을 옮겼으면 bowl new = 다시 찾아 저장
       home / open / close / where
       release        토크를 풀고 종료.  q = 토크를 켠 채 종료

원점 = 베이스 중심의 테이블 윗면, +x 로봇 정면, +y 로봇 왼쪽, +z 위 (calib.py와 같음).
TCP는 두 손가락 사이의 잡는 점이고 (손끝은 그보다 약 17 mm 아래), 그리퍼는 수직 아래를 봅니다.
수직으로 안 닿는 곳은 바깥쪽으로 필요한 만큼만 기울입니다 (최대 config.yaml의 max_tilt_deg).
이동 중 Ctrl-C = 그 자리에 정지. 설정은 config.yaml.
충돌 검사 대상은 테이블, 로봇 자신, 카메라로 찾은 그릇입니다. 큐브, 카메라 거치대 같은 물건은 모릅니다."""
import argparse
import contextlib
import io
import os
import select
import sys
import time
from pathlib import Path

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")      # 화면이 없을 때 시뮬 카메라 그리기 (mujoco를 부르기 전에)

import cv2
import numpy as np

import ahead
import calib
import detect
import held
import policy
import record
from robot import config
from robot.arm import Arm, describe
from robot.leader import Leader
from robot.omx import MotorError, OmxMotors
from robot.planner import PlanError, start_point
from robot.sim import SimCamera, SimMotors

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


def go(arm, target, yaw, tilts=None, roll=None, speed=None):
    return follow(arm, target, *arm.planner.plan(arm.start(), target, yaw, arm.grip, tilts, roll, speed))


def follow(arm, target, segs, clear, grip=None):
    """계획한 경로 실행. grip = 절반쯤 간 뒤 바꿀 그리퍼 값. 끝까지 갔으면 True."""
    tilt = np.rad2deg(arm.kin.tilt(segs[-1][1][-1]))
    print(f"계획: {' -> '.join(n for n, _ in segs)}, {sum(len(q) for _, q in segs) * arm.dt:.1f}초, "
          f"테이블과 최소 간격 {clear * 1000:.0f} mm, 그리퍼 기울기 {tilt:.0f}°")
    why = arm.run(segs, grip, 0.5)
    print(describe(arm.kin, arm.joints()))
    if why:
        print(f"[정지] {why}")
    elif target is not None:
        print(f"도착. 목표와의 차이 {np.linalg.norm(arm.tcp() - target) * 1000:.1f} mm (관절 값으로 계산)")
    return not why


def sim_scene(arm):
    """시뮬에서 전역 카메라가 없을 때 쓰는 (블럭 목록, 그릇). 카메라를 쓰면 None."""
    if isinstance(arm.motors, SimMotors) and not os.path.exists(arm.cfg["overview"]["device"]):
        return [arm.motors.cube()], arm.motors.bowl()


def know_bowl(arm, bowl):
    """처음 찾은 그릇의 위치와 그 위의 관절 자세를 저장 (장애물로도 기억). 그 뒤로는 home처럼 저장한 자세를 그대로 씀.

    저장한 뒤에 다른 곳에서 보이면 바꾸지 않고 arm.moved에 옮겨진 거리만 적어 둠 (--general은 새 위치로 바꿈)."""
    if not bowl:
        return
    if arm.bowl is not None:
        d = np.hypot(bowl.x - arm.bowl.x, bowl.y - arm.bowl.y)
        if not arm.general or d < 0.01:
            arm.moved = d if d > 0.02 and not arm.general else 0.0
            return
    arm.planner.col.set_bowl(bowl.x, bowl.y)
    if isinstance(arm.motors, SimMotors) and os.path.exists(arm.cfg["overview"]["device"]):
        arm.motors.place_bowl(bowl.x, bowl.y)
    arm.bowl, arm.bowl_q, arm.moved = bowl, None, 0.0
    try:
        arm.bowl_q = ahead.bowl_pose(arm.planner, arm.cfg, bowl.x, bowl.y)
    except PlanError as e:
        arm.bowl_err = str(e)


def moved_note(arm):
    if arm.moved:
        print(f"[주의] 그릇이 저장한 위치에서 {arm.moved * 100:.0f} cm 옮겨져 보여요. 저장한 위치로 가니, 옮겼다면 멈추고 "
              "start를 다시 하거나 bowl new를 하세요")


def find_bowl(arm):
    """그릇을 새로 찾아 위치와 자세를 저장. 못 찾으면 PlanError."""
    old, arm.bowl = arm.bowl, None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            look(arm)
    finally:
        found, arm.bowl = arm.bowl, arm.bowl or old
    if not found:
        raise PlanError("그릇을 찾지 못했어요. 팔이 가리고 있으면 home으로 비킨 뒤 다시 하세요")
    bowl_saved(arm)


def bowl_saved(arm):
    """저장한 그릇 자세를 표시. 닿을 수 없는 그릇이면 PlanError."""
    if arm.bowl_q is None:
        raise PlanError(arm.bowl_err)
    print(f"그릇 위치 저장: ({arm.bowl.x * 1000:.0f}, {arm.bowl.y * 1000:.0f}) mm, 그 위의 관절 {np.rad2deg(arm.bowl_q).round(1).tolist()}°")


def look(arm):
    """블럭 목록, 그릇 또는 None."""
    scene = sim_scene(arm)
    if scene:
        print("[참고] overview 카메라가 없어 시뮬레이터 안의 블럭과 그릇 위치를 그대로 써요")
    else:
        try:
            scene = detect.look()
        except calib.CalibError as e:
            raise PlanError(str(e)) from e
    know_bowl(arm, scene[1])
    return scene


def outside_bowl(arm, cubes):
    """그릇 영역 안의 것을 뺀 블럭 목록. 지금 그릇이 안 보여도 마지막으로 찾은 위치로 뺌."""
    return [c for c in cubes if arm.bowl is None or not detect.in_bowl(c, arm.bowl, arm.cfg["bowl"])]


def find_block(arm, k):
    cubes = outside_bowl(arm, look(arm)[0])
    if len(cubes) < k:
        raise PlanError(f"{k}번 블럭이 없어요")
    c = cubes[k - 1]
    if isinstance(arm.motors, SimMotors) and os.path.exists(arm.cfg["overview"]["device"]):      # 실물 카메라로 본 블럭을 시뮬에도 놓음
        arm.motors.place_cube(c.x, c.y, c.yaw)
    print(f"블럭 {k}: ({c.x * 1000:.0f}, {c.y * 1000:.0f}) mm")
    return c


def go_bowl(arm):
    """저장한 그릇 위 자세로 이동 (home처럼 관절 자세로). 아직 저장한 것이 없으면 먼저 찾음."""
    if arm.bowl is None:
        find_bowl(arm)
    elif arm.bowl_q is None:
        raise PlanError(arm.bowl_err)
    moved_note(arm)
    return follow(arm, *ahead.bowl_route(arm.planner, arm.start(), arm.grip, arm.bowl_q))


def go_above(arm, c, tilt, route=None, grip=None):
    """블럭 위로 이동. 손끝을 tilt [deg]만큼 바깥쪽으로 기울임 (안 닿으면 5도씩 세움). route = 미리 계산한 경로.

    손목 회전 관절(그리퍼 바로 앞 모터)은 블럭 면에 맞춰 돌리지 않고 home의 각도로 둠: grasp 데이터의 시작 자세를
    늘 같게 하려는 것. 도착하면 arm.cube에 블럭을 기억."""
    arm.cube = None
    route = route or ahead.above_route(arm.planner, arm.cfg, arm.start(), arm.grip, c.x, c.y, tilt)
    print(f"블럭 위로: ({', '.join(f'{v * 1000:.0f}' for v in route[0])}) mm")
    if follow(arm, *route, grip):
        arm.cube = c


def load_model(arm):
    print("grasp 모델을 불러오는 중...", flush=True)
    t = time.time()
    arm.act = policy.Act(arm.cfg["policy"]["path"], arm.cfg["policy"]["n_action"])
    print(f"모델 준비 완료 ({arm.act.dev}, {time.time() - t:.1f}초)")


def check_held(arm, cam, out):
    """손목 영상으로 집었는지 판단해 표시: 1 = 집음, 0 = 빈손. 모델이 없으면 None. 지금은 표시만 하고 동작에는 안 씀."""
    try:
        h = held.Held(arm.cfg["policy"]["held_model"])
    except FileNotFoundError as e:
        print(f"[참고] {e}")
        return None
    p = []
    for _ in range(5):                                              # 5장의 가운데 값
        img = cam.get()
        p.append(h.prob(img))
        if arm.motors.realtime:
            time.sleep(0.05)
    cv2.imwrite(str(out / "held.png"), img)
    p = float(np.median(p))
    print(f"집기 확인 (손목 카메라): {int(p >= 0.5)}  ({'집음' if p >= 0.5 else '빈손'}, 집었을 확률 {p * 100:.0f}%)")
    return int(p >= 0.5)


def grasp(arm, k, on_lift=None):
    """블럭 위에서 학습된 모델을 실행해 집음. 이미 블럭 위면 그 자세 그대로, 아니면 block과 같은 자세로 간 뒤 시작."""
    pc, cc = arm.cfg["policy"], arm.cfg["cube"]
    near = arm.cube and np.linalg.norm(arm.tcp() - start_point(arm.cube.x, arm.cube.y, cc["size"], cc["above"], cc["ahead"], cc["side"])) < 0.04       # 처짐까지 허용
    if k or not near:
        go_above(arm, find_block(arm, k or 1), int(cc["tilt_deg"]))
        if arm.cube is None:
            return
    c = arm.cube
    r, tilt = np.hypot(c.x, c.y), np.rad2deg(arm.kin.tilt(arm.start()))
    if not pc["radius"][0] <= r <= pc["radius"][1]:
        print(f"[주의] 블럭 거리 {r * 100:.1f} cm는 모델이 학습한 범위({pc['radius'][0] * 100:.1f}~{pc['radius'][1] * 100:.1f} cm) 밖이에요")
    if abs(tilt - cc["tilt_deg"]) > 6:
        print(f"[주의] 그리퍼 기울기가 {tilt:.0f}°예요. 모델은 {cc['tilt_deg']}° 근처에서 시작하는 것만 학습했어요")
    if abs(arm.grip - GRIP_OPEN) > 0.02:
        set_grip(arm, GRIP_OPEN)
    cam = log = None
    try:
        if arm.act is None:
            load_model(arm)
        cam = wrist_camera(arm)
        out = calib.HERE / "out"
        out.mkdir(exist_ok=True)
        log = cv2.VideoWriter(str(out / "grasp.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), arm.mo["hz"] / 3, arm.act.hw[::-1])
        ctl = policy.Grasp(arm.act, cam, arm, pc, log, on_lift)
        plan = ctl.predict(*arm.state())
        cv2.imwrite(str(out / "grasp_first.png"), ctl.picture())
        gap = [np.linalg.norm(p - [c.x, c.y, cc["size"] / 2]) for p in (arm.tcp(), arm.kin.fk(plan[-1][:5])[0])]
        print(f"모델의 첫 예측 ({len(plan) / pc['hz']:.0f}초): 블럭까지의 거리가 {gap[0] * 1000:.0f} mm에서 {gap[1] * 1000:.0f} mm로 바뀜")
        if gap[1] > gap[0] * 0.85:
            print("[주의] 블럭 쪽으로 제대로 다가가지 않는 예측이에요. 카메라 화면이 학습 때와 달라 모델이 헷갈린 것일 수 있어요")
        pos, R = arm.kin.fk(arm.joints())
        v = np.linalg.inv(cam.T_tcp_cam) @ np.append(R.T @ ([c.x, c.y, cc["size"] / 2] - pos), 1)             # 카메라에서 본 블럭 중심
        u = cam.K @ v[:3] / v[2]
        if v[2] <= 0 or not (0 <= u[0] < 640 and 0 <= u[1] < 480):
            print("[주의] 지금 위치에서는 블럭이 손목 카메라 화면 밖이에요")
        print(f"모델이 보는 화면: {out / 'grasp_first.png'}")
        print("모델이 팔을 직접 움직여요 (Ctrl-C = 정지)", flush=True)
        arm.cube = None
        try:
            why = arm.servo(ctl, pc["timeout_s"], np.array([c.x, c.y]), pc["max_offset"])
        except (policy.PolicyError, PlanError) as e:
            why = str(e)
        print(describe(arm.kin, arm.joints()))
        print(f"[정지] {why}" if why else f"들어 올렸어요. 그리퍼는 닫은 채예요 (그리퍼 {arm.state()[1]:.2f}, 0이면 완전히 닫힘). 열려면 open")
        if not why:
            arm.held = check_held(arm, cam, out)
        print(f"녹화: {out / 'grasp.mp4'}")
        return not why
    except policy.PolicyError as e:
        raise PlanError(str(e)) from e
    finally:
        if log is not None:
            log.release()
        if cam is not None:
            cam.close()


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
    why = arm.run([("그리퍼", np.repeat(q[None], int(arm.mo["hz"] * max(0.5, 1 / arm.mo["grip_open_rate"])), 0))], grip=g)
    if why:
        print(f"[정지] {why}")
    return not why


def drop_grip(arm):
    """open으로 벌릴 값. 그릇 위에서는 지금 (블럭을 쥔) 각도에서 GRIP_OPEN까지의 일부 (bowl.open_part)만 벌림."""
    b, p, g = arm.bowl, arm.tcp(), arm.state()[1]
    if b is None or np.hypot(p[0] - b.x, p[1] - b.y) > arm.cfg["bowl"]["top_diameter"] / 2 or g >= GRIP_OPEN or arm.grip > g:
        return GRIP_OPEN                                            # 그릇 위가 아니거나 이미 벌려 놓음
    return max(g, 0.0) + (GRIP_OPEN - max(g, 0.0)) * arm.cfg["bowl"]["open_part"]


def enter_pressed():
    """기다리지 않고 Enter가 눌렸는지 확인."""
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


def wrist_camera(arm):
    return SimCamera(arm.motors, arm.kin, arm.cfg) if isinstance(arm.motors, SimMotors) else policy.WristCamera(arm.cfg)


def teleop(arm, leader, folder):
    """블럭 위에서 리더암으로 조종하며 시연 하나를 녹화."""
    c, r = arm.cube, arm.r
    leader_q = r["sign"] * np.deg2rad(leader.read()[0]) + r["offset"]
    gap = np.rad2deg((leader_q - arm.start() + np.pi) % (2 * np.pi) - np.pi)
    print("리더암을 로봇과 비슷한 자세로 잡으세요. 지금 차이 (베이스, 어깨, 팔꿈치, 손목 굽힘, 손목 회전): " + ", ".join(f"{v:.0f}°" for v in gap))
    input("손잡이를 편 채로 Enter = 조종과 녹화 시작 > ")
    cam = wrist_camera(arm)
    try:
        ctl = record.Teleop(arm, leader, cam, enter_pressed, GRIP_OPEN)
        print("녹화 중. 리더암으로 블럭을 집어 들어 올린 뒤 Enter = 끝 (Ctrl-C = 정지)", flush=True)
        arm.cube = None
        why = arm.servo(ctl, arm.cfg["dataset"]["timeout_s"], np.array([c.x, c.y]), np.inf, patient=True)
    finally:
        cam.close()
    if why:
        print(f"[정지] {why}")
    rows, (lo, hi) = ctl.trimmed(), arm.cfg["policy"]["held_range"]
    if len(rows) < arm.mo["hz"]:
        print("움직인 시간이 1초도 안 돼 저장하지 않아요")
        return
    grip = rows[-1][1][5]
    print(f"{len(rows) / arm.mo['hz']:.1f}초 녹화. 끝에서 {'블럭을 쥔 것 같아요' if lo < grip <= hi else '빈손인 것 같아요'} (그리퍼 {grip:.2f})")
    if input("Enter = 저장, x = 버림 > ").strip():
        print("버렸어요")
        return
    print(f"저장: {record.save(folder, rows, arm.mo['hz'], (c.x, c.y, c.yaw))} (모두 {len(record.files(folder))}개)")


def off_table(arm):
    """손끝이 테이블에 너무 가까우면 수직으로 올림 (그 자리에서는 그리퍼를 열거나 출발할 수 없음)."""
    q = arm.start()
    if min(arm.planner.col.check(q, g)[0] for g in (arm.grip, GRIP_OPEN, 0.0)) >= arm.mo["table_clear"] + 0.01:
        return
    for h in (0.05, 0.03, 0.015):
        try:
            seg = arm.planner.line_seg(q, arm.kin.fk(q)[0] + [0, 0, h])
            break
        except PlanError as e:
            err = e
    else:
        raise err
    why = arm.run([("테이블에서 올라감", seg)])
    if why:
        raise PlanError(why)


def collect(arm, leader, folder):
    """시연 모으기: 그리퍼 열기 -> home -> 블럭 놓기 -> block -> 리더암 조종과 녹화를 반복."""
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    print(f"저장할 곳: {folder} (지금 {len(record.files(folder))}개)")
    leader.setup_grip(input, arm.cfg["leader"]["spring_mA"])
    while True:
        try:
            off_table(arm)
            if abs(arm.grip - GRIP_OPEN) > 0.02:
                input("\n그리퍼를 열어요. 쥔 블럭이 떨어지니 받칠 준비를 하고 Enter > ")
                set_grip(arm, GRIP_OPEN)
            if np.abs(arm.joints() - arm.r["home"]).max() > 0.1 and not go(arm, None, None):
                return
            if input("\n블럭을 놓고 손을 뺀 뒤 Enter = 블럭 위로 이동 (q = 끝) > ").strip().lower() in ("q", "quit", "exit"):
                return
            go_above(arm, find_block(arm, 1), int(arm.cfg["cube"]["tilt_deg"]))
            if arm.cube is not None:
                teleop(arm, leader, folder)
        except (PlanError, policy.PolicyError) as e:
            print(f"[안 움직임] {e}")
            if input("Enter = 다시, q = 끝 > ").strip().lower() == "q":
                return


class Stopped(Exception):
    """Ctrl-C로 멈춤."""


class Failed(Exception):
    """이번 시도 실패. 홈으로 갔다가 다시 시도. before = 성공으로 센 바로 전 시도가 실패였음."""

    def __init__(self, why, before=False):
        super().__init__(why)
        self.before = before


def done(arm, ok, what):
    if arm.stop:
        raise Stopped
    if not ok:
        raise Failed(what)


def table_cubes(arm):
    """조용히 카메라를 보고, 그릇 밖의 블럭 목록."""
    arm.ahead.settle()
    with contextlib.redirect_stdout(io.StringIO()):
        cubes, _ = look(arm)
    return outside_bowl(arm, cubes)


def ready(arm, job, q, what):
    """미리 해 둔 계산의 결과. 실패했거나 팔이 예상한 자리(q)에 있지 않으면 None (그 자리에서 다시 계산)."""
    if job is None:
        return None
    t = time.time()
    try:
        out = job.result(15)
    except Exception as e:                                          # 미리 계산은 없어도 되는 것이라 무엇이든 넘어감
        print(f"[참고] {what}의 미리 계산을 못 써서 다시 계산해요 ({str(e).splitlines()[0] if str(e) else type(e).__name__})")
        return None
    if q is not None and np.abs(arm.start() - q).max() > 0.02:
        print(f"[참고] 팔이 예상한 자리와 달라 {what}의 경로를 다시 계산해요")
        return None
    if time.time() - t > 0.1:
        print(f"{what}의 계산을 {time.time() - t:.1f}초 기다림")
    return out


def rise(arm):
    """홈으로 가기 전에 테이블에서 올림. 수직으로 못 올라가는 자리면 그대로 두고 홈까지의 경로 계획(충돌 검사)에 맡김."""
    try:
        off_table(arm)
    except PlanError as e:
        if arm.stop:
            raise Stopped from e
        print(f"[참고] {e}. 홈으로 바로 가는 경로를 찾아요")


def demo_home(arm):
    """홈으로 (이미 홈이면 그대로). 실패한 자리가 테이블에 가까우면 먼저 올림."""
    if np.abs(arm.joints() - arm.r["home"]).max() > 0.1:
        rise(arm)
        if arm.stop or not go(arm, None, None):
            raise Stopped                                           # 홈으로도 못 가면 (걸림 등) 더 움직이지 않음


def wait_scene(arm):
    """블럭과 그릇이 보일 때까지 기다림. 안 보이면 팔이 가린 것일 수 있어 홈으로 비킴. 반환: 블럭 목록."""
    cubes = table_cubes(arm)
    if cubes and arm.bowl:
        return cubes
    demo_home(arm)
    said, last = None, None
    while True:
        cubes = table_cubes(arm)
        if cubes and arm.bowl:
            # 사람이 놓는 중일 수 있어, 같은 자리에 가만히 있는 것을 확인하고 잠시 뒤에 출발
            if last is not None and len(last) == len(cubes) and all(np.hypot(a.x - b.x, a.y - b.y) < 0.005 for a, b in zip(last, cubes)):
                if said:
                    print(f"블럭을 찾았어요. {arm.cfg['demo']['delay_s']}초 뒤에 움직여요. 손을 빼세요", flush=True)
                    time.sleep(arm.cfg["demo"]["delay_s"])
                return cubes
            last = cubes
        else:
            last, msg = None, "그릇을 찾지 못했어요. 기다리는 중" if cubes else "블럭이 없어요. 놓으면 다시 시작해요"
            if msg != said:
                print(f"{msg} (Ctrl-C = 정지)", flush=True)
                said = msg
        time.sleep(0.5)


def dist(a, b):
    return np.hypot(a.x - b.x, a.y - b.y)


def demo_first(arm, fails):
    """미리 계산한 것이 없을 때: 그리퍼를 열고, 블럭을 찾아 그 위로. 반환: 블럭, 나머지 블럭."""
    if abs(arm.grip - GRIP_OPEN) > 0.02:
        off_table(arm)
        done(arm, set_grip(arm, GRIP_OPEN), "그리퍼를 열지 못함")
    cubes = wait_scene(arm)
    c = cubes[fails // 2 % len(cubes)]                              # 같은 블럭을 두 번 실패하면 다음 블럭
    go_above(arm, c, int(arm.cfg["cube"]["tilt_deg"]))
    done(arm, arm.cube is not None, "블럭 위로 가지 못함")
    return c, [b for b in cubes if b is not c]


def demo_next(arm, nxt):
    """미리 계산한 다음 블럭 위로 가면서, 카메라로 방금 놓은 블럭과 다음 블럭을 확인. 반환: 블럭, 나머지 블럭.

    nxt의 prev = 방금 놓은 블럭 (실패한 뒤에는 None), job = 경로를 계산하는 작업 또는 이미 받은 경로."""
    c, rest, prev, q, job = nxt
    tilt = int(arm.cfg["cube"]["tilt_deg"])
    route = job if isinstance(job, tuple) else ready(arm, job, q, "다음 블럭")
    seen = arm.ahead.look(sim_scene(arm))
    go_above(arm, c, tilt, route, GRIP_OPEN)                         # 그릇 위에서 덜 벌린 그리퍼를 가는 길에 마저 벌림
    done(arm, arm.cube is not None, "블럭 위로 가지 못함")
    out = ready(arm, seen, None, "블럭 확인")
    if out is None:
        return c, rest
    know_bowl(arm, out[1])
    now = outside_bowl(arm, out[0])
    new = [b for b in now if all(dist(b, o) > 0.04 for o in [c, *rest])]
    if prev and any(dist(b, prev) < 0.03 or dist(b, arm.bowl) < 0.13 for b in new):
        raise Failed("바로 전 블럭이 그릇에 안 들어감", before=True)
    near = min(now, key=lambda b: dist(b, c), default=None)
    if near and 0.01 < dist(near, c) <= 0.04:                       # 그 사이에 조금 밀림
        print(f"블럭이 {dist(near, c) * 1000:.0f} mm 옮겨져 있어 다시 맞춰요")
        c = near
        go_above(arm, c, tilt)
        done(arm, arm.cube is not None, "블럭 위로 가지 못함")
    return c, [b for b in rest if b is not c] + new                 # 팔에 가려 안 보이는 블럭도 남겨 둠


def fresh_bowl(arm, job, q):
    """--general: 그릇으로 가기 직전에 다시 찾은 위치로 가는 경로. 못 찾거나 갈 수 없으면 블럭을 쥔 채 홈으로 가서 될 때까지 다시 찾음."""
    def again():
        arm.ahead.settle()
        with contextlib.redirect_stdout(io.StringIO()):
            bowl = look(arm)[1]
        return ahead.bowl_fresh(arm.planner, arm.cfg, arm.start(), arm.grip, bowl)

    bowl, pose, route, why = ready(arm, job, q, "그릇") or again()
    if why:
        print(f"{why}. 블럭을 쥔 채 홈으로 가서 다시 찾아요", flush=True)
        demo_home(arm)
        said, last = None, None
        while True:
            if arm.state()[1] < arm.cfg["demo"]["empty"]:
                raise Failed("그릇을 찾는 동안 블럭을 놓침")
            bowl, pose, route, why = again()
            if why:
                last = None
                if why != said:
                    print(f"{why}. 그릇을 보이는 곳에 놓으면 이어서 해요 (Ctrl-C = 정지)", flush=True)
                    said = why
            elif last is not None and dist(bowl, last) < 0.005:     # 사람이 옮기는 중이 아님
                if said:
                    print(f"그릇을 찾았어요. {arm.cfg['demo']['delay_s']}초 뒤에 움직여요. 손을 빼세요", flush=True)
                    time.sleep(arm.cfg["demo"]["delay_s"])
                break
            else:
                last = bowl
            time.sleep(0.5)
    arm.planner.col.set_bowl(bowl.x, bowl.y)
    arm.bowl, arm.bowl_q, arm.moved = bowl, pose, 0.0
    bowl_saved(arm)
    return route


def demo_once(arm, fails, nxt):
    """블럭 하나를 집어 그릇에 넣음. 실패하면 Failed 또는 PlanError. 반환: 미리 계산해 둔 다음 블럭 또는 None."""
    c, rest = demo_next(arm, nxt) if nxt else demo_first(arm, fails)
    lift = {}

    def on_lift(q):                                                 # 들어 올리는 동안: 그릇 위까지의 경로를 계산 (--general은 그릇도 다시 찾음)
        lift.update(q=q, job=arm.ahead.fresh(q, sim_scene(arm)) if arm.general else arm.ahead.bowl(q, arm.bowl, arm.bowl_q))
    done(arm, grasp(arm, 0, on_lift), "집는 동작이 끝나지 않음")
    if arm.state()[1] < arm.cfg["demo"]["empty"]:
        raise Failed("그리퍼가 끝까지 닫힘 (빈손)")
    if arm.general:
        route = fresh_bowl(arm, lift.get("job"), lift.get("q"))
    else:
        route = ready(arm, lift.get("job"), lift.get("q"), "그릇") or ahead.bowl_route(arm.planner, arm.start(), arm.grip, arm.bowl_q)
        moved_note(arm)
    nxt = None
    if rest:                                                        # 그릇으로 가는 동안: 다음 블럭 위로 가는 경로를 계산
        n, q = min(rest, key=lambda b: np.hypot(b.x, b.y)), route[1][-1][1][-1]
        nxt = n, [b for b in rest if b is not n], c, q, arm.ahead.above(q, GRIP_OPEN, arm.bowl, n.x, n.y, int(arm.cfg["cube"]["tilt_deg"]))
    done(arm, follow(arm, *route), "그릇 위로 가지 못함")
    done(arm, set_grip(arm, drop_grip(arm)), "그리퍼를 열지 못함")
    if not nxt:                                                     # 다음 블럭을 모르면 여기서 확인
        if any(dist(b, c) < 0.03 or dist(b, arm.bowl) < 0.13 for b in table_cubes(arm)):
            raise Failed("블럭이 그릇에 안 들어감")
    return nxt


def retry_home(arm, fails):
    """실패한 뒤 홈으로 가는 동안 다음에 집을 블럭을 찾고 경로를 계산. 반환: demo_next에 줄 것, 없으면 None (홈에서 다시 찾음)."""
    home = np.array(arm.r["home"])
    holding = arm.grip < 0.1 and arm.state()[1] >= arm.cfg["demo"]["empty"]
    if holding or arm.bowl is None or np.abs(arm.joints() - home).max() <= 0.1:       # 쥔 블럭은 테이블 위의 것으로 잘못 보일 수 있음
        demo_home(arm)
        time.sleep(0.5)
        return None
    arm.ahead.settle()
    rise(arm)
    try:                                                            # 가는 길에 그리퍼를 엶
        route, grip = arm.planner.plan(arm.start(), None, None, GRIP_OPEN), GRIP_OPEN
    except PlanError:
        route, grip = arm.planner.plan(arm.start(), None, None, arm.grip), None
    job = arm.ahead.retry(home, GRIP_OPEN, sim_scene(arm), arm.bowl, arm.general, fails, int(arm.cfg["cube"]["tilt_deg"]))
    if arm.stop or not follow(arm, None, *route, grip):
        raise Stopped
    out = ready(arm, job, home, "다음 블럭")
    if out is None or abs(arm.grip - GRIP_OPEN) > 0.02:
        return None
    c, rest, bowl, path = out
    know_bowl(arm, bowl)
    return c, rest, None, home, path


def demo(arm):
    """start 뒤 홈으로 한 번 가고, 블럭 집기 -> 그릇에 넣기를 Ctrl-C까지 반복. 실패하면 홈으로 갔다가 다시."""
    ok = bad = fails = 0
    nxt = None
    if getattr(arm, "ahead", None) is None:
        arm.ahead = ahead.Ahead(arm.cfg)
    try:
        demo_home(arm)
        arm.bowl = None                                             # start마다 처음 한 번 그릇을 찾아 저장
        wait_scene(arm)
        bowl_saved(arm)
        while True:
            print(f"\n=== {ok + bad + 1}번째 시도 (성공 {ok}, 실패 {bad}) ===", flush=True)
            try:
                nxt = demo_once(arm, fails, nxt)
                ok, fails = ok + 1, 0
                print("[성공] 그릇에 놓았어요")
            except (Failed, PlanError) as e:
                if arm.stop:
                    raise Stopped from e
                if getattr(e, "before", False):
                    ok -= 1
                bad, fails = bad + 1, fails + 1
                print(f"[실패] {e}. 홈으로 가면서 다음 블럭을 찾아요", flush=True)
                nxt = retry_home(arm, fails)
    except (Stopped, KeyboardInterrupt):
        print(f"\n멈췄어요 (성공 {ok}, 실패 {bad}). 팔은 그 자리에 있어요")
    except PlanError as e:                                          # 그릇에 닿을 수 없거나 홈으로 가는 경로가 없음
        print(f"\n[정지] {e} (성공 {ok}, 실패 {bad})")
    finally:
        arm.ahead.settle()


def command(arm, line, cube):
    """한 줄 실행. False = 종료."""
    w = line.replace(",", " ").lower().split()
    if w and w[0] in ("q", "quit", "exit"):
        return False
    if w == ["where"]:
        print(describe(arm.kin, arm.joints()))
    elif w and w[0] == "grasp" and (len(w) == 1 or (len(w) == 2 and w[1].isdigit() and int(w[1]) > 0)):
        grasp(arm, int(w[1]) if len(w) == 2 else 0)
    elif w == ["bowl"]:
        go_bowl(arm)
    elif w == ["bowl", "new"]:
        find_bowl(arm)
    elif w == ["release"]:
        if isinstance(arm.motors, SimMotors):
            raise PlanError("release는 실물에서만 써요")
        return not release(arm)
    elif w == ["home"]:
        go(arm, None, None)
    elif w == ["open"]:
        set_grip(arm, drop_grip(arm))
    elif w == ["close"]:
        set_grip(arm, GRIP_CLOSED)
    elif w and w[0] == "block" and (len(w) == 1 or (len(w) == 2 and w[1].isdigit() and int(w[1]) > 0)):
        go_above(arm, find_block(arm, int(w[1]) if len(w) == 2 else 1), int(cube["tilt_deg"]))
    elif w:
        try:
            v = [float(s) for s in w]
        except ValueError:
            v = []
        if len(v) not in (3, 4) or not np.isfinite(v).all():
            raise PlanError("입력 형식: x y z [yaw] (mm, deg) 또는 block / grasp / bowl / home / open / close / where / release / q")
        go(arm, np.array(v[:3]) / 1000, np.deg2rad(v[3]) if len(v) == 4 else None)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="실물 대신 MuJoCo 창에서 실행")
    ap.add_argument("--watch", action="store_true", help="실물 관절 값을 읽기만 해서 표시")
    ap.add_argument("--release", action="store_true", help="실물의 토크 풀기")
    ap.add_argument("--dataset", nargs="?", const="~/air-real-dataset", metavar="폴더", help="리더암으로 시연을 모음 (기본 폴더: ~/air-real-dataset)")
    ap.add_argument("--demo", action="store_true", help="start를 입력하면 블럭을 집어 그릇에 넣기를 계속 반복")
    ap.add_argument("--general", action="store_true", help="--demo와 같지만 그릇으로 갈 때마다 그릇 위치를 다시 찾음")
    ap.add_argument("--debug", action="store_true", help="모델이 예측할 때마다 표시하고 기다린 뒤 움직임 (config.yaml의 policy.debug_wait_s)")
    a = ap.parse_args()
    if a.sim and (a.watch or a.release):
        ap.error("--watch와 --release는 실물에서만 써요")
    a.demo = a.demo or a.general
    if a.demo and a.dataset:
        ap.error("--demo, --general과 --dataset은 같이 쓸 수 없어요")
    motors = leader = arm = None
    try:
        cfg = config.load()
        if a.debug:                         # 기다리는 만큼 제한 시간도 늘림
            pc = cfg["policy"]
            pc["wait_s"] = pc["debug_wait_s"]
            pc["timeout_s"] *= 1 + pc["wait_s"] * pc["hz"] / pc["n_action"]
        motors = SimMotors(cfg) if a.sim else OmxMotors(cfg["robot"]["port"])
        arm = Arm(cfg, motors)
        arm.general = a.general
        arm.cfg, arm.cube, arm.act = cfg, None, None                    # 위에 가 있는 블럭, 불러온 모델
        if a.watch:
            watch(arm)
        if a.release:
            motors.open_port()
            release(arm)
            return
        if a.dataset:                       # 리더암은 로봇 토크를 켜기 전에 확인
            leader = Leader(cfg["leader"]["port"], cfg["robot"]["port"])
            leader.open()
            print(f"리더암 연결됨 ({cfg['leader']['port']})")
        else:
            try:
                load_model(arm)             # 토크를 켜기 전에 미리
            except policy.PolicyError as e:
                if a.demo:
                    sys.exit(f"[중단] {e}")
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
        if a.dataset:
            collect(arm, leader, a.dataset)
            return
        if not a.demo:                      # demo는 start 때 찾음
            try:
                find_bowl(arm)
            except PlanError as e:
                print(f"[참고] {e} (bowl을 처음 쓸 때 다시 찾아요)")
        while True:
            x, y, z = arm.tcp() * 1000
            try:
                if a.demo:
                    line = input("\nstart = 반복 시작 (바로 움직임), home / open / where 같은 명령도 가능, q = 끝 > ").strip()
                    if line.lower() == "start":
                        demo(arm)
                    elif not command(arm, line, cfg["cube"]):
                        break
                    continue
                if not command(arm, input(f"\n[현재 {x:.0f} {y:.0f} {z:.0f}] 좌표 x y z [yaw] mm "
                                          "(block/grasp/bowl/home/open/close/where/release/q) > "), cfg["cube"]):
                    break
            except PlanError as e:
                print(f"[안 움직임] {e}")
    except (KeyboardInterrupt, EOFError):
        print("\n종료해요")
    except (config.ConfigError, MotorError) as e:
        sys.exit(f"[중단] {e}")
    finally:
        if getattr(arm, "ahead", None) is not None:
            arm.ahead.close()
        if leader is not None:
            leader.close()
        if motors is not None:
            motors.close()                  # 실물은 토크를 켠 채 자세 유지


if __name__ == "__main__":
    main()
