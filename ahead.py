"""goto.py --demo / --general의 미리 계산: 팔이 움직이는 동안 다른 프로세스에서 전역 카메라 촬영, 위치 찾기, IK와 경로 계획을 해 둠.

다른 프로세스라 모터 명령 주기가 끊기지 않음. 실패하면 (None 또는 예외) goto.py가 그 자리에서 다시 계산."""
import contextlib
import io
import multiprocessing as mp
import os
import signal
from concurrent.futures import ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from robot.kinematics import Kinematics
from robot.planner import PlanError, Planner, start_point


# ---------------------------------------------------------------- 경로 (goto.py와 같이 씀). 반환: 목표, [(이름, 관절 경로)], 테이블 최소 간격
def above_route(planner, cfg, q, grip, x, y, tilt):
    """블럭 위로. 손목 회전 관절은 home의 각도."""
    cube, home = cfg["cube"], cfg["robot"]["home"]
    target = start_point(x, y, cube["size"], cube["above"], cube["ahead"], cube["side"])
    return target, *planner.plan(q, target, None, grip, range(tilt, -1, -5), home[4] + np.deg2rad(cube["roll_deg"]), cfg["motion"]["block_speed"])


def bowl_pose(planner, cfg, x, y):
    """그릇 위의 관절 자세. 그리퍼 각도는 자유: home에서 관절을 가장 적게 움직이는 기울기부터. home에서 갈 수 있는 것만."""
    target, found, home = np.array([x, y, cfg["bowl"]["height"] + cfg["bowl"]["above"]]), [], planner.home
    for deg in range(0, int(cfg["motion"]["max_tilt_deg"]) + 1, 5):
        r = planner.kin.ik(target, None, home, np.deg2rad(deg), restarts=2)
        if r.success:
            found.append(r.q)
    err = PlanError("그릇이 너무 멀거나 가까워 닿을 수 없어요. 그릇을 옮기세요")
    for q in sorted(found, key=lambda q: np.abs(q - home).max()):
        try:
            for grip in (0.0, 0.5):
                planner.plan_joints(home, q, grip, "그릇 위로")
            return q
        except PlanError as e:
            err = e
    raise err


def bowl_route(planner, q, grip, pose):
    """저장한 그릇 위 자세로."""
    return planner.kin.fk(pose)[0], *planner.plan_joints(q, pose, grip, "그릇 위로")


def bowl_fresh(planner, cfg, q, grip, bowl):
    """방금 본 그릇으로 자세와 경로를 새로 계산. 반환: 그릇, 자세, 경로, 안 되는 이유 (되면 None)."""
    if not bowl:
        return None, None, None, "그릇을 찾지 못했어요"
    planner.col.set_bowl(bowl.x, bowl.y)
    try:
        pose = bowl_pose(planner, cfg, bowl.x, bowl.y)
        return bowl, pose, bowl_route(planner, q, grip, pose), None
    except PlanError as e:
        return bowl, None, None, str(e)


# ---------------------------------------------------------------- 다른 프로세스에서 실행
def _init(cfg):
    global CFG, PLANNER
    signal.signal(signal.SIGINT, signal.SIG_IGN)                    # Ctrl-C는 팔을 멈추는 쪽에서만 처리
    os.nice(5)
    r = cfg["robot"]
    CFG, PLANNER = cfg, Planner(Kinematics(r["joint_min"], r["joint_max"]), r["home"], cfg["motion"], cfg["bowl"])


def _look(scene):
    if scene is not None:
        return scene
    import detect
    with contextlib.redirect_stdout(io.StringIO()):
        return detect.look()


def _bowl(q, bowl, pose):
    PLANNER.col.set_bowl(bowl.x, bowl.y)
    return bowl_route(PLANNER, q, 0.0, pose)


def _fresh(q, scene):
    return bowl_fresh(PLANNER, CFG, q, 0.0, _look(scene)[1])


def _retry(q, grip, scene, bowl, general, fails, tilt):
    import detect
    cubes, seen = _look(scene)
    bowl = seen if general and seen else bowl
    cubes = [c for c in cubes if not detect.in_bowl(c, bowl, CFG["bowl"])]
    if not cubes:
        return None
    k = fails // 2 % len(cubes)
    return cubes[k], cubes[:k] + cubes[k + 1:], seen, _above(q, grip, bowl, cubes[k].x, cubes[k].y, tilt)


def _above(q, grip, bowl, x, y, tilt):
    PLANNER.col.set_bowl(bowl.x, bowl.y)
    return above_route(PLANNER, CFG, q, grip, x, y, tilt)


class Ahead:
    def __init__(self, cfg):
        self.cfg, self.jobs = cfg, []
        self._start()

    def _start(self):
        self.pool = ProcessPoolExecutor(1, mp.get_context("spawn"), _init, (self.cfg,))
        self.pool.submit(int)                                       # 미리 띄워 둠

    def _go(self, f, *a):
        try:
            job = self.pool.submit(f, *a)
        except BrokenProcessPool:                                   # 계산하는 프로세스가 죽었음: 다시 띄우고 이번 것은 넘어감
            self._start()
            return None
        self.jobs = [j for j in self.jobs if not j.done()] + [job]
        return job

    def look(self, scene):
        return self._go(_look, scene)

    def bowl(self, q, bowl, pose):
        return self._go(_bowl, np.array(q), bowl, pose)

    def fresh(self, q, scene):
        """그릇을 다시 찾고 그 위까지의 경로를 새로 계산 (--general)."""
        return self._go(_fresh, np.array(q), scene)

    def above(self, q, grip, bowl, x, y, tilt):
        return self._go(_above, np.array(q), grip, bowl, x, y, tilt)

    def retry(self, q, grip, scene, bowl, general, fails, tilt):
        """실패한 뒤 홈으로 가는 동안: 블럭을 다시 찾고 홈(q)에서 그 위로 가는 경로를 계산. 결과: 블럭, 나머지, 본 그릇, 경로 (없으면 None)."""
        return self._go(_retry, np.array(q), grip, scene, bowl, general, fails, tilt)

    def settle(self):
        """하던 계산이 끝나기를 기다림 (전역 카메라를 두 곳에서 동시에 열지 않게)."""
        for j in self.jobs:
            j.cancel()
        wait([j for j in self.jobs if not j.cancelled()], 15)
        self.jobs = []

    def close(self):
        self.pool.shutdown(cancel_futures=True)
