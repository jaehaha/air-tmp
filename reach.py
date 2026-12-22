#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """전역 카메라 화면에 블럭을 놓아도 되는 곳을 표시. 로봇은 움직이지 않음 (연결 안 해도 됨).

    ./reach.py                     지금 카메라 화면에 표시 -> out/reach.png
    ./reach.py --image 사진.png    저장된 사진에 표시
    ./reach.py --step 10           더 촘촘하게 (기본 15 mm 간격)

초록 = 블럭 위로 가는 자세와 집으러 내려가는 자세의 IK가 모두 풀리고 부딪히지 않음. 빨강 = 안 됨 (블럭을 놓지 말 것).
하얀 선 = grasp 모델이 학습한 거리 범위 (이 밖의 초록은 갈 수는 있지만 잘 집는다는 보장이 없음).
찾은 그릇은 장애물로 계산. 칠하지 않은 곳은 config.yaml의 cube.area_x, area_y 밖이라 블럭을 찾지 않는 곳.
전역 카메라를 쓰므로 goto.py --demo가 도는 동안에는 실행하지 마세요."""
import argparse
import hashlib
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import ahead
import calib
import detect
from robot import config
from robot.kinematics import Kinematics
from robot.planner import PlanError, Planner, start_point

GREEN, RED, WHITE = (60, 200, 60), (50, 50, 235), (255, 255, 255)


def _init(cfg):
    cv2.setNumThreads(1)
    ahead._init(cfg)


def profile(r):
    """정면으로 거리 r에 있는 블럭: 블럭 위 -> 집는 자세까지의 관절 경로 몇 점, 또는 안 되는 이유.

    above = 블럭 위로 못 감, pick = 집으러 못 내려감."""
    cfg, pl = ahead.CFG, ahead.PLANNER
    cube, home, clear = cfg["cube"], np.array(cfg["robot"]["home"], float), cfg["motion"]["table_clear"]
    p = start_point(r, 0, cube["size"], cube["above"], cube["ahead"], cube["side"])
    tilts = range(int(cube["tilt_deg"]), -1, -5)
    if not any(pl.kin.ik(p, None, home, np.deg2rad(t), restarts=1).success for t in tilts):
        return "above"
    try:
        _, segs, _ = ahead.above_route(pl, cfg, home, 0.5, r, 0, tilts[0])
    except PlanError:
        return "above"
    q = segs[-1][1][-1]
    for z in np.arange(cube["size"] / 2, cube["size"], 0.003):      # 테이블에 안 닿는 가장 낮은 높이까지 (학습 데이터와 같은 방식)
        try:
            path = pl.line_seg(q, np.array([r, 0, z]))
        except PlanError:
            return "pick"
        if min(pl.col.check(path[-1], g)[0] for g in (0.5, 0.25, 0.0)) >= clear:
            return np.vstack([q, path[:: max(1, len(path) // 8)], path[-1]])
    return "pick"


def compute(cfg, bowl, step):
    """(칸 중심 (n, 2), 결과 n개). 로봇은 베이스 축으로 도니 IK는 거리마다 한 번만 풀고, 방향마다 관절 한계와 충돌을 검사."""
    ax, ay = cfg["cube"]["area_x"], cfg["cube"]["area_y"]
    pts = np.array([(x, y) for x in np.arange(ax[0] + step / 2, ax[1], step) for y in np.arange(ay[0] + step / 2, ay[1], step)])
    k = np.round(np.hypot(*pts.T) / 0.005).astype(int)
    ks = sorted(set(k.tolist()))
    # IK 결과는 설정이 같으면 늘 같아서 저장해 두고 다시 씀
    cube = {n: cfg["cube"][n] for n in ("size", "above", "ahead", "side", "roll_deg", "tilt_deg")}
    key = hashlib.sha256(repr((cfg["robot"], cube, cfg["motion"], cfg["bowl"])).encode()).hexdigest()
    cache, prof = calib.HERE / "out" / "reach_ik.npz", {}
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                prof = {int(n): str(z[n]) if z[n].dtype.kind == "U" else z[n] for n in z.files if n != "key"}
    todo = [v for v in ks if v not in prof]
    if todo:
        print("거리마다 IK를 푸는 중 (처음 한 번, 1분 안팎)...", flush=True)
        with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 2), _init, (cfg,)) as pool:
            prof.update(zip(todo, pool.map(profile, [v * 0.005 for v in todo], chunksize=1)))
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, key=key, **{str(n): v for n, v in prof.items()})
    r = cfg["robot"]
    kin = Kinematics(r["joint_min"], r["joint_max"])
    pl = Planner(kin, r["home"], cfg["motion"], cfg["bowl"])
    if bowl:
        pl.col.set_bowl(*bowl)
    # 관절 1이 +일 때 도는 방향
    turn = np.sign(kin.fk(np.array([0.1, *r["home"][1:]]))[0][1] - kin.fk(np.array([0.0, *r["home"][1:]]))[0][1])

    def check(p, v):
        if isinstance(v, str):
            return v
        q = v + np.array([turn * np.arctan2(p[1], p[0]), 0, 0, 0, 0])
        if (q < kin.lo).any() or (q > kin.hi).any() or pl.col.check(q[0], 0.5)[1]:
            return "above"
        return "pick" if any(pl.col.check(x, 0.5)[1] for x in q[1:]) or pl.col.check(q[-1], 0.0)[1] else "ok"
    return pts, [check(p, prof[i]) for p, i in zip(pts, k)]


def paint(img, cam, cfg, pts, res, step):
    pr = lambda P: calib.project(np.c_[P, np.zeros(len(P))], cam["T_old"], cam["K"], cam["dist"])
    h, layer, mask = step / 2, img.copy(), np.zeros(img.shape[:2], np.uint8)
    front = lambda P: (np.c_[P, np.zeros(len(P)), np.ones(len(P))] @ cam["T_old"].T)[:, 2] > 0.05      # 카메라 앞에 있는 칸만
    for p, r in zip(pts, res):
        c = p + h * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
        if front(c).all():
            q = np.round(pr(c)).astype(np.int32)
            cv2.fillPoly(layer, [q], GREEN if r == "ok" else RED)
            cv2.fillPoly(mask, [q], 255)
    out = np.where(mask[..., None] > 0, cv2.addWeighted(img, 0.6, layer, 0.4, 0), img)
    a = np.linspace(-np.pi / 2, np.pi / 2, 120)
    for d in cfg["policy"]["radius"]:
        P = d * np.c_[np.cos(a), np.sin(a)]
        q = pr(P[front(P)])
        cv2.polylines(out, [np.round(q * 16).astype(np.int32)], False, WHITE, 1, cv2.LINE_AA, shift=4)
    for k, (col, text) in enumerate([(GREEN, "OK"), (RED, "NO (IK / collision)"), (WHITE, "trained range")]):
        y = 14 + 20 * k
        cv2.rectangle(out, (8, y - 6), (24, y + 6), col, -1)
        for c, w in ((0, 0, 0), 3), (WHITE, 1):
            cv2.putText(out, text, (30, y + 5), 0, 0.45, c, w, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", type=Path)
    ap.add_argument("--step", type=float, default=15, help="칸 크기 [mm]")
    a = ap.parse_args()
    if not 5 <= a.step <= 50:
        ap.error("--step은 5~50 mm")
    try:
        cfg, cam = config.load(), calib.load_camera(config.CONFIG)
        if cam["T_old"] is None:
            raise calib.CalibError("카메라 보정이 없어요. ./calib.py --save를 먼저 하세요")
        if a.image:
            img = cv2.imread(str(a.image))
            if img is None:
                raise calib.CalibError(f"이미지를 읽을 수 없어요: {a.image}")
        else:
            img = np.mean(calib.grab(cam["cam"], 10), axis=0).round().astype(np.uint8)
        if img.shape[1::-1] != cam["size"]:
            raise calib.CalibError(f"영상 크기 {img.shape[1::-1]}가 설정 {cam['size']}와 달라요")
        cubes, _ = detect.find_cubes(img, cam, cfg["cube"])
        bowl, _ = detect.find_bowl(img, cam, cfg["cube"], cfg["bowl"])
    except (calib.CalibError, config.ConfigError) as e:
        sys.exit(f"[중단] {e}")
    print(f"그릇: ({bowl.x * 1000:.0f}, {bowl.y * 1000:.0f}) mm, 장애물로 계산" if bowl else "그릇을 찾지 못해 그릇 없이 계산해요")
    t, step = time.time(), a.step / 1000
    pts, res = compute(cfg, bowl and (bowl.x, bowl.y), step)
    ok = np.array([r == "ok" for r in res])
    print(f"{len(res)}칸 중 {ok.sum()}칸 가능 ({time.time() - t:.0f}초). 안 되는 칸: 블럭 위로 못 감 {res.count('above')}, 집으러 못 내려감 {res.count('pick')}")
    if ok.any():
        r = np.hypot(*pts[ok].T) * 1000
        print(f"가능한 곳의 거리: 베이스 중심에서 {r.min():.0f}~{r.max():.0f} mm (방향에 따라 다르니 그림을 볼 것)")
    out = paint(img, cam, cfg, pts, res, step)
    if bowl:                                                        # 그릇 안의 블럭은 뺌
        cubes = [c for c in cubes if np.hypot(c.x - bowl.x, c.y - bowl.y) > cfg["bowl"]["top_diameter"] / 2 + 0.03]
    for k, c in enumerate(cubes, 1):
        good = ok[np.argmin(np.hypot(*(pts - [c.x, c.y]).T))]
        print(f"블럭 {k}: ({c.x * 1000:.0f}, {c.y * 1000:.0f}) mm -> {'가능' if good else '안 됨'}")
        u, v = calib.project([[c.x, c.y, cfg["cube"]["size"]]], cam["T_old"], cam["K"], cam["dist"])[0]
        cv2.putText(out, f"{k} {'OK' if good else 'NO'}", (int(u) + 14, int(v)), 0, 0.5, WHITE, 1, cv2.LINE_AA)
    path = calib.HERE / "out" / "reach.png"
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), out)
    print(f"그림: {path}")
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        try:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            pass


if __name__ == "__main__":
    main()
