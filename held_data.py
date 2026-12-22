#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """손목 카메라로 블럭을 집었는지 (1 / 0) 판단하는 모델의 학습 데이터를 시뮬에서 만듭니다 (로봇, 카메라 불필요).

    ./held_data.py ~/air-held-dataset -n 4000

한 번에: 블럭 쪽으로 내려가 닫고 -> 들어 올리고 -> 홈 쪽으로 옮기면서 손목 영상을 몇 장 찍음 (모두 그리퍼를 닫은 뒤, 2.5 cm 넘게 올라온 장면).
  1 = 블럭이 손가락 사이에 끼어 함께 올라옴,  0 = 빈손 (헛잡음, 미끄러짐, 블럭이 아래 테이블에 남음)
정답은 시뮬레이터 안의 실제 블럭 위치로 정함. 떨어지는 중처럼 애매한 장면은 버림.
블럭 위치 / 방향 / 색, 무는 깊이와 어긋남, 테이블의 다른 블럭, 그릇, 카메라 오차, 밝기를 무작위로 바꿈. 손가락 끝의 팁은 없음.

저장: 1/ 과 0/ 폴더에 320x240 JPEG (실물 카메라와 같은 방향), labels.csv (파일, 정답, 시도 번호, 높이, 종류)."""
import argparse
import colorsys
import csv
import multiprocessing as mp
import os
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

import collect
import sim
from gen import grasp_path
from robot.planner import PlanError
from robot.sim import props

FRAMES, OTHERS = 6, 3                                                   # 시도 하나에 찍는 장수, 테이블에 둘 다른 블럭의 최대 수


def scene(s):
    props(s, tips=False)
    h = 0.0125
    for i in range(OTHERS):                                             # 보이기만 하는 다른 블럭
        b = s.worldbody.add_body(name=f"other{i}", mocap=True, pos=[0, 0, -9])
        b.add_geom(name=f"other{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], contype=0, conaffinity=0, rgba=[1, 0, 0, 1])


def paint(st, rng):
    """테이블 밝기와 색, 다른 블럭의 위치와 색."""
    m, cube = st.m, st.d.body("cube").xpos
    if rng.random() < 0.6:                                              # 실물 영상처럼 어두운 회색 ~ 흰색
        m.geom_rgba[m.geom("table").id, :3] = colorsys.hsv_to_rgb(rng.uniform(0.25, 0.6), rng.uniform(0, 0.1), rng.uniform(0.45, 0.95))
    for i in range(OTHERS):
        k = m.body(f"other{i}").mocapid[0]
        a = rng.uniform(-np.pi, np.pi)
        near = cube[:2] + rng.uniform(0.04, 0.16) * np.array([np.cos(a), np.sin(a)])
        st.d.mocap_pos[k] = [*near, 0.0125] if rng.random() < 0.45 else [0, 0, -9]
        yaw = rng.uniform(-np.pi, np.pi)
        st.d.mocap_quat[k] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        m.geom_rgba[m.geom(f"other{i}").id, :3] = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.6, 1), rng.uniform(0.4, 1))


def place(st, x, y, yaw):
    st.d.qpos[st.m.joint("cube").qposadr[0]:][:7] = [x, y, 0.0125, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    st.d.qvel[st.m.joint("cube").dofadr[0]:][:6] = 0


def label(st):
    """1 = 쥠, 0 = 빈손, None = 애매함."""
    p, tcp = st.d.body("cube").xpos, st.kin.fk(st.d.qpos[st.qadr])[0]
    d, z = np.linalg.norm(p - tcp), p[2]
    if d < 0.028 and z > 0.03 and st.d.qpos[st.gadr[0]] > 0.1:
        return 1
    return 0 if z < 0.02 and d > 0.03 else None


def attempt(st, rng, base):
    """시도 하나. 반환: [(영상, 정답, 높이)], 종류."""
    s, info = collect.setup(st, rng, base)
    st.random(s)
    st.set_cams(s)
    collect.perturb(st, rng)
    down, up = grasp_path(st)
    c = st.d.body("cube").xpos.copy()
    kind = rng.choice(["good", "sloppy", "empty"], p=[0.5, 0.2, 0.3])
    a, yaw = rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi)
    off = {"good": rng.uniform(0, 0.006), "sloppy": rng.uniform(0.006, 0.026), "empty": rng.uniform(0.035, 0.12)}[kind]
    place(st, *(c[:2] + off * np.array([np.cos(a), np.sin(a)])), yaw)
    if kind == "empty" and rng.random() < 0.15:
        place(st, 0.45, 0.35, yaw)                                      # 화면에 블럭이 아예 없음
    mujoco.mj_forward(st.m, st.d)
    paint(st, rng)
    z = np.array([st.kin.fk(q)[0][2] for q in down])
    short = rng.uniform(0, {"good": 0.009, "sloppy": 0.018, "empty": 0.018}[kind])          # 덜 내려가고 닫음 = 얕게 묾
    end = int(np.argmin(np.abs(z - z[-1] - short)))
    begin = int(np.argmax(z < z[end] + 0.045))
    st.teleport(down[begin])
    path = [(q, 0.5) for q in down[begin:end + 1:2]] + [(down[end], 0.0)] * 24
    lift = [q for q in up if st.kin.fk(q)[0][2] >= z[end]]
    home = np.array(st.planner.home) + [rng.uniform(-1, 1), *rng.uniform(-0.1, 0.1, 3), 0]
    n = int(np.abs(home - lift[-1]).max() / 1.2 * st.hz) + 1
    move = [lift[-1] + (home - lift[-1]) * t for t in np.linspace(0, rng.uniform(0.3, 1), n)]
    for q, g in path:
        st.goal, st.to_grip = np.asarray(q, float), g
        st.tick({}, 0)
    todo, z0, out = [*lift[::2], *[lift[-1]] * 8, *move], z[end], []
    high = [i for i, q in enumerate(todo) if st.kin.fk(q)[0][2] > z0 + 0.025]
    pick = set(rng.choice(high, min(FRAMES, len(high)), replace=False).tolist())
    for i, q in enumerate(todo):
        st.goal, st.to_grip = np.asarray(q, float), 0.0
        st.tick({}, 0)
        if i in pick:
            mujoco.mj_forward(st.m, st.d)
            y = label(st)
            if y is not None:
                img = cv2.resize(st.shot(st.d, "wrist"), (320, 240), interpolation=cv2.INTER_AREA)
                out.append((collect.degrade(img, info["image"], rng), y, float(st.kin.fk(st.d.qpos[st.qadr])[0][2])))
    return out, str(kind)


def work(jobs, seed, root, q):
    cv2.setNumThreads(1)
    st = sim.Studio(scene)
    st.m.light_castshadow[:] = 0
    saved = st.presets["saved"]
    base = {**saved, "env": {**sim.ENV, **saved.get("env", {})}}
    for j in jobs:
        rows = []
        for t in range(20):
            st.rng = rng = np.random.default_rng([seed, j, t])
            try:
                got, kind = attempt(st, rng, base)
            except (PlanError, ValueError):
                continue
            for k, (img, y, h) in enumerate(got):
                f = f"{y}/{j:05d}_{k}.jpg"
                cv2.imwrite(str(root / f), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append((f, y, j, round(h, 3), kind))
            break
        q.put(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("-n", type=int, default=4000, help="집기 시도 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    a = ap.parse_args()
    root = a.out.expanduser().resolve()
    if root.exists():
        raise SystemExit(f"이미 있어요: {root}")
    for y in "01":
        (root / y).mkdir(parents=True)
    ctx, t0 = mp.get_context("spawn"), time.time()
    q = ctx.Queue()
    ps = [ctx.Process(target=work, args=(range(k, a.n, a.workers), a.seed, root, q), daemon=True) for k in range(a.workers)]
    for p in ps:
        p.start()
    rows, done = [], 0
    while done < a.n:
        try:
            rows += q.get(timeout=5)
            done += 1
        except Exception:                                               # queue.Empty
            if any(p.exitcode for p in ps):
                raise SystemExit("작업자가 오류로 끝났어요. 위 메시지를 확인하세요")
            continue
        if not done % 200 or done == a.n:
            print(f"{done}/{a.n}번, {len(rows)}장, 남은 시간 {(time.time() - t0) / done * (a.n - done) / 60:.1f}분", flush=True)
    with (root / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "held", "attempt", "tcp_z", "kind"])
        w.writerows(sorted(rows, key=lambda r: (r[2], r[0])))
    ones = sum(r[1] for r in rows)
    print(f"끝: {root}, 1 = {ones}장, 0 = {len(rows) - ones}장 ({(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
