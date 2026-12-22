#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """학습한 손목 카메라 grasp 모델이 시뮬에서 실제로 집는지 성공률을 잽니다 (로봇, 카메라 불필요).

    ./evaluate.py models/grasp_wrist/best -n 240

장면은 collect.py와 같은 방식으로 무작위로 만들고 (학습 때와 다른 seed), 블럭 색 여섯 가지를 고르게 씁니다.
성공 = 12초 안에 블럭을 쥐고 4 cm 넘게 들어 올려 0.5초 유지."""
import argparse
import collections
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2
import mujoco
import numpy as np

import collect
import policy
import sim
from robot import config
from robot.planner import PlanError

COLORS = {"red": "#c82323", "orange": "#e87817", "yellow": "#f0c81e", "green": "#289646", "blue": "#2850c8", "purple": "#6e3caa"}
KO = dict(red="빨강", orange="주황", yellow="노랑", green="초록", blue="파랑", purple="보라")
LIMIT = 12.0


def rollout(st, act, n_action, look, rng):
    """반환: 결과, 걸린 시간 [초]."""
    z0, held, closed, near = st.d.body("cube").xpos[2], 0, False, 1.0
    for i in range(int(LIMIT * st.hz)):
        if i % n_action == 0:
            mujoco.mj_forward(st.m, st.d)
            img = collect.degrade(st.shot(st.d, "wrist")[..., ::-1], look, rng)
            plan = act.chunk(img, np.append(st.d.qpos[st.qadr], st.d.qpos[st.gadr[0]]))
        a = plan[i % n_action]
        st.goal, st.grip = np.clip(a[:5], st.kin.lo, st.kin.hi), float(np.clip(a[5], 0, 1))
        st.to_grip = st.grip
        st.tick({}, 0)
        closed |= st.grip < 0.1
        cube = st.d.body("cube").xpos
        near = min(near, np.linalg.norm(st.kin.fk(st.d.qpos[st.qadr])[0] - cube))
        held = held + 1 if cube[2] > z0 + 0.04 else 0
        if held >= st.hz // 2:
            return "성공", (i + 1) / st.hz
    return ("쥐려 했지만 놓침" if closed else "블럭까지 갔지만 안 닫음" if near < 0.02 else "블럭까지 못 감"), LIMIT


def work(k, jobs, path, n_action, seed, out):
    cv2.setNumThreads(1)
    st, act = sim.Studio(collect.props), policy.Act(path.resolve(), n_action)
    st.m.light_castshadow[:] = 0
    saved = st.presets["saved"]
    base = {**saved, "env": {**sim.ENV, **saved.get("env", {})}, "scene": {"x": 200.0, "y": 0.0, "yaw": 0.0, **{a: float(b) for a, b in st.start().items()}}}
    for j, color in jobs:
        for t in range(100):
            rng = np.random.default_rng([seed, j, t])
            st.rng = rng
            try:
                s, info = collect.setup(st, rng, base)
                s["env"]["cube"] = COLORS[color]
                c = st.random(s)
                st.set_cams(s)
                collect.perturb(st, rng)
                mujoco.mj_forward(st.m, st.d)
                if st.seen(st.d, "wrist") >= collect.MIN_SEEN:
                    break
            except (PlanError, ValueError):
                continue
        else:
            raise RuntimeError("장면을 만들 수 없어요")
        why, sec = rollout(st, act, act.n, info["image"], rng)
        out.put({"color": color, "result": why, "sec": sec, "cube": [c["x"], c["y"], c["yaw"]], "pitch": info["camera"]["pitch"], "fov": info["camera"]["fov"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("-n", type=int, default=240)
    ap.add_argument("--n-action", type=int, default=config.load()["policy"]["n_action"], help="예측 중 실제로 쓰고 다시 예측할 스텝 수 (기본: config.yaml)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--save", type=Path, help="결과를 한 줄씩 저장할 파일")
    a = ap.parse_args()
    names, ctx, t0 = list(COLORS), mp.get_context("spawn"), time.time()
    jobs = [(i, names[i % 6]) for i in range(a.n)]
    q = ctx.Queue()
    ps = [ctx.Process(target=work, args=(k, jobs[k::a.workers], a.model, a.n_action, a.seed, q), daemon=True) for k in range(a.workers)]
    for p in ps:
        p.start()
    rows = []
    while len(rows) < a.n:
        try:
            rows.append(q.get(timeout=2))
        except Exception:                                               # queue.Empty
            if any(p.exitcode for p in ps):
                raise SystemExit("시험하다 멈췄어요")
    if a.save:
        a.save.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    ok = [r["result"] == "성공" for r in rows]
    print(f"성공 {sum(ok)}/{a.n} ({100 * np.mean(ok):.0f}%), 성공한 시도의 평균 {np.mean([r['sec'] for r in rows if r['result'] == '성공'] or [0]):.1f}초, 시험에 {time.time() - t0:.0f}초")

    def table(title, key, order):
        g = collections.defaultdict(list)
        for r, o in zip(rows, ok):
            g[key(r)].append(o)
        print(title + ": " + ", ".join(f"{k} {sum(g[k])}/{len(g[k])}" for k in order if k in g))
    table("색", lambda r: KO[r["color"]], KO.values())
    table("거리", lambda r: f"{int(np.hypot(*r['cube'][:2]) // 50 * 5)}cm~", [f"{d}cm~" for d in range(10, 35, 5)])
    table("카메라 각도", lambda r: "저장값 쪽" if r["pitch"] < 89.5 else "실물 쪽", ["저장값 쪽", "실물 쪽"])
    print("실패:", dict(collections.Counter(r["result"] for r in rows if r["result"] != "성공")) or "없음")


if __name__ == "__main__":
    main()
