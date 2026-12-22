#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """시뮬 집기 시연을 모아 LeRobot 데이터셋으로 저장합니다 (로봇, 카메라 불필요).

    ./collect.py ~/air-final-dataset -n 500

시연 동작은 gen.py와 같습니다 (block 자세에서 시작 -> 내려가기 -> 쥐기 -> 6 cm 들기). 성공한 시연만 저장합니다.
시연마다 아래를 무작위로 바꿉니다.
  - 블럭 위치와 방향, 시작 자세 오차 (START), 그릇 위치
  - 손목 카메라: sim.yaml에 저장한 값과 config.yaml의 실물 추정값 사이 + 작은 오차 (CAM)
  - 블럭과 손가락 색, 흰 테이블의 밝기, 조명 (그림자 없음), 베이스의 마커, 영상의 밝기 / 색감 / 흐림 / 잡음

저장 내용 (30 Hz): observation.images.wrist (640x480, 실물 카메라와 같은 방향), observation.state = 관절 5개 [rad] + 그리퍼
(0 닫힘 .. 1 열림), action = 그때 보낸 목표. 시연마다 쓴 무작위 값은 meta/air_episodes.jsonl에 있습니다."""
import argparse
import colorsys
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

import sim
from gen import episode
from robot import config
from robot.planner import PlanError
from robot.sim import props

TASK = "grasp the cube and lift it"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
START = {"xy": 0.015, "z": 0.010, "tilt": 3, "roll": 3}                 # 시작 자세 오차 ± [m, 도]
CAM = {"x": 4, "y": 4, "z": 4, "pitch": 2, "yaw": 1.5, "roll": 1.5, "fov": 1}      # 손목 카메라 오차 ± [mm, 도]
MIN_SEEN = 90                                                           # 시작할 때 블럭이 이만큼은 보여야 함 [%]


def lab(rgb):
    return cv2.cvtColor(np.float32([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0]


def colors(rng):
    """테이블과 블럭 색. 둘은 확실히 달라야 함."""
    while True:
        table = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0, 0.015), rng.uniform(0.8, 0.95))              # 실물처럼 흰색
        hue = rng.uniform(0.04, 0.10) if rng.random() < 0.4 else rng.random()             # 40%는 주황, 나머지는 아무 색
        cube = colorsys.hsv_to_rgb(hue, rng.uniform(0.65, 1), rng.uniform(0.5, 1))
        if np.linalg.norm(lab(table) - lab(cube)) > 40:
            return ["#" + "".join(f"{int(round(v * 255)):02x}" for v in c) for c in (table, cube)]


def setup(st, rng, base):
    """시연 하나의 카메라와 장면. 반환: 설정, 기록할 값."""
    a, b, t = st.presets["saved"]["wrist"], st.presets["real"]["wrist"], rng.random()
    wrist = {k: a[k] + t * (b[k] - a[k]) + rng.uniform(-CAM[k], CAM[k]) for k in sim.CAM_KEYS}
    table, cube = colors(rng)
    env = {**base["env"], "table": table, "cube": cube, "light": rng.uniform(70, 115), "angle": rng.uniform(0, 360), "bowl": int(rng.random() < 0.7)}
    while True:
        env["bowl_x"], env["bowl_y"] = rng.uniform(0, 330), rng.uniform(-300, 300)
        if np.hypot(env["bowl_x"], env["bowl_y"]) > 180:
            break
    m, dark, tip, mark = st.m, rng.uniform(0.04, 0.3), rng.uniform(0.35, 0.85), rng.random() < 0.85
    for g in range(m.ngeom):
        name = m.geom(g).name
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            m.geom_rgba[g, :3] = dark
        elif name.startswith("tip_"):
            m.geom_rgba[g] = [*[rng.uniform(0.75, 0.95)] * 3, tip]
        elif name.startswith("mark_"):
            m.geom_rgba[g, 3] = mark
    look = {"gain": rng.uniform(0.85, 1.15), "white": rng.uniform(0.98, 1.02, 3).tolist(), "blur": rng.uniform(0, 1.1), "noise": rng.uniform(0, 5)}
    return {**base, "wrist": wrist, "env": env}, {"camera": wrist, "env": env, "finger": dark, "marker": bool(mark), "image": look}


def perturb(st, rng):
    """시작 자세에 오차를 줌."""
    for _ in range(50):
        off = rng.uniform(-1, 1, 5) * [START["xy"], START["xy"], START["z"], np.deg2rad(START["tilt"]), np.deg2rad(START["roll"])]
        q0 = st.goal + [0, 0, 0, 0, off[4]]
        r = st.kin.ik(st.kin.fk(st.goal)[0] + off[:3], None, q0, st.kin.tilt(st.goal) + off[3], restarts=0)
        if r.success and np.abs(r.q - q0).max() < 0.4:
            z, hit = st.col.check(r.q, 0.5)
            if z >= 0.01 and not hit:
                st.teleport(r.q)
                return off
    raise PlanError("시작 자세 오차를 줄 수 없음")


def degrade(img, look, rng):
    """웹캠 영상처럼 밝기, 색감, 흐림, 잡음을 줌 (RGB)."""
    out = img.astype(np.float32) * (look["gain"] * np.float32(look["white"]))
    if look["blur"] > 0.25:
        out = cv2.GaussianBlur(out, (0, 0), look["blur"])
    if look["noise"] > 0.5:
        noise = np.empty(img.shape, np.float32)
        cv2.randn(noise, (0, 0, 0), (look["noise"],) * 3)
        out += noise
    return np.clip(out, 0, 255).astype(np.uint8)


def work(k, todo, seed, root, threads, out):
    """작업자 하나: 시연 todo개를 자기 폴더에 저장."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    cv2.setNumThreads(1)
    st, metas, skips = sim.Studio(props), [], {}
    st.m.light_castshadow[:] = 0                                        # 그림자 끔
    saved = st.presets["saved"]
    base = {**saved, "env": {**sim.ENV, **saved.get("env", {})},
            "scene": {"x": 200.0, "y": 0.0, "yaw": 0.0, **{a: float(b) for a, b in st.start().items()}}}
    ds = LeRobotDataset.create(repo_id="local/part", fps=st.hz, root=root / f"part_{k}", robot_type="omx_follower_sim", vcodec="libsvtav1",
                               streaming_encoding=True, encoder_threads=threads, encoder_queue_maxsize=400, features={
        "observation.images.wrist": {"dtype": "video", "shape": (sim.H, sim.W, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS}, "action": {"dtype": "float32", "shape": (6,), "names": JOINTS}})
    n = 0
    while len(metas) < todo:
        if n > 50 + 4 * todo:
            raise RuntimeError(f"실패가 너무 많아요: {skips}")
        rng, n = np.random.default_rng([seed, k, n]), n + 1
        cv2.setRNGSeed(int(rng.integers(1 << 30)))
        st.rng, why, off = rng, None, []

        def start(st_):
            off.append(perturb(st_, rng))
            if st_.seen(st_.d, "wrist") < MIN_SEEN:
                raise PlanError("시작할 때 블럭이 잘림")
        try:
            s, info = setup(st, rng, base)
            rec, ok, _ = episode(st, s, False, size=None, start=start)
            why = None if ok else "못 집음"
        except (PlanError, ValueError) as e:
            why = str(e)
        if why:
            skips[why] = skips.get(why, 0) + 1
            continue
        for img, q, a in zip(rec["wrist"], rec["state"], rec["action"]):
            ds.add_frame({"observation.images.wrist": degrade(img, info["image"], rng), "observation.state": q, "action": a, "task": TASK})
        ds.save_episode()
        metas.append({"part": k, "try": n - 1, "frames": len(rec["state"]), "cube": rec["cube"].tolist(), "start_error": off[0].tolist(), **info})
        out.put(1)
    ds.finalize()
    (root / f"part_{k}.json").write_text(json.dumps({"episodes": metas, "skips": skips}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="저장할 폴더 (없어야 함)")
    ap.add_argument("-n", type=int, default=500, help="시연 개수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    out = a.out.expanduser().resolve()
    root = out.with_name(out.name + ".parts")
    for p in (out, root):
        if p.exists():
            raise SystemExit(f"이미 있어요: {p}\n  다른 이름을 쓰거나 직접 지우고 다시 실행하세요")
    if not sim.OUT.exists():
        raise SystemExit("sim.yaml이 없어요. ./sim.py에서 카메라를 정하고 저장하세요")
    settings = {p.name: p.read_text() for p in (sim.OUT, config.CONFIG)}
    root.mkdir(parents=True)
    ctx, t0, done, w = mp.get_context("spawn"), time.time(), 0, max(1, min(a.workers, a.n))
    q = ctx.Queue()
    ps = [ctx.Process(target=work, args=(k, a.n // w + (k < a.n % w), a.seed, root, 2, q)) for k in range(w)]
    for p in ps:
        p.start()
    try:
        while any(p.is_alive() for p in ps) or not q.empty():
            if any(p.exitcode for p in ps):
                raise SystemExit(f"작업이 실패해 멈췄어요. 만들던 파일: {root}")
            try:
                done += q.get(timeout=1)
            except Exception:                                           # queue.Empty
                continue
            if done % 20 == 0 or done == a.n:
                print(f"{done}/{a.n}개, {time.time() - t0:.0f}초", flush=True)
    finally:
        for p in ps:
            if p.is_alive():
                p.terminate()
    for p in ps:
        p.join()
    if any(p.exitcode for p in ps):
        raise SystemExit(f"작업이 실패했어요. 만들던 파일: {root}")

    from lerobot.datasets.aggregate import aggregate_datasets
    aggregate_datasets(repo_ids=["local/part"] * w, roots=[root / f"part_{k}" for k in range(w)], aggr_repo_id=f"local/{out.name}", aggr_root=out)
    parts = [json.loads((root / f"part_{k}.json").read_text()) for k in range(w)]
    eps, skips = [e for p in parts for e in p["episodes"]], {}
    for p in parts:
        for why, n in p["skips"].items():
            skips[why] = skips.get(why, 0) + n
    if json.loads((out / "meta/info.json").read_text())["total_episodes"] != len(eps) or len(eps) != a.n:
        raise SystemExit(f"합친 시연 수가 맞지 않아요. 만들던 파일: {root}")
    (out / "meta/air_episodes.jsonl").write_text("".join(json.dumps({"episode_index": i, **e}) + "\n" for i, e in enumerate(eps)))
    (out / "meta/air_info.json").write_text(json.dumps({"seed": a.seed, "workers": w, "skips": skips, "start_error": START, "camera_error": CAM,
                                                        "settings": settings}, ensure_ascii=False, indent=1))
    shutil.rmtree(root)
    print(f"저장: {out} ({len(eps)}개, {sum(e['frames'] for e in eps)}프레임). 버린 시도: {skips or '없음'}")


if __name__ == "__main__":
    main()
