#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """시뮬에서 집기 시연을 만들어 저장합니다 (로봇, 카메라 불필요).

    ./gen.py                       시연 1개를 data/에 저장
    ./gen.py --video ~/test.mp4    영상도 만듦 (왼쪽 = 손목 카메라, 오른쪽 = 옆에서 본 모습)

블럭을 무작위로 놓고 goto.py의 block 자세에서 시작해, 블럭까지 곧게 내려가 잡고 들어 올립니다. 시작할 때 손목 회전은 늘 같음.
카메라와 장면은 sim.yaml (./sim.py에서 저장). 실패한 시연은 버리고 다시 만듭니다.
저장 내용 (30 Hz): wrist = 손목 영상 (RGB), state = 관절 5개 [rad] + 그리퍼 (0 닫힘 .. 1 열림), action = 그때 보낸 목표."""
import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

import sim
from robot import config
from robot.planner import PlanError

LIFT, SETTLE, CLOSE, HOLD = 0.06, 0.3, 0.8, 0.5                          # 들어 올릴 높이 [m], 단계별 시간 [s]


def grasp_path(st):
    """시작 관절값에서 테이블에 안 닿는 가장 낮은 곳까지 내려가는 경로와, 다시 올라오는 경로."""
    p = st.d.body("cube").xpos.copy()
    for z in np.arange(st.cfg["cube"]["size"] / 2, st.cfg["cube"]["size"], 0.001):
        try:
            down = st.planner.line_seg(st.goal, np.r_[p[:2], z])
            up = st.planner.line_seg(down[-1], np.r_[p[:2], z + LIFT])
        except PlanError:
            continue
        # 열린 손가락과 닫힌 손가락 모두 테이블에 닿지 않아야 함
        if all(st.col.check(down[-1], g)[0] >= st.cfg["motion"]["table_clear"] for g in (0.5, 0.25, 0.0)):
            return down, up
    raise PlanError("내려갈 수 없어요")


def side_view(st):
    cam = mujoco.MjvCamera()
    cube = st.start_cube
    cam.lookat[:], cam.distance = (cube[0] * 0.8, cube[1] * 0.8, 0.07), 0.55
    cam.azimuth, cam.elevation = float(np.rad2deg(st.start_pan)) + 115, -18
    st.r.update_scene(st.d, camera=cam)
    return st.r.render()[..., ::-1].copy()


def episode(st, s, video, size=(320, 240), start=None):
    """시연 하나. size = 저장할 영상 크기 (None = 그대로), start = 시작 자세를 바꾸는 함수. 반환: 기록, 성공 여부, 영상 장면."""
    c = st.random(s)
    st.set_cams(s)
    st.start_cube, st.start_pan = st.d.body("cube").xpos.copy(), float(st.goal[0])
    if start:
        start(st)
    down, up = grasp_path(st)
    n = lambda sec: int(sec * st.hz)
    cmds = [(st.goal, 0.5, "start")] * n(SETTLE) + [(q, 0.5, "down") for q in down] + [(down[-1], 0.0, "close")] * n(CLOSE)
    cmds += [(q, 0.0, "lift") for q in up] + [(up[-1], 0.0, "hold")] * n(HOLD)
    rec, frames = {"wrist": [], "state": [], "action": []}, []
    for q, g, name in cmds:
        mujoco.mj_forward(st.m, st.d)
        img = st.shot(st.d, "wrist")
        rec["wrist"].append((cv2.resize(img, size, interpolation=cv2.INTER_AREA) if size else img)[..., ::-1])
        rec["state"].append(np.append(st.d.qpos[st.qadr], st.d.qpos[st.gadr[0]]))
        if video:
            frames.append((img, side_view(st), name))
        st.goal, st.to_grip = np.asarray(q, float), g
        st.tick({}, 0)
        rec["action"].append(np.append(st.goal, st.grip))
    held = st.cfg["policy"]["held_range"]
    ok = st.d.body("cube").xpos[2] > st.start_cube[2] + LIFT * 0.7 and held[0] < st.d.qpos[st.gadr[0]] < held[1]
    return {k: np.array(v, np.uint8 if k == "wrist" else np.float32) for k, v in rec.items()} | {"cube": np.array([c["x"], c["y"], c["yaw"]])}, bool(ok), frames


def write_video(path, frames, hz):
    path.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x480", "-r", str(hz), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for wrist, side, name in frames:
        im = np.hstack([wrist, side])
        for text, x in ((f"wrist camera  [{name}]", 12), ("side view", 652)):
            cv2.putText(im, text, (x, 28), 0, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(im, text, (x, 28), 0, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("영상 저장 실패")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=1, help="시연 개수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", type=Path, help="영상 파일 (.mp4)")
    a = ap.parse_args()
    if a.video and not shutil.which("ffmpeg"):
        raise SystemExit("영상을 만들려면 ffmpeg가 필요해요")
    st = sim.Studio()
    if "saved" not in st.presets:
        raise SystemExit("sim.yaml이 없어요. ./sim.py에서 카메라를 정하고 저장하세요")
    st.rng, saved, cube = np.random.default_rng(a.seed), st.presets["saved"], st.cfg["cube"]
    s = {**saved, "env": {**sim.ENV, **saved.get("env", {})},
         "scene": {"x": 200.0, "y": 0.0, "yaw": 0.0, "tilt": float(cube["tilt_deg"]), "height": cube["above"] * 1000, "ahead": cube["ahead"] * 1000, "side": cube["side"] * 1000, "roll": float(cube["roll_deg"])}}
    out, done, tries, frames = config.ROOT / "data", 0, 0, []
    out.mkdir(exist_ok=True)
    while done < a.n:
        tries += 1
        if tries > 20 + 3 * a.n:
            raise SystemExit("실패가 너무 많아 멈췄어요")
        try:
            rec, ok, fr = episode(st, s, bool(a.video))
        except PlanError as e:
            print(f"건너뜀: {e}")
            continue
        x, y, yaw = rec["cube"]
        print(f"시도 {tries}: 블럭 ({x:.0f}, {y:.0f}) mm, {yaw:.0f}°, {len(rec['state']) / st.hz:.1f}초, {'성공' if ok else '실패 (버림)'}", flush=True)
        if ok:
            np.savez_compressed(out / f"ep_{a.seed:03d}_{done:04d}.npz", hz=st.hz, **rec)
            frames += fr
            done += 1
    print(f"저장: {out} ({done}개)")
    if a.video:
        write_video(a.video.expanduser(), frames, st.hz)
        print(f"영상: {a.video.expanduser()}")


if __name__ == "__main__":
    main()
