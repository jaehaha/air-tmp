#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """실물 시연 저장 (goto.py --dataset이 사용)과 LeRobot 데이터셋으로의 변환.

    ./goto.py --dataset                                      시연을 찍어 ~/air-real-dataset/ep_0000.npz ...에 저장
    ./record.py ~/air-real-dataset                           찍은 시연 목록
    ./record.py ~/air-real-dataset --to ~/air-real-lerobot   LeRobot 데이터셋으로 변환 (collect.py가 만드는 것과 같은 형식)

시연 파일 (30 Hz): 손목 영상 (JPEG, 카메라에서 나온 방향), state = 관절 5개 [rad] + 그리퍼 (0 닫힘 .. 1 열림), action = 로봇에 보낸 목표.
마음에 안 드는 시연은 그 파일만 지우면 됩니다."""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TASK = "grasp the cube and lift it"


class Teleop:
    """arm.servo에 넘기는 제어기: 리더암이 시작 때보다 움직인 만큼 로봇을 움직이고, 매 주기 기록."""

    def __init__(self, arm, leader, cam, done, grip_open):
        self.arm, self.leader, self.cam, self.done, self.grip_open = arm, leader, cam, done, grip_open
        self.q0, (self.deg0, _) = arm.start(), leader.read()
        self.rows, self.wait = [], None

    def __call__(self, q, grip):
        if self.wait:                                                   # 지난 주기의 action = 안전 필터를 거쳐 실제로 보낸 명령
            self.rows.append((*self.wait, np.append(self.arm._cmd, self.arm.grip)))
            self.wait = None
        if self.done():
            return None
        t, img = time.time(), self.cam.get()
        deg, squeeze = self.leader.read()
        self.wait = (cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel(), np.append(q, grip), t)
        return self.q0 + self.arm.r["sign"] * np.deg2rad(deg - self.deg0), self.grip_open * (1 - squeeze)

    def trimmed(self):
        """앞뒤로 가만히 있던 부분을 줄임 (앞 5, 뒤 15프레임은 남김)."""
        if len(self.rows) < 2:
            return []
        a = np.array([r[3] for r in self.rows])
        moved = np.flatnonzero(np.abs(a - a[0]).max(1) > 0.01)
        still = np.flatnonzero(np.abs(a - a[-1]).max(1) > 0.01)
        return self.rows[max(moved[0] - 5, 0):still[-1] + 16] if len(moved) and len(still) else []


def files(folder):
    return sorted(Path(folder).glob("ep_*.npz"))


def save(folder, rows, hz, cube):
    """시연 하나를 다음 번호로 저장. 반환: 파일."""
    old = files(folder)
    path = Path(folder) / f"ep_{int(old[-1].stem[3:]) + 1 if old else 0:04d}.npz"
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, hz=hz, cube=np.array(cube, float), jpg=np.concatenate([r[0] for r in rows]), size=np.array([len(r[0]) for r in rows]),
                 state=np.array([r[1] for r in rows], np.float32), time=np.array([r[2] for r in rows]), action=np.array([r[3] for r in rows], np.float32))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return path


def load(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["jpg"] = np.split(d["jpg"], np.cumsum(d["size"])[:-1])
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--to", type=Path, help="LeRobot 데이터셋을 만들 폴더 (없어야 함)")
    a = ap.parse_args()
    eps = files(a.folder.expanduser())
    if not eps:
        raise SystemExit(f"시연이 없어요: {a.folder}")
    ds, total = None, 0
    if a.to:
        out = a.to.expanduser().resolve()
        if out.exists():
            raise SystemExit(f"이미 있어요: {out}")
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    for p in eps:
        d = load(p)
        n, gap = len(d["state"]), np.diff(d["time"])
        total += n
        print(f"{p.name}: {n / d['hz']:.1f}초, 블럭 ({d['cube'][0] * 1000:.0f}, {d['cube'][1] * 1000:.0f}) mm, 끝 그리퍼 {d['state'][-1, 5]:.2f}"
              + (f"  [주의] 녹화가 밀린 곳이 있음 (가장 긴 간격 {gap.max() * 1000:.0f} ms)" if gap.max() > 3 / d["hz"] else ""))
        if not a.to:
            continue
        frames = [cv2.imdecode(j, cv2.IMREAD_COLOR)[..., ::-1] for j in d["jpg"]]
        if ds is None:
            ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=int(d["hz"]), root=out, robot_type="omx_follower", vcodec="libsvtav1", streaming_encoding=True,
                                       encoder_queue_maxsize=2000, features={
                "observation.images.wrist": {"dtype": "video", "shape": frames[0].shape, "names": ["height", "width", "channels"]},
                "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS}, "action": {"dtype": "float32", "shape": (6,), "names": JOINTS}})
        for img, s, act in zip(frames, d["state"], d["action"]):
            ds.add_frame({"observation.images.wrist": np.ascontiguousarray(img), "observation.state": s, "action": act, "task": TASK})
        ds.save_episode()
    if ds is not None:
        ds.finalize()
        print(f"변환: {out}")
    print(f"시연 {len(eps)}개, {total}프레임")


if __name__ == "__main__":
    main()
