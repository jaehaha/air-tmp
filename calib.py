#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """베이스에 붙인 ArUco 마커로 overview 카메라 외부 보정(T_world_cam)을 구합니다. 로봇은 움직이지 않습니다.

    ./calib.py                  검사만: 검출, 계산, 확인 이미지 저장 (설정은 안 바뀜)
    ./calib.py --save           검사를 통과하면 config.yaml의 T_world_cam을 갱신 (백업 생성)
    ./calib.py --image a.png    카메라 대신 저장된 원본 이미지 사용

마커 위치/방향은 marker.yaml, 카메라는 config.yaml에서 수정합니다. T_A_B는 B 좌표의 점을 A 좌표로 바꾸는 행렬입니다. 내부 단위는 m."""
import argparse
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
AMBIGUITY_RATIO = 2.0        # 두 번째 자세 해의 오차가 첫 번째의 이 배수보다 작으면 모호하다고 봄
CORNER_NOISE_PX = 0.2        # 예상 오차 계산에 쓰는 코너 검출 오차 가정값


class CalibError(Exception):
    pass


# ---------------------------------------------------------------- 설정
def direction(v, name):
    if isinstance(v, str):
        m = re.fullmatch(r"([+-]?)([xyz])", v.strip().lower())
        if not m:
            raise CalibError(f"{name}: '{v}' 는 +x -x +y -y +z -z 또는 [a, b, c] 이어야 해요")
        d = np.eye(3)["xyz".index(m[2])] * (-1 if m[1] == "-" else 1)
    else:
        d = np.asarray(v, float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-9:
        raise CalibError(f"{name}: 방향 벡터가 잘못됐어요 ({v})")
    return d / np.linalg.norm(d)


def marker_pose(m):
    """T_B_M. 마커 축: x = 그림 오른쪽, y = 그림 위, z = 앞면 바깥."""
    p = np.asarray(m["xyz_mm"], float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise CalibError(f"마커 {m['id']}: xyz_mm은 [x, y, z] 숫자 3개여야 해요")
    z = direction(m["facing"], "facing")
    y = direction(m["up"], "up")
    y = y - z * (y @ z)
    if np.linalg.norm(y) < 0.1:
        raise CalibError(f"마커 {m['id']}: facing과 up이 같은 축이에요")
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = p / 1000
    return T


def square_points(size_mm):
    """OpenCV 코너 순서: 왼위, 오른위, 오른아래, 왼아래."""
    h = float(size_mm) / 2000
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])


def base_points(m):
    T = marker_pose(m)
    return square_points(m["size_mm"]) @ T[:3, :3].T + T[:3, 3]


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    ms = cfg.get("markers") or []
    ids = [m["id"] for m in ms]
    if not ms or len(set(ids)) != len(ids):
        raise CalibError("markers: 하나 이상 필요하고 id가 겹치면 안 돼요")
    for m in ms:
        if not float(m["size_mm"]) > 0:
            raise CalibError(f"마커 {m['id']}: size_mm은 0보다 커야 해요")
    return cfg


def load_camera(path):
    c = yaml.safe_load(Path(path).read_text())["overview"]
    if c.get("K") is None:
        raise CalibError("config.yaml의 overview.K가 비어 있어요. 내부 보정을 먼저 하세요")
    fx, fy, cx, cy = c["K"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    T = c.get("T_world_cam")
    return {"K": K, "dist": np.asarray(c.get("dist") or [0] * 5, float), "size": (c["width"], c["height"]),
            "T_old": None if T is None else np.asarray(T, float), "cam": c}


# ---------------------------------------------------------------- 영상
def grab(cam, n):
    dev = cam["device"]
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise CalibError(f"카메라를 열 수 없어요: {dev} (다른 프로그램이 쓰는 중인지 확인하세요)")
        if cam.get("fourcc"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam["fourcc"]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
        cap.set(cv2.CAP_PROP_FPS, cam.get("fps", 30))
        for _ in range(20):                       # 자동 노출 안정화
            cap.read()
        frames = [f for ok, f in (cap.read() for _ in range(n)) if ok]
    finally:
        cap.release()
    if not frames:
        raise CalibError("카메라에서 프레임을 받지 못했어요")
    return frames


def detect(frames, dictionary, ids):
    """{id: (코너 중앙값 4x2, 프레임 간 흔들림 px, 검출 프레임 수)}, 설정에 없는 id 목록"""
    if not hasattr(cv2.aruco, dictionary):
        raise CalibError(f"모르는 dictionary: {dictionary}")
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), p)
    seen, other = {}, set()
    for f in frames:
        corners, found, _ = det.detectMarkers(f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        found = [] if found is None else [int(i) for i in np.ravel(found)]
        for i, c in zip(found, corners):
            if i not in ids:
                other.add(i)
            elif found.count(i) > 1:
                raise CalibError(f"ID {i} 마커가 화면에 두 개 이상 보여요. 하나만 남기세요")
            else:
                seen.setdefault(i, []).append(c.reshape(4, 2))
    out = {}
    for i, c in seen.items():
        if len(c) >= max(1, len(frames) / 2):     # 절반 이상 프레임에서 보인 마커만 사용
            c = np.array(c, float)
            out[i] = (np.median(c, axis=0), float(c.std(axis=0).max()), len(c))
    return out, sorted(other)


# ---------------------------------------------------------------- 계산
def to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(np.asarray(rvec, float))[0], np.ravel(tvec)
    return T


def project(P, T, K, dist):
    return cv2.projectPoints(np.asarray(P, float), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, dist)[0].reshape(-1, 2)


def rms(P, uv, T, K, dist):
    return float(np.sqrt(((project(P, T, K, dist) - uv) ** 2).sum(1).mean()))


def refine(P, uv, T, K, dist):
    r, t = cv2.solvePnPRefineLM(P, uv, K, dist, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy())
    return to_T(r, t)


def marker_candidates(size_mm, uv, K, dist):
    """정사각형 마커 하나의 자세 해 두 개 (T_C_M)."""
    _, rs, ts, _ = cv2.solvePnPGeneric(square_points(size_mm), uv, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    return [to_T(r, t) for r, t in zip(rs, ts) if np.isfinite(r).all() and np.isfinite(t).all() and np.ravel(t)[2] > 0]


def solve(markers, found, K, dist):
    """보이는 마커를 모두 써서 T_C_B(= T_world_cam)를 구함. 반환: [(오차 px, T_C_B)] 오차 순, P, uv"""
    used = [m for m in markers if m["id"] in found]
    P = np.vstack([base_points(m) for m in used])
    uv = np.vstack([found[m["id"]][0] for m in used])
    sols = []
    for m in used:
        for T_C_M in marker_candidates(m["size_mm"], found[m["id"]][0], K, dist):
            T = refine(P, uv, T_C_M @ np.linalg.inv(marker_pose(m)), K, dist)
            front = ((P @ T[:3, :3].T + T[:3, 3])[:, 2] > 0).all()
            if not np.isfinite(T).all() or not front or np.linalg.inv(T)[2, 3] <= 0:      # 카메라가 테이블 아래
                continue
            if all(np.abs(T - S).max() > 1e-3 for _, S in sols):
                sols.append((rms(P, uv, T, K, dist), T))
    if not sols:
        raise CalibError("카메라가 테이블 위에 오는 해가 없어요. marker.yaml의 xyz_mm / facing / up을 확인하세요")
    return sorted(sols, key=lambda s: s[0]), P, uv


def to_plane(uv, T, K, dist, z):
    """픽셀 -> 베이스 좌표계 높이 z 평면의 점."""
    n = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, dist).reshape(-1, 2)
    d = np.column_stack([n, np.ones(len(n))]) @ T[:3, :3]
    o = np.linalg.inv(T)[:3, 3]
    return o + d * ((z - o[2]) / d[:, 2])[:, None]


def workspace_points(z=0.025):
    a = np.deg2rad(np.arange(-90, 91, 30))
    return np.array([[r * np.cos(t), r * np.sin(t), z] for r in (0.10, 0.16, 0.23) for t in a])


def expected_error_mm(P, T, K, dist, n=200):
    """코너가 CORNER_NOISE_PX만큼 틀릴 때 작업 영역 큐브 윗면 XY 오차 (중앙값, 95%). 마커 부착 오차는 별도."""
    rng = np.random.default_rng(0)
    W, uv0 = workspace_points(), project(P, T, K, dist)
    px = project(W, T, K, dist)
    e = []
    for _ in range(n):
        Tn = refine(P, uv0 + rng.normal(0, CORNER_NOISE_PX, uv0.shape), T, K, dist)
        e.append(np.linalg.norm((to_plane(px, Tn, K, dist, W[0, 2]) - W)[:, :2], axis=1))
    return np.percentile(np.array(e) * 1000, [50, 95])


# ---------------------------------------------------------------- 출력
def draw(img, T, K, dist, found, P=None):
    img = img.copy()

    def line(pts, col, w=1):
        cv2.polylines(img, [np.round(project(pts, T, K, dist)).astype(np.int32)], False, col, w, cv2.LINE_AA)
    for i, (c, _, _) in found.items():
        cv2.polylines(img, [np.round(c).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"ID {i}", tuple(int(v) for v in c.max(0) + 4), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    if T is None:
        return img
    a = np.linspace(0, 2 * np.pi, 73)
    for r in (0.08, 0.23):
        line(np.column_stack([r * np.cos(a), r * np.sin(a), 0 * a]), (0, 200, 0))
    for ax, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        end = np.eye(3)[ax] * 0.10
        line(np.array([[0, 0, 0], end]), col, 2)
        cv2.putText(img, "xyz"[ax], tuple(int(v) for v in project(end[None], T, K, dist)[0]), 0, 0.6, col, 2, cv2.LINE_AA)
    return img


def save_T(path, T):
    """config.yaml에서 overview.T_world_cam 한 줄만 교체. 주석과 나머지는 그대로."""
    path = Path(path)
    text = path.read_text()
    before = yaml.safe_load(text)
    row = "[" + ", ".join("[" + ", ".join(f"{v:.6f}" for v in r) + "]" for r in T) + "]"
    new, n = re.subn(r"(?m)^(\s+T_world_cam:[ \t]*)(null|\[\[.*?\]\])", lambda m: m[1] + row, text)
    if n != 1:
        raise CalibError(f"{path}에서 한 줄짜리 T_world_cam을 하나만 찾아야 하는데 {n}개예요. 저장하지 않았어요")
    after = yaml.safe_load(new)
    ok = np.allclose(after["overview"]["T_world_cam"], T, atol=1e-6)
    after["overview"]["T_world_cam"] = before["overview"]["T_world_cam"]
    if not ok or after != before:
        raise CalibError("저장 전 확인 실패: 다른 값이 바뀔 수 있어 저장하지 않았어요")
    bak = path.with_name(f"{path.name}.bak.{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copy2(path, bak)
    path.write_text(new)
    return bak


def run(a):
    cfg = load_config(a.config)
    cam = load_camera(a.camera_config)
    K, dist = cam["K"], cam["dist"]
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise CalibError(f"이미지를 읽을 수 없어요: {a.image}")
        frames = [img]
    else:
        print(f"카메라: {cam['cam']['device']}")
        frames = grab(cam["cam"], int(cfg["frames"]))
    if frames[0].shape[1::-1] != cam["size"]:
        raise CalibError(f"영상 크기 {frames[0].shape[1::-1]}가 K를 잰 크기 {cam['size']}와 달라요")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "frame.png"), frames[-1])

    markers = cfg["markers"]
    found, other = detect(frames, cfg["dictionary"], [m["id"] for m in markers])
    if other:
        print(f"[참고] marker.yaml에 없는 ID도 보여요 (무시함): {other}")
    if not found:
        raise CalibError(f"마커를 찾지 못했어요. 찍힌 화면을 확인하세요: {out / 'frame.png'}\n"
                         "  손목 카메라 화면이면 USB 번호가 바뀐 것이니 config.yaml의 overview.device를 고치세요")
    for m in markers:
        if m["id"] not in found:
            print(f"[경고] ID {m['id']}: 안 보여서 뺐어요")
            continue
        c, jit, n = found[m["id"]]
        side = np.linalg.norm(c - np.roll(c, 1, 0), axis=1).mean()
        d = np.linalg.norm(marker_candidates(m["size_mm"], c, K, dist)[0][:3, 3])
        print(f"ID {m['id']}: {n}/{len(frames)} 프레임 검출, 한 변 {side:.0f} px, 카메라까지 {d * 1000:.0f} mm, 흔들림 {jit:.2f} px")

    unset = [m["id"] for m in markers if m["id"] in found and m.get("xyz_mm") is None]
    if unset:
        cv2.imwrite(str(out / "check.png"), draw(frames[-1], None, K, dist, found))
        raise CalibError(f"마커 검출은 됐어요. 이제 {a.config}에서 ID {unset}의 xyz_mm을 채우고 다시 실행하세요")

    sols, P, uv = solve(markers, found, K, dist)
    err, T = sols[0]
    bad = []
    if err > cfg["max_reproj_px"]:
        bad.append(f"재투영 오차가 {cfg['max_reproj_px']} px보다 커요")
    if len(sols) > 1 and sols[1][0] < AMBIGUITY_RATIO * max(err, 0.05):
        p2 = np.linalg.inv(sols[1][1])[:3, 3] * 1000
        bad.append(f"자세 해가 두 개라 구분이 안 돼요 (다른 해의 카메라 위치 {np.round(p2).astype(int).tolist()} mm). "
                   "마커를 추가하거나 더 크게 만드세요")
    med, p95 = expected_error_mm(P, T, K, dist)
    print(f"재투영 오차: {err:.2f} px")
    print(f"카메라 위치(베이스 기준): {np.round(np.linalg.inv(T)[:3, 3] * 1000).astype(int).tolist()} mm")
    print(f"작업 영역 예상 XY 오차: 보통 {med:.1f} mm, 나쁘면 {p95:.1f} mm (코너 오차 {CORNER_NOISE_PX} px 가정, 부착 오차 제외)")
    if cam["T_old"] is not None:
        W = workspace_points()
        diff = np.linalg.norm((to_plane(project(W, cam["T_old"], K, dist), T, K, dist, W[0, 2]) - W)[:, :2], axis=1)
        print(f"지금 저장된 보정과의 차이: 작업 영역에서 평균 {diff.mean() * 1000:.1f} mm, 최대 {diff.max() * 1000:.1f} mm")
    cv2.imwrite(str(out / "check.png"), draw(frames[-1], T, K, dist, found))
    print("T_world_cam:\n" + "\n".join("  - [" + ", ".join(f"{v:.6f}" for v in r) + "]" for r in T))
    print(f"확인 이미지: {out / 'check.png'}  (축이 만나는 점 = 베이스 원점, 빨강 x = 로봇 정면, 초록 원 = 반경 80 / 230 mm)")
    if bad:
        raise CalibError("검사 불통과: " + " / ".join(bad))
    print("검사 통과")
    if a.save:
        print(f"저장 완료: {a.camera_config}\n백업: {save_T(a.camera_config, T)}")
    else:
        print("아직 저장하지 않았어요. 확인 이미지가 맞으면 --save를 붙여 다시 실행하세요")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "marker.yaml"))
    ap.add_argument("--camera-config", default=str(HERE / "config.yaml"))
    ap.add_argument("--image")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default=str(HERE / "out"))
    try:
        run(ap.parse_args())
    except CalibError as e:
        sys.exit(f"[중단] {e}")


if __name__ == "__main__":
    main()
