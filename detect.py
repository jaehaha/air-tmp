#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """overview 카메라로 큐브와 그릇을 찾아 베이스 기준 좌표를 구합니다. 색은 구분하지 않고 로봇도 움직이지 않습니다.

    ./detect.py                좌표 출력, 확인 이미지 out/detect.png 저장
    ./detect.py --image a.png  카메라 대신 저장된 원본 이미지 사용

방법: 주변 테이블 색과 다른 덩어리를 찾고, 크기를 아는 큐브를 (x, y, 회전)을 바꿔 가며 화면에 투영해
덩어리와 가장 잘 겹치는 자세를 고릅니다. 옆면까지 함께 맞추므로 비스듬히 보여도 중심이 밀리지 않습니다.
큐브는 테이블 위에 한 층으로, 서로 떨어져 있어야 합니다. 그릇은 크기를 아는 윗면 / 바닥 원을 투영한
윤곽이 색 경계와 가장 잘 맞는 위치를 찾습니다 (테두리 높이를 아므로 테두리 원의 중심이 바로 나옴). 설정은 config.yaml의 cube, bowl."""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import calib
from robot import config

UP = 4          # 겹침을 계산할 때의 확대 배율


@dataclass
class Cube:
    x: float            # 큐브 중심 [m], 베이스 기준
    y: float
    yaw: float          # 면의 방향 [rad], 90도 대칭
    score: float        # 투영한 큐브와 덩어리의 겹침 (IoU, 1 = 완전 일치)
    outline: np.ndarray


@dataclass
class Bowl:
    x: float            # 윗면 테두리 원의 중심 [m], 베이스 기준
    y: float
    score: float
    outline: np.ndarray


def corners(x, y, yaw, size):
    h, c, s = size / 2, np.cos(yaw), np.sin(yaw)
    xy = np.array([[-h, -h], [h, -h], [h, h], [-h, h]]) @ np.array([[c, s], [-s, c]]) + (x, y)
    return np.vstack([np.c_[xy, np.zeros(4)], np.c_[xy, np.full(4, size)]])


def outline(p, size, cam):
    uv = calib.project(corners(*p, size), cam["T_old"], cam["K"], cam["dist"])
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)


def foreground(img, threshold):
    """주변 테이블 색과 다른 픽셀. 그림자는 색보다 밝기만 바뀌므로 밝기 차이는 약하게 반영."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    bg = cv2.medianBlur(lab, 101)
    d = (lab.astype(np.float32) - bg) * (0.4, 1, 1)
    m = (np.sqrt((d ** 2).sum(2)) > threshold).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def fit(mask, p0, size, cam):
    """mask와 가장 잘 겹치는 (x, y, yaw), 겹침."""
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = xs.min() - 12, ys.min() - 12, xs.max() + 13, ys.max() + 13
    pad = cv2.copyMakeBorder(mask, 12, 12, 12, 12, cv2.BORDER_CONSTANT)
    big = cv2.resize(pad[y0 + 12:y1 + 12, x0 + 12:x1 + 12] * 255, None, fx=UP, fy=UP, interpolation=cv2.INTER_LINEAR) > 127

    def iou(p):
        o = ((outline(p, size, cam) - (x0, y0) + 0.5) * UP - 0.5) * 16
        r = np.zeros(big.shape, np.uint8)
        cv2.fillConvexPoly(r, np.round(o).astype(np.int32), 1, shift=4)
        r = r > 0
        return (r & big).sum() / max((r | big).sum(), 1)
    best = max(((iou(p), p) for a in np.deg2rad(np.arange(0, 90, 7.5)) for p in [np.r_[p0, a]]), key=lambda t: t[0])
    step = np.array([0.003, 0.003, np.deg2rad(5)])
    while step[0] > 1e-4:
        new = max(((iou(best[1] + d), best[1] + d) for d in np.vstack([np.diag(step), -np.diag(step)])), key=lambda t: t[0])
        if new[0] > best[0]:
            best = new
        else:
            step = step / 2
    return best[1], best[0]


def find_cubes(img, cam, cc):
    """(확실한 큐브 목록, 크기는 비슷하지만 버린 덩어리의 화면 위치와 이유)"""
    size, T, K, dist = cc["size"], cam["T_old"], cam["K"], cam["dist"]
    n, labels, stats, cent = cv2.connectedComponentsWithStats(foreground(img, cc["color_diff"]))
    cubes, skipped = [], []
    for i in range(1, n):
        p0 = calib.to_plane(cent[i], T, K, dist, size / 2)[0, :2]
        (xa, xb), (ya, yb) = cc["area_x"], cc["area_y"]
        if not (xa <= p0[0] <= xb and ya <= p0[1] <= yb):
            continue
        ratio = stats[i, cv2.CC_STAT_AREA] / cv2.contourArea(outline(np.r_[p0, 0], size, cam))
        if ratio < 0.4:                                      # 얼룩, 그림자 조각
            continue
        if ratio > 1.7:
            skipped.append((cent[i], "큐브보다 큼 (붙어 있거나 다른 물건)"))
            continue
        p, score = fit((labels == i).astype(np.uint8), p0, size, cam)
        if score < cc["min_score"]:
            skipped.append((cent[i], f"큐브 모양과 다름 (겹침 {score:.2f})"))
            continue
        cubes.append(Cube(p[0], p[1], (p[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4, score, outline(p, size, cam)))
    return sorted(cubes, key=lambda c: np.hypot(c.x, c.y)), skipped


def bowl_outline(p, bc, cam):
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    ring = lambda d, z: np.c_[p[0] + d / 2 * np.cos(a), p[1] + d / 2 * np.sin(a), np.full(72, z)]
    uv = calib.project(np.vstack([ring(bc["top_diameter"], bc["height"]), ring(bc["bottom_diameter"], 0)]),
                       cam["T_old"], cam["K"], cam["dist"])
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)


def edge(lab, p, bc, cam, w):
    """그릇 윤곽선 안쪽과 바깥쪽(w px씩)의 색 차이, 윤곽을 따라 120곳."""
    o = bowl_outline(p, bc, cam)
    o = o[::-1] if cv2.contourArea(o, oriented=True) < 0 else o
    seg = np.roll(o, -1, 0) - o
    s = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    t = np.linspace(0, s[-1], 120, endpoint=False)
    i = np.searchsorted(s, t, "right") - 1
    u = seg[i] / np.linalg.norm(seg[i], axis=1)[:, None]
    q, n = o[i] + u * (t - s[i])[:, None], np.c_[u[:, 1], -u[:, 0]] * w
    get = lambda v: cv2.remap(lab, v[:, 0].astype(np.float32)[None], v[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)[0]
    return np.linalg.norm(get(q + n) - get(q - n), axis=1)


def find_bowl(img, cam, cc, bc):
    """그릇 또는 None, 가장 비슷했던 점수 (윤곽선 중 색 경계와 맞는 비율).

    그림자가 붙은 덩어리에서 대략의 위치를 잡고, 그릇 윤곽 전체가 색 경계에 놓이는 위치로 맞춤."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    small = cv2.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(np.uint8)
    table = cv2.resize(cv2.medianBlur(small, 61), lab.shape[1::-1])                      # 그릇보다 넓은 주변 색
    m = (np.sqrt((((lab - table) * (0.4, 1, 1)) ** 2).sum(2)) > cc["color_diff"]).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab, best = cv2.GaussianBlur(lab, (0, 0), 1.0), (0.0, None)
    (xa, xb), (ya, yb) = cc["area_x"], cc["area_y"]
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        u, v = c[:, 0].min(0) / 2 + c[:, 0].max(0) / 2
        p = calib.to_plane((u, v), cam["T_old"], cam["K"], cam["dist"], bc["height"] / 2)[0, :2]
        if not (xa <= p[0] <= xb and ya <= p[1] <= yb):
            continue
        if not 0.5 < cv2.contourArea(c) / cv2.contourArea(bowl_outline(p, bc, cam)) < 2.5:
            continue
        cost = lambda q, w: np.sqrt(edge(lab, q, bc, cam, w)).mean()
        g = np.arange(-0.04, 0.0401, 0.005)
        p = max((p + (i, j) for i in g for j in g), key=lambda q: cost(q, 4))
        s, step = cost(p, 2), 0.003
        while step > 2e-4:
            n, q = max(((cost(p + e, 2), p + e) for e in step * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])), key=lambda t: t[0])
            if n > s:
                s, p = n, q
            else:
                step /= 2
        score = (edge(lab, p, bc, cam, 3) > cc["color_diff"]).mean()
        if score > best[0]:
            best = (score, p)
    s, p = best
    return (Bowl(p[0], p[1], s, bowl_outline(p, bc, cam)) if s >= bc["min_score"] else None), s


def in_bowl(c, bowl, bc):
    """그릇 영역 안의 블럭인지: 화면에서 그릇 윤곽 안이거나, 계산한 위치가 테두리 + 3 cm 안 (그릇 안의 블럭은 높아서 조금 밀려 보임)."""
    if np.hypot(c.x - bowl.x, c.y - bowl.y) < bc["top_diameter"] / 2 + 0.03:
        return True
    if c.outline is None or bowl.outline is None:                  # 시뮬레이터 안의 위치를 그대로 쓸 때
        return False
    u, v = c.outline.reshape(-1, 2).mean(0)
    return cv2.pointPolygonTest(np.asarray(bowl.outline, np.float32).reshape(-1, 1, 2), (float(u), float(v)), False) >= 0


def draw(img, cubes, skipped, cam, size, bowl=None, bc=None):
    img = calib.draw(img, cam["T_old"], cam["K"], cam["dist"], {})
    for k, c in enumerate(cubes, 1):
        cv2.polylines(img, [np.round(c.outline * 16).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA, shift=4)
        u, v = calib.project([[c.x, c.y, size]], cam["T_old"], cam["K"], cam["dist"])[0]
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
        cv2.putText(img, f"{k}: {c.x * 1000:.0f}, {c.y * 1000:.0f}", (int(u) + 18, int(v)), 0, 0.5, (200, 0, 200), 1, cv2.LINE_AA)
    if bowl:
        cv2.polylines(img, [np.round(bowl.outline * 16).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA, shift=4)
        a = np.linspace(0, 2 * np.pi, 72)
        ring = np.c_[bowl.x + bc["top_diameter"] / 2 * np.cos(a), bowl.y + bc["top_diameter"] / 2 * np.sin(a), np.full(72, bc["height"])]
        uv = calib.project(np.vstack([ring, [bowl.x, bowl.y, bc["height"]]]), cam["T_old"], cam["K"], cam["dist"])
        cv2.polylines(img, [np.round(uv[:-1] * 16).astype(np.int32)], True, (255, 0, 255), 1, cv2.LINE_AA, shift=4)
        u, v = uv[-1]
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (255, 0, 255), cv2.MARKER_CROSS, 12, 1)
        cv2.putText(img, f"bowl: {bowl.x * 1000:.0f}, {bowl.y * 1000:.0f}", (int(u) + 18, int(v)), 0, 0.5, (200, 0, 200), 1, cv2.LINE_AA)
    for (u, v), _ in skipped:
        cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 10, 1)
    return img


def look(image=None, out=calib.HERE / "out"):
    """카메라(또는 이미지)에서 큐브와 그릇을 찾아 출력하고 확인 이미지를 저장. 반환: 큐브 목록, 그릇 또는 None."""
    cfg = config.load()
    cc, bc, cam = cfg["cube"], cfg["bowl"], calib.load_camera(config.CONFIG)
    if cam["T_old"] is None:
        raise calib.CalibError("카메라 보정이 없어요. ./calib.py --save를 먼저 하세요")
    if image:
        img = cv2.imread(str(image))
        if img is None:
            raise calib.CalibError(f"이미지를 읽을 수 없어요: {image}")
    else:
        img = np.mean(calib.grab(cam["cam"], 10), axis=0).round().astype(np.uint8)
    if img.shape[1::-1] != cam["size"]:
        raise calib.CalibError(f"영상 크기 {img.shape[1::-1]}가 설정 {cam['size']}와 달라요")
    cubes, skipped = find_cubes(img, cam, cc)
    bowl, near = find_bowl(img, cam, cc, bc)
    if bowl:                                                   # 그릇 안의 블럭은 높이가 달라 좌표가 틀리므로 제외
        cubes = [c for c in cubes if not in_bowl(c, bowl, bc)]
        inside = lambda p: cv2.pointPolygonTest(bowl.outline.reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) >= 0
        skipped = [s for s in skipped if not inside(s[0])]
    for k, c in enumerate(cubes, 1):
        print(f"블럭 {k}: x {c.x * 1000:.1f}, y {c.y * 1000:.1f} mm, 회전 {np.rad2deg(c.yaw):.0f}°, 겹침 {c.score:.2f}")
    for (u, v), why in skipped:
        print(f"[건너뜀] 화면 ({u:.0f}, {v:.0f}): {why}")
    if not cubes:
        print("블럭을 찾지 못했어요")
    if bowl:
        print(f"그릇: 테두리 중심 x {bowl.x * 1000:.1f}, y {bowl.y * 1000:.1f}, z {bc['height'] * 1000:.0f} mm, 윤곽 일치 {bowl.score:.2f}")
    else:
        print("그릇을 찾지 못했어요" + (f" (가장 비슷한 것의 윤곽 일치 {near:.2f})" if near else ""))
    Path(out).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(out) / "detect.png"), draw(img, cubes, skipped, cam, cc["size"], bowl, bc))
    print(f"확인 이미지: {Path(out) / 'detect.png'}")
    return cubes, bowl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    try:
        look(ap.parse_args().image)
    except (calib.CalibError, config.ConfigError) as e:
        sys.exit(f"[중단] {e}")


if __name__ == "__main__":
    main()
