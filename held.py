"""손목 카메라 영상 하나로 블럭을 집었는지 판단 (1 = 집음, 0 = 빈손). 학습: held_data.py -> held_train.py.

    h = Held("models/held_v2");  p = h.prob(img_bgr);  y = h(img_bgr)          # 확률, 0 또는 1

작은 MLP라 numpy만으로 1 ms 안에 계산함 (torch 불필요). 그리퍼를 닫고 2.5 cm 넘게 들어 올린 뒤의 화면으로 학습했으니 그때만 쓸 것."""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = (40, 30)                                                         # 입력 크기 (가로, 세로)


def shrink(img):
    """BGR 영상 -> (30, 40, 3) uint8."""
    return cv2.resize(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA), SIZE, interpolation=cv2.INTER_AREA)


class Held:
    def __init__(self, folder):
        f = HERE / folder / "held.npz"
        if not f.exists():
            raise FileNotFoundError(f"집었는지 판단하는 모델이 없어요: {f}. ./held_train.py로 학습하세요")
        with np.load(f) as z:
            self.w = [(z[f"w{i}"], z[f"b{i}"]) for i in range(int(z["layers"]))]
            self.mean, self.std = z["mean"], z["std"]

    def prob(self, img):
        x = ((shrink(img).astype(np.float32) / 255 - self.mean) / self.std).transpose(2, 0, 1).ravel()        # 학습 때와 같은 순서 (색, 세로, 가로)
        for i, (w, b) in enumerate(self.w):
            x = w @ x + b
            if i < len(self.w) - 1:
                x = np.maximum(x, 0)
        return float(1 / (1 + np.exp(-np.clip(x[0], -50, 50))))

    def __call__(self, img):
        return int(self.prob(img) >= 0.5)
