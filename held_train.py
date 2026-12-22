#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """손목 영상으로 블럭을 집었는지 (1 / 0) 판단하는 작은 MLP를 학습합니다.

    ./held_train.py ~/air-held-dataset --out models/held_v2

입력: 40x30으로 줄인 손목 영상. 출력: 집었을 확률 (0.5 이상 = 1). 실시간 그래프: http://127.0.0.1:8766
시도의 10%는 학습에 안 쓰고 검증에만 씀. 저장: held.npz (마지막 스텝, 이것을 씀), best_val.npz (검증 손실이 가장 작을 때), log.jsonl. 사용: held.py"""
import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import watch
from held import SIZE, shrink


def load(root):
    rows = list(csv.DictReader((root / "labels.csv").open()))
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(8) as ex:
        x = np.stack(list(ex.map(lambda r: shrink(cv2.imread(str(root / r["file"]))), rows)))
    return rows, torch.from_numpy(x).permute(0, 3, 1, 2), torch.tensor([float(r["held"]) for r in rows]), np.array([int(r["attempt"]) for r in rows])


def augment(x):
    """실물과의 차이를 흉내: 카메라 위치 / 배율, 밝기, 대비, 색감, 흐림, 잡음, 가려짐. x = 0..1 (BGR)."""
    n, dev = len(x), x.device
    u = lambda lo, hi, *s: torch.rand(n, *s, device=dev) * (hi - lo) + lo
    a, z = u(-0.09, 0.09), u(0.88, 1.12)
    M = torch.stack([torch.stack([z * a.cos(), -a.sin() * 0.75, u(-0.12, 0.12)], 1), torch.stack([a.sin() / 0.75, z * a.cos(), u(-0.12, 0.12)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(M, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * u(0.6, 1.3, 1, 1, 1) + m) * u(0.55, 1.2, 1, 1, 1) * u(0.88, 1.12, 3, 1, 1)
    x = x.clamp(1e-4, 1) ** u(0.7, 1.5, 1, 1, 1)
    soft = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = torch.where(u(0, 1, 1, 1, 1) < 0.3, soft, x) + torch.randn_like(x) * u(0, 0.04, 1, 1, 1)
    yy, xx = torch.meshgrid(torch.arange(SIZE[1], device=dev), torch.arange(SIZE[0], device=dev), indexing="ij")
    cy, cx, h, w = u(0, SIZE[1], 1, 1), u(0, SIZE[0], 1, 1), u(1, 4, 1, 1), u(1, 5, 1, 1)
    box = ((yy - cy).abs() < h) & ((xx - cx).abs() < w) & (u(0, 1, 1, 1) < 0.3)
    return torch.where(box[:, None], u(0, 1, 3, 1, 1), x).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--no-watch", action="store_true", help="그래프 화면을 켜지 않음")
    a = ap.parse_args()
    if (a.out / "held.npz").exists():
        raise SystemExit(f"{a.out}에 이미 학습한 모델이 있어요. 다른 --out을 쓰세요")
    a.out.mkdir(parents=True, exist_ok=True)
    log = (a.out / "log.jsonl").open("w")
    note = lambda d: (log.write(json.dumps(d) + "\n"), log.flush())
    note({"steps": a.steps, "batch": a.batch, "lr": a.lr, "kind": "held"})
    if not a.no_watch:
        watch.start(a.out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    rows, x, y, ep = load(a.data.expanduser())
    ids = np.unique(ep)
    val = np.isin(ep, np.random.default_rng(0).permutation(ids)[:max(1, len(ids) // 10)])
    xt, yt, xv, yv = x[~val].to(dev), y[~val].to(dev), x[val].to(dev), y[val].to(dev)
    print(f"학습 {len(yt)}장 (1이 {int(yt.sum())}장), 검증 {len(yv)}장 (1이 {int(yv.sum())}장), {dev}", flush=True)
    f = xt.float() / 255
    mean, std = f.mean((0, 2, 3), keepdim=True), f.std((0, 2, 3), keepdim=True)
    del f
    net = nn.Sequential(nn.Flatten(), nn.Linear(SIZE[0] * SIZE[1] * 3, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1)).to(dev)
    print(f"MLP 파라미터 {sum(p.numel() for p in net.parameters()) / 1e3:.0f}천 개", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.05)

    def save(step, v, name="held"):
        L = [m for m in net if isinstance(m, nn.Linear)]
        arr = {k: t for i, m in enumerate(L) for k, t in ((f"w{i}", m.weight), (f"b{i}", m.bias))}
        np.savez(a.out / f"{name}.npz", layers=len(L), mean=mean.cpu().numpy().reshape(1, 1, 3), std=std.cpu().numpy().reshape(1, 1, 3),
                 **{k: t.detach().cpu().numpy() for k, t in arr.items()})
        (a.out / f"{name}.json").write_text(json.dumps({"step": step, "val_loss": v[0], "val_acc": v[1], "missed": v[2], "false": v[3], "data": a.data.name}, indent=1))

    best, total, t0 = float("inf"), 0.0, time.time()
    with log:
        for step in range(1, a.steps + 1):
            i = torch.randint(len(yt), (a.batch,), device=dev)
            loss = F.binary_cross_entropy_with_logits(net((augment(xt[i].float() / 255) - mean) / std)[:, 0], yt[i] * 0.98 + 0.01)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach()
            if not step % 50:
                rate = step / (time.time() - t0)
                note({"step": step, "loss": float(total) / 50, "left": (a.steps - step) / rate / 60, "rate": rate})
                total = 0.0
            if not step % a.val_every or step == a.steps:
                net.eval()
                with torch.inference_mode():
                    o = torch.cat([net((b.float() / 255 - mean) / std)[:, 0] for b in xv.split(4096)])
                    lo, p = float(F.binary_cross_entropy_with_logits(o, yv)), o > 0
                net.train()
                # 손실, 정확도 [%], 쥔 것을 빈손으로 본 비율 [%], 빈손을 쥔 것으로 본 비율 [%]
                v = [lo, float((p == (yv > 0.5)).float().mean()) * 100, float((~p[yv > 0.5]).float().mean()) * 100, float(p[yv < 0.5].float().mean()) * 100]
                note({"step": step, "val": v})
                if lo < best:
                    best = lo
                    save(step, v, "best_val")
                if step == a.steps:
                    save(step, v)
                if not step % 2000 or step == a.steps:
                    print(f"{step}/{a.steps}  검증 손실 {lo:.4f}, 정확도 {v[1]:.2f}% (쥔 것을 놓침 {v[2]:.2f}%, 빈손을 쥠으로 {v[3]:.2f}%)", flush=True)
        note({"end": True})
    print(f"끝: {a.out} ({(time.time() - t0) / 60:.1f}분), 마지막: {json.loads((a.out / 'held.json').read_text())}")


if __name__ == "__main__":
    main()
