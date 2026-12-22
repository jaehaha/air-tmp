#!/bin/sh
"exec" "$(dirname $0)/.venv/bin/python" "$0" "$@"
__doc__ = """손목 카메라만 쓰는 grasp 모델(ACT)을 학습합니다.

    ./train.py ~/air-final-dataset --out models/grasp_wrist --steps 20000
    ./train.py ~/air-final-dataset --out models/grasp_wrist --steps 50000 --resume      이어서 더 학습

입력: 손목 영상 (320x240, 실물 카메라와 같은 방향) + 관절 5개 [rad] + 그리퍼. 출력: 앞으로 chunk 스텝 동안의 목표.
시연의 5%는 학습에 쓰지 않고 검증에만 씁니다.
실시간 그래프: 학습하는 동안 http://127.0.0.1:8766 (끝난 뒤에는 ./watch.py로 다시 볼 수 있음)
--out에 저장되는 것: last/ (마지막), best/ (검증 오차가 가장 작은 것), step_N/ (중간 모델), log.jsonl, state.pt (이어서 학습할 때 필요)"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset

import watch

CAM, HW = "observation.images.wrist", (240, 320)
IMAGENET = {"mean": torch.tensor([0.485, 0.456, 0.406])[:, None, None], "std": torch.tensor([0.229, 0.224, 0.225])[:, None, None]}


def decode(path):
    """영상 파일 하나의 모든 프레임을 작은 JPEG로 (메모리에 전부 올려 두려고)."""
    import av
    cv2.setNumThreads(1)
    out = []
    with av.open(str(path)) as f:
        f.streams.video[0].thread_type = "AUTO"
        for fr in f.decode(video=0):
            im = cv2.resize(fr.to_ndarray(format="bgr24"), HW[::-1], interpolation=cv2.INTER_AREA)
            out.append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
    return out


class Demos(Dataset):
    def __init__(self, root, chunk):
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        import pyarrow.parquet as pq
        meta = LeRobotDatasetMetadata("local/data", root=root)
        rows = pq.ParquetDataset(sorted((root / "data").rglob("*.parquet"))).read(["observation.state", "action", "episode_index", "index"]).to_pydict()
        order = np.argsort(rows["index"])
        self.state, self.action = (np.array(rows[k], np.float32)[order] for k in ("observation.state", "action"))
        self.ep, self.chunk, self.stats, self.fps = np.array(rows["episode_index"])[order], chunk, meta.stats, meta.fps
        self.end = np.searchsorted(self.ep, self.ep, side="right")
        files, spans = {}, []
        for e in range(meta.total_episodes):
            m = meta.episodes[e]
            p = root / meta.get_video_file_path(e, CAM)
            files.setdefault(p, None)
            spans.append((p, round(m[f"videos/{CAM}/from_timestamp"] * self.fps), m["length"]))
        with ProcessPoolExecutor(6) as ex:
            for p, frames in zip(files, ex.map(decode, files)):
                files[p] = frames
        self.jpg = [j for p, a, n in spans for j in files[p][a:a + n]]
        if len(self.jpg) != len(self.state):
            raise SystemExit(f"영상 프레임 수({len(self.jpg)})와 값의 수({len(self.state)})가 달라요")

    def __len__(self):
        return len(self.state)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imdecode(self.jpg[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        j = np.arange(i, i + self.chunk)
        return {CAM: torch.from_numpy(img).permute(2, 0, 1), "observation.state": torch.from_numpy(self.state[i]),
                "action": torch.from_numpy(self.action[np.minimum(j, self.end[i] - 1)]), "action_is_pad": torch.from_numpy(j >= self.end[i])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--chunk", type=int, default=60, help="한 번에 예측하는 스텝 수 (30 = 1초)")
    ap.add_argument("--n-action", type=int, default=30, help="예측 중 실제로 쓰고 다시 예측할 스텝 수")
    ap.add_argument("--kl", type=float, default=10.0)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--keep-every", type=int, default=20000, help="이 스텝마다 모델을 step_N/으로 따로 남김 (0 = 안 남김)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-watch", action="store_true", help="그래프 화면을 켜지 않음")
    a = ap.parse_args()
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    if (a.out / "state.pt").exists() != a.resume:
        raise SystemExit(f"{a.out}에 {'이어서 학습할 기록이 없어요' if a.resume else '이미 학습한 모델이 있어요. 다른 --out을 쓰거나 --resume을 붙이세요'}")
    a.out.mkdir(parents=True, exist_ok=True)
    note = lambda d: (log.write(json.dumps(d) + "\n"), log.flush())
    log = (a.out / "log.jsonl").open("a" if a.resume else "w")
    note({"steps": a.steps, "batch": a.batch, "lr": a.lr})
    if not a.no_watch:
        watch.start(a.out)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    t0, ds = time.time(), Demos(a.data.expanduser(), a.chunk)
    n = int(ds.ep.max()) + 1
    val = np.random.default_rng(0).permutation(n)[:max(1, round(n * 0.05))]
    is_val = np.isin(ds.ep, val)
    print(f"데이터 {n}개, {len(ds)}프레임 (검증 {len(val)}개), 읽는 데 {time.time() - t0:.0f}초", flush=True)

    cfg = ACTConfig(input_features={CAM: PolicyFeature(FeatureType.VISUAL, (3, *HW)), "observation.state": PolicyFeature(FeatureType.STATE, (6,))},
                    output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))}, chunk_size=a.chunk, n_action_steps=a.n_action,
                    kl_weight=a.kl, optimizer_lr=a.lr, optimizer_lr_backbone=a.lr_backbone, device="cuda", push_to_hub=False)
    net = ACTPolicy(cfg).cuda()
    stats = {k: {s: torch.as_tensor(np.asarray(ds.stats[k][s]), dtype=torch.float32) for s in ("mean", "std")} for k in ("observation.state", "action")}
    pre, post = make_pre_post_processors(cfg, dataset_stats={**stats, CAM: IMAGENET})
    norm = {k: {s: v.cuda() for s, v in d.items()} for k, d in {**stats, CAM: IMAGENET}.items()}
    opt = torch.optim.AdamW(net.get_optim_params(), lr=a.lr, weight_decay=1e-4)
    opt.param_groups[1]["lr"] = a.lr_backbone
    step, best = 0, float("inf")
    if a.resume:
        s = torch.load(a.out / "state.pt", map_location="cuda", weights_only=True)
        net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        step, best = s["step"], s["best"]
        torch.manual_seed(step)
    jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)

    def batch(b, train):
        b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
        img = b[CAM].float() / 255
        if train:
            img = torch.cat([jitter(x) for x in img.chunk(8)])
        b[CAM] = img
        for k, d in norm.items():
            b[k] = (b[k] - d["mean"]) / (d["std"] + 1e-8)
        return b

    def evaluate():
        """검증 시연에서의 평균 오차: 정규화된 값, 관절 [도], 그리퍼."""
        net.eval()
        err, cnt = torch.zeros(6, device="cuda"), 0
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for b in val_dl:
                b = batch(b, False)
                e = (net.predict_action_chunk({k: b[k] for k in (CAM, "observation.state")}).float() - b["action"]).abs()
                ok = ~b["action_is_pad"]
                err, cnt = err + e[ok].sum(0), cnt + int(ok.sum())
        net.train()
        e = err / cnt
        real = e * norm["action"]["std"]
        return float(e.mean()), float(torch.rad2deg(real[:5]).mean()), float(real[5])

    def save(name):
        d = a.out / name
        net.save_pretrained(d)
        pre.save_pretrained(d)
        post.save_pretrained(d)
        (d / "air_train.json").write_text(json.dumps({"step": step, "val": v, "data": a.data.name, "args": {k: str(x) for k, x in vars(a).items()}}, indent=1))

    kw = dict(num_workers=a.workers, pin_memory=True, persistent_workers=True)
    train_dl = DataLoader(torch.utils.data.Subset(ds, np.flatnonzero(~is_val)), a.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(torch.utils.data.Subset(ds, np.flatnonzero(is_val)[::5]), 64, **{**kw, "num_workers": 2})
    t0, s0, sums, cnt = time.time(), step, torch.zeros(2, device="cuda"), 0
    with log:
        while step < a.steps:
            for b in train_dl:
                with torch.autocast("cuda", torch.bfloat16):
                    loss, d = net(batch(b, True))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                sums += torch.stack([loss.detach(), torch.tensor(d["l1_loss"], device="cuda")])
                cnt += 1
                if not step % a.log_every or step == a.steps:
                    rate = (step - s0) / (time.time() - t0)
                    left, (total, l1) = (a.steps - step) / rate / 60, (sums / cnt).tolist()
                    sums.zero_()
                    cnt = 0
                    if not np.isfinite(total):
                        raise SystemExit(f"{step}스텝에서 손실이 발산했어요")
                    if not step % 500 or step == a.steps:
                        print(f"{step}/{a.steps}  손실 {total:.3f}  L1 {l1:.3f}  남은 시간 {left:.0f}분", flush=True)
                    note({"step": step, "loss": total, "l1": l1, "left": left, "rate": rate})
                if not step % a.val_every or step == a.steps:
                    v = evaluate()
                    print(f"  검증: 오차 {v[0]:.4f} (관절 평균 {v[1]:.2f}°, 그리퍼 {v[2]:.3f})", flush=True)
                    note({"step": step, "val": v})
                    if v[0] < best:
                        best = v[0]
                        save("best")
                    save("last")
                    if a.keep_every and not step % a.keep_every:
                        save(f"step_{step}")
                    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, a.out / "state.tmp")
                    (a.out / "state.tmp").replace(a.out / "state.pt")
                if step >= a.steps:
                    break
        note({"end": True})
    print(f"끝: {a.out} ({(time.time() - t0) / 60:.0f}분, 가장 작은 검증 오차 {best:.4f})")


if __name__ == "__main__":
    main()
