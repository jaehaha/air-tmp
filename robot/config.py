"""config.yaml 읽기."""
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(__file__).resolve().parent / "model"
CONFIG = ROOT / "config.yaml"


class ConfigError(Exception):
    pass


def load(path=CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    r, m = cfg["robot"], cfg["motion"]
    for k in ("sign", "offset", "joint_min", "joint_max", "home"):
        r[k] = np.asarray(r[k], float)
        if r[k].shape != (5,) or not np.isfinite(r[k]).all():
            raise ConfigError(f"robot.{k}: 숫자 5개여야 해요")
    if not np.all(np.abs(r["sign"]) == 1):
        raise ConfigError("robot.sign은 1 또는 -1만 가능해요")
    if np.any(r["joint_min"] >= r["joint_max"]):
        raise ConfigError("robot.joint_min은 joint_max보다 작아야 해요")
    if r["gripper_open_pct"] == r["gripper_closed_pct"]:
        raise ConfigError("robot.gripper_open_pct와 gripper_closed_pct가 같아요")
    for k in ("hz", "joint_speed", "home_speed", "block_speed", "bowl_speed", "line_speed", "max_joint_vel", "max_gripper_rate", "grip_open_rate", "track_err"):
        if not m[k] > 0:
            raise ConfigError(f"motion.{k}는 0보다 커야 해요")
    return cfg
