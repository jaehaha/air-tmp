#!/usr/bin/env bash
# 설치: ./setup.sh   (PC와 Jetson Orin 공용, 다시 실행해도 됨)
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1. 모델 파일 합치기"
m=models/grasp_w1
if ! (cd $m && sha256sum -c --status model.sha256 2>/dev/null); then
    cat $m/parts/model.safetensors.* > $m/model.safetensors.tmp
    mv $m/model.safetensors.tmp $m/model.safetensors
    (cd $m && sha256sum -c model.sha256)
fi

echo "== 2. uv와 Python 3.12"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x .venv/bin/python ] || uv venv -p 3.12 .venv
pip() { uv pip install -p .venv/bin/python "$@"; }

echo "== 3. 패키지"
l4t=0
if [ "$(uname -m)" != aarch64 ]; then
    UV_TORCH_BACKEND=${UV_TORCH_BACKEND:-cu128} pip -r requirements.txt
else
    [ -f /etc/nv_tegra_release ] && l4t=$(sed -nE '1s/^# R([0-9]+).*/\1/p' /etc/nv_tegra_release)
    echo "Jetson Linux R${l4t:-?}"
    if [ "${l4t:-0}" -ge 39 ]; then        # JetPack 7.2 이상 (CUDA 13.2)
        pip torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu132
    else                                   # JetPack 6 (CUDA 12.6): Python 3.12용 Orin GPU 빌드가 없어 CPU로 돌 가능성이 큼
        pip torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
    fi
    pip -r requirements-jetson.txt
    pip --no-deps lerobot==0.5.1
fi

echo "== 4. grasp 모델 (config.yaml의 policy.path)"
.venv/bin/python - <<'P' || exit 1
import sys
from pathlib import Path
from robot import config
d = Path(config.load()["policy"]["path"])
if (d / "model.safetensors").exists():
    sys.exit(print(f"{d} 있음"))
from huggingface_hub import HfApi, snapshot_download
try:                                       # 로그인한 계정의 omx-grasp-w3 같은 저장소 (비공개)
    repo = f"{HfApi().whoami()['name']}/omx-{d.name.replace('_', '-')}"
    print(f"{repo} 받는 중 (약 200 MB)")
    snapshot_download(repo, local_dir=d)
except Exception as e:
    sys.exit(f"[실패] {d} 모델을 받지 못했어요: {str(e).splitlines()[0]}\n"
             "  .venv/bin/hf auth login 으로 로그인한 뒤 ./setup.sh를 다시 실행하세요\n"
             "  또는 config.yaml의 policy.path를 models/grasp_w1 (저장소에 들어 있는 모델)로 바꾸세요")
P
m=$(.venv/bin/python -c 'from robot import config; print(config.load()["policy"]["path"])')
[ ! -f "$m/model.sha256" ] || (cd "$m" && sha256sum -c model.sha256)

echo "== 5. 확인"
.venv/bin/python - <<'P' || { echo "[실패] 위 오류를 확인하세요. README의 'Jetson 문제 해결' 참고"; exit 1; }
import time
import numpy as np
import policy
from robot import config
a = policy.Act(config.load()["policy"]["path"])
img = np.zeros((480, 640, 3), np.uint8)
t = time.time()
for _ in range(5):
    a.chunk(img, np.zeros(6))
print(f"torch {a.torch.__version__}, 모델 실행 장치: {a.dev}, 추론 1회 {(time.time() - t) / 5 * 1000:.0f} ms")
P
for g in dialout video; do
    id -nG | grep -qw $g || echo "[필요] 로봇 / 카메라 권한: sudo usermod -aG $g \$USER  (그다음 다시 로그인)"
done
echo "설치 끝. ./goto.py --sim 으로 먼저 확인하세요"
