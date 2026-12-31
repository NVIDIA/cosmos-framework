#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Prepare the current checkout's locked training environment. Do not change a caller's active venv.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH"
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    if [[ "$(id -u)" != 0 ]] || ! command -v apt-get >/dev/null; then
        echo 'Install FFmpeg, its shared libraries and ffprobe, then run setup again.' >&2
        exit 2
    fi
    apt-get -o Acquire::Retries=3 update -q
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y --no-install-recommends ffmpeg
fi
if [[ ! -x .venv/bin/python ]]; then
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1s/\..*//p')"
    if (( driver >= 580 )); then
        group=cu130-train
    elif (( driver >= 570 )); then
        group=cu128-train
    else
        echo 'Check the driver requirements in docs/setup.md before installing.' >&2
        exit 2
    fi
    command -v uvx >/dev/null || curl -LsSf https://astral.sh/uv/0.11.29/install.sh | sh
    # Explicitly target this checkout even when a parent shell set UV_PROJECT_ENVIRONMENT.
    UV_PROJECT_ENVIRONMENT="$PWD/.venv" UV_HTTP_TIMEOUT=180 uvx --from uv==0.11.29 uv sync \
        --locked --python 3.13 --extra train --group "$group"
fi
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-180}"
libs="$(.venv/bin/python -c 'import glob,sys; print(":".join(sorted(glob.glob(sys.prefix+"/lib/python*/site-packages/nvidia/*/lib"))))')"
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if (( $# )); then
    exec "$@"
fi
.venv/bin/python - <<'PY'
import sys
import torch
import torchcodec.decoders
import cosmos_framework.scripts.train
from pathlib import Path
if Path(cosmos_framework.__file__).resolve().parents[1] != Path.cwd().resolve():
    sys.exit("Wrong Framework checkout. Use the training environment in this checkout.")
if not torch.cuda.is_available():
    sys.exit("No visible CUDA device. Check GPU assignment and driver compatibility.")
torch.cuda.init()
print(f"Training environment ready: PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.device_count()} GPU(s)")
PY
