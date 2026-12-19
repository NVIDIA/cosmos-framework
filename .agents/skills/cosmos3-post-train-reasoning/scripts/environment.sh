#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Source in a fresh shell from a recipe or the short check.
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
framework="$(cd "$scripts/../../../.." && pwd -P)"
if [[ ! -x "$framework/.venv/bin/python" || ! -f "$framework/examples/_sft_launcher_common.sh" ]]; then
    echo "Use the Framework checkout containing this skill and run examples/prepare_skill_training.sh first." >&2
    exit 2
fi
export PATH="$framework/.venv/bin:$PATH"
export PYTHONPATH="$scripts:$framework"
# TorchCodec loads NPP dynamically. Prefer the wheels for this CUDA group,
# retaining any system compatibility paths needed by the driver.
libs="$(python -c 'import glob,sys; print(":".join(sorted(glob.glob(sys.prefix+"/lib/python*/site-packages/nvidia/*/lib"))))')"
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-180}"
export PYTHONDONTWRITEBYTECODE=1
