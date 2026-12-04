#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

set -euo pipefail
mode="${1:-}"
if [[ $# -ne 1 || ! "$mode" =~ ^--(dryrun|smoke|full)$ ]]; then
    echo "Usage: train.sh --dryrun | --smoke | --full" >&2
    exit 2
fi

scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
framework="$(cd "${COSMOS_FRAMEWORK_DIR:-$scripts_dir/../../../..}" && pwd -P)"
[[ -f "$framework/cosmos_framework/scripts/train.py" ]] || { echo "Set COSMOS_FRAMEWORK_DIR to the Framework checkout." >&2; exit 2; }
cd "$framework"
python="${COSMOS_PYTHON:-$framework/.venv/bin/python}"
[[ -x "$python" ]] || { echo "Set COSMOS_PYTHON to the training environment's absolute Python executable." >&2; exit 2; }
export PYTHONPATH="$scripts_dir:$framework${PYTHONPATH:+:$PYTHONPATH}"
export DATASET_PATH="${DATASET_PATH:-$framework/examples/data/bonsai-vineyard-sample}"
export BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-$framework/examples/checkpoints/Cosmos3-Nano}"
export WAN_VAE_PATH="${WAN_VAE_PATH:-$framework/examples/checkpoints/wan22_vae/Wan2.2_VAE.pth}"
export IMAGINAIRE_OUTPUT_ROOT="${OUTPUT_ROOT:-$framework/outputs/bonsai-${mode#--}}"

worker=("$scripts_dir/bonsai_experiment.py" --sft-toml "$scripts_dir/../configs/vineyard.toml")
if [[ "$mode" == --dryrun ]]; then
    exec "$python" "${worker[@]}" --dryrun
fi
for manifest in vision seg depth val_vision val_seg val_depth; do
    [[ -s "$DATASET_PATH/$manifest.jsonl" ]] || { echo "Missing $DATASET_PATH/$manifest.jsonl" >&2; exit 2; }
done
[[ -s "$BASE_CHECKPOINT_PATH/model/.metadata" ]] || { echo "Missing base DCP model/.metadata under $BASE_CHECKPOINT_PATH." >&2; exit 2; }
[[ -s "$WAN_VAE_PATH" ]] || { echo "Missing Wan VAE file: $WAN_VAE_PATH" >&2; exit 2; }
"$python" - <<'PY'
import os
import torch

if torch.cuda.device_count() != 8:
    raise SystemExit("Expose exactly eight GPUs for the recipe's 3:3:2 rank split.")
shm = os.statvfs("/dev/shm")
if shm.f_bavail * shm.f_frsize < 200_000_000_000:
    raise SystemExit("Allocate at least 200 GB of available /dev/shm to the training container.")
PY

if [[ "$mode" == --smoke ]]; then
    worker+=(-- trainer.max_iter=10 checkpoint.save_iter=10)
fi
exec "$python" -m torch.distributed.run --standalone --nproc-per-node=8 "${worker[@]}"
