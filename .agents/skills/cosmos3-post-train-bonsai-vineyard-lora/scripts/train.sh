#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

set -euo pipefail
mode="${1:-}"
if [[ ! "$mode" =~ ^--(dryrun|smoke|full)$ ]]; then
    echo "Usage: train.sh --dryrun | --smoke | --full [key=value ...]" >&2
    exit 2
fi
shift
if [[ "${1:-}" == -- ]]; then shift; fi

scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
framework="$(cd "${COSMOS_FRAMEWORK_DIR:-$scripts_dir/../../../..}" && pwd -P)"
[[ -f "$framework/cosmos_framework/scripts/train.py" ]] || { echo "Set COSMOS_FRAMEWORK_DIR to the Framework checkout." >&2; exit 2; }
cd "$framework"
python="${COSMOS_PYTHON:-$framework/.venv/bin/python}"
[[ -x "$python" ]] || { echo "Set COSMOS_PYTHON to the training environment's absolute Python executable." >&2; exit 2; }
export PYTHONPATH="$scripts_dir:$framework${PYTHONPATH:+:$PYTHONPATH}"
export DATASET_PATH="${DATASET_PATH:-examples/data/bonsai-vineyard-sample}"
export BASE_CHECKPOINT_PATH="${BASE_CHECKPOINT_PATH:-examples/checkpoints/Cosmos3-Nano}"
export WAN_VAE_PATH="${WAN_VAE_PATH:-examples/checkpoints/wan22_vae/Wan2.2_VAE.pth}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/bonsai-${mode#--}}"
for var in DATASET_PATH BASE_CHECKPOINT_PATH WAN_VAE_PATH OUTPUT_ROOT; do
    [[ "${!var}" == /* ]] || printf -v "$var" '%s/%s' "$framework" "${!var}"
done
export IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-$OUTPUT_ROOT}"

worker=("$scripts_dir/bonsai_experiment.py" --sft-toml "$scripts_dir/../configs/vineyard.toml")
# Preserve the partner's space-separated override interface. Pass individual
# key=value arguments when a value contains spaces. Never evaluate shell code.
if [[ -n "${EXTRA_TAIL_OVERRIDES:-}" ]]; then
    read -r -a extra <<< "$EXTRA_TAIL_OVERRIDES"
    set -- "${extra[@]}" "$@"
fi
if [[ "$mode" == --smoke ]]; then set -- trainer.max_iter=10 checkpoint.save_iter=10 "$@"; fi
export BONSAI_VALIDATION_SEED="${BONSAI_VALIDATION_SEED:-2026}"
forward=()
for item in "$@"; do
    case "$item" in
        trainer.validation_seed=*) BONSAI_VALIDATION_SEED="${item#*=}" ;;
        *) forward+=("$item") ;;
    esac
done
if [[ "$BONSAI_VALIDATION_SEED" != null && ! "$BONSAI_VALIDATION_SEED" =~ ^[0-9]+$ ]]; then
    echo "trainer.validation_seed must be a nonnegative integer or null." >&2; exit 2
fi
if [[ "$mode" == --dryrun ]]; then worker+=(--dryrun); fi
if [[ -n "${forward[0]:-}" ]]; then worker+=(-- "${forward[@]}"); fi
if [[ "$mode" == --dryrun ]]; then
    echo "Vineyard validation seed: $BONSAI_VALIDATION_SEED"
    exec "$python" "${worker[@]}"
fi

for manifest in vision seg depth val_vision val_seg val_depth; do
    [[ -s "$DATASET_PATH/$manifest.jsonl" ]] || { echo "Missing $DATASET_PATH/$manifest.jsonl" >&2; exit 2; }
done
[[ -s "$BASE_CHECKPOINT_PATH/model/.metadata" ]] || { echo "Missing base DCP model/.metadata under $BASE_CHECKPOINT_PATH." >&2; exit 2; }
[[ -s "$WAN_VAE_PATH" ]] || { echo "Missing Wan VAE file: $WAN_VAE_PATH" >&2; exit 2; }
nproc="${NPROC_PER_NODE:-8}"
nodes="${NNODES:-1}"
"$python" - "$nproc" "$nodes" <<'PY'
import os
import sys
import torch

local, nodes = map(int, sys.argv[1:])
if local < 1 or nodes < 1 or local > torch.cuda.device_count() or local * nodes < 3:
    raise SystemExit("Request visible GPUs on each node and at least three ranks for the three input streams.")
shm = os.statvfs("/dev/shm")
if shm.f_bavail * shm.f_frsize < 200_000_000_000:
    print("WARNING: the eight-rank partner run used at least 200 GB of available /dev/shm.", file=sys.stderr)
PY
if [[ "$nodes" != 1 && ( -z "${NODE_RANK:-}" || -z "${MASTER_ADDR:-}" ) ]]; then
    echo "A multi-node torchrun needs NODE_RANK and MASTER_ADDR on each node." >&2; exit 2
fi
rendezvous=(--nnodes="$nodes" --node_rank="${NODE_RANK:-0}" --master_addr="${MASTER_ADDR:-127.0.0.1}" --master_port="${MASTER_PORT:-50012}")
log_stem="vineyard_${mode#--}_sft"
if [[ "$nodes" != 1 ]]; then log_stem+="_node${NODE_RANK}"; fi
log="$OUTPUT_ROOT/logs/${LOG_FILENAME:-$log_stem.log}"
mkdir -p "$(dirname "$log")"
{
    printf 'Vineyard validation seed: %s\n' "$BONSAI_VALIDATION_SEED"
    printf 'torchrun options and recipe:'
    printf ' %q' "${rendezvous[@]}" --nproc_per_node="$nproc" "${worker[@]}"
    printf '\n'
    "$python" -m torch.distributed.run "${rendezvous[@]}" --nproc_per_node="$nproc" "${worker[@]}"
} 2>&1 | tee "$log"
