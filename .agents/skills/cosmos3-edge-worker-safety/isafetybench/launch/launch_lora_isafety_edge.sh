#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# LoRA SFT of the Cosmos3-Edge reasoner on the industrial-hazard corpus.
#
# Requires VLM LoRA support in the framework checkout; see the TOML header.
#
# This calls torchrun directly (docs/training.md "Option B") rather than
# sourcing examples/_sft_launcher_common.sh, because that helper resolves paths
# relative to the framework's own examples/ directory and this recipe's TOML
# lives in the application.
#
# Required env:
#   COSMOS_FRAMEWORK_DIR   installed cosmos-framework checkout
#   VIDEOPHYSICS_ROOT      prepare.py out_root (holds videophy2_train/ + videophy2_val/)
#   EDGE_MODEL_PATH        local nvidia/Cosmos3-Edge snapshot, or the hub id
#
# Optional env:
#   NPROC_PER_NODE         GPUs (default 1)
#   OUTPUT_ROOT            run output root (default <app>/outputs/train)
#   EXTRA_TAIL_OVERRIDES   extra Hydra overrides, e.g.
#                          'model.config.policy.attn_implementation=sdpa'

set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${COSMOS_FRAMEWORK_DIR:?set COSMOS_FRAMEWORK_DIR}"
: "${VIDEOPHYSICS_ROOT:?set VIDEOPHYSICS_ROOT to the prepare.py out_root}"
: "${EDGE_MODEL_PATH:?set EDGE_MODEL_PATH to the Cosmos3-Edge snapshot}"
: "${NPROC_PER_NODE:=1}"
: "${OUTPUT_ROOT:=$APP_DIR/outputs/train}"
: "${TOML_FILE:=$APP_DIR/toml/isafety_lora_edge.toml}"

for required in "$VIDEOPHYSICS_ROOT/videophy2_train/meta.json" "$VIDEOPHYSICS_ROOT/videophy2_val/meta.json"; do
    [[ -f "$required" ]] || { echo "missing $required — run the data-prep step first" >&2; exit 1; }
done

export VIDEOPHYSICS_ROOT EDGE_MODEL_PATH
mkdir -p "$OUTPUT_ROOT"

cd "$COSMOS_FRAMEWORK_DIR"
# shellcheck disable=SC1091
source .venv/bin/activate
# See env.sh — torchcodec needs the venv's own nvidia/* libs on the loader path.
LD_LIBRARY_PATH="$(python -c 'import glob, os.path, nvidia; print(":".join(sorted(glob.glob(os.path.join(os.path.dirname(nvidia.__file__), "*", "lib")))))')"
export LD_LIBRARY_PATH

echo "framework   : $COSMOS_FRAMEWORK_DIR"
echo "recipe      : $TOML_FILE"
echo "data        : $VIDEOPHYSICS_ROOT"
echo "backbone    : $EDGE_MODEL_PATH"
echo "gpus        : $NPROC_PER_NODE"
echo "outputs     : $OUTPUT_ROOT"

# Swap in the collator that keeps Cosmos3-Edge's mRoPE aligned with the
# collator's 16-token padding. Without this every sample whose length is not a
# multiple of 16 crashes in the first attention block; see isafety/collate.py.
TAIL_OVERRIDES=(
    "dataloader_train.collator._target_=isafety.collate.EdgePaddedVLMCollator"
    "dataloader_val.collator._target_=isafety.collate.EdgePaddedVLMCollator"
)
# shellcheck disable=SC2206
[[ -n "${EXTRA_TAIL_OVERRIDES:-}" ]] && TAIL_OVERRIDES+=(${EXTRA_TAIL_OVERRIDES})

# "." puts the framework repo root on the path (how the docs invoke torchrun);
# APP_DIR makes the worker_safety package importable by the Hydra _target_ above.
IMAGINAIRE_OUTPUT_ROOT="$OUTPUT_ROOT" PYTHONPATH=".:$APP_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    torchrun --nproc_per_node="$NPROC_PER_NODE" --master_port="${MASTER_PORT:-50012}" \
    -m cosmos_framework.scripts.train \
    --sft-toml="$TOML_FILE" \
    -- "${TAIL_OVERRIDES[@]}"
