#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Complete recipe: Reasoner physical-plausibility SFT on VideoPhy-2, Cosmos3-Edge
# tier (Nemotron-2B-Dense-VL LM + SigLIP2 vision tower) (8x H100 or 4x GB200).
# Run from this folder with the cosmos-framework venv active (see README):
#   bash launch_sft_videophy2_edge.sh
# It materializes the dataset, pre-fetches the model snapshot, and trains — in
# order. Paths are fixed under this folder. Reasoner weights load directly from
# the public nvidia/Cosmos3-Edge snapshot via the TOML's model_name — no converter step.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# Skill note (not in the source): supports DRY_RUN=1 and a configurable rank count.
source ../../scripts/sft.sh

: "${VIDEOPHYSICS_ROOT:=$PWD/data/videophysics}"

# 1. Materialize the VideoPhy-2 dataset (skipped if present).
if [[ "$DRY_RUN" == 0 && ( ! -s "$VIDEOPHYSICS_ROOT/videophy2_train/meta.json" || ! -s "$VIDEOPHYSICS_ROOT/videophy2_val/meta.json" ) ]]; then
    python -m cosmos_framework.scripts.reasoner.prepare_videophy2_from_hf --out_root "$VIDEOPHYSICS_ROOT" --split both
fi

# 2. Pre-fetch the nvidia/Cosmos3-Edge snapshot into the HF cache (idempotent) so
#    the multi-GB first download stays out of the multi-rank torchrun job.
if [[ "$DRY_RUN" == 0 ]]; then
    EDGE_MODEL_PATH="$(python "$scripts/snapshot.py" edge)"
else
    EDGE_MODEL_PATH=nvidia/Cosmos3-Edge
fi

# 3. Train (FSDP full shard). VIDEOPHYSICS_ROOT is read from the environment.
# Skill note (not in the source): use the Edge right-padding collator
# and the pinned local snapshot. Set NPROC_PER_NODE=4 on a four-GPU node.
export VIDEOPHYSICS_ROOT
run_sft videophy2_sft_edge "model.config.policy.backbone.model_name=$EDGE_MODEL_PATH" "$@"
