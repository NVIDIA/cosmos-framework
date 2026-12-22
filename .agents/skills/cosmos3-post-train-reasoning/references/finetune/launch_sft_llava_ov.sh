#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Complete recipe: Reasoner alignment SFT on LLaVA-OneVision (8x H100).
# Run from this folder with the cosmos-framework venv active (see README):
#   bash launch_sft_llava_ov.sh
# The dataset streams from HuggingFace, so there's nothing to download first. It
# builds the Cosmos3-Nano Reasoner checkpoint, then trains — in order. Paths
# are fixed under this folder.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# Skill note (not in the source): supports DRY_RUN=1 and a configurable rank count.
source ../../scripts/sft.sh

REASONER_CHECKPOINT="$PWD/checkpoints/Cosmos3-Nano-Reasoner"

# 1. Build the Cosmos3-Nano Reasoner checkpoint (skipped if present).
if [[ "$DRY_RUN" == 0 && ! -d "$REASONER_CHECKPOINT" ]]; then
    python -m cosmos_framework.scripts.convert_model_to_vlm_safetensors --checkpoint-path Cosmos3-Nano -o "$REASONER_CHECKPOINT"
fi

# 2. Train (8-GPU FSDP). The checkpoint is supplied as a config override
#    after `--`.
# On a 4-GPU node (e.g. GB200x4), set NPROC_PER_NODE=4.
run_sft llava_ov "model.config.policy.backbone.safetensors_path=$REASONER_CHECKPOINT" "$@"
