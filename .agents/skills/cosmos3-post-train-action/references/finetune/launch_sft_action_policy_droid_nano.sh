#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Complete recipe: DROID action-policy SFT on Cosmos3-Nano.
# The TOML pins the GB200 reference shape (HSDP 32x8 = 256 ranks, global batch
# 8192); on fewer GPUs override data_parallel_replicate_degree / grad_accum_iter
# (see README). Set NNODES / NODE_RANK / MASTER_ADDR for multi-node.
# Run from this folder with the cosmos-framework venv active (see README):
#   bash launch_sft_action_policy_droid_nano.sh
# It prepares the small dependencies, checks for the staged DROID dataset, and trains.
# For URI-keyed filters, set DROID_FILTER_SOURCE_PREFIX to the prefix before the complete episode ID.
# Paths are fixed under this (git-ignored) folder, alongside the recipe TOML.

# Skill note (not in the source): --plan [inventory.json] validates the launch
# without downloading assets or starting workers. The Framework root is the
# checkout containing this skill unless COSMOS_FRAMEWORK_ROOT is set.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/launcher.sh"
action_prepare "$@"
TOML_FILE="$PWD/toml/sft_config/action_policy_droid_nano.toml"
: "${DATASET_PATH:=${DROID_ROOT:-$PWD/data/droid_plus_lerobot_640x360_20260412}}"
if [[ -n "${DROID_ROOT:-}" && "${DROID_ROOT%/}" != "${DATASET_PATH%/}" ]]; then
    echo "DROID_ROOT and DATASET_PATH must point to the same dataset parent." >&2
    exit 1
fi
: "${BASE_CHECKPOINT_PATH:=$PWD/checkpoints/Cosmos3-Nano}"
: "${WAN_VAE_PATH:=$PWD/checkpoints/wan22_vae/Wan2.2_VAE.pth}"
: "${FILTER_PATH:=$PWD/data/droid_filters/keep_ranges_1_0_1.json}"

if [[ -z "$ACTION_INVENTORY" ]]; then
    # 1. The full DROID dataset is large, so require users to stage it explicitly.
    if [[ ! -f "$DATASET_PATH/success/meta/info.json" ]]; then
        cat >&2 <<EOF
    ERROR: missing DROID dataset at:
      $DATASET_PATH

    Expected the dataset parent containing success/meta/info.json.
    Stage nvidia/Cosmos3-DROID in a directory named droid_plus_lerobot_640x360_20260412,
    or set DATASET_PATH and DROID_ROOT to your existing dataset parent (not its success/ subdirectory).
    For example:
      uvx hf@latest download --repo-type dataset nvidia/Cosmos3-DROID --local-dir data/droid_plus_lerobot_640x360_20260412
EOF
        exit 1
    fi

    # 2. Download the Wan2.2 VAE (skipped if present).
    if [[ ! -f "$WAN_VAE_PATH" ]]; then
        uvx hf@latest download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$(dirname "$WAN_VAE_PATH")"
    fi

    # 3. Convert the base checkpoint to DCP (skipped if present).
    if [[ ! -d "$BASE_CHECKPOINT_PATH" ]]; then
        python -m cosmos_framework.scripts.convert_model_to_dcp -o "$BASE_CHECKPOINT_PATH" --checkpoint-path Cosmos3-Nano
    fi

    # 4. Download the keep-ranges filter used by the released reproduction recipe (skipped if present).
    if [[ ! -f "$FILTER_PATH" ]]; then
        mkdir -p "$(dirname "$FILTER_PATH")"
        uvx hf@latest download KarlP/droid keep_ranges_1_0_1.json --local-dir "$(dirname "$FILTER_PATH")"
    fi
fi

export DROID_ROOT="${DROID_ROOT:-$DATASET_PATH}"
export BASE_CHECKPOINT_PATH
export WAN_VAE_PATH

TAIL_OVERRIDES=(
    "dataloader_train.dataloader.datasets.droid.dataset.use_filter_dict=True"
    "dataloader_train.dataloader.datasets.droid.dataset.filter_dict_path=$FILTER_PATH"
)
if [[ -n "${DROID_FILTER_SOURCE_PREFIX:-}" ]]; then
    TAIL_OVERRIDES+=("dataloader_train.dataloader.datasets.droid.dataset.filter_dict_source_prefix=$DROID_FILTER_SOURCE_PREFIX")
fi
export FILTER_PATH
OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs/train}"
action_launch
