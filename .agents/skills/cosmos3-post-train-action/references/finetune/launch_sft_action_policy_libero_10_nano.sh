#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Complete recipe: LIBERO-10 action-policy SFT on Cosmos3-Nano (HSDP 2x8).
# Run from this folder with the cosmos-framework venv active (see README):
#   bash launch_sft_action_policy_libero_10_nano.sh
# It prepares the small dependencies, checks for the staged libero_10 dataset, and trains.
# Paths are fixed under this (git-ignored) folder, alongside the recipe TOML.

# Skill note (not in the source): --plan [inventory.json] validates the launch
# without downloading assets or starting workers. The Framework root is the
# checkout containing this skill unless COSMOS_FRAMEWORK_ROOT is set.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/launcher.sh"
action_prepare "$@"
TOML_FILE="$PWD/toml/sft_config/action_policy_libero_10_nano.toml"
: "${LIBERO_ROOT:=$PWD/data/LIBERO_LeRobot_v3/libero_10}"
: "${BASE_CHECKPOINT_PATH:=$PWD/checkpoints/Cosmos3-Nano}"
: "${WAN_VAE_PATH:=$PWD/checkpoints/wan22_vae/Wan2.2_VAE.pth}"

if [[ -z "$ACTION_INVENTORY" ]]; then
    # 1. Stage the libero_10 suite (the Table-20 reproduction trains on libero_10 ALONE).
    if [[ ! -f "$LIBERO_ROOT/meta/info.json" ]]; then
        echo "Downloading nvidia/LIBERO_LeRobot_v3 (libero_10) ..."
        uvx hf@latest download --repo-type dataset nvidia/LIBERO_LeRobot_v3 \
            --include 'libero_10/**' --local-dir "$(dirname "$LIBERO_ROOT")"
    fi
    if [[ ! -f "$LIBERO_ROOT/meta/info.json" ]]; then
        cat >&2 <<EOF
    ERROR: missing libero_10 dataset at:
      $LIBERO_ROOT

    Expected a LeRobotDataset dir containing meta/info.json. Stage it with:
      uvx hf@latest download --repo-type dataset nvidia/LIBERO_LeRobot_v3 \\
          --include 'libero_10/**' --local-dir data/LIBERO_LeRobot_v3
    or export LIBERO_ROOT=/path/to/libero_10.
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
fi

export LIBERO_ROOT
export BASE_CHECKPOINT_PATH
export WAN_VAE_PATH

TAIL_OVERRIDES=()
OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs/train}"
action_launch
