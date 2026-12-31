#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Shared by the five Action launchers. Planning is explicit and never stages files,
# converts checkpoints or starts workers. Unknown options must not start training.
action_prepare() {
    ACTION_SKILL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
    ACTION_INVENTORY=""
    if [[ "$#" -gt 0 ]]; then
        if [[ "$1" != --plan || "$#" -gt 2 ]]; then
            echo "Usage: bash $0 [--plan [inventory.json]]" >&2
            return 2
        fi
        ACTION_INVENTORY="${2:-$ACTION_SKILL/assets/staging.json}"
        [[ "$ACTION_INVENTORY" = /* ]] || ACTION_INVENTORY="$PWD/$ACTION_INVENTORY"
        [[ -f "$ACTION_INVENTORY" ]] || { echo "Missing inventory: $ACTION_INVENTORY" >&2; return 2; }
    fi
    FRAMEWORK_ROOT="$(cd "${COSMOS_FRAMEWORK_ROOT:-$ACTION_SKILL/../../..}" && pwd -P)"
    cd "$ACTION_SKILL/references/finetune"
    # The trainer needs the checkout root as cwd to resolve packaged model
    # configs. Anchor caller-supplied recipe paths before that directory change.
    local name
    for name in DATASET_PATH DROID_ROOT FILTER_PATH LIBERO_ROOT ROBOCASA_ROOT \
        BASE_CHECKPOINT_PATH WAN_VAE_PATH OUTPUT_ROOT; do
        if [[ -n "${!name:-}" && "${!name}" != /* ]]; then
            printf -v "$name" '%s/%s' "$PWD" "${!name}"
        fi
    done
}

action_launch() {
    local -a args=(--nproc_per_node="${NPROC_PER_NODE:-8}" --master_port="${MASTER_PORT:-50012}")
    [[ -n "${NNODES:-}" ]] && args+=(--nnodes="$NNODES")
    [[ -n "${NODE_RANK:-}" ]] && args+=(--node_rank="$NODE_RANK")
    [[ -n "${MASTER_ADDR:-}" ]] && args+=(--master_addr="$MASTER_ADDR")
    args+=(-m cosmos_framework.scripts.train --sft-toml="$TOML_FILE")
    if [[ -n "${EXTRA_TAIL_OVERRIDES:-}" ]]; then
        # Preserve the space-separated Hydra interface without shell glob expansion.
        local -a extra
        read -r -a extra <<< "${EXTRA_TAIL_OVERRIDES//$'\n'/ }"
        TAIL_OVERRIDES+=("${extra[@]}")
    fi
    if (( ${#TAIL_OVERRIDES[@]} )); then
        args+=(-- "${TAIL_OVERRIDES[@]}")
    fi
    cd "$FRAMEWORK_ROOT"
    if [[ -n "$ACTION_INVENTORY" ]]; then
        PYTHONPATH="$FRAMEWORK_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
            python -B "$ACTION_SKILL/scripts/plan.py" "$ACTION_INVENTORY" "${args[@]}"
    else
        OUTPUT_ROOT="$OUTPUT_ROOT" bash examples/_sft_launcher_common.sh --torchrun "${args[@]}"
    fi
}
