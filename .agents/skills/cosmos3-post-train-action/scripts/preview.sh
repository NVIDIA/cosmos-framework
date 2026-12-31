#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Render rank zero of the cookbook's reference topology. No workers are started.
set -euo pipefail
skill="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ "$#" -eq 1 ]] || { echo 'Choose one Action recipe.' >&2; exit 2; }
# Isolate the example from credentials, private paths and overrides for a real job.
unset DATASET_PATH DROID_ROOT FILTER_PATH LIBERO_ROOT ROBOCASA_ROOT WAN_VAE_PATH \
    BASE_CHECKPOINT_PATH TOML_FILE DROID_FILTER_SOURCE_PREFIX COSMOS_FRAMEWORK_ROOT
export EXTRA_TAIL_OVERRIDES=job.wandb_mode=disabled
export NODE_RANK=0 MASTER_ADDR=leader.example.org MASTER_PORT=50012 TASK_SET=target_atomic
case "$1" in
    droid)
        recipe=policy_droid_nano
        export DROID_FILTER_SOURCE_PREFIX=https://example.org/recordings NNODES=64 NPROC_PER_NODE=4 ;;
    libero-10)  recipe=policy_libero_10_nano;  export NNODES=2 NPROC_PER_NODE=8 ;;
    libero-all) recipe=policy_libero_all_nano; export NNODES=2 NPROC_PER_NODE=8 ;;
    robocasa)   recipe=policy_robocasa_nano;   export NNODES=4 NPROC_PER_NODE=4 ;;
    droid-fd)   recipe=fd_droid_posttrain;     export NNODES=1 NPROC_PER_NODE=8 ;;
    *) echo 'Expected droid, libero-10, libero-all, robocasa or droid-fd.' >&2; exit 2 ;;
esac

# Reuse a compatible Python without installing or changing its packages. Only the
# lightweight TOML schema needs Pydantic. Never sync the GPU environment here.
cmd=(bash "$skill/references/finetune/launch_sft_action_${recipe}.sh" --plan)
if command -v python >/dev/null && python -B -c 'import sys, pydantic; sys.exit(not (sys.version_info >= (3,11) and pydantic.__version__.startswith("2.")))' 2>/dev/null; then
    exec "${cmd[@]}"
fi
command -v uv >/dev/null || { echo 'Use Python >=3.11 with Pydantic 2, or install uv.' >&2; exit 2; }
exec uv --no-config run --no-project --isolated --python 3.13 --with pydantic==2.12.5 -- "${cmd[@]}"
