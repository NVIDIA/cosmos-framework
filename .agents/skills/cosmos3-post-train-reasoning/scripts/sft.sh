#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Skill note (not in the source): shared environment and launch mechanics for the four recipes.

source ../../scripts/environment.sh
: "${NPROC_PER_NODE:=8}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs/train}"
: "${DRY_RUN:=0}"
if [[ "$DRY_RUN" != 0 && "$DRY_RUN" != 1 ]]; then
    echo "Use DRY_RUN=1 to resolve only, or DRY_RUN=0 for training." >&2
    exit 2
fi
if [[ "$DRY_RUN" == 0 ]]; then
    python - "$NPROC_PER_NODE" <<'PY'
import sys, torch
ranks = int(sys.argv[1])
if ranks < 1 or ranks > torch.cuda.device_count():
    raise SystemExit(f"Need {ranks} visible CUDA GPUs, found {torch.cuda.device_count()}.")
PY
fi

run_sft() {
    local toml="$PWD/toml/sft_config/$1.toml"
    shift
    local -a mode=() overrides=()
    local ranks="$NPROC_PER_NODE"
    if [[ "$DRY_RUN" == 1 ]]; then
        ranks=1
        mode+=(--dryrun)
    elif [[ "$toml" != */videophy2_sft_edge.toml ]]; then
        # A failed conversion can leave the target directory behind. Check
        # every shard in the Hugging Face index before starting workers.
        python - "$REASONER_CHECKPOINT" <<'PYTHON'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
index = root / "model.safetensors.index.json"
shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
files = [root / name for name in ("config.json", "tokenizer.json", *shards)]
if not shards or not all(path.is_file() and path.stat().st_size for path in files):
    raise SystemExit(f"Incomplete converted checkpoint at {root}. Inspect or move it aside before retrying.")
PYTHON
    fi
    if [[ "$toml" == */llava_ov.toml || "$toml" == */videophy2_sft_nano.toml ]]; then
        overrides+=("model.config.parallelism.data_parallel_shard_degree=$NPROC_PER_NODE")
    fi
    if [[ "$toml" == */videophy2_sft_edge.toml ]]; then
        case "${EDGE_COLLATOR:-right-pad}" in
            right-pad)
                overrides+=(dataloader_train.collator._target_=reasoner_collate.EdgeCollator
                            dataloader_val.collator._target_=reasoner_collate.EdgeCollator)
                ;;
            stock) ;;
            *) echo "Choose EDGE_COLLATOR=right-pad or stock." >&2; exit 2 ;;
        esac
    fi
    cd "$framework"
    bash examples/_sft_launcher_common.sh --torchrun --standalone --nproc_per_node="$ranks" \
        -m cosmos_framework.scripts.train --sft-toml="$toml" "${mode[@]}" \
        -- "${overrides[@]}" "$@"
}
