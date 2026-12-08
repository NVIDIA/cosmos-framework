#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 DATASET_DIR BASE_CHECKPOINT_DIR TUNED_CHECKPOINT_DIR NEW_OUTPUT_DIR" >&2
    exit 2
fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dataset=$(cd -- "$1" && pwd)
base=$(cd -- "$2" && pwd)
tuned=$(cd -- "$3" && pwd)
out=$4
if [[ "$base" == "$tuned" || -e "$out" ]]; then
    echo "Supply distinct base and tuned checkpoints and a new output directory." >&2
    exit 2
fi
for dir in "$base" "$tuned"; do
    if [[ ! -s "$dir/model.safetensors.index.json" && ! -s "$dir/model.safetensors" ]]; then
        echo "No exported safetensors checkpoint under $dir" >&2
        exit 2
    fi
done
python=${PYTHON:-python3}
case "${BONSAI_GUARDRAILS:-on}" in
    on) guardrails=--guardrails ;;
    off) guardrails=--no-guardrails ;;
    *) echo "BONSAI_GUARDRAILS must be on or off" >&2; exit 2 ;;
esac
"$python" -c 'import cv2, lpips, skimage, torch; from cosmos_framework.scripts.inference import InferenceArgs
if not torch.cuda.is_available(): raise RuntimeError("Cosmos inference requires a CUDA GPU")'
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
out=$(cd -- "$out" && pwd)
sample=vineyard_test_021__segdepth
"$python" "$script_dir/make_specs.py" --dataset-dir "$dataset" --clip vineyard_test_021 \
    --modes segdepth --output-dir "$out"
for model in base lora; do
    if [[ "$model" == base ]]; then checkpoint=$base; else checkpoint=$tuned; fi
    "$python" -m cosmos_framework.scripts.inference --parallelism-preset=latency "$guardrails" --seed 2026 \
        -i "$out/specs/$sample.json" -o "$out/$model" --checkpoint-path "$checkpoint"
done
"$python" "$script_dir/score.py" "$dataset" "$out"
