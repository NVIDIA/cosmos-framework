#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 DATASET_DIR BASE_EXPORT_DIR TUNED_EXPORT_DIR NEW_OUTPUT_DIR" >&2
    exit 2
fi
helpers=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data=$(cd -- "$1" && pwd -P)
base=$(cd -- "$2" && pwd -P)
tuned=$(cd -- "$3" && pwd -P)
out=$4
if [[ ! -s "$data/metadata.csv" || "$base" == "$tuned" || -e "$out" ]]; then
    echo "Supply the dataset with metadata.csv, two distinct checkpoint directories, and a new output directory." >&2
    exit 2
fi
for checkpoint in "$base" "$tuned"; do
    if [[ ! -s "$checkpoint/model.safetensors.index.json" && ! -s "$checkpoint/model.safetensors" ]]; then
        echo "No safetensors export found in $checkpoint" >&2
        exit 2
    fi
done
case "${BONSAI_GUARDRAILS:-on}" in
    on) guardrails=--guardrails ;;
    off) guardrails=--no-guardrails ;;
    *) echo "BONSAI_GUARDRAILS must be on or off" >&2; exit 2 ;;
esac
python=${PYTHON:-python3}
"$python" -c 'import cv2, imageio_ffmpeg, lpips, numpy, pandas, skimage, torch
from cosmos_framework.scripts.inference import InferenceArgs
if not torch.cuda.is_available(): raise RuntimeError("Native inference requires a CUDA GPU")'
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
out=$(cd -- "$out" && pwd -P)
for cohort in panel stretch; do
    "$python" "$helpers/make_specs.py" "$data" "$out/$cohort" --set "$cohort"
    "$python" "$helpers/verify.py" "$cohort" "$out/$cohort"
done
for cohort in panel stretch; do
    for model in base lora; do
        if [[ "$model" == base ]]; then checkpoint=$base; else checkpoint=$tuned; fi
        "$python" -m cosmos_framework.scripts.inference --parallelism-preset=latency "$guardrails" --seed 2026 \
            -i "$out/$cohort"/specs/*.json -o "$out/$cohort/$model" --checkpoint-path "$checkpoint"
    done
    "$python" "$helpers/verify.py" "$cohort" "$out/$cohort" --videos
    "$python" "$helpers/score.py" "$data" "$out/$cohort"
done
"$python" "$helpers/make_media.py" "$data" "$out/panel" "$out/stretch" "$out/gallery"
for cohort in panel stretch; do
    cp -- "$out/$cohort/metrics.json" "$out/gallery/metrics_$cohort.json"
done
