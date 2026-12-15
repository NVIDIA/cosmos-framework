#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Forward-dynamics evaluation of one checkpoint on the SutureBot val and test splits.
#
#   bash scripts/evaluate.sh <checkpoint model dir> <output dir>
#
# <checkpoint model dir> is a DCP "model" directory: the converted released checkpoint
# (<dcp>/model) or a training checkpoint (.../checkpoints/iter_<N>/model).
#
# Splits (same samples for every checkpoint):
#   val   held-out episodes of the training tissues (5% per tissue, seed 42)
#   test  the held-out tissue(s) (family suturebot_test: SUTUREBOT_TEST_TISSUES, default 3), every episode
#
# Env: OPENH_DATA_ROOT (required; holds suturebot/tissue_<N>/), NUM_SAMPLES (default 128), SEEDS (default "20260908"),
#      VAL_STRIDE / TEST_STRIDE (window stride between evaluated samples), NPROC (default 1),
#      FULL_METRICS=1 (also SSIM and LPIPS; LPIPS needs `pip install lpips`).
#
# Each split's output directory gets a run_manifest.txt (checkpoint identity, data selection, sampling and
# metric settings). A split is skipped only if its manifest matches the requested settings and the run
# completed; existing results with another or no manifest stop the script (use a fresh output directory).

set -euo pipefail

CKPT=${1:?checkpoint model dir}
OUT=${2:?output dir}
if [[ ! -f "$CKPT/.metadata" ]]; then
    echo "ERROR: $CKPT is not a DCP model directory (no .metadata); pass <dcp>/model or .../iter_<N>/model" >&2
    exit 1
fi
CKPT="$(cd "$CKPT" && pwd -P)"
# Fingerprint: the DCP metadata (tensor layout, the same for every iteration of a run) plus each shard's
# name, size and modification time, so a checkpoint rewritten at the same path is not mistaken for the
# evaluated one. Reads no tensor data.
CKPT_ID="$(python3 -c '
import hashlib, pathlib, sys
d = pathlib.Path(sys.argv[1]); h = hashlib.sha256((d / ".metadata").read_bytes())
for f in sorted(d.glob("*.distcp")):
    st = f.stat(); h.update(f"{f.name} {st.st_size} {st.st_mtime_ns}".encode())
print(h.hexdigest())' "$CKPT")"
RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${OPENH_DATA_ROOT:?set OPENH_DATA_ROOT}"
OPENH_DATA_ROOT="$(cd "$OPENH_DATA_ROOT" && pwd)"
export OPENH_DATA_ROOT  # SUTUREBOT_NORMALIZER, if set, must be the file the checkpoint was trained with
: "${NUM_SAMPLES:=128}"
: "${SEEDS:=20260908}"
: "${VAL_STRIDE:=24}"
: "${TEST_STRIDE:=34}"
: "${NPROC:=1}"

LAUNCH=(python)
[[ "$NPROC" == 1 ]] || LAUNCH=(torchrun --nproc_per_node="$NPROC" --master_port="${MASTER_PORT:-50013}")
EXTRA=()
[[ "${FULL_METRICS:-0}" == 1 ]] && EXTRA+=(--full-metrics)

cd "$RECIPE_DIR"
export PYTHONPATH="$RECIPE_DIR${PYTHONPATH:+:$PYTHONPATH}"

manifest() {  # split, data experiment, family, dataset split, stride, seed: settings that define the results
    printf '%s\n' \
        "checkpoint=$CKPT" "checkpoint_fingerprint=$CKPT_ID" "split=$1" "dataset_experiment=$2" \
        "dataset=$3" "dataset_split=$4" "sample_stride=$5" "seed=$6" "num_samples=$NUM_SAMPLES" \
        "full_metrics=${FULL_METRICS:-0}" "num_steps=35" "guidance=6.0" "data_root=$OPENH_DATA_ROOT" \
        "train_tissues=${SUTUREBOT_TRAIN_TISSUES:-1,2,4,5,6,7,8,9,10}" "test_tissues=${SUTUREBOT_TEST_TISSUES:-3}" \
        "normalizer=${SUTUREBOT_NORMALIZER:-default}"
}

run() {  # split, data experiment, family, dataset split, stride, seed
    local out="$OUT/$1/seed_$6" want
    want="$(manifest "$@")"
    if [[ -n "$(ls -A "$out" 2>/dev/null)" ]]; then
        if [[ ! -f "$out/run_manifest.txt" ]]; then
            echo "ERROR: $out holds results without run_manifest.txt (older script or another run); use a fresh output directory" >&2
            exit 1
        fi
        if [[ "$(grep -v '^complete=' "$out/run_manifest.txt")" != "$want" ]]; then
            echo "ERROR: $out was evaluated with other settings; use a fresh output directory. Differences (< existing, > requested):" >&2
            diff <(grep -v '^complete=' "$out/run_manifest.txt") <(echo "$want") >&2 || true
            exit 1
        fi
        if grep -qx 'complete=1' "$out/run_manifest.txt" && [[ -f "$out/metrics_aggregate.json" ]]; then
            echo "$out: complete with the same settings, skipping"
            return
        fi
        echo "$out: incomplete run with the same settings, running it again"
    fi
    mkdir -p "$out"
    echo "$want" > "$out/run_manifest.txt"
    "${LAUNCH[@]}" -m cosmos3_h_embodied.scripts.eval "${EXTRA[@]}" \
        --no-guardrails --checkpoint-path "$CKPT" \
        --config-file suturebot_fd/config.py --experiment suturebot_fd \
        --dataset.dataset "$3" --dataset.dataset-experiment "$2" --dataset.dataset-split "$4" \
        --dataset.model-mode forward_dynamics --dataset.num-samples "$NUM_SAMPLES" --dataset.sample-stride "$5" \
        --seed "$6" --num-steps 35 --guidance 6.0 -o "$out"
    if [[ ! -f "$out/metrics_aggregate.json" ]]; then
        echo "ERROR: $out: the evaluation wrote no metrics_aggregate.json" >&2
        exit 1
    fi
    echo "complete=1" >> "$out/run_manifest.txt"
}

for seed in $SEEDS; do
    run val suturebot_fd suturebot val "$VAL_STRIDE" "$seed"
    run test suturebot_fd_test suturebot_test full "$TEST_STRIDE" "$seed"
done
