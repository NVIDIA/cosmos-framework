#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# Skill note (not in the source): added with the public skill. One command per step for one specimen
# whose mask still is bundled (the three CC0 photographs). It runs the recipe's own scripts and the
# README's inference command; README.md has the full recipe for all seven photographs.
#
#   run_bundled_example.sh prepare  <local_id> <work_dir>   CPU: photograph, mask, control video, spec
#   run_bundled_example.sh generate <local_id> <work_dir>   one GPU: one habitat clip from that spec
#
# <local_id> is 62819, 84010 or 81606. <work_dir> is created when missing; when it is empty or left out, WORK is used.
# generate reads COSMOS_FRAMEWORK_DIR (default: the checkout that contains this skill),
# SIM_TRANSFER_CHECKPOINT (default: nvidia/Cosmos3-Nano-Sim-Transfer, resolved through the Hugging Face
# cache) and COSMOS_UV_GROUP (default: cu130-train).
set -euo pipefail

usage() {
    sed -n '9,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

[[ $# -eq 2 || $# -eq 3 ]] || usage
step=$1
local_id=$2
case "$local_id" in
    62819 | 84010 | 81606) ;;
    *)
        echo "local_id must be 62819, 84010 or 81606: the photographs with a CC0 licence, whose mask stills are bundled." >&2
        exit 2
        ;;
esac
APP=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# An empty third argument is what `WORK=/some/dir run_bundled_example.sh ... "$WORK"` passes: the shell expands
# "$WORK" before it sets the variable for the command. The variable itself still arrives, so use it.
work_arg=${3:-${WORK:-}}
if [[ -z "$work_arg" ]]; then
    echo "No work directory: pass it as the third argument, or set WORK." >&2
    exit 2
fi
mkdir -p -- "$work_arg"
work=$(cd -- "$work_arg" && pwd)
sample="biotrove_${local_id}"
spec="$work/prepared/specs/${sample}_seg.json"
control="$work/prepared/controls/seg/${sample}.mp4"

if ! command -v uv >/dev/null; then
    echo "uv is not installed. Install it with: curl -LsSf https://astral.sh/uv/0.11.29/install.sh | sh" >&2
    exit 1
fi
# The preparation scripts need Python 3.12 with NumPy and OpenCV only. --no-config keeps uv from reading
# the checkout's pyproject.toml, whose uv settings another uv version refuses or cannot read.
prep_python=(uv run --no-config --no-project --python 3.12
    --with numpy==2.2.6 --with opencv-python-headless==4.13.0.92 python)

stage_mask() {
    local still="$APP/assets/${local_id}_control.jpg"
    local fixture="$APP/assets/${local_id}_control_fixture.json"
    local staged="$work/seg/${sample}.jpg"
    local other
    mkdir -p "$work/seg"
    for other in "$work/seg/${sample}".*; do
        if [[ -e "$other" && "$other" != "$staged" ]]; then
            echo "Another mask for $sample is in $work/seg: $other. Remove it or use a new work directory." >&2
            exit 1
        fi
    done
    if [[ "$(head -c 2 "$still" | od -An -tx1 | tr -d ' \n')" == "ffd8" ]]; then
        cp -- "$still" "$staged"
    elif [[ -f "$fixture" ]]; then
        echo "assets/${local_id}_control.jpg is a Git LFS pointer file here; using its text copy."
        "${prep_python[@]}" - "$fixture" "$staged" <<'PY'
import base64
import hashlib
import json
import sys
from pathlib import Path

fixture = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
data = base64.b64decode("".join(fixture["base64"]), validate=True)
if hashlib.sha256(data).hexdigest() != fixture["sha256"]:
    raise SystemExit(f"{sys.argv[1]}: the decoded bytes do not match the recorded sha256")
Path(sys.argv[2]).write_bytes(data)
PY
    else
        echo "assets/${local_id}_control.jpg is a Git LFS pointer file. From the checkout root run:" >&2
        echo "  git lfs install --local && git lfs pull --include '.agents/skills/cosmos3-sim-transfer-biotrove-habitat/assets/**'" >&2
        exit 1
    fi
    echo "mask still: $staged"
}

prepare() {
    echo "== prepare $sample in $work"
    "${prep_python[@]}" "$APP/scripts/download_reference_images.py" \
        --manifest "$APP/reference_images.json" \
        --output "$work/data" \
        --local-ids "$local_id"
    stage_mask
    "${prep_python[@]}" "$APP/scripts/prepare_static_controls.py" \
        --images "$work/data" \
        --seg-maps "$work/seg" \
        --captions "$APP/inference_prompts.jsonl" \
        --output "$work/prepared" \
        --sample-ids "$sample"
    "${prep_python[@]}" "$APP/scripts/check_clip.py" "$control" \
        --spec "$spec" \
        --report "$work/prepared/check.json"
    echo "PREPARE OK: $control and $spec"
}

generate() {
    if [[ ! -s "$spec" || ! -s "$control" ]]; then
        prepare
    fi
    # The framework checkout: COSMOS_FRAMEWORK_DIR when set, else the checkout that contains this skill,
    # else the current directory.
    local framework="" candidate
    for candidate in "${COSMOS_FRAMEWORK_DIR:-}" "$APP/../../.." "$PWD"; do
        if [[ -n "$candidate" && -f "$candidate/pyproject.toml" && -f "$candidate/cosmos_framework/scripts/inference.py" ]]; then
            framework=$(cd -- "$candidate" && pwd -P)
            break
        fi
        if [[ -n "${COSMOS_FRAMEWORK_DIR:-}" ]]; then
            break
        fi
    done
    if [[ -z "$framework" ]]; then
        echo "No Cosmos Framework checkout found (looked at: ${COSMOS_FRAMEWORK_DIR:-$APP/../../.., $PWD})." >&2
        echo "Set COSMOS_FRAMEWORK_DIR to the checkout root (the directory with pyproject.toml)." >&2
        exit 2
    fi
    # Skill note (not in the source): at framework revision 6e79f71, importing the inference entry point resolves
    # a directory seven levels above cosmos_framework/runtime/io/tokenizer/lidar_paths.py. A checkout
    # fewer than three directories below / (for example /app/repo or /workspace/cosmos-framework) then
    # stops with "IndexError: 7". Stop here with the reason; the check is silent once that line is gone.
    local levels=${framework//[^\/]/}
    if ((${#levels} < 3)) && grep -q 'parents\[7\]' "$framework/cosmos_framework/runtime/io/tokenizer/lidar_paths.py" 2>/dev/null; then
        echo "The framework checkout $framework is fewer than three directories below /." >&2
        echo "This framework revision cannot import its inference entry point from there (IndexError: 7 in" >&2
        echo "cosmos_framework/runtime/io/tokenizer/lidar_paths.py). Move or clone the checkout to a deeper" >&2
        echo "path, for example /usr/local/src/cosmos-framework, and run the same command from there." >&2
        exit 2
    fi
    local python="$framework/.venv/bin/python"
    local checkpoint="${SIM_TRANSFER_CHECKPOINT:-nvidia/Cosmos3-Nano-Sim-Transfer}"
    local group="${COSMOS_UV_GROUP:-cu130-train}"
    local out="$work/${local_id}_habitat_seg_seed42"
    echo "== generate $sample: framework $framework ($(git -C "$framework" rev-parse HEAD 2>/dev/null || echo "revision unknown")), checkpoint $checkpoint"
    cd "$framework"
    if [[ -n "${COSMOS_UV_GROUP:-}" || ! -x "$python" ]] || ! env -u LD_LIBRARY_PATH "$python" -c 'import torch, wandb, av, tyro, cosmos_framework.inference' 2>/dev/null; then
        echo "Installing the framework environment: uv 0.11.29, Python 3.13, group $group"
        uv tool run --from uv==0.11.29 uv sync --locked --python 3.13 --all-extras --group "$group"
    fi
    # The recipe unsets LD_LIBRARY_PATH; docs/setup.md warns that some hosts need the inherited value.
    # Measure: use the recipe's setting when CUDA initialises with it, else the inherited value.
    local run=(env -u LD_LIBRARY_PATH)
    local probe='import torch; torch.cuda.init(); print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)'
    if ! "${run[@]}" "$python" -c "$probe"; then
        echo "CUDA does not initialise with LD_LIBRARY_PATH unset; trying the inherited LD_LIBRARY_PATH."
        run=(env)
        if ! "${run[@]}" "$python" -c "$probe"; then
            echo "CUDA does not initialise in $framework/.venv. See docs/setup.md, section Troubleshooting." >&2
            echo "On a driver without CUDA 13 run the same command with COSMOS_UV_GROUP=cu128-train." >&2
            exit 1
        fi
    fi
    local started=$SECONDS
    echo "inference: seed 42, --no-use-torch-compile, --kv-cache-inference-size 30, --attention-sink-size 3, --no-guardrails"
    echo "(the framework's log line 'Using random seed 0' is the process seed, not the sample seed)"
    # Skill note (not in the source): the README's command for step 4 without --condition-stream-encode,
    # which this repository's inference entry point refuses, and without --debug, which only adds tensor
    # dumps next to the clip.
    "${run[@]}" COSMOS_TRAINING=0 PATH="$framework/.venv/bin:$HOME/.local/bin:$PATH" \
        "$python" -m cosmos_framework.scripts.inference \
        -i "$spec" \
        -o "$out" \
        --checkpoint-path "$checkpoint" \
        --seed 42 \
        --no-use-torch-compile \
        --kv-cache-inference-size 30 \
        --attention-sink-size 3 \
        --dp-shard-size 1 --cp-size 1 --cfgp-size 1 \
        --no-guardrails
    echo "inference wall time: $((SECONDS - started)) s (model load included)"
    "${prep_python[@]}" "$APP/scripts/check_clip.py" "$out/${sample}_seg/vision.mp4" \
        --sample-outputs "$out/${sample}_seg/sample_outputs.json" \
        --report "$out/check.json"
    echo "GENERATE OK: $out/${sample}_seg/vision.mp4"
}

case "$step" in
    prepare) prepare ;;
    generate) generate ;;
    *) usage ;;
esac
