#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# Skill addition (not in the source recipe): the recipe's documented path on a small subset, one
# step per command. Run it from the cosmos-framework repository root:
#
#   bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh <step>
#
# Steps, in order:
#   setup      ffmpeg, the framework environment (pinned uv 0.11.29), an import check        no GPU
#   download   33 iSafetyBench clips from 12 source videos, pinned revision (about 32 MB)    no GPU
#   prepare    profile, grouped split, silent 480p transcode, SFT conversations, the
#              balanced train manifest and its restore                                       no GPU
#   lora       Cosmos3-Edge download (9.2 GB, once), then 4 LoRA iterations with HF export   GPU
#   score      the export on the subset's 4 test clips, pinned 2 FPS sampling                GPU
#
# Each step sets its own paths, so each one runs in a fresh shell. Results are written under
# isafetybench/work/subset (ISAFETY_SUBSET_WORK); the reasoner snapshot goes to isafetybench/checkpoints
# (EDGE_MODEL_PATH) and the Hugging Face cache to isafetybench/.hf_cache unless HF_HOME is set.
# isafetybench/.gitignore keeps all three out of git.
# The scores of a 4-iteration run mean nothing; the full recipe is README.md.
set -euo pipefail

STEP=${1:-}
SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP="$SKILL_DIR/isafetybench"
export PATH="$HOME/.local/bin:$PATH"

# The framework checkout: COSMOS_FRAMEWORK_DIR, else the current directory, else the checkout that holds this skill.
if [ -z "${COSMOS_FRAMEWORK_DIR:-}" ]; then
  for candidate in "$PWD" "$(cd "$SKILL_DIR/../../.." 2>/dev/null && pwd)"; do
    if [ -n "$candidate" ] && [ -f "$candidate/pyproject.toml" ] && [ -d "$candidate/cosmos_framework" ]; then
      COSMOS_FRAMEWORK_DIR="$candidate"
      break
    fi
  done
fi
if [ -z "${COSMOS_FRAMEWORK_DIR:-}" ]; then
  echo "run_subset.sh: run it from the cosmos-framework repository root, or set COSMOS_FRAMEWORK_DIR" >&2
  exit 1
fi
export COSMOS_FRAMEWORK_DIR

WORK="${ISAFETY_SUBSET_WORK:-$APP/work/subset}"
export ISAFETY_ROOT="$WORK/datasets/isafety-bench"
export VIDEOPHYSICS_ROOT="$WORK/data/isafety_sft"
export OUTPUT_ROOT="$WORK/outputs/train"
export EDGE_MODEL_PATH="${EDGE_MODEL_PATH:-$APP/checkpoints/Cosmos3-Edge}"
JOB=isafety_lora_edge_subset
ITERATIONS=4
EXPORT="$OUTPUT_ROOT/cosmos3/isafety/$JOB/hf_exports/iter_$(printf '%09d' "$ITERATIONS")"
METRICS="$WORK/results/metrics_lora.json"
UV="uvx --from uv==0.11.29 uv"   # the checkout pins uv 0.11.29; uvx runs it from any installed uv

activate() {
  if [ ! -x "$COSMOS_FRAMEWORK_DIR/.venv/bin/python" ]; then
    echo "run_subset.sh: no environment in $COSMOS_FRAMEWORK_DIR/.venv; run the setup step first" >&2
    exit 1
  fi
  cd "$APP"
  # shellcheck disable=SC1091
  source env.sh >/dev/null
}

# Keep the release URL and the digest of its installer in sync.
ensure_uvx() (
  command -v uvx >/dev/null && exit 0
  local tmp
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  curl -fsSL --proto '=https' --proto-redir '=https' \
    https://github.com/astral-sh/uv/releases/download/0.11.29/uv-installer.sh -o "$tmp/uv-installer.sh"
  (
    cd "$tmp"
    echo '504a79fd2ed0dcd47e7f04f0792cfd0871f62e24a7fe40fa8ae0f563a369f2bd  uv-installer.sh' | sha256sum --check -
  )
  sh "$tmp/uv-installer.sh"
)

setup() {
  if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
    if [ "$(id -u)" = 0 ]; then
      apt-get update -q
      DEBIAN_FRONTEND=noninteractive apt-get install -y -q --no-install-recommends ffmpeg
    else
      echo "ffmpeg and ffprobe are missing: sudo apt-get install -y ffmpeg, then run this step again" >&2
      exit 1
    fi
  fi
  ensure_uvx
  # README: driver r580 or newer uses cu130-train, driver r575 uses cu128-train. No GPU: cu130-train.
  local group="${COSMOS_UV_GROUP:-}" driver=""
  if [ -z "$group" ]; then
    group=cu130-train
    if command -v nvidia-smi >/dev/null; then
      driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | sed -n 1p | cut -d. -f1) || driver=""
      if [ -n "$driver" ] && [ "$driver" -lt 580 ]; then group=cu128-train; fi
    fi
  fi
  echo "$($UV --version): uv sync --all-extras --group=$group in $COSMOS_FRAMEWORK_DIR (driver ${driver:-not read: no GPU or no nvidia-smi})"
  (cd "$COSMOS_FRAMEWORK_DIR" && $UV sync --all-extras --group="$group")
  activate
  python -c "import sys, huggingface_hub, torch, isafety.prepare; print('environment ready: python', sys.version.split()[0], 'torch', torch.__version__, 'huggingface_hub', huggingface_hub.__version__)"
  ffmpeg -version | sed -n 1p
}

download() {
  activate
  python "$SKILL_DIR/scripts/subset.py" download --root "$ISAFETY_ROOT"
}

prepare() {
  activate
  python "$SKILL_DIR/scripts/subset.py" prepare --root "$ISAFETY_ROOT" --out "$VIDEOPHYSICS_ROOT"
}

lora() {
  activate
  # Fail in seconds, before the 9.2 GB download, when the GPU or the video decoder is not usable.
  python -c "import torch, torchcodec.decoders; assert torch.cuda.is_available(), 'no CUDA GPU visible'; free, total = torch.cuda.mem_get_info(); print('GPU', torch.cuda.get_device_name(), 'free MiB', free // 2**20, 'of', total // 2**20)"
  [ -f "$VIDEOPHYSICS_ROOT/videophy2_train/meta.json" ] || { echo "run the prepare step first" >&2; exit 1; }
  python - << 'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="nvidia/Cosmos3-Edge",
    revision="344d602b128d1bbdacb43b08d0a3626f46343e29",
    local_dir=os.environ["EDGE_MODEL_PATH"],
)
print("reasoner snapshot ready:", os.environ["EDGE_MODEL_PATH"])
PY
  python -c "from isafety import prepare; import os; from pathlib import Path; prepare.restore_unbalanced(Path(os.environ['VIDEOPHYSICS_ROOT'])/'videophy2_train')"
  # A second run starts again from the base weights: keep the earlier run directory under another name.
  local run_dir="$OUTPUT_ROOT/cosmos3/isafety/$JOB"
  if [ -d "$run_dir" ]; then mv "$run_dir" "$run_dir.$(date +%Y%m%d-%H%M%S)"; fi
  mkdir -p "$WORK/logs"
  # The README's LoRA launch, shortened by overrides. sdpa only where flash-attn does not import (README step 5).
  local overrides="job.name=$JOB trainer.max_iter=$ITERATIONS trainer.validation_iter=2 trainer.max_val_iter=2 trainer.logging_iter=1 checkpoint.save_iter=$ITERATIONS checkpoint.hf_export.enabled=true"
  python -c "import flash_attn" 2>/dev/null || overrides="$overrides model.config.policy.attn_implementation=sdpa"
  NPROC_PER_NODE=1 EXTRA_TAIL_OVERRIDES="$overrides" bash "$APP/launch/launch_lora_isafety_edge.sh" 2>&1 | tee "$WORK/logs/lora.log"
  if ! grep -m1 "LoRA injection successful" "$WORK/logs/lora.log"; then
    echo "no 'LoRA injection successful' line in $WORK/logs/lora.log: this was not a LoRA run; check that lora_enabled reached the model" >&2
    exit 1
  fi
  if [ ! -f "$EXPORT/config.json" ] || ! ls "$EXPORT"/*.safetensors >/dev/null 2>&1; then
    echo "no finished export in $EXPORT" >&2
    exit 1
  fi
  echo "export ready: $EXPORT"
  echo "training log: $WORK/logs/lora.log"
}

score() {
  activate
  python "$SKILL_DIR/scripts/subset.py" score --root "$ISAFETY_ROOT" --out "$VIDEOPHYSICS_ROOT" \
    --export "$EXPORT" --metrics "$METRICS"
}

case "$STEP" in
  ensure_uvx | setup | download | prepare | lora | score) "$STEP" ;;
  *)
    echo "usage: bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh ensure_uvx|setup|download|prepare|lora|score" >&2
    exit 1
    ;;
esac
