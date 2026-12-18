#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash examples/non_cosmos_qwen3_vl/validate_cpu.sh /absolute/path/to/sft/python [pytest arguments]" >&2
  exit 2
fi
sft_python="$1"
shift
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
"$sft_python" -c 'import transformers; assert transformers.__version__ == "5.8.1", "Use the isolated Posttrain SFT environment with Transformers 5.8.1"'
exec "$sft_python" -m pytest -c .pytest.toml -o addopts= --confcutdir=examples/non_cosmos_qwen3_vl \
  examples/non_cosmos_qwen3_vl/validate_adapter.py "$@"
