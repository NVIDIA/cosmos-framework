#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

if [[ "$#" -ne 1 ]]; then
    echo "Usage: $0 MATERIALIZATION_ROOT" >&2
    exit 2
fi
if [[ -z "${SLURM_PROCID:-}" || -z "${SLURM_NTASKS:-}" ]]; then
    echo "SLURM_PROCID and SLURM_NTASKS are required." >&2
    exit 2
fi

materialization_root="$1"
python_executable=".venv/bin/python"
materializer="projects/cosmos3/cosmos3/tools/tokenizer/visual/data/materialize_vqa_dedup_residuals.py"
shard_size=32

"$python_executable" "$materializer" worker \
    --job-root "$materialization_root" \
    --worker-index "$SLURM_PROCID" \
    --num-workers "$SLURM_NTASKS" \
    --shard-size "$shard_size"

if [[ "$SLURM_PROCID" -eq 0 ]]; then
    "$python_executable" "$materializer" finalize \
        --job-root "$materialization_root" \
        --num-workers "$SLURM_NTASKS" \
        --shard-size "$shard_size"
fi
