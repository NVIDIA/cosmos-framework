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

"""User-facing torch.compile knobs for VFM and VLM training paths."""

from typing import Literal

import attrs

ARPostSaturationMode = Literal[
    "default",
    "static-compile",
    "cuda-graph",
]


@attrs.define(slots=False)
class CompileConfig:
    # Master torch.compile switch. When False, all other CompileConfig fields
    # are inert.
    enabled: bool = False
    # Prefer 64-bit indexing for unbounded dynamic shapes, avoiding int32 guard recompiles.
    avoid_32bit_indexing_guards: bool = False

    # Whether the entire Cosmos3 VFM network is compiled, or only a specific region is compiled.
    # Use "language" to compile only individual layers in the MOT model.
    # Use "all" to compile the MOT model, as well as encode/decode functions.
    compiled_region: str = attrs.field(
        default="language",
        validator=attrs.validators.in_({"all", "language"}),
    )

    # Whether torch.compile should generate symbolic-shape (dynamic) kernels
    # (maps to ``torch.compile(dynamic=...)``).  Defaults to True for training,
    # which sees varying shapes across batches (sequence length, CP sharding, ...);
    # specializing would recompile continuously. Inference prefers dynamic=False
    # for stable autoregressive shapes; see inference/common/args.py.
    compile_dynamic: bool = True

    # Whether to use CUDA graphs for faster inference. This option does not work during training.
    use_cuda_graphs: bool = False

    # Granularity of CUDA-graph capture for AR inference (only with ``enabled`` and
    # ``use_cuda_graphs``).  "block": every decoder block is compiled with
    # ``torch.compile(mode="reduce-overhead")`` and replays its own CUDA-graph tree, so a
    # forward still pays one graph launch per block plus the Python between blocks.
    # "forward": blocks are compiled without CUDA-graph trees and the AR loop captures one
    # explicit graph per whole forward (denoise / KV-refresh × CFG branch) on the
    # static-shape KV path from cache index 1 onward.
    cuda_graph_scope: Literal["block", "forward"] = attrs.field(
        default="block",
        validator=attrs.validators.in_({"block", "forward"}),
    )

    # AR-inference-specific behavior once the rolling KV window saturates.
    # "default" uses the global compile settings for the entire generation.
    # "static-compile" keeps the normal pre-saturation path, then uses dedicated
    # static-compiled decoder layers. "cuda-graph" keeps pre-saturation eager,
    # then captures coarse denoise and KV-refresh graphs; it requires both
    # ``enabled`` and ``use_cuda_graphs`` to be False.
    ar_post_saturation_mode: ARPostSaturationMode = attrs.field(
        default="default",
        validator=attrs.validators.in_(
            {
                "default",
                "static-compile",
                "cuda-graph",
            }
        ),
    )

    # Enable autotuning for pointwise/reduction Triton kernels (e.g. RMSNorm).
    # Explores 6 candidate configs instead of the default 1, improving kernel performance
    # at the cost of longer first-iteration compilation time.
    max_autotune_pointwise: bool = False

    # Enable coordinate descent tuning after autotuning. Starts from the best autotuned
    # config and explores nearby configs by adjusting one parameter at a time.
    # Requires max_autotune_pointwise=True to have effect on reduction kernels.
    coordinate_descent_tuning: bool = False
