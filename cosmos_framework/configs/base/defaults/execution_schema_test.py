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

from typing import Any, cast, get_args

import attrs
import pytest

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import ARPostSaturationMode, CompileConfig


@pytest.mark.L0
@pytest.mark.CPU
def test_activation_checkpointing_schema_preserves_defaults_and_independent_lists() -> None:
    first = ActivationCheckpointingConfig()
    second = ActivationCheckpointingConfig()

    # The defaults of activation_checkpointing.py at its last change <= T''' (RF-056 sync 4: main e0b74f5d46b adds
    # flex_cudnn_fwd to ATTENTION_FORWARD_OPS_REGEX; 4306f115e87 before).
    attention_forward_ops = [
        "fmha_forward",
        "_flash_attn_varlen_forward",
        "_flash_attn_forward",
        "fmha_fwd",
        "flex_cudnn_fwd",
    ]
    assert attrs.asdict(first) == {
        "mode": "full",
        "save_ops_regex": attention_forward_ops,
        "save_only_marked_ops": False,
        "preserve_rng_state": True,
        "determinism_check": "default",
        "offload_to_cpu": False,
        "min_cgroup_memory_free_fraction": 0.1,
    }
    assert first.save_ops_regex is not second.save_ops_regex
    first.save_ops_regex.append("matmul")
    assert second.save_ops_regex == attention_forward_ops


@pytest.mark.parametrize("mode", ["selective", "full", "none"])
@pytest.mark.L0
@pytest.mark.CPU
def test_activation_checkpointing_schema_accepts_every_mode(mode: str) -> None:
    assert ActivationCheckpointingConfig(mode=mode).mode == mode


@pytest.mark.L0
@pytest.mark.CPU
def test_activation_checkpointing_schema_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        ActivationCheckpointingConfig(mode="invalid")


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_schema_preserves_complete_serialized_defaults() -> None:
    config = CompileConfig()

    assert attrs.asdict(config) == {
        "enabled": False,
        "avoid_32bit_indexing_guards": False,
        "compiled_region": "language",
        "compile_dynamic": True,
        "use_cuda_graphs": False,
        "cuda_graph_scope": "block",
        "ar_post_saturation_mode": "default",
        "max_autotune_pointwise": False,
        "coordinate_descent_tuning": False,
    }


@pytest.mark.parametrize("compiled_region", ["all", "language"])
@pytest.mark.L0
@pytest.mark.CPU
def test_compile_schema_accepts_every_compiled_region(compiled_region: str) -> None:
    assert CompileConfig(compiled_region=compiled_region).compiled_region == compiled_region


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_schema_rejects_unknown_compiled_region() -> None:
    with pytest.raises(ValueError):
        CompileConfig(compiled_region="invalid")


@pytest.mark.parametrize("mode", ["default", "static-compile", "cuda-graph"])
@pytest.mark.L0
@pytest.mark.CPU
def test_compile_schema_accepts_every_ar_post_saturation_mode(mode: str) -> None:
    config = CompileConfig(ar_post_saturation_mode=cast(Any, mode))

    assert config.ar_post_saturation_mode == mode


@pytest.mark.L0
@pytest.mark.CPU
def test_compile_schema_rejects_unknown_ar_post_saturation_mode() -> None:
    with pytest.raises(ValueError):
        CompileConfig(ar_post_saturation_mode=cast(Any, "invalid"))


@pytest.mark.L0
@pytest.mark.CPU
def test_ar_post_saturation_mode_literal_preserves_all_choices() -> None:
    assert get_args(ARPostSaturationMode) == ("default", "static-compile", "cuda-graph")
