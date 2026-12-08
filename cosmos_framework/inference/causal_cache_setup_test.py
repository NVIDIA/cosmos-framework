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

"""The public ``--kv-cache-inference-size`` / ``--attention-sink-size`` switches on the framework route."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import tyro

from cosmos_framework.inference.inferencer import apply_causal_cache_setup
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
from cosmos_framework.inference.runner import InferenceArgs, _causal_cache_experiment_overrides

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_switches_rewrite_a_view_config_and_a_pipeline_config() -> None:
    view_config = {"kv_cache_inference_size": 16, "attention_sink_size": 1}
    apply_causal_cache_setup(view_config, kv_cache_inference_size=0, attention_sink_size=3)
    assert view_config == {"kv_cache_inference_size": None, "attention_sink_size": 3}  # 0 selects the full history
    apply_causal_cache_setup(view_config, kv_cache_inference_size=30, attention_sink_size=None)
    assert view_config == {"kv_cache_inference_size": 30, "attention_sink_size": 3}  # None keeps the value

    pipeline_config = SimpleNamespace(kv_cache_inference_size=None, attention_sink_size=0)
    apply_causal_cache_setup(pipeline_config, kv_cache_inference_size=64, attention_sink_size=8)
    assert (pipeline_config.kv_cache_inference_size, pipeline_config.attention_sink_size) == (64, 8)

    bidirectional = SimpleNamespace(resolution="480")
    apply_causal_cache_setup(bidirectional, kv_cache_inference_size=64, attention_sink_size=8)
    assert vars(bidirectional) == {"resolution": "480"}  # a config without the causal fields is left alone
    apply_causal_cache_setup(None, kv_cache_inference_size=64, attention_sink_size=8)


def test_switches_reach_the_cli_the_setup_and_the_training_route() -> None:
    args = tyro.cli(
        InferenceArgs,
        args=["-i", "x.json", "-o", "out", "--kv-cache-inference-size=64", "--attention-sink-size=8"],
    )
    assert (args.kv_cache_inference_size, args.attention_sink_size) == (64, 8)
    assert InferenceArgs(input=[], output=Path("out")).kv_cache_inference_size is None

    setup = OmniSetupOverrides(checkpoint_path="nvidia/Cosmos3-Nano", kv_cache_inference_size=0, attention_sink_size=0)
    assert (setup.kv_cache_inference_size, setup.attention_sink_size) == (0, 0)
    with pytest.raises(ValueError):
        OmniSetupOverrides(checkpoint_path="nvidia/Cosmos3-Nano", kv_cache_inference_size=-1)
    assert _causal_cache_experiment_overrides(setup) == [
        "model.config.kv_cache_inference_size=null",
        "model.config.attention_sink_size=0",
    ]
    assert _causal_cache_experiment_overrides(
        OmniSetupOverrides(checkpoint_path="nvidia/Cosmos3-Nano", kv_cache_inference_size=30)
    ) == ["model.config.kv_cache_inference_size=30"]
    assert _causal_cache_experiment_overrides(OmniSetupOverrides(checkpoint_path="nvidia/Cosmos3-Nano")) == []
