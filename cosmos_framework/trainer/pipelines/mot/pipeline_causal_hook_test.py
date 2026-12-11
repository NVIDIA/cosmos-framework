# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The shared pipeline's causal-network hook (RF-032-4 T4 block 1 S3b): MoTPipeline itself still refuses a causal transformer
at inference with the unchanged message; only a pipeline that overrides _accepts_causal_network binds one."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _components(latent_ch: int) -> SimpleNamespace:
    network = torch.nn.Linear(2, 2)
    return SimpleNamespace(
        network=network,
        video_tokenizer=SimpleNamespace(latent_ch=latent_ch),
        text_tokenizer=SimpleNamespace(eos_token_id=1),
        snapshot=None,
        sound_tokenizer=None,
    )


def test_the_published_pipeline_does_not_accept_a_causal_network() -> None:
    pipeline = object.__new__(MoTPipeline)
    assert MoTPipeline._accepts_causal_network(pipeline) is False
    pipeline.config = SimpleNamespace(state_ch=4, video_temporal_causal=True)
    with (
        patch.object(MoTPipeline, "set_up_data_key", lambda self: None),
        pytest.raises(ValueError, match="requires a noncausal transformer"),
    ):
        MoTPipeline._set_up_loaded_components(pipeline, _components(latent_ch=4))


def test_a_pipeline_that_accepts_causal_networks_passes_the_refusal() -> None:
    class _CausalPipeline(MoTPipeline):
        def _accepts_causal_network(self) -> bool:
            return True

    pipeline = object.__new__(_CausalPipeline)
    # video_temporal_causal passes; the next check (the compute precision) is the one that fires on these stand-ins
    pipeline.config = SimpleNamespace(state_ch=4, video_temporal_causal=True, precision="bfloat16")
    with (
        patch.object(MoTPipeline, "set_up_data_key", lambda self: None),
        pytest.raises(ValueError, match="precision does not match"),
    ):
        MoTPipeline._set_up_loaded_components(pipeline, _components(latent_ch=4))
