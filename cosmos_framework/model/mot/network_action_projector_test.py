# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.mot.action_io_projector import (
    ACTION_IO_PROJECTOR_SHARED_WEIGHT_BIAS,
    ACTION_IO_PROJECTOR_SHARED_WEIGHT_NO_BIAS,
    SharedWeightBiasLinear,
    SharedWeightNoBiasLinear,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize(
    ("projector_type", "projector_cls"),
    [
        (ACTION_IO_PROJECTOR_SHARED_WEIGHT_BIAS, SharedWeightBiasLinear),
        (ACTION_IO_PROJECTOR_SHARED_WEIGHT_NO_BIAS, SharedWeightNoBiasLinear),
    ],
)
def test_network_builds_same_projector_type_for_encoder_and_decoder(
    projector_type: str, projector_cls: type[torch.nn.Module]
) -> None:
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig

    text_config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        num_hidden_layers=1,
    )
    language_model = torch.nn.Module()
    language_model.config = text_config
    config = Cosmos3VFMNetworkConfig(
        action_gen=True,
        action_dim=4,
        num_embodiment_domains=3,
        action_io_projector_type=projector_type,
        latent_channel_size=4,
        latent_patch_size=1,
        max_latent_h=1,
        max_latent_w=1,
        max_latent_t=1,
        vlm_config=text_config,
    )

    model = Cosmos3VFMNetwork(language_model, config)

    assert isinstance(model.action2llm, projector_cls)
    assert isinstance(model.llm2action, projector_cls)
    assert hasattr(model, "action_modality_embed")


def test_network_omits_action_modality_embedding_when_disabled() -> None:
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig

    text_config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        num_hidden_layers=1,
    )
    language_model = torch.nn.Module()
    language_model.config = text_config
    config = Cosmos3VFMNetworkConfig(
        action_gen=True,
        enable_action_modality_embedding=False,
        action_dim=4,
        latent_channel_size=4,
        latent_patch_size=1,
        max_latent_h=1,
        max_latent_w=1,
        max_latent_t=1,
        vlm_config=text_config,
    )

    model = Cosmos3VFMNetwork(language_model, config)

    assert hasattr(model, "action2llm")
    assert hasattr(model, "llm2action")
    assert not hasattr(model, "action_modality_embed")
