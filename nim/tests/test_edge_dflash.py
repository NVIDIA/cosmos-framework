# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Edge DFlash feature selection against the installed vLLM model classes."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from vllm.model_executor.models.cosmos3_edge import (  # noqa: E402
    Cosmos3EdgeForConditionalGeneration,
    Cosmos3EdgeTextModel,
)
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3  # noqa: E402
from vllm.transformers_utils.configs.cosmos3_edge import Cosmos3EdgeConfig  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (  # noqa: E402
    apply_eagle3_aux_layer_scale,
    get_eagle3_aux_layers_from_config,
    set_eagle3_aux_hidden_state_layers,
)


class _Eagle3Target(SupportsEagle3):
    def __init__(self, model_type: str, scale: int = 1):
        self.config = SimpleNamespace(model_type=model_type)
        self.eagle_aux_hidden_state_layer_scale = scale
        self.applied = None

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.applied = layers


def _edge_spec_config():
    return SimpleNamespace(
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                dflash_config={"target_layer_ids": [1, 7, 13, 19, 25]}
            )
        )
    )


def test_cosmos3_edge_declares_eagle3_on_split_backbone():
    assert SupportsEagle3 in Cosmos3EdgeForConditionalGeneration.__mro__
    assert Cosmos3EdgeForConditionalGeneration.eagle_aux_hidden_state_layer_scale == 2
    assert issubclass(Cosmos3EdgeTextModel, EagleModelMixin)
    config = Cosmos3EdgeConfig()
    assert config.image_token_index == config.image_token_id == 19


def test_set_eagle3_aux_layers_uses_target_scale():
    spec_config = _edge_spec_config()
    edge = _Eagle3Target(
        "cosmos3_edge",
        scale=Cosmos3EdgeForConditionalGeneration.eagle_aux_hidden_state_layer_scale,
    )
    qwen = _Eagle3Target("qwen3_vl")

    set_eagle3_aux_hidden_state_layers(edge, spec_config)
    set_eagle3_aux_hidden_state_layers(qwen, spec_config)

    assert edge.applied == (4, 16, 28, 40, 52)
    assert qwen.applied == (2, 8, 14, 20, 26)


def test_cosmos3_edge_aux_layers_use_split_block_capture():
    """Edge HF block ids stay in the draft config; runtime ids are 2*(i+1)."""
    spec_config = _edge_spec_config()
    qwen_ids = get_eagle3_aux_layers_from_config(spec_config)
    assert qwen_ids == (2, 8, 14, 20, 26)
    assert apply_eagle3_aux_layer_scale(qwen_ids, _Eagle3Target("qwen3_vl")) == qwen_ids
    assert apply_eagle3_aux_layer_scale(
        qwen_ids,
        _Eagle3Target(
            "cosmos3_edge",
            scale=Cosmos3EdgeForConditionalGeneration.eagle_aux_hidden_state_layer_scale,
        ),
    ) == (4, 16, 28, 40, 52)
