# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU checks that the training MFU callback builds its descriptor with the generator K/V head count."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cosmos_framework.callbacks.mfu import MFUCallback

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

TEXT_KV_HEADS = 4


def _model(**net_fields: object) -> SimpleNamespace:
    text_config = SimpleNamespace(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=TEXT_KV_HEADS,
        intermediate_size=128,
        vocab_size=100,
    )
    net = SimpleNamespace(
        language_model=SimpleNamespace(config=text_config),
        config=SimpleNamespace(),
        **net_fields,
    )
    return SimpleNamespace(
        net=net,
        config=SimpleNamespace(
            vlm_config=SimpleNamespace(model_instance=SimpleNamespace(config=SimpleNamespace())),
        ),
    )


def test_the_training_descriptor_uses_the_generator_kv_head_count_of_the_network() -> None:
    callback = MFUCallback()

    callback._ensure_initialised(_model(num_gen_kv_heads=64))  # type: ignore[arg-type]

    assert callback._model_descriptor is not None
    assert callback._model_descriptor.num_key_value_heads == TEXT_KV_HEADS
    assert callback._model_descriptor.gen_num_key_value_heads == 64


def test_the_training_descriptor_falls_back_to_the_text_kv_head_count_without_a_generator_count() -> None:
    callback = MFUCallback()

    callback._ensure_initialised(_model())  # type: ignore[arg-type]

    assert callback._model_descriptor is not None
    assert callback._model_descriptor.gen_num_key_value_heads == TEXT_KV_HEADS
