# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU checks that ``MoTPipeline.denoise`` records the denoiser FLOPs once per executed forward."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.model.mot.inference_text_kv_memory import InferenceTextKVMemoryState
from cosmos_framework.runtime.profiling.flops.omni_mot import get_omni_mot_model_descriptor
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import (
    GenerationFlopStats,
    generation_flop_scope,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

TEXT, GEN = 6, 10


def _stats() -> GenerationFlopStats:
    descriptor = get_omni_mot_model_descriptor(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=16,
        vocab_size=32,
        use_moe=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        decoder_sparse_step=1,
        latent_patch_size=2,
        latent_channel_size=4,
        action_dim=8,
        sound_dim=8,
        frequency_embedding_size=8,
        predict_text_tokens=False,
    )
    return GenerationFlopStats(descriptor, use_cuda_events=False)


def _packed(*, uses_single_timestep: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        uses_single_timestep=uses_single_timestep,
        text_indexes=torch.arange(TEXT),
        vision=SimpleNamespace(sequence_indexes=torch.arange(GEN), mse_loss_indexes=torch.arange(GEN)),
        action=None,
        sound=None,
        split_lens=[TEXT, GEN],
        attn_modes=["causal", "full"],
    )


def _denoise(stats: GenerationFlopStats, net: object, memory: InferenceTextKVMemoryState) -> None:
    pipeline = SimpleNamespace(config=SimpleNamespace(action_gen=False, sound_gen=False))
    with generation_flop_scope(stats), torch.no_grad():
        MoTPipeline.denoise(pipeline, net=net, data_batch_packed=_packed(), memory=memory)  # type: ignore[arg-type]


def _memory() -> InferenceTextKVMemoryState:
    return InferenceTextKVMemoryState([SimpleNamespace(is_initialized=False)])


def _net_that_fills_the_text_cache(stats: GenerationFlopStats, memory: InferenceTextKVMemoryState, *, prefill: bool):
    def net(**_kwargs: object) -> dict:
        if prefill:
            # Component offload: the memory prepares the text K/V inside the forward and records the prefill.
            stats.record_text_prefill(reasoner_tokens=TEXT, split_lens=[TEXT, GEN], attn_modes=["causal", "full"])
        memory._text_kv_cache[0].is_initialized = True
        return {"preds_vision": []}

    return net


def test_a_forward_that_prefills_the_text_inside_the_call_does_not_charge_the_text_twice() -> None:
    uncached = _stats()
    uncached.record_forward(
        reasoner_tokens=TEXT, vision_tokens=GEN, split_lens=[TEXT, GEN], attn_modes=["causal", "full"]
    )

    stats = _stats()
    memory = _memory()
    _denoise(stats, _net_that_fills_the_text_cache(stats, memory, prefill=True), memory)

    # The prefill counted the text once; the forward must count only the generation side.
    assert stats.text_prefill_calls == 1 and stats.forward_calls == 1
    assert stats.cached_reasoner_forward_calls == 1
    assert stats.reasoner_tokens_computed == TEXT
    assert stats.denoiser_flops == uncached.denoiser_flops


def test_a_forward_that_fills_the_cache_without_a_prefill_charges_the_text_once() -> None:
    uncached = _stats()
    uncached.record_forward(
        reasoner_tokens=TEXT, vision_tokens=GEN, split_lens=[TEXT, GEN], attn_modes=["causal", "full"]
    )

    stats = _stats()
    memory = _memory()
    _denoise(stats, _net_that_fills_the_text_cache(stats, memory, prefill=False), memory)

    assert stats.text_prefill_calls == 0 and stats.cached_reasoner_forward_calls == 0
    assert stats.denoiser_flops == uncached.denoiser_flops


def test_a_failed_forward_records_no_invocation_and_still_ends_the_span() -> None:
    stats = _stats()
    memory = _memory()

    def net(**_kwargs: object) -> dict:
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        _denoise(stats, net, memory)

    assert stats.forward_calls == 0 and stats.denoiser_flops == 0


def test_a_memory_that_is_not_the_text_kv_state_makes_the_denoiser_unsupported() -> None:
    stats = _stats()
    history = SimpleNamespace(is_gen_only=lambda: False)

    pipeline = SimpleNamespace(config=SimpleNamespace(action_gen=False, sound_gen=False))
    with generation_flop_scope(stats), torch.no_grad():
        MoTPipeline.denoise(
            pipeline,  # type: ignore[arg-type]
            net=lambda **_kwargs: {"preds_vision": []},
            data_batch_packed=_packed(),
            memory=history,  # type: ignore[arg-type]
        )

    assert not stats.component_supported("denoiser")
    assert "autoregressive" in stats.unsupported_reasons


@pytest.mark.parametrize(
    ("net_causal", "override", "expect_unsupported"),
    [
        (True, None, True),  # inference callers leave the override None; the network then runs temporal-causal
        (True, True, True),
        (False, True, True),  # an explicit override wins over the network's configuration
        (True, False, False),  # an explicit bidirectional request on a causal checkpoint
        (False, None, False),
    ],
)
def test_the_effective_video_temporal_causal_mode_decides_whether_the_denoiser_is_supported(
    net_causal: bool, override: bool | None, expect_unsupported: bool
) -> None:
    stats = _stats()

    def net_call(**_kwargs: object) -> dict:
        return {"preds_vision": []}

    net_call.video_temporal_causal = net_causal  # type: ignore[attr-defined]
    pipeline = SimpleNamespace(config=SimpleNamespace(action_gen=False, sound_gen=False))

    with generation_flop_scope(stats), torch.no_grad():
        MoTPipeline.denoise(
            pipeline,  # type: ignore[arg-type]
            net=net_call,
            data_batch_packed=_packed(),
            video_temporal_causal=override,
        )

    assert ("autoregressive" in stats.unsupported_reasons) is expect_unsupported


def _forward_flops(*, uses_single_timestep: bool) -> tuple[GenerationFlopStats, int]:
    """Run one denoise over ``GEN`` noisy vision rows and return the stats and the timestep MLP FLOPs per row."""
    stats = _stats()
    pipeline = SimpleNamespace(config=SimpleNamespace(action_gen=False, sound_gen=False))
    with generation_flop_scope(stats), torch.no_grad():
        MoTPipeline.denoise(
            pipeline,  # type: ignore[arg-type]
            net=lambda **_kwargs: {"preds_vision": []},
            data_batch_packed=_packed(uses_single_timestep=uses_single_timestep),
        )
    descriptor = stats.descriptor
    per_row = 2 * descriptor.frequency_embedding_size * descriptor.hidden_size + 2 * descriptor.hidden_size**2
    return stats, per_row


def test_a_pack_with_different_timesteps_charges_the_timestep_embedder_for_every_noisy_row() -> None:
    shared, per_row = _forward_flops(uses_single_timestep=True)
    different, _ = _forward_flops(uses_single_timestep=False)

    # The shared-timestep fast path embeds one row; otherwise the embedder runs over all GEN noisy rows.
    assert different.denoiser_flops - shared.denoiser_flops == (GEN - 1) * per_row
