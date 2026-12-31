# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
from __future__ import annotations

import time
from decimal import Decimal
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.runtime.profiling.flops.omni_mot import get_omni_mot_model_descriptor
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import (
    ESTIMATOR_VERSION,
    GenerationFlopStats,
    active_generation_flop_stats,
    active_params_per_token,
    generation_flop_scope,
    generation_flop_stats_for_model,
    record_uncounted_work,
    start_generation_pass,
    vae_component_guard,
)
from cosmos_framework.runtime.profiling.flops.wan_vae import compute_wan_vae_encoder_flops

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

TEXT, GEN = 6, 10
SPLITS = {"split_lens": [TEXT, GEN], "attn_modes": ["causal", "full"]}


def _cfg(**overrides: object) -> object:
    defaults: dict[str, object] = dict(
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
    defaults.update(overrides)
    return get_omni_mot_model_descriptor(**defaults)  # type: ignore[arg-type]


def _stats(cfg: object, **kwargs: object) -> GenerationFlopStats:
    return GenerationFlopStats(cfg, use_cuda_events=False, **kwargs)  # type: ignore[arg-type]


@pytest.mark.L0
def test_active_params_dense_matches_hand_count() -> None:
    reasoner, generator = active_params_per_token(_cfg())
    # attention: 4 projections of 8x8 = 256; SwiGLU MLP: 3 * 8 * 16 = 384
    assert (reasoner, generator) == (640, 640)


@pytest.mark.L0
def test_active_params_use_the_generator_kv_heads_for_the_generator_projections() -> None:
    # 64 Q heads of width 4 (q_dim 256); the text tower has 4 K/V heads, the generator 64.
    wide: dict[str, object] = dict(num_attention_heads=64, num_key_value_heads=4)
    reasoner, generator = active_params_per_token(_cfg(gen_num_key_value_heads=64, **wide))
    # attention: Q 8*256 + K,V 2*8*(kv heads*4) + O 256*8; SwiGLU MLP 384
    assert reasoner == 2048 + 2 * 8 * 16 + 2048 + 384
    assert generator == 2048 + 2 * 8 * 256 + 2048 + 384
    # Unset: the generator follows the text count, as before.
    assert active_params_per_token(_cfg(**wide)) == (reasoner, reasoner)


@pytest.mark.L0
def test_active_params_moe_counts_active_experts_router_and_gen_shared_expert() -> None:
    cfg = _cfg(
        use_moe=True,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=4,
        gen_moe_top_k=3,
        gen_moe_shared_expert=True,
        gen_moe_shared_expert_intermediate_scale=2,
    )
    reasoner, generator = active_params_per_token(cfg)
    attn, router, expert = 256, 8 * 8, 3 * 8 * 4
    assert reasoner == attn + router + 2 * expert
    assert generator == attn + router + 3 * expert + 3 * 8 * 4 * 2


@pytest.mark.L0
def test_batched_cfg_call_equals_two_separate_branch_calls() -> None:
    cfg = _cfg()
    separate = _stats(cfg)
    separate.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    separate.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)

    batched = _stats(cfg)
    # One call whose packed sequence already holds both branches: no extra factor of two.
    batched.record_forward(
        reasoner_tokens=2 * TEXT,
        vision_tokens=2 * GEN,
        split_lens=[TEXT, GEN, TEXT, GEN],
        attn_modes=["causal", "full", "causal", "full"],
    )
    assert separate.forward_calls == 2 and batched.forward_calls == 1
    # The estimator charges the timestep-embedding MLP once per packed sequence (B=1), so two
    # separate calls exceed one packed call by exactly one such MLP: 2 linears * (2 * 8 * 8).
    timestep_mlp = 2 * 2 * 8 * 8
    assert separate.denoiser_flops - batched.denoiser_flops == timestep_mlp
    assert batched.denoiser_flops_approx == separate.denoiser_flops_approx


@pytest.mark.L0
def test_cached_text_call_is_cheaper_and_not_charged_text_tokens_in_approx() -> None:
    cfg = _cfg()
    first = _stats(cfg)
    first.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    later = _stats(cfg)
    later.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, reasoner_kv_cached=True, **SPLITS)

    assert later.denoiser_flops < first.denoiser_flops
    assert later.cached_reasoner_forward_calls == 1 and later.reasoner_tokens_computed == 0
    assert first.reasoner_tokens_computed == TEXT
    reasoner_params, generator_params = active_params_per_token(cfg)
    assert later.denoiser_flops_approx == Decimal(2 * generator_params * GEN)
    assert first.denoiser_flops_approx == Decimal(2 * (reasoner_params * TEXT + generator_params * GEN))


@pytest.mark.L0
def test_approximation_underestimates_detailed_flops_and_reports_relative_difference() -> None:
    stats = _stats(_cfg())
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    difference = stats.approx_relative_difference
    assert difference is not None and difference < 0
    assert difference == pytest.approx(
        float((stats.denoiser_flops_approx - stats.denoiser_flops) / stats.denoiser_flops)
    )


@pytest.mark.L0
def test_context_parallel_divides_approximation_like_the_detailed_transformer_work() -> None:
    cfg = _cfg()
    one = _stats(cfg, context_parallel_size=1)
    two = _stats(cfg, context_parallel_size=2)
    for stats in (one, two):
        stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    assert two.denoiser_flops_approx == one.denoiser_flops_approx / 2
    # Projections follow the local row ownership, so only the timestep MLP stays replicated.
    patch_dim = cfg.latent_patch_size**2 * cfg.latent_channel_size
    timestep_mlp = Decimal(2 * cfg.frequency_embedding_size * cfg.hidden_size + 2 * cfg.hidden_size**2)
    assert patch_dim > 0
    assert two.denoiser_flops == (one.denoiser_flops - timestep_mlp) / 2 + timestep_mlp


@pytest.mark.L0
def test_unsupported_work_makes_totals_unavailable_not_zero() -> None:
    stats = _stats(_cfg())
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    stats.mark_unsupported("diffusion_cache", "may skip denoiser forwards")
    payload = stats.to_dict()
    assert payload["denoiser_flops"] is None
    assert payload["denoiser_flops_approx"] is None
    assert payload["denoiser_flops_approx_relative_difference"] is None
    assert payload["unsupported_reasons"] == {"diffusion_cache": "may skip denoiser forwards"}
    assert payload["denoiser_forward_calls"] == 1


@pytest.mark.L0
def test_to_dict_records_version_and_raw_inputs() -> None:
    stats = _stats(_cfg())
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    payload = stats.to_dict()
    assert payload["estimator_version"] == ESTIMATOR_VERSION
    assert payload["denoiser_generator_tokens_computed"] == GEN
    assert payload["denoiser_flops"] == float(stats.denoiser_flops)


@pytest.mark.L0
def test_scope_installs_and_restores_recorder() -> None:
    assert active_generation_flop_stats() is None
    outer = _stats(_cfg())
    inner = _stats(_cfg())
    with generation_flop_scope(outer):
        assert active_generation_flop_stats() is outer
        with generation_flop_scope(inner):
            assert active_generation_flop_stats() is inner
        assert active_generation_flop_stats() is outer
    assert active_generation_flop_stats() is None


@pytest.mark.L0
def test_denoise_span_runs_from_first_start_to_last_end_and_is_none_without_forwards() -> None:
    stats = _stats(_cfg())
    assert stats.denoise_span_seconds() is None
    stats.mark_forward_start()
    time.sleep(0.02)
    stats.mark_forward_end()
    stats.mark_forward_start()  # later invocations do not move the start
    time.sleep(0.02)
    stats.mark_forward_end()
    span = stats.denoise_span_seconds()
    assert span is not None and span >= 0.04


@pytest.mark.L0
def test_generation_span_covers_vae_work_around_the_denoiser() -> None:
    stats = _stats(_cfg())
    assert stats.generation_span_seconds() is None
    stats.mark_vae_start()  # encoder
    time.sleep(0.01)
    stats.mark_vae_end()
    stats.mark_forward_start()
    time.sleep(0.01)
    stats.mark_forward_end()
    stats.mark_vae_start()  # decoder; the start does not move
    time.sleep(0.01)
    stats.mark_vae_end()
    generation, denoise = stats.generation_span_seconds(), stats.denoise_span_seconds()
    assert generation is not None and denoise is not None
    assert generation >= 0.03 and generation > denoise


@pytest.mark.L0
def test_vae_encoder_and_vae_decoder_spans_are_timed_separately_and_none_when_the_component_did_not_run() -> None:
    stats = _stats(_cfg())
    assert stats.vae_encoder_span_seconds() is None and stats.vae_decoder_span_seconds() is None
    stats.mark_vae_start("vae_decoder")
    time.sleep(0.02)
    stats.mark_vae_end("vae_decoder")
    decoder = stats.vae_decoder_span_seconds()
    assert decoder is not None and decoder >= 0.02
    assert stats.vae_encoder_span_seconds() is None  # T2V: no encoder chunk ran
    generation = stats.generation_span_seconds()
    assert generation is not None and generation >= decoder - 1e-3  # separate clock reads


@pytest.mark.L0
def test_denoiser_breakdown_accumulates_per_forward_and_sums_to_the_denoiser_flops() -> None:
    stats = _stats(_cfg())
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, reasoner_kv_cached=True, **SPLITS)
    breakdown = stats.to_dict()["denoiser_flops_breakdown"]
    assert set(breakdown) == {"reasoner", "generator_gemm", "generator_attention", "generator_norms"}
    assert sum(breakdown.values()) == pytest.approx(stats.to_dict()["denoiser_flops"])
    # Only the first forward computes the text pathway.
    first_only = _stats(_cfg())
    first_only.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    assert breakdown["reasoner"] == pytest.approx(first_only.to_dict()["denoiser_flops_breakdown"]["reasoner"])


@pytest.mark.L0
def test_saving_between_generation_passes_stays_out_of_the_generation_span() -> None:
    stats = _stats(_cfg())
    for _ in range(2):
        stats.start_generation_pass()
        stats.mark_vae_start()  # encoder
        stats.mark_vae_end()
        stats.mark_forward_start()
        time.sleep(0.02)  # a gap inside the pass is kept
        stats.mark_forward_end()
        stats.mark_vae_start()  # decoder
        time.sleep(0.02)
        stats.mark_vae_end()
        time.sleep(0.3)  # saving after the pass
    payload = stats.to_dict()
    assert payload["generation_passes"] == 2
    assert 0.08 <= payload["generation_span_s"] < 0.25  # two passes of >= 0.04 s; the two 0.3 s saves are out
    assert 0.04 <= payload["denoiser_span_s"] < 0.25


@pytest.mark.L0
def test_without_pass_markers_everything_is_one_segment() -> None:
    stats = _stats(_cfg())
    stats.mark_forward_start()
    stats.mark_forward_end()
    time.sleep(0.1)
    stats.mark_vae_start()
    stats.mark_vae_end()
    payload = stats.to_dict()
    assert payload["generation_passes"] == 1 and payload["generation_span_s"] >= 0.1


@pytest.mark.L0
def test_start_generation_pass_is_a_no_op_without_a_recorder() -> None:
    start_generation_pass()


_WAN = dict(dim=8, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=2)


@pytest.mark.L0
def test_vae_chunks_sum_into_component_totals_and_the_generation_total() -> None:
    stats = _stats(_cfg())
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    stats.record_wan_vae_encode_chunk(
        batch=1, frames=1, height=64, width=64, prime=True, temperal_downsample=[False, True, True], **_WAN
    )
    stats.record_wan_vae_encode_chunk(
        batch=1, frames=8, height=64, width=64, prime=False, temperal_downsample=[False, True, True], **_WAN
    )
    stats.record_wan_vae_decode_chunk(batch=1, height_latent=4, width_latent=4, first_chunk=True, **_decoder_kwargs())
    stats.record_wan_vae_decode_chunk(batch=1, height_latent=4, width_latent=4, first_chunk=False, **_decoder_kwargs())
    payload = stats.to_dict()
    assert payload["vae_encoder_chunks"] == 2 and payload["vae_decoder_chunks"] == 2
    expected_encoder = compute_wan_vae_encoder_flops(
        1, 1, 64, 64, dim=8, z_dim=4, prime_chunk=True
    ) + compute_wan_vae_encoder_flops(1, 8, 64, 64, dim=8, z_dim=4)
    assert payload["vae_encoder_flops"] == float(expected_encoder)
    assert payload["vae_decoder_flops"] == float(stats.vae_decoder_flops) > 0
    assert payload["total_flops"] == pytest.approx(
        payload["vae_encoder_flops"] + payload["denoiser_flops"] + payload["vae_decoder_flops"]
    )


def _decoder_kwargs() -> dict[str, object]:
    return dict(dim=16, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=2, temperal_upsample=[True, True, False])


@pytest.mark.L0
def test_an_unsupported_decoder_keeps_the_other_components_but_not_the_total() -> None:
    stats = _stats(_cfg())
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    stats.mark_unsupported("vae_decoder", "replaced decoder", "vae_decoder")
    payload = stats.to_dict()
    assert payload["vae_decoder_flops"] is None and payload["total_flops"] is None
    assert payload["denoiser_flops"] is not None and payload["vae_encoder_flops"] == 0.0


@pytest.mark.L0
def test_uncounted_work_without_a_component_only_blocks_the_total() -> None:
    stats = _stats(_cfg())
    stats.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    with generation_flop_scope(stats):
        record_uncounted_work("sound_codec", "no estimator")
    payload = stats.to_dict()
    assert payload["denoiser_flops"] is not None and payload["vae_decoder_flops"] == 0.0
    assert payload["total_flops"] is None and payload["unsupported_reasons"] == {"sound_codec": "no estimator"}


@pytest.mark.L0
def test_vae_guard_flags_a_call_that_recorded_no_chunk_and_accepts_one_that_did() -> None:
    stats = _stats(_cfg())
    with generation_flop_scope(stats):
        with vae_component_guard("vae_decoder"):
            pass  # a replaced decoder: nothing was recorded
        with vae_component_guard("vae_encoder"):
            stats.record_wan_vae_encode_chunk(
                batch=1, frames=1, height=64, width=64, prime=True, temperal_downsample=[False, True, True], **_WAN
            )
    assert stats.component_supported("vae_encoder")
    assert not stats.component_supported("vae_decoder")
    assert "vae_decoder" in stats.unsupported_reasons


@pytest.mark.L0
def test_vae_guard_and_uncounted_work_are_no_ops_without_a_recorder() -> None:
    with vae_component_guard("vae_decoder"):
        pass
    record_uncounted_work("sound_codec", "no estimator")


def _fake_model(
    *, cp_enabled: bool, cp_size: int, layout: str = "sequence_sharded", predict_text_tokens: bool = True
) -> object:
    text_config = SimpleNamespace(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=16,
        vocab_size=32,
        num_experts=0,
    )
    return SimpleNamespace(
        net=SimpleNamespace(
            language_model=SimpleNamespace(config=text_config),
            config=SimpleNamespace(predict_text_tokens=predict_text_tokens),
        ),
        config=SimpleNamespace(
            vlm_config=SimpleNamespace(model_instance=SimpleNamespace(config=SimpleNamespace())),
            attention_io_layout=layout,
            activation_checkpointing=SimpleNamespace(mode="none"),
        ),
        parallel_dims=SimpleNamespace(cp_enabled=cp_enabled, cp_size=cp_size),
    )


@pytest.mark.L0
def test_stats_for_model_turns_text_head_off_and_reads_context_parallel_degree() -> None:
    stats = generation_flop_stats_for_model(_fake_model(cp_enabled=True, cp_size=4))
    assert stats.descriptor.predict_text_tokens is False
    assert stats.context_parallel_size == 4
    assert stats.descriptor.hidden_size == 8


@pytest.mark.L0
@pytest.mark.parametrize(("cp_enabled", "layout"), [(False, "sequence_sharded"), (True, "replicated")])
def test_stats_for_model_ignores_context_parallel_when_not_sequence_sharded(cp_enabled: bool, layout: str) -> None:
    stats = generation_flop_stats_for_model(_fake_model(cp_enabled=cp_enabled, cp_size=4, layout=layout))
    assert stats.context_parallel_size == 1


@pytest.mark.L0
def test_conditioning_rows_are_not_charged_to_the_output_projection() -> None:
    cfg = _cfg()
    all_noisy = _stats(cfg)
    all_noisy.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)
    conditioned = _stats(cfg)
    conditioned.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, vision_pred_tokens=GEN - 4, **SPLITS)
    patch_dim = cfg.latent_patch_size**2 * cfg.latent_channel_size
    assert all_noisy.denoiser_flops - conditioned.denoiser_flops == Decimal(2 * 4 * cfg.hidden_size * patch_dim)
    # 2ND is unaffected: projections are outside N.
    assert conditioned.denoiser_flops_approx == all_noisy.denoiser_flops_approx


class _FakeEvent:
    """A CUDA event stand-in that remembers the stream (device) it was recorded on."""

    def __init__(self, enable_timing: bool = False) -> None:
        self.device_index: int | None = None

    def record(self, stream: object) -> None:
        self.device_index = stream.device_index  # type: ignore[attr-defined]

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, other: _FakeEvent) -> float:
        if other.device_index != self.device_index:
            raise RuntimeError("cudaErrorInvalidResourceHandle")
        return 1000.0


def _fake_cuda(monkeypatch: pytest.MonkeyPatch, *, current: int = 0, capturing: bool = False) -> None:
    cuda = torch.cuda
    monkeypatch.setattr(cuda, "Event", _FakeEvent)
    monkeypatch.setattr(cuda, "current_device", lambda: current)
    monkeypatch.setattr(cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(cuda, "current_stream", lambda device=None: SimpleNamespace(device_index=device.index))
    monkeypatch.setattr(cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda, "is_initialized", lambda: True)


def _cuda_stats(cfg: object) -> GenerationFlopStats:
    return GenerationFlopStats(cfg, use_cuda_events=True)  # type: ignore[arg-type]


def test_events_are_recorded_on_the_stream_of_the_device_the_chunk_runs_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_cuda(monkeypatch, current=0)
    stats = _cuda_stats(_cfg())

    stats.mark_vae_start("vae_decoder", torch.device("cuda", 0))
    stats.mark_vae_end("vae_decoder", torch.device("cuda", 0))

    assert stats.vae_decoder_span_seconds() == pytest.approx(1.0)
    assert stats.supported  # same device as the denoiser: nothing to flag


def test_a_vae_on_a_spare_gpu_is_unsupported_and_its_spans_are_unavailable_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_cuda(monkeypatch, current=0)
    stats = _cuda_stats(_cfg())
    stats.mark_forward_start()  # denoiser events on cuda:0
    stats.mark_forward_end()
    stats.mark_vae_start("vae_decoder", torch.device("cuda", 1))  # the decoder runs on the spare GPU
    stats.mark_vae_end("vae_decoder", torch.device("cuda", 1))

    payload = stats.to_dict()  # must not raise the cross-device elapsed_time error

    assert payload["vae_decoder_flops"] is None and "vae_decoder_separate_gpu" in payload["unsupported_reasons"]
    assert payload["generation_span_s"] is None  # starts on cuda:0 and ends on cuda:1
    assert payload["denoiser_flops"] is not None
    # The spare GPU is recorded from where the chunk actually ran, so the physical GPU count can include it.
    assert payload["spare_vae_gpus"] == [1]


def test_a_vae_on_the_denoiser_gpu_records_no_spare_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_cuda(monkeypatch, current=0)
    stats = _cuda_stats(_cfg())
    stats.mark_vae_start("vae_decoder", torch.device("cuda", 0))
    stats.mark_vae_end("vae_decoder", torch.device("cuda", 0))
    assert stats.to_dict()["spare_vae_gpus"] == []


def test_no_event_is_recorded_while_a_cuda_graph_is_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_cuda(monkeypatch, capturing=True)
    stats = _cuda_stats(_cfg())

    stats.mark_forward_start()
    stats.mark_forward_end()

    assert stats.denoise_span_seconds() is None


def test_replicated_io_context_parallelism_marks_the_denoiser_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    descriptor = _cfg()
    model = SimpleNamespace(
        parallel_dims=SimpleNamespace(cp_enabled=True, cp_size=2),
        config=SimpleNamespace(attention_io_layout="replicated"),
    )
    monkeypatch.setattr(
        "cosmos_framework.data.generator.cost_model.estimator.descriptor_from_model",
        lambda _model: (descriptor, None),
    )

    payload = generation_flop_stats_for_model(model).to_dict()

    assert "cp_replicated_io" in payload["unsupported_reasons"]
    assert payload["denoiser_flops"] is None and payload["context_parallel_size"] == 1


def test_sequence_sharded_context_parallelism_stays_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    descriptor = _cfg()
    model = SimpleNamespace(
        parallel_dims=SimpleNamespace(cp_enabled=True, cp_size=2),
        config=SimpleNamespace(attention_io_layout="sequence_sharded"),
    )
    monkeypatch.setattr(
        "cosmos_framework.data.generator.cost_model.estimator.descriptor_from_model",
        lambda _model: (descriptor, None),
    )

    stats = generation_flop_stats_for_model(model)

    assert stats.supported and stats.context_parallel_size == 2


@pytest.mark.L0
@pytest.mark.parametrize("dense", [True, False])
def test_text_prefill_plus_the_cached_forward_equals_one_uncached_forward(dense: bool) -> None:
    # Component offload fills the text K/V before the first forward, so that forward sees cached text. The prefill
    # must carry the reasoner work the cached forward skips: together they equal one uncached forward.
    cfg = _cfg() if dense else _cfg(use_moe=True, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8)
    uncached = _stats(cfg)
    uncached.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, **SPLITS)

    offloaded = _stats(cfg)
    offloaded.record_text_prefill(reasoner_tokens=TEXT, **SPLITS)
    offloaded.record_forward(reasoner_tokens=TEXT, vision_tokens=GEN, reasoner_kv_cached=True, **SPLITS)

    assert offloaded.denoiser_flops == uncached.denoiser_flops
    assert offloaded.denoiser_flops_approx == uncached.denoiser_flops_approx
    assert offloaded.reasoner_tokens_computed == TEXT
    assert offloaded.denoiser_flops_breakdown == uncached.denoiser_flops_breakdown
    # It is not a denoiser invocation.
    assert offloaded.forward_calls == 1 and offloaded.text_prefill_calls == 1


@pytest.mark.L0
def test_text_prefill_of_several_samples_attends_within_each_sample() -> None:
    cfg = _cfg()
    packed = _stats(cfg)
    packed.record_text_prefill(
        reasoner_tokens=TEXT + 4,
        split_lens=[TEXT, GEN, 4, GEN],
        attn_modes=["causal", "full", "causal", "full"],
    )
    separate = _stats(cfg)
    separate.record_text_prefill(reasoner_tokens=TEXT, **SPLITS)
    separate.record_text_prefill(reasoner_tokens=4, split_lens=[4, GEN], attn_modes=["causal", "full"])
    assert packed.denoiser_flops == separate.denoiser_flops
    # One window over all text tokens would count the cross-sample attention.
    merged = _stats(cfg)
    merged.record_text_prefill(reasoner_tokens=TEXT + 4)
    assert merged.denoiser_flops > packed.denoiser_flops


@pytest.mark.L0
def test_an_empty_text_prefill_records_nothing() -> None:
    stats = _stats(_cfg())
    stats.record_text_prefill(reasoner_tokens=0)
    assert stats.denoiser_flops == 0 and stats.text_prefill_calls == 0


@pytest.mark.L0
def test_the_prefill_function_records_through_the_active_recorder() -> None:
    from cosmos_framework.model.mot import inference_text_kv_memory as kv_memory

    cfg = _cfg()
    stats = _stats(cfg)
    packed = SimpleNamespace(
        text_ids=torch.arange(TEXT),
        text_indexes=torch.arange(TEXT),
        split_lens=[TEXT, GEN],
        attn_modes=["causal", "full"],
    )
    layer = SimpleNamespace(self_attn=SimpleNamespace(k_norm_und_for_gen=None))
    net = SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[layer])))
    caches = [SimpleNamespace(is_initialized=False)]

    class _Stop(Exception):
        pass

    # The prefill records first and then needs the real network; stopping at the first network call isolates the hook.
    net.language_model.model.embed_tokens = lambda ids: (_ for _ in ()).throw(_Stop())
    with generation_flop_scope(stats), pytest.raises(_Stop):
        kv_memory.prefill_inference_text_kv(net, packed, caches)  # type: ignore[arg-type]
    assert stats.text_prefill_calls == 1 and stats.reasoner_tokens_computed == TEXT
    # Without a recorder the same call records nothing.
    other = _stats(cfg)
    with pytest.raises(_Stop):
        kv_memory.prefill_inference_text_kv(net, packed, caches)  # type: ignore[arg-type]
    assert other.text_prefill_calls == 0
