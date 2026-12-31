# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU unit tests for Cosmos3's FlowMatchingPolicy adapter guards."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import DictConfig

from cosmos_framework.configs.core import LazyCall
from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface
from cosmos_framework.posttrain.model.cosmos3 import (
    Cosmos3FlowPolicy,
    _Cosmos3FlowCondition,
    validate_cosmos3_cold_lora_inventory,
)


def _flow_condition(
    *,
    tokens: list[int] | None = None,
    is_image: bool = False,
    condition_frames: list[int] | None = None,
    fps: float | None = 24.0,
    resolutions: list[str] | None = None,
) -> _Cosmos3FlowCondition:
    return _Cosmos3FlowCondition(
        gen_data_clean=SimpleNamespace(
            fps_vision=None if fps is None else torch.tensor([fps])  # [B] | None
        ),
        sequence_plans=[SimpleNamespace(condition_frame_indexes_vision=list(condition_frames or []))],
        text_tokens=[tokens or [1, 2, 3]],
        is_image_batch=is_image,
        resolutions=resolutions,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_cosmos3_flow_policy_requires_matching_preference_context() -> None:
    policy = object.__new__(Cosmos3FlowPolicy)
    winner = _flow_condition()
    policy.assert_same_condition_context(winner, _flow_condition())

    mismatches = [
        (_flow_condition(tokens=[1, 2, 9]), "text_tokens differ"),
        (_flow_condition(is_image=True), "modality mismatch"),
        (_flow_condition(resolutions=["256"]), "resolutions mismatch"),
        (_flow_condition(condition_frames=[0]), "condition_frame_indexes_vision differ"),
        (_flow_condition(fps=30.0), "fps_vision mismatch"),
        (_flow_condition(fps=None), "fps_vision mismatch"),
    ]
    for loser, message in mismatches:
        with pytest.raises(ValueError, match=message):
            policy.assert_same_condition_context(winner, loser)


@pytest.mark.L0
@pytest.mark.CPU
def test_cosmos3_flow_policy_rejects_foreign_condition_type() -> None:
    class _ForeignCondition:
        pass

    policy = object.__new__(Cosmos3FlowPolicy)
    with pytest.raises(TypeError, match="requires _Cosmos3FlowCondition"):
        policy.assert_same_condition_context(_flow_condition(), _ForeignCondition())


@pytest.mark.L0
@pytest.mark.CPU
def test_cosmos3_cold_lora_inventory_accepts_complete_target_only_pairs() -> None:
    validate_cosmos3_cold_lora_inventory(
        source_keys=frozenset({"proj.weight"}),
        target_only_keys=frozenset({"proj.lora_A.weight", "proj.lora_B.weight"}),
    )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("source_keys", "target_only_keys", "match"),
    [
        pytest.param(
            frozenset({"proj.weight", "proj.lora_A.weight"}),
            frozenset({"proj.lora_B.weight"}),
            "source already contains LoRA",
            id="source-lora",
        ),
        pytest.param(
            frozenset({"proj.weight"}),
            frozenset({"proj.extra.weight"}),
            "non-LoRA target-only",
            id="non-lora",
        ),
        pytest.param(
            frozenset({"proj.weight"}),
            frozenset({"proj.lora_A.weight"}),
            "incomplete target-only LoRA pairs",
            id="incomplete-pair",
        ),
    ],
)
def test_cosmos3_cold_lora_inventory_rejects_unsupported_schemas(
    source_keys: frozenset[str],
    target_only_keys: frozenset[str],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        validate_cosmos3_cold_lora_inventory(
            source_keys=source_keys,
            target_only_keys=target_only_keys,
        )


class _DiffusionForcingExecutor:
    """Minimal MoT executor whose training noise schedule returns per-frame noise levels."""

    def __init__(self, latent_frames: int) -> None:
        self.pipeline: Any = SimpleNamespace(net=torch.nn.Linear(1, 1, bias=False), net_ema=None)  # weight: [1,1]
        self._latent_frames: int = latent_frames

    def _get_train_noise_level_vision(
        self,
        *,
        batch_size: int,
        is_image_batch: bool,
        num_vision_latent_frames: list[int],
        resolutions: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # returns timesteps: [B,T], sigmas: [B,T]
        del is_image_batch, num_vision_latent_frames, resolutions
        timesteps = torch.zeros(batch_size, self._latent_frames)  # [B,T]
        sigmas = torch.full((batch_size, self._latent_frames), 0.5)  # [B,T]
        return timesteps, sigmas


class _SeededEncodePipeline:
    """MoT pipeline surface that records the per-item seeds of one seeded vision encode."""

    def __init__(self, batch_size: int) -> None:
        self.net: torch.nn.Module = torch.nn.Linear(1, 1, bias=False)  # weight: [1,1]
        self.batch_size: int = batch_size
        self.item_seed: Callable[[int, int], int] | None = None
        self.seeds: list[int] = []

    @contextmanager
    def seeded_vision_item_encode(self, item_seed: Callable[[int, int], int]) -> Iterator[None]:
        self.item_seed = item_seed
        try:
            yield
        finally:
            self.item_seed = None

    def get_data_and_condition(self, batch: dict[str, Any]) -> SimpleNamespace:
        assert self.item_seed is not None
        self.seeds = [
            self.item_seed(sample_index, item_index)
            for sample_index, count in enumerate(batch["item_counts"])
            for item_index in range(count)
        ]
        return SimpleNamespace(batch_size=self.batch_size)


class _StatefulValidationPipeline:
    """Minimal MoT pipeline surface containing mutable model/tokenizer validation state."""

    def __init__(self) -> None:
        self.net: torch.nn.Module = torch.nn.Linear(1, 1)
        self.tokenizer_vision_gen: Any = SimpleNamespace(keep_encoder_cache=False)


class _MoeStatisticsBlock(torch.nn.Module):
    """Module holding one nonpersistent Qwen MoE callback-window statistic."""

    total_tokens: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("total_tokens", torch.tensor([3]), persistent=False)  # [1]


class _TelemetryValidationPipeline:
    """MoT pipeline surface whose encode path accumulates MoE callback-window statistics."""

    def __init__(self) -> None:
        self.net: _MoeStatisticsBlock = _MoeStatisticsBlock()
        self.net_ema: _MoeStatisticsBlock = _MoeStatisticsBlock()
        self.net_ema_worker: Any = SimpleNamespace(update_average=lambda *_args, **_kwargs: None)
        self.config: Any = SimpleNamespace(ema=SimpleNamespace(enabled=True))
        self.tokenizer_vision_gen: Any = SimpleNamespace(keep_encoder_cache=False)
        self.fail: bool = False

    def get_data_and_condition(self, _batch: dict[str, Any]) -> str:
        self.net.total_tokens.add_(5)  # [1]
        if self.fail:
            raise RuntimeError("synthetic encode failure")
        return "encoded"


def _mot_executor(pipeline: Any, **executor_members: Any) -> Any:
    """Executor stand-in bound to ``pipeline``; executor-owned members are passed explicitly."""
    return SimpleNamespace(pipeline=pipeline, **executor_members)


class _ReferenceSemanticsConfig:
    """Minimal config surface that varies the pipeline's non-tensor timestep scale."""

    tokenizer: DictConfig | None = None

    def __init__(self, num_train_timesteps: int) -> None:
        self.rectified_flow_inference_config: dict[str, int] = {
            "num_train_timesteps": num_train_timesteps,
        }

    def __getattr__(self, _name: str) -> None:
        return None


class _ReferenceSemanticsPipeline:
    """Minimal pipeline for reference-semantics identity tests."""

    def __init__(self, num_train_timesteps: int) -> None:
        self.net: torch.nn.Module = torch.nn.Linear(1, 1, bias=False)  # weight: [1,1]
        self.net_ema: None = None
        self.config: _ReferenceSemanticsConfig = _ReferenceSemanticsConfig(num_train_timesteps)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("sample_seeds", [None, [11, 22]], ids=["unseeded", "seeded"])
def test_draw_sigma_epsilon_rejects_diffusion_forcing_per_frame_sigma(
    sample_seeds: list[int] | None,
) -> None:
    policy = Cosmos3FlowPolicy(_DiffusionForcingExecutor(latent_frames=3), build_ref=False)
    x0_shape = torch.Size((2, 4, 3, 8, 8))  # [B,C,T,H,W]
    condition = _flow_condition()

    with pytest.raises(ValueError, match=r"sigma shape \(.*3\).*diffusion_forcing"):
        policy.draw_sigma_epsilon(x0_shape, condition, sample_seeds=sample_seeds)


@pytest.mark.L0
@pytest.mark.CPU
def test_reference_identity_binds_inference_timestep_scale_config() -> None:
    """Changing RF inference timesteps changes reference forward semantics and identity."""
    policy_1000 = Cosmos3FlowPolicy(_mot_executor(_ReferenceSemanticsPipeline(1000)), build_ref=False)
    policy_2000 = Cosmos3FlowPolicy(_mot_executor(_ReferenceSemanticsPipeline(2000)), build_ref=False)

    assert policy_1000.reference_semantics_identity() != policy_2000.reference_semantics_identity()


@pytest.mark.L0
@pytest.mark.CPU
def test_wan_decoder_offload_preserves_pre_offload_reference_identity() -> None:
    pipeline = _ReferenceSemanticsPipeline(1000)
    policy = Cosmos3FlowPolicy(_mot_executor(pipeline), build_ref=False)
    wan = LazyCall(Wan2pt2VAEInterface)
    pipeline.config.tokenizer = wan()
    del pipeline.config.tokenizer["offload_decoder"]
    historical = policy.reference_semantics_identity()

    for tokenizer in (wan(), wan(offload_decoder=False)):
        pipeline.config.tokenizer = tokenizer
        assert policy.reference_semantics_identity() == historical
        assert tokenizer.offload_decoder is False

    for tokenizer in (wan(offload_decoder=True), wan(chunk_duration=97)):
        pipeline.config.tokenizer = tokenizer
        assert policy.reference_semantics_identity() != historical


@pytest.mark.L0
@pytest.mark.CPU
def test_seeded_validation_noise_does_not_seed_every_visible_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = Cosmos3FlowPolicy(_DiffusionForcingExecutor(latent_frames=1), build_ref=False)
    x0_shape = torch.Size((2, 4, 1, 8, 8))  # [B,C,T,H,W]
    condition = _flow_condition()

    def _forbid_global_seed(_seed: int) -> torch.Generator:
        raise AssertionError("validation must not seed every visible CUDA device")

    monkeypatch.setattr(torch, "manual_seed", _forbid_global_seed)
    sigmas, epsilon = policy.draw_sigma_epsilon(x0_shape, condition, sample_seeds=[11, 22])

    assert tuple(sigmas.shape) == (2, 1)
    assert tuple(epsilon.shape) == tuple(x0_shape)


@pytest.mark.L0
@pytest.mark.CPU
def test_validation_context_restores_dynamic_rope_after_nested_failure() -> None:
    class _RotaryEmbedding(torch.nn.Module):
        def __init__(self, rope_type: str) -> None:
            super().__init__()
            self.rope_type: str = rope_type
            self.max_seq_len_cached: int = 8
            self.attention_scaling: float = 1.0
            self.register_buffer("inv_freq", torch.tensor([1.0, 2.0]), persistent=False)  # [D/2]
            self.original_inv_freq: torch.Tensor = self.inv_freq

    for rope_type in ("dynamic", "longrope"):
        pipeline = _StatefulValidationPipeline()
        policy_rope = _RotaryEmbedding(rope_type)
        reference_rope = _RotaryEmbedding(rope_type)
        pipeline.net = torch.nn.Sequential(policy_rope)
        non_fsdp_policy = Cosmos3FlowPolicy(_mot_executor(pipeline), build_ref=False)
        non_fsdp_policy.net_ref = torch.nn.Sequential(reference_rope)
        rotary_modules = [policy_rope, reference_rope]
        with pytest.raises(RuntimeError, match="validation failed"), non_fsdp_policy.validation_context():
            for rotary in rotary_modules:
                rotary.register_buffer("inv_freq", torch.tensor([9.0]), persistent=True)  # [D/2]
                rotary.max_seq_len_cached = torch.tensor(32)  # []
                rotary.original_inv_freq = torch.tensor([8.0])  # [D/2]
                rotary.long_inv_freq = torch.tensor([7.0])  # [D/2]
                rotary.attention_scaling = torch.tensor(0.5)  # []
            with non_fsdp_policy.validation_context():
                raise RuntimeError("validation failed")
        assert non_fsdp_policy._validation_depth == 0
        for rotary in rotary_modules:
            assert torch.equal(rotary.inv_freq, torch.tensor([1.0, 2.0]))
            assert rotary.original_inv_freq is rotary.inv_freq
            assert rotary.max_seq_len_cached == 8
            assert rotary.attention_scaling == 1.0
            assert "inv_freq" in rotary._non_persistent_buffers_set
            assert "long_inv_freq" not in vars(rotary)


@pytest.mark.L0
@pytest.mark.CPU
def test_validation_context_restores_moe_callback_statistics() -> None:
    pipeline = _TelemetryValidationPipeline()
    policy = Cosmos3FlowPolicy(_mot_executor(pipeline, ema_beta=lambda _iteration: 0.999), build_ref=False)
    policy.net_ref = _MoeStatisticsBlock()
    total_tokens = pipeline.net.total_tokens  # [1]

    with policy.validation_context():
        with policy.validation_context():
            assert policy._get_data_and_condition({}) == "encoded"
            assert policy._validation_depth == 2
            assert torch.equal(pipeline.net.total_tokens, torch.tensor([8]))
    assert policy._validation_depth == 0
    assert pipeline.net.total_tokens is total_tokens
    assert torch.equal(total_tokens, torch.tensor([3]))

    pipeline.fail = True
    with pytest.raises(RuntimeError, match="synthetic encode failure"), policy.validation_context():
        policy._get_data_and_condition({})
    assert policy._validation_depth == 0
    assert pipeline.net.total_tokens is total_tokens
    assert torch.equal(total_tokens, torch.tensor([3]))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("incompatibility", "message"),
    [
        ("retained_encoder_cache", "keep_encoder_cache=False"),
        ("cuda_graph_sequence_packing", "pad_for_cuda_graphs=False"),
    ],
)
def test_validation_context_rejects_incompatible_runtime_state(
    incompatibility: str,
    message: str,
) -> None:
    pipeline = _StatefulValidationPipeline()
    if incompatibility == "retained_encoder_cache":
        pipeline.tokenizer_vision_gen.keep_encoder_cache = True
    else:
        pipeline.net.pad_for_cuda_graphs = True
    policy = Cosmos3FlowPolicy(_mot_executor(pipeline), build_ref=False)

    with pytest.raises(ValueError, match=message):
        with policy.validation_context():
            pass
    assert policy._validation_depth == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_seeded_validation_encode_derives_stable_item_seeds_from_root_seeds() -> None:
    """The pipeline seeds each vision item; posttrain owns the seed stream and the sample alignment."""
    pipeline = _SeededEncodePipeline(batch_size=2)
    policy = Cosmos3FlowPolicy(_mot_executor(pipeline), build_ref=False)
    root_seeds = [7, 2**64 - 1]

    policy._get_data_and_condition({"item_counts": [2, 1]}, sample_encode_seeds=root_seeds)

    # Changing this stream changes held-out validation latents for sampling tokenizers.
    domain = b"posttrain.cosmos3.vision-item-encode.v1\0"
    assert pipeline.seeds == [
        int.from_bytes(
            hashlib.sha256(domain + root.to_bytes(8, "big") + item.to_bytes(8, "big")).digest()[:8],
            "big",
        )
        for root, item in ((root_seeds[0], 0), (root_seeds[0], 1), (root_seeds[1], 0))
    ]
    with pytest.raises(ValueError, match="got 2 seeds for sample index 2"):
        policy._get_data_and_condition({"item_counts": [1, 1, 1]}, sample_encode_seeds=root_seeds)
    with pytest.raises(ValueError, match="got 3 seeds for 2 samples"):
        policy._get_data_and_condition({"item_counts": [1, 1]}, sample_encode_seeds=[*root_seeds, 9])
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        policy._get_data_and_condition({"item_counts": [1, 1]}, sample_encode_seeds=[-1, 9])
