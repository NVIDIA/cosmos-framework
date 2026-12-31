# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.callbacks.post_attention_norm_warm_start import PostAttentionNormWarmStart
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, _unwrap_layer
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _WrappedLayer(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self._orig_mod = torch.nn.Module()
        self._orig_mod._checkpoint_wrapped_module = inner


class _CompiledNetWrapper(torch.nn.Module):
    def __init__(self, orig_mod: torch.nn.Module) -> None:
        super().__init__()
        self._orig_mod = orig_mod


def _make_layer(
    post_attn_gen: torch.Tensor,  # [C]
    input_gen: torch.Tensor,  # [C]
    wrapped: bool = False,
    num_experts: int = 4,
) -> torch.nn.Module:
    channels = post_attn_gen.shape[0]
    layer = torch.nn.Module()
    layer.post_attention_layernorm_moe_gen = torch.nn.Module()
    layer.post_attention_layernorm_moe_gen.weight = torch.nn.Parameter(post_attn_gen.clone())  # [C]
    layer.input_layernorm_moe_gen = torch.nn.Module()
    layer.input_layernorm_moe_gen.weight = torch.nn.Parameter(input_gen.clone())  # [C]
    mlp = torch.nn.Module()
    mlp.gate = torch.nn.Linear(channels, num_experts, bias=False, dtype=post_attn_gen.dtype)
    mlp.gate.weight.data.fill_(9.0)  # [E,C]
    mlp.register_buffer("expert_bias", torch.full((num_experts,), 0.05, dtype=post_attn_gen.dtype))  # [E]
    layer.mlp_moe_gen = _WrappedLayer(mlp) if wrapped else mlp
    return _WrappedLayer(layer) if wrapped else layer


def _make_model(
    channels: int = 8,
    dtype: torch.dtype = torch.float32,
    *,
    compile_net: bool = False,
) -> MoTPipeline:
    def _build_tower(offset: float, wrapped: bool) -> Cosmos3VFMNetwork:
        layers = torch.nn.ModuleList(
            [
                _make_layer(
                    (torch.arange(channels, dtype=torch.float32) + offset + float(idx * 10)).to(dtype),  # [C]
                    torch.full((channels,), -float(idx + 1), dtype=dtype),  # [C]
                    wrapped=wrapped,
                )
                for idx in range(9)
            ]
        )
        root: Any = object.__new__(Cosmos3VFMNetwork)
        torch.nn.Module.__init__(root)
        root.language_model = torch.nn.Module()
        root.language_model.model = torch.nn.Module()
        root.language_model.model.layers = layers
        return root

    pipeline: Any = object.__new__(MoTPipeline)
    torch.nn.Module.__init__(pipeline)
    regular_net = _build_tower(offset=1.0, wrapped=True)
    pipeline.net = _CompiledNetWrapper(regular_net) if compile_net else regular_net
    pipeline.net_ema = _build_tower(offset=2.0, wrapped=False)
    return pipeline


def _regular_net(model: MoTPipeline) -> Cosmos3VFMNetwork:
    return model._unwrap_regular_net()


def _layer_weight(layer: torch.nn.Module, norm_name: str = "post_attention_layernorm_moe_gen") -> torch.nn.Parameter:
    unwrapped = _unwrap_layer(layer)
    return getattr(getattr(unwrapped, norm_name), "weight")


def _layer_mlp(layer: torch.nn.Module) -> Any:
    return _unwrap_layer(getattr(_unwrap_layer(layer), "mlp_moe_gen"))


@pytest.mark.parametrize(
    "load_path,checkpoint_path",
    [
        ("s3://bucket/v1p8/checkpoints/iter_000382208/", "s3://bucket/v1p8/checkpoints/iter_000382208"),
        ("v1p8", "s3://bucket/v1p8/checkpoints/iter_000382208"),
        ("v1p8/", "s3://bucket/v1p8//checkpoints/iter_000382208/"),
        ("v1p8", "s3://bucket/v1p8/checkpoints/epoch_12"),
    ],
)
def test_warm_start_reinitializes_only_regular_target_post_attention_norm(load_path: str, checkpoint_path: str) -> None:
    model = _make_model()
    net_layers = _regular_net(model).language_model.model.layers
    ema_layers = model.net_ema.language_model.model.layers
    _layer_weight(net_layers[6]).data.zero_()
    _layer_weight(ema_layers[6]).data.fill_(-0.5)
    expected_net = 0.5 * (
        _layer_weight(net_layers[5]).detach().clone() + _layer_weight(net_layers[7]).detach().clone()
    )  # [C]
    ema_before = _layer_weight(ema_layers[6]).detach().clone()  # [C]
    input_norm_before = _layer_weight(net_layers[6], "input_layernorm_moe_gen").detach().clone()  # [C]

    callback = PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 7))
    callback.config = SimpleNamespace(  # type: ignore[assignment]
        checkpoint=SimpleNamespace(
            load_path=load_path,
            load_from_object_store=SimpleNamespace(enabled=True, bucket="bucket"),
        )
    )
    callback.on_load_checkpoint_end(
        model,
        iteration=382_208,
        checkpoint_path=checkpoint_path,
    )

    torch.testing.assert_close(_layer_weight(net_layers[6]), expected_net)
    torch.testing.assert_close(_layer_weight(ema_layers[6]), ema_before, rtol=0, atol=0)
    torch.testing.assert_close(_layer_weight(net_layers[6], "input_layernorm_moe_gen"), input_norm_before)
    target_mlp = _layer_mlp(net_layers[6])
    torch.testing.assert_close(target_mlp.gate.weight, torch.full_like(target_mlp.gate.weight, 9.0), rtol=0, atol=0)
    torch.testing.assert_close(target_mlp.expert_bias, torch.full_like(target_mlp.expert_bias, 0.05), rtol=0, atol=0)


def test_warm_start_handles_compiled_regular_net_and_rejects_non_mot_pipeline() -> None:
    compiled_model = _make_model(compile_net=True)
    net_layers = _regular_net(compiled_model).language_model.model.layers
    _layer_weight(net_layers[6]).data.zero_()
    expected_net = 0.5 * (_layer_weight(net_layers[5]).detach().clone() + _layer_weight(net_layers[7]).detach().clone())

    callback = PostAttentionNormWarmStart(
        target_layer=6,
        neighbor_layers=(5, 7),
        source_checkpoint="/src",
        freeze=True,
        reinit_gate=True,
        gate_init_seed=19,
    )
    callback.on_load_checkpoint_end(compiled_model, iteration=1, checkpoint_path="/src")
    torch.testing.assert_close(_layer_weight(net_layers[6]), expected_net)
    assert _layer_weight(net_layers[6]).requires_grad is False
    torch.testing.assert_close(
        _layer_mlp(net_layers[6]).expert_bias,
        torch.zeros_like(_layer_mlp(net_layers[6]).expert_bias),
        rtol=0,
        atol=0,
    )

    non_mot: Any = object.__new__(PipelineBase)
    with pytest.raises(TypeError, match="PostAttentionNormWarmStart requires MoTPipeline"):
        callback.on_load_checkpoint_end(non_mot, iteration=1, checkpoint_path="/src")


def test_reinit_gate_resets_only_regular_target_gate_and_expert_bias_on_warm_start() -> None:
    model = _make_model()
    net_layers = _regular_net(model).language_model.model.layers
    ema_layers = model.net_ema.language_model.model.layers
    target_mlp = _layer_mlp(net_layers[6])
    neighbor_mlp = _layer_mlp(net_layers[5])
    ema_mlp = _layer_mlp(ema_layers[6])
    ema_gate_before = ema_mlp.gate.weight.detach().clone()  # [E,C]
    ema_bias_before = ema_mlp.expert_bias.detach().clone()  # [E]

    callback = PostAttentionNormWarmStart(
        target_layer=6,
        neighbor_layers=(5, 7),
        source_checkpoint="s3://bucket/v1p10/checkpoints/iter_000401152",
        freeze=True,
        reinit_gate=True,
        gate_init_seed=123,
    )
    callback.on_load_checkpoint_end(
        model,
        iteration=401_152,
        checkpoint_path="s3://bucket/v1p10/checkpoints/iter_000401152",
    )
    callback.on_train_start(model, iteration=401_152)

    expected_gate = (
        torch.randn(
            tuple(target_mlp.gate.weight.shape),
            generator=torch.Generator(device="cpu").manual_seed(123),
            dtype=torch.float32,
        )
        * 0.001
    )  # [E,C]
    torch.testing.assert_close(target_mlp.gate.weight, expected_gate)
    torch.testing.assert_close(target_mlp.expert_bias, torch.zeros_like(target_mlp.expert_bias), rtol=0, atol=0)
    assert target_mlp.gate.weight.requires_grad is True
    assert _layer_weight(net_layers[6]).requires_grad is False
    torch.testing.assert_close(neighbor_mlp.gate.weight, torch.full_like(neighbor_mlp.gate.weight, 9.0), rtol=0, atol=0)
    torch.testing.assert_close(ema_mlp.gate.weight, ema_gate_before, rtol=0, atol=0)
    torch.testing.assert_close(ema_mlp.expert_bias, ema_bias_before, rtol=0, atol=0)

    # Same-job resume must preserve trained gate weights and learned expert biases.
    trained_gate = torch.full_like(target_mlp.gate.weight, -0.25)  # [E,C]
    trained_bias = torch.full_like(target_mlp.expert_bias, -0.01)  # [E]
    target_mlp.gate.weight.data.copy_(trained_gate)
    target_mlp.expert_bias.copy_(trained_bias)
    callback.on_load_checkpoint_end(
        model,
        iteration=405_504,
        checkpoint_path="s3://bucket/l6_reinit/checkpoints/iter_000405504",
    )
    torch.testing.assert_close(target_mlp.gate.weight, trained_gate, rtol=0, atol=0)
    torch.testing.assert_close(target_mlp.expert_bias, trained_bias, rtol=0, atol=0)


def test_same_job_resume_with_overlapping_load_path_keeps_freeze_and_skips_norm_and_gate_reinit() -> None:
    model = _make_model()
    net_layers = _regular_net(model).language_model.model.layers
    target_norm = _layer_weight(net_layers[6])
    target_mlp = _layer_mlp(net_layers[6])
    target_norm.data.fill_(3.25)
    target_norm.grad = torch.ones_like(target_norm)
    trained_gate = torch.full_like(target_mlp.gate.weight, -0.25)
    trained_bias = torch.full_like(target_mlp.expert_bias, -0.03)
    target_mlp.gate.weight.data.copy_(trained_gate)
    target_mlp.expert_bias.copy_(trained_bias)
    norm_before = target_norm.detach().clone()

    resumed_path = "s3://bucket/shared_run_root/checkpoints/iter_000405504"
    callback = PostAttentionNormWarmStart(
        target_layer=6,
        neighbor_layers=(5, 7),
        freeze=True,
        reinit_gate=True,
        gate_init_seed=123,
    )
    callback.config = SimpleNamespace(  # type: ignore[assignment]
        checkpoint=SimpleNamespace(
            load_path="shared_run_root",
            load_from_object_store=SimpleNamespace(enabled=True, bucket="bucket"),
        )
    )
    callback.trainer = SimpleNamespace(  # type: ignore[assignment]
        checkpointer=SimpleNamespace(resumed_checkpoint_path=resumed_path),
    )

    callback.on_load_checkpoint_end(model, iteration=405_504, checkpoint_path=resumed_path)
    callback.on_train_start(model, iteration=405_504)

    assert target_norm.requires_grad is False
    assert target_norm.grad is None
    torch.testing.assert_close(target_norm, norm_before, rtol=0, atol=0)
    torch.testing.assert_close(target_mlp.gate.weight, trained_gate, rtol=0, atol=0)
    torch.testing.assert_close(target_mlp.expert_bias, trained_bias, rtol=0, atol=0)


@pytest.mark.parametrize(
    "checkpoint_path,iteration",
    [
        ("s3://bucket/v4/checkpoints/iter_000385408", 385_408),
        ("s3://bucket/v1p8_new/checkpoints/iter_000385408", 385_408),
        ("s3://bucket/v1p8/checkpoints/iter_123", 123),
        ("s3://bucket/v1p8/checkpoints/iter_000382208/extra", 382_208),
        (None, 0),
    ],
)
def test_warm_start_leaves_same_job_resume_and_scratch_untouched(checkpoint_path: str | None, iteration: int) -> None:
    model = _make_model()
    before_net = _layer_weight(_regular_net(model).language_model.model.layers[6]).detach().clone()  # [C]

    callback = PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 7))
    callback.config = SimpleNamespace(  # type: ignore[assignment]
        checkpoint=SimpleNamespace(
            load_path="v1p8",
            load_from_object_store=SimpleNamespace(enabled=True, bucket="bucket"),
        )
    )
    callback.on_load_checkpoint_end(model, iteration=iteration, checkpoint_path=checkpoint_path)

    torch.testing.assert_close(
        _layer_weight(_regular_net(model).language_model.model.layers[6]),
        before_net,
        rtol=0,
        atol=0,
    )


def test_freeze_disables_grad_only_for_target_post_attention_norm() -> None:
    model = _make_model()
    net_layers = _regular_net(model).language_model.model.layers
    target = _layer_weight(net_layers[6])  # [C]
    target.grad = torch.ones_like(target)  # [C]

    default_callback = PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 7))
    default_callback.on_train_start(model, iteration=382_208)
    assert target.requires_grad is True
    assert target.grad is not None

    freeze_callback = PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 7), freeze=True)
    freeze_callback.on_train_start(model, iteration=385_408)
    assert target.requires_grad is False
    assert target.grad is None
    assert _layer_weight(net_layers[5]).requires_grad
    assert _layer_weight(net_layers[6], "input_layernorm_moe_gen").requires_grad
    assert _layer_weight(model.net_ema.language_model.model.layers[6]).requires_grad


def test_freeze_still_applies_on_same_job_resume_without_reinitializing() -> None:
    model = _make_model()
    net_layers = _regular_net(model).language_model.model.layers
    target = _layer_weight(net_layers[6])
    target.data.fill_(3.5)
    target.grad = torch.ones_like(target)
    before = target.detach().clone()

    callback = PostAttentionNormWarmStart(
        target_layer=6,
        neighbor_layers=(5, 7),
        source_checkpoint="s3://bucket/donor/checkpoints/iter_000401152",
        freeze=True,
        reinit_gate=True,
    )
    callback.on_load_checkpoint_end(
        model,
        iteration=405_504,
        checkpoint_path="s3://bucket/same_job/checkpoints/iter_000405504",
    )
    callback.on_train_start(model, iteration=405_504)

    torch.testing.assert_close(target, before, rtol=0, atol=0)
    assert target.requires_grad is False
    assert target.grad is None


def test_constructor_validation_and_source_checkpoint_resolution() -> None:
    with pytest.raises(ValueError, match="neighbor_layers must not be empty"):
        PostAttentionNormWarmStart(target_layer=6, neighbor_layers=())
    with pytest.raises(ValueError, match="target_layer 6 must not appear in neighbor_layers"):
        PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 6, 7))
    with pytest.raises(ValueError, match="gate_init_std must be positive"):
        PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 7), gate_init_std=0.0)
    with pytest.raises(ValueError, match="gate_init_std must be positive"):
        PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 7), gate_init_std=-0.01)

    callback = PostAttentionNormWarmStart(
        target_layer=6,
        neighbor_layers=[5, 7],
        source_checkpoint="/local/run/checkpoints/iter_000382208/",
    )
    assert callback.source_checkpoint == "/local/run/checkpoints/iter_000382208"
    assert callback.neighbor_layers == (5, 7)
    assert callback.freeze is False
    assert callback.reinit_gate is False
    assert callback.gate_init_std == 0.001
    assert callback.gate_init_seed == 0
    assert callback._expected_warm_start_path() == "/local/run/checkpoints/iter_000382208"

    # Without explicit source_checkpoint or config.checkpoint.load_path, resolution returns None and is a no-op.
    no_cfg_callback = PostAttentionNormWarmStart(target_layer=6, neighbor_layers=(5, 7))
    assert no_cfg_callback._expected_warm_start_path() is None
    model = _make_model()
    before = _layer_weight(_regular_net(model).language_model.model.layers[6]).detach().clone()
    no_cfg_callback.on_load_checkpoint_end(model, checkpoint_path="/local/run/checkpoints/iter_000382208")
    torch.testing.assert_close(
        _layer_weight(_regular_net(model).language_model.model.layers[6]), before, rtol=0, atol=0
    )

    # Local filesystem load_path with object store disabled does not prepend s3://.
    no_cfg_callback.config = SimpleNamespace(  # type: ignore[assignment]
        checkpoint=SimpleNamespace(
            load_path="/local/run/",
            load_from_object_store=SimpleNamespace(enabled=False, bucket="unused"),
        )
    )
    assert no_cfg_callback._expected_warm_start_path() == "/local/run"
    no_cfg_callback.on_load_checkpoint_end(model, checkpoint_path="/local/run/checkpoints/iter_000382208")
    expected = 0.5 * (
        _layer_weight(_regular_net(model).language_model.model.layers[5]).detach()
        + _layer_weight(_regular_net(model).language_model.model.layers[7]).detach()
    )
    torch.testing.assert_close(_layer_weight(_regular_net(model).language_model.model.layers[6]), expected)


def test_freeze_runs_before_ddp_in_optimizer_init_and_checkpoint_load() -> None:
    # 1) Fresh run (no checkpoint load): on_optimizer_init_end freezes target norm before DDP wraps the pipeline.
    fresh_model = _make_model()
    fresh_target = _layer_weight(_regular_net(fresh_model).language_model.model.layers[6])
    fresh_target.grad = torch.ones_like(fresh_target)
    fresh_cb = PostAttentionNormWarmStart(
        target_layer=6,
        neighbor_layers=(5, 7),
        source_checkpoint="s3://bucket/source/iter_000382208",
        freeze=True,
    )
    fresh_cb.trainer = SimpleNamespace(executor=SimpleNamespace(pipeline=fresh_model))  # type: ignore[assignment]
    fresh_cb.on_optimizer_init_end()
    assert not fresh_target.requires_grad
    assert fresh_target.grad is None
    assert _layer_weight(_regular_net(fresh_model).language_model.model.layers[5]).requires_grad

    # 2) Same-job resume (non-matching checkpoint): on_load_checkpoint_end still freezes before DDP wraps the pipeline.
    resumed_model = _make_model()
    resumed_target = _layer_weight(_regular_net(resumed_model).language_model.model.layers[6])
    resumed_target.grad = torch.ones_like(resumed_target)
    resumed_cb = PostAttentionNormWarmStart(
        target_layer=6,
        neighbor_layers=(5, 7),
        source_checkpoint="s3://bucket/source/iter_000382208",
        freeze=True,
    )
    resumed_cb.on_load_checkpoint_end(
        resumed_model,
        iteration=390_000,
        checkpoint_path="s3://bucket/current_job/checkpoints/iter_000390000",
    )
    assert not resumed_target.requires_grad
    assert resumed_target.grad is None
