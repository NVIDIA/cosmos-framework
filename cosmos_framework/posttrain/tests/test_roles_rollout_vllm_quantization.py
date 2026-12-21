# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Served FP8 rollout weights: engine arguments, derived-parameter coverage and the FP8 packed-QKV witness.

vLLM is not imported here: the cores take the layer records and quantizer as arguments, and the quantizers below
are the per-channel recipe of vLLM 0.30.0's ``Fp8PtpcOnlineLinearMethod`` and its MXFP8 ``_mxfp8_e4m3_quantize_torch``
written in torch.
"""

from __future__ import annotations

import fnmatch
import json
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.roles.rollout import vllm_quantization
from cosmos_framework.posttrain.roles.rollout.vllm_quantization import (
    FP8_IGNORE,
    derived_names,
    engine_arguments,
    fp8_q_witness,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max


def _quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # [N,K] -> ([N,K] fp8, [N,1] fp32)
    scale = (weight.abs().amax(dim=-1, keepdim=True).float() / FP8_MAX).clamp_min(1.0 / (FP8_MAX * 512))
    return (weight.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale


def _mxfp8(weight: torch.Tensor) -> torch.Tensor:  # [N,K] -> [N,K] fp32, quantized to MXFP8 and dequantized
    blocks = weight.float().view(*weight.shape[:-1], -1, 32)  # [N,K/32,32]
    amax = blocks.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)  # [N,K/32]
    descale = torch.exp2((torch.ceil(torch.log2(amax / FP8_MAX)) + 127.0).clamp(0, 254) - 127.0)  # [N,K/32] E8M0
    return ((blocks / descale.unsqueeze(-1)).to(FP8).float() * descale.unsqueeze(-1)).view(weight.shape)


def _mxfp8_projection(q: torch.Tensor, other: torch.Tensor):  # [Q,H], [K+V,H]
    """A live MXFP8 packed-QKV layer: activations and weights quantized per 1x32, FP32 accumulation, BF16 output."""
    weight = _mxfp8(torch.cat([q, other]))  # [Q+K+V,H]
    return lambda x: (_mxfp8(x) @ weight.t()).to(torch.bfloat16)  # [B,H] -> [B,Q+K+V]


def _online_layer(*names: str) -> torch.nn.Module:
    layer = torch.nn.Module()
    layer.quant_method = SimpleNamespace(uses_meta_device=True)
    for name in names:
        layer.register_parameter(name, torch.nn.Parameter(torch.zeros(1), requires_grad=False))
    return layer


def _served_layer(source: torch.Tensor, other_rows: int, pad: int) -> torch.nn.Module:
    """A per-channel FP8 layer as vLLM leaves it: ``[K, N]`` weight, ``[N, 1]`` scale, both padded."""
    rows, width = source.shape
    full = torch.cat([source, torch.randn(other_rows, width, dtype=source.dtype)])  # [N,K]
    weight, scale = _quantize(full)
    padded = torch.zeros(full.shape[0] + pad, width + pad, dtype=FP8)
    padded[: full.shape[0], :width] = weight
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(padded.t(), requires_grad=False)  # [K_pad,N_pad]
    layer.weight_scale = torch.nn.Parameter(torch.cat([scale, torch.ones(pad, 1)]), requires_grad=False)
    return layer


@pytest.mark.parametrize("scheme", ["fp8_per_channel", "mxfp8"])
def test_fp8_engine_arguments_name_the_online_scheme_and_the_bf16_layers(scheme: str) -> None:
    assert engine_arguments("none") == []
    arguments = engine_arguments(scheme)
    assert arguments[:2] == ["--quantization", scheme]
    assert arguments[2] == "--quantization-config"
    assert json.loads(arguments[3]) == {"ignore": list(FP8_IGNORE)}


@pytest.mark.parametrize("scheme", ["fp8", "fp8_per_tensor", "mxfp4", "nvfp4_per_token"])
def test_engine_arguments_refuse_schemes_outside_the_rollout_set(scheme: str) -> None:
    # vLLM's plain fp8 would quantize the MoE router; the other schemes are not qualified for live reload here.
    with pytest.raises(ValueError, match="rollout.quantization must be one of"):
        engine_arguments(scheme)


@pytest.mark.parametrize(
    ("prefix", "ignored"),
    [
        ("language_model.model.layers.3.mlp.gate", True),  # Qwen3-VL-MoE router
        ("model.layers.3.mlp.gate", True),  # Qwen3-MoE router
        ("model.layers.3.mlp.shared_expert_gate", True),
        ("visual.blocks.0.attn.qkv", True),
        ("visual.merger.linear_fc1", True),
        ("language_model.lm_head", True),
        ("lm_head", True),
        ("model.layers.3.mlp.experts", False),
        ("language_model.model.layers.3.self_attn.qkv_proj", False),
        ("model.layers.3.mlp.gate_up_proj", False),
        ("model.layers.3.mlp.gate_proj", False),  # a fused gate_up_proj shard
        ("model.layers.3.self_attn.o_proj", False),
    ],
)
def test_the_ignore_list_keeps_routers_vision_and_head_in_bf16(prefix: str, ignored: bool) -> None:
    # vLLM 0.30.0 matches online-quantization ignore entries with whole-name fnmatch (`should_ignore_layer`).
    assert any(fnmatch.fnmatchcase(prefix, pattern) for pattern in FP8_IGNORE) is ignored


def test_derived_names_are_the_scales_quantization_adds() -> None:
    model = torch.nn.Module()
    model.attn = _online_layer("weight", "weight_scale")
    model.experts = _online_layer("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    model.gate = torch.nn.Linear(2, 2)  # unquantized: never consulted
    recorded = {model.attn: {"weight": None}, model.experts: {"w13_weight": None, "w2_weight": None}}
    assert derived_names(model.named_modules(), recorded.get) == {
        "attn.weight_scale",
        "experts.w13_weight_scale",
        "experts.w2_weight_scale",
    }


def test_derived_names_refuse_an_unrecorded_layer_or_an_unexpected_parameter() -> None:
    layer = _online_layer("weight", "weight_scale")
    with pytest.raises(RuntimeError, match="no recorded checkpoint parameters"):
        derived_names([("attn", layer)], lambda _: None)
    with pytest.raises(RuntimeError, match=r"derives unexpected parameters \['weight_packed'\]"):
        derived_names([("attn", _online_layer("weight", "weight_packed"))], lambda _: {"weight": None})


def test_an_unquantized_model_has_no_derived_names_without_importing_vllm() -> None:
    assert vllm_quantization.vllm_derived_parameter_names(torch.nn.Linear(2, 2)) == set()


@pytest.mark.parametrize("pad", [0, 5])
def test_the_fp8_witness_matches_a_layer_quantized_from_the_published_shard(pad: int) -> None:
    torch.manual_seed(0)
    source = torch.randn(8, 16, dtype=torch.bfloat16)  # [Q_local,H]
    expected, actual = fp8_q_witness(source, _served_layer(source, other_rows=4, pad=pad), _quantize)
    assert torch.equal(expected, actual)


def test_the_fp8_witness_detects_a_stale_or_misplaced_q_shard() -> None:
    torch.manual_seed(0)
    source = torch.randn(8, 16, dtype=torch.bfloat16)
    stale = _served_layer(source * 2, other_rows=4, pad=0)  # FP8 bytes repeat, scales double
    shifted = _served_layer(torch.cat([source[1:], source[:1]]), other_rows=4, pad=0)
    for layer in (stale, shifted):
        expected, actual = fp8_q_witness(source, layer, _quantize)
        assert not torch.equal(expected, actual)


def test_the_fp8_witness_refuses_a_live_layer_that_cannot_hold_the_shard() -> None:
    source = torch.randn(8, 16, dtype=torch.bfloat16)
    narrow = _served_layer(source[:, :8], other_rows=0, pad=0)
    with pytest.raises(ValueError, match="cannot hold the shard"):
        fp8_q_witness(source, narrow, _quantize)


def test_the_functional_witness_passes_the_published_shard_and_fails_a_misplaced_one() -> None:
    from cosmos_framework.posttrain.roles.rollout.vllm_quantization import functional_q_witness, witness_holds

    torch.manual_seed(0)
    source = torch.randn(8, 64, dtype=torch.bfloat16)  # [Q,H]
    other = torch.randn(4, 64, dtype=torch.bfloat16)  # [K+V,H]

    good = functional_q_witness(source, _mxfp8_projection(source, other), _mxfp8)
    # Only the BF16 rounding of the output remains: the ±1 probe passes activation quantization unchanged.
    assert good["kind"] == "functional" and good["relative_error"] < 2.0**-8 and witness_holds(good)
    misplaced = functional_q_witness(source, _mxfp8_projection(torch.cat([source[4:], source[:4]]), other), _mxfp8)
    assert misplaced["relative_error"] > 0.5 and not witness_holds(misplaced)
    assert not witness_holds({**good, "relative_error": float("nan")}) and not witness_holds(None)


def test_the_mxfp8_witness_fails_a_live_shard_one_update_behind() -> None:
    """The live q shard still holds the previous publication: eight diagonal weights moved from 1 to 1.125."""
    from cosmos_framework.posttrain.roles.rollout.vllm_quantization import functional_q_witness, witness_holds

    torch.manual_seed(0)
    previous = torch.randn(8, 64, dtype=torch.bfloat16)  # [Q,H]
    previous[torch.arange(8), torch.arange(8)] = 1.0
    published = previous.clone()
    published[torch.arange(8), torch.arange(8)] = 1.125
    other = torch.randn(4, 64, dtype=torch.bfloat16)  # [K+V,H]
    # Both values are representable, so exactly these eight served FP8 weights differ.
    assert int((_mxfp8(published) != _mxfp8(previous)).sum()) == 8
    stale = functional_q_witness(published, _mxfp8_projection(previous, other), _mxfp8)
    assert not witness_holds(stale)
    assert witness_holds(functional_q_witness(published, _mxfp8_projection(published, other), _mxfp8))


def test_the_exact_witness_still_compares_digests() -> None:
    from cosmos_framework.posttrain.comm.weight_digest import tensor_digest_metadata
    from cosmos_framework.posttrain.roles.rollout.vllm_quantization import witness_holds

    value = tensor_digest_metadata(torch.arange(8, dtype=torch.uint8))
    other = tensor_digest_metadata(torch.arange(1, 9, dtype=torch.uint8))
    assert witness_holds({"expected": value, "actual": value}) and not witness_holds(
        {"expected": value, "actual": other}
    )


def test_only_per_channel_scales_take_the_byte_witness() -> None:
    from cosmos_framework.posttrain.roles.rollout.vllm_quantization import has_per_channel_scales

    per_channel = torch.nn.Module()
    per_channel.weight_scale = torch.nn.Parameter(torch.ones(8, 1), requires_grad=False)
    per_block = torch.nn.Module()
    per_block.weight_scale_inv = torch.nn.Parameter(torch.ones(1, 1), requires_grad=False)
    mx = torch.nn.Module()
    mx.weight_scale = torch.nn.Parameter(torch.ones(8, 2, dtype=torch.uint8), requires_grad=False)
    assert has_per_channel_scales(per_channel)
    assert not has_per_channel_scales(per_block) and not has_per_channel_scales(mx)


def test_routed_experts_capture_is_rebound_after_a_weight_update(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    bound: list[tuple[object, object]] = []
    module = types.ModuleType("vllm.model_executor.layers.fused_moe.routed_experts_capturer")
    module.bind_routed_experts_capturer = lambda model, capturer: bound.append((model, capturer))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    worker = PosttrainWeightExtension()
    model, capturer = torch.nn.Module(), object()
    worker.model_runner = types.SimpleNamespace(get_model=lambda: model, routed_experts_capturer=None)
    assert json.loads(worker.posttrain_rebind_routed_experts()) is False and bound == []
    worker.model_runner.routed_experts_capturer = capturer
    assert json.loads(worker.posttrain_rebind_routed_experts()) is True and bound == [(model, capturer)]


def _runner(buffer: torch.Tensor | None) -> torch.nn.Module:
    runner = torch.nn.Module()
    experts = SimpleNamespace(_routing_replay_buffer=buffer)
    runner._quant_method = SimpleNamespace(moe_kernel=SimpleNamespace(impl=SimpleNamespace(fused_experts=experts)))
    return runner


class _CapturingModel(torch.nn.Module):
    """A served model with one monolithic MoE kernel that owns a routing-replay buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.moe = _runner(torch.zeros(4, 8, dtype=torch.int16))

    def load_weights(self, weights: list) -> set[str]:
        return set()


@pytest.mark.parametrize(
    ("quantization", "capture", "rebind"),
    [(None, True, False), ("mxfp8", True, True), ("fp8_per_channel", True, True), ("mxfp8", False, False)],
    ids=["bf16-capture", "mxfp8-capture", "per-channel-capture", "mxfp8-no-capture"],
)
def test_only_a_quantized_engine_with_capture_keeps_replay_buffers_and_asks_for_a_rebind(
    monkeypatch: pytest.MonkeyPatch, quantization: str | None, capture: bool, rebind: bool
) -> None:
    from cosmos_framework.posttrain.roles.rollout import vllm_weights
    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    monkeypatch.setattr(vllm_weights, "_vllm_routed_expert_owner_names", lambda model: [])
    model = _CapturingModel()
    worker = PosttrainWeightExtension()
    worker.model_runner = SimpleNamespace(
        get_model=lambda: model, routed_experts_capturer=object() if capture else None
    )
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(quantization=quantization))
    assert json.loads(worker.posttrain_capture_loads("fence")) is rebind
    kept = worker._posttrain_replay_buffers
    assert list(kept) == (["moe"] if rebind else [])


@pytest.mark.parametrize("rebind", [False, True], ids=["unquantized", "quantized"])
def test_a_publication_re_binds_routing_capture_only_when_the_engine_asked(rebind: bool) -> None:
    """With ``rollout.quantization=none`` a publication sends the engine the same calls as without FP8 support."""
    from unittest.mock import Mock

    from cosmos_framework.posttrain.roles.rollout.serving.weights import EngineControl, weight_names_digest

    sources = [weight_names_digest(["q"])]
    report = {
        "fence": "update",
        "live": weight_names_digest(["packed_q"]),
        "missing": [],
        "buckets": [(sources[0], weight_names_digest(["packed_q"]))],
    }
    replies = {
        "posttrain_capture_loads": [rebind, rebind],
        "posttrain_weight_receipt": [dict(report, rank=i) for i in range(2)],
    }
    engine = EngineControl("http://127.0.0.1:9", tensor_parallel_size=2)
    engine._native = Mock()
    engine.reset_prefix_cache = Mock()
    engine.rpc = Mock(side_effect=lambda method, *args, **kwargs: replies.get(method, [True, True]))
    try:
        for _ in range(2):  # the choice is made per publication, at its start
            engine.start(False, "update", None)
            engine.finish(2, "update", sources, None)
    finally:
        engine.close()
    methods = [call.args[0] for call in engine.rpc.call_args_list]
    assert methods.count("posttrain_rebind_routed_experts") == (2 if rebind else 0)
    assert methods.count("posttrain_capture_loads") == methods.count("posttrain_weight_receipt") == 2


def test_rebuilt_kernels_take_back_the_replay_buffers_cuda_graphs_captured() -> None:
    from cosmos_framework.posttrain.roles.rollout.vllm_quantization import replay_buffers, restore_replay_buffers

    model = torch.nn.Module()
    model.moe = _runner(torch.zeros(4, 8, dtype=torch.int16))
    model.dense = torch.nn.Linear(2, 2)
    kept = replay_buffers(model)
    assert list(kept) == ["moe"]
    old = kept["moe"]
    model.moe = _runner(torch.zeros(4, 8, dtype=torch.int16))  # layerwise reload rebuilt the kernel and its buffer
    assert restore_replay_buffers(model, kept) == 1
    assert model.moe._quant_method.moe_kernel.impl.fused_experts._routing_replay_buffer is old
    model.moe = _runner(torch.zeros(5, 8, dtype=torch.int16))
    with pytest.raises(RuntimeError, match="changed shape across a reload"):
        restore_replay_buffers(model, kept)


def test_kernels_without_capture_have_no_replay_buffers() -> None:
    from cosmos_framework.posttrain.roles.rollout.vllm_quantization import replay_buffers, restore_replay_buffers

    model = torch.nn.Module()
    model.moe = _runner(None)
    assert replay_buffers(model) == {} and restore_replay_buffers(model, {}) == 0


def _mid_reload_model() -> torch.nn.Module:
    model = torch.nn.Module()
    model.qkv_proj = _online_layer("weight")  # an online FP8 linear method (per-channel, per-block or MXFP8)
    model.qkv_proj.weight.data = torch.zeros(4, 2, dtype=torch.bfloat16)  # layerwise reload's transient buffer
    model.dense = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    model.checkpoint_fp8 = torch.nn.Module()  # an FP8 checkpoint weight without an online method
    model.checkpoint_fp8.weight = torch.nn.Parameter(torch.zeros(4, 2, dtype=FP8), requires_grad=False)
    return model


def test_an_online_fp8_weight_keeps_the_fp8_witness_while_a_reload_holds_a_full_precision_buffer() -> None:
    model = _mid_reload_model()
    assert vllm_quantization.has_fp8_weight(model, "qkv_proj.weight")
    assert not vllm_quantization.has_fp8_weight(model, "dense.weight")
    assert vllm_quantization.has_fp8_weight(model, "checkpoint_fp8.weight")


def test_a_staged_stream_witness_installed_after_start_takes_the_fp8_path() -> None:
    # NIXL (cross-device) publication installs the witness after `start`, i.e. mid-reload.
    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    model = _mid_reload_model()
    worker = SimpleNamespace(_posttrain_model=lambda: model)
    spec = {
        "wire_name": "q",
        "destination_name": "qkv_proj.weight",
        "shape": [4, 2],
        "dtype": "bfloat16",
        "layout": "packed_qkv",
        "packed_part": "q",
    }
    PosttrainWeightExtension.posttrain_set_weight_witness(worker, spec)  # type: ignore[arg-type]
    assert worker._posttrain_fp8_witness is True
    PosttrainWeightExtension.posttrain_set_weight_witness(worker, {**spec, "destination_name": "dense.weight"})  # type: ignore[arg-type]
    assert worker._posttrain_fp8_witness is False


class _ServedQKV(torch.nn.Module):
    """A per-channel FP8 engine model whose ``load_weights`` reports the packed QKV it was given."""

    def __init__(self, layer: torch.nn.Module) -> None:
        super().__init__()
        self.qkv_proj = layer

    def load_weights(self, weights: list) -> set[str]:
        return {"qkv_proj.weight", "qkv_proj.weight_scale"}


def test_the_fp8_witness_releases_the_source_shard_once_its_proof_is_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from cosmos_framework.posttrain.roles.rollout import vllm_weights
    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tensor_model_parallel_world_size = lambda: 1
    distributed.get_tensor_model_parallel_rank = lambda: 0
    monkeypatch.setitem(sys.modules, distributed.__name__, distributed)
    monkeypatch.setattr(vllm_weights, "_vllm_routed_expert_owner_names", lambda model: [])
    monkeypatch.setattr(vllm_quantization, "vllm_fp8_per_channel_quantize", _quantize)
    torch.manual_seed(0)
    source = torch.randn(8, 16, dtype=torch.bfloat16)  # [Q,H]
    model = _ServedQKV(_served_layer(source, other_rows=4, pad=0))
    worker = PosttrainWeightExtension()
    worker.rank = distributed.get_tensor_model_parallel_rank()
    worker.model_runner = SimpleNamespace(get_model=lambda: model, routed_experts_capturer=None)
    spec = {
        "wire_name": "q",
        "destination_name": "qkv_proj.weight",
        "shape": [8, 16],
        "dtype": str(source.dtype),
        "layout": "packed_qkv",
        "packed_part": "q",
    }

    worker.posttrain_capture_loads("update-1", spec)
    model.load_weights([("q", source.clone())])
    assert worker._posttrain_source_q is not None
    first = json.loads(worker.posttrain_weight_receipt())
    assert first["rank"] == worker.rank
    assert vllm_quantization.witness_holds(first["witness"])
    # The proof outlives the BF16 shard: no copy stays on the device through the rollout and training phases.
    assert worker._posttrain_source_q is None
    assert json.loads(worker.posttrain_weight_receipt())["witness"] == first["witness"]

    # The next publication never reuses this proof.
    worker.posttrain_capture_loads("update-2", spec)
    with pytest.raises(RuntimeError, match="never loaded its selected QKV witness"):
        worker.posttrain_weight_witness()
