# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Portable checks for the Hopper MegaMoE backend and reordering loaded routed experts into its row order.

Real CPU DTensors and safetensors snapshots exercise backend selection, the reorder gate
and shard ownership without claiming kernel coverage; ``flash_infer_hopper_gpu_test.py``
runs the actual kernel, alone and under fully_shard. The published-network helpers here
are shared with it.
"""

import sys
from collections.abc import Iterator
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot, load_diffusers_weights
from cosmos_framework.model.reasoner.qwen3_vl_moe import moe
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeTextConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import flash_infer_hopper
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import (
    BackendUnavailable,
    MoEBackendConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer_hopper import (
    HopperRuntime,
    HopperWorkspace,
    interleave_gate_up,
    view_weights,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import (
    MoEExperts,
    configure_moe,
)
from cosmos_framework.parallelism.strategies.expert_parallel import (
    ExpertParallelTransport,
    install_transport,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU, pytest.mark.no_xdist]

PUBLISHED_PREFIX = "language_model.model."  # checkpoint "layers.N..." keys map under this network prefix


class PublishedLayer(nn.Module):
    """One decoder layer's routed experts, compiled and sharded as a unit like a production block."""

    mlp: nn.Module

    def __init__(self, experts: nn.Module) -> None:
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.experts = experts

    def forward(
        self,
        x: torch.Tensor,  # [T,D]
        scores: torch.Tensor,  # [T,K]
        ids: torch.Tensor,  # [T,K]
        counts: torch.Tensor,  # [E]
        mask: torch.Tensor | None = None,  # [T]
    ) -> torch.Tensor:  # [T,D]
        return self.mlp.experts(x, scores, ids, counts, mask)  # [T,D]


class PublishedExperts(nn.Module):
    """Experts at their published-network paths, language_model.model.layers.N.mlp.experts."""

    language_model: nn.Module

    def __init__(self, experts: list[nn.Module]) -> None:
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.layers = nn.ModuleList(PublishedLayer(module) for module in experts)

    @property
    def layers(self) -> nn.ModuleList:
        return self.language_model.model.layers

    def forward(
        self,
        x: torch.Tensor,  # [T,D]
        scores: torch.Tensor,  # [T,K]
        ids: torch.Tensor,  # [T,K]
        counts: torch.Tensor,  # [E]
        mask: torch.Tensor | None = None,  # [T]
    ) -> torch.Tensor:  # [T,D]
        for layer in self.layers:
            x = layer(x, scores, ids, counts, mask)  # [T,D]
        return x  # [T,D]


_SHARD = "transformer/experts.safetensors"


def published_snapshot(path: Path, names: list[str]) -> DiffusersSnapshot:
    """Describe a snapshot that ``write_snapshot`` published at ``path`` for these network keys."""
    return DiffusersSnapshot(path, {}, {}, {}, {name.removeprefix(PUBLISHED_PREFIX): _SHARD for name in names})


def write_snapshot(path: Path, weights: dict[str, torch.Tensor], *, legacy: bool = False) -> DiffusersSnapshot:
    """Publish full canonical weights as one shard, optionally in the transposed pre-output-first layout."""
    tensors = {
        name.removeprefix(PUBLISHED_PREFIX): (weight.mT if legacy else weight).contiguous().cpu()
        for name, weight in weights.items()
    }
    (path / "transformer").mkdir(parents=True, exist_ok=True)
    save_file(tensors, path / _SHARD)
    return published_snapshot(path, list(weights))


def _refuse_hardware_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_query(*args: object, **kwargs: object) -> object:
        raise AssertionError("Model construction must not query the GPU")

    monkeypatch.setattr(torch.cuda, "is_available", unexpected_query)
    monkeypatch.setattr(torch.cuda, "get_device_capability", unexpected_query)


def test_factory_builds_native_experts_without_querying_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # Training builds experts through this factory too, so it stays native unless configured.
    _refuse_hardware_queries(monkeypatch)
    config = Qwen3VLMoeTextConfig(hidden_size=256, moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2)
    experts = moe.create_text_experts(config)
    assert isinstance(experts, MoEExperts)
    assert experts.backend_config.backend == "native"


def test_automatic_preparation_never_tries_hopper(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even on an SM90 device, auto keeps the established order; Hopper MegaMoE is only an explicit loader choice.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    module = MoEExperts(16, 8, 4, 2, backend_config=MoEBackendConfig("auto")).eval()
    module.init_weights(torch.device("cpu"))
    # CPU parameters fail every candidate's common check, so the recorded reasons list each one tried, in order.
    assert module.prepare(4) == "native"
    assert module.fallback_reason is not None
    tried = [reason.split(":")[0] for reason in module.fallback_reason.split("; ")]
    assert tried == ["deep_gemm", "flash_infer_cutedsl", "flash_infer_cutlass"]


def test_unreordered_hopper_experts_raise_instead_of_packing() -> None:
    # Without the loader's in-place reorder there is no Hopper copy to build, so an explicit choice fails loudly.
    module = MoEExperts(256, 64, 4, 2, backend_config=MoEBackendConfig("flash_infer_hopper_mega_moe"))
    module.to(dtype=torch.bfloat16).eval()
    module.init_weights(torch.device("cpu"))
    with pytest.raises(BackendUnavailable, match="inference loader reordered"):
        module.prepare(7)
    x, scores, ids, counts = _routes(7)  # [T,D], 2x[T,K], [E]
    with torch.no_grad(), pytest.raises(BackendUnavailable, match="inference loader reordered"):
        module(x, scores, ids, counts)


@pytest.mark.parametrize("sdk", [None, "4.6.0.dev0", "4.6.2"])
def test_reject_incompatible_sdk_before_importing_optional_kernel(
    sdk: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setenv("MEGA_NO_DIST", "1")

    def package_version(package: str) -> str:
        assert package == "nvidia-cutlass-dsl"
        if sdk is None:
            raise PackageNotFoundError(package)
        return sdk

    monkeypatch.setattr(flash_infer_hopper, "version", package_version)
    with pytest.raises(BackendUnavailable, match="nvidia-cutlass-dsl>=4.8.0"):
        flash_infer_hopper.validate_backend(torch.device("cuda"), 4096, 1536, num_experts=128, top_k=8)


_HOPPER = MoEBackendConfig("flash_infer_hopper_mega_moe")


def _experts(model: nn.Module) -> list[MoEExperts]:
    return [module for module in model.modules() if isinstance(module, MoEExperts)]


def _reconfigure(model: nn.Module, *, use_cuda_graphs: bool = False) -> list[MoEExperts]:
    """Reapply every expert's configured backend, as the inference loaders do; return the reordered experts."""
    return [
        module
        for module in _experts(model)
        if module.reconfigure_moe_backend(module.backend_config, use_cuda_graphs=use_cuda_graphs)
    ]


def _canonical(model: nn.Module) -> dict[str, torch.Tensor]:  # network key -> full [E,2I,D] / [E,D,I]
    generator = torch.Generator().manual_seed(0)
    return {
        name: torch.randn(parameter.shape, generator=generator).to(torch.bfloat16)
        for name, parameter in model.named_parameters()
    }


def _local(parameter: torch.Tensor) -> torch.Tensor:  # logical [E,...] -> local [E/shards,...]
    return parameter.to_local() if isinstance(parameter, DTensor) else parameter


def _allow_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flash_infer_hopper, "validate_loaded_layout", lambda *args, **kwargs: None)


def _routes(tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn(tokens, 256, dtype=torch.bfloat16)  # [T,D]
    scores = torch.full((tokens, 2), 0.5)  # [T,K] fp32, as the routers produce them
    ids = torch.tensor([[0, 1]]).expand(tokens, -1)  # [T,K]
    counts = torch.tensor([tokens, tokens, 0, 0], dtype=torch.int32)  # [E]
    return x, scores, ids, counts


def test_shared_runtime_reuses_tower_workspaces_and_current_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[int] = []
    live: set[int] = set()
    released: list[int] = []

    class Workspace:
        tokens: int

        def __init__(self, w1: torch.Tensor, w2: torch.Tensor, tokens: int, top_k: int) -> None:  # [E,D,2I], [E,I,D]
            self.tokens = tokens
            created.append(tokens)
            live.add(tokens)
            assert len(live) <= 3

        def forward(
            self, w1: torch.Tensor, w2: torch.Tensor, x: torch.Tensor, scores: torch.Tensor, ids: torch.Tensor
        ) -> torch.Tensor:  # weights [E,D,2I]/[E,I,D], x [T,D], routes [T,K]; returns [T,D]
            assert not w1.requires_grad and not w2.requires_grad
            return x + w1.mean() + w2.mean()  # [T,D], read this invocation's gathered weights

        def close(self) -> None:
            live.remove(self.tokens)
            released.append(self.tokens)

    stream = object()
    monkeypatch.setattr(flash_infer_hopper, "HopperWorkspace", Workspace)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    runtime = HopperRuntime(1)
    gate = nn.Parameter(torch.ones(2, 128, 256, dtype=torch.bfloat16))  # [E,2I,D], kernel-ordered stand-in
    down = nn.Parameter(torch.ones(2, 256, 64, dtype=torch.bfloat16))  # [E,D,I]
    with torch.no_grad():
        for tokens in (3, 7, 11, 3, 7, 11, 13, 7):
            gate.add_(1)  # [E,2I,D], simulate newly materialized values with matching geometry
            x = torch.zeros(tokens, 256, dtype=torch.bfloat16)  # [T,D]
            scores = torch.ones(tokens, 1)  # [T,K]
            ids = torch.zeros(tokens, 1, dtype=torch.int64)  # [T,K]
            actual = runtime.forward(gate, down, x, scores, ids)  # [T,D]
            torch.testing.assert_close(actual, x + gate.mean() + down.mean(), rtol=0, atol=0)
    assert created == [3, 7, 11, 13]
    assert released == [3]
    runtime.close()
    runtime.close()
    assert not live


def test_kernel_views_detach_fsdp_parameters_without_copying_storage() -> None:
    gate = nn.Parameter(torch.randn(8, 256, 256, dtype=torch.bfloat16))  # [E,2I,D], kernel-ordered stand-in
    down = nn.Parameter(torch.randn(8, 256, 128, dtype=torch.bfloat16))  # [E,D,I]
    with torch.no_grad():
        w1, w2 = view_weights(gate, down)  # [E,D,2I], [E,I,D], K-major
    assert gate.requires_grad and down.requires_grad
    assert not w1.requires_grad and not w2.requires_grad
    assert w1.data_ptr() == gate.data_ptr() and w2.data_ptr() == down.data_ptr()
    assert w1.stride(1) == w2.stride(1) == 1


def test_interleave_matches_kernel_row_order_and_commutes_with_expert_sharding() -> None:
    bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).reshape(8, 64, 128)  # [E,2I,D]
    weight = bits.view(torch.bfloat16)  # [E,2I,D], includes signed zero/NaNs/infinities
    packed = interleave_gate_up(weight)  # [E,2I,D], [gate8,up8] groups
    shards = [interleave_gate_up(shard) for shard in weight.chunk(4, dim=0)]  # 4x[E/4,2I,D]
    assert torch.equal(torch.cat(shards).view(torch.int16), packed.view(torch.int16))
    # Independent row oracle: gate0..7, up0..7, gate8..15, up8..15.
    rows = [
        weight[:, base + offset, :]
        for base in range(0, weight.shape[1] // 2, 8)
        for half in (0, weight.shape[1] // 2)
        for offset in range(half, half + 8)
    ]  # 2I x [E,D]
    expected = torch.stack(rows, dim=1)  # [E,2I,D]
    assert torch.equal(packed.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize(
    "knob,value", [("in_kernel_fc2_reduce", True), ("generate_c", True), ("apply_topk_in_fc1", False)]
)
def test_unsupported_cached_contract_releases_allocated_scratch(
    monkeypatch: pytest.MonkeyPatch, knob: str, value: bool
) -> None:
    config = SimpleNamespace(in_kernel_fc2_reduce=False, generate_c=False, apply_topk_in_fc1=True)
    setattr(config, knob, value)
    released = []
    buffer = SimpleNamespace(_frontend=SimpleNamespace(config=config), destroy=lambda: released.append(True))
    api = SimpleNamespace(
        MegaMoEHopperBf16Frontend=None,
        MegaMoEHopperBf16Inputs=None,
        get_symm_buffer_for_hopper_bf16_mega_moe=lambda *args, **kwargs: buffer,
    )
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel", api)
    w1 = torch.empty(2, 256, 128, dtype=torch.bfloat16)  # [E,D,2I]
    w2 = torch.empty(2, 64, 256, dtype=torch.bfloat16)  # [E,I,D]
    with pytest.raises(BackendUnavailable, match="cache must keep"):
        HopperWorkspace(w1, w2, 65, 1)
    assert released == [True]


@pytest.fixture
def sharded_model(tmp_path: Path) -> Iterator[nn.Module]:
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        modules = []
        for _ in range(2):
            module = MoEExperts(256, 64, 4, 2, backend_config=_HOPPER)
            module.to(dtype=torch.bfloat16).eval()
            module.init_weights(torch.device("cpu"))
            for name, parameter in list(module.named_parameters()):
                sharded = distribute_tensor(parameter.detach(), mesh, [Shard(0)])  # [E,2I,D] or [E,D,I], DTensor
                setattr(module, name, nn.Parameter(sharded, requires_grad=False))
            modules.append(module)
        yield PublishedExperts(modules)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("legacy", [False, True], ids=["output_first", "legacy_layout"])
def test_canonical_load_then_reorder_moves_only_selected_experts_to_kernel_row_order(
    sharded_model: nn.Module, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    # Both checkpoint formats load canonical rows; each rank then reorders only its local expert shard.
    _allow_cpu(monkeypatch)
    hopper, native_experts = _experts(sharded_model)
    configure_moe(native_experts, MoEBackendConfig("native"))
    weights = _canonical(sharded_model)
    snapshot = write_snapshot(tmp_path / "snapshot", weights, legacy=legacy)
    with torch.no_grad():
        for parameter in sharded_model.parameters():
            _local(parameter).fill_(float("nan"))  # every loaded value must come from the checkpoint
    assert load_diffusers_weights(sharded_model, snapshot) == frozenset(weights)
    assert _reconfigure(sharded_model) == [hopper]
    for name, parameter in sharded_model.named_parameters():
        expected = weights[name]  # [E,2I,D] or [E,D,I]
        if name == "language_model.model.layers.0.mlp.experts.gate_up_proj":
            expected = interleave_gate_up(expected)  # [E,2I,D], [gate8,up8] groups
        assert torch.equal(_local(parameter).view(torch.int16), expected.view(torch.int16)), name
    assert isinstance(hopper._hopper, HopperRuntime) and native_experts._hopper is None
    with pytest.raises(RuntimeError, match="already holds Hopper rows"):
        hopper.reconfigure_moe_backend(_HOPPER)  # a second permutation would scramble the rows


def test_equal_expert_geometries_share_one_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow_cpu(monkeypatch)
    first, second, other = (MoEExperts(256, 64, 4, 2), MoEExperts(256, 64, 4, 2), MoEExperts(256, 128, 4, 2))
    assert all(module.eval().reconfigure_moe_backend(_HOPPER) for module in (first, second, other))
    assert isinstance(first._hopper, HopperRuntime)
    assert first._hopper is second._hopper and other._hopper is not first._hopper


def test_cpu_parameters_are_rejected_before_reordering(sharded_model: nn.Module) -> None:
    with pytest.raises(BackendUnavailable, match="CUDA BF16"):
        _reconfigure(sharded_model)
    assert all(module._hopper is None for module in _experts(sharded_model))


@pytest.mark.parametrize("failure", ["missing", "unsupported", "cuda_graphs"])
def test_hopper_raises_instead_of_falling_back(
    sharded_model: nn.Module, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def validate(*args: Any, **kwargs: Any) -> None:
        if failure == "missing":
            raise ImportError("Optional Hopper backend missing")
        if failure == "unsupported":
            raise BackendUnavailable("Unsupported Hopper SDK")

    monkeypatch.setattr(flash_infer_hopper, "validate_loaded_layout", validate)
    with pytest.raises((ImportError, BackendUnavailable)):
        _reconfigure(sharded_model, use_cuda_graphs=failure == "cuda_graphs")


def test_expert_parallel_experts_are_never_reordered(sharded_model: nn.Module, monkeypatch: pytest.MonkeyPatch) -> None:
    # Expert parallelism switches the experts to their expert-parallel class (``install_transport``) and keeps expert
    # shards local through forward, so their rows must stay canonical for that native path even though the shards are
    # on dim 0. The loaders install EP before they apply the requested backend.
    _allow_cpu(monkeypatch)
    expert_parallel, local = _experts(sharded_model)
    install_transport(expert_parallel, ExpertParallelTransport(expert_parallel.gate_up_proj.device_mesh))
    with pytest.raises(BackendUnavailable, match="Expert parallelism requires the native MoE backend"):
        expert_parallel.reconfigure_moe_backend(_HOPPER)
    assert expert_parallel._hopper is None
    assert local.reconfigure_moe_backend(_HOPPER)  # control: the same expert geometry passes without the transport


def test_only_inference_hopper_experts_are_reordered(sharded_model: nn.Module, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Unselected experts must not query the optional backend")

    monkeypatch.setattr(flash_infer_hopper, "validate_loaded_layout", unexpected)
    imports = {name for name in sys.modules if name.startswith(("flashinfer", "deep_gemm"))}
    for config in (
        MoEBackendConfig("native"),
        MoEBackendConfig("auto"),  # automatic selection never chooses Hopper MegaMoE
        MoEBackendConfig("deep_gemm"),
        MoEBackendConfig("flash_infer_cutedsl"),
        MoEBackendConfig("flash_infer_cutlass"),
        MoEBackendConfig("flash_infer_cutlass", "nvfp4"),
    ):
        configure_moe(sharded_model, config)
        assert _reconfigure(sharded_model) == []
    configure_moe(sharded_model, _HOPPER)
    sharded_model.train()
    assert _reconfigure(sharded_model) == []
    assert {name for name in sys.modules if name.startswith(("flashinfer", "deep_gemm"))} == imports


@pytest.fixture
def hopper_cache(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, object]], Mock]:
    """Stub optional CUDA imports; keep backend cache validation and loader selection real."""
    entries: list[dict[str, object]] = []
    lookup = Mock(return_value=entries)
    package = "flashinfer.moe_ep.kernel_src.sm90.pull_style_cutedsl_megakernel"
    monkeypatch.setitem(sys.modules, package, SimpleNamespace(MegaMoEHopperBf16Frontend=object()))
    monkeypatch.setitem(
        sys.modules,
        f"{package}.shim.hopper_bf16",
        SimpleNamespace(BF16_KNOB_CACHE_DTYPE="bf16", BF16_KNOB_CACHE_SCALE_MODE="none"),
    )
    monkeypatch.setitem(sys.modules, f"{package}.shim.knob_cache", SimpleNamespace(_matching_entries=lookup))
    monkeypatch.setenv("MEGA_NO_DIST", "1")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA H200")
    monkeypatch.setattr(flash_infer_hopper, "version", lambda package: "4.8.0")

    def validate(gate_up_proj: torch.Tensor, down_proj: torch.Tensor, *, activation: str, top_k: int) -> None:
        # CPU tensors exercise ownership; only CUDA device/layout eligibility
        # is substituted so the real optional-dependency/cache preflight runs.
        flash_infer_hopper.validate_backend(
            torch.device("cuda"),
            gate_up_proj.shape[2],
            down_proj.shape[2],
            num_experts=gate_up_proj.shape[0],
            top_k=top_k,
        )

    monkeypatch.setattr(flash_infer_hopper, "validate_loaded_layout", validate)
    return entries, lookup


@pytest.mark.parametrize(
    "knob,value", [("in_kernel_fc2_reduce", True), ("generate_c", True), ("apply_topk_in_fc1", False)]
)
def test_incompatible_cached_bucket_is_rejected_before_reordering(
    sharded_model: nn.Module,
    hopper_cache: tuple[list[dict[str, object]], Mock],
    knob: str,
    value: bool,
) -> None:
    entries, lookup = hopper_cache
    # A compatible first shape must not hide an incompatible later request.
    entries.extend([{"max_tokens": 65, "knobs": {}}, {"max_tokens": 44161, "knobs": {knob: value}}])
    with pytest.raises(BackendUnavailable, match="cache must keep"):
        _reconfigure(sharded_model)
    assert lookup.call_args.kwargs == {
        "dtype": "bf16",
        "fp8_scale_mode": "none",
        "world_size": 1,
        "hidden": 256,
        "intermediate": 64,
        "num_experts": 4,
        "topk": 2,
        "max_tokens": 0,
        "device": "NVIDIA H200",
    }


@pytest.mark.parametrize("cached", [False, True])
def test_missing_or_compatible_cache_allows_selection(
    sharded_model: nn.Module, hopper_cache: tuple[list[dict[str, object]], Mock], cached: bool
) -> None:
    entries, _ = hopper_cache
    if cached:
        entries.append({"max_tokens": 44161, "knobs": {"in_kernel_fc2_reduce": False, "apply_topk_in_fc1": True}})
    assert _reconfigure(sharded_model) == _experts(sharded_model)


def test_automatic_experts_on_hopper_stay_canonical_and_run_native(
    hopper_cache: tuple[list[dict[str, object]], Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fixture makes the Hopper dependencies and an SM90 device look available; auto still never selects them.
    module = MoEExperts(256, 64, 4, 2, backend_config=MoEBackendConfig("auto"))
    module.to(dtype=torch.bfloat16).eval()
    module.init_weights(torch.device("cpu"))
    reference = MoEExperts(256, 64, 4, 2).to(dtype=torch.bfloat16).eval()
    reference.load_state_dict(module.state_dict())
    workspace = Mock(side_effect=AssertionError("Native fallback must not allocate Hopper scratch"))
    monkeypatch.setattr(flash_infer_hopper, "HopperWorkspace", workspace)
    assert not module.reconfigure_moe_backend(module.backend_config)
    x, scores, ids, counts = _routes(7)  # [T,D], 2x[T,K], [E]
    with torch.no_grad():
        torch.testing.assert_close(module(x, scores, ids, counts), reference(x, scores, ids, counts), rtol=0, atol=0)
    assert module.selected_backend == "native" and module._hopper is None
    workspace.assert_not_called()


def test_reordered_rows_never_reach_native_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _allow_cpu(monkeypatch)
    module = MoEExperts(256, 64, 4, 2, backend_config=_HOPPER)
    model = PublishedExperts([module.to(dtype=torch.bfloat16).eval()]).requires_grad_(False)
    load_diffusers_weights(model, write_snapshot(tmp_path, _canonical(model)))
    assert _reconfigure(model) == [module]
    x, scores, ids, counts = _routes(7)  # [T,D], 2x[T,K], [E]
    with pytest.raises(ValueError, match="workspace lazily"):
        module.prepare(7)
    with pytest.raises(RuntimeError, match="inference-only"):
        module(x.detach().requires_grad_(), scores, ids, counts)
    module.train()
    with torch.no_grad(), pytest.raises(RuntimeError, match="inference-only"):
        module(x, scores, ids, counts)
    module.eval()
    with torch.no_grad():
        assert module(x[:0], scores[:0], ids[:0], counts).shape == (0, 256)
        module.backend_config = MoEBackendConfig("native")
        with pytest.raises(RuntimeError, match="backend or precision"):
            module(x, scores, ids, counts)
        module.backend_config = _HOPPER
    model.to(dtype=torch.float32).to(dtype=torch.bfloat16)  # casts keep the reordered rows and their mark
    assert module._hopper is not None


def test_init_weights_clears_the_hopper_row_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow_cpu(monkeypatch)
    module = MoEExperts(256, 64, 4, 2, backend_config=_HOPPER).to(dtype=torch.bfloat16).eval()
    module.init_weights(torch.device("cpu"))
    assert module.reconfigure_moe_backend(_HOPPER)
    module.init_weights(torch.device("cpu"))  # fresh canonical values, not the kernel's row order
    assert module._hopper is None
    assert module.reconfigure_moe_backend(_HOPPER)  # so the expert can be reordered again


def test_loaded_rows_export_current_weights_as_operator_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU export checks the fullgraph boundary without claiming GPU execution."""
    _allow_cpu(monkeypatch)
    module = MoEExperts(256, 64, 4, 2, backend_config=_HOPPER)
    module.to(dtype=torch.bfloat16).eval()
    module.init_weights(torch.device("cpu"))
    assert module.reconfigure_moe_backend(_HOPPER)
    x, scores, ids, counts = _routes(7)  # [T,D], 2x[T,K], [E]
    with torch.no_grad():
        exported = torch.export.export(module, (x, scores, ids, counts), strict=True)
    calls = [
        node
        for node in exported.graph_module.graph.nodes
        if node.target == torch.ops.cosmos3_moe.flashinfer_hopper_mega_moe_loaded.default
    ]
    assert len(calls) == 1
    for argument, parameter in zip(calls[0].args[:2], module.parameters(), strict=True):
        assert isinstance(argument, torch.fx.Node) and argument.op == "placeholder"
        assert argument.meta["val"].shape == parameter.shape
