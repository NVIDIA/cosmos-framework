# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""``checkpoint.load_ema_to_reg`` warm starts through ``DistributedCheckpointer.load``.

Two routes give the regular weights (``net.*``) the checkpoint's EMA weights (``net_ema.*``):

* the model holds an fp32 EMA module (``model.config.ema.enabled=True``, a training warm start):
  both trees are loaded and ``net_ema`` is copied into ``net``;
* the model has no EMA module (``ema.enabled=False``, e.g. a sample-only read): the checkpoint's
  ``net_ema.*`` is read straight into ``net.*`` and no fp32 copy is ever built.

The tests pin that both routes give bitwise-identical regular weights (the EMA values cast to the
regular dtype), that the EMA route keeps an fp32 EMA module, that same-job resume still loads the
regular weights, that both routes refuse (under either ``strict_resume``) a load that would leave every
regular weight at an initial value, that the direct route also refuses a regular weight without an EMA
source, and (on a GPU) that the direct route does not pay for the fp32 copy.
"""

from __future__ import annotations

import gc
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.api import CheckpointException

from cosmos_framework.checkpoint import dcp as dcp_module
from cosmos_framework.configs.core.config import ObjectStoreConfig
from cosmos_framework.model.mot.complementary_kv import ComplementaryKVLinear, pool_kv_heads
from cosmos_framework.model.mot.kv_head_expansion import repeat_kv_heads


class _Net(nn.Module):
    """Stand-in network. The child named ``net`` puts ``net.`` inside a key name (``net.net.weight``)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.lin1 = nn.Linear(width, width)
        self.lin2 = nn.Linear(width, width)
        self.net = nn.Linear(width, width, bias=False)


class _Model(nn.Module):
    """Mirrors the OmniMoT checkpoint layout: ``net.*`` and, when EMA is enabled, an fp32 ``net_ema.*``.

    As in ``MoTPipeline.set_up_model``, the EMA module starts as a copy of the regular one.
    """

    def __init__(
        self,
        width: int,
        reg_dtype: torch.dtype,
        ema: bool,
        device: str = "cpu",
        head: bool = False,
        extra: bool = False,
    ) -> None:
        super().__init__()
        self.net = _Net(width).to(device=device, dtype=reg_dtype)
        if extra:  # A regular weight the checkpoint does not have (net.extra.*).
            self.net.extra = nn.Linear(width, width).to(device=device, dtype=reg_dtype)
        if head:  # A module outside net.*: loaded under its own name on both routes.
            self.head = nn.Linear(width, width).to(device=device, dtype=reg_dtype)
        if ema:
            self.net_ema = _Net(width).to(device=device, dtype=torch.float32)
            if extra:
                self.net_ema.extra = nn.Linear(width, width).to(device=device, dtype=torch.float32)
            self.net_ema.requires_grad_(False)
            self.net_ema.load_state_dict(self.net.state_dict())


def _write_checkpoint(
    directory: Path, width: int, seed: int = 0, head: bool = False, ema: bool = True
) -> dict[str, torch.Tensor]:
    """A training checkpoint (fp32 master ``net`` + fp32 ``net_ema`` with different values); returns its EMA tensors.

    With ``ema=False`` the checkpoint holds only ``net.*`` (a run trained without EMA) and nothing is returned.
    """
    torch.manual_seed(seed)
    model = _Model(width, torch.float32, ema=ema, head=head)
    if not ema:
        dcp.save(model.state_dict(), storage_writer=FileSystemWriter(str(directory / "model")), no_dist=True)
        return {}
    with torch.no_grad():
        for parameter in model.net_ema.parameters():
            parameter.normal_()  # Not bf16-representable, so the cast to the regular dtype is exercised.
    dcp.save(model.state_dict(), storage_writer=FileSystemWriter(str(directory / "model")), no_dist=True)
    return {key: value.clone() for key, value in model.net_ema.state_dict().items()}


def _load(
    monkeypatch: pytest.MonkeyPatch,
    directory: Path,
    model: nn.Module,
    *,
    warm_start: bool = True,
    load_ema_to_reg: bool = True,
    keys_to_skip_loading: list[str] | None = None,
    strict_resume: bool = True,
    kv_init: dict[str, Any] | None = None,
) -> None:
    """Run ``DistributedCheckpointer.load`` for the model component of ``directory`` (single process, local files)."""
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.callbacks = None
    checkpointer.config_checkpoint = SimpleNamespace(
        strict_resume=strict_resume,
        keys_to_skip_loading=keys_to_skip_loading or [],
        dcp_load_dedup=False,
        load_ema_to_reg=load_ema_to_reg,
        kv_init=kv_init,
    )
    source = dcp_module.CheckpointLoadSource(
        path=str(directory), backend_key=None, object_store=ObjectStoreConfig(enabled=False), warm_start=warm_start
    )
    monkeypatch.setattr(checkpointer, "keys_to_resume_during_load", lambda: ({"model"}, source))
    monkeypatch.setattr(checkpointer, "_check_checkpoint_exists", lambda source: None)
    monkeypatch.setattr(checkpointer, "get_storage_reader", lambda path, source: FileSystemReader(path))
    monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)
    checkpointer.load(model)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("reg_dtype", [torch.bfloat16, torch.float32])
def test_direct_ema_read_matches_the_ema_module_route_bitwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reg_dtype: torch.dtype
) -> None:
    ema = _write_checkpoint(tmp_path, width=16)

    with_ema = _Model(16, reg_dtype, ema=True)
    _load(monkeypatch, tmp_path, with_ema)
    without_ema = _Model(16, reg_dtype, ema=False)
    _load(monkeypatch, tmp_path, without_ema)

    assert not hasattr(without_ema, "net_ema")
    for key, expected in ema.items():
        reg_via_module = with_ema.net.state_dict()[key]
        reg_direct = without_ema.net.state_dict()[key]
        assert reg_direct.dtype == reg_via_module.dtype == reg_dtype
        assert torch.equal(reg_direct, expected.to(reg_dtype)), key
        assert torch.equal(reg_direct, reg_via_module), key
        # The training route keeps its fp32 EMA module, holding the checkpoint's EMA values exactly.
        assert with_ema.net_ema.state_dict()[key].dtype == torch.float32
        assert torch.equal(with_ema.net_ema.state_dict()[key], expected), key


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("skip", [["net_ema.lin2"], ["net.lin2"], ["lin2"]])
def test_keys_to_skip_loading_act_the_same_on_both_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip: list[str]
) -> None:
    _write_checkpoint(tmp_path, width=8)
    loaded = []
    for ema in (True, False):
        torch.manual_seed(1)  # Same initial weights, so a skipped tensor keeps the same value on both routes.
        model = _Model(8, torch.bfloat16, ema=ema)
        _load(monkeypatch, tmp_path, model, keys_to_skip_loading=skip)
        loaded.append(model.net.state_dict())
    for key in loaded[0]:
        assert torch.equal(loaded[0][key], loaded[1][key]), key


@pytest.mark.L0
@pytest.mark.CPU
def test_same_job_resume_without_ema_module_loads_the_regular_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EMA weights are only taken on a warm start (load_path); resuming the same job keeps its own net.*."""
    _write_checkpoint(tmp_path, width=8)
    reg = FileSystemReader(str(tmp_path / "model"))
    expected = {key: torch.empty_like(value) for key, value in _Model(8, torch.float32, ema=False).state_dict().items()}
    dcp.load(expected, storage_reader=reg, no_dist=True)

    model = _Model(8, torch.float32, ema=False)
    _load(monkeypatch, tmp_path, model, warm_start=False)
    for key, value in model.state_dict().items():
        assert torch.equal(value, expected[key]), key


@pytest.mark.L0
@pytest.mark.CPU
def test_keys_outside_net_load_as_themselves_on_both_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_checkpoint(tmp_path, width=8, head=True)
    expected = {"head.weight": torch.empty(8, 8), "head.bias": torch.empty(8)}
    dcp.load(expected, storage_reader=FileSystemReader(str(tmp_path / "model")), no_dist=True)
    loaded = []
    for ema in (True, False):
        model = _Model(8, torch.bfloat16, ema=ema, head=True)
        _load(monkeypatch, tmp_path, model)
        loaded.append(model.state_dict())
        for key, value in expected.items():
            assert torch.equal(model.state_dict()[key], value.to(torch.bfloat16)), key
    for key in loaded[1]:
        assert torch.equal(loaded[0][key], loaded[1][key]), key


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("strict_resume", [True, False])
def test_ema_read_rejects_a_checkpoint_without_ema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict_resume: bool, ema: bool
) -> None:
    """A checkpoint saved without EMA has nothing to read: fail instead of ending at the initial weights.

    Both routes: the direct read would keep the initial net.*, the EMA-module route would copy its unread
    (initial) net_ema into net.
    """
    _write_checkpoint(tmp_path, width=8, ema=False)
    model = _Model(8, torch.bfloat16, ema=ema)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match=r"has no net_ema\.\* entries \(it was saved without EMA\)"):
        _load(monkeypatch, tmp_path, model, strict_resume=strict_resume)
    for key, value in model.state_dict().items():
        assert torch.equal(value, initial[key]), key


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("strict_resume", [True, False])
def test_ema_read_rejects_skipping_every_ema_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict_resume: bool, ema: bool
) -> None:
    """``keys_to_skip_loading=["net_ema."]`` (as in expPTV305/506) would read no EMA weight, on either route."""
    _write_checkpoint(tmp_path, width=8)
    model = _Model(8, torch.bfloat16, ema=ema)
    with pytest.raises(ValueError, match=r"skips every net_ema\.\* entry"):
        _load(monkeypatch, tmp_path, model, keys_to_skip_loading=["net_ema."], strict_resume=strict_resume)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("strict_resume", [True, False])
def test_direct_ema_read_rejects_a_regular_weight_without_ema_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict_resume: bool
) -> None:
    """A non-skipped net.* weight whose net_ema.* source is absent is named in the error."""
    _write_checkpoint(tmp_path, width=8)
    model = _Model(8, torch.bfloat16, ema=False, extra=True)
    with pytest.raises(ValueError, match=r"no EMA source .*: net_ema\.extra\.weight, net_ema\.extra\.bias\."):
        _load(monkeypatch, tmp_path, model, strict_resume=strict_resume)


@pytest.mark.L0
@pytest.mark.CPU
def test_ema_module_route_keeps_strict_resume_for_a_missing_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unchanged on the EMA-module route: strict_resume decides about a module the checkpoint lacks.

    strict_resume=True fails in DCP; strict_resume=False starts the new module from its initialization
    (the EMA module begins as a copy of net) and takes every other regular weight from the EMA.
    """
    ema = _write_checkpoint(tmp_path, width=8)
    with pytest.raises(CheckpointException):  # DCP's own missing-key error (net.extra.* / net_ema.extra.*).
        _load(monkeypatch, tmp_path, _Model(8, torch.bfloat16, ema=True, extra=True))
    model = _Model(8, torch.bfloat16, ema=True, extra=True)
    initial_extra = {key: value.clone() for key, value in model.net.extra.state_dict().items()}
    _load(monkeypatch, tmp_path, model, strict_resume=False)
    for key, value in model.net.extra.state_dict().items():
        assert torch.equal(value, initial_extra[key]), key
    for key, expected in ema.items():
        assert torch.equal(model.net.state_dict()[key], expected.to(torch.bfloat16)), key


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("strict_resume", [True, False])
def test_ema_read_rejects_when_no_unskipped_target_exists_in_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict_resume: bool, ema: bool
) -> None:
    """Skip every EMA entry the checkpoint has, and leave only a new layer (net_ema.extra.*) unskipped.

    The skip list does not drop every net_ema.* target, but nothing left exists in the checkpoint, so no EMA
    weight would be read. With strict_resume=False on the EMA-module route, DCP used to read zero EMA weights
    and the EMA->reg copy then overwrote the loaded net.* with the module's initial net_ema.
    """
    _write_checkpoint(tmp_path, width=8)
    model = _Model(8, torch.bfloat16, ema=ema, extra=True)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match=r"none of the 2 net_ema\.\* targets left .* exists in"):
        _load(
            monkeypatch,
            tmp_path,
            model,
            keys_to_skip_loading=["net_ema.lin1.", "net_ema.lin2.", "net_ema.net."],
            strict_resume=strict_resume,
        )
    for key, value in model.state_dict().items():
        assert torch.equal(value, initial[key]), key


@pytest.mark.L0
@pytest.mark.CPU
def test_inference_ema_read_rejects_when_no_unskipped_target_exists_in_the_checkpoint(tmp_path: Path) -> None:
    """Same guard on the inference planner: skip lin1/lin2/net, so only absent targets would remain."""
    _write_checkpoint(tmp_path, width=8)
    state_dict = _Model(8, torch.bfloat16, ema=False, extra=True).state_dict()
    planner = dcp_module.CustomLoadPlanner(
        load_ema_to_reg=True, keys_to_skip_loading=["net_ema.lin1.", "net_ema.lin2.", "net_ema.net."]
    )
    with pytest.raises((ValueError, CheckpointException)) as raised:
        dcp.load(state_dict, storage_reader=FileSystemReader(str(tmp_path / "model")), planner=planner, no_dist=True)
    error = raised.value
    if isinstance(error, CheckpointException):  # DCP wraps planner errors per rank.
        error = next(iter(error.failures.values()))
    assert "none of the 2 net_ema.* targets left" in str(error)


@pytest.mark.L0
@pytest.mark.CPU
def test_direct_ema_read_accepts_a_skipped_regular_weight_without_ema_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skipping the missing weight is explicit: it keeps its initial value and the rest load from EMA."""
    ema = _write_checkpoint(tmp_path, width=8)
    model = _Model(8, torch.bfloat16, ema=False, extra=True)
    initial_extra = {key: value.clone() for key, value in model.net.extra.state_dict().items()}
    _load(monkeypatch, tmp_path, model, keys_to_skip_loading=["net_ema.extra."])
    for key, value in model.net.extra.state_dict().items():
        assert torch.equal(value, initial_extra[key]), key
    for key, expected in ema.items():
        assert torch.equal(model.net.state_dict()[key], expected.to(torch.bfloat16)), key


def _inference_ema_load(directory: Path, keys_to_skip_loading: list[str]) -> None:
    """The inference loader's EMA read (``loading._load_model``): a net.*-only model through the EMA planner."""
    state_dict = _Model(8, torch.bfloat16, ema=False).state_dict()
    planner = dcp_module.CustomLoadPlanner(load_ema_to_reg=True, keys_to_skip_loading=keys_to_skip_loading)
    dcp.load(state_dict, storage_reader=FileSystemReader(str(directory / "model")), planner=planner, no_dist=True)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("ema", "skip", "message"),
    [
        (False, [], "has no net_ema.* entries"),
        (True, ["net_ema."], "skips every net_ema.* entry"),
    ],
)
def test_inference_ema_read_rejects_reading_no_ema_weight(
    tmp_path: Path, ema: bool, skip: list[str], message: str
) -> None:
    """The inference planner refuses a checkpoint without EMA and a skip list that drops every EMA entry."""
    _write_checkpoint(tmp_path, width=8, ema=ema)
    with pytest.raises((ValueError, CheckpointException)) as raised:
        _inference_ema_load(tmp_path, skip)
    error = raised.value
    if isinstance(error, CheckpointException):  # DCP wraps planner errors per rank.
        error = next(iter(error.failures.values()))
    assert message in str(error)


@pytest.mark.L0
@pytest.mark.CPU
def test_inference_ema_read_loads_the_ema_weights(tmp_path: Path) -> None:
    ema = _write_checkpoint(tmp_path, width=8)
    state_dict = _Model(8, torch.float32, ema=False).state_dict()
    planner = dcp_module.CustomLoadPlanner(load_ema_to_reg=True)
    dcp.load(state_dict, storage_reader=FileSystemReader(str(tmp_path / "model")), planner=planner, no_dist=True)
    for key, expected in ema.items():
        assert torch.equal(state_dict["net." + key], expected), key


@pytest.mark.L0
@pytest.mark.CPU
def test_inference_ema_renamer_replaces_only_the_leading_prefix() -> None:
    """The inference loader's renamer shares the prefix-only rename, and still accepts only net.* keys."""
    value = torch.zeros(1)
    renamed = dcp_module._replace_keys_with_ema_keys({"net.lin1.weight": value, "net.net.weight": value})
    assert list(renamed) == ["net_ema.lin1.weight", "net_ema.net.weight"]
    with pytest.raises(ValueError, match="must start with net."):
        dcp_module._replace_keys_with_ema_keys({"net.lin1.weight": value, "head.weight": value})


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_direct_ema_read_does_not_build_the_fp32_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Peak GPU memory of build + EMA load: the direct route stays at the bf16 weights, the EMA-module route adds fp32."""
    width = 1024
    _write_checkpoint(tmp_path, width=width)
    peaks = {}
    for ema in (False, True):
        gc.collect()  # The previous route's model must be gone, or it would hide in the baseline.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        model = _Model(width, torch.bfloat16, ema=ema, device="cuda")
        _load(monkeypatch, tmp_path, model)
        peaks[ema] = torch.cuda.max_memory_allocated() - base
        del model
    bf16_weights = sum(p.numel() for p in _Net(width).parameters()) * 2
    # The direct read holds the bf16 weights plus at most transient buffers; the EMA-module route
    # holds the bf16 weights plus an fp32 copy (3x the bf16 weights).
    assert peaks[False] < 2 * bf16_weights
    assert peaks[True] >= 3 * bf16_weights


class _KVNet(nn.Module):
    """Minimal generation-attention stand-in for testing KV conversion under ``load_ema_to_reg``."""

    def __init__(
        self,
        width: int,
        *,
        num_attention_heads: int,
        num_kv_heads: int,
        head_dim: int,
        delta_rank: int | None = None,
        extra: bool = False,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.lin = nn.Linear(width, width, bias=False)
        out_features = num_kv_heads * head_dim
        if delta_rank is None:
            self.k_proj_moe_gen: nn.Module = nn.Linear(width, out_features, bias=bias)
            self.v_proj_moe_gen: nn.Module = nn.Linear(width, out_features, bias=bias)
        else:
            self.k_proj_moe_gen = ComplementaryKVLinear(
                width, out_features, head_dim=head_dim, rank=delta_rank, delta_lambda=1.0, bias=bias
            )
            self.v_proj_moe_gen = ComplementaryKVLinear(
                width, out_features, head_dim=head_dim, rank=delta_rank, delta_lambda=1.0, bias=bias
            )
        if extra:
            self.extra = nn.Linear(width, width)


class _KVModel(nn.Module):
    """OmniMoT-style wrapper holding ``net`` and an optional fp32 ``net_ema`` copy."""

    def __init__(
        self,
        width: int,
        reg_dtype: torch.dtype,
        *,
        ema: bool,
        device: str = "cpu",
        num_attention_heads: int = 4,
        num_kv_heads: int = 4,
        head_dim: int = 4,
        delta_rank: int | None = None,
        extra: bool = False,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.net = _KVNet(
            width,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            delta_rank=delta_rank,
            extra=extra,
            bias=bias,
        ).to(device=device, dtype=reg_dtype)
        if ema:
            self.net_ema = _KVNet(
                width,
                num_attention_heads=num_attention_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                delta_rank=delta_rank,
                extra=extra,
                bias=bias,
            ).to(device=device, dtype=torch.float32)
            self.net_ema.requires_grad_(False)
            self.net_ema.load_state_dict(self.net.state_dict())


def _write_kv_checkpoint(
    directory: Path,
    *,
    width: int = 24,
    num_attention_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 4,
    delta_rank: int | None = None,
    ema: bool = True,
    seed: int = 7,
    bias: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Save a DCP model checkpoint with distinct ``net.*`` and ``net_ema.*`` KV weights."""
    torch.manual_seed(seed)
    model = _KVModel(
        width,
        torch.float32,
        ema=ema,
        num_attention_heads=num_attention_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        delta_rank=delta_rank,
        bias=bias,
    )
    with torch.no_grad():
        for parameter in model.net.parameters():
            parameter.normal_(mean=1.0, std=0.5)
        if ema:
            for parameter in model.net_ema.parameters():
                parameter.normal_(mean=-1.0, std=0.5)
    dcp.save(model.state_dict(), storage_writer=FileSystemWriter(str(directory / "model")), no_dist=True)
    reg_tensors = {key: value.clone() for key, value in model.net.state_dict().items()}
    ema_tensors = {key: value.clone() for key, value in model.net_ema.state_dict().items()} if ema else {}
    return reg_tensors, ema_tensors


@pytest.mark.L0
@pytest.mark.CPU
def test_direct_ema_read_converts_factor_free_gqa_checkpoint_to_complementary_kv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route B (``load_ema_to_reg=True``, no target ``net_ema``) converts a factor-free GQA checkpoint."""
    reg_src, ema_src = _write_kv_checkpoint(tmp_path, num_kv_heads=2, delta_rank=None, ema=True)

    without_ema = _KVModel(24, torch.float32, ema=False, num_kv_heads=4, delta_rank=2)
    _load(monkeypatch, tmp_path, without_ema)

    with_ema = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=2)
    _load(monkeypatch, tmp_path, with_ema)

    assert not hasattr(without_ema, "net_ema")
    torch.testing.assert_close(without_ema.net.lin.weight, ema_src["lin.weight"], rtol=0, atol=0)
    for kind in ("k", "v"):
        key = f"{kind}_proj_moe_gen.weight"
        proj = getattr(without_ema.net, f"{kind}_proj_moe_gen")
        assert isinstance(proj, ComplementaryKVLinear)
        expected_base = repeat_kv_heads(ema_src[key], head_dim=4, n_rep=2)
        torch.testing.assert_close(proj.weight, expected_base, rtol=0, atol=0)
        assert not torch.equal(proj.weight, repeat_kv_heads(reg_src[key], head_dim=4, n_rep=2))
        assert torch.count_nonzero(proj.delta_a.weight) == 0
        basis = proj.delta_b.weight.double().reshape(4, 2, 24)
        eye = torch.eye(2, dtype=torch.float64).expand(4, 2, 2)
        torch.testing.assert_close(basis @ basis.transpose(-1, -2), eye, atol=1e-5, rtol=0)
        torch.testing.assert_close(
            ema_src[key].double() @ basis.transpose(-1, -2),
            torch.zeros(4, 8, 2, dtype=torch.float64),
            atol=1e-5,
            rtol=0,
        )
    for key, direct_val in without_ema.net.state_dict().items():
        assert torch.equal(direct_val, with_ema.net.state_dict()[key]), key


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("strict_resume", [True, False])
def test_direct_ema_read_with_kv_conversion_still_rejects_unrelated_missing_ema_weight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict_resume: bool
) -> None:
    """After popping conversion factors, Check 4 still rejects any unread missing EMA weight."""
    _write_kv_checkpoint(tmp_path, num_kv_heads=2, delta_rank=None, ema=True)
    model = _KVModel(24, torch.float32, ema=False, num_kv_heads=4, delta_rank=2, extra=True)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError) as raised:
        _load(monkeypatch, tmp_path, model, strict_resume=strict_resume)
    message = str(raised.value)
    assert "no EMA source" in message
    assert "net_ema.extra.weight, net_ema.extra.bias." in message
    assert "delta_a" not in message and "delta_b" not in message
    for key, value in model.state_dict().items():
        assert torch.equal(value, initial[key]), key


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("base_init", ["preserve", "pool_replicate"])
def test_direct_ema_read_converts_factor_free_mha_checkpoint_with_explicit_kv_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base_init: str
) -> None:
    """Route B supports explicit ``kv_init`` on a factor-free MHA checkpoint and still rejects ``kv_init=None``."""
    _, ema_src = _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=None, ema=True)
    model = _KVModel(24, torch.float32, ema=False, num_kv_heads=4, delta_rank=2)
    kv_init = {
        "source_attention": "mha",
        "base_init": base_init,
        "delta_init": "orthogonal_residual",
        "pooled_num_kv_heads": 2,
    }
    _load(monkeypatch, tmp_path, model, kv_init=kv_init)
    for kind in ("k", "v"):
        key = f"{kind}_proj_moe_gen.weight"
        proj = getattr(model.net, f"{kind}_proj_moe_gen")
        assert isinstance(proj, ComplementaryKVLinear)
        pooled = pool_kv_heads(ema_src[key], head_dim=4, pooled_heads=2)
        expected_base = ema_src[key] if base_init == "preserve" else repeat_kv_heads(pooled, 4, 2).float()
        torch.testing.assert_close(proj.weight, expected_base, rtol=0, atol=0)
        assert torch.count_nonzero(proj.delta_a.weight) == 0
        basis = proj.delta_b.weight.double().reshape(4, 2, 24)
        torch.testing.assert_close(
            pooled @ basis.transpose(-1, -2),
            torch.zeros(4, 8, 2, dtype=torch.float64),
            atol=1e-5,
            rtol=0,
        )
    unconfigured = _KVModel(24, torch.float32, ema=False, num_kv_heads=4, delta_rank=2)
    with pytest.raises(ValueError, match="Factor-free MHA requires explicit base_init"):
        _load(monkeypatch, tmp_path, unconfigured, kv_init=None)


@pytest.mark.L0
@pytest.mark.CPU
def test_direct_ema_read_rejects_no_ema_checkpoint_before_kv_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint saved without EMA reports the no-EMA error before KV conversion runs."""
    _write_kv_checkpoint(tmp_path, num_kv_heads=2, delta_rank=None, ema=False)
    model = _KVModel(24, torch.float32, ema=False, num_kv_heads=4, delta_rank=2)
    with pytest.raises(ValueError, match=r"has no net_ema\.\* entries \(it was saved without EMA\)"):
        _load(monkeypatch, tmp_path, model)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("ema", [False, True])
def test_load_ema_to_reg_restores_factored_mha_checkpoint_from_ema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ema: bool
) -> None:
    """A factored MHA checkpoint loaded with ``load_ema_to_reg=True`` restores ``net_ema.*`` (including factors)."""
    reg_src, ema_src = _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=2, ema=True)
    model = _KVModel(24, torch.bfloat16, ema=ema, num_kv_heads=4, delta_rank=2)
    _load(monkeypatch, tmp_path, model)
    for key, expected_ema in ema_src.items():
        actual = model.net.state_dict()[key]
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual, expected_ema.to(torch.bfloat16)), key
        assert not torch.equal(actual, reg_src[key].to(torch.bfloat16)), key
    for kind in ("k", "v"):
        proj = getattr(model.net, f"{kind}_proj_moe_gen")
        assert isinstance(proj, ComplementaryKVLinear)
        assert torch.count_nonzero(proj.delta_a.weight) > 0


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("load_ema_to_reg,ema", [(False, False), (True, False), (True, True)])
def test_pool_replicate_preserves_skipped_bias_through_checkpointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_ema_to_reg: bool, ema: bool
) -> None:
    """``DistributedCheckpointer.load`` must not pool/overwrite a bias matched by ``keys_to_skip_loading``."""
    reg_src, ema_src = _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=None, ema=True, bias=True)
    model = _KVModel(24, torch.float32, ema=ema, num_kv_heads=4, delta_rank=2, bias=True)
    initial_k_bias = torch.arange(16, dtype=torch.float32)
    with torch.no_grad():
        assert isinstance(model.net.k_proj_moe_gen, ComplementaryKVLinear)
        assert model.net.k_proj_moe_gen.bias is not None
        model.net.k_proj_moe_gen.bias.copy_(initial_k_bias)
        if ema:
            assert isinstance(model.net_ema.k_proj_moe_gen, ComplementaryKVLinear)
            assert model.net_ema.k_proj_moe_gen.bias is not None
            model.net_ema.k_proj_moe_gen.bias.copy_(initial_k_bias)

    kv_init = {
        "source_attention": "mha",
        "base_init": "pool_replicate",
        "delta_init": "orthogonal_residual",
        "pooled_num_kv_heads": 2,
    }
    _load(
        monkeypatch,
        tmp_path,
        model,
        load_ema_to_reg=load_ema_to_reg,
        keys_to_skip_loading=["k_proj_moe_gen.bias"],
        kv_init=kv_init,
    )

    assert isinstance(model.net.k_proj_moe_gen, ComplementaryKVLinear)
    assert isinstance(model.net.v_proj_moe_gen, ComplementaryKVLinear)
    assert model.net.k_proj_moe_gen.bias is not None
    assert model.net.v_proj_moe_gen.bias is not None
    # Skipped k_proj bias stays at its exact initial [0..15] values.
    torch.testing.assert_close(model.net.k_proj_moe_gen.bias, initial_k_bias, rtol=0, atol=0)
    if ema:
        assert isinstance(model.net_ema.k_proj_moe_gen, ComplementaryKVLinear)
        assert model.net_ema.k_proj_moe_gen.bias is not None
        torch.testing.assert_close(model.net_ema.k_proj_moe_gen.bias, initial_k_bias, rtol=0, atol=0)
    # Unskipped v_proj bias is still pooled and replicated from the chosen source branch.
    chosen_src = ema_src if load_ema_to_reg else reg_src
    expected_v_bias = repeat_kv_heads(
        chosen_src["v_proj_moe_gen.bias"].double().reshape(2, 2, 4).mean(1).flatten(), 4, 2
    ).float()
    torch.testing.assert_close(model.net.v_proj_moe_gen.bias, expected_v_bias, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("base_init", ["preserve", "pool_replicate"])
@pytest.mark.parametrize("bias", [False, True])
def test_direct_ema_read_matches_ema_module_route_bitwise_for_bf16_mha_kv_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base_init: str, bias: bool
) -> None:
    """Route B and Route A must produce bitwise-identical bf16 weights for MHA K/V conversion."""
    _, ema_src = _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=None, ema=True, bias=bias)
    kv_init = {
        "source_attention": "mha",
        "base_init": base_init,
        "delta_init": "orthogonal_residual",
        "pooled_num_kv_heads": 2,
    }
    without_ema = _KVModel(24, torch.bfloat16, ema=False, num_kv_heads=4, delta_rank=2, bias=bias)
    _load(monkeypatch, tmp_path, without_ema, kv_init=kv_init)

    with_ema = _KVModel(24, torch.bfloat16, ema=True, num_kv_heads=4, delta_rank=2, bias=bias)
    _load(monkeypatch, tmp_path, with_ema, kv_init=kv_init)

    assert not hasattr(without_ema, "net_ema")
    for key, direct_val in without_ema.net.state_dict().items():
        ema_route_val = with_ema.net.state_dict()[key]
        assert direct_val.dtype == torch.bfloat16, key
        assert torch.equal(direct_val, ema_route_val), key

    if base_init == "pool_replicate":
        # Verify the fixture actually distinguishes pooling in fp32 vs. pre-rounding to bf16.
        k_fp32 = ema_src["k_proj_moe_gen.weight"]
        pooled_from_fp32 = repeat_kv_heads(pool_kv_heads(k_fp32, head_dim=4, pooled_heads=2), 4, 2).float().bfloat16()
        pooled_from_bf16 = repeat_kv_heads(
            pool_kv_heads(k_fp32.bfloat16(), head_dim=4, pooled_heads=2), 4, 2
        ).bfloat16()
        assert not torch.equal(pooled_from_fp32, pooled_from_bf16)
        assert torch.equal(without_ema.net.state_dict()["k_proj_moe_gen.weight"], pooled_from_fp32)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("bias", [False, True])
def test_direct_ema_read_matches_ema_module_route_bitwise_for_bf16_gqa_kv_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bias: bool
) -> None:
    """Route B and Route A must produce bitwise-identical bf16 weights/deltas for GQA->MHA conversion."""
    _, ema_src = _write_kv_checkpoint(tmp_path, num_kv_heads=2, delta_rank=None, ema=True, bias=bias)
    without_ema = _KVModel(24, torch.bfloat16, ema=False, num_kv_heads=4, delta_rank=2, bias=bias)
    _load(monkeypatch, tmp_path, without_ema)

    with_ema = _KVModel(24, torch.bfloat16, ema=True, num_kv_heads=4, delta_rank=2, bias=bias)
    _load(monkeypatch, tmp_path, with_ema)

    assert not hasattr(without_ema, "net_ema")
    for key, direct_val in without_ema.net.state_dict().items():
        ema_route_val = with_ema.net.state_dict()[key]
        assert direct_val.dtype == torch.bfloat16, key
        assert torch.equal(direct_val, ema_route_val), key
    for kind in ("k", "v"):
        expected = repeat_kv_heads(ema_src[f"{kind}_proj_moe_gen.weight"], head_dim=4, n_rep=2).to(torch.bfloat16)
        assert torch.equal(without_ema.net.state_dict()[f"{kind}_proj_moe_gen.weight"], expected)


@pytest.mark.L0
@pytest.mark.CPU
def test_bf16_non_ema_warm_start_converts_fp32_checkpoint_in_checkpoint_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-EMA warm starts from an fp32 checkpoint into a bf16 target also pool in checkpoint precision."""
    reg_src, _ = _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=None, ema=False, bias=True)
    kv_init = {
        "source_attention": "mha",
        "base_init": "pool_replicate",
        "delta_init": "orthogonal_residual",
        "pooled_num_kv_heads": 2,
    }
    bf16_model = _KVModel(24, torch.bfloat16, ema=False, num_kv_heads=4, delta_rank=2, bias=True)
    _load(monkeypatch, tmp_path, bf16_model, load_ema_to_reg=False, kv_init=kv_init)

    fp32_model = _KVModel(24, torch.float32, ema=False, num_kv_heads=4, delta_rank=2, bias=True)
    _load(monkeypatch, tmp_path, fp32_model, load_ema_to_reg=False, kv_init=kv_init)

    for key, bf16_val in bf16_model.net.state_dict().items():
        assert bf16_val.dtype == torch.bfloat16, key
        assert torch.equal(bf16_val, fp32_model.net.state_dict()[key].to(torch.bfloat16)), key
    assert torch.equal(bf16_model.net.lin.weight, reg_src["lin.weight"].to(torch.bfloat16))


@pytest.mark.L0
@pytest.mark.CPU
def test_checkpoint_precision_kv_conversion_only_stages_kv_keys(tmp_path: Path) -> None:
    """Only converted K/V tensors are staged in checkpoint precision; unrelated weights stay in bf16 in place."""
    _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=None, ema=True, bias=True)
    reader = FileSystemReader(str(tmp_path / "model"))
    metadata = reader.read_metadata()

    model = _KVModel(24, torch.bfloat16, ema=False, num_kv_heads=4, delta_rank=2, bias=True)
    state = dcp_module._ema_read_targets(model.state_dict())
    lin_tensor_before = state["net_ema.lin.weight"]
    kv_init = {
        "source_attention": "mha",
        "base_init": "pool_replicate",
        "delta_init": "orthogonal_residual",
        "pooled_num_kv_heads": 2,
    }
    skips = ["k_proj_moe_gen.bias"]
    delta_targets = dcp_module._pop_new_kv_deltas(state, metadata, {}, kv_init, head_dim=4, keys_to_skip_loading=skips)

    with dcp_module._checkpoint_precision_kv_conversion(state, delta_targets, metadata, kv_init, skips):
        # Unrelated non-KV weight keeps the exact same bf16 tensor object (zero extra allocation).
        assert state["net_ema.lin.weight"] is lin_tensor_before
        assert state["net_ema.lin.weight"].dtype == torch.bfloat16
        # Converted K/V weights and unskipped pool_replicate bias are staged in checkpoint precision (fp32).
        assert state["net_ema.k_proj_moe_gen.weight"].dtype == torch.float32
        assert state["net_ema.v_proj_moe_gen.weight"].dtype == torch.float32
        assert state["net_ema.v_proj_moe_gen.bias"].dtype == torch.float32
        # Explicitly skipped bias is not staged in fp32.
        assert state["net_ema.k_proj_moe_gen.bias"].dtype == torch.bfloat16

    # On context exit, all staged K/V tensors are cast back to bf16.
    for key, value in state.items():
        assert value.dtype == torch.bfloat16, key


@pytest.mark.L0
@pytest.mark.CPU
def test_same_job_resume_keeps_metadata_read_inside_load_dcp_state_dict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-job resume (warm_start=False) must not pre-read metadata outside load_dcp_state_dict."""
    reg_src, ema_src = _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=2, ema=True)

    # 1. Rank-local metadata read error during dedup resume must surface through load_dcp_state_dict's
    #    coordinated failure exchange rather than raising before other ranks reach the collective.
    class _FailingMetadataReader(FileSystemReader):
        def read_metadata(self) -> Any:
            raise OSError("simulated rank-local metadata read error")

    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.callbacks = None
    checkpointer.config_checkpoint = SimpleNamespace(
        strict_resume=True,
        keys_to_skip_loading=[],
        dcp_load_dedup=True,
        load_ema_to_reg=False,
        kv_init=None,
    )
    source = dcp_module.CheckpointLoadSource(
        path=str(tmp_path), backend_key=None, object_store=ObjectStoreConfig(enabled=False), warm_start=False
    )
    monkeypatch.setattr(checkpointer, "keys_to_resume_during_load", lambda: ({"model"}, source))
    monkeypatch.setattr(checkpointer, "_check_checkpoint_exists", lambda _source: None)
    monkeypatch.setattr(checkpointer, "get_storage_reader", lambda path, _source: _FailingMetadataReader(path))
    monkeypatch.setattr(dcp_module.dist, "barrier", lambda: None)

    failing_model = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=2)
    with pytest.raises(RuntimeError, match="DCP deduplicated read failed before replica broadcast") as raised:
        checkpointer.load(failing_model)
    assert "simulated rank-local metadata read error" in str(raised.value.__cause__)

    # 2. Healthy same-job resume reads metadata only inside load_dcp_state_dict and restores both branches.
    events: list[str] = []

    class _TrackingReader(FileSystemReader):
        def read_metadata(self) -> Any:
            events.append("read_metadata")
            return super().read_metadata()

    real_load_dcp_state_dict = dcp_module.load_dcp_state_dict

    def _tracking_load_dcp_state_dict(*args: Any, **kwargs: Any) -> None:
        events.append("enter_load_dcp_state_dict")
        real_load_dcp_state_dict(*args, **kwargs)

    monkeypatch.setattr(checkpointer, "get_storage_reader", lambda path, _source: _TrackingReader(path))
    monkeypatch.setattr(dcp_module, "load_dcp_state_dict", _tracking_load_dcp_state_dict)
    checkpointer.config_checkpoint.dcp_load_dedup = False

    resumed_model = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=2)
    checkpointer.load(resumed_model)
    assert events[0] == "enter_load_dcp_state_dict", f"metadata pre-read happened before load_dcp_state_dict: {events}"
    for key, expected in reg_src.items():
        torch.testing.assert_close(resumed_model.net.state_dict()[key], expected, rtol=0, atol=0)
    for key, expected in ema_src.items():
        torch.testing.assert_close(resumed_model.net_ema.state_dict()[key], expected, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("strict_resume", [True, False])
def test_same_job_resume_rejects_missing_kv_deltas_even_when_non_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict_resume: bool
) -> None:
    """Same-job resume must refuse a factor-free checkpoint for a factored model even with strict_resume=False."""
    _write_kv_checkpoint(tmp_path, num_kv_heads=4, delta_rank=None, ema=True)
    model = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=2)
    with pytest.raises(
        (ValueError, CheckpointException), match="Same-job resume requires saved KV factors in checkpoint"
    ):
        _load(monkeypatch, tmp_path, model, warm_start=False, load_ema_to_reg=False, strict_resume=strict_resume)


@pytest.mark.L0
@pytest.mark.CPU
def test_same_job_resume_enforces_kv_factor_validations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end warm_start=False resume still rejects target, rank, and partial-pair mismatches."""
    factored_dir = tmp_path / "factored"
    _write_kv_checkpoint(factored_dir, num_kv_heads=4, delta_rank=2, ema=True)

    # 1. Factored checkpoint -> plain model (no delta targets), even with strict_resume=False.
    plain_model = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=None)
    with pytest.raises(
        (ValueError, CheckpointException), match="Checkpoint KV factors have no matching target parameters"
    ):
        _load(monkeypatch, factored_dir, plain_model, warm_start=False, load_ema_to_reg=False, strict_resume=False)

    # 2. Factored checkpoint (rank=2) -> mismatched-rank model (rank=1), even with strict_resume=False.
    mismatched_rank_model = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=1)
    with pytest.raises((ValueError, CheckpointException)):
        _load(
            monkeypatch,
            factored_dir,
            mismatched_rank_model,
            warm_start=False,
            load_ema_to_reg=False,
            strict_resume=False,
        )

    # 3. Half-saved checkpoint (delta_a present, delta_b missing) -> factored model, even with strict_resume=False.
    partial_dir = tmp_path / "partial"
    partial_src = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=2).state_dict()
    partial_src = {key: value for key, value in partial_src.items() if not key.endswith("delta_b.weight")}
    dcp.save(partial_src, storage_writer=FileSystemWriter(str(partial_dir / "model")), no_dist=True)

    factored_model = _KVModel(24, torch.float32, ema=True, num_kv_heads=4, delta_rank=2)
    with pytest.raises((ValueError, CheckpointException), match="Partial checkpoint KV factors"):
        _load(monkeypatch, partial_dir, factored_model, warm_start=False, load_ema_to_reg=False, strict_resume=False)


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_direct_ema_read_with_kv_conversion_does_not_build_the_fp32_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Peak GPU memory of build + EMA K/V conversion: Route B avoids the fp32 copy while matching Route A bitwise."""
    width = 8192
    head_dim = 16
    _write_kv_checkpoint(
        tmp_path, width=width, num_attention_heads=4, num_kv_heads=4, head_dim=head_dim, delta_rank=None, bias=True
    )
    kv_init = {
        "source_attention": "mha",
        "base_init": "pool_replicate",
        "delta_init": "orthogonal_residual",
        "pooled_num_kv_heads": 2,
    }
    # Warm up cuBLAS fp64 GEMM workspace and cuSOLVER SVD/QR handles at the conversion shapes once
    # so lazy CUDA library workspaces do not skew peaks[False] or steady[False].
    warmup_w = torch.randn(2 * head_dim, width, device="cuda", dtype=torch.float64)
    warmup_z = torch.randn(width, 2, device="cuda", dtype=torch.float64)
    _ = warmup_w @ warmup_z
    torch.linalg.svd(warmup_w, full_matrices=False)
    torch.linalg.qr(warmup_z, mode="reduced")
    del warmup_w, warmup_z

    peaks: dict[bool, int] = {}
    steady: dict[bool, int] = {}
    loaded_weights: dict[bool, dict[str, torch.Tensor]] = {}
    for ema in (False, True):
        gc.collect()  # The previous route's model must be gone, or it would hide in the baseline.
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        model = _KVModel(
            width,
            torch.bfloat16,
            ema=ema,
            device="cuda",
            num_attention_heads=4,
            num_kv_heads=4,
            head_dim=head_dim,
            delta_rank=2,
            bias=True,
        )
        _load(monkeypatch, tmp_path, model, kv_init=kv_init)
        peaks[ema] = torch.cuda.max_memory_allocated() - base
        steady[ema] = torch.cuda.memory_allocated() - base
        loaded_weights[ema] = {k: v.detach().cpu() for k, v in model.net.state_dict().items()}
        del model

    bf16_weights = (
        sum(
            p.numel()
            for p in _KVNet(
                width, num_attention_heads=4, num_kv_heads=4, head_dim=head_dim, delta_rank=2, bias=True
            ).parameters()
        )
        * 2
    )
    # Route B holds bf16 weights plus only transient fp32 K/V buffers during conversion; Route A adds a full fp32 copy.
    assert peaks[False] < 2 * bf16_weights
    assert peaks[True] >= 3 * bf16_weights
    # Transient fp32 K/V staging buffers are released once loading completes.
    assert steady[False] < 1.2 * bf16_weights
    for key, direct_val in loaded_weights[False].items():
        assert torch.equal(direct_val, loaded_weights[True][key]), key
