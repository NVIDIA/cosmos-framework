# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.api import CheckpointException

from cosmos_framework.checkpoint import dcp as dcp_module
from cosmos_framework.configs.core.config import ObjectStoreConfig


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
) -> None:
    """Run ``DistributedCheckpointer.load`` for the model component of ``directory`` (single process, local files)."""
    checkpointer = object.__new__(dcp_module.DistributedCheckpointer)
    checkpointer.callbacks = None
    checkpointer.config_checkpoint = SimpleNamespace(
        strict_resume=strict_resume,
        keys_to_skip_loading=keys_to_skip_loading or [],
        dcp_load_dedup=False,
        load_ema_to_reg=load_ema_to_reg,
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
