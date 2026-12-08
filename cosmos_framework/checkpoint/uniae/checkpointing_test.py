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

"""Targeted regression tests for tokenizer checkpoint resume behavior."""

from __future__ import annotations

import copy
import io
import json
import os
import pickle
import queue
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed.checkpoint as dcp
from omegaconf import OmegaConf
from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.metadata import TensorStorageMetadata

from cosmos_framework.checkpoint.dcp import AsyncMode, DistributedCheckpointer, SaveDone
from cosmos_framework.checkpoint.uniae.checkpoint_io import (
    load_local_torch_checkpoint,
    load_torch_checkpoint,
)
from cosmos_framework.checkpoint.uniae.checkpoint_optimizer import (
    _optimizer_family,
    _OptimizerDcpLoadProxy,
)
from cosmos_framework.checkpoint.uniae.checkpointer import (
    TokenizerCheckpointer,
    TokenizerDistributedCheckpointer,
    _checkpoint_structure_mismatch,
)
from cosmos_framework.checkpoint.uniae.u0_checkpoint import (
    U0_CHECKPOINT_FORMAT,
    U0_MANIFEST_FORMAT,
    combined_state_sha256,
    manifest_path_for_checkpoint,
    sha256_file,
    state_tensor_hashes,
)
from cosmos_framework.compatibility.legacy.uniae_u0_identities import (
    UNIAE_U0_EXPERIMENT_MODULE_PREFIXES,
)
from cosmos_framework.configs.core.config import ObjectStoreConfig
from cosmos_framework.contracts.state import ModelStatePort
from cosmos_framework.evaluation.tokenizer.model_runners import _convert_ema_state_to_model_state
from cosmos_framework.trainer.optimization.ema import EMAModelTracker

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def test_batched_muon_uses_muon_checkpoint_schema() -> None:
    """The tokenizer-local batched implementation must retain Muon's DCP schema."""
    optimizer_type = type("BatchedMuonWithAuxAdamW", (torch.optim.Optimizer,), {})
    optimizer_type.__module__ = (
        "cosmos_framework.trainer.optimization.tokenizer.uniae_batched_muon_with_aux_adamw"
    )
    optimizer = optimizer_type.__new__(optimizer_type)

    assert _optimizer_family(optimizer) == "muon_with_aux_adamw"


class _DummyCallbacks:
    """No-op callback bundle used by the unit tests."""

    def __getattr__(self, _name: str) -> Any:
        return lambda *args, **kwargs: None


class _DummyModel:
    """Minimal model stub that records the loaded state dict."""

    def __init__(self) -> None:
        self.loaded_state: dict[str, Any] | None = None

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> None:
        self.loaded_state = {"state_dict": state_dict, "strict": strict}


class _DummyStateful:
    """Minimal optimizer/scheduler/scaler stub."""

    def __init__(self, saved_state: dict[str, Any] | None = None) -> None:
        self.loaded_state: dict[str, Any] | None = None
        self.last_epoch = 0
        self.saved_state = dict(saved_state or {})

    def state_dict(self) -> dict[str, Any]:
        return dict(self.saved_state)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.loaded_state = state_dict


class _DummyCudaStream:
    """Minimal stream double for CPU checkpoint delegation tests."""

    def wait_stream(self, _stream: Any) -> None:
        pass


class _TinyResidualQuantizer(torch.nn.Module):
    """Small residual quantizer used by checkpoint topology tests."""

    def __init__(self, depth: int) -> None:
        super().__init__()
        self.codebooks = torch.nn.ModuleList([torch.nn.Linear(1, 1, bias=False) for _ in range(depth)])


class _TinyRQModel(torch.nn.Module):
    """Trainer-shaped module with checkpoint-visible residual-quantizer stages."""

    def __init__(self, depth: int) -> None:
        super().__init__()
        self.network = torch.nn.Module()
        self.network.quantizer = _TinyResidualQuantizer(depth)


class _TinyOptimizerModel(torch.nn.Module):
    """Small two-group model for exact lazy-optimizer DCP resume tests."""

    def __init__(self) -> None:
        super().__init__()
        self.input = torch.nn.Linear(3, 5)
        self.output = torch.nn.Linear(5, 2)
        self.unused = torch.nn.Parameter(torch.full((3,), 0.125))  # [3]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # inputs: [B,3], returns [B,2]
        hidden = torch.tanh(self.input(inputs))  # [B,5]
        return self.output(hidden)  # [B,2]


class MuonWithAuxAdamW(torch.optim.Optimizer):
    """CPU test double with the production Muon checkpoint contract."""

    def __init__(self, model: _TinyOptimizerModel) -> None:
        groups = [
            {"params": [model.input.weight, model.input.bias], "lr": 2.0e-3, "name": "input"},
            {"params": [model.output.weight], "lr": 7.0e-4, "name": "muon_only"},
            {"params": [model.output.bias, model.unused], "lr": 5.0e-4, "name": "adamw_only"},
        ]
        super().__init__(groups, defaults={"weight_decay": 0.01, "betas": (0.9, 0.95), "eps": 1.0e-8})
        self.capturable = False
        self.master_weights = False
        self.muon_params = [model.input.weight, model.output.weight]
        self.stacked_muon_params: list[torch.nn.Parameter] = []
        self.adamw_params = [model.input.bias, model.output.bias, model.unused]
        self._masters_initialized = False
        self.param_groups_master: list[dict[str, Any]] | None = None
        self._param_group_map = {id(parameter): group for group in self.param_groups for parameter in group["params"]}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Mimic production Muon's state cast and lazy-master reset behavior."""
        super().load_state_dict(state_dict)
        self._param_group_map = {id(parameter): group for group in self.param_groups for parameter in group["params"]}
        self._masters_initialized = False
        self.param_groups_master = None
        for group in self.param_groups:
            for parameter in group["params"]:
                state = self.state[parameter]
                state.pop("logged_shapes", None)
                for field_name in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                    if field_name in state:
                        state[field_name] = state[field_name].float()  # [*parameter_shape]

    def base_lr_for(self, parameter: torch.nn.Parameter) -> float:
        """Return the group LR through Muon's cached parameter-to-group lookup."""
        return float(self._param_group_map[id(parameter)]["lr"])


MuonWithAuxAdamW.__module__ = "cosmos_framework.trainer.optimization.muon_with_aux_adamw"


class Dion2WithAuxAdamW(MuonWithAuxAdamW):
    """CPU test double with the production Dion2 checkpoint contract."""

    def __init__(self, model: _TinyOptimizerModel) -> None:
        super().__init__(model)
        self.dion2_params = self.muon_params
        self.stacked_dion2_params = self.stacked_muon_params
        del self.muon_params
        del self.stacked_muon_params


Dion2WithAuxAdamW.__module__ = (
    "cosmos_framework.trainer.optimization.tokenizer.uniae_dion2_with_aux_adamw"
)


class _FakeObjectStore:
    """In-memory object-store stub."""

    def __init__(self) -> None:
        self.objects: dict[str, Any] = {}

    def object_exists(self, key: str) -> bool:
        return key in self.objects

    def load_object(self, key: str, type: str) -> Any:  # noqa: A002
        return self.objects[key]

    def save_object(self, content: Any, key: str, type: str) -> None:  # noqa: A002
        self.objects[key] = content


class _FakeEasyIOBackend:
    """In-memory easy_io backend stub that serves raw checkpoint bytes."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.get_calls: list[str] = []

    def get(self, filepath: str) -> bytes:
        self.get_calls.append(filepath)
        return self.objects[filepath]


class _FakeEasyIOObjectStore:
    """Object-store stub with a real easy_io-style backend path."""

    def __init__(self, *, bucket: str, text_objects: dict[str, str], torch_objects: dict[str, bytes]) -> None:
        self.bucket = bucket
        self.text_objects = text_objects
        self.torch_objects = torch_objects
        self.easy_io_backend = _FakeEasyIOBackend(torch_objects)

    def _translate_key(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"

    def object_exists(self, key: str) -> bool:
        return key in self.text_objects or self._translate_key(key) in self.torch_objects

    def load_object(self, key: str, type: str) -> Any:  # noqa: A002
        if type == "text":
            return self.text_objects[key]
        raise AssertionError("torch checkpoint payloads must load through easy_io, not ObjectStore.load_object")


def _build_checkpoint_state(iteration: int) -> dict[str, Any]:
    return {
        "model": {"weight": torch.tensor([iteration], dtype=torch.float32)},
        "optimizer": {"iteration": iteration},
        "scheduler": {"iteration": iteration},
        "grad_scaler": {"iteration": iteration},
        "iteration": iteration,
    }


def _build_job(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        path_local=str(tmp_path / "local_run"),
        path="uniae/tok_experiments/test_run",
    )


def _build_checkpoint_config(
    *,
    load_path: str = "",
    load_training_state: bool = False,
    only_load_scheduler_state: bool = False,
    load_path_overrides_resume: bool = False,
    require_tokenizer_acceptance_marker: bool = False,
    keys_not_to_resume: list[str] | None = None,
    save_to_object_store: ObjectStoreConfig | None = None,
    load_from_object_store: ObjectStoreConfig | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        dcp_async_mode_enabled=False,
        dcp_load_dedup=False,
        save_to_object_store=save_to_object_store or ObjectStoreConfig(),
        save_iter=999999999,
        strict_resume=True,
        load_from_object_store=load_from_object_store or ObjectStoreConfig(),
        load_path=load_path,
        load_path_overrides_resume=load_path_overrides_resume,
        require_tokenizer_acceptance_marker=require_tokenizer_acceptance_marker,
        load_training_state=load_training_state,
        only_load_scheduler_state=only_load_scheduler_state,
        verbose=True,
        keys_not_to_resume=keys_not_to_resume or [],
        keys_to_skip_loading=[],
        broadcast_via_filesystem=False,
        load_ema_to_reg=False,
        enable_gcs_patch_in_boto3=False,
    )


def _tokenizer_acceptance_receipt(*, iteration: int) -> dict[str, Any]:
    """Build one valid rank-zero dataloader save receipt."""
    return {
        "config_sha256": "a" * 64,
        "dataloader_state_sha256": f"{iteration:064x}",
        "iteration": iteration,
        "rank": 0,
        "schema_version": 1,
        "source_tree_sha256": "b" * 64,
    }


def test_dcp_resume_ignores_newer_unaccepted_generic_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A speculative async upload must not supersede the last accepted checkpoint."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    checkpoint_root = Path(checkpointer.save_dirname)
    (checkpoint_root / "iter_000000020").mkdir(parents=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))

    # This reproduces the observed DCP race: the generic child advances its
    # pointer to iteration 40 even though only iteration 20 received success.
    (checkpoint_root / "latest_checkpoint.txt").write_text("iter_000000040\n", encoding="utf-8")

    assert checkpointer._read_latest_checkpoint_file() == "iter_000000020"


def test_dcp_resume_rejects_generic_checkpoint_without_acceptance(tmp_path: Path) -> None:
    """A generic DCP pointer alone is never sufficient for exact Lance resume."""
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    checkpoint_root = Path(checkpointer.save_dirname)
    checkpoint_root.mkdir(parents=True)
    (checkpoint_root / "latest_checkpoint.txt").write_text("iter_000000040\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="without a tokenizer acceptance marker"):
        checkpointer._read_latest_checkpoint_file()


def test_dcp_resume_allows_exact_accepted_source_tree_migration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An explicit old tree digest selects its accepted checkpoint without rewriting its marker."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    monkeypatch.setenv("TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256", "c" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    checkpoint_root = Path(checkpointer.save_dirname)
    checkpoint_directory = checkpoint_root / "iter_000000020"
    checkpoint_directory.mkdir(parents=True)
    receipt = _tokenizer_acceptance_receipt(iteration=20)
    receipt["source_tree_sha256"] = "c" * 64
    checkpointer.publish_tokenizer_checkpoint_acceptance(receipt)
    (checkpoint_root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")

    assert checkpointer._read_latest_checkpoint_file() == "iter_000000020"


def test_dcp_resume_rejects_corrupt_or_incompatible_acceptance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both immutable marker agreement and current launch identity are mandatory."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    checkpoint_root = Path(checkpointer.save_dirname)
    checkpoint_directory = checkpoint_root / "iter_000000020"
    checkpoint_directory.mkdir(parents=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    (checkpoint_root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")

    per_checkpoint_marker = checkpoint_directory / "tokenizer_acceptance.json"
    original_marker = per_checkpoint_marker.read_text(encoding="utf-8")
    corrupted_payload = json.loads(json.loads(original_marker))
    corrupted_payload["dataloader_state_sha256"] = "c" * 64
    corrupted_serialized = (
        json.dumps(
            corrupted_payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    per_checkpoint_marker.write_text(
        json.dumps(corrupted_serialized),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="disagrees with its immutable per-checkpoint marker"):
        checkpointer._read_latest_checkpoint_file()

    per_checkpoint_marker.write_text(original_marker, encoding="utf-8")
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "d" * 64)
    with pytest.raises(RuntimeError, match="source identity does not match"):
        checkpointer._read_latest_checkpoint_file()


def _skip_dcp_model_preflight(
    _model: ModelStatePort,
    _resume_selection: tuple[set[str], object | None],
) -> None:
    """Bypass metadata validation in tests that replace the DCP loader itself."""


def _torch_save_to_bytes(payload: Any) -> bytes:
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _build_tiny_optimizer(
    model: _TinyOptimizerModel,
    optimizer_type: type[torch.optim.Adam] | type[torch.optim.AdamW],
) -> torch.optim.Optimizer:
    """Build stable named parameter groups with intentionally distinct learning rates."""
    return optimizer_type(
        [
            {"params": [*model.input.parameters(), model.unused], "lr": 2.0e-3, "name": "input"},
            {"params": list(model.output.parameters()), "lr": 7.0e-4, "name": "output"},
        ],
        betas=(0.8, 0.93),
        eps=1.0e-7,
    )


def _run_tiny_optimizer_step(
    model: _TinyOptimizerModel,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:  # inputs: [B,3], targets: [B,2], returns []
    optimizer.zero_grad(set_to_none=True)
    predictions = model(inputs)  # [B,2]
    loss = torch.nn.functional.mse_loss(predictions, targets)  # []
    loss.backward()
    optimizer.step()
    return loss.detach().clone()  # []


def _assert_nested_state_equal(actual: Any, expected: Any, *, path: str = "root") -> None:
    """Assert exact tensor and container equality with a useful failure path."""
    if torch.is_tensor(expected):
        assert torch.is_tensor(actual), f"{path}: expected tensor, got {type(actual).__name__}"
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda message: f"{path}: {message}")
        assert actual.dtype == expected.dtype, f"{path}: dtype mismatch"
        assert actual.device == expected.device, f"{path}: device mismatch"
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict, got {type(actual).__name__}"
        assert set(actual) == set(expected), f"{path}: dictionary keys differ"
        for key in expected:
            _assert_nested_state_equal(actual[key], expected[key], path=f"{path}[{key!r}]")
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected)), f"{path}: sequence type differs"
        assert len(actual) == len(expected), f"{path}: sequence length differs"
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected)):
            _assert_nested_state_equal(actual_value, expected_value, path=f"{path}[{index}]")
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def test_async_checkpoint_structure_mismatch_reports_nested_key_growth() -> None:
    """Lazy optimizer state must identify the precise stale staging subtree."""
    source = {"optim": ({"state": {0: {"step": 1}, 1: {"step": 1}}}, "new")}
    companion = {"optim": ({"state": {0: {"step": 0}}}, "old")}

    mismatch = _checkpoint_structure_mismatch(source, companion)

    assert mismatch is not None
    assert "root['optim'][0]['state']" in mismatch
    assert "source-only sample=['1']" in mismatch


def test_async_checkpoint_rebuilds_stale_pinned_template_before_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed state structure must be reallocated before any async copy begins."""
    checkpointer = object.__new__(TokenizerDistributedCheckpointer)
    checkpointer.cpu_offload_state_dict = {"optim": ({"state": {0: {"step": 0}}}, "old")}
    checkpointer.staging_stream = _DummyCudaStream()
    source = {"optim": ({"state": {0: {"step": 1}, 1: {"step": 1}}}, "new")}
    calls: list[tuple[str, dict[str, tuple[Any, str]]]] = []

    def _fake_async_copy(
        instance: TokenizerDistributedCheckpointer,
        checkpoint_file: str,
        state_dict: dict[str, tuple[Any, str]],
    ) -> None:
        assert instance.cpu_offload_state_dict is None
        calls.append((checkpoint_file, state_dict))

    monkeypatch.setattr(DistributedCheckpointer, "_checkpoint_async_with_pinned_memory", _fake_async_copy)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    checkpointer._checkpoint_async_with_pinned_memory("iter_000001020", source)

    assert calls == [("iter_000001020", source)]


def test_async_checkpoint_reuses_compatible_pinned_template(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stable structures must retain the allocation-saving normal path."""
    checkpointer = object.__new__(TokenizerDistributedCheckpointer)
    companion = {"optim": ({"state": {0: {"step": 0}}}, "old")}
    checkpointer.cpu_offload_state_dict = companion
    checkpointer.staging_stream = _DummyCudaStream()
    source = {"optim": ({"state": {0: {"step": 1}}}, "new")}

    def _fake_async_copy(
        instance: TokenizerDistributedCheckpointer,
        _checkpoint_file: str,
        _state_dict: dict[str, tuple[Any, str]],
    ) -> None:
        assert instance.cpu_offload_state_dict is companion

    monkeypatch.setattr(DistributedCheckpointer, "_checkpoint_async_with_pinned_memory", _fake_async_copy)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)

    checkpointer._checkpoint_async_with_pinned_memory("iter_000001020", source)


def test_async_checkpoint_poll_publishes_completion_without_next_save() -> None:
    """A main-thread poll must publish a completed save receipt before the next save."""
    checkpointer = object.__new__(TokenizerDistributedCheckpointer)
    checkpointer.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
    checkpointer.checkpoint_in_progress = True
    checkpointer.mp_queue_recv = queue.Queue()
    checkpointer.mp_queue_recv.put(SaveDone(iteration=2000, elapsed_time=87.0, succeeded=True))
    callback_calls: list[tuple[int, float]] = []
    checkpointer.callbacks = SimpleNamespace(
        on_save_checkpoint_success=lambda *, iteration, elapsed_time: callback_calls.append((iteration, elapsed_time))
    )

    assert checkpointer.poll_async_checkpoint_completion() is True
    assert checkpointer.checkpoint_in_progress is False
    assert callback_calls == [(2000, 87.0)]


def test_async_checkpoint_poll_is_nonblocking_and_fail_closed() -> None:
    """An unfinished save returns immediately, while an explicit failed save aborts."""
    checkpointer = object.__new__(TokenizerDistributedCheckpointer)
    checkpointer.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
    checkpointer.checkpoint_in_progress = True
    checkpointer.mp_queue_recv = queue.Queue()
    checkpointer.callbacks = _DummyCallbacks()

    assert checkpointer.poll_async_checkpoint_completion() is False
    assert checkpointer.checkpoint_in_progress is True

    checkpointer.mp_queue_recv.put(SaveDone(iteration=2000, elapsed_time=87.0, succeeded=False))
    with pytest.raises(RuntimeError, match="checkpoint save failed"):
        checkpointer.poll_async_checkpoint_completion()
    assert checkpointer.checkpoint_in_progress is False


def test_async_checkpoint_wait_delegates_only_for_inflight_save(monkeypatch: pytest.MonkeyPatch) -> None:
    """The validation-boundary wait drains one active save and is otherwise a no-op."""
    checkpointer = object.__new__(TokenizerDistributedCheckpointer)
    checkpointer.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
    checkpointer.checkpoint_in_progress = True
    wait_calls = 0

    def fake_wait(_instance: TokenizerDistributedCheckpointer) -> None:
        nonlocal wait_calls
        wait_calls += 1
        checkpointer.checkpoint_in_progress = False

    monkeypatch.setattr(DistributedCheckpointer, "_wait_for_previous_async_checkpoint", fake_wait)

    assert checkpointer.wait_for_async_checkpoint_completion() is True
    assert checkpointer.wait_for_async_checkpoint_completion() is False
    assert wait_calls == 1


def test_save_state_dict_is_detached_from_live_cpu_optimizer_state(tmp_path: Path) -> None:
    """The payload handed to the save thread must not track later optimizer steps.

    AdamW's ``step`` counters live on CPU even for GPU models, so a by-reference CPU move let the
    background writer record steps taken after the save was requested.
    """
    checkpointer = TokenizerCheckpointer(_build_checkpoint_config(), _build_job(tmp_path), callbacks=_DummyCallbacks())
    model = _TinyEmaModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    def train_step() -> None:
        optimizer.zero_grad()
        model.inner(torch.ones(1, 2)).sum().backward()
        optimizer.step()

    train_step()
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    state_dict = checkpointer._build_save_state_dict(
        model, optimizer, scheduler, torch.amp.GradScaler("cpu", enabled=False), iteration=1
    )
    saved_weight = state_dict["model"]["inner.weight"].clone()
    train_step()
    train_step()

    assert [state["step"].item() for state in state_dict["optimizer"]["state"].values()] == [1.0, 1.0]
    torch.testing.assert_close(state_dict["model"]["inner.weight"], saved_weight, rtol=0, atol=0)
    assert state_dict["model"]["inner.weight"].data_ptr() != model.inner.weight.data_ptr()


@pytest.mark.parametrize("optimizer_type", [torch.optim.Adam, torch.optim.AdamW])
def test_dcp_resume_materializes_lazy_optimizer_state_exactly(
    tmp_path: Path,
    optimizer_type: type[torch.optim.Adam] | type[torch.optim.AdamW],
) -> None:
    """Fresh Adam-family optimizers must recover every lazy state leaf and continue exactly."""
    torch.manual_seed(819)
    reference_model = _TinyOptimizerModel()
    reference_optimizer = _build_tiny_optimizer(reference_model, optimizer_type)
    generator = torch.Generator().manual_seed(612)
    inputs = [torch.randn(4, 3, generator=generator) for _ in range(7)]  # 7 x [B,3]
    targets = [torch.randn(4, 2, generator=generator) for _ in range(7)]  # 7 x [B,2]
    for step in range(3):
        _run_tiny_optimizer_step(reference_model, reference_optimizer, inputs[step], targets[step])

    checkpoint_model_state = copy.deepcopy(reference_model.state_dict())
    checkpoint_optimizer_state = copy.deepcopy(reference_optimizer.state_dict())
    assert len(checkpoint_optimizer_state["state"]) == 4
    assert len({param_id for group in checkpoint_optimizer_state["param_groups"] for param_id in group["params"]}) == 5
    checkpoint_path = tmp_path / optimizer_type.__name__
    dcp.save(checkpoint_optimizer_state, storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    resumed_model = _TinyOptimizerModel()
    resumed_model.load_state_dict(checkpoint_model_state, strict=True)
    resumed_optimizer = _build_tiny_optimizer(resumed_model, optimizer_type)
    assert resumed_optimizer.state_dict()["state"] == {}
    initial_optimizer_state = copy.deepcopy(resumed_optimizer.state_dict())
    initial_rng_state = torch.get_rng_state().clone()  # [R]

    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(resumed_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    _assert_nested_state_equal(resumed_optimizer.state_dict(), initial_optimizer_state)
    rng_after_template = torch.get_rng_state()  # [R]
    torch.testing.assert_close(rng_after_template, initial_rng_state, rtol=0, atol=0)
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    proxy.load_state_dict(load_template)

    _assert_nested_state_equal(resumed_optimizer.state_dict(), checkpoint_optimizer_state)
    rng_after_load = torch.get_rng_state()  # [R]
    torch.testing.assert_close(rng_after_load, initial_rng_state, rtol=0, atol=0)
    for step in range(3, 7):
        reference_loss = _run_tiny_optimizer_step(  # []
            reference_model,
            reference_optimizer,
            inputs[step],
            targets[step],
        )
        resumed_loss = _run_tiny_optimizer_step(  # []
            resumed_model,
            resumed_optimizer,
            inputs[step],
            targets[step],
        )
        torch.testing.assert_close(resumed_loss, reference_loss, rtol=0, atol=0)
        _assert_nested_state_equal(resumed_model.state_dict(), reference_model.state_dict())
        _assert_nested_state_equal(resumed_optimizer.state_dict(), reference_optimizer.state_dict())


@pytest.mark.parametrize("optimizer_type", [MuonWithAuxAdamW, Dion2WithAuxAdamW])
def test_dcp_resume_materializes_mixed_orthogonal_state_exactly(
    tmp_path: Path,
    optimizer_type: type[MuonWithAuxAdamW],
) -> None:
    """Mixed FP32 orthogonal/AdamW moments and group steps must resume exactly."""
    reference_model = _TinyOptimizerModel()
    reference_optimizer = optimizer_type(reference_model)
    reference_optimizer.state[reference_model.input.weight]["momentum_buffer"] = torch.full(  # [5,3]
        reference_model.input.weight.shape,
        0.125,
        dtype=torch.float32,
    )
    reference_optimizer.state[reference_model.input.bias]["exp_avg"] = torch.full(  # [5]
        reference_model.input.bias.shape,
        0.25,
        dtype=torch.float32,
    )
    reference_optimizer.state[reference_model.input.bias]["exp_avg_sq"] = torch.full(  # [5]
        reference_model.input.bias.shape,
        0.5,
        dtype=torch.float32,
    )
    reference_optimizer.state[reference_model.output.weight]["momentum_buffer"] = torch.full(  # [2,5]
        reference_model.output.weight.shape,
        0.375,
        dtype=torch.float32,
    )
    reference_optimizer.state[reference_model.output.bias]["exp_avg"] = torch.full(  # [2]
        reference_model.output.bias.shape,
        0.625,
        dtype=torch.float32,
    )
    reference_optimizer.state[reference_model.output.bias]["exp_avg_sq"] = torch.full(  # [2]
        reference_model.output.bias.shape,
        0.75,
        dtype=torch.float32,
    )
    reference_optimizer.param_groups[0]["step"] = 17
    reference_optimizer.param_groups[2]["step"] = 11
    reference_optimizer.param_groups[0]["lr"] = 1.25e-3
    checkpoint_state = copy.deepcopy(reference_optimizer.state_dict())
    checkpoint_path = tmp_path / optimizer_type.__name__
    dcp.save(checkpoint_state, storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    resumed_model = _TinyOptimizerModel()
    resumed_optimizer = optimizer_type(resumed_model)
    assert resumed_optimizer.state_dict()["state"] == {}
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(resumed_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    proxy.load_state_dict(load_template)

    _assert_nested_state_equal(resumed_optimizer.state_dict(), checkpoint_state)
    assert resumed_model.unused not in resumed_optimizer.state
    assert "step" not in resumed_optimizer.param_groups[1]
    assert resumed_optimizer.base_lr_for(resumed_model.input.weight) == pytest.approx(1.25e-3)
    assert resumed_optimizer._param_group_map[id(resumed_model.input.weight)] is resumed_optimizer.param_groups[0]
    for state in resumed_optimizer.state.values():
        for value in state.values():
            assert value.dtype == torch.float32


def test_dcp_resume_discards_historical_muon_runtime_logging_marker(tmp_path: Path) -> None:
    """FSDP-era ``logged_shapes`` bytes must not prevent or survive a Muon resume."""
    reference_model = _TinyOptimizerModel()
    reference_optimizer = MuonWithAuxAdamW(reference_model)
    reference_optimizer.state[reference_model.input.weight]["momentum_buffer"] = torch.full(  # [5,3]
        reference_model.input.weight.shape,
        0.125,
        dtype=torch.float32,
    )
    reference_optimizer.state[reference_model.input.weight]["logged_shapes"] = True
    historical_state = copy.deepcopy(reference_optimizer.state_dict())
    expected_state = copy.deepcopy(historical_state)
    input_weight_id = expected_state["param_groups"][0]["params"][0]
    expected_state["state"][input_weight_id].pop("logged_shapes")
    checkpoint_path = tmp_path / "muon_historical_logged_shapes"
    dcp.save(historical_state, storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    resumed_model = _TinyOptimizerModel()
    resumed_optimizer = MuonWithAuxAdamW(resumed_model)
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(resumed_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    proxy.load_state_dict(load_template)

    _assert_nested_state_equal(resumed_optimizer.state_dict(), expected_state)
    assert "logged_shapes" not in resumed_optimizer.state[resumed_model.input.weight]


def test_tokenizer_dcp_checkpointer_restores_fresh_optimizer_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The tokenizer override must route a real full-state resume through the complete template."""
    torch.manual_seed(902)
    reference_model = _TinyOptimizerModel()
    reference_optimizer = _build_tiny_optimizer(reference_model, torch.optim.AdamW)
    reference_scheduler = torch.optim.lr_scheduler.StepLR(reference_optimizer, step_size=2, gamma=0.7)
    inputs = torch.randn(4, 3)  # [B,3]
    targets = torch.randn(4, 2)  # [B,2]
    for _ in range(3):
        _run_tiny_optimizer_step(reference_model, reference_optimizer, inputs, targets)
        reference_scheduler.step()

    iteration_path = tmp_path / "source" / "checkpoints" / "iter_000000003"
    dcp.save(reference_model.state_dict(), storage_writer=FileSystemWriter(iteration_path / "model"), no_dist=True)
    dcp.save(
        reference_optimizer.state_dict(),
        storage_writer=FileSystemWriter(iteration_path / "optim"),
        no_dist=True,
    )
    dcp.save(
        reference_scheduler.state_dict(),
        storage_writer=FileSystemWriter(iteration_path / "scheduler"),
        no_dist=True,
    )
    dcp.save(
        {"grad_scaler": {}, "iteration": 3},
        storage_writer=FileSystemWriter(iteration_path / "trainer"),
        no_dist=True,
    )

    resumed_model = _TinyOptimizerModel()
    resumed_optimizer = _build_tiny_optimizer(resumed_model, torch.optim.AdamW)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=2, gamma=0.7)
    resumed_scaler = torch.amp.GradScaler("cpu", enabled=False)
    checkpoint_config = _build_checkpoint_config(
        load_path=str(iteration_path),
        load_training_state=True,
        load_path_overrides_resume=True,
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr("cosmos_framework.checkpoint.dcp.dist.barrier", lambda: None)
    monkeypatch.setattr("cosmos_framework.checkpoint.dcp.dist.get_rank", lambda: 0)

    iteration = checkpointer.load(resumed_model, resumed_optimizer, resumed_scheduler, resumed_scaler)

    assert iteration == 3
    _assert_nested_state_equal(resumed_model.state_dict(), reference_model.state_dict())
    _assert_nested_state_equal(resumed_optimizer.state_dict(), reference_optimizer.state_dict())
    _assert_nested_state_equal(resumed_scheduler.state_dict(), reference_scheduler.state_dict())


def test_dcp_resume_rejects_bound_but_unloaded_optimizer_leaf(tmp_path: Path) -> None:
    """A successful-looking partial loader must not silently leave any checkpoint state canary."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    inputs = torch.ones(2, 3)  # [B,3]
    targets = torch.zeros(2, 2)  # [B,2]
    _run_tiny_optimizer_step(model, optimizer, inputs, targets)
    checkpoint_path = tmp_path / "optim"
    dcp.save(optimizer.state_dict(), storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    fresh_model = _TinyOptimizerModel()
    fresh_optimizer = _build_tiny_optimizer(fresh_model, torch.optim.AdamW)
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(fresh_optimizer, reader.read_metadata)
    untouched_template = proxy.state_dict()
    untouched_template["param_groups"][0]["lr"] = pickle.loads(
        pickle.dumps(untouched_template["param_groups"][0]["lr"])
    )

    with pytest.raises(ValueError, match="was bound but not loaded"):
        proxy.load_state_dict(untouched_template)
    assert fresh_optimizer.state_dict()["state"] == {}


@pytest.mark.parametrize(
    ("corruption", "expected_message"),
    [("shape", "shape mismatch"), ("dtype", "dtype mismatch"), ("parameter_id", "cannot bind parameter ID")],
)
def test_dcp_resume_rejects_corrupt_optimizer_metadata(
    tmp_path: Path,
    corruption: str,
    expected_message: str,
) -> None:
    """Corrupt state identity, shape, and dtype must fail before optimizer mutation."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    inputs = torch.ones(2, 3)  # [B,3]
    targets = torch.zeros(2, 2)  # [B,2]
    _run_tiny_optimizer_step(model, optimizer, inputs, targets)
    checkpoint_path = tmp_path / "optim"
    dcp.save(optimizer.state_dict(), storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)
    reader = FileSystemReader(checkpoint_path)
    metadata = copy.deepcopy(reader.read_metadata())
    state_key = "state.0.exp_avg"
    state_metadata = metadata.state_dict_metadata[state_key]
    assert isinstance(state_metadata, TensorStorageMetadata)
    if corruption == "shape":
        state_metadata.size = torch.Size([99])
    elif corruption == "dtype":
        state_metadata.properties.dtype = torch.float64
    else:
        corrupt_key = "state.99.exp_avg"
        metadata.state_dict_metadata[corrupt_key] = metadata.state_dict_metadata.pop(state_key)
        metadata.planner_data[corrupt_key] = ("state", "99", "exp_avg")
        del metadata.planner_data[state_key]

    fresh_model = _TinyOptimizerModel()
    fresh_optimizer = _build_tiny_optimizer(fresh_model, torch.optim.AdamW)
    proxy = _OptimizerDcpLoadProxy(fresh_optimizer, lambda: metadata)
    with pytest.raises(ValueError, match=expected_message):
        proxy.state_dict()
    assert fresh_optimizer.state_dict()["state"] == {}


def test_dcp_resume_rejects_corrupt_loaded_group_value(tmp_path: Path) -> None:
    """Loaded hyperparameters must be validated before public optimizer mutation."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    checkpoint_path = tmp_path / "optim"
    dcp.save(optimizer.state_dict(), storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    fresh_model = _TinyOptimizerModel()
    fresh_optimizer = _build_tiny_optimizer(fresh_model, torch.optim.AdamW)
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(fresh_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    load_template["param_groups"][0]["lr"] = "not-a-number"

    with pytest.raises(ValueError, match="lr must be a finite numeric scalar"):
        proxy.load_state_dict(load_template)
    assert fresh_optimizer.state_dict()["state"] == {}


@pytest.mark.parametrize("step_storage", ["tensor", "bytes"])
def test_dcp_resume_rejects_fractional_adamw_step_atomically(tmp_path: Path, step_storage: str) -> None:
    """Tensor and historical numeric steps must be integral before optimizer mutation."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    inputs = torch.ones(2, 3)  # [B,3]
    targets = torch.zeros(2, 2)  # [B,2]
    _run_tiny_optimizer_step(model, optimizer, inputs, targets)
    checkpoint_state = copy.deepcopy(optimizer.state_dict())
    if step_storage == "bytes":
        for state in checkpoint_state["state"].values():
            state["step"] = 1.5
    checkpoint_path = tmp_path / step_storage
    dcp.save(checkpoint_state, storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    fresh_model = _TinyOptimizerModel()
    fresh_optimizer = _build_tiny_optimizer(fresh_model, torch.optim.AdamW)
    initial_optimizer_state = copy.deepcopy(fresh_optimizer.state_dict())
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(fresh_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    if step_storage == "tensor":
        step = load_template["state"][0]["step"]
        assert torch.is_tensor(step)
        step.fill_(1.5)  # []

    with pytest.raises(ValueError, match="must be an integer-valued step"):
        proxy.load_state_dict(load_template)
    _assert_nested_state_equal(fresh_optimizer.state_dict(), initial_optimizer_state)


def test_dcp_resume_rejects_unqualified_capturable_adamw(tmp_path: Path) -> None:
    """Unsupported optimizer modes must fail before allocating checkpoint state."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    checkpoint_path = tmp_path / "optim"
    dcp.save(optimizer.state_dict(), storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    fresh_model = _TinyOptimizerModel()
    fresh_optimizer = torch.optim.AdamW(
        [
            {"params": [*fresh_model.input.parameters(), fresh_model.unused], "lr": 2.0e-3, "name": "input"},
            {"params": list(fresh_model.output.parameters()), "lr": 7.0e-4, "name": "output"},
        ],
        capturable=True,
    )
    proxy = _OptimizerDcpLoadProxy(fresh_optimizer, FileSystemReader(checkpoint_path).read_metadata)

    with pytest.raises(ValueError, match="does not support adamw parameter group 0 mode"):
        proxy.state_dict()
    assert fresh_optimizer.state_dict()["state"] == {}


def test_dcp_resume_accepts_empty_lazy_optimizer_checkpoint(tmp_path: Path) -> None:
    """Iteration-zero checkpoints must restore groups while preserving empty lazy state."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    checkpoint_state = copy.deepcopy(optimizer.state_dict())
    checkpoint_path = tmp_path / "optim"
    dcp.save(checkpoint_state, storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    fresh_model = _TinyOptimizerModel()
    fresh_optimizer = _build_tiny_optimizer(fresh_model, torch.optim.AdamW)
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(fresh_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    proxy.load_state_dict(load_template)

    _assert_nested_state_equal(fresh_optimizer.state_dict(), checkpoint_state)


def test_dcp_resume_accepts_historical_adamw_step_and_group_defaults(tmp_path: Path) -> None:
    """Historical integer steps and absent modern group defaults must remain loadable."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    inputs = torch.ones(2, 3)  # [B,3]
    targets = torch.zeros(2, 2)  # [B,2]
    _run_tiny_optimizer_step(model, optimizer, inputs, targets)
    expected_state = copy.deepcopy(optimizer.state_dict())
    historical_state = copy.deepcopy(expected_state)
    for state in historical_state["state"].values():
        state["step"] = int(state["step"].item())
    for group in historical_state["param_groups"]:
        for field_name in (
            "capturable",
            "decoupled_weight_decay",
            "differentiable",
            "foreach",
            "fused",
            "maximize",
        ):
            group.pop(field_name, None)
    checkpoint_path = tmp_path / "optim"
    dcp.save(historical_state, storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    fresh_model = _TinyOptimizerModel()
    fresh_optimizer = _build_tiny_optimizer(fresh_model, torch.optim.AdamW)
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(fresh_optimizer, reader.read_metadata)
    load_template = proxy.state_dict()
    dcp.load(load_template, storage_reader=reader, no_dist=True)
    proxy.load_state_dict(load_template)

    _assert_nested_state_equal(fresh_optimizer.state_dict(), expected_state)


def test_dcp_resume_rejects_optimizer_parameter_group_reordering(tmp_path: Path) -> None:
    """Named groups must not bind checkpoint moments to a reordered live group."""
    model = _TinyOptimizerModel()
    optimizer = _build_tiny_optimizer(model, torch.optim.AdamW)
    inputs = torch.ones(2, 3)  # [B,3]
    targets = torch.zeros(2, 2)  # [B,2]
    _run_tiny_optimizer_step(model, optimizer, inputs, targets)
    checkpoint_path = tmp_path / "optim"
    dcp.save(optimizer.state_dict(), storage_writer=FileSystemWriter(checkpoint_path), no_dist=True)

    fresh_model = _TinyOptimizerModel()
    reordered_optimizer = torch.optim.AdamW(
        [
            {"params": list(fresh_model.output.parameters()), "lr": 7.0e-4, "name": "output"},
            {
                "params": [*fresh_model.input.parameters(), fresh_model.unused],
                "lr": 2.0e-3,
                "name": "input",
            },
        ]
    )
    reader = FileSystemReader(checkpoint_path)
    proxy = _OptimizerDcpLoadProxy(reordered_optimizer, reader.read_metadata)
    with pytest.raises(ValueError, match="mismatch"):
        load_template = proxy.state_dict()
        dcp.load(load_template, storage_reader=reader, no_dist=True)
        proxy.load_state_dict(load_template)
    assert reordered_optimizer.state_dict()["state"] == {}


def test_load_torch_checkpoint_uses_easy_io_with_safe_weights_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tokenizer checkpoint loads should go through easy_io with safe tensor-only unpickling."""
    calls: dict[str, Any] = {}

    def _fake_easy_io_load(file: str, **kwargs: Any) -> dict[str, torch.Tensor]:
        calls["file"] = file
        calls.update(kwargs)
        return {"weight": torch.tensor([1.0])}

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpoint_io.easy_io.load", _fake_easy_io_load
    )

    state_dict = load_torch_checkpoint(
        "s3://bucket/checkpoints/iter_000000001.pt",
        map_location="cpu",
        s3_credential="credentials/gcp_training.secret",
    )

    assert state_dict["weight"].item() == 1.0
    assert calls["file"] == "s3://bucket/checkpoints/iter_000000001.pt"
    assert calls["backend_args"] == {
        "backend": "s3",
        "s3_credential_path": "credentials/gcp_training.secret",
    }
    assert calls["map_location"] == "cpu"
    assert calls["weights_only"] is True


def test_local_checkpoint_mmap_fallback_remains_weights_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An mmap compatibility retry must never fall back to unrestricted pickle loading."""
    calls: list[dict[str, Any]] = []

    def fake_torch_load(_path: str | Path, **kwargs: Any) -> dict[str, int]:
        calls.append(kwargs)
        if kwargs.get("mmap") is True:
            raise TypeError("mmap is unsupported")
        return {"value": 1}

    monkeypatch.setattr(torch, "load", fake_torch_load)

    checkpoint = load_local_torch_checkpoint(tmp_path / "weights.pt", mmap=True)

    assert checkpoint == {"value": 1}
    assert calls == [
        {"map_location": "cpu", "weights_only": True, "mmap": True},
        {"map_location": "cpu", "weights_only": True},
    ]


def test_local_checkpoint_mmap_falls_back_for_legacy_non_zip_serialization(tmp_path: Path) -> None:
    """Actual old-format torch checkpoints should retain local-load compatibility."""
    checkpoint_path = tmp_path / "legacy_non_zip.pt"
    weight = torch.tensor([1.0])  # [1]
    torch.save(
        {"weight": weight},
        checkpoint_path,
        _use_new_zipfile_serialization=False,
    )

    checkpoint = load_local_torch_checkpoint(checkpoint_path, mmap=True)

    torch.testing.assert_close(checkpoint["weight"], weight)  # [1]


def test_local_checkpoint_mmap_propagates_unrelated_runtime_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The non-ZIP compatibility retry must not hide corrupt-checkpoint errors."""

    def fake_torch_load(_path: str | Path, **_kwargs: Any) -> dict[str, int]:
        raise RuntimeError("checkpoint payload is corrupt")

    monkeypatch.setattr(torch, "load", fake_torch_load)

    with pytest.raises(RuntimeError, match="checkpoint payload is corrupt"):
        load_local_torch_checkpoint(tmp_path / "weights.pt", mmap=True)


def test_local_checkpoint_mmap_propagates_partial_legacy_error_matches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Separated legacy-error fragments must not trigger a compatibility retry."""
    error_message = (
        "mmap can only be used with files saved with a supported archive; "
        "unrelated option: _use_new_zipfile_serialization=True"
    )

    def fake_torch_load(_path: str | Path, **_kwargs: Any) -> dict[str, int]:
        raise RuntimeError(error_message)

    monkeypatch.setattr(torch, "load", fake_torch_load)

    with pytest.raises(RuntimeError, match="supported archive"):
        load_local_torch_checkpoint(tmp_path / "weights.pt", mmap=True)


def test_load_torch_checkpoint_allows_omegaconf_resume_metadata(tmp_path: Path) -> None:
    """Older tokenizer checkpoints can contain OmegaConf containers in resume metadata."""
    checkpoint_path = tmp_path / "omega_resume.pt"
    torch.save(
        {
            "model": {"weight": torch.tensor([1.0])},
            "scheduler": {"milestones": OmegaConf.create([1, 2, 3])},
        },
        checkpoint_path,
    )

    state_dict = load_torch_checkpoint(checkpoint_path, map_location="cpu")

    assert state_dict["model"]["weight"].item() == 1.0
    assert list(state_dict["scheduler"]["milestones"]) == [1, 2, 3]


def test_checkpointer_prefers_explicit_load_path_when_requested(tmp_path: Path) -> None:
    """Explicit resume paths should override same-run latest checkpoint markers."""
    local_run_dir = tmp_path / "local_run" / "checkpoints"
    local_run_dir.mkdir(parents=True)

    latest_checkpoint_path = local_run_dir / "iter_000000010.pt"
    manual_checkpoint_path = tmp_path / "manual_resume.pt"
    torch.save(_build_checkpoint_state(iteration=10), latest_checkpoint_path)
    torch.save(_build_checkpoint_state(iteration=25), manual_checkpoint_path)
    (local_run_dir / "latest_checkpoint.txt").write_text("iter_000000010.pt\n", encoding="utf-8")

    checkpoint_config = _build_checkpoint_config(
        load_path=str(manual_checkpoint_path),
        load_training_state=True,
        only_load_scheduler_state=False,
        load_path_overrides_resume=True,
    )
    checkpointer = TokenizerCheckpointer(checkpoint_config, _build_job(tmp_path), callbacks=_DummyCallbacks())

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 25
    assert model.loaded_state is not None
    assert model.loaded_state["state_dict"]["weight"].item() == 25
    assert optimizer.loaded_state == {"iteration": 25}
    assert scheduler.loaded_state == {"iteration": 25}
    assert grad_scaler.loaded_state == {"iteration": 25}


def test_dcp_checkpointer_loads_legacy_pt_bootstrap_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """DCP tokenizer jobs should still warm-start from existing legacy ``.pt`` checkpoints."""
    bootstrap_checkpoint_path = tmp_path / "bootstrap.pt"
    torch.save(_build_checkpoint_state(iteration=25), bootstrap_checkpoint_path)
    local_load_calls: list[tuple[Path, bool]] = []
    release_calls: list[None] = []

    def _record_local_load(
        checkpoint_path: str | Path,
        *,
        map_location: Any,
        mmap: bool,
    ) -> Any:
        local_load_calls.append((Path(checkpoint_path), mmap))
        return load_local_torch_checkpoint(checkpoint_path, map_location=map_location, mmap=mmap)

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.load_local_torch_checkpoint",
        _record_local_load,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer._release_legacy_checkpoint_host_memory",
        lambda: release_calls.append(None),
    )

    checkpoint_config = _build_checkpoint_config(
        load_path=str(bootstrap_checkpoint_path),
        load_training_state=False,
        only_load_scheduler_state=False,
        load_path_overrides_resume=False,
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 0
    assert model.loaded_state is not None
    assert model.loaded_state["state_dict"]["weight"].item() == 25
    assert optimizer.loaded_state is None
    assert scheduler.loaded_state is None
    assert grad_scaler.loaded_state is None
    assert local_load_calls == [(bootstrap_checkpoint_path, True)]
    assert release_calls == [None]


@pytest.mark.parametrize("checkpointer_type", [TokenizerCheckpointer, TokenizerDistributedCheckpointer])
def test_tokenizer_checkpointers_reject_warm_start_exclusions_for_legacy_pt(
    checkpointer_type: type[TokenizerCheckpointer] | type[TokenizerDistributedCheckpointer],
    tmp_path: Path,
) -> None:
    """Legacy checkpoints must not silently ignore warm-start component exclusions."""
    bootstrap_checkpoint_path = tmp_path / "bootstrap.pt"
    torch.save(_build_checkpoint_state(iteration=25), bootstrap_checkpoint_path)
    checkpoint_config = _build_checkpoint_config(
        load_path=str(bootstrap_checkpoint_path),
        load_training_state=True,
        keys_not_to_resume=["scheduler"],
    )
    checkpointer = checkpointer_type(checkpoint_config, _build_job(tmp_path), callbacks=_DummyCallbacks())

    with pytest.raises(
        ValueError,
        match="keys_not_to_resume is not supported for legacy tokenizer \\.pt checkpoints",
    ):
        checkpointer.load(_DummyModel(), _DummyStateful(), _DummyStateful(), _DummyStateful())


def test_shape_compatible_key_guard_uses_prefixes_without_substring_overmatch() -> None:
    """A protected component name nested under another prefix must not be matched incidentally."""
    from cosmos_framework.checkpoint.uniae.checkpointer import (
        _validate_required_shape_compatible_model_keys,
    )

    model = torch.nn.Module()
    model.unrelated = torch.nn.Module()
    model.unrelated.network = torch.nn.Module()
    model.unrelated.network.projector = torch.nn.Linear(4, 6, bias=False)
    checkpoint_state = {
        "unrelated.network.projector.weight": torch.zeros(3, 4),  # [3,4]
    }

    _validate_required_shape_compatible_model_keys(
        model,
        checkpoint_state,
        key_patterns=["network.projector."],
        checkpoint_path="/tmp/unrelated.pt",
    )


def test_dcp_checkpointer_prefers_explicit_iteration_directory_when_requested(tmp_path: Path) -> None:
    """An explicit full-state DCP restore must win over a same-run latest marker."""
    local_run_dir = tmp_path / "local_run" / "checkpoints"
    local_run_dir.mkdir(parents=True)
    (local_run_dir / "latest_checkpoint.txt").write_text("iter_000000500\n", encoding="utf-8")
    explicit_checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"

    checkpoint_config = _build_checkpoint_config(
        load_path=str(explicit_checkpoint_path),
        load_training_state=True,
        load_path_overrides_resume=True,
        keys_not_to_resume=["dataloader"],
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    resume_keys, source = checkpointer.keys_to_resume_during_load()
    checkpoint_path = None if source is None else source.path
    warm_start = None if source is None else source.warm_start

    assert resume_keys == set(checkpointer.CHECKPOINT_KEYS).difference({"dataloader"})
    assert checkpoint_path == str(explicit_checkpoint_path)
    assert warm_start is True


def test_dcp_checkpointer_rejects_partial_optimizer_binding_for_explicit_full_state_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An explicit full-state load remains a warm start for optimizer safety checks."""
    checkpoint_config = _build_checkpoint_config(
        load_path=str(tmp_path / "source_run" / "checkpoints" / "iter_000000100"),
        load_training_state=True,
        load_path_overrides_resume=True,
    )
    checkpoint_config.keys_to_skip_loading = ["obsolete"]
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr(checkpointer, "_validate_selected_dcp_rq_depth", _skip_dcp_model_preflight)

    with pytest.raises(ValueError, match="partial optimizer-state binding is undefined"):
        checkpointer._load_dcp_checkpoint(
            _DummyModel(),
            _DummyStateful(),  # type: ignore[arg-type]
            _DummyStateful(),  # type: ignore[arg-type]
            _DummyStateful(),  # type: ignore[arg-type]
        )


def test_dcp_checkpointer_rejects_historical_rq_depth_before_loading(tmp_path: Path) -> None:
    """Trainer DCP restore must reject archived configs that instantiate too few RQ stages."""
    from torch.distributed.checkpoint import save

    checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    save(
        _TinyRQModel(depth=4).state_dict(),
        checkpoint_id=str(checkpoint_path / "model"),
        no_dist=True,
    )
    checkpoint_config = _build_checkpoint_config(
        load_path=str(checkpoint_path),
        load_training_state=False,
        load_path_overrides_resume=True,
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    with pytest.raises(ValueError, match=r"instantiated model has 1 stage\(s\), but the checkpoint contains 4"):
        checkpointer._validate_selected_dcp_rq_depth(
            _TinyRQModel(depth=1),
            ({"model"}, checkpointer._warm_start_load_source(str(checkpoint_path))),
        )


def test_dcp_checkpointer_strict_resume_rejects_checkpoint_only_model_key(tmp_path: Path) -> None:
    """Strict DCP restore must reject metadata entries absent from the destination model."""
    from torch.distributed.checkpoint import save

    checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    save(
        {
            "weight": torch.full((1, 1), 7.0),  # [1,1]
            "obsolete.weight": torch.full((1, 1), 11.0),  # [1,1]
        },
        checkpoint_id=str(checkpoint_path / "model"),
        no_dist=True,
    )
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(
            load_path=str(checkpoint_path),
            load_training_state=False,
            load_path_overrides_resume=True,
        ),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    with pytest.raises(ValueError, match=r"unexpected checkpoint key\(s\).*obsolete\.weight"):
        checkpointer._validate_selected_dcp_rq_depth(
            torch.nn.Linear(1, 1, bias=False),
            ({"model"}, checkpointer._warm_start_load_source(str(checkpoint_path))),
        )


def test_dcp_checkpointer_strict_warm_start_allows_explicitly_skipped_model_key(tmp_path: Path) -> None:
    """Strict warm starts should exclude configured skip patterns from both key sets."""
    from torch.distributed.checkpoint import save

    checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    save(
        {
            "weight": torch.full((1, 1), 7.0),  # [1,1]
            "obsolete.weight": torch.full((1, 1), 11.0),  # [1,1]
        },
        checkpoint_id=str(checkpoint_path / "model"),
        no_dist=True,
    )
    checkpoint_config = _build_checkpoint_config(
        load_path=str(checkpoint_path),
        load_training_state=False,
        load_path_overrides_resume=True,
    )
    checkpoint_config.keys_to_skip_loading = ["obsolete"]
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    checkpoint_model_keys = checkpointer._validate_selected_dcp_rq_depth(
        torch.nn.Linear(1, 1, bias=False),
        ({"model"}, checkpointer._warm_start_load_source(str(checkpoint_path))),
    )

    assert checkpoint_model_keys == {"weight"}


def test_dcp_checkpointer_partial_rq_skip_validates_raw_checkpoint_depth(tmp_path: Path) -> None:
    """Partial RQ warm-start skips must not make a full-depth checkpoint appear shallower."""
    from torch.distributed.checkpoint import save

    checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    model = _TinyRQModel(depth=4)
    save(
        model.state_dict(),
        checkpoint_id=str(checkpoint_path / "model"),
        no_dist=True,
    )
    checkpoint_config = _build_checkpoint_config(
        load_path=str(checkpoint_path),
        load_training_state=False,
        load_path_overrides_resume=True,
    )
    checkpoint_config.keys_to_skip_loading = ["codebooks.3"]
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    checkpoint_model_keys = checkpointer._validate_selected_dcp_rq_depth(
        model,
        ({"model"}, checkpointer._warm_start_load_source(str(checkpoint_path))),
    )

    assert checkpoint_model_keys == {
        "network.quantizer.codebooks.0.weight",
        "network.quantizer.codebooks.1.weight",
        "network.quantizer.codebooks.2.weight",
    }


def test_rq_depth_validation_uses_module_names_without_state_dict() -> None:
    """Topology validation must not construct a full model state mapping."""
    from cosmos_framework.checkpoint.uniae.checkpoint_io import validate_rq_checkpoint_depth

    class _StateDictForbiddenRQModel(_TinyRQModel):
        def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            raise AssertionError("RQ topology validation must not call state_dict().")

    model = _StateDictForbiddenRQModel(depth=1)
    shared_codebook = model.network.quantizer.codebooks[0]
    model.network.quantizer.codebooks = torch.nn.ModuleList([shared_codebook] * 4)
    with pytest.raises(ValueError, match=r"instantiated model has 4 stage\(s\), but the checkpoint contains 1"):
        validate_rq_checkpoint_depth(
            model,
            {"network.quantizer.codebooks.0.weight"},
            checkpoint_path="historical_rq",
        )


def test_dcp_checkpointer_rejects_historical_legacy_rq_depth_before_loading(tmp_path: Path) -> None:
    """Legacy trainer warm starts must enforce the same RQ topology contract as DCP."""
    checkpoint_path = tmp_path / "historical_rq.pt"
    torch.save({"model": _TinyRQModel(depth=4).state_dict(), "iteration": 0}, checkpoint_path)
    checkpoint_config = _build_checkpoint_config(
        load_path=str(checkpoint_path),
        load_training_state=False,
        load_path_overrides_resume=True,
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    with pytest.raises(ValueError, match=r"instantiated model has 1 stage\(s\), but the checkpoint contains 4"):
        checkpointer._load_legacy_torch_checkpoint(
            str(checkpoint_path),
            _TinyRQModel(depth=1),
            optimizer=None,
            scheduler=None,
            grad_scaler=None,
            resume=False,
            only_resume_scheduler=False,
        )


def test_dcp_checkpointer_keeps_existing_relative_iteration_directory_local(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An existing relative DCP directory must not be rewritten as an object-store key."""
    monkeypatch.chdir(tmp_path)
    explicit_checkpoint_path = Path("source_run/checkpoints/iter_000000100")
    explicit_checkpoint_path.mkdir(parents=True)
    checkpoint_config = _build_checkpoint_config(
        load_path=str(explicit_checkpoint_path),
        load_training_state=True,
        load_path_overrides_resume=True,
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    checkpointer.load_s3_backend_key = True

    resume_keys, source = checkpointer.keys_to_resume_during_load()
    checkpoint_path = None if source is None else source.path
    warm_start = None if source is None else source.warm_start

    assert resume_keys == set(checkpointer.CHECKPOINT_KEYS)
    assert checkpoint_path == str(explicit_checkpoint_path)
    assert warm_start is True


def test_dcp_checkpointer_loads_explicit_local_iteration_with_filesystem_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A local DCP override must bypass the configured object-store reader for every component."""
    explicit_checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    (explicit_checkpoint_path / "model").mkdir(parents=True)
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="bootstrap-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path=str(explicit_checkpoint_path),
        load_training_state=True,
        load_path_overrides_resume=True,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    configured_backend_key = checkpointer.load_s3_backend_key
    observed: dict[str, Any] = {}

    def _fake_dcp_load(
        instance: TokenizerDistributedCheckpointer,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        del model, optimizer, scheduler, grad_scaler
        observed["load_from_object_store"] = instance.load_from_object_store
        observed["load_s3_backend_key"] = instance.load_s3_backend_key
        resume_keys, source = instance.keys_to_resume_during_load()
        checkpoint_path = None if source is None else source.path
        warm_start = None if source is None else source.warm_start
        assert resume_keys == set(instance.CHECKPOINT_KEYS)
        assert checkpoint_path == str(explicit_checkpoint_path)
        assert warm_start is True
        instance._check_checkpoint_exists(source)
        storage_reader = instance.get_storage_reader(os.path.join(source.path, "model"), source)
        observed["storage_reader"] = type(storage_reader).__name__
        return 100

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.DistributedCheckpointer.load",
        _fake_dcp_load,
    )
    monkeypatch.setattr(checkpointer, "_validate_selected_dcp_rq_depth", _skip_dcp_model_preflight)

    iteration = checkpointer.load(_DummyModel(), _DummyStateful(), _DummyStateful(), _DummyStateful())

    assert iteration == 100
    assert observed == {
        "load_from_object_store": False,
        "load_s3_backend_key": None,
        "storage_reader": "FileSystemReader",
    }
    assert checkpointer.load_from_object_store is True
    assert checkpointer.load_s3_backend_key == configured_backend_key


def test_dcp_checkpointer_bootstraps_local_iteration_without_override_when_no_latest_marker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Autoresubmit-safe bootstrap should use local DCP when no same-run checkpoint exists."""
    explicit_checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    (explicit_checkpoint_path / "model").mkdir(parents=True)
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="bootstrap-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path=str(explicit_checkpoint_path),
        load_training_state=True,
        load_path_overrides_resume=False,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    configured_backend_key = checkpointer.load_s3_backend_key
    latest_marker_checks: list[tuple[bool, str | None]] = []
    observed: dict[str, Any] = {}

    def _read_latest_checkpoint_file() -> str | None:
        latest_marker_checks.append((checkpointer.load_from_object_store, checkpointer.load_s3_backend_key))
        return None

    def _fake_dcp_load(
        instance: TokenizerDistributedCheckpointer,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        del model, optimizer, scheduler, grad_scaler
        observed["load_from_object_store"] = instance.load_from_object_store
        observed["load_s3_backend_key"] = instance.load_s3_backend_key
        resume_keys, source = instance.keys_to_resume_during_load()
        checkpoint_path = None if source is None else source.path
        warm_start = None if source is None else source.warm_start
        assert resume_keys == set(instance.CHECKPOINT_KEYS)
        assert checkpoint_path == str(explicit_checkpoint_path)
        assert warm_start is True
        instance._check_checkpoint_exists(source)
        observed["storage_reader"] = type(
            instance.get_storage_reader(os.path.join(source.path, "model"), source)
        ).__name__
        return 100

    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", _read_latest_checkpoint_file)
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.DistributedCheckpointer.load",
        _fake_dcp_load,
    )
    monkeypatch.setattr(checkpointer, "_validate_selected_dcp_rq_depth", _skip_dcp_model_preflight)

    iteration = checkpointer.load(_DummyModel(), _DummyStateful(), _DummyStateful(), _DummyStateful())

    assert iteration == 100
    assert latest_marker_checks == [(True, configured_backend_key), (False, None)]
    assert observed == {
        "load_from_object_store": False,
        "load_s3_backend_key": None,
        "storage_reader": "FileSystemReader",
    }
    assert checkpointer.load_from_object_store is True
    assert checkpointer.load_s3_backend_key == configured_backend_key


def test_dcp_checkpointer_prefers_same_run_marker_over_local_bootstrap_without_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Autoresubmit must continue the same run instead of replaying a local bootstrap."""
    explicit_checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    explicit_checkpoint_path.mkdir(parents=True)
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="bootstrap-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path=str(explicit_checkpoint_path),
        load_training_state=True,
        load_path_overrides_resume=False,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    observed: dict[str, Any] = {}

    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", lambda: "iter_000000150")
    # Precedence only: the pointer target counts as complete (completeness has its own tests in dcp_test.py).
    monkeypatch.setattr(checkpointer, "_checkpoint_problem", lambda source, layout=None: None)

    def _fake_dcp_load(
        instance: TokenizerDistributedCheckpointer,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        del model, optimizer, scheduler, grad_scaler
        observed["load_from_object_store"] = instance.load_from_object_store
        observed["load_s3_backend_key"] = instance.load_s3_backend_key
        return 150

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.DistributedCheckpointer.load",
        _fake_dcp_load,
    )
    monkeypatch.setattr(checkpointer, "_validate_selected_dcp_rq_depth", _skip_dcp_model_preflight)

    iteration = checkpointer.load(_DummyModel(), _DummyStateful(), _DummyStateful(), _DummyStateful())

    assert iteration == 150
    assert observed == {
        "load_from_object_store": True,
        "load_s3_backend_key": "_ckpt_s3_loader",
    }


def test_dcp_checkpointer_prefers_same_run_dcp_marker_over_legacy_bootstrap_without_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A legacy model bootstrap must not replay after this run writes DCP state."""
    bootstrap_path = tmp_path / "bootstrap.pt"
    torch.save({"model": {"weight": torch.tensor([1.0])}}, bootstrap_path)
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="resume-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path=str(bootstrap_path),
        load_training_state=False,
        load_path_overrides_resume=False,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    job = _build_job(tmp_path)
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        job,
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", lambda: "iter_000000150")
    # Precedence only: the pointer target counts as complete (completeness has its own tests in dcp_test.py).
    monkeypatch.setattr(checkpointer, "_checkpoint_problem", lambda source, layout=None: None)

    def _fake_dcp_load(
        instance: TokenizerDistributedCheckpointer,
        model: ModelStatePort,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_scaler: torch.amp.GradScaler | None = None,
    ) -> int:
        del model, optimizer, scheduler, grad_scaler
        resume_keys, source = instance.keys_to_resume_during_load()
        checkpoint_path = None if source is None else source.path
        warm_start = None if source is None else source.warm_start
        assert resume_keys == set(instance.CHECKPOINT_KEYS)
        assert checkpoint_path == f"{instance.save_dirname}/iter_000000150"
        assert warm_start is False
        return 150

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.DistributedCheckpointer.load",
        _fake_dcp_load,
    )
    monkeypatch.setattr(checkpointer, "_validate_selected_dcp_rq_depth", _skip_dcp_model_preflight)

    iteration = checkpointer.load(_DummyModel(), _DummyStateful(), _DummyStateful(), _DummyStateful())

    assert iteration == 150


def test_dcp_checkpointer_preserves_explicit_remote_iteration_uri_without_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fully qualified remote DCP URI must not receive a second bucket prefix."""
    explicit_checkpoint_path = "s3://source-bucket/source_run/checkpoints/iter_000000100"
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="resume-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path=explicit_checkpoint_path,
        load_training_state=True,
        load_path_overrides_resume=False,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", lambda: None)

    resume_keys, source = checkpointer.keys_to_resume_during_load()
    checkpoint_path = None if source is None else source.path
    warm_start = None if source is None else source.warm_start

    assert resume_keys == set(checkpointer.CHECKPOINT_KEYS)
    assert checkpoint_path == explicit_checkpoint_path
    assert warm_start is True


def test_dcp_checkpointer_skips_warm_start_only_keys_for_explicit_remote_uri(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    explicit_checkpoint_path = "s3://source-bucket/source_run/checkpoints/iter_000000100"
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="resume-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path=explicit_checkpoint_path,
        load_training_state=True,
        keys_not_to_resume=["dataloader"],
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", lambda: None)

    resume_keys, source = checkpointer.keys_to_resume_during_load()

    assert resume_keys == set(checkpointer.CHECKPOINT_KEYS).difference({"dataloader"})
    assert source is not None
    assert source.warm_start is True


def test_dcp_checkpointer_prefers_same_run_marker_over_remote_uri_without_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A same-run remote marker must still take precedence over an explicit remote bootstrap."""
    job = _build_job(tmp_path)
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="resume-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path="s3://source-bucket/source_run/checkpoints/iter_000000100",
        load_training_state=True,
        load_path_overrides_resume=False,
        keys_not_to_resume=["dataloader"],
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        job,
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", lambda: "iter_000000150")
    # Precedence only: the pointer target counts as complete (completeness has its own tests in dcp_test.py).
    monkeypatch.setattr(checkpointer, "_checkpoint_problem", lambda source, layout=None: None)

    resume_keys, source = checkpointer.keys_to_resume_during_load()
    checkpoint_path = None if source is None else source.path
    warm_start = None if source is None else source.warm_start

    assert resume_keys == set(checkpointer.CHECKPOINT_KEYS)
    assert checkpoint_path == f"{checkpointer.save_dirname}/iter_000000150"
    assert warm_start is False


def test_dcp_checkpointer_resolves_latest_iteration_from_explicit_remote_run_uri(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fully qualified remote run root should retain base latest-marker resolution."""
    explicit_run_path = "s3://source-bucket/source_run"
    latest_checkpoint_path = f"{explicit_run_path}/checkpoints/latest_checkpoint.txt"
    checkpoint_config = _build_checkpoint_config(
        load_from_object_store=ObjectStoreConfig(
            enabled=True,
            bucket="resume-bucket",
            credentials="credentials/gcp_training.secret",
        ),
        load_path=explicit_run_path,
        load_training_state=False,
        load_path_overrides_resume=False,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", lambda: None)
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.easy_io.exists",
        lambda path, backend_key: (path, backend_key) == (latest_checkpoint_path, "_ckpt_s3_loader"),
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.easy_io.load",
        lambda path, backend_key: (
            "iter_000000125\n" if (path, backend_key) == (latest_checkpoint_path, "_ckpt_s3_loader") else None
        ),
    )

    resume_keys, source = checkpointer.keys_to_resume_during_load()
    checkpoint_path = None if source is None else source.path
    warm_start = None if source is None else source.warm_start

    assert resume_keys == {"model"}
    assert checkpoint_path == f"{explicit_run_path}/checkpoints/iter_000000125"
    assert warm_start is True


def test_dcp_checkpointer_resumes_legacy_pt_latest_checkpoint(tmp_path: Path) -> None:
    """DCP tokenizer jobs should migrate same-run legacy latest markers without losing state."""
    local_run_dir = tmp_path / "local_run" / "checkpoints"
    local_run_dir.mkdir(parents=True)

    latest_checkpoint_path = local_run_dir / "iter_000000040.pt"
    torch.save(_build_checkpoint_state(iteration=40), latest_checkpoint_path)
    (local_run_dir / "latest_checkpoint.txt").write_text("iter_000000040.pt\n", encoding="utf-8")

    checkpoint_config = _build_checkpoint_config()
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 40
    assert model.loaded_state is not None
    assert model.loaded_state["state_dict"]["weight"].item() == 40
    assert optimizer.loaded_state == {"iteration": 40}
    assert scheduler.loaded_state == {"iteration": 40}
    assert grad_scaler.loaded_state == {"iteration": 40}


def test_dcp_checkpointer_selects_legacy_same_run_checkpoint_from_save_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Legacy same-run migration must use save-side paths and credentials."""
    save_store = ObjectStoreConfig(
        enabled=True,
        bucket="save-bucket",
        credentials="credentials/save.secret",
    )
    load_store = ObjectStoreConfig(
        enabled=True,
        bucket="load-bucket",
        credentials="credentials/load.secret",
    )
    checkpoint_config = _build_checkpoint_config(
        save_to_object_store=save_store,
        load_from_object_store=load_store,
    )
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.dcp.easy_io.set_s3_backend", lambda **kwargs: None
    )
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr(checkpointer, "_read_latest_checkpoint_file", lambda: "iter_000000040.pt")

    source, resume, only_resume_scheduler = checkpointer._select_legacy_checkpoint_for_load()

    assert source is not None
    assert source.path == f"{checkpointer.save_dirname}/iter_000000040.pt"
    assert source.backend_key == checkpointer.save_s3_backend_key
    assert source.object_store.credentials == "credentials/save.secret"
    assert source.same_job_resume is True
    assert resume is True
    assert only_resume_scheduler is False


def test_tokenizer_trainer_selects_distributed_checkpointer_for_async_dcp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """TokenizerTrainer should honor the checkpoint async-DCP flag."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual import trainer as trainer_module

    class _LegacyCheckpointer:
        def __init__(self, config_checkpoint: Any, config_job: Any, callbacks: Any) -> None:
            self.config_checkpoint = config_checkpoint
            self.config_job = config_job
            self.callbacks = callbacks

    class _DcpCheckpointer(_LegacyCheckpointer):
        pass

    def _fake_base_init(self: Any, config: Any) -> None:
        self.config = config
        self.callbacks = _DummyCallbacks()

    monkeypatch.setattr(trainer_module.Trainer, "__init__", _fake_base_init)
    monkeypatch.setattr(trainer_module, "TokenizerCheckpointer", _LegacyCheckpointer)
    monkeypatch.setattr(trainer_module, "TokenizerDistributedCheckpointer", _DcpCheckpointer)

    checkpoint_config = _build_checkpoint_config()
    config = SimpleNamespace(checkpoint=checkpoint_config, job=_build_job(tmp_path))
    trainer = trainer_module.TokenizerTrainer(config)
    assert isinstance(trainer.checkpointer, _LegacyCheckpointer)
    assert not isinstance(trainer.checkpointer, _DcpCheckpointer)

    checkpoint_config.dcp_async_mode_enabled = True
    trainer = trainer_module.TokenizerTrainer(config)
    assert isinstance(trainer.checkpointer, _DcpCheckpointer)


def test_checkpointer_warns_when_manual_training_state_resume_masks_same_run_latest_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Manual training-state resume should warn when a newer same-run marker exists."""
    local_run_dir = tmp_path / "local_run" / "checkpoints"
    local_run_dir.mkdir(parents=True)

    latest_checkpoint_path = local_run_dir / "iter_000000040.pt"
    manual_checkpoint_path = tmp_path / "manual_resume.pt"
    torch.save(_build_checkpoint_state(iteration=40), latest_checkpoint_path)
    torch.save(_build_checkpoint_state(iteration=25), manual_checkpoint_path)
    (local_run_dir / "latest_checkpoint.txt").write_text("iter_000000040.pt\n", encoding="utf-8")

    warnings: list[str] = []
    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.log.warning",
        lambda message: warnings.append(message),
    )

    checkpoint_config = _build_checkpoint_config(
        load_path=str(manual_checkpoint_path),
        load_training_state=True,
        only_load_scheduler_state=False,
        load_path_overrides_resume=True,
    )
    checkpointer = TokenizerCheckpointer(checkpoint_config, _build_job(tmp_path), callbacks=_DummyCallbacks())

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 25
    assert warnings
    assert "checkpoint.load_path_overrides_resume=False" in warnings[0]


def test_checkpointer_falls_back_to_saved_object_store_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Auto-resume should reuse the save-side object store when local state is absent."""
    fake_object_store = _FakeObjectStore()

    def _build_object_store(_config: ObjectStoreConfig) -> _FakeObjectStore:
        return fake_object_store

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.object_store.ObjectStore", _build_object_store
    )

    job = _build_job(tmp_path)
    checkpoint_dir = f"{job.path}/checkpoints"
    fake_object_store.save_object("iter_000000123.pt\n", key=f"{checkpoint_dir}/latest_checkpoint.txt", type="text")
    fake_object_store.save_object(
        _build_checkpoint_state(iteration=123),
        key=f"{checkpoint_dir}/iter_000000123.pt",
        type="torch",
    )

    checkpoint_config = _build_checkpoint_config(
        save_to_object_store=ObjectStoreConfig(enabled=True, bucket="bucket", credentials="cred"),
        load_from_object_store=ObjectStoreConfig(enabled=False, bucket="bucket", credentials="cred"),
        load_path="",
        load_training_state=False,
        keys_not_to_resume=["scheduler"],
    )
    checkpointer = TokenizerCheckpointer(checkpoint_config, job, callbacks=_DummyCallbacks())

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 123
    assert model.loaded_state is not None
    assert model.loaded_state["state_dict"]["weight"].item() == 123


def test_checkpointer_keeps_local_bootstrap_load_path_when_object_store_resume_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A local bootstrap checkpoint should still load locally with object-store resume enabled."""
    fake_object_store = _FakeObjectStore()

    def _build_object_store(_config: ObjectStoreConfig) -> _FakeObjectStore:
        return fake_object_store

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.object_store.ObjectStore", _build_object_store
    )

    manual_checkpoint_path = tmp_path / "example-tokenizer.pt"
    torch.save(_build_checkpoint_state(iteration=7), manual_checkpoint_path)

    checkpoint_config = _build_checkpoint_config(
        save_to_object_store=ObjectStoreConfig(enabled=True, bucket="bucket", credentials="cred"),
        load_from_object_store=ObjectStoreConfig(enabled=True, bucket="bucket", credentials="cred"),
        load_path=str(manual_checkpoint_path),
        load_training_state=False,
    )
    checkpointer = TokenizerCheckpointer(checkpoint_config, _build_job(tmp_path), callbacks=_DummyCallbacks())

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 0
    assert model.loaded_state is not None
    assert model.loaded_state["state_dict"]["weight"].item() == 7


def test_checkpointer_loads_explicit_object_store_checkpoint_when_local_file_is_absent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit tokenizer resume keys should load from object store when configured."""
    fake_object_store = _FakeObjectStore()

    def _build_object_store(_config: ObjectStoreConfig) -> _FakeObjectStore:
        return fake_object_store

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.object_store.ObjectStore", _build_object_store
    )

    checkpoint_key = "uniae/tok_experiments/old_run/checkpoints/iter_000006000.pt"
    fake_object_store.save_object(_build_checkpoint_state(iteration=6000), key=checkpoint_key, type="torch")

    checkpoint_config = _build_checkpoint_config(
        save_to_object_store=ObjectStoreConfig(enabled=True, bucket="bucket", credentials="cred"),
        load_from_object_store=ObjectStoreConfig(enabled=True, bucket="bucket", credentials="cred"),
        load_path=checkpoint_key,
        load_training_state=True,
    )
    checkpointer = TokenizerCheckpointer(checkpoint_config, _build_job(tmp_path), callbacks=_DummyCallbacks())

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 6000
    assert model.loaded_state is not None
    assert model.loaded_state["state_dict"]["weight"].item() == 6000
    assert optimizer.loaded_state == {"iteration": 6000}
    assert scheduler.loaded_state == {"iteration": 6000}
    assert grad_scaler.loaded_state == {"iteration": 6000}


def test_checkpointer_object_store_resume_uses_easy_io_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real object-store resume should bypass ObjectStore.load_object(type='torch')."""
    job = _build_job(tmp_path)
    checkpoint_dir = f"{job.path}/checkpoints"
    checkpoint_key = f"{checkpoint_dir}/iter_000000077.pt"
    fake_object_store = _FakeEasyIOObjectStore(
        bucket="bucket",
        text_objects={f"{checkpoint_dir}/latest_checkpoint.txt": "iter_000000077.pt\n"},
        torch_objects={
            f"s3://bucket/{checkpoint_key}": _torch_save_to_bytes(_build_checkpoint_state(iteration=77)),
        },
    )

    def _build_object_store(_config: ObjectStoreConfig) -> _FakeEasyIOObjectStore:
        return fake_object_store

    monkeypatch.setattr(
        "cosmos_framework.checkpoint.uniae.checkpointer.object_store.ObjectStore", _build_object_store
    )

    checkpoint_config = _build_checkpoint_config(
        save_to_object_store=ObjectStoreConfig(enabled=True, bucket="bucket", credentials="cred"),
        load_from_object_store=ObjectStoreConfig(enabled=False, bucket="bucket", credentials="cred"),
        load_path="",
        load_training_state=False,
    )
    checkpointer = TokenizerCheckpointer(checkpoint_config, job, callbacks=_DummyCallbacks())

    model = _DummyModel()
    optimizer = _DummyStateful()
    scheduler = _DummyStateful()
    grad_scaler = _DummyStateful()

    iteration = checkpointer.load(model, optimizer, scheduler, grad_scaler)

    assert iteration == 77
    assert fake_object_store.easy_io_backend.get_calls == [f"s3://bucket/{checkpoint_key}"]
    assert model.loaded_state is not None
    assert model.loaded_state["state_dict"]["weight"].item() == 77


def _write_complete_u0_package(
    checkpoint_path: Path,
    model_state: dict[str, torch.Tensor],
    *,
    embedded_metadata_override: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Write a compact digest-bound U0 package for runtime-loader tests."""
    tensor_hashes = state_tensor_hashes(model_state)
    metadata: dict[str, Any] = {
        "format": U0_CHECKPOINT_FORMAT,
        "experiment_module": UNIAE_U0_EXPERIMENT_MODULE_PREFIXES["current"] + "unified",
        "initialization_seed": 42,
        "source_checkpoint_path": "/immutable/s1.pt",
        "source_checkpoint_sha256": "a" * 64,
        "source_model_state_key": "model",
        "source_model_namespace": "regular",
        "text_decoder_snapshot_revision": "b" * 40,
        "source_git_commit": "c" * 40,
        "container_identity": "nvcr.io/example@sha256:" + "d" * 64,
        "model_state_sha256": combined_state_sha256(tensor_hashes),
        "warm_start_report": {"loaded_regular_model_key_count": 1},
    }
    torch.save(
        {
            "model": model_state,
            "u0_metadata": embedded_metadata_override or metadata,
        },
        checkpoint_path,
    )
    checkpoint_sha256 = sha256_file(checkpoint_path)
    manifest = {
        "format": U0_MANIFEST_FORMAT,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "ema_parameter_count": 1,
        "metadata": metadata,
        "tensor_hashes": tensor_hashes,
    }
    manifest_path_for_checkpoint(checkpoint_path).write_text(json.dumps(manifest), encoding="utf-8")
    return checkpoint_sha256, metadata


def test_dcp_legacy_warm_start_allows_absent_protected_projector_keys(tmp_path: Path) -> None:
    """The S1-style bootstrap may omit the protected text projector entirely."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    bootstrap_checkpoint_path = tmp_path / "s1-bootstrap.pt"
    model = TokenizerPipeline(ModelConfig())
    model.network = torch.nn.Module()
    model.network.backbone = torch.nn.Linear(2, 2, bias=False)
    model.network.text_decoder_wrapper = torch.nn.Module()
    model.network.text_decoder_wrapper.spatial_merger = torch.nn.Module()
    model.network.text_decoder_wrapper.spatial_merger.linear_fc1 = torch.nn.Linear(4, 6, bias=False)
    torch.save(
        {
            "model": {
                "network.backbone.weight": torch.full((2, 2), 7.0),  # [2,2]
            }
        },
        bootstrap_checkpoint_path,
    )
    checkpoint_config = _build_checkpoint_config(load_path=str(bootstrap_checkpoint_path))
    checkpoint_config.strict_resume = False
    checkpoint_config.required_shape_compatible_model_key_patterns = [
        "network.text_decoder_wrapper.spatial_merger.",
    ]
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    iteration = checkpointer.load(model)

    assert iteration == 0
    torch.testing.assert_close(model.network.backbone.weight, torch.full((2, 2), 7.0))  # [2,2]
    assert model.network.text_decoder_wrapper.spatial_merger.linear_fc1.weight.shape == (6, 4)


@pytest.mark.parametrize("checkpointer_type", (TokenizerCheckpointer, TokenizerDistributedCheckpointer))
def test_complete_u0_payload_strictly_loads_without_training_state(
    tmp_path: Path,
    checkpointer_type: type[TokenizerCheckpointer] | type[TokenizerDistributedCheckpointer],
) -> None:
    """The runtime checkpointer must consume model-and-EMA-only U0 with a strict load."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    u0_checkpoint_path = tmp_path / "u0-original.pt"
    source = TokenizerPipeline(ModelConfig())
    source.network = torch.nn.Linear(2, 3, bias=False)
    source.ema = EMAModelTracker(source, beta=0.9999)
    with torch.no_grad():
        source.network.weight.fill_(7.0)  # [3,2]
        source.ema._buffers["network-weight"].copy_(source.network.weight)  # [3,2]
    checkpoint_sha256, required_metadata = _write_complete_u0_package(
        u0_checkpoint_path,
        source.state_dict(),
    )

    destination = TokenizerPipeline(ModelConfig())
    destination.network = torch.nn.Linear(2, 3, bias=False)
    destination.ema = EMAModelTracker(destination, beta=0.9999)
    checkpoint_config = _build_checkpoint_config(load_path=str(u0_checkpoint_path))
    checkpoint_config.required_shape_compatible_model_key_patterns = [
        "network.text_decoder_wrapper.spatial_merger.",
    ]
    checkpoint_config.require_complete_u0 = True
    checkpoint_config.required_u0_checkpoint_sha256 = checkpoint_sha256
    checkpoint_config.required_u0_metadata = required_metadata
    checkpointer = checkpointer_type(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    iteration = checkpointer.load(destination)

    assert iteration == 0
    torch.testing.assert_close(destination.network.weight, torch.full((3, 2), 7.0))  # [3,2]
    torch.testing.assert_close(destination.ema._buffers["network-weight"], torch.full((3, 2), 7.0))  # [3,2]


def test_required_u0_rejects_orphaned_checkpoint_without_completion_manifest(tmp_path: Path) -> None:
    """A final-looking checkpoint left by interruption is not a consumable U0 package."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    checkpoint_path = tmp_path / "orphan-u0.pt"
    source = TokenizerPipeline(ModelConfig())
    source.network = torch.nn.Linear(2, 3, bias=False)
    source.ema = EMAModelTracker(source, beta=0.9999)
    torch.save({"model": source.state_dict(), "u0_metadata": {}}, checkpoint_path)

    destination = TokenizerPipeline(ModelConfig())
    destination.network = torch.nn.Linear(2, 3, bias=False)
    destination.ema = EMAModelTracker(destination, beta=0.9999)
    checkpoint_config = _build_checkpoint_config(load_path=str(checkpoint_path))
    checkpoint_config.require_complete_u0 = True
    checkpoint_config.required_u0_checkpoint_sha256 = sha256_file(checkpoint_path)
    checkpoint_config.required_u0_metadata = {"format": U0_CHECKPOINT_FORMAT}
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    with pytest.raises(RuntimeError, match="completion manifest is missing"):
        checkpointer.load(destination)


def test_required_u0_rejects_incorrect_pinned_digest(tmp_path: Path) -> None:
    """A valid package cannot load under a different production-pinned digest."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    checkpoint_path = tmp_path / "u0-wrong-digest.pt"
    source = TokenizerPipeline(ModelConfig())
    source.network = torch.nn.Linear(2, 3, bias=False)
    source.ema = EMAModelTracker(source, beta=0.9999)
    _, required_metadata = _write_complete_u0_package(checkpoint_path, source.state_dict())

    destination = TokenizerPipeline(ModelConfig())
    destination.network = torch.nn.Linear(2, 3, bias=False)
    destination.ema = EMAModelTracker(destination, beta=0.9999)
    checkpoint_config = _build_checkpoint_config(load_path=str(checkpoint_path))
    checkpoint_config.require_complete_u0 = True
    checkpoint_config.required_u0_checkpoint_sha256 = "e" * 64
    checkpoint_config.required_u0_metadata = required_metadata
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    with pytest.raises(RuntimeError, match="production-pinned digest"):
        checkpointer.load(destination)


def test_required_u0_rejects_embedded_metadata_mismatch(tmp_path: Path) -> None:
    """Digest-valid checkpoint bytes must still carry the manifest's exact metadata."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    checkpoint_path = tmp_path / "u0-wrong-metadata.pt"
    source = TokenizerPipeline(ModelConfig())
    source.network = torch.nn.Linear(2, 3, bias=False)
    source.ema = EMAModelTracker(source, beta=0.9999)
    checkpoint_sha256, required_metadata = _write_complete_u0_package(
        checkpoint_path,
        source.state_dict(),
        embedded_metadata_override={"format": U0_CHECKPOINT_FORMAT, "initialization_seed": 999},
    )

    destination = TokenizerPipeline(ModelConfig())
    destination.network = torch.nn.Linear(2, 3, bias=False)
    destination.ema = EMAModelTracker(destination, beta=0.9999)
    checkpoint_config = _build_checkpoint_config(load_path=str(checkpoint_path))
    checkpoint_config.require_complete_u0 = True
    checkpoint_config.required_u0_checkpoint_sha256 = checkpoint_sha256
    checkpoint_config.required_u0_metadata = required_metadata
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    with pytest.raises(RuntimeError, match="embedded metadata differs"):
        checkpointer.load(destination)


def test_dcp_legacy_warm_start_rejects_present_narrow_projector_key(tmp_path: Path) -> None:
    """A non-strict legacy warm start must not silently skip a narrow projector."""
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    bootstrap_checkpoint_path = tmp_path / "narrow-projector.pt"
    model = TokenizerPipeline(ModelConfig())
    model.network = torch.nn.Module()
    model.network.text_decoder_wrapper = torch.nn.Module()
    model.network.text_decoder_wrapper.spatial_merger = torch.nn.Module()
    model.network.text_decoder_wrapper.spatial_merger.linear_fc1 = torch.nn.Linear(4, 6, bias=False)
    torch.save(
        {
            "model": {
                "network.text_decoder_wrapper.spatial_merger.linear_fc1.weight": torch.zeros(3, 4),  # [3,4]
            }
        },
        bootstrap_checkpoint_path,
    )
    checkpoint_config = _build_checkpoint_config(load_path=str(bootstrap_checkpoint_path))
    checkpoint_config.strict_resume = False
    checkpoint_config.required_shape_compatible_model_key_patterns = [
        "network.text_decoder_wrapper.spatial_merger.",
    ]
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )

    with pytest.raises(
        RuntimeError,
        match=r"Protected model shape mismatch.*linear_fc1\.weight.*checkpoint torch\.Size\(\[3, 4\]\)",
    ):
        checkpointer.load(model)


def test_dcp_checkpointer_strict_resume_ignores_historical_validation_metric(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Strict resume should accept frozen lazy-metric state saved by older runs."""
    from torch.distributed.checkpoint import save

    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    model = TokenizerPipeline(ModelConfig())
    model.network = torch.nn.Linear(1, 1, bias=False)
    save(
        {
            "network.weight": torch.full((1, 1), 7.0),  # [1,1]
            "validation_metric.lpips.weight": torch.full((1,), 11.0),  # [1]
        },
        checkpoint_id=str(checkpoint_path / "model"),
        no_dist=True,
    )
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(
            load_path=str(checkpoint_path),
            load_training_state=False,
            load_path_overrides_resume=True,
        ),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr("cosmos_framework.checkpoint.dcp.dist.barrier", lambda: None)

    checkpoint_keys = checkpointer._validate_selected_dcp_rq_depth(
        model,
        ({"model"}, checkpointer._warm_start_load_source(str(checkpoint_path))),
    )

    assert checkpoint_keys == {"network.weight"}
    model.network.weight.data.fill_(-3.0)  # [1,1]
    iteration = checkpointer.load(model)
    assert iteration == 0
    torch.testing.assert_close(model.network.weight, torch.full((1, 1), 7.0))
    load_result = model.load_state_dict(
        {
            "network.weight": torch.full((1, 1), 7.0),  # [1,1]
            "validation_metric.lpips.weight": torch.full((1,), 11.0),  # [1]
        },
        strict=True,
    )
    assert load_result.missing_keys == []
    assert load_result.unexpected_keys == []


def test_dcp_checkpointer_strict_resume_ignores_historical_rq_global_ema_copy_before_ema_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """DCP preflight must ignore obsolete RQ EMA state without a live EMA tracker."""
    from torch.distributed.checkpoint import save

    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.quantizers.residual_vq import (
        RQBottleneck,
    )
    from cosmos_framework.trainer.optimization.ema import get_buffer_name
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    class _RQNetwork(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.quantizer: RQBottleneck = RQBottleneck(
                latent_shape=(1, 1, 2),
                code_shape=(1, 1, 1),
                n_embed=4,
                restart_unused_codes=False,
            )

    destination = TokenizerPipeline(ModelConfig(freeze_continuous_path=True, eval_fid=False))
    destination.network = _RQNetwork()
    legacy_ema_key = f"ema.{get_buffer_name('network.quantizer.codebooks.0.weight')}"
    source_state = destination.state_dict()
    source_state[legacy_ema_key] = destination.network.quantizer.codebooks[0].weight.detach().clone()  # [K+1,E]

    checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    save(source_state, checkpoint_id=str(checkpoint_path / "model"), no_dist=True)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(
            load_path=str(checkpoint_path),
            load_training_state=False,
            load_path_overrides_resume=True,
        ),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr("cosmos_framework.checkpoint.dcp.dist.barrier", lambda: None)

    assert destination.ema is None
    checkpoint_model_keys = checkpointer._validate_selected_dcp_rq_depth(
        destination,
        ({"model"}, checkpointer._warm_start_load_source(str(checkpoint_path))),
    )
    iteration = checkpointer.load(destination)

    assert legacy_ema_key not in checkpoint_model_keys
    assert destination.ema is None
    assert iteration == 0


@pytest.mark.parametrize(
    ("keys_to_skip_loading", "expected_decoder", "expected_decoder_ema", "expected_head_ema"),
    [
        ([], 7.0, 7.0, 11.0),
        (["ema.network-head"], 7.0, 7.0, 5.0),
        (["network.decoder"], -2.0, -9.0, 11.0),
    ],
)
def test_dcp_warm_start_initializes_ema_for_newly_trainable_parameters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    keys_to_skip_loading: list[str],
    expected_decoder: float,
    expected_decoder_ema: float,
    expected_head_ema: float,
) -> None:
    """DCP warm starts should reconcile absent or explicitly skipped EMA per key."""
    from torch.distributed.checkpoint import save

    from cosmos_framework.trainer.optimization.ema import get_buffer_name
    from cosmos_framework.trainer.pipelines.tokenizer.visual.config import ModelConfig
    from cosmos_framework.trainer.pipelines.tokenizer.visual.pipeline import TokenizerPipeline

    checkpoint_path = tmp_path / "source_run" / "checkpoints" / "iter_000000100"
    source = TokenizerPipeline(ModelConfig())
    source.network = torch.nn.Module()
    source.network.decoder = torch.nn.Linear(1, 1, bias=False)
    source.network.head = torch.nn.Linear(1, 1, bias=False)
    source.network.decoder.weight.data.fill_(7.0)  # [1,1]
    source.network.head.weight.data.fill_(5.0)  # [1,1]
    source.network.decoder.weight.requires_grad_(False)  # [1,1]
    source.ema = EMAModelTracker(source, beta=0.9999)
    source.ema._buffers[get_buffer_name("network.head.weight")].fill_(11.0)  # [1,1]
    source_state = source.state_dict()
    assert f"ema.{get_buffer_name('network.decoder.weight')}" not in source_state
    save(source_state, checkpoint_id=str(checkpoint_path / "model"), no_dist=True)

    destination = TokenizerPipeline(ModelConfig())
    destination.network = torch.nn.Module()
    destination.network.decoder = torch.nn.Linear(1, 1, bias=False)
    destination.network.head = torch.nn.Linear(1, 1, bias=False)
    destination.network.decoder.weight.data.fill_(-2.0)  # [1,1]
    destination.network.head.weight.data.fill_(-3.0)  # [1,1]
    destination.ema = EMAModelTracker(destination, beta=0.9999)
    destination.ema._buffers[get_buffer_name("network.decoder.weight")].fill_(-9.0)  # [1,1]
    ema_initialization_calls: list[set[str]] = []
    initialize_missing_ema_buffers = destination.initialize_missing_ema_buffers

    def _record_ema_initialization(loaded_state_keys: set[str]) -> int:
        ema_initialization_calls.append(set(loaded_state_keys))
        return initialize_missing_ema_buffers(loaded_state_keys)

    monkeypatch.setattr(destination, "initialize_missing_ema_buffers", _record_ema_initialization)

    checkpoint_config = _build_checkpoint_config(
        load_path=str(checkpoint_path),
        load_training_state=False,
        load_path_overrides_resume=True,
    )
    checkpoint_config.strict_resume = False
    checkpoint_config.keys_to_skip_loading = keys_to_skip_loading
    checkpointer = TokenizerDistributedCheckpointer(
        checkpoint_config,
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    monkeypatch.setattr("cosmos_framework.checkpoint.dcp.dist.barrier", lambda: None)

    iteration = checkpointer.load(destination)

    decoder_ema = destination.ema._buffers[get_buffer_name("network.decoder.weight")]  # [1,1]
    head_ema = destination.ema._buffers[get_buffer_name("network.head.weight")]  # [1,1]
    assert iteration == 0
    torch.testing.assert_close(destination.network.decoder.weight, torch.full((1, 1), expected_decoder))  # [1,1]
    torch.testing.assert_close(decoder_ema, torch.full((1, 1), expected_decoder_ema))  # [1,1]
    torch.testing.assert_close(head_ema, torch.full((1, 1), expected_head_ema))  # [1,1]
    expected_loaded_state_keys = {
        key for key in source_state if not any(pattern in key for pattern in keys_to_skip_loading)
    }
    assert ema_initialization_calls == [expected_loaded_state_keys]


class _TinyEmaModel(torch.nn.Module):
    """Minimal trainable module for real EMAModelTracker round-trip tests."""

    def __init__(self) -> None:
        super().__init__()
        self.inner = torch.nn.Linear(2, 2)


def test_checkpointer_save_payload_round_trips_real_ema_state(tmp_path: Path) -> None:
    """Tokenizer checkpoints should round-trip real EMA tracker buffers into model weights."""
    checkpoint_config = _build_checkpoint_config()
    checkpointer = TokenizerCheckpointer(checkpoint_config, _build_job(tmp_path), callbacks=_DummyCallbacks())

    model = _TinyEmaModel()
    model.ema = EMAModelTracker(model, beta=0.9999)
    model.ema._buffers["inner-weight"].copy_(torch.full((2, 2), 2.0, dtype=torch.float32))  # [2,2]
    model.ema._buffers["inner-bias"].copy_(torch.full((2,), -1.0, dtype=torch.float32))  # [2]
    optimizer = _DummyStateful(saved_state={"optim_iter": 5})
    scheduler = _DummyStateful(saved_state={"sched_iter": 5})
    grad_scaler = _DummyStateful(saved_state={"scale": 1024.0})

    state_dict = checkpointer._build_save_state_dict(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        grad_scaler=grad_scaler,
        iteration=5,
    )

    assert state_dict["iteration"] == 5
    assert set(state_dict["ema"].keys()) == {"inner-weight", "inner-bias"}
    assert torch.allclose(state_dict["ema"]["inner-weight"], torch.full((2, 2), 2.0, dtype=torch.float32))
    assert torch.allclose(state_dict["ema"]["inner-bias"], torch.full((2,), -1.0, dtype=torch.float32))
    assert state_dict["optimizer"] == {"optim_iter": 5}
    assert state_dict["scheduler"] == {"sched_iter": 5}
    assert state_dict["grad_scaler"] == {"scale": 1024.0}

    restored_model = _TinyEmaModel()
    restored_state = _convert_ema_state_to_model_state(restored_model, state_dict["ema"])
    load_result = restored_model.load_state_dict(restored_state, strict=True)

    assert not load_result.missing_keys
    assert not load_result.unexpected_keys
    assert set(restored_state.keys()) == {"inner.weight", "inner.bias"}
    assert torch.allclose(restored_model.inner.weight, torch.full((2, 2), 2.0, dtype=torch.float32))
    assert torch.allclose(restored_model.inner.bias, torch.full((2,), -1.0, dtype=torch.float32))


def test_bootstrap_s3_load_path_resume_uses_the_completeness_check(tmp_path: Path) -> None:
    """With an s3:// bootstrap load_path, same-run resume still falls back from an unusable pointer target."""
    from torch.distributed.checkpoint.filesystem import _StorageInfo
    from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex

    for name, committed in (("iter_000001000", True), ("iter_000002000", False)):
        for key in ("model", "optim", "scheduler", "trainer"):
            part = tmp_path / name / key
            part.mkdir(parents=True)
            (part / "__0_0.distcp").write_bytes(b"shard")
            if committed:
                metadata = Metadata(
                    state_dict_metadata={}, storage_data={MetadataIndex("w"): _StorageInfo("__0_0.distcp", 0, 5)}
                )
                (part / ".metadata").write_bytes(pickle.dumps(metadata))
    (tmp_path / "latest_checkpoint.txt").write_text("iter_000002000\n")
    checkpointer = object.__new__(TokenizerDistributedCheckpointer)
    checkpointer.require_tokenizer_acceptance_marker = False
    checkpointer._local_dirname = str(tmp_path)
    checkpointer.save_to_object_store = False
    checkpointer.save_s3_backend_key = None
    checkpointer.config_checkpoint = SimpleNamespace(save_to_object_store=SimpleNamespace(bucket=""))
    checkpointer.keys_not_to_resume = []
    checkpointer._dcp_resume_selection = None
    checkpointer.load_path = "s3://bucket/bootstrap/checkpoints/iter_000000100"
    checkpointer.load_path_overrides_resume = False

    _, source = checkpointer.keys_to_resume_during_load()

    assert source.path == str(tmp_path / "iter_000001000")
    assert not source.warm_start


def _write_dcp_parts(root: Path, committed: bool) -> None:
    from torch.distributed.checkpoint.filesystem import _StorageInfo
    from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex

    for key in ("model", "optim", "scheduler", "trainer"):
        part = root / key
        part.mkdir(parents=True, exist_ok=True)
        (part / "__0_0.distcp").write_bytes(b"shard")
        if committed:
            metadata = Metadata(
                state_dict_metadata={}, storage_data={MetadataIndex("w"): _StorageInfo("__0_0.distcp", 0, 5)}
            )
            (part / ".metadata").write_bytes(pickle.dumps(metadata))
    if committed:
        (root / "dataloader").mkdir(exist_ok=True)
        (root / "dataloader" / "rank_0.pkl").write_bytes(pickle.dumps({"state": 1}))


def test_fallback_requires_its_own_tokenizer_acceptance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With acceptance required, a damaged accepted checkpoint falls back only to an earlier accepted one."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)  # complete, accepted
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))
    _write_dcp_parts(root / "iter_000000010", committed=True)  # complete, never accepted
    _write_dcp_parts(root / "iter_000000020", committed=False)  # accepted, then damaged
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")

    _, source = checkpointer.keys_to_resume_during_load()

    assert source.path == str(root / "iter_000000005")


def test_accepted_latest_without_its_own_marker_falls_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An accepted latest checkpoint that lost its directory (and per-checkpoint marker) falls back, not raises."""
    import shutil

    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))
    (root / "iter_000000020").mkdir()
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    shutil.rmtree(root / "iter_000000020")  # e.g. removed by a cleanup after acceptance
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")

    _, source = checkpointer.keys_to_resume_during_load()

    assert source.path == str(root / "iter_000000005")


def test_accepted_latest_with_unreadable_marker_falls_back(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An accepted latest checkpoint whose own marker is cut short falls back, like one that lost its marker."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))
    _write_dcp_parts(root / "iter_000000020", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    marker = root / "iter_000000020" / "tokenizer_acceptance.json"
    marker.write_text(marker.read_text(encoding="utf-8")[:20], encoding="utf-8")
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")

    _, source = checkpointer.keys_to_resume_during_load()

    assert source.path == str(root / "iter_000000005")


def test_a_storage_error_reading_the_acceptance_marker_is_raised_not_a_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A network or credential error while reading a healthy checkpoint's marker says nothing about the checkpoint:
    it is raised instead of falling back to an older checkpoint."""
    from cosmos_framework.checkpoint.uniae import checkpointer as checkpointer_module

    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))
    _write_dcp_parts(root / "iter_000000020", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")
    load = checkpointer_module.easy_io.load
    reads = {"count": 0}

    def flaky_load(path: Any, *args: Any, **kwargs: Any) -> Any:
        if str(path).endswith(str(Path("iter_000000020") / "tokenizer_acceptance.json")):
            reads["count"] += 1
            if reads["count"] > 1:  # the first read selects the accepted latest; the completeness check's read fails
                raise ConnectionError("storage timed out")
        return load(path, *args, **kwargs)

    monkeypatch.setattr(checkpointer_module.easy_io, "load", flaky_load)

    with pytest.raises(Exception, match="storage timed out"):
        checkpointer.keys_to_resume_during_load()


def test_resave_after_fallback_keeps_acceptance_consistent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fallback, then re-save of the skipped iteration: a kill at any point leaves a resumable, consistent state."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))
    _write_dcp_parts(root / "iter_000000020", committed=False)  # accepted earlier, then damaged
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")
    assert checkpointer.keys_to_resume_during_load()[1].path == str(root / "iter_000000005")  # fallback

    # The run reaches iteration 20 again and starts saving into the same directory.
    checkpointer._mark_save_started("iter_000000020", ["model", "optim", "scheduler", "trainer"])
    assert not (root / "iter_000000020" / "tokenizer_acceptance.json").exists()
    latest = root / "tokenizer_latest_accepted_checkpoint.json"
    assert "iter_000000005" in latest.read_text(encoding="utf-8")
    assert checkpointer._read_latest_checkpoint_file() == "iter_000000005"  # killed here: still resumable

    # Killed after the new per-checkpoint receipt but before the latest-accepted update.
    before = latest.read_text(encoding="utf-8")
    receipt = dict(_tokenizer_acceptance_receipt(iteration=20), dataloader_state_sha256="c" * 64)
    checkpointer.publish_tokenizer_checkpoint_acceptance(receipt)  # a different receipt is accepted now
    latest.write_text(before, encoding="utf-8")
    assert checkpointer._read_latest_checkpoint_file() == "iter_000000005"


def test_accepted_checkpoint_without_dataloader_state_is_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The acceptance covers the dataloader state: a checkpoint that lost it falls back."""
    import shutil

    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))
    _write_dcp_parts(root / "iter_000000020", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    shutil.rmtree(root / "iter_000000020" / "dataloader")
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")

    _, source = checkpointer.keys_to_resume_during_load()

    assert source.path == str(root / "iter_000000005")


def test_resave_rewinds_latest_even_when_the_old_marker_is_gone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Accepted 20 lost its own marker; re-saving 20 still points latest-accepted back at the fallback first."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))
    _write_dcp_parts(root / "iter_000000020", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=20))
    (root / "iter_000000020" / "tokenizer_acceptance.json").unlink()
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")
    assert checkpointer.keys_to_resume_during_load()[1].path == str(root / "iter_000000005")

    checkpointer._mark_save_started("iter_000000020", ["model", "optim", "scheduler", "trainer"])
    latest = root / "tokenizer_latest_accepted_checkpoint.json"
    before = latest.read_text(encoding="utf-8")
    assert "iter_000000005" in before
    receipt = dict(_tokenizer_acceptance_receipt(iteration=20), dataloader_state_sha256="c" * 64)
    checkpointer.publish_tokenizer_checkpoint_acceptance(receipt)
    latest.write_text(before, encoding="utf-8")  # killed before the latest-accepted update
    assert checkpointer._read_latest_checkpoint_file() == "iter_000000005"


def test_fallback_accepts_an_explicitly_compatible_source_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """After a source migration, a damaged first new checkpoint falls back to an accepted pre-migration one."""
    monkeypatch.setenv("TOKENIZER_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("TOKENIZER_SOURCE_TREE_SHA256", "d" * 64)
    monkeypatch.setenv("TOKENIZER_COMPATIBLE_CHECKPOINT_SOURCE_TREE_SHA256", "b" * 64)
    checkpointer = TokenizerDistributedCheckpointer(
        _build_checkpoint_config(require_tokenizer_acceptance_marker=True),
        _build_job(tmp_path),
        callbacks=_DummyCallbacks(),
    )
    root = Path(checkpointer.save_dirname)
    _write_dcp_parts(root / "iter_000000005", committed=True)
    checkpointer.publish_tokenizer_checkpoint_acceptance(_tokenizer_acceptance_receipt(iteration=5))  # tree b
    _write_dcp_parts(root / "iter_000000020", committed=False)  # first checkpoint on tree d, damaged
    receipt = dict(_tokenizer_acceptance_receipt(iteration=20), source_tree_sha256="d" * 64)
    checkpointer.publish_tokenizer_checkpoint_acceptance(receipt)
    (root / "latest_checkpoint.txt").write_text("iter_000000020\n", encoding="utf-8")

    _, source = checkpointer.keys_to_resume_during_load()

    assert source.path == str(root / "iter_000000005")
