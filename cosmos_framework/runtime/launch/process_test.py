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


"""Megatron process-group sizing in :func:`init_runtime` (mirrors ``imaginaire/trainer.py`` after tracked change)."""

import contextlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch._inductor.config
import torch.fx.experimental._config

from cosmos_framework.runtime.launch import process


class _StopAfterParallelState(Exception):
    """Raised by the first barrier, after the parallel-state block has run."""


class _RecordingParallelState:
    calls: list[dict[str, Any]]

    def __init__(self) -> None:
        self.calls = []

    def initialize_model_parallel(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


def _run_parallel_state_block(monkeypatch: pytest.MonkeyPatch, distributed_parallelism: str) -> list[dict[str, Any]]:
    recorder = _RecordingParallelState()
    monkeypatch.setattr(process, "USE_MEGATRON", True)
    monkeypatch.setattr(process, "parallel_state", recorder, raising=False)
    monkeypatch.setattr(process, "distributed_init", contextlib.nullcontext)
    monkeypatch.setattr(process.distributed, "init", lambda: None)
    monkeypatch.setattr(process.distributed, "is_rank0", lambda: False)

    def stop() -> None:
        raise _StopAfterParallelState

    monkeypatch.setattr(process.dist, "barrier", stop)
    config = SimpleNamespace(
        trainer=SimpleNamespace(distributed_parallelism=distributed_parallelism),
        model=SimpleNamespace(),
        model_parallel=SimpleNamespace(
            pipeline_model_parallel_size=1,
            tensor_model_parallel_size=2,
            context_parallel_size=4,
            expert_model_parallel_size=8,
            expert_tensor_parallel_size=1,
            sequence_parallel=False,
        ),
    )
    with pytest.raises(_StopAfterParallelState):
        process.init_runtime(config)
    return recorder.calls


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("distributed_parallelism", ["fsdp", "ddp"])
def test_non_mcore_runs_get_size_one_megatron_groups(
    monkeypatch: pytest.MonkeyPatch, distributed_parallelism: str
) -> None:
    # model_parallel sizes are ignored: non-MCore models build their own device meshes.
    assert _run_parallel_state_block(monkeypatch, distributed_parallelism) == [{"create_gloo_process_groups": False}]


@pytest.mark.L0
@pytest.mark.CPU
def test_mcore_runs_size_megatron_groups_from_model_parallel() -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        calls = _run_parallel_state_block(monkeypatch, "mcore")
    assert calls == [
        {
            "create_gloo_process_groups": False,
            "pipeline_model_parallel_size": 1,
            "tensor_model_parallel_size": 2,
            "context_parallel_size": 4,
            "expert_model_parallel_size": 8,
            "expert_tensor_parallel_size": 1,
        }
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_mix_order_reduction_non_strict_mode_matches_the_installed_inductor(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(process.log, "warning", lambda message, rank0_only=True: warnings.append(message))
    triton = torch._inductor.config.triton
    has_option = hasattr(triton, "mix_order_reduction_non_strict_mode")
    previous_option = triton.mix_order_reduction_non_strict_mode if has_option else None
    previous_recompile_limit = torch._dynamo.config.recompile_limit
    previous_duck_shape = torch.fx.experimental._config.use_duck_shape
    try:
        # Real inductor: must not raise on any PyTorch version, and must set the option where it exists.
        process.set_torch_compile_options(mix_order_reduction_non_strict_mode=True)
        if has_option:
            assert triton.mix_order_reduction_non_strict_mode is True
            assert warnings == []
        else:
            assert len(warnings) == 1
            assert "mix_order_reduction_non_strict_mode" in warnings[0]
    finally:
        if has_option:
            triton.mix_order_reduction_non_strict_mode = previous_option
        torch._dynamo.config.recompile_limit = previous_recompile_limit
        torch.fx.experimental._config.use_duck_shape = previous_duck_shape


@pytest.mark.L0
@pytest.mark.CPU
def test_mix_order_reduction_non_strict_mode_off_never_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = SimpleNamespace(
        _dynamo=SimpleNamespace(config=SimpleNamespace(recompile_limit=8)),
        fx=SimpleNamespace(experimental=SimpleNamespace(_config=SimpleNamespace(use_duck_shape=True))),
        _inductor=SimpleNamespace(config=SimpleNamespace(triton=SimpleNamespace())),
    )
    monkeypatch.setattr(process, "torch", fake_torch)
    warnings: list[str] = []
    monkeypatch.setattr(process.log, "warning", lambda message, rank0_only=True: warnings.append(message))

    process.set_torch_compile_options(100, False, mix_order_reduction_non_strict_mode=False)

    assert warnings == []
    assert not hasattr(fake_torch._inductor.config.triton, "mix_order_reduction_non_strict_mode")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("has_option", [False, True])
def test_eager_trainer_compile_options_on_older_torch(monkeypatch: pytest.MonkeyPatch, has_option: bool) -> None:
    """The Reasoner default requests this option even when model compilation is disabled."""
    triton = SimpleNamespace()
    if has_option:
        triton.mix_order_reduction_non_strict_mode = False
    fake_torch = SimpleNamespace(
        _dynamo=SimpleNamespace(config=SimpleNamespace(recompile_limit=8)),
        fx=SimpleNamespace(experimental=SimpleNamespace(_config=SimpleNamespace(use_duck_shape=True))),
        _inductor=SimpleNamespace(config=SimpleNamespace(triton=triton)),
    )
    monkeypatch.setattr(process, "torch", fake_torch)
    warnings: list[str] = []
    monkeypatch.setattr(process.log, "warning", lambda message, rank0_only=True: warnings.append((message, rank0_only)))
    eager_config = SimpleNamespace(
        enabled=False, recompile_limit=100, use_duck_shape=False, mix_order_reduction_non_strict_mode=True
    )

    process.set_torch_compile_options(
        eager_config.recompile_limit,
        eager_config.use_duck_shape,
        eager_config.mix_order_reduction_non_strict_mode,
    )

    assert fake_torch._dynamo.config.recompile_limit == 100
    assert fake_torch.fx.experimental._config.use_duck_shape is False
    assert getattr(triton, "mix_order_reduction_non_strict_mode", None) is (True if has_option else None)
    # Older PyTorch skips the option with one rank-0 warning that names the missing option.
    if has_option:
        assert warnings == []
    else:
        assert len(warnings) == 1
        message, rank0_only = warnings[0]
        assert "mix_order_reduction_non_strict_mode" in message
        assert rank0_only is True
