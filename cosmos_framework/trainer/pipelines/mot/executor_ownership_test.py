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

"""CPU regression checks for extracted ownership boundaries.

Execute the actual constructor/setup/mesh/EMA methods with a small parameter owner.
The source extraction avoids importing CUDA-only MoT dependencies; this is not a
full pipeline construction or training integration test. Diffusion processes are real.
"""

from __future__ import annotations

import ast
import random
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.generation.diffusion.process import RectifiedFlow
from cosmos_framework.trainer.executor import Executor
from cosmos_framework.trainer.pipelines.mot.moe_callback_statistics import (
    restore_moe_callback_statistics,
    snapshot_moe_callback_statistics,
)

MOT_DIR = Path(__file__).parent


def _load_methods(path: Path, class_name: str, names: set[str]) -> type:
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[]
    )
    scope: dict[str, Any] = {
        "Executor": Executor,
        "ImaginaireModel": object,
        "np": np,
        "torch": torch,
        "RectifiedFlow": RectifiedFlow,
        "DEVICE": "cpu",
        "copy_owned_config": copy_owned_config,
        "contextmanager": contextmanager,
        "EDMSampler": object,
        "nullcontext": nullcontext,
        "random": random,
        "snapshot_moe_callback_statistics": snapshot_moe_callback_statistics,
        "restore_moe_callback_statistics": restore_moe_callback_statistics,
    }
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope[class_name]


@pytest.fixture
def executor_class() -> type:
    return _load_methods(
        MOT_DIR / "executor.py",
        "MoTPipelineExecutor",
        {
            "__init__",
            "inference_mode",
            "_set_up_training_schedules",
            "training_step",
            "_get_load_balancing_loss_meshes",
            "ema_beta",
            "fixed_step_sampler",
            "sampler",
        },
    )


def _config(shift: Any = 3, shift_image: Any = None, ema: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        ema=SimpleNamespace(enabled=ema, rate=0.1, iteration_shift=2),
        resolution="test",
        vision_gen=True,
        action_gen=True,
        sound_gen=True,
        attention_io_layout="sequence_sharded",
        rectified_flow_training_config=SimpleNamespace(
            shift=shift,
            shift_image=shift_image,
            use_dynamic_shift=False,
            train_time_image_distribution="uniform",
            train_time_video_distribution="logitnormal",
            train_time_action_distribution="uniform",
            train_time_sound_distribution="logitnormal",
            train_time_weight="uniform",
        ),
    )


def _pipeline() -> torch.nn.Module:
    pipeline = torch.nn.Module()
    pipeline.net = torch.nn.Linear(2, 2)
    pipeline.config = SimpleNamespace(
        fixed_step_sampler_config=None,
        rectified_flow_inference_config=SimpleNamespace(scheduler_type="edm"),
    )
    pipeline.tensor_kwargs = {"dtype": torch.float32, "device": "cpu"}
    pipeline.tensor_kwargs_fp32 = {"dtype": torch.float32, "device": "cpu"}
    pipeline.parallel_dims = None
    return pipeline


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "cp_enabled,layout", [(False, "sequence_sharded"), (True, "sequence_sharded"), (True, "replicated")]
)
def test_load_balancing_uses_pipeline_meshes(executor_class: type, cp_enabled: bool, layout: str) -> None:
    pipeline = _pipeline()
    dp_mesh, cp_mesh = object(), object()
    pipeline.parallel_dims = SimpleNamespace(cp_enabled=cp_enabled, dp_mesh=dp_mesh, cp_mesh=cp_mesh)
    config = _config()
    config.attention_io_layout = layout
    executor = executor_class(pipeline, config)
    assert executor._get_load_balancing_loss_meshes() == (
        dp_mesh,
        cp_mesh if cp_enabled and layout == "sequence_sharded" else None,
    )
    pipeline.parallel_dims = None
    assert executor._get_load_balancing_loss_meshes() == (None, None)


@pytest.mark.L0
@pytest.mark.CPU
def test_objectives_keep_independent_state_on_one_pipeline(executor_class: type) -> None:
    pipeline = _pipeline()
    first = executor_class(pipeline, _config(shift=3))
    second = executor_class(pipeline, _config(shift=7))
    assert first.rectified_flow_video is not second.rectified_flow_video
    assert first.rectified_flow_video.noise_scheduler.config.shift == 3
    assert second.rectified_flow_video.noise_scheduler.config.shift == 7
    assert first.pipeline is second.pipeline


@pytest.mark.L0
@pytest.mark.CPU
def test_constructor_copies_config_even_when_callers_share_input(executor_class: type) -> None:
    pipeline = _pipeline()
    config = _config(shift=3)
    config.fixed_step_sampler_config = None
    config.rectified_flow_inference_config = SimpleNamespace(scheduler_type="edm")
    pipeline.config = config
    first = executor_class(pipeline, config)
    second = executor_class(pipeline, config)
    assert first.config is not second.config and first.config is not pipeline.config
    first.config.ema.rate = 0.2
    first.config.rectified_flow_training_config.shift = 7
    assert second.config.ema.rate == pipeline.config.ema.rate == 0.1
    assert second.config.rectified_flow_training_config.shift == 3
    assert pipeline.config.rectified_flow_training_config.shift == 3


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("use_ema", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_sampling_reshards_before_ema_restore_even_on_error(use_ema: bool, nested: bool, raises: bool) -> None:
    """Verify lifecycle ordering with a CPU shard stand-in; GPU tests use actual FSDP."""
    cls = _load_methods(
        MOT_DIR / "executor.py", "MoTPipelineExecutor", {"_sampling_scope", "training_step", "inference_mode"}
    )
    events: list[str] = []

    class ShardedModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([1.0]))
            object.__setattr__(self, "original_shard", self.weight)

        def materialize(self) -> None:
            self.weight = torch.nn.Parameter(self.weight.detach().clone())
            events.append("unshard")

        def reshard(self) -> None:
            self.weight = self.original_shard
            events.append("reshard")

    # Inject only the FSDP type seam into the extracted production context
    # manager; its ordering, finally blocks and state restoration run unchanged.
    cls._sampling_scope.__wrapped__.__globals__["FSDPModule"] = ShardedModule
    pipeline = torch.nn.Module()
    pipeline.net = ShardedModule()
    pipeline.device = torch.device("cpu")
    original = pipeline.net.weight
    pipeline.train()

    @contextmanager
    def ema_scope(context: str) -> Iterator[None]:
        saved = original.detach().clone()
        with torch.no_grad():
            original.add_(10)
        events.append("ema_enter")
        try:
            yield
        finally:
            assert pipeline.net.weight is original
            events.append("ema_restore")
            with torch.no_grad():
                original.copy_(saved)

    pipeline.ema_scope = ema_scope
    executor = cls(pipeline, SimpleNamespace(enable_inference_mode=False))
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="sample failed") if raises else nullcontext():
        with executor._sampling_scope(use_ema=use_ema):
            with executor._sampling_scope() if nested else nullcontext():
                pipeline.net.materialize()
                assert not pipeline.training
                random.random()
                np.random.random()
                torch.rand(1)
                if raises:
                    raise RuntimeError("sample failed")
    assert pipeline.net.weight is original
    torch.testing.assert_close(original, torch.tensor([1.0]), rtol=0, atol=0)
    assert pipeline.training and pipeline.net.training
    assert events.count("reshard") == (2 if nested else 1)
    if use_ema:
        assert events[-1] == "ema_restore"
    assert random.getstate() == python_rng
    restored_numpy = np.random.get_state()
    assert restored_numpy[0] == numpy_rng[0]
    assert np.array_equal(restored_numpy[1], numpy_rng[1])
    assert restored_numpy[2:] == numpy_rng[2:]
    assert torch.equal(torch.get_rng_state(), torch_rng)
