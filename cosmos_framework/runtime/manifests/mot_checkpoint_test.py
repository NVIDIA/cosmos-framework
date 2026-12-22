# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU boundary controls for the internal recipe checkpoint composition.

The actual production function is executed with scoped constructor and I/O
collaborators. These controls do not construct the real MoT network or claim parity.
"""

import ast
import json
import os
import re
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import DictConfig, OmegaConf, read_write

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _RootConfig:
    model: SimpleNamespace
    executor: SimpleNamespace
    trainer: SimpleNamespace
    validated: bool
    frozen: bool

    def __init__(self, *, offload: bool = False) -> None:
        self.model = SimpleNamespace(
            config=SimpleNamespace(
                parallelism=SimpleNamespace(enabled=False, data_parallel_shard_degree=1, fsdp_cpu_offload=offload),
                compile=SimpleNamespace(enabled=False),
                activation_checkpointing=SimpleNamespace(mode="selective"),
                ema=SimpleNamespace(enabled=True),
                load_teacher_weights=True,
                student_load_from="unused-training-checkpoint",
                exclude_reasoner_weights_from_checkpoint=True,
                vlm_config=SimpleNamespace(pretrained_weights=SimpleNamespace(enabled=False)),
            )
        )
        self.executor = SimpleNamespace(config=SimpleNamespace(ema=SimpleNamespace(enabled=True)))
        self.trainer = SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=False))
        self.validated = self.frozen = False

    def validate(self) -> None:
        assert self.model.config.ema.enabled is False
        assert self.executor.config.ema.enabled is False
        self.validated = True

    def freeze(self) -> None:
        assert self.validated
        self.frozen = True


def _entry(namespace: dict[str, Any]) -> Any:
    path = Path(__file__).with_name("mot_checkpoint.py")
    assert path.is_file(), "The internal Q4 production receiver has not been implemented."
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_mot_checkpoint_execution"
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name]


def _public_entry(namespace: dict[str, Any]) -> Any:
    path = Path(__file__).with_name("mot_checkpoint.py")
    tree = ast.parse(path.read_text())
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"build_mot_checkpoint_execution", "load_model_from_checkpoint"}
    }
    assert "load_model_from_checkpoint" in functions, "The public M-3.4 loader receiver has not been implemented."
    exec(
        compile(
            ast.Module(
                body=[functions["build_mot_checkpoint_execution"], functions["load_model_from_checkpoint"]],
                type_ignores=[],
            ),
            str(path),
            "exec",
        ),
        namespace,
    )
    return namespace["load_model_from_checkpoint"]


def _collaborators(config: _RootConfig, *, safetensors: bool = False) -> tuple[dict[str, Any], list[Any]]:
    events: list[Any] = []
    copy_owned_config = run_path(str(Path(__file__).parents[2] / "configs/core/ownership.py"))["copy_owned_config"]

    class Pipeline(torch.nn.Module):
        config: Any
        net: torch.nn.Module
        parallel_dims: None

        def __init__(self, executor_config: Any) -> None:
            super().__init__()
            assert config.frozen
            self.config = copy_owned_config(config.model.config)
            with read_write(self.config) if OmegaConf.is_config(self.config) else nullcontext():
                self.config.ema.enabled = copy_owned_config(executor_config).ema.enabled
            self.net = torch.nn.Linear(2, 2)  # weight: [2,2], bias: [2]
            self.parallel_dims = None

        def cuda(self) -> "Pipeline":
            events.append("cuda")
            return self

    class Executor:
        pipeline: Pipeline
        config: Any

        def __init__(self, pipeline: Pipeline) -> None:
            self.pipeline = pipeline
            self.config = copy_owned_config(config.executor.config)

        def on_train_start(self) -> None:
            events.append("hook")

    def instantiate(recipe: Any, *, pipeline: Any = None, executor_config: Any = None) -> Any:
        if recipe is config.model:
            events.append("pipeline")
            assert executor_config is config.executor.config
            return Pipeline(executor_config)
        assert recipe is config.executor and isinstance(pipeline, Pipeline)
        events.append("executor")
        return Executor(pipeline)

    @contextmanager
    def timer(label: str) -> Any:
        events.append(("timer", label))
        yield

    def load_model(model: Any, **options: Any) -> None:
        events.append(("dcp", model, options))

    def load_vfm_model(**options: Any) -> None:
        events.append(("safetensors", options))

    namespace: dict[str, Any] = {
        "Any": Any,
        "torch": torch,
        "os": os,
        "re": re,
        "time": time,
        "importlib": SimpleNamespace(import_module=lambda _: SimpleNamespace(make_config=lambda: config)),
        "get_config_module": lambda _: "unused_config",
        "override": lambda resolved, _: resolved,
        "instantiate": instantiate,
        "QuantizationConfig": lambda **options: SimpleNamespace(method=options.get("method")),
        "log": SimpleNamespace(info=lambda _: None, warning=lambda _: None),
        "_is_safetensors_checkpoint": lambda *_: safetensors,
        "set_random_seed": lambda **options: events.append(("seed", options)),
        "timer": timer,
        "_load_model": load_model,
        "load_vfm_model": load_vfm_model,
        "_reload_pretrained_reasoner_after_checkpoint_load": lambda model: events.append(("reload", model)),
        "apply_quantization_inplace": lambda model, options: events.append(("ptq", model, options.method)),
        "reconfigure_moe_backend": lambda model, compile_config, backend: events.append(
            ("moe_backend", model, model.training, compile_config, backend)
        ),
    }
    return namespace, events


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("safetensors", [False, True])
def test_q4_preserves_one_recipe_pair_and_source_load_order(offload: bool, safetensors: bool) -> None:
    config = _RootConfig(offload=offload)
    namespace, events = _collaborators(config, safetensors=safetensors)
    build = _entry(namespace)
    pipeline, executor, full_root = build(
        "test", checkpoint_path="/checkpoint", seed=17, quantization_config={"method": "fp8"}
    )
    assert full_root is config and executor.pipeline is pipeline
    assert pipeline.config.ema.enabled is executor.config.ema.enabled is False
    assert config.model.config.load_teacher_weights is False
    assert config.model.config.student_load_from is None
    assert config.model.config.vlm_config.pretrained_weights.enabled is True
    expected_prefix: list[Any] = [
        ("seed", {"seed": 17, "by_rank": True}),
        ("timer", "instantiate model"),
        "pipeline",
        "executor",
    ]
    if not offload:
        expected_prefix.append("cuda")
    assert events[: len(expected_prefix) + 1] == [*expected_prefix, "hook"]
    load = events[len(expected_prefix) + 1]
    assert load[0] == ("safetensors" if safetensors else "dcp")
    if safetensors:
        assert load[1]["model"] is pipeline.net
        assert load[1]["checkpoint_path"] == "/checkpoint"
        assert not any(isinstance(event, tuple) and event[0] == "reload" for event in events)
    else:
        assert load[1] is pipeline and load[2]["checkpoint_path"] == "/checkpoint/model"
        assert events[-2] == ("reload", pipeline)
    assert events[-1] == ("ptq", pipeline, "fp8")
    config.executor.config.ema.enabled = True
    assert executor.config.ema.enabled is False


@pytest.mark.parametrize("safetensors", [False, True])
@pytest.mark.parametrize("moe_backend", [None, "native", "flash_infer_hopper_mega_moe"])
def test_loader_applies_an_explicit_moe_backend_in_eval_mode_after_loading(
    safetensors: bool, moe_backend: str | None
) -> None:
    config = _RootConfig()
    namespace, events = _collaborators(config, safetensors=safetensors)
    pipeline, _, _ = _entry(namespace)(
        "test", checkpoint_path="/checkpoint", quantization_config={"method": "fp8"}, moe_backend=moe_backend
    )
    names = [event[0] for event in events if isinstance(event, tuple)]
    applied = [event for event in events if isinstance(event, tuple) and event[0] == "moe_backend"]
    if moe_backend is None:
        assert applied == [] and pipeline.training
        return
    # Canonical rows are reordered after every weight write (including the reasoner reload) and before PTQ.
    assert names[-2:] == ["moe_backend", "ptq"]
    assert names.index("safetensors" if safetensors else "reload") < names.index("moe_backend")
    assert applied == [("moe_backend", pipeline, False, config.model.config.compile, moe_backend)]


def test_loader_keeps_safetensors_skip_regex_and_ema_error_after_original_hook() -> None:
    namespace, events = _collaborators(_RootConfig(), safetensors=True)
    pipeline, _, _ = _entry(namespace)("test", checkpoint_path="/checkpoint", keys_to_skip_loading=["a.b", "head["])
    load = next(event for event in events if isinstance(event, tuple) and event[0] == "safetensors")
    assert load[1]["model"] is pipeline.net
    assert load[1]["skip_patterns"] == [r".*a\.b.*", r".*head\[.*"]
    namespace, events = _collaborators(_RootConfig(), safetensors=True)
    with pytest.raises(ValueError, match="load_ema_to_reg=True is not supported"):
        _entry(namespace)("test", checkpoint_path="/checkpoint", load_ema_to_reg=True)
    assert events[-1] == "hook"


def test_dcp_ema_weight_selection_does_not_enable_runtime_ema() -> None:
    config = _RootConfig()
    namespace, events = _collaborators(config)
    pipeline, executor, full_root = _entry(namespace)("test", checkpoint_path="/checkpoint", load_ema_to_reg=True)
    load = next(event for event in events if isinstance(event, tuple) and event[0] == "dcp")
    assert load[1] is pipeline
    assert load[2]["load_ema_to_reg"] is True
    assert full_root is config
    assert config.model.config.ema.enabled is config.executor.config.ema.enabled is False
    assert pipeline.config.ema.enabled is executor.config.ema.enabled is False
    assert not hasattr(pipeline, "net_ema")
    assert not hasattr(executor, "ema_exp_coefficient")


def test_checkpoint_path_error_occurs_before_config_or_model_construction() -> None:
    namespace, events = _collaborators(_RootConfig())
    with pytest.raises(ValueError, match="checkpoint_path.*must be provided"):
        _entry(namespace)("test")
    assert events == []


def test_public_loader_returns_existing_executor_and_full_config_without_reconstruction() -> None:
    config = _RootConfig()
    namespace, events = _collaborators(config)
    executor, full_root = _public_entry(namespace)("test", checkpoint_path="/checkpoint")
    assert full_root is config
    assert executor.pipeline is not None
    assert events.count("pipeline") == 1
    assert events.count("executor") == 1


@pytest.mark.parametrize("linked_default", [False, True])
def test_real_omegaconf_linked_or_independent_ema_inputs_are_disabled_before_freeze(linked_default: bool) -> None:
    class OmegaRoot(_RootConfig):
        root: DictConfig

        def __init__(self) -> None:
            super().__init__()
            self.root = OmegaConf.create(
                {
                    "model": {"config": json.loads(json.dumps(vars(self.model.config), default=vars))},
                    "executor": {"config": {"ema": "${model.config.ema}" if linked_default else {"enabled": True}}},
                },
                flags={"allow_objects": True},
            )
            self.model = self.root.model
            self.executor = self.root.executor

        def freeze(self) -> None:
            super().freeze()
            OmegaConf.set_readonly(self.root, True)

    config = OmegaRoot()
    namespace, _ = _collaborators(config)
    pipeline, executor, full_root = _entry(namespace)("test", checkpoint_path="/checkpoint")
    assert full_root is config and executor.pipeline is pipeline
    assert OmegaConf.is_readonly(config.root)
    assert config.model.config.ema.enabled is config.executor.config.ema.enabled is False
    assert pipeline.config.ema.enabled is executor.config.ema.enabled is False
    with read_write(config.root):
        config.executor.config.ema.enabled = True
    assert pipeline.config.ema.enabled is executor.config.ema.enabled is False
