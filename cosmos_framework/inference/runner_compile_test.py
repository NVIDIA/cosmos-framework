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

"""RF-033-1: the five network compile switches of the original setup on the standalone route -- their original
Omni defaults (D1), the CLI / ``run_inference`` / ``Inferencer`` pass-through, and the translation at load time
(``inference.loading.compile``) from the setup's own degrees, as ``OmniInference._get_compile_config`` read them."""

from __future__ import annotations

import inspect
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import tyro

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.loading import compile as compile_module
from cosmos_framework.inference.loading import pipeline as loading_pipeline
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
from cosmos_framework.inference.runner_test import (  # noqa: F401  (the fixture)
    RecordingPipeline,
    _request,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SWITCHES = ("use_torch_compile", "use_cuda_graphs", "cuda_graph_scope", "compiled_region", "compile_dynamic")
# common/args.py:683-714 (ParallelismOverrides) overridden by args.py:2812-2815 (OmniSetupOverrides): D1.
ORIGINAL_OMNI_DEFAULTS = {
    "use_torch_compile": True,
    "use_cuda_graphs": False,
    "cuda_graph_scope": "block",
    "compiled_region": "all",
    "compile_dynamic": True,
}
_FLAGS = [
    "--no-use-torch-compile",
    "--use-cuda-graphs",
    "--cuda-graph-scope",
    "forward",
    "--compiled-region",
    "language",
    "--no-compile-dynamic",
]
_FLAGGED = {
    "use_torch_compile": False,
    "use_cuda_graphs": True,
    "cuda_graph_scope": "forward",
    "compiled_region": "language",
    "compile_dynamic": False,
}


def test_route_defaults_are_the_original_omni_setup_defaults(tmp_path: Path) -> None:
    # Pinned against the ported setup schema itself, not against literals.
    assert {name: OmniSetupOverrides.model_fields[name].default for name in SWITCHES} == ORIGINAL_OMNI_DEFAULTS
    for function in (runner.run_inference, inferencer.Inferencer.__init__):
        parameters = inspect.signature(function).parameters
        assert {name: parameters[name].default for name in SWITCHES} == ORIGINAL_OMNI_DEFAULTS, function
    args = tyro.cli(runner.InferenceArgs, args=["-i", str(tmp_path / "request.json"), "-o", str(tmp_path / "out")])
    assert {name: getattr(args, name) for name in SWITCHES} == ORIGINAL_OMNI_DEFAULTS
    standalone = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu")
    assert {name: getattr(standalone, name) for name in SWITCHES} == ORIGINAL_OMNI_DEFAULTS


def test_cli_flags_reach_run_inference_and_the_inferencer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    request = _request(tmp_path)
    argv = ["-i", str(request), "-o", str(tmp_path / "out"), *_FLAGS]
    args = tyro.cli(runner.InferenceArgs, args=argv)
    assert {name: getattr(args, name) for name in SWITCHES} == _FLAGGED
    # main() maps every switch onto run_inference ...
    real_run_inference = runner.run_inference
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(runner, "run_inference", lambda *args, **kwargs: recorded.update(kwargs) or [])
    monkeypatch.setattr(sys, "argv", ["inference", *argv])
    runner.main()
    assert {name: recorded[name] for name in SWITCHES} == _FLAGGED
    # ... and run_inference hands them to the Inferencer it constructs.
    constructed: dict[str, Any] = {}

    class _Inferencer:
        def __init__(self, checkpoint_path: Any, **kwargs: Any) -> None:
            constructed.update(kwargs)

        def run(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

    monkeypatch.setattr(runner, "Inferencer", _Inferencer)
    real_run_inference([request], tmp_path / "out", **_FLAGGED)
    assert {name: constructed[name] for name in SWITCHES} == _FLAGGED


def _run_with_recorded_loader(
    monkeypatch: pytest.MonkeyPatch, pipeline: RecordingPipeline, tmp_path: Path, **options: Any
) -> tuple[dict[str, Any], list[str]]:
    """Run one request with the loader stood in; return its kwargs and the CUDA-graph warnings."""
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        loading_pipeline,
        "load_mot_inference",
        lambda source, **kwargs: recorded.update(source=source, **kwargs) or pipeline,
    )
    warnings: list[str] = []
    warning = compile_module.log.warning
    # One logger object serves the whole route: keep its other warnings (the clamp), count only the graph drop.
    monkeypatch.setattr(
        compile_module.log,
        "warning",
        lambda message, *args, **kwargs: (warnings.append(message), warning(message, *args, **kwargs)),
    )
    standalone = inferencer.Inferencer("nvidia/Cosmos3-Nano", device="cpu", local_files_only=True, **options)
    results = standalone.run([_request(tmp_path, seed=4)], tmp_path / "out")
    assert results[0].status == "success" and standalone.executor is pipeline
    return recorded, [message for message in warnings if message.startswith("CUDA graphs were requested")]


def test_run_translates_the_switches_for_the_loader(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded, warnings = _run_with_recorded_loader(
        monkeypatch, pipeline, tmp_path, use_cuda_graphs=True, compiled_region="language", compile_dynamic=False
    )
    assert recorded["compile_config"] == CompileConfig(
        enabled=True, use_cuda_graphs=True, cuda_graph_scope="block", compiled_region="language", compile_dynamic=False
    )
    assert (recorded["dp_shard_size"], recorded["cp_size"], recorded["cfgp_size"]) == (1, 1, 1)
    assert warnings == []
    # Receiving review requires the complete legacy setup, including the requested compile switches.
    setup = json.loads((tmp_path / "out" / "setup_args.json").read_text())
    assert {name: setup[name] for name in SWITCHES} == {
        "use_torch_compile": True,
        "use_cuda_graphs": True,
        "cuda_graph_scope": "block",
        "compiled_region": "language",
        "compile_dynamic": False,
    }


def test_graphs_requested_on_a_cfgp_mesh_are_dropped_with_the_reason(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(inferencer, "_init_distributed", lambda: pytest.fail("an initialized group is adopted"))
    # A real one-rank group stands in for torchrun's, as runner_test does; the latency preset resolves cfgp 2.
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'gloo-init'}", rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        recorded, warnings = _run_with_recorded_loader(monkeypatch, pipeline, tmp_path, use_cuda_graphs=True)
    finally:
        dist.destroy_process_group()
    assert (recorded["dp_shard_size"], recorded["cp_size"], recorded["cfgp_size"]) == (1, 1, 2)
    assert recorded["compile_config"] == CompileConfig(
        enabled=True, use_cuda_graphs=False, cuda_graph_scope="block", compiled_region="all", compile_dynamic=True
    )
    assert len(warnings) == 1 and "dp_shard_size=1, cp_size=1, cfgp_size=2" in warnings[0]


def test_no_world_dp_shard_request_masks_graphs_from_the_setup_degrees_as_the_original(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    recorded, warnings = _run_with_recorded_loader(
        monkeypatch, pipeline, tmp_path, dp_shard_size=2, use_cuda_graphs=True
    )
    # The loader receives the clamped single rank (_resolve_parallelism, the shadow's no-world rule) ...
    assert (recorded["dp_shard_size"], recorded["cp_size"], recorded["cfgp_size"]) == (1, 1, 1)
    # ... but the mask read the setup's dp_shard_size=2, as the original read setup_args: graphs dropped.
    assert recorded["compile_config"].use_cuda_graphs is False and recorded["compile_config"].enabled is True
    assert len(warnings) == 1 and "dp_shard_size=2, cp_size=1, cfgp_size=1" in warnings[0]


def test_a_supplied_executor_is_not_translated_or_reloaded(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        compile_module,
        "compile_config_from_switches",
        lambda **kwargs: pytest.fail("a supplied executor keeps its own construction"),
    )
    monkeypatch.setattr(loading_pipeline, "load_mot_inference", lambda *args, **kwargs: pytest.fail("no load"))
    results = runner.run_inference([_request(tmp_path)], tmp_path / "out", pipeline=pipeline, use_cuda_graphs=True)
    assert results[0].status == "success" and len(pipeline.calls) == 1
