# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""EP request validation and public entry-to-loader wiring."""

import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.inference import runner
from cosmos_framework.inference.loading.mot import _inference_parallel_dims
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
from cosmos_framework.inference.runner_compile_test import _run_with_recorded_loader
from cosmos_framework.inference.runner_test import (
    RecordingPipeline,
    _request,
)
from cosmos_framework.inference.runner_test import (
    pipeline as pipeline,  # Reuse the tiny published checkpoint and real request-output path.
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("ep_size", [0, 3, 8])
def test_ep_rejects_invalid_inference_groups(ep_size: int) -> None:
    with pytest.raises(ValueError, match="ep_size"):
        OmniSetupOverrides(checkpoint_path="", cp_size=2, cfgp_size=2, ep_size=ep_size).build_parallelism(
            world_size=8, local_world_size=8, device_memory_bytes=1
        )


@pytest.mark.parametrize(
    ("cp_size", "cfgp_size", "ep_size"), [(1, 2, 2), (2, 2, 4)], ids=["cp1-cfg2-ep2", "cp2-cfg2-ep4"]
)
def test_ep_rejects_groups_spanning_cfg_branches(cp_size: int, cfgp_size: int, ep_size: int) -> None:
    """The two CFG branches can run different MoE calls (a warm text-KV cache skips one), so EP stays within CP."""
    with pytest.raises(ValueError, match="ep_size must divide cp_size"):
        OmniSetupOverrides(checkpoint_path="", cp_size=cp_size, cfgp_size=cfgp_size, ep_size=ep_size).build_parallelism(
            world_size=cp_size * cfgp_size, local_world_size=cp_size * cfgp_size, device_memory_bytes=1
        )
    with pytest.raises(ValueError, match="ep_size must divide cp_size"):
        _inference_parallel_dims(
            torch.device("cpu"), dp_shard_size=1, cp_size=cp_size, cfgp_size=cfgp_size, ep_size=ep_size
        )


def test_ep_accepts_groups_inside_one_cfg_branch() -> None:
    OmniSetupOverrides(checkpoint_path="", cp_size=2, cfgp_size=2, ep_size=2).build_parallelism(
        world_size=4, local_world_size=4, device_memory_bytes=1
    )


def test_direct_loading_rejects_ep_across_independent_replicas() -> None:
    with pytest.raises(ValueError, match="ep_size must divide"):
        _inference_parallel_dims(torch.device("cpu"), dp_shard_size=4, cp_size=1, cfgp_size=1, ep_size=4)


def test_ep_fsdp_rejects_independent_replicas_before_loading(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setattr(runner.Inferencer, "_load_executor", lambda *a, **k: pytest.fail("no model may be loaded"))
    with pytest.raises(ValueError, match="EP with FSDP requires a single inference replica"):
        runner.run_inference(
            [_request(tmp_path)],
            tmp_path / "out",
            pipeline=pipeline,
            dp_shard_size=2,
            cp_size=2,
            cfgp_size=1,
            ep_size=2,
        )
    assert pipeline.calls == [] and not (tmp_path / "out").exists()


def test_cli_ep_degree_reaches_the_public_inferencer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class RecordingInferencer:
        def __init__(self, checkpoint_path: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        def run(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

    monkeypatch.setattr(runner, "Inferencer", RecordingInferencer)
    monkeypatch.setattr(
        sys,
        "argv",
        ["inference", "-i", str(_request(tmp_path)), "-o", str(tmp_path / "out"), "--cp-size", "2", "--ep-size", "2"],
    )
    runner.main()
    assert captured["ep_size"] == 2 and captured["cp_size"] == 2


def test_ep_reaches_loading_and_preserves_request_outputs(
    tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in runner_compile_test, a one-rank Gloo group stands in for torchrun.
    # The loader records the real resolved options, while the tiny executor emits the output.
    monkeypatch.setenv("WORLD_SIZE", "2")
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1, timeout=timedelta(seconds=15)
    )
    try:
        recorded, warnings = _run_with_recorded_loader(
            monkeypatch, pipeline, tmp_path, cp_size=2, cfgp_size=1, ep_size=2, use_cuda_graphs=True
        )
    finally:
        dist.destroy_process_group()
    assert recorded["ep_size"] == 2 and recorded["cp_size"] == 2
    assert recorded["compile_config"].use_cuda_graphs is False
    assert len(warnings) == 1
