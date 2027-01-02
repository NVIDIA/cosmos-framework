# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The routed-expert backend choice from the CLI to the published (Diffusers) and training (DCP) loaders."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.loading import pipeline as loading_pipeline
from cosmos_framework.inference.preprocessing.omni_requests import OmniSetupOverrides
from cosmos_framework.inference.runner_test import (  # noqa: F401  (the fixture)
    FakeGuardrails,
    RecordingPipeline,
    _request,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("moe_backend", [None, "native", "flash_infer_hopper_mega_moe"])
def test_cli_moe_backend_reaches_the_published_loader_and_is_recorded(
    moe_backend: str | None, tmp_path: Path, pipeline: RecordingPipeline, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise the real CLI and safety pipeline with scripted guardrails on CPU.
    guardrails = FakeGuardrails(monkeypatch)
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipeline.snapshot)
    recorded: dict[str, Any] = {}
    monkeypatch.setattr(
        loading_pipeline,
        "load_mot_inference",
        lambda source, **kwargs: recorded.update(source=source, **kwargs) or pipeline,
    )
    request = _request(tmp_path, seed=4)
    # The CLI enables the diffusion cache by default; the recording executor has no MoT pipeline to cache.
    argv = ["-i", str(request), "-o", str(tmp_path / "out"), "--device", "cpu", "--local-files-only"]
    argv.extend(["--no-diffusion-cache", "--guardrails"])
    if moe_backend is not None:
        argv += ["--moe-backend", moe_backend]
    monkeypatch.setattr(sys, "argv", ["inference", *argv])
    runner.main()
    assert guardrails.calls == [{"offload_guardrail_models": False}]
    # Unset keeps the loader's own default, so the keyword is passed only when chosen.
    assert recorded.get("moe_backend") == moe_backend and ("moe_backend" in recorded) == (moe_backend is not None)
    assert json.loads((tmp_path / "out" / "setup_args.json").read_text())["moe_backend"] == moe_backend


@pytest.mark.parametrize("moe_backend", [None, "native", "flash_infer_hopper_mega_moe"])
def test_training_checkpoints_hand_the_moe_backend_to_the_dcp_loader(
    moe_backend: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from cosmos_framework.runtime import assembly
    from cosmos_framework.runtime.manifests import mot_checkpoint

    class Loaded(Exception):
        pass

    loads: list[dict[str, Any]] = []

    def load(**kwargs: Any) -> tuple[SimpleNamespace, None]:
        loads.append(kwargs)
        return SimpleNamespace(pipeline=torch.nn.Linear(1, 1)), None

    def save_config(*args: Any) -> None:
        raise Loaded

    monkeypatch.setattr(mot_checkpoint, "load_model_from_checkpoint", load)
    monkeypatch.setattr(assembly, "save_config", save_config)  # stop once the model is ready
    overrides = OmniSetupOverrides(
        checkpoint_path="Cosmos3-Nano", output_dir=tmp_path / "out", dp_shard_size=1, cp_size=1, cfgp_size=1
    )
    setup = overrides.build_setup(world_size=1, local_world_size=1, device_memory_bytes=10**12)
    setup = setup.model_copy(update={"moe_backend": moe_backend})
    with pytest.raises(Loaded):
        runner._training_inferencer(setup)
    assert [kwargs["moe_backend"] for kwargs in loads] == [moe_backend]
