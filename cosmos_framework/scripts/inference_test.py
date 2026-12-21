# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest


def _run_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: list[dict[str, Any]],
    *,
    build_sample: Any = None,
) -> tuple[Any, list[str], Path]:
    from cosmos_framework.inference import inferencer, runner
    from cosmos_framework.inference.loading import pipeline as loading
    from cosmos_framework.inference.preprocessing import omni_requests
    from cosmos_framework.inference.runner_test import RecordingPipeline, _snapshot
    from cosmos_framework.scripts import inference

    input_path = tmp_path / "samples.jsonl"
    input_path.write_text("".join(json.dumps({"num_frames": 1, **sample}) + "\n" for sample in samples))
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference",
            "-i",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--checkpoint-path",
            "Cosmos3-Nano",
            "--device",
            "cpu",
            "--no-guardrails",
            "--no-diffusion-cache",
            "--skip-invalid-samples",
        ],
    )
    monkeypatch.setattr(omni_requests, "_get_device_memory_bytes", lambda: 80 << 30)
    events: list[str] = []
    pipe = RecordingPipeline(_snapshot(tmp_path))
    monkeypatch.setattr(runner, "init_cli_logging", lambda path: path.mkdir(parents=True, exist_ok=True))
    monkeypatch.setattr(inferencer.DiffusersSnapshot, "from_pretrained", lambda *args, **kwargs: pipe.snapshot)
    monkeypatch.setattr(loading, "load_mot_inference", lambda *args, **kwargs: events.append("create") or pipe)
    monkeypatch.setattr(inferencer, "_rank_world_size", lambda: (0, 1))
    monkeypatch.setattr(
        inferencer,
        "dist",
        Mock(
            is_initialized=lambda: True,
            get_rank=lambda: 0,
            get_world_size=lambda: 1,
            barrier=lambda: events.append("barrier"),
        ),
    )
    monkeypatch.setattr(inferencer, "sync_distributed_errors", lambda *args: nullcontext())
    monkeypatch.setattr(
        runner.OmniSampleOverrides, "download", lambda self, path: events.append(f"download {self.name}")
    )
    if build_sample is not None:
        monkeypatch.setattr(runner.OmniSampleOverrides, "build_sample", build_sample)
        with pytest.raises(ValueError, match="All 1 inference samples were skipped"):
            inference.main()
    else:
        inference.main()
    return pipe, events, output_dir


@pytest.mark.L0
@pytest.mark.CPU
def test_ranks_wait_for_rank0_downloads_before_building_the_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples = [{"name": "first", "prompt": "a"}, {"name": "second", "prompt": "b"}]

    pipe, events, output_dir = _run_cli(tmp_path, monkeypatch, samples)

    assert events == ["download first", "download second", "barrier", "create"]
    assert [prompt.split(". This image is of ")[0] for call in pipe.calls for prompt in call["prompts"]] == ["a", "b"]
    receipt = json.loads((output_dir / "setup_args.json").read_text())
    assert receipt["checkpoint_path"] == "Cosmos3-Nano"


@pytest.mark.L0
@pytest.mark.CPU
def test_skip_receipt_keeps_the_requested_sample_args(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def build_sample(self: Any, **kwargs: Any) -> Any:
        # Sample preparation mutates the overrides before it can reject them.
        self.prompt = "mutated during build"
        raise ValueError("unsupported modality")

    pipe, _, output_dir = _run_cli(
        tmp_path, monkeypatch, [{"name": "skipped", "prompt": "as requested"}], build_sample=build_sample
    )

    assert pipe.calls == []
    receipt = json.loads((output_dir / "skipped" / "sample_outputs.json").read_text())
    assert receipt["status"] == "skip"
    assert receipt["args"]["prompt"] == "as requested"


@pytest.mark.L0
@pytest.mark.CPU
def test_nested_sample_names_stay_under_the_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipe, _, output_dir = _run_cli(tmp_path, monkeypatch, [{"name": "inference_prompt/episode", "prompt": "a"}])

    assert pipe.calls
    assert (output_dir / "inference_prompt" / "episode" / "sample_outputs.json").is_file()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("name", ["../escape", "/abs/path", "a/../../escape"])
def test_sample_names_cannot_escape_the_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    with pytest.raises(ValueError, match="Sample name"):
        _run_cli(tmp_path, monkeypatch, [{"name": name, "prompt": "a"}])
