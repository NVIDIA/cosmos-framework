# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shipped Transfer specs and requests must build without errors or ignored-setting warnings."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.inference import args as args_module
from cosmos_framework.inference import transfer
from cosmos_framework.inference.args import OmniSampleOverrides

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COOKBOOK_SPECS = _REPO_ROOT / ".agents/skills/cookbooks/cosmos3/generator/transfer/specs"


def _nano_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        action_gen=False,
        sound_gen=False,
        resolution="720",
        video_temporal_causal=False,
        fixed_step_sampler_config=None,
        tokenizer=SimpleNamespace(temporal_compression_factor=4),
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
        rectified_flow_inference_config=SimpleNamespace(scheduler_type="unipc"),
    )


def _record_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    warnings: list[str] = []
    monkeypatch.setattr(args_module.log, "warning", lambda message, *_a, **_k: warnings.append(message))
    return warnings


@pytest.mark.parametrize("spec", sorted(_COOKBOOK_SPECS.glob("*.json")), ids=lambda path: path.stem)
def test_cookbook_transfer_spec_builds_without_ignored_setting_warnings(
    spec: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (overrides,) = OmniSampleOverrides.from_files([spec])
    if str(overrides.vision_path).startswith("https://"):
        # Keep the test offline; only the request fields matter for building the sample.
        stand_in = tmp_path / "vision.mp4"
        stand_in.touch()
        overrides.vision_path = str(stand_in)
    warnings = _record_warnings(monkeypatch)
    # The spec's relative negative_prompt_file is resolved against the spec's folder when the spec is read;
    # its caption is still not used, because the defaults already supply the negative caption.
    monkeypatch.chdir(tmp_path)
    overrides.output_dir = tmp_path / "out"
    overrides.download(overrides.output_dir / "inputs")

    sample = overrides.build_sample(model_config=_nano_model_config())

    assert not [w for w in warnings if w.startswith("[transfer]")]
    assert {"fps", "num_frames"} <= sample.requested_fields


@pytest.mark.parametrize(
    ("requested", "total_frames", "input_fps", "expected"),
    [
        ({"fps": 30, "num_frames": 121}, 121, 30.0, []),
        ({"fps": 30, "num_frames": 121}, 121, 29.97, []),
        ({"fps": 10}, 121, 30.0, ["'fps'=10 has no effect with a video input"]),
        ({"fps": 10}, 1, 0.0, []),
        ({"num_frames": 61}, 121, 30.0, ["'num_frames'=61 does not set the Transfer output length"]),
        ({"num_frames": 601}, 600, 30.0, []),
        ({}, 93, 16.0, []),
    ],
)
def test_requested_fps_and_num_frames_warn_only_when_the_source_disagrees(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: dict,
    total_frames: int,
    input_fps: float,
    expected: list[str],
) -> None:
    control = tmp_path / "depth.mp4"
    control.touch()
    overrides = OmniSampleOverrides(
        name="sample", depth={"control_path": str(control)}, output_dir=tmp_path, **requested
    )
    overrides.download(tmp_path / "inputs")
    sample = overrides.build_sample(model_config=_nano_model_config())
    warnings: list[str] = []
    monkeypatch.setattr(transfer.log, "warning", lambda message, *_a, **_k: warnings.append(message))

    transfer._warn_unused_length_and_fps(sample, total_frames, input_fps, temporal_compression_factor=4)

    assert len(warnings) == len(expected)
    for message, text in zip(warnings, expected, strict=True):
        assert text in message
