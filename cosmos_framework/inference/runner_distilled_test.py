# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# -----------------------------------------------------------------------------
"""The standalone runner's distilled choice (RF-030 fixed-step follow-up): for an inference-mode executor with a
``fixed_step_sampler`` the Inferencer passes that solver and guidance 1.0 to ``generate`` (the original entry,
``inference.py:3704-3707`` / ``:4085-4086``); a regular model gets neither."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_framework.inference import runner
from cosmos_framework.inference.runner_test import RecordingPipeline, _request, _snapshot

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class DistilledRecordingPipeline(RecordingPipeline):
    def __init__(self, snapshot) -> None:  # noqa: ANN001 -- the test fake mirrors RecordingPipeline
        super().__init__(snapshot)
        self.config = SimpleNamespace(enable_inference_mode=True)
        self.fixed_step_sampler = object()


def test_the_runner_passes_the_distilled_solver_and_guidance_one_for_an_inference_mode_executor(tmp_path: Path) -> None:
    pipeline = DistilledRecordingPipeline(_snapshot(tmp_path / "snapshot"))
    runner.run_inference([_request(tmp_path, seed=4, guidance=3.0, num_steps=7)], tmp_path / "out", pipeline=pipeline)
    (call,) = pipeline.calls
    assert call["sampler"] is pipeline.fixed_step_sampler
    assert call["guidance"] == 1.0  # the request's 3.0 is overridden as the original entry did
    assert (
        call["num_steps"] == 7
    )  # the solver ignores it (omni_mot_model.py:4504); the request value is handed on unchanged


def test_the_runner_passes_no_solver_for_a_regular_model(tmp_path: Path) -> None:
    pipeline = RecordingPipeline(_snapshot(tmp_path / "snapshot"))
    runner.run_inference([_request(tmp_path, seed=4, guidance=3.0)], tmp_path / "out", pipeline=pipeline)
    (call,) = pipeline.calls
    assert "sampler" not in call and call["guidance"] == 3.0
