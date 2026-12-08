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

"""The original setup-level ``sampler`` selection on the standalone route (RF-030-edm).

Only the UniPC sampler runs here. ``edm`` is rejected before anything is loaded or written,
with the reason (the original ``--sampler edm`` path is broken at the baseline snapshot) and the
record pointer; the default leaves the resolved-options document unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import tyro

from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.runner_test import (  # noqa: F401  # fixture reuse
    RecordingPipeline,
    _request,
    pipeline,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_edm_sampler_is_rejected_before_any_load_or_write(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    request = _request(tmp_path)
    with pytest.raises(ValueError, match="EDM sampler is deferred.*RF-030-edm") as info:
        runner.run_inference([request], tmp_path / "out", pipeline=pipeline, sampler="edm")
    assert "d9ad22f1475" in str(info.value) and "line" not in str(info.value)
    assert pipeline.calls == [] and not (tmp_path / "out").exists()


def test_edm_sampler_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="EDM sampler is deferred"):
        inferencer.Inferencer(sampler="edm")


def test_unknown_sampler_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported sampler 'ddim'"):
        inferencer.Inferencer(sampler="ddim")  # type: ignore[arg-type]


def test_cli_sampler_flag_reaches_the_runner(tmp_path: Path, pipeline: RecordingPipeline) -> None:
    request = _request(tmp_path)
    options = tyro.cli(runner.InferenceArgs, args=["-i", str(request), "-o", str(tmp_path / "out"), "--sampler", "edm"])
    assert options.sampler == "edm"
    with pytest.raises(ValueError, match="EDM sampler is deferred"):
        runner.run_inference(options.input, options.output, pipeline=pipeline, sampler=options.sampler)
    with pytest.raises(SystemExit):  # tyro rejects values outside the Literal
        tyro.cli(runner.InferenceArgs, args=["-i", str(request), "-o", str(tmp_path / "out"), "--sampler", "ddim"])


def test_default_sampler_runs_and_leaves_the_setup_document_unchanged(
    tmp_path: Path, pipeline: RecordingPipeline
) -> None:
    options = tyro.cli(runner.InferenceArgs, args=["-i", str(_request(tmp_path)), "-o", str(tmp_path / "out")])
    assert options.sampler == "unipc"
    results = runner.run_inference(options.input, options.output, pipeline=pipeline, sampler=options.sampler)
    assert [result.status for result in results] == ["success"] and len(pipeline.calls) == 1
    # The complete legacy setup now records the sampler as requested by receiving review.
    setup_args = json.loads((tmp_path / "out" / "setup_args.json").read_text())
    assert setup_args["sampler"] == "unipc"


@pytest.mark.parametrize(
    ("values", "override"),
    [
        (["-1.35", "5.65"], "[-1.35,5.65]"),
        (["-1.35", "5.65", "8"], "[-1.35,5.65,8.0]"),
    ],
)
def test_cli_plateau_schedule_becomes_the_inference_config_override(
    tmp_path: Path, values: list[str], override: str
) -> None:
    argv = ["-i", str(_request(tmp_path)), "-o", str(tmp_path / "out"), "--plateau-schedule", *values]
    argv += ["--experiment-overrides", f"{runner.PLATEAU_SCHEDULE_OVERRIDE}[0,1]", "model.config.other=1"]
    options = tyro.cli(runner.InferenceArgs, args=argv)
    assert options.plateau_schedule == [float(value) for value in values]
    assert runner.with_plateau_schedule(options.experiment_overrides, options.plateau_schedule) == [
        "model.config.other=1",
        f"{runner.PLATEAU_SCHEDULE_OVERRIDE}{override}",
    ]


def test_cli_plateau_schedule_default_and_length(tmp_path: Path) -> None:
    options = tyro.cli(runner.InferenceArgs, args=["-i", str(_request(tmp_path)), "-o", str(tmp_path / "out")])
    assert options.plateau_schedule is None
    assert runner.with_plateau_schedule(["model.config.other=1"], None) == ["model.config.other=1"]
    with pytest.raises(ValueError, match="CLEAN NOISY"):
        runner.with_plateau_schedule([], [1.0])
