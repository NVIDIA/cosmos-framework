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

from pathlib import Path
from types import SimpleNamespace

import pydantic
import pytest
import torch

from cosmos_framework.inference.inferencer import GuardrailBlockedError, _run_video_guardrail
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides
from cosmos_framework.inference.preprocessing.requests import MAX_SEED, SampleArgs

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("quality", [1, 5, 10])
def test_video_quality_accepts_encoder_range(quality):
    assert OmniSampleOverrides(video_save_quality=quality).video_save_quality == quality


@pytest.mark.parametrize("quality", [-1, 0, 11])
def test_video_quality_rejects_invalid_input(quality):
    with pytest.raises(pydantic.ValidationError):
        OmniSampleOverrides(video_save_quality=quality)


@pytest.mark.parametrize("seed", [0, 2025, MAX_SEED])
def test_seed_accepts_sampler_range(seed):
    assert OmniSampleOverrides(seed=seed).seed == seed


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1, 2**64])
def test_seed_rejects_invalid_input(seed):
    with pytest.raises(pydantic.ValidationError):
        OmniSampleOverrides(seed=seed)


def test_expanded_seed_limits(tmp_path: Path):
    fields = dict(output_dir=tmp_path, model="", extra={}, name="s", tensors_file=None, pickle_file=None, num_outputs=2)
    assert SampleArgs(**fields, seed=MAX_SEED - 1).seed == MAX_SEED - 1
    with pytest.raises(pydantic.ValidationError, match="per-output seeds"):
        SampleArgs(**fields, seed=MAX_SEED)


@pytest.mark.parametrize("benchmark", [True, False])
@pytest.mark.parametrize("case", ["safe", "blocked", "error"])
def test_only_face_blur_disables_autotuning(monkeypatch, benchmark, case):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", benchmark)
    calls = []

    class VideoRunner:
        def run_safety_check(self, frames):
            calls.append(("check", torch.backends.cudnn.benchmark))
            return case != "blocked", "unsafe"

        def postprocess(self, frames):
            calls.append(("blur", torch.backends.cudnn.benchmark))
            if case == "error":
                raise RuntimeError("detector failed")
            return frames

    runners = SimpleNamespace(video=VideoRunner())
    video = torch.zeros(3, 1, 4, 4)
    if case == "blocked":
        with pytest.raises(GuardrailBlockedError):
            _run_video_guardrail(runners, "sample", video)
    elif case == "error":
        with pytest.raises(RuntimeError, match="detector failed"):
            _run_video_guardrail(runners, "sample", video)
    else:
        torch.testing.assert_close(_run_video_guardrail(runners, "sample", video), video)
    expected = [("check", benchmark)]
    if case != "blocked":
        expected.append(("blur", False))
    assert calls == expected
    assert torch.backends.cudnn.benchmark is benchmark
