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

import numpy as np
import pytest
import torch

from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.degrade import plan_degradation
from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.inference_degradation import (
    InferenceDegradation,
    degrade_frames,
    scale_plan,
)
from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.profiles import get_profile

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

PROFILE = "p1_second_order"


def _frames(num_frames: int = 3, height: int = 72, width: int = 128) -> torch.Tensor:  # returns [T,3,H,W] uint8
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:height, 0:width]
    base = 128 + 60 * np.sin(x / 7.0) * np.cos(y / 5.0)  # [H,W]
    frames = np.stack([base + rng.normal(0, 8, (height, width)) for _ in range(num_frames * 3)])  # [T*3,H,W]
    return torch.from_numpy(np.clip(frames, 0, 255).astype(np.uint8)).reshape(num_frames, 3, height, width)


def _degrade(frames: torch.Tensor, strength: float, seed: int) -> torch.Tensor:  # [T,3,H,W] uint8 -> uint8
    return degrade_frames(frames.float() / 255.0, InferenceDegradation(PROFILE, strength, seed))


def _psnr(degraded: torch.Tensor, clean: torch.Tensor) -> float:
    mse = ((degraded.float() - clean.float()) ** 2).mean().item()
    return 10 * np.log10(255**2 / mse)


def test_zero_strength_returns_the_input() -> None:
    frames = _frames()
    assert torch.equal(_degrade(frames, 0.0, seed=11), frames)


def test_the_knob_starts_near_the_clean_input() -> None:
    frames = _frames()
    for seed in (1, 2, 3):
        assert _psnr(_degrade(frames, 0.02, seed), frames) > 38.0, seed


def test_degradation_grows_with_strength() -> None:
    frames = _frames()
    for seed in (1, 2, 3):
        psnrs = [_psnr(_degrade(frames, strength, seed), frames) for strength in (0.1, 0.5, 1.0)]
        assert psnrs[0] > psnrs[1] > psnrs[2], (seed, psnrs)


def test_every_strength_scales_the_same_draw() -> None:
    plan = plan_degradation(get_profile(PROFILE), (72, 128), seed=5, target_size=(72, 128))
    for strength in (0.5, 1.0):
        scaled = scale_plan(plan, strength)
        assert [(op.op, op.stage) for op in scaled.ops] == [(op.op, op.stage) for op in plan.ops]
        for original, op in zip(plan.ops, scaled.ops):
            if original.op == "resize":
                assert op.params["skipped"]
            if original.op == "gaussian_noise":
                assert op.params["sigma"] == pytest.approx(strength * original.params["sigma"])
            if original.op == "jpeg":
                assert op.params["quality"] == original.params["quality"]
            if original.op == "blur":
                center = original.kernel.shape[0] // 2
                assert op.kernel.sum() == pytest.approx(original.kernel.sum())
                assert op.kernel[center, center] == pytest.approx(
                    (1 - strength) + strength * original.kernel[center, center]
                )
                if strength == 1.0:
                    np.testing.assert_allclose(op.kernel, original.kernel)


def test_outputs_are_deterministic_per_seed() -> None:
    frames = _frames()
    first = _degrade(frames, 0.35, seed=3)
    assert torch.equal(first, _degrade(frames, 0.35, seed=3)) and first.shape == frames.shape
    assert not torch.equal(first, _degrade(frames, 0.35, seed=4))


def test_out_of_range_strength_and_codec_profiles_are_refused() -> None:
    with pytest.raises(ValueError):
        InferenceDegradation(PROFILE, 1.5, seed=0)
    with pytest.raises(ValueError):
        InferenceDegradation("p3_video_codec", 0.5, seed=0)
    with pytest.raises(ValueError):
        InferenceDegradation("p0_clean_bicubic", 0.5, seed=0)
