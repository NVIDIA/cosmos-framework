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
"""Degrade a supplied SR input at inference with a training degradation profile, at a chosen strength.

Training turns HR crops into LR inputs with a Real-ESRGAN style profile, so a model trained on degraded inputs sees
a cleaner input at inference than it did in training. Like Imagen's noise-conditioning augmentation at sampling time,
this degrades the LR the model receives by a controllable amount. The profile's plan is sampled on the LR grid (input
size equals output size) and every operation's effect is scaled by ``strength`` ``s`` in ``[0, 1]``: its output
becomes ``x + s * (op(x) - x)``. For a blur that is the kernel ``(1 - s) * delta + s * k``; for noise it is the noise
scaled by ``s``; for JPEG it blends the input with its round trip at the sampled quality.

The plan's resizes are skipped. The input is already on the LR grid, and resampling to an intermediate size and back
costs about 28 dB PSNR against the clean input whatever the size change, so the knob would jump from clean at
``s = 0`` to that fixed blur at any ``s > 0``. They stay in the plan marked ``skipped`` so every noise operation keeps
its index, from which its per-frame noise stream is seeded as in training.

``s = 0`` returns the input. One plan is sampled per clip from ``seed`` and noise is drawn per frame, so every
strength scales the same draw.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch

from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation import ops
from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.degrade import (
    DegradationPlan,
    PlannedOp,
    _apply_noise_per_frame,
    plan_degradation,
)
from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.diffjpeg import DiffJPEG
from cosmos_framework.datasets.generator.augmentors.hr_lr_degradation.profiles import (
    RealESRGANProfile,
    get_profile,
)


def scalable_profile(profile_name: str) -> RealESRGANProfile:
    """Return a profile whose per-frame operations this module can scale; codec stages are refused."""
    profile = get_profile(profile_name)
    if not isinstance(profile, RealESRGANProfile):
        raise ValueError(f"{profile_name} is not a Real-ESRGAN style degradation profile")
    if profile.codec is not None:
        raise ValueError(f"{profile_name} has a codec stage, which inference degradation does not scale")
    return profile


def validate_degradation(profile_name: str, strength: float) -> None:
    """Reject an unscalable profile or a strength outside ``[0, 1]``."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"LR degradation strength must be in [0, 1], got {strength}")
    scalable_profile(profile_name)


@dataclass(frozen=True)
class InferenceDegradation:
    """One supplied-LR degradation: a training profile, the strength of its effect and the plan seed."""

    profile: str
    strength: float
    seed: int

    def __post_init__(self) -> None:
        validate_degradation(self.profile, self.strength)


def _blend_to_identity(kernel: np.ndarray, strength: float) -> np.ndarray:  # kernel: [K,K]; returns [K,K]
    identity = np.zeros_like(kernel)
    identity[kernel.shape[0] // 2, kernel.shape[1] // 2] = 1.0
    return (1.0 - strength) * identity + strength * kernel


def scale_plan(plan: DegradationPlan, strength: float) -> DegradationPlan:
    """Scale a plan sampled on the LR grid toward the identity, keeping every op at its index.

    Blur kernels are blended toward the identity and noise is scaled here; JPEG keeps its sampled quality and is
    blended at apply time; resizes are marked ``skipped``.
    """
    scaled: list[PlannedOp] = []
    for op in plan.ops:
        params = {**op.params, "strength": strength}
        kernel = op.kernel
        if op.op == "blur":
            assert kernel is not None
            kernel = _blend_to_identity(kernel, strength)  # [K,K]
        elif op.op == "gaussian_noise":
            params["sigma"] = op.params["sigma"] * strength
        elif op.op == "poisson_noise":
            params["scale"] = op.params["scale"] * strength
        elif op.op == "resize":
            params["skipped"] = True
        elif op.op != "jpeg":
            raise ValueError(f"Cannot scale planned op {op.op!r}")
        scaled.append(PlannedOp(op.op, params, kernel, op.stage))
    return dataclasses.replace(plan, ops=scaled, codec=None)


def apply_scaled_plan(
    frames: torch.Tensor,  # [T,C,H,W] float in [0,1]
    plan: DegradationPlan,
    strength: float,
    jpeger: DiffJPEG,
    frame_offset: int = 0,
) -> torch.Tensor:  # returns [T,C,H,W] float in [0,1]
    """Run a scaled plan on CPU with the training ops: libjpeg and the Gaussian approximation of Poisson noise."""
    x = frames
    for index, op in enumerate(plan.ops):
        if op.params.get("skipped"):
            continue
        if op.op == "blur":
            x = ops.blur(x, op.kernel)  # [T,C,H,W]
        elif op.op in {"gaussian_noise", "poisson_noise"}:
            x = _apply_noise_per_frame(
                x,
                op,
                plan_seed=plan.seed,
                operation_index=index,
                frame_offset=frame_offset,
                poisson_mode="gaussian_approx",
            )  # [T,C,H,W]
        elif op.op == "jpeg":
            compressed = ops.jpeg(x, op.params["quality"], jpeger, backend="cv2")  # [T,C,H,W]
            x = compressed if strength == 1.0 else (x + strength * (compressed - x)).clamp_(0.0, 1.0)
        else:
            raise ValueError(f"Unknown planned op {op.op!r}")
    return x


def degrade_frames(
    frames: torch.Tensor,  # [T,C,H,W] float in [0,1]
    degradation: InferenceDegradation,
    chunk_frames: int = 8,
) -> torch.Tensor:  # returns [T,C,H,W] uint8
    """Degrade one LR clip or image (``T = 1``) on CPU, quantized to uint8 as training LR is."""
    if frames.dim() != 4 or frames.shape[1] != 3:
        raise ValueError(f"Expected [T,3,H,W] frames, got {tuple(frames.shape)}")
    frames = frames.detach().to(device="cpu", dtype=torch.float32)  # [T,C,H,W]
    if degradation.strength == 0.0:
        return ops.to_uint8(frames)  # [T,C,H,W]
    size = (int(frames.shape[2]), int(frames.shape[3]))
    profile = scalable_profile(degradation.profile)
    plan = scale_plan(plan_degradation(profile, size, seed=degradation.seed, target_size=size), degradation.strength)
    jpeger = DiffJPEG(differentiable=False)
    out = []
    with torch.no_grad():
        for start in range(0, frames.shape[0], chunk_frames):
            chunk = frames[start : start + chunk_frames]  # [t,C,H,W]
            out.append(ops.to_uint8(apply_scaled_plan(chunk, plan, degradation.strength, jpeger, frame_offset=start)))
    return torch.cat(out, dim=0)  # [T,C,H,W]
