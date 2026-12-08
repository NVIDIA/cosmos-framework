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

"""LiDAR codec validity math, the sole owner of the probability cut.

Data postprocessing re-exports these names; model normalization composes them.
"""

from __future__ import annotations

import torch

DEFAULT_VALIDITY_THRESHOLD = 0.5


def validate_validity_threshold(threshold: float) -> float:
    """Check that a validity probability cut lies strictly inside ``(0, 1)``.

    Zero would keep every ray and one would drop every ray, so both ends erase
    the prediction the cut is meant to read.
    """
    value = float(threshold)
    if not 0.0 < value < 1.0:
        raise ValueError(f"validity_threshold must lie in (0, 1), got {threshold}")
    return value


def validity_probability(mask_logits: torch.Tensor) -> torch.Tensor:
    """Convert mask logits to a per-ray keep probability."""
    return torch.sigmoid(mask_logits)


def validity_mask(
    probability: torch.Tensor,
    *,
    threshold: float = DEFAULT_VALIDITY_THRESHOLD,
) -> torch.Tensor:
    """Boolean keep-mask from a probability (or already-resolved ``{0, 1}``) channel."""
    return probability >= validate_validity_threshold(threshold)


def resolved_validity_channel(
    validity: torch.Tensor,
    *,
    should_mask: bool,
    threshold: float = DEFAULT_VALIDITY_THRESHOLD,
) -> torch.Tensor:
    """Channel 2 of a decoded clip, never raw logits.

    A dataloader clip carries a ``{0, 1}`` sensor mask in this slot, so a
    decoded clip resolves the cut here as well and every consumer reads the
    two the same way. Leaving logits here is what previously pushed the
    sigmoid out into the display path, where it drifted out of step with the
    cut applied to range and intensity.

    With ``should_mask=False`` there is no cut to resolve, so the probability
    passes through and a reader's own ``> 0.5`` reproduces the default.
    """
    if not should_mask:
        return validity
    return validity_mask(validity, threshold=threshold).to(dtype=validity.dtype)
