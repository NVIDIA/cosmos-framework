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

"""LR-to-HR (super-resolution) output-boundary adaptation.

Ported from the legacy ``packages/cosmos3/cosmos3/inference.py`` (a51298a600c).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from cosmos_framework.data.generator.conditioning.high_resolution_adapter import (
    ResolutionAdapterPlan,
    fit_super_resolution_content_size,
    scale_super_resolution_content_size,
)
from cosmos_framework.inference.preprocessing import super_resolution

if TYPE_CHECKING:
    from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs


def apply_resolution_adapter_output(
    vision_cthw: torch.Tensor,  # [C,T,H_model,W_model]
    plan: ResolutionAdapterPlan | None,
) -> torch.Tensor:  # [C,T,H_requested,W_requested]
    """Validate and apply one planned SR output-boundary conversion."""
    # legacy: packages/cosmos3/cosmos3/inference.py:_apply_resolution_adapter_output
    if plan is None:
        return vision_cthw
    actual_model_output_size = (int(vision_cthw.shape[-1]), int(vision_cthw.shape[-2]))
    if actual_model_output_size != plan.model_output_size:
        raise ValueError(
            f"Resolution adapter expected model output {plan.model_output_size}, got {actual_model_output_size}."
        )
    # The HR canvas keeps the LR bucket's bottom/right padding; keep only the generated content.
    content_width, content_height = plan.model_output_content_size
    vision_cthw = vision_cthw[..., :content_height, :content_width]  # [C,T,H_content,W_content]
    if plan.output_operation.method != "none":
        requested_width, requested_height = plan.requested_output_size
        vision_cthw = super_resolution.adapt_super_resolution_pixels(
            vision_cthw,
            target_width=requested_width,
            target_height=requested_height,
        )  # [C,T,H_requested,W_requested]
    final_size = (int(vision_cthw.shape[-1]), int(vision_cthw.shape[-2]))
    if final_size != plan.requested_output_size:
        raise ValueError(f"Resolution adapter expected final output {plan.requested_output_size}, got {final_size}.")
    return vision_cthw


def crop_super_resolution_output_to_content(
    vision_cthw: torch.Tensor,  # [C,T,H_model,W_model]
    sample_args: OmniSampleArgs,
) -> torch.Tensor:  # [C,T,H_content,W_content]
    """Crop HR generated from a bottom/right-padded supplied LR back to the LR content region."""
    # legacy: packages/cosmos3/cosmos3/inference.py:_crop_super_resolution_output_to_content
    lr_vision_path = getattr(sample_args, "lr_vision_path", None)
    lr_bucket_size = sample_args.lr_vision_size
    if lr_vision_path is None or lr_bucket_size is None or sample_args.resolution_adapter_plan is not None:
        return vision_cthw
    lr_content_width, lr_content_height = fit_super_resolution_content_size(
        super_resolution.probe_super_resolution_source_size(Path(lr_vision_path)), lr_bucket_size
    )
    content_width, content_height = scale_super_resolution_content_size(
        (lr_content_width, lr_content_height), lr_bucket_size, sample_args.vision_size
    )
    return vision_cthw[..., :content_height, :content_width]  # [C,T,H_content,W_content]


def adapt_super_resolution_output(
    vision_cthw: torch.Tensor,  # [C,T,H_model,W_model]
    sample_args: OmniSampleArgs,
) -> torch.Tensor:  # [C,T,H_out,W_out]
    """Apply the planned adapter conversion, then the supplied-LR content crop, in the legacy order."""
    vision_cthw = apply_resolution_adapter_output(
        vision_cthw,
        sample_args.resolution_adapter_plan,
    )  # [C,T,H_requested,W_requested]
    return crop_super_resolution_output_to_content(vision_cthw, sample_args)  # [C,T,H_content,W_content]
