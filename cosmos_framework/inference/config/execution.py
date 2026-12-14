# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Inference lifecycle selection; all sampler semantics belong to the pipeline."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class InferenceExecutionConfig:
    """Select sampling-only construction without duplicating model or sampler settings."""

    enable_inference_mode: bool = field(default=True, init=False)
