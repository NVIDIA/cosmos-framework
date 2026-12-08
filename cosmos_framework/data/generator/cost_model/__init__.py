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

"""Per-sample training cost model for Cosmos3 VFM.

``spec`` is deliberately dependency-free (stdlib only) so the token arithmetic
can be exercised without a CUDA/torch environment. ``estimator`` adds the FLOP
and price layers on top and therefore pulls in ``cosmos_framework.runtime.profiling.flops``.
"""

from cosmos_framework.data.generator.cost_model.spec import (
    PATCH_SPATIAL,
    SPATIAL_COMPRESSION,
    TEMPORAL_COMPRESSION,
    SampleSpec,
    latent_frames,
    resolve_pixel_shape,
    vision_tokens,
)

__all__ = [
    "PATCH_SPATIAL",
    "SPATIAL_COMPRESSION",
    "TEMPORAL_COMPRESSION",
    "SampleSpec",
    "latent_frames",
    "resolve_pixel_shape",
    "vision_tokens",
]
