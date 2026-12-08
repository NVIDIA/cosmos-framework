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

"""Published LiDAR tokenizer asset locations."""

# =============================================================================
# Published asset locations
# =============================================================================

DEFAULT_S3_ROOT = "s3://bucket/lidar"

# 16x range-only tokenizer
DEFAULT_CHECKPOINT = f"{DEFAULT_S3_ROOT}/tokenizer/checkpoints/ckpt.pt"
DEFAULT_LATENT_STATS = f"{DEFAULT_S3_ROOT}/tokenizer/latent_stats.pt"

# Published V1.1 trained with 5--100 m range, 1800 azimuth bins and symmetric
# 8x8 spatial compression, finetuned jointly on LiDAR and HD map.
# Its training checkpoint embeds latent statistics.
R105_B1800_SYMMETRIC_CHECKPOINT = f"{DEFAULT_S3_ROOT}/tokenizer/v1p1/checkpoints/iter_000050000.pt"
