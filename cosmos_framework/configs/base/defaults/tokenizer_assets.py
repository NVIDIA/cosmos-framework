# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
