# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""LiDAR V1 scratch ablation: 5-100 m range and 1800 semantic azimuth bins."""

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.base.experiment.tokenizer.lidar._lidar_range_bin import (
    build_lidar_range_bin_config,
)


def make_config() -> Config:
    return build_lidar_range_bin_config(
        semantic_width=1800,
        model_width=1808,
        max_range=100.0,
        job_name="lidar_v1_r105_b1800",
        window_width=23,
    )
