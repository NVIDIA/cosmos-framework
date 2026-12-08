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

"""LiDAR V1: 5-100 m, 1800 bins, and symmetric spatial compression."""

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.base.experiment.tokenizer.lidar._lidar_range_bin import (
    build_lidar_range_bin_config,
)


def make_config() -> Config:
    return build_lidar_range_bin_config(
        semantic_width=1800,
        model_width=1800,
        max_range=100.0,
        job_name="lidar_v1_r105_b1800_symmetric",
        window_width=45,
        patch_size=(2, 2),
    )
