# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# The original NVIDIA source is also available under Apache-2.0.

import pytest
import torch

from cosmos_framework.model.tokenizer.lidar.normalization import metric_lidar_to_network

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


