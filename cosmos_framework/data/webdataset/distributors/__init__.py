# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from cosmos_framework.data.webdataset.distributors.basic import ShardlistBasic
from cosmos_framework.data.webdataset.distributors.multi_aspect_ratio import ShardlistMultiAspectRatio
from cosmos_framework.data.webdataset.distributors.multi_aspect_ratio_v2 import (
    ShardlistMultiAspectRatioInfinite,
)
from cosmos_framework.data.webdataset.distributors.weighted_multi_aspect_ratio import (
    WeightedShardlistMultiAspectRatio,
)

distributors_list = {
    "basic": ShardlistBasic,
    "multi_aspect_ratio": ShardlistMultiAspectRatio,
    "multi_aspect_ratio_infinite": ShardlistMultiAspectRatioInfinite,
    "weighted_multi_aspect_ratio": WeightedShardlistMultiAspectRatio,
}
