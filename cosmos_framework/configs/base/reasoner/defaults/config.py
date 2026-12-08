# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Any, List

import attrs

from cosmos_framework.configs.base.config import TrainingConfig
from cosmos_framework.configs.base.defaults.reasoner_data import DataSetting
from cosmos_framework.configs.base.defaults.reasoner_policy import PolicyConfig


@attrs.define(slots=False)
class Config(TrainingConfig):
    policy: PolicyConfig = PolicyConfig()
    data_setting: DataSetting = DataSetting()
    defaults: List[Any] = attrs.field(
        factory=lambda: [
            "_self_",
            {"model": "vlm_fsdp"},
            {"sound_und_config": None},
            {"vlm_policy": None},
            {"data_train": None},
            {"data_val": None},
            {"optimizer": "fusedadamw"},
            {"scheduler": "lambdacosine"},
            {"checkpoint": "s3"},
            {"ckpt_type": "dcp"},
            {"callbacks": ["basic_vlm"]},
            {"experiment": None},
        ]
    )
