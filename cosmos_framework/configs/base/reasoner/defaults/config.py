# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Any, List

import attrs

from cosmos_framework.callbacks.offline_kd_metrics import add_offline_kd_callback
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

    def __attrs_post_init__(self) -> None:
        # Saved YAML materializes ${executor.config}. Rebind it after overrides so fused CE uses the executor's policy.
        if self.executor is not None and self.model is not None and "executor_config" in self.model:
            self.model.executor_config = self.executor.config

    def validate(self) -> None:
        super().validate()
        add_offline_kd_callback(self)  # policy.offline_kd: KD recipe check and Megatron's KD report


def make_config() -> Config:
    """The YAML loader registers recipes through the module that defines Config."""
    from cosmos_framework.configs.base.reasoner.config import make_config as make_reasoner_config

    return make_reasoner_config()
