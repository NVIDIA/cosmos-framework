# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from omegaconf import OmegaConf

from cosmos_framework.configs.core.instantiate import instantiate
from cosmos_framework.configs.core.lazy_call import LazyCall
from cosmos_framework.configs.core.lazy_dict import LazyDict
from cosmos_framework.configs.core.omegaconf_patch import to_object

OmegaConf.to_object = to_object

PLACEHOLDER = None

__all__ = ["LazyCall", "LazyDict", "PLACEHOLDER", "instantiate"]
