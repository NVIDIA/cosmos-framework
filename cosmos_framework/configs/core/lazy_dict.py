# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from omegaconf import DictConfig


class LazyDict(DictConfig):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
