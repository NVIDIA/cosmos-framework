# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import torch.nn as nn

from cosmos_framework.model.reasoner.qwen35_caption.model import Qwen35FP32Decay


def qwen35_fp32_decay_modules(model: nn.Module) -> list[Qwen35FP32Decay]:
    """Return FP32 units to shard before their parent decoder blocks."""
    return [module for module in model.modules() if isinstance(module, Qwen35FP32Decay)]
