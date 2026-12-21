# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from cosmos_framework.data.reasoner.processors.qwen3vl_processor import Qwen3VLProcessor


class Qwen3VLNemoChatProcessor(Qwen3VLProcessor):
    """Compatibility identity for Nemo Chat; loss masking lives in Qwen3VLProcessor."""
