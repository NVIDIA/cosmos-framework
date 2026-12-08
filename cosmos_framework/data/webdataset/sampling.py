# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Sample boundaries shared by conversation exporters and training readers."""

from enum import Enum


class SamplingGranularity(str, Enum):
    """How conversations are grouped into WebDataset samples."""

    MEDIA = "media"
    CONVERSATION = "conversation"
