# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for cosmos3 tokenizer datasets module.

Key config parameters being tested:
- patch_size: [1, 16, 16]
- min_resolution: [64, 64]
- max_resolution: [512, 512]
- size_factor: 16
- temporal_padding_to: 1
- text_context_length: 64
- collate_key: ["text_inputs", "text_targets"]
- concat_key: ["feats", "coords"]
"""

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]
