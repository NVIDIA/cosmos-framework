# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
