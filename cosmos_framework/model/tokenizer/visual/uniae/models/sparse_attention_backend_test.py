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

"""Encoder/AutoencoderKLConfig attention-mode originals of ``tests/test_sparse_attention_backend.py``.

The first four functions of the source module live with the sparse attention owner in
``models/modules/sparse_attention_backend_test.py``.
"""

from __future__ import annotations

import pytest

from cosmos_framework.runtime.manifests.tokenizer_uniae import Encoder

pytestmark = [pytest.mark.L0]


def test_encoder_rejects_legacy_attention_overrides() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'attn_mode'"):
        Encoder(
            in_channels=8,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            attn_mode="windowed",
        )

    with pytest.raises(TypeError, match="unexpected keyword argument 'window_size'"):
        Encoder(
            in_channels=8,
            model_channels=8,
            num_blocks=1,
            num_heads=1,
            window_size=8,
        )
