# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
