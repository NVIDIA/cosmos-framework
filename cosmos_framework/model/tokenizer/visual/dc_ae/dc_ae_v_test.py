# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Original DC-AE configuration regression from the UniAE evaluation suite."""

import pytest

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


class TestTokenizerModelEvalAttributes:
    "Tests for TokenizerModel evaluation attributes."

    def test_dc_ae_v_supports_pad_3_variant(self) -> None:
        """The registered DC-AE pad-3 architecture key should build its config."""
        from cosmos_framework.model.tokenizer.visual.dc_ae.dc_ae_v import (
            dc_ae_v_f32t4_encoder_causal_decoder_chunk_causal_4,
        )

        model_name = (
            "dcae4x32x32_c128_t120_256p_fps_all_encoder_causal_decoder_chunk_causal_4_nogan_cosmos_pad_3_v0.23_lcr"
        )
        cfg = dc_ae_v_f32t4_encoder_causal_decoder_chunk_causal_4(model_name, pretrained_path=None)

        assert cfg.latent_channels == 128
        assert cfg.num_pad_frames == 3
        assert cfg.temporal_remainder == 1
        assert cfg.scaling_factor == pytest.approx(0.3627)
