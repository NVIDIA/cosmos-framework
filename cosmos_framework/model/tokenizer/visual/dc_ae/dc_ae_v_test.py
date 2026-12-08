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
