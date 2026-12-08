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

"""Non-owning DC-AE 4x32x32 codec views over a runtime-constructed ``self.model``."""

import torch

DEFAULT_MODEL_NAME = (
    "dcae4x32x32_c128_t120_256p_fps_all_encoder_causal_decoder_chunk_causal_4_nogan_cosmos_pad_3_v0.23_lcr"
)


class DCAE4x32x32Adapter:
    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype

    def reset_dtype(self) -> None:
        pass

    def _encode_state(self, state: torch.Tensor) -> torch.Tensor:
        in_dtype = state.dtype
        tcf = self._temporal_compression_factor
        # Add padding to the sequence length to make it divisible by
        # the temporal compression factor after num_pad_frames padding.
        seq_len = state.shape[2] + self.model.cfg.num_pad_frames
        if seq_len % tcf != 0:
            raise ValueError(f"Sequence length {seq_len} is not divisible by temporal compression factor {tcf}")
        return self.model.encode(state.to(torch.bfloat16)).to(in_dtype)

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        in_dtype = latent.dtype
        return self.model.decode(latent.to(torch.bfloat16)).to(in_dtype)

    def get_latent_num_frames(self, num_pixel_frames: int) -> int:
        return (num_pixel_frames + self.model.cfg.num_pad_frames) // self._temporal_compression_factor

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs: object) -> int:
        return num_latent_frames * self._temporal_compression_factor - self.model.cfg.num_pad_frames

    @property
    def spatial_compression_factor(self) -> int:
        return self._spatial_compression_factor

    @property
    def temporal_compression_factor(self) -> int:
        return self._temporal_compression_factor

    @property
    def pixel_chunk_duration(self) -> int:
        return self.chunk_duration

    @property
    def latent_chunk_duration(self) -> int:
        return self.get_latent_num_frames(self.chunk_duration)

    @property
    def latent_ch(self) -> int:
        return self.model.cfg.latent_channels

    @property
    def spatial_resolution(self) -> int:
        return 512

    @property
    def name(self) -> str:
        return "dc_ae_4x32x32_tokenizer"
