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

from contextlib import nullcontext

import torch

from cosmos_framework.checkpoint.tokenizer import load_wan2pt1_checkpoint
from cosmos_framework.model.tokenizer.visual.wan_vae.adapters import Wan2pt1Codec, Wan2pt1VAEAdapter
from cosmos_framework.model.tokenizer.visual.wan_vae.wan2pt1 import WanVAE_
from cosmos_framework.parallelism.context import get_rank, sync_model_states
from cosmos_framework.runtime.manifests.tokenizer_interfaces import VideoTokenizerInterface


def _video_vae(
    pretrained_path=None,
    z_dim=None,
    device="cpu",
    object_store_credential_path_pretrained: str = "",
    temporal_window: int = 4,
):
    """
    Autoencoder3d adapted from Stable Diffusion 1.x, 2.x and XL.
    """
    # params
    cfg = dict(
        dim=96,
        z_dim=z_dim,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=2,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
        temporal_window=temporal_window,
    )

    # init model
    with torch.device("meta"):
        model = WanVAE_(**cfg)

    if pretrained_path is None:
        model.to_empty(device=device)
    else:
        if get_rank() == 0:
            load_wan2pt1_checkpoint(model, pretrained_path, object_store_credential_path_pretrained, device)
        else:
            model.to_empty(device=device)
    sync_model_states(model)

    return (
        model,
        torch.zeros(1, 1, 1, 1, 1, device=device),  # img_mean: [1,1,1,1,1]
        torch.ones(1, 1, 1, 1, 1, device=device),  # img_std:  [1,1,1,1,1]
        torch.zeros(1, 1, 50, 1, 1, device=device),  # video_mean: [1,1,50,1,1]
        torch.ones(1, 1, 50, 1, 1, device=device),  # video_std:  [1,1,50,1,1]
    )


class WanVAE(Wan2pt1Codec):
    def __init__(
        self,
        z_dim=16,
        vae_pth="",
        object_store_credential_path_pretrained: str = "",
        dtype=torch.bfloat16,
        device="cuda",
        is_amp=True,
        temporal_window: int = 4,
        use_channels_last_memory_format: bool = False,
    ):
        self.dtype = dtype
        self.device = device
        self.temporal_window = temporal_window

        mean = [
            -0.7571,
            -0.7089,
            -0.9113,
            0.1075,
            -0.1745,
            0.9653,
            -0.1517,
            1.5508,
            0.4134,
            -0.0715,
            0.5517,
            -0.3632,
            -0.1922,
            -0.9497,
            0.2503,
            -0.2921,
        ]
        std = [
            2.8184,
            1.4541,
            2.3275,
            2.6558,
            1.2196,
            1.7708,
            2.6052,
            2.0743,
            3.2687,
            2.1526,
            2.8652,
            1.5579,
            1.6382,
            1.1253,
            2.8251,
            1.9160,
        ]
        self.mean = torch.tensor(mean, dtype=dtype, device=device)  # [z_dim]
        self.std = torch.tensor(std, dtype=dtype, device=device)  # [z_dim]
        self.scale = [self.mean, 1.0 / self.std]

        # init model
        self.model, self.img_mean, self.img_std, self.video_mean, self.video_std = _video_vae(
            pretrained_path=vae_pth,
            z_dim=z_dim,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            device=device,
            temporal_window=temporal_window,
        )
        self.model = self.model.eval().requires_grad_(False)
        self.is_amp = is_amp
        if not is_amp:
            self.model = self.model.to(dtype=dtype)
            self.context = nullcontext()
        else:
            self.context = torch.amp.autocast("cuda", dtype=dtype)

        if use_channels_last_memory_format:
            for _, module in self.model.encoder.named_modules():
                if hasattr(module, "weight"):
                    shape = module.weight.shape
                    if len(shape) == 4:
                        module.to(memory_format=torch.channels_last)
                    elif len(shape) == 5:
                        module.to(memory_format=torch.channels_last_3d)


class Wan2pt1VAEInterface(Wan2pt1VAEAdapter, VideoTokenizerInterface):
    def __init__(
        self,
        bucket_name: str = "",
        object_store_credential_path_pretrained: str = "",
        vae_path: str = "",
        chunk_duration: int = 81,
        temporal_window: int = 4,
        keep_decoder_cache: bool = False,
        keep_encoder_cache: bool = False,
        use_channels_last_memory_format: bool = False,
        spatial_compression_factor: int = 8,
        temporal_compression_factor: int = 4,
        causal: bool = True,
    ):
        self._causal = causal
        assert self._causal, "Wan2pt1VAEInterface is a causal tokenizer; causal must be True."
        vae_path_full = f"s3://{bucket_name}/{vae_path}"
        self.keep_decoder_cache = keep_decoder_cache
        self.keep_encoder_cache = keep_encoder_cache
        self.model = WanVAE(
            dtype=torch.bfloat16,
            is_amp=False,
            vae_pth=vae_path_full,
            object_store_credential_path_pretrained=object_store_credential_path_pretrained,
            temporal_window=temporal_window,
            use_channels_last_memory_format=use_channels_last_memory_format,
        )
        self.chunk_duration = chunk_duration
