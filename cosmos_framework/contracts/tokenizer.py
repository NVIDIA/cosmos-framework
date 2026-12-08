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

"""Tokenizer ports anchored to the existing visual, audio, and LiDAR codecs."""

from collections.abc import Sequence
from typing import Any, Protocol

import torch


class VideoTokenizerPort(Protocol):
    def reset_dtype(self) -> None: ...

    def encode(self, state: torch.Tensor) -> torch.Tensor: ...

    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...

    def get_latent_num_frames(self, num_pixel_frames: int) -> int: ...

    def get_pixel_num_frames(self, num_latent_frames: int, **kwargs: Any) -> int: ...

    def get_latent_temporal_positions(
        self,
        num_pixel_frames: int,
        resolution: str | None = None,
        num_latent_frames: int | None = None,
    ) -> torch.Tensor | None: ...

    @property
    def spatial_compression_factor(self) -> int: ...

    @property
    def temporal_compression_factor(self) -> int: ...

    @property
    def spatial_resolution(self) -> int: ...

    @property
    def pixel_chunk_duration(self) -> Any: ...

    @property
    def latent_chunk_duration(self) -> Any: ...

    @property
    def latent_ch(self) -> int: ...

    def compile_encode(
        self,
        warmup_resolutions: Sequence[str],
        output_dir: str,
        aspect_ratio: str | None = None,
        backend: str | None = None,
        mode: str | None = None,
        fullgraph: bool | None = None,
        dynamic: bool | None = None,
    ) -> None: ...

    @property
    def is_chunk_overlap(self) -> bool: ...

    @property
    def is_causal(self) -> bool: ...


class AudioTokenizerPort(Protocol):
    def reset_dtype(self) -> None: ...

    def encode(self, audio: torch.Tensor, force_pad: bool = False) -> torch.Tensor: ...

    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...

    def get_latent_num_samples(self, num_audio_samples: int) -> int: ...

    def get_audio_num_samples(self, num_latent_samples: int) -> int: ...

    @property
    def temporal_compression_factor(self) -> int: ...

    @property
    def sample_rate(self) -> int: ...

    @property
    def audio_channels(self) -> int: ...

    @property
    def latent_ch(self) -> int: ...

    @property
    def is_causal(self) -> bool: ...


class LidarTokenizerPort(Protocol):
    def encode(self, state: torch.Tensor) -> torch.Tensor: ...

    def decode(self, latent: torch.Tensor) -> torch.Tensor: ...

    def forward(self, video: torch.Tensor) -> dict[str, torch.Tensor]: ...


class VisualTokenizerModelPort(Protocol):
    def forward(self, batch: dict[str, Any]) -> dict[str, Any]: ...


# Source: tokenizers/taehv_super_to_wan2pt2_4x16x16.py:83 at AA.
DecoderCache = tuple[torch.Tensor, ...]


class LFQInputPort(Protocol):
    @property
    def shape(self) -> torch.Size: ...

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def device(self) -> torch.device: ...

    def view(self, *shape: int) -> torch.Tensor: ...
