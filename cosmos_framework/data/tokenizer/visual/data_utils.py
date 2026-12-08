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

"""Data utilities for sparse tensor dataloaders.

Provides utilities for:
- RandomMix: Random sampling from multiple datasets
- Video decoding with TorchCodec
- Frame selection for video sampling
"""

import random
from collections.abc import Iterable, Iterator, Sequence
from enum import Enum
from typing import Any, TypeVar

import numpy as np
import torch
from webdataset.pytorch import IterableDataset

from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video

SampleT = TypeVar("SampleT")


class TestSampleMode(Enum):
    """Sampling mode for test/evaluation."""

    AUTO_STRIDE = "auto_stride"
    MIN_STRIDE = "min_stride"
    MAX_STRIDE = "max_stride"


def random_samples(
    sources: list[Iterator[SampleT]],
    probs: Sequence[float] | None = None,
    longest: bool = False,
) -> Iterator[SampleT]:
    """Yield samples randomly from multiple sources based on given probabilities.

    Args:
        sources: List of iterable sources to draw samples from.
        probs: List of probabilities for each source. Defaults to uniform.
        longest: If True, continue until all sources are exhausted.

    Yields:
        Sample randomly selected from one of the sources.
    """
    if probs is None:
        probs = [1] * len(sources)
    else:
        probs = list(probs)
    while len(sources) > 0:
        cum = (np.array(probs) / np.sum(probs)).cumsum()
        r = random.random()
        i = np.searchsorted(cum, r)
        try:
            yield next(sources[i])
        except StopIteration:
            if longest:
                del sources[i]
                del probs[i]
            else:
                break


class RandomMix(IterableDataset):
    """Iterate over multiple datasets by randomly selecting samples based on probabilities."""

    def __init__(
        self,
        datasets: list[Iterable[Any]],
        probs: Sequence[float] | None = None,
        longest: bool = False,
        batch_size: int | None = None,
    ) -> None:
        """Initialize the RandomMix iterator.

        Args:
            datasets: List of datasets to iterate over.
            probs: List of probabilities for each dataset. Defaults to uniform.
            longest: If True, continue until all datasets are exhausted.
            batch_size: Batch size (for compatibility with DataLoader).
        """
        self.datasets = datasets
        self.probs = probs
        self.longest = longest
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[Any]:
        """Return an iterator over the sources."""
        sources = [iter(d) for d in self.datasets]
        return random_samples(sources, self.probs, longest=self.longest)


def select_frame_indices(
    is_training: bool,
    num_frames_total: int,
    num_to_select: int,
    min_stride: int,
    max_stride: int = 0,
    random_frame: list | None = None,
    test_sample_mode: TestSampleMode = TestSampleMode.MAX_STRIDE,
) -> tuple[np.ndarray, int]:
    """Select frame indices for video sampling.

    Args:
        is_training: Whether in training mode
        num_frames_total: Total number of frames in video
        num_to_select: Number of frames to select
        min_stride: Minimum stride between frames
        max_stride: Maximum stride between frames
        random_frame: List of possible frame counts to randomly select from
        test_sample_mode: Sampling mode for testing

    Returns:
        Tuple of (selected indices array, stride value)
    """
    if random_frame is not None:
        eligible_frames = [frame for frame in random_frame if frame < num_frames_total]
        if eligible_frames:
            num_to_select = random.choice(eligible_frames)
        else:
            num_to_select = num_frames_total

    if max_stride <= 0:
        max_stride = int(num_frames_total // num_to_select)

    if is_training:
        max_stride = max(1, min(max_stride, int(num_frames_total // num_to_select)))
        stride = np.random.randint(1, max_stride + 1)
        stride = max(stride, min_stride)

        start_limit = max(num_frames_total - (num_to_select - 1) * stride, 1)
        start = np.random.randint(0, start_limit)
        indices = start + np.arange(num_to_select) * stride
    else:
        if test_sample_mode == TestSampleMode.AUTO_STRIDE:
            bounds = np.linspace(0, num_frames_total - 1, num_to_select + 1)
            indices = (bounds[1:] + bounds[:-1]) / 2.0
            indices = np.round(indices).astype(np.int32)
        else:
            stride = int(num_frames_total // num_to_select)

            if test_sample_mode == TestSampleMode.MIN_STRIDE:
                stride = max(1, min_stride)
            elif test_sample_mode == TestSampleMode.MAX_STRIDE:
                stride = max(1, max_stride)

            indices = np.arange(num_to_select) * stride

        stride = int(indices[1] - indices[0]) if num_to_select > 1 else 0

    indices = np.clip(indices, 0, num_frames_total - 1)
    return indices.astype(np.int32), stride


def get_valid_frame_mask(indices: np.ndarray) -> np.ndarray:
    """Create a mask for valid frames.

    Args:
        indices: Array of frame indices

    Returns:
        Boolean mask array of same shape as indices
    """
    return np.ones_like(indices, dtype=bool)


def decode_video_torchcodec(
    is_training: bool,
    data: bytes | np.ndarray,
    num_to_select: int,
    min_stride: int,
    max_stride: int = 0,
    random_stride: list | None = None,
    random_frame: list | None = None,
    test_sample_mode: TestSampleMode = TestSampleMode.MAX_STRIDE,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Decode video using TorchCodec.

    Args:
        is_training: Whether in training mode
        data: Video data as bytes or numpy array
        num_to_select: Number of frames to select
        min_stride: Minimum stride between frames
        max_stride: Maximum stride between frames
        random_stride: List of strides to randomly select from
        random_frame: List of frame counts to randomly select from
        test_sample_mode: Sampling mode for testing

    Returns:
        Tuple of (selected frames tensor, stride value, valid frame mask)
    """
    if isinstance(data, np.ndarray):
        data = data.tobytes()

    metadata = probe_video(data, num_threads=1)

    if random_stride is not None:
        assert min_stride == 0 and max_stride == 0
        sample_stride = random.choice(random_stride)
        min_stride = sample_stride
        max_stride = sample_stride

    indices, stride = select_frame_indices(
        is_training,
        metadata.num_frames,
        num_to_select,
        min_stride,
        max_stride,
        random_frame,
        TestSampleMode(test_sample_mode),
    )

    valid_frame_mask = get_valid_frame_mask(indices)
    frames_np, _ = decode_frames_nhwc_uint8(data, indices.tolist(), num_threads=1)  # [T,H,W,C]
    frames = torch.from_numpy(frames_np).float()  # [T,H,W,C]
    return frames, torch.tensor(stride, device="cpu"), valid_frame_mask
