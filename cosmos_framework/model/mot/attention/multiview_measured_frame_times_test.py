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


"""Measured frame capture times (radar scans placed at their measurement time) in the Flex and maskless backends."""

import pytest
import torch

from cosmos_framework.configs.base.defaults.multiview_attention import CrossViewAttentionMaskConfig
from cosmos_framework.model.mot.attention import multiview_maskless_attention
from cosmos_framework.model.mot.attention.multiview_mask import (
    SensorMaskItem,
    _multiview_mask_mod,
    build_multiview_flex_metadata,
)

# Seconds from camera frame 0 of 18 real ARS 620 scans (manifest ``video_frame`` / 30 on a Hyperion 8.1 clip):
# the 20 Hz cycle sits up to half a camera frame off the k / 20 s grid the packer would otherwise use.
_MEASURED_SCAN_SECONDS = [
    0.07681, 0.12858, 0.17563, 0.22724, 0.27876, 0.32603, 0.37698, 0.42883, 0.47586,
    0.52681, 0.57833, 0.62583, 0.67708, 0.72850, 0.77631, 0.82723, 0.87928, 0.92618,
]  # fmt: skip


def _camera_radar_mask_items(scan_seconds: torch.Tensor | None) -> list[SensorMaskItem]:
    """One 8-latent camera clip (4/30 s apart) and one 18-scan radar clip on its own view axis."""
    camera_frames, scans = 8, len(_MEASURED_SCAN_SECONDS)
    return [
        SensorMaskItem(
            token_shape=(camera_frames, 1, 1),
            condition_mask=torch.zeros(camera_frames),  # [T]
            num_views=1,
            view_offset=0,
            is_control=False,
            seconds_per_frame=4 / 30,
            caption_access="camera",
        ),
        SensorMaskItem(
            token_shape=(scans, 1, 1),
            condition_mask=torch.zeros(scans),  # [T]
            num_views=1,
            view_offset=1,
            is_control=False,
            seconds_per_frame=1 / 20,
            caption_access="no_captions",
            frame_timestamps=scan_seconds,
        ),
    ]


def _cross_view_pairs(scan_seconds: torch.Tensor | None, window: tuple[float, float]) -> tuple[torch.Tensor, ...]:
    """Cross-view (query, key) pairs admitted by Flex and by the maskless plan for the same items."""
    items = _camera_radar_mask_items(scan_seconds)
    num_tokens = sum(item.latent_t for item in items)
    metadata = build_multiview_flex_metadata(
        gen_seq_len=num_tokens,
        full_q_offsets=torch.tensor([0, num_tokens], dtype=torch.int32),
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=window,
        sensor_mask_items=[items],
        caption_mask_items=None,
        device=torch.device("cpu"),
    )
    queries = torch.arange(num_tokens)  # [N]
    flex = _multiview_mask_mod(metadata)(torch.tensor(0), torch.tensor(0), queries[:, None], queries[None, :])  # [N,N]
    same_view = metadata.view_id[:num_tokens, None] == metadata.view_id[None, :num_tokens]  # [N,N]
    plan = multiview_maskless_attention.build_multiview_maskless_plan(
        [item.num_views for item in items],
        [item.token_shape for item in items],
        device=torch.device("cpu"),
        items_per_sample=[len(items)],
        view_axis=[0, 1],
        seconds_per_frame=[item.seconds_per_frame for item in items],
        frame_timestamps=[item.frame_timestamps for item in items],
        cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=window),
    )
    maskless = torch.zeros((num_tokens, num_tokens), dtype=torch.bool)  # [N,N]
    for partition in plan.cross_view_partitions:
        for qs, qe, ks, ke in zip(
            partition.query_offsets[:-1],
            partition.query_offsets[1:],
            partition.key_offsets[:-1],
            partition.key_offsets[1:],
            strict=True,
        ):
            query = partition.query_indices[qs:qe]  # [Nq]
            key = partition.key_indices[ks:ke]  # [Nk]
            maskless[query[:, None], key[None, :]] = True  # [N,N]
    return flex & ~same_view, maskless, metadata.timestamp[:num_tokens]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("window", [(-0.4, 0.0), (-0.2, 0.2)])
def test_measured_scan_times_set_the_cross_view_window_in_both_backends(window: tuple[float, float]) -> None:
    scan_seconds = torch.tensor(_MEASURED_SCAN_SECONDS)  # [T]

    flex, maskless, timestamps = _cross_view_pairs(scan_seconds, window)

    # The radar tokens are timed by their measured scan times, the camera's by its latent grid.
    torch.testing.assert_close(timestamps[8:], scan_seconds, rtol=0, atol=0)
    torch.testing.assert_close(timestamps[:8], torch.arange(8, dtype=torch.float32) * (4 / 30), rtol=0, atol=0)
    torch.testing.assert_close(maskless, flex, rtol=0, atol=0)
    # Radar query k reaches camera latent j exactly when the latent's capture time is inside the window.
    camera_times = torch.arange(8, dtype=torch.float32) * (4 / 30)  # [8]
    offsets = camera_times[None, :] - scan_seconds[:, None]  # [T,8], key minus query
    expected = (offsets >= window[0] - 1e-4) & (offsets <= window[1] + 1e-4)  # [T,8]
    torch.testing.assert_close(flex[8:, :8], expected, rtol=0, atol=0)
    # And the measured times change what is admitted relative to the k / 20 s grid.
    nominal_flex, _, _ = _cross_view_pairs(None, window)
    assert not torch.equal(nominal_flex, flex)


@pytest.mark.L0
@pytest.mark.CPU
def test_measured_frame_times_need_a_cross_view_window() -> None:
    items = _camera_radar_mask_items(torch.tensor(_MEASURED_SCAN_SECONDS))
    with pytest.raises(ValueError, match="only the windowed cross-view pass compares"):
        multiview_maskless_attention.build_multiview_maskless_plan(
            [item.num_views for item in items],
            [item.token_shape for item in items],
            device=torch.device("cpu"),
            items_per_sample=[len(items)],
            view_axis=[0, 1],
            seconds_per_frame=[item.seconds_per_frame for item in items],
            frame_timestamps=[item.frame_timestamps for item in items],
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_measured_frame_times_must_cover_the_item() -> None:
    with pytest.raises(ValueError, match="frame_timestamps must have shape"):
        _camera_radar_mask_items(torch.tensor(_MEASURED_SCAN_SECONDS[:-1]))


@pytest.mark.L0
@pytest.mark.CPU
def test_measured_frame_times_refuse_the_first_frame_rule() -> None:
    """A scan measured just before camera frame 0 would become the "first frame" the rule admits."""
    items = _camera_radar_mask_items(torch.tensor([-0.0067, *_MEASURED_SCAN_SECONDS[1:]]))
    with pytest.raises(ValueError, match="attends_first_frame"):
        multiview_maskless_attention.build_multiview_maskless_plan(
            [item.num_views for item in items],
            [item.token_shape for item in items],
            device=torch.device("cpu"),
            items_per_sample=[len(items)],
            view_axis=[0, 1],
            seconds_per_frame=[item.seconds_per_frame for item in items],
            frame_timestamps=[item.frame_timestamps for item in items],
            cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=(-0.4, 0.0), attends_first_frame=True),
        )
