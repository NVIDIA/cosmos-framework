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

"""Interactive AR benchmark timers: legacy's unit tests (inference_test.py:70-90, 598-660, 751-785) and the route's observer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cosmos_framework.generation.autoregressive.chunk_ranges import _iter_ar_chunk_ranges
from cosmos_framework.inference.pipelines.interactive import benchmark_timers as bt

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_decoded_rgb_metrics_need_a_benchmark_and_decoded_outputs() -> None:
    assert bt.should_measure_interactive_decoded_rgb(benchmark_requested=True, should_decode_outputs=True)
    assert not bt.should_measure_interactive_decoded_rgb(benchmark_requested=True, should_decode_outputs=False)
    assert not bt.should_measure_interactive_decoded_rgb(benchmark_requested=False, should_decode_outputs=True)


@pytest.mark.parametrize(
    ("prefix_frame_count", "latent_frame_count", "chunk_size", "expected"),
    [
        (1, 14, 4, 5),
        (3, 14, 4, 5),
        (4, 14, 4, 5),
        (5, 14, 4, 9),
        (0, 13, 4, 1),
        (1, 5, 4, 5),
        (1, 4, 4, 4),
        (1, 1, 4, None),
    ],
)
def test_interactive_ar_first_generation_end(
    prefix_frame_count: int, latent_frame_count: int, chunk_size: int, expected: int | None
) -> None:
    assert (
        bt.interactive_ar_first_generation_end(
            prefix_frame_count=prefix_frame_count, latent_frame_count=latent_frame_count, chunk_size=chunk_size
        )
        == expected
    )


def test_interactive_ar_first_generation_end_matches_causal_iterator_partition() -> None:
    latent_frame_count = 14
    chunk_size = 4
    for prefix_frame_count in range(latent_frame_count + 1):
        first_range = next(iter(_iter_ar_chunk_ranges(prefix_frame_count, latent_frame_count, chunk_size)), None)
        expected = None if first_range is None else first_range[1]
        assert (
            bt.interactive_ar_first_generation_end(
                prefix_frame_count=prefix_frame_count, latent_frame_count=latent_frame_count, chunk_size=chunk_size
            )
            == expected
        )


@pytest.mark.parametrize(
    ("yielded_frame_count", "first_generation_end", "expected"),
    [
        (14, 5, (3, 36)),
        (13, 1, (3, 48)),
        (6, 5, (1, 4)),
        (5, 5, (0, 0)),
    ],
)
def test_interactive_ar_steady_state_counts_use_actual_iterator_output(
    yielded_frame_count: int, first_generation_end: int, expected: tuple[int, int]
) -> None:
    assert (
        bt.interactive_ar_steady_state_counts(
            yielded_frame_count=yielded_frame_count,
            first_generation_end=first_generation_end,
            chunk_size=4,
            rgb_frames_per_latent_frame=4,
        )
        == expected
    )


def _clock(
    records: list[tuple[str, float]], barriers: list[int], *, should_decode_outputs: bool = True
) -> bt.InteractiveARClock:
    return bt.InteractiveARClock(
        start_s=0.0,
        record=lambda name, value: records.append((name, value)),
        synchronize=lambda: barriers.append(len(records)),
        should_decode_outputs=should_decode_outputs,
    )


def _request(*, prefix: int, latent_frames: int, tcf: int = 4) -> SimpleNamespace:
    return SimpleNamespace(prefix_frame_count=prefix, latent_frames=latent_frames, temporal_compression_factor=tcf)


def test_the_observer_takes_ttfg_after_the_consumer_decoded_the_first_generated_chunk_and_steady_state_at_the_end() -> (
    None
):
    records: list[tuple[str, float]] = []
    barriers: list[int] = []
    benchmark = _clock(records, barriers).for_request(_request(prefix=1, latent_frames=14), chunk_size=4)
    assert benchmark is not None and benchmark.first_generation_end == 5
    decoded: list[int] = []
    for frame in benchmark.observe(iter(range(1, 15))):  # the writer: decode each yielded frame, then ask for the next
        decoded.append(frame)
        # TTFG is recorded only once control returns after decoding frame 5, never before
        assert [name for name, _ in records] == ([] if frame <= 5 else [bt.INTERACTIVE_TTFG_TIMER])
    benchmark.finish()
    assert decoded == list(range(1, 15))
    assert [name for name, _ in records] == [
        bt.INTERACTIVE_TTFG_TIMER,
        bt.INTERACTIVE_AR_STEADY_STATE_WINDOW_TIMER,
        bt.INTERACTIVE_AR_STEADY_STATE_CHUNK_COUNT,
        bt.INTERACTIVE_AR_STEADY_STATE_FRAME_COUNT,
    ]
    assert records[2][1] == 3.0 and records[3][1] == 36.0  # (14 - 5) latents -> 3 chunks of 4, 36 RGB frames
    assert barriers == [0, 1]  # one barrier before TTFG, one before the steady-state window; none per chunk


def test_the_first_generation_boundary_follows_a_latent_frame_count_the_caller_supplies() -> None:
    """legacy inference.py:4407 counts the request's num_frames; a camera-trajectory sample's loop may run other frames."""
    clock = _clock([], [])
    request = _request(prefix=1, latent_frames=14)
    bound = [clock.for_request(request, chunk_size=4, latent_frame_count=count) for count in (None, 14, 3, 1)]
    assert all(benchmark is not None for benchmark in bound)
    assert [benchmark.first_generation_end for benchmark in bound if benchmark is not None] == [5, 5, 3, None]


def test_the_observer_reports_a_driver_that_stopped_before_the_first_generated_chunk() -> None:
    records: list[tuple[str, float]] = []
    benchmark = _clock(records, []).for_request(_request(prefix=1, latent_frames=14), chunk_size=4)
    assert benchmark is not None
    for _ in benchmark.observe(iter(range(1, 4))):
        pass
    with pytest.raises(RuntimeError, match="expected yielded frame 5, got 3"):
        benchmark.finish()
    assert records == []


def test_a_prefix_only_request_records_nothing_and_an_undecoded_run_is_not_measured() -> None:
    records: list[tuple[str, float]] = []
    clock = _clock(records, [])
    prefix_only = clock.for_request(_request(prefix=1, latent_frames=1), chunk_size=4)
    assert prefix_only is not None and prefix_only.first_generation_end is None
    for _ in prefix_only.observe(iter([1])):
        pass
    prefix_only.finish()
    assert records == []
    assert (
        _clock(records, [], should_decode_outputs=False).for_request(_request(prefix=1, latent_frames=14), chunk_size=4)
        is None
    )
