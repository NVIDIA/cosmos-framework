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

"""Interactive AR benchmark timers (``--benchmark`` on a single-view autoregressive sample).

Legacy ``packages/cosmos3/cosmos3/inference.py:171-174`` named four timer results and ``:4485-4595`` recorded them
around the AR consume loop: time to the first decoded generated chunk (TTFG) and the steady-state window with its
chunk / RGB-frame counts; ``cosmos-benchmarks/models/interactive/eval_model.py`` reads the four keys from
``get_timer_results()["all"]``. The route's writer drains the driver (``ar_outputs.ARDecoder.consume``) and decodes
each yielded latent frame before asking for the next one, so :meth:`InteractiveARBenchmark.observe` wraps the
driver's frames and takes legacy's boundaries when control returns after the consumer decoded a frame:

- TTFG after the frame that ends the first generated logical chunk (``_interactive_ar_first_generation_end``), with
  the device barrier legacy placed there (``_synchronize_interactive_timing_devices``);
- the steady-state window from that boundary to the exhausted driver, with legacy's counts
  (``_interactive_ar_steady_state_counts``); one barrier at the end, none per chunk.

Legacy derived the conditioned prefix count from the finalized batch's sequence plan
(``_interactive_ar_prefix_frame_count``); the route's admission already derives the same latent prefix count the
driver partitions with (``ARRequest.prefix_frame_count``), so the clock reads it from the request. Timing only;
nothing here touches the generated tensors (retirement inventory row 17).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

INTERACTIVE_AR_STEADY_STATE_WINDOW_TIMER = "interactive_ar.steady_state_window"
INTERACTIVE_AR_STEADY_STATE_CHUNK_COUNT = "interactive_ar.steady_state_chunk_count"
INTERACTIVE_AR_STEADY_STATE_FRAME_COUNT = "interactive_ar.steady_state_frame_count"
INTERACTIVE_TTFG_TIMER = "interactive_ar.time_to_first_generation"


def interactive_ar_first_generation_end(
    *,
    prefix_frame_count: int,
    latent_frame_count: int,
    chunk_size: int,
) -> int | None:
    """Return the yielded-frame boundary for the first generated logical chunk (legacy ``_interactive_ar_first_generation_end``)."""
    generated_latent_count = max(latent_frame_count - prefix_frame_count, 0)
    if generated_latent_count == 0:
        return None

    # Match the causal iterator's absolute [1, C, C, ...] partition. Frame 0
    # is a singleton; a multi-frame I2V prefix may end inside a C-frame
    # partition, so its first generated chunk is only that partition's tail.
    if prefix_frame_count == 0:
        first_chunk_end = 1
    else:
        first_chunk_end = 1 + ((prefix_frame_count - 1) // chunk_size + 1) * chunk_size
    return min(first_chunk_end, latent_frame_count)


def interactive_ar_steady_state_counts(
    *,
    yielded_frame_count: int,
    first_generation_end: int,
    chunk_size: int,
    rgb_frames_per_latent_frame: int,
) -> tuple[int, int]:
    """Return chunk/RGB counts from the iterator's actual post-first output (legacy ``_interactive_ar_steady_state_counts``)."""
    steady_state_latent_count = yielded_frame_count - first_generation_end
    if steady_state_latent_count < 0:
        raise ValueError(
            f"Iterator yielded {yielded_frame_count} latent frames before first-generation boundary "
            f"{first_generation_end}"
        )
    steady_state_chunk_count = (steady_state_latent_count + chunk_size - 1) // chunk_size
    steady_state_frame_count = steady_state_latent_count * rgb_frames_per_latent_frame
    return steady_state_chunk_count, steady_state_frame_count


def should_measure_interactive_decoded_rgb(*, benchmark_requested: bool, should_decode_outputs: bool) -> bool:
    """Enable decoded-RGB timing only when decoding occurs inside the measured iterator (legacy ``_should_measure_interactive_decoded_rgb``)."""
    return benchmark_requested and should_decode_outputs


@dataclass
class InteractiveARBenchmark:
    """The timers of one measured autoregressive sample; see the module docstring for the boundaries."""

    start_s: float
    first_generation_end: int | None
    chunk_size: int
    rgb_frames_per_latent_frame: int
    record: Callable[[str, float], None]
    synchronize: Callable[[], None]
    yielded_frame_count: int = 0
    steady_state_start_s: float | None = field(default=None, init=False)

    def observe(self, frames: Iterable[Any]) -> Iterator[Any]:
        """Yield the driver's frames; after the consumer decoded the first generated chunk's last frame, take the TTFG boundary."""
        for payload in frames:
            self.yielded_frame_count += 1
            yield payload
            if self.yielded_frame_count == self.first_generation_end:
                # Establish one clean boundary after the first decoded generated chunk.
                # Prefix frames remain decoded so benchmarking never changes outputs or
                # the amount of work queued on the optional decode GPU.
                self.synchronize()
                self.record(INTERACTIVE_TTFG_TIMER, time.perf_counter() - self.start_s)
                self.steady_state_start_s = time.perf_counter()

    def finish(self) -> None:
        """After the driver is exhausted: legacy's steady-state window and counts (``inference.py:4566-4595``)."""
        if self.first_generation_end is not None:
            if self.steady_state_start_s is None:
                raise RuntimeError(
                    "Interactive benchmark did not reach the first generated chunk boundary: "
                    f"expected yielded frame {self.first_generation_end}, got {self.yielded_frame_count}"
                )
            steady_state_chunk_count, steady_state_frame_count = interactive_ar_steady_state_counts(
                yielded_frame_count=self.yielded_frame_count,
                first_generation_end=self.first_generation_end,
                chunk_size=self.chunk_size,
                rgb_frames_per_latent_frame=self.rgb_frames_per_latent_frame,
            )
        else:
            steady_state_chunk_count = 0
            steady_state_frame_count = 0

        if steady_state_chunk_count > 0:
            # This is the only steady-state barrier. Waiting after the
            # iterator is exhausted includes every remaining generated
            # chunk (including a partial tail) while preserving normal
            # inference/decode overlap throughout the measured window.
            if self.steady_state_start_s is None:
                raise RuntimeError("Interactive benchmark has steady-state output without a start boundary")
            self.synchronize()
            self.record(INTERACTIVE_AR_STEADY_STATE_WINDOW_TIMER, time.perf_counter() - self.steady_state_start_s)
            self.record(INTERACTIVE_AR_STEADY_STATE_CHUNK_COUNT, float(steady_state_chunk_count))
            self.record(INTERACTIVE_AR_STEADY_STATE_FRAME_COUNT, float(steady_state_frame_count))


@dataclass(frozen=True)
class InteractiveARClock:
    """The inferencer's side of the benchmark: the clock started at the batch's start (legacy ``inference.py:4270-4273``),
    the timer recorder and the device barrier; :meth:`for_request` binds it to the admitted request."""

    start_s: float
    record: Callable[[str, float], None]
    synchronize: Callable[[], None]
    should_decode_outputs: bool

    def for_request(
        self, request: Any, *, chunk_size: int, latent_frame_count: int | None = None
    ) -> InteractiveARBenchmark | None:
        if not should_measure_interactive_decoded_rgb(
            benchmark_requested=True,
            should_decode_outputs=self.should_decode_outputs,
        ):
            return None
        return InteractiveARBenchmark(
            start_s=self.start_s,
            first_generation_end=interactive_ar_first_generation_end(
                prefix_frame_count=int(request.prefix_frame_count),
                latent_frame_count=int(request.latent_frames if latent_frame_count is None else latent_frame_count),
                chunk_size=chunk_size,
            ),
            chunk_size=chunk_size,
            rgb_frames_per_latent_frame=int(request.temporal_compression_factor),
            record=self.record,
            synchronize=self.synchronize,
        )
