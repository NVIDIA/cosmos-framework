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

"""The autoregressive chunk partition shared by training and inference (T4 block 1, Liang G12 2026-10-29).

The original ``_iter_ar_chunk_ranges`` of ``projects/cosmos3/cosmos3/models/omni_mot_causal_model.py`` (T f29a23915ed, CM:328-347) lived on
the Self-Forcing side of the shadow tree (``trainer/pipelines/interactive/ar_layout.py``). The inference AR driver
(``inference/pipelines/interactive/ar_video.py``) walks the same partition, and the inference layer imports no trainer module, so the pure
body moves here and both sides import it from this module. Body and name verbatim (the legacy private spelling stays: the
Self-Forcing rollout bodies that call it are pinned to T, and one spelling means no alias).
"""


def _iter_ar_chunk_ranges(start_frame: int, num_frames: int, chunk_size: int):
    """Yield ``[chunk_start, chunk_end)`` ranges over ``[start_frame, num_frames)``.

    Ranges align to the chunkwise teacher-forcing partition ``[1, C, C, ...]``
    (``C = chunk_size``): latent frame 0 is always its own singleton chunk
    (matching the training first-frame pin so I2V conditioning stays a clean
    singleton), then ``C``-frame chunks ``[1, 1+C), [1+C, 1+2C), ...``. Ranges
    are clipped to ``num_frames``; if ``start_frame`` lands mid-partition (e.g. a
    multi-frame I2V prefix), the first emitted chunk is the partial tail of that
    partition chunk. ``chunk_size == 1`` yields one frame per range (framewise).
    """
    f = start_frame
    while f < num_frames:
        if f == 0:
            chunk_end = 1
        else:
            chunk_end = 1 + ((f - 1) // chunk_size + 1) * chunk_size
        chunk_end = min(chunk_end, num_frames)
        yield f, chunk_end
        f = chunk_end
