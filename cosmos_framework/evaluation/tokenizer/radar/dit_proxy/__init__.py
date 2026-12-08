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

"""DiT-ability smoke test for radar tokenizer candidates.

A small rectified-flow DiT trained on cached, per-channel-normalised radar tokenizer latents
(one scan = one latent frame, 2x2 spatial patches, clean-prefix next-scan generation), mirroring
how the Cosmos3 radar DiT consumes ``RadarTokenizerInterface`` latents. The package works on latents
of any ``(C, H, W)`` and on decoded native 6-channel clips; it never imports a tokenizer network, so it
is independent of the tokenizer branch that produced the latents.

It is a screen, not a gate: it has not been shown to rank tokenizers the way the real DiT does, so
tokenizer and DiT decisions are made on the real-DiT KPIs (``tools/score_dit_radar.py``). ``train.py``
reports the latent flow loss and ``sample.py`` writes latent samples; decoding those samples and
scoring them with ``dit_proxy.metrics`` is a separate step that this package does not run.
"""
