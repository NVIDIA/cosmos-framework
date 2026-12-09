# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
