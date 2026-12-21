# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The original's incidental draws from the process generator, replayed so generator-dependent encodes match it bit-for-bit.

``packages/cosmos3/cosmos3/inference.py`` builds every regular sample under ``with torch.device(device)`` (``:2238``) and
draws two placeholders nothing reads: ``build_conditioned_video_batch`` (``vision.py:257``, called at ``:2277`` whenever the
sample has conditioning frames -- image2video, video2video) draws ``torch.randn(num_outputs, 512, 1024)`` (float32), then
``get_sample_data`` (``:2306``) draws ``torch.randn(num_outputs, 512, 1024, dtype=torch.bfloat16)`` for the sample itself.
Both land on the model device's default generator -- the one the AVAE bottleneck samples from on a sound encode
(``randn_like``, ``avae_utils/bottlenecks.py:58``) -- so the original's V2VS prefix latents follow these draws. The route
replays them with the same shapes, dtypes and device (hence the same philox increments) at the same point of the per-sample
preprocessing and discards the tensors. Reasoner, action, multiview and editing samples return before the draws in the
original (``:2163-2231``) and replay nothing.
"""

from __future__ import annotations

import torch

PLACEHOLDER_TEXT_EMBEDDING_SHAPE = (
    512,
    1024,
)  # inference.py:2306 / vision.py:257 ``torch.randn(num_outputs, 512, 1024)``


def replay_sample_data_placeholder_draws(
    num_outputs: int, device: torch.device | str, *, conditioned: bool
) -> torch.Tensor:
    """Advance the default generator of ``device`` exactly as the original's placeholder draws did.

    ``conditioned``: the sample carries conditioning frames (the original built its conditioned video batch, vision.py:257,
    before the sample dict's own draw; that float32 tensor is dropped, as the original dropped it). Returns the bfloat16
    ``t5_text_embeddings`` placeholder of the sample dict (inference.py:2306): the ``--debug`` dump reuses this very tensor,
    as the original's dump saved the batch it had drawn -- a second draw there would advance the generator once more before
    the sound encode (and only on the writer rank).
    """
    if conditioned:
        torch.randn(num_outputs, *PLACEHOLDER_TEXT_EMBEDDING_SHAPE, device=device)  # vision.py:257 (float32)
    return torch.randn(num_outputs, *PLACEHOLDER_TEXT_EMBEDDING_SHAPE, dtype=torch.bfloat16, device=device)  # :2306
