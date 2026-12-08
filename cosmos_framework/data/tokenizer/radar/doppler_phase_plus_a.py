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

"""Opt-in 3-channel Doppler: native ``(sin, cos)`` plus a per-scan ``A`` channel ("phase_plus_a").

Native channels 3/4 hold ``sin(pi u)`` / ``cos(pi u)`` with ``u = 2 Vm / A`` in ``[-1, 1)``
(``pi u = theta = 2 pi Vm / A``), unchanged. This representation appends one channel after the
mask (index ``A_CHANNEL`` = 6), so the network is 7 channels in and out:

    channel 6 = a = (A - 22.0) / 4.1   on occupied cells,   0 on empty cells

with ``A`` the scan's Doppler ambiguity interval (the census range 17.98 .. 25.99 m/s maps
into ``[-0.99, 0.97]``).
Empty cells are don't-care for the loss, like every other attribute; 0 is the fill.
Indices 0..5 keep their meaning, so occupancy is still read from channel 5.

Loss: channel 6 gets the same masked L1 as the five attribute channels, on the same
occupied cells and with the same per-channel weight (``recon_weight / 5``), added on
top of the reference reconstruction term so the five reference channels keep exactly
their weights (``RadarVAELoss(ambiguity_channel=True)``). No gradient term.

Decode: channels 0..5 are the native clip. ``A_hat`` is decoded per scan as the mean of
channel 6 over the chosen cells (``decode_ambiguity``; the KPI uses reference-occupied
cells, as the phase_magnitude ``A_hat`` evaluator does), then ``A = 22.0 + 4.1 a``. KPI
velocity uses the TRUE sensor ``A`` (comparable with every arm); velocity decoded with
``A_hat`` is reported separately.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from cosmos_framework.data.tokenizer.radar.grid import MASK, NUM_CHANNELS

# Census of 271,593 training scans: A in 17.98 .. 25.99 m/s. Centre 22.0 m/s, half span 4.1 m/s, so observed
# a lies in [-0.99, 0.97]. A outside the census range extended by half a span on each side (13.8 .. 30.2 m/s)
# is treated as corrupt metadata and refused.
A_MIN_MPS = 17.9
A_MAX_MPS = 26.1
A_SPAN_MPS = A_MAX_MPS - A_MIN_MPS
A_ACCEPT_MIN_MPS = A_MIN_MPS - A_SPAN_MPS / 2.0
A_ACCEPT_MAX_MPS = A_MAX_MPS + A_SPAN_MPS / 2.0
A_CENTER_MPS = (A_MIN_MPS + A_MAX_MPS) / 2.0  # 22.0
A_HALF_SPAN_MPS = (A_MAX_MPS - A_MIN_MPS) / 2.0  # 4.1

REPRESENTATION = "phase_plus_a"
# Doppler channels 3/4: native (sin, cos) ("phase", the default) or native plus the A channel.
DOPPLER_REPRESENTATIONS = ("phase", REPRESENTATION)
A_CHANNEL = NUM_CHANNELS  # 6: right after the mask
NUM_CHANNELS_PLUS_A = NUM_CHANNELS + 1  # 7
SIGNATURE_VERSION = 1.0
SIGNATURE = (SIGNATURE_VERSION, float(A_CHANNEL), A_CENTER_MPS, A_HALF_SPAN_MPS)
SIGNATURE_BUFFER = "doppler_phase_plus_a_signature"


def validated_ambiguity(ambiguity: torch.Tensor | None, batch: int, time: int, device: torch.device) -> torch.Tensor:
    """Per-scan ``A`` ``[B,T]`` (m/s) as float32 on ``device``; refuses missing, misshapen or corrupt values."""
    if ambiguity is None:
        raise ValueError("phase_plus_a radar tokenizer requires per-scan doppler_ambiguity [B,T] (m/s)")
    ambiguity = torch.as_tensor(ambiguity).to(device=device, dtype=torch.float32)
    if ambiguity.ndim == 1 and batch == 1:
        ambiguity = ambiguity.unsqueeze(0)
    if tuple(ambiguity.shape) != (batch, time):
        raise ValueError(f"doppler_ambiguity must be [B,T]={(batch, time)}, got {tuple(ambiguity.shape)}")
    if not torch.isfinite(ambiguity).all():
        raise ValueError("doppler_ambiguity must be finite")
    if not ((ambiguity >= A_ACCEPT_MIN_MPS) & (ambiguity <= A_ACCEPT_MAX_MPS)).all():
        raise ValueError(
            f"doppler_ambiguity outside the accepted [{A_ACCEPT_MIN_MPS:.2f}, {A_ACCEPT_MAX_MPS:.2f}] m/s "
            f"(min {float(ambiguity.min()):.3f}, max {float(ambiguity.max()):.3f})"
        )
    return ambiguity


def normalize_ambiguity(ambiguity: torch.Tensor) -> torch.Tensor:
    """``(A - 22.0) / 4.1``, elementwise, float32."""
    return (ambiguity.float() - A_CENTER_MPS) / A_HALF_SPAN_MPS


def signature_tensor() -> torch.Tensor:
    return torch.tensor(SIGNATURE, dtype=torch.float32)


def phase_to_plus_a(video: torch.Tensor, ambiguity: torch.Tensor | None) -> torch.Tensor:
    """``[B,6,T,H,W]`` native clip -> ``[B,7,T,H,W]`` with ``a`` on occupied cells in channel 6."""
    if video.ndim != 5 or video.shape[1] != NUM_CHANNELS:
        raise ValueError(f"Expected [B,{NUM_CHANNELS},T,H,W], got {tuple(video.shape)}")
    batch, _, time, _, _ = video.shape
    a_norm = normalize_ambiguity(validated_ambiguity(ambiguity, batch, time, video.device))  # [B,T]
    occupied = video[:, MASK : MASK + 1] > 0.5
    channel = torch.where(occupied, a_norm[:, None, :, None, None], 0.0).to(video.dtype)
    return torch.cat((video, channel), dim=1)


def plus_a_to_phase(output: torch.Tensor) -> torch.Tensor:
    """``[B,7,T,H,W]`` network output -> the native ``[B,6,T,H,W]`` channels (drops channel 6)."""
    if output.ndim != 5 or output.shape[1] != NUM_CHANNELS_PLUS_A:
        raise ValueError(f"Expected [B,{NUM_CHANNELS_PLUS_A},T,H,W], got {tuple(output.shape)}")
    return output[:, :NUM_CHANNELS]


def decode_ambiguity(output: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Per-scan ``A_hat`` ``[B,T]`` (m/s): mean of channel 6 over ``cells`` ``[B,1,T,H,W]``; NaN for no cells."""
    if output.ndim != 5 or output.shape[1] < NUM_CHANNELS_PLUS_A:
        raise ValueError(f"Expected [B,>={NUM_CHANNELS_PLUS_A},T,H,W], got {tuple(output.shape)}")
    cells = cells.bool()
    values = output[:, A_CHANNEL : A_CHANNEL + 1].float()
    count = cells.sum(dim=(1, 3, 4)).float()  # [B,T]
    mean = torch.where(cells, values, 0.0).sum(dim=(1, 3, 4)) / count.clamp_min(1)
    mean = torch.where(count > 0, mean, torch.full_like(mean, float("nan")))
    return A_CENTER_MPS + A_HALF_SPAN_MPS * mean


def cell_ambiguity(output: torch.Tensor) -> torch.Tensor:
    """Per-cell ``A_hat`` ``[B,1,T,H,W]`` (m/s) from channel 6 (meaningful on occupied cells only)."""
    return A_CENTER_MPS + A_HALF_SPAN_MPS * output[:, A_CHANNEL : A_CHANNEL + 1].float()


@torch.no_grad()
def plus_a_training_diagnostics(
    reconstruction: torch.Tensor,
    valid_mask: torch.Tensor,
    ambiguity: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """``A_hat`` error (m/s) on reference-occupied cells: per cell and per scan (mean-decoded)."""
    batch, _, time, _, _ = reconstruction.shape
    truth = validated_ambiguity(ambiguity, batch, time, reconstruction.device)  # [B,T]
    occupied = valid_mask > 0.5
    per_cell = cell_ambiguity(reconstruction) - truth[:, None, :, None, None]
    count = occupied.sum().float()
    per_scan = decode_ambiguity(reconstruction, occupied) - truth
    scored = torch.isfinite(per_scan)
    prefix = "train-video_rec/debug_plus_a_"
    return {
        f"{prefix}ambiguity_cell_abs_mean_mps": torch.where(occupied, per_cell.abs(), 0.0).sum() / count.clamp_min(1),
        f"{prefix}ambiguity_scan_abs_mean_mps": torch.where(scored, per_scan.abs(), 0.0).sum()
        / scored.sum().clamp_min(1),
        f"{prefix}ambiguity_scan_signed_mean_mps": torch.where(scored, per_scan, 0.0).sum() / scored.sum().clamp_min(1),
        f"{prefix}count": count,
    }


def _markers(payload: Mapping[str, Any]) -> list[Any]:
    state = payload.get("model", payload)
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint model state must be a mapping")
    return [value for key, value in state.items() if isinstance(key, str) and key.endswith(SIGNATURE_BUFFER)]


def validate_plus_a_checkpoint(payload: Mapping[str, Any], representation: str) -> None:
    """A phase_plus_a checkpoint needs phase_plus_a settings with matching constants, and vice versa."""
    own = _markers(payload)
    if representation != REPRESENTATION:
        if own:
            raise ValueError(
                f"{REPRESENTATION} Doppler checkpoint requires its saved {REPRESENTATION} network configuration"
            )
        return
    if len(own) != 1 or not isinstance(own[0], torch.Tensor):
        raise ValueError(f"{REPRESENTATION} checkpoint is missing its representation signature")
    if not torch.equal(own[0].detach().to(device="cpu", dtype=torch.float32), signature_tensor()):
        raise ValueError(f"{REPRESENTATION} checkpoint signature has incompatible constants/version")
