# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The original entry's ``--use-separate-pipeline-vision-decode-gpu`` on the standalone route (RF-033-4 follow-up)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import note_vae_codec_device

SPARE_GPU_MESSAGE = (
    "--use-separate-pipeline-vision-decode-gpu requires a spare visible local GPU on the same node as the decode-owning "
    "rank, but the configured local decode GPU index {index} is unavailable with only {count} visible local GPUs."
)


def vae_device_index(cp_size: int, cfgp_size: int) -> int:
    """The local GPU index hosting the VAE: one past the replica's ``cp_size * cfgp_size`` inference GPUs."""
    return cp_size * cfgp_size


def is_vae_output_rank(rank: int, cp_size: int, cfgp_size: int) -> bool:
    """The original's owner rule: the first rank of each replica-local group of ``cp_size * cfgp_size`` ranks."""
    replica_size = cp_size * cfgp_size
    return replica_size <= 1 or rank % replica_size == 0


def check_spare_vision_gpu(cp_size: int, cfgp_size: int) -> int:
    """The original's spare-GPU check, run on every rank; returns the VAE device index."""
    index = vae_device_index(cp_size, cfgp_size)
    count = torch.cuda.device_count()
    if count <= index:
        raise RuntimeError(SPARE_GPU_MESSAGE.format(index=index, count=count))
    return index


# Local GPU indices where this process actually placed a vision codec (see ``place_vision_codec_on_spare_gpu``).
_PLACED_VAE_DEVICE_INDICES: set[int] = set()


def placed_vae_device_indices() -> tuple[int, ...]:
    """Return the local GPU indices this process placed a vision codec on, sorted; empty when none was placed.

    Callers that must wait for the codec's queued work (a timing scope, for example) use this record instead of
    recomputing the placement rule, because a load route that never called the placement leaves it empty.
    """
    return tuple(sorted(_PLACED_VAE_DEVICE_INDICES))


@dataclass(frozen=True)
class VaePlacement:
    """Where an owner rank's codec went and the stream its decodes run on."""

    vae_device: torch.device
    inference_device: torch.device
    stream: torch.cuda.Stream


def place_vision_codec_on_spare_gpu(
    codec: Any, *, rank: int, cp_size: int, cfgp_size: int, inference_device: torch.device | str
) -> VaePlacement | None:
    """Move an owner rank's codec to the spare GPU and rebind ``encode``/``decode``; ``None`` on other ranks."""
    index = check_spare_vision_gpu(cp_size, cfgp_size)
    if not is_vae_output_rank(rank, cp_size, cfgp_size):
        return None
    vae_device = torch.device("cuda", index)
    inference = torch.device(inference_device)
    if inference.index is None:
        inference = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=vae_device)
    codec.to(vae_device)
    _PLACED_VAE_DEVICE_INDICES.add(index)
    original_encode = codec.encode
    original_decode = codec.decode

    def encode_on_vae(
        video: torch.Tensor,  # [...,C,T,H,W]
        *,
        resolution: str | None = None,
    ) -> torch.Tensor:  # [...,C_latent,T_latent,H_latent,W_latent]
        # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference encode_on_vae (a51298a600c): an explicit
        # tokenizer route is forwarded only when given, so the codec's own default route is unchanged otherwise.
        # FLOP accounting: this call executes on the spare GPU (seen even if the codec fails before returning).
        note_vae_codec_device("vae_encoder", vae_device)
        vae_video = video.to(device=vae_device, non_blocking=True)  # [...,C,T,H,W]
        if resolution is None:
            latent = original_encode(vae_video)  # [...,C_latent,T_latent,H_latent,W_latent]
        else:
            latent = original_encode(vae_video, resolution=resolution)  # [...,C_latent,T_latent,H_latent,W_latent]
        return latent.to(device=inference, non_blocking=True)  # [...,C_latent,T_latent,H_latent,W_latent]

    def decode_on_vae(latent: torch.Tensor) -> torch.Tensor:
        # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference._decode_vision_latent
        note_vae_codec_device("vae_decoder", vae_device)
        vision_ready = torch.cuda.Event()
        torch.cuda.current_stream(device=latent.device).record_event(vision_ready)
        stream.wait_event(vision_ready)
        with torch.cuda.stream(stream):
            decoded = original_decode(latent.to(device=vae_device, non_blocking=True))
        # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference._decode_output_vision
        torch.cuda.current_stream(device=vae_device).wait_stream(stream)
        return decoded

    codec.encode = encode_on_vae
    codec.decode = decode_on_vae
    log.info(
        f"Configured vision VAE on device '{vae_device}' while inference remains on '{inference}'", rank0_only=False
    )
    return VaePlacement(vae_device=vae_device, inference_device=inference, stream=stream)
