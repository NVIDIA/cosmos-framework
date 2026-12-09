# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Owner-side static packing and late binding of the actual training schedule."""

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass

import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import to_device_nonblocking
from cosmos_framework.data.sequence_packing.generator.packers import uses_single_timestep

MODALITIES = ("vision", "lidar", "radar", "action", "sound")


def prepare_host_metadata(data: GenerationDataClean) -> None:
    """Copy each scalar metadata vector once, before per-item packing and CP transport."""
    for name in ("fps_vision", "fps_lidar", "fps_radar", "fps_action", "fps_sound", "raw_action_dim"):
        values = getattr(data, name)
        if isinstance(values, torch.Tensor):
            setattr(data, name, values.cpu())  # [N_items]
        elif values:
            tensor_positions = [i for i, value in enumerate(values) if isinstance(value, torch.Tensor)]
            if tensor_positions:
                scalars = torch.stack([values[i].reshape(()) for i in tensor_positions]).cpu()  # [N_scalars]
                if name != "raw_action_dim" and len(tensor_positions) == len(values):
                    setattr(data, name, scalars)  # [N_items]
                else:
                    values = list(values)
                    for index, scalar in zip(tensor_positions, scalars.unbind()):
                        # Avoid serializing the entire shared vector once per scalar view.
                        values[index] = scalar.clone()  # []
                    setattr(data, name, values)


@dataclass
class TrainingPackingTemplate:
    """A layout built once per owner batch, with timestep source indexes in each modality.

    Packing only copies/repeats timesteps; it does not use their magnitudes for layout.
    Exact integer labels therefore let the existing packer construct the routing map,
    including conditioning, mixed modalities, multiview expansion and diffusion forcing.
    No RNG is consumed and the actual iteration's schedule is sampled at its original site.
    """

    packed: PackedSequence
    schedule_shape: tuple[int, int]

    @classmethod
    def build(
        cls, pack: Callable[[torch.Tensor], PackedSequence], batch_size: int, frames: int
    ) -> "TrainingPackingTemplate":
        if batch_size * frames > 2**24:
            raise ValueError("The packing schedule exceeds exact float32 timestep-index representation.")
        labels = torch.arange(batch_size * frames, dtype=torch.float32).reshape(batch_size, frames)  # [B,T]
        packed = pack(labels)
        for name in MODALITIES:
            modality = getattr(packed, name)
            if modality is not None:
                modality.timesteps = modality.timesteps.to(dtype=torch.int64)  # [N_noisy_tokens]
        return cls(packed, (batch_size, frames))

    def bind(self, timesteps: torch.Tensor) -> PackedSequence:  # [B,T] -> packed modality [N_noisy_tokens]
        if tuple(timesteps.shape) != self.schedule_shape:
            raise ValueError(f"Schedule shape {tuple(timesteps.shape)} does not match cached {self.schedule_shape}.")
        packed = copy(self.packed)
        packed.uses_single_timestep = uses_single_timestep(timesteps)
        schedule = to_device_nonblocking(timesteps.flatten().to(dtype=torch.float32), packed.text_ids.device)  # [B*T]
        for name in MODALITIES:
            original = getattr(self.packed, name)
            if original is not None:
                modality = copy(original)
                modality.timesteps = schedule[original.timesteps]  # [N_noisy_tokens]
                setattr(packed, name, modality)
        return packed
