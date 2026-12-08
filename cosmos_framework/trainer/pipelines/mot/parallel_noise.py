# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Identical CP noise without broadcasting full latent tensors."""

import torch
import torch.distributed as dist


class ParallelNoise:
    """Replay CP0's random stream while preserving each rank's original RNG advancement.

    Non-source ranks draw their original noise first, then overwrite the same allocation
    with CP0's stream. This costs another RNG kernel, but no additional latent allocation,
    and preserves subsequent dropout/augmentation randomness and checkpoint reproducibility.
    An explicit iteration-seeded generator has no externally observable state, so that case
    can use the source seed directly and needs neither state exchange nor a redundant draw.
    """

    device: torch.device
    generator: torch.Generator | None
    shared_generator: torch.Generator | None

    def __init__(self, device: torch.device | str, group: dist.ProcessGroup | None, iteration: int | None) -> None:
        self.device = torch.device(device)
        self.generator = None
        self.shared_generator = None
        rank = dist.get_rank() if dist.is_initialized() else 0
        source = dist.get_global_rank(group, 0) if group is not None else rank
        if iteration is not None and torch.are_deterministic_algorithms_enabled():
            self.generator = torch.Generator(device=self.device).manual_seed(iteration * 65536 + source + 32768)
        elif group is not None:
            local_generator = (
                torch.cuda.default_generators[
                    self.device.index if self.device.index is not None else torch.cuda.current_device()
                ]
                if self.device.type == "cuda"
                else torch.default_generator
            )
            state = local_generator.get_state().to(self.device)  # [N_rng_state_bytes]
            dist.broadcast(state, src=source, group=group)
            if rank != source:
                self.shared_generator = torch.Generator(device=self.device)
                self.shared_generator.set_state(state.cpu())  # [N_rng_state_bytes]

    def randn_like(self, value: torch.Tensor) -> torch.Tensor:  # [*shape] -> [*shape], float32
        noise = torch.randn(value.shape, device=self.device, dtype=torch.float32, generator=self.generator)  # [*shape]
        if self.shared_generator is not None:
            torch.randn(value.shape, out=noise, generator=self.shared_generator)  # [*shape]
        return noise

    def randn_like_many(self, values: list[torch.Tensor]) -> list[torch.Tensor]:  # list[[*shape]] -> list[[*shape]]
        """Draw per item for seeded replay, or in one float32 buffer for unseeded training.

        A pack of a few hundred items otherwise launches one RNG kernel per item (two on a
        non-source rank). The stream is replayed exactly as ``randn_like`` replays it, so CP
        ranks still hold identical noise; the values differ from per-item draws because a
        single draw advances the generator once.
        """
        # Historical seeded runs draw once per item. A flat draw changes the
        # CUDA generator offsets for every item after the first.
        if self.generator is not None:
            return [self.randn_like(value) for value in values]
        if not values:
            return []
        sizes = [value.numel() for value in values]
        noise = torch.randn(sum(sizes), device=self.device, dtype=torch.float32, generator=self.generator)  # [N]
        if self.shared_generator is not None:
            torch.randn(noise.shape, out=noise, generator=self.shared_generator)  # [N]
        return [piece.view(value.shape) for piece, value in zip(noise.split(sizes), values, strict=True)]
