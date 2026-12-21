# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One-prompt-per-rank NFT grouping and optimizer-window accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class NFTBatchConfig:
    """Separate reward membership, generated samples, and repeated training draws.

    ``ranks_per_group=0`` retains the original whole-world, one-member-per-rank
    layout. Explicit groups occupy adjacent model ranks; they are not independent
    model replicas and do not change the FSDP process group.
    """

    ranks_per_group: int = 0
    local_rollouts: int = 1
    timestep_samples: int = 1
    loss_microbatch_size: int = 0

    @property
    def explicit(self) -> bool:
        """Whether this recipe supplies a complete grouped optimizer window."""
        return self.ranks_per_group > 0

    def __post_init__(self) -> None:
        for name, minimum in (
            ("ranks_per_group", 0),
            ("local_rollouts", 1),
            ("timestep_samples", 1),
            ("loss_microbatch_size", 0),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"NFT batch {name} must be an integer >= {minimum}, got {value!r}")
        if self.ranks_per_group == 0 and (self.local_rollouts, self.timestep_samples, self.loss_microbatch_size) != (
            1,
            1,
            0,
        ):
            raise ValueError("custom NFT batching requires an explicit ranks_per_group")

    def resolve(self, *, world_size: int, group_size: int) -> NFTBatchPlan:
        """Validate statistical membership against the actual model world."""
        self.__post_init__()
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
            raise ValueError("NFT model world_size must be a positive integer")
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
            raise ValueError("NFT reward group_size must be an integer >= 2")
        if self.ranks_per_group:
            ranks = self.ranks_per_group
            local = self.local_rollouts
            if world_size % ranks or ranks * local != group_size:
                raise ValueError(
                    f"NFT grouping requires world_size % ranks_per_group == 0 and "
                    f"ranks_per_group * local_rollouts == group_size; got {world_size=}, {ranks=}, {local=}, {group_size=}"
                )
        else:
            if world_size > 1 and group_size != world_size:
                raise ValueError("legacy NFT requires one member per rank and group_size == world_size")
            ranks, local = world_size, group_size if world_size == 1 else 1
        micro = self.loss_microbatch_size or local
        return NFTBatchPlan(world_size, ranks, local, self.timestep_samples, micro, bool(self.ranks_per_group))


@dataclass(frozen=True)
class NFTBatchPlan:
    """Immutable execution accounting; chunking never changes sample weight."""

    world_size: int
    ranks_per_group: int
    local_rollouts: int
    timestep_samples: int
    loss_microbatch_size: int
    explicit: bool

    @property
    def chunk_sizes(self) -> tuple[int, ...]:
        return tuple(
            min(self.loss_microbatch_size, self.local_rollouts - start)
            for start in range(0, self.local_rollouts, self.loss_microbatch_size)
        )

    @property
    def backward_calls(self) -> int:
        return len(self.chunk_sizes) * self.timestep_samples

    @property
    def group_count(self) -> int:
        return self.world_size // self.ranks_per_group

    @property
    def global_rollouts(self) -> int:
        return self.world_size * self.local_rollouts

    def mean_reduction_scale(self, chunk_size: int) -> float:
        """Compensate the trainer's equal-call mean to obtain the sample/draw mean."""
        if chunk_size not in self.chunk_sizes:
            raise ValueError(f"NFT chunk has {chunk_size} members, expected one of {self.chunk_sizes}")
        return chunk_size * self.backward_calls / (self.local_rollouts * self.timestep_samples)

    def identity(self) -> dict[str, object]:
        return {"version": 1, **asdict(self), "order": "member_chunk_then_noise_draw"}
