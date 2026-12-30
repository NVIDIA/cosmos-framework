# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Conversation packing and indexed-source state at the framework loader boundary."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset

from cosmos_framework.posttrain.roles.env.sft import SFTDatasetEnv
from cosmos_framework.posttrain.utils.dist import run_rank_converged


class ReasonerSFTLoader:
    source: SFTDatasetEnv
    packer: Any
    batch_size: int
    max_samples: int | None

    def __init__(self, source: SFTDatasetEnv, packer: Any, batch_size: int, max_samples: int | None = None) -> None:
        if batch_size < 1:
            raise ValueError("SFT batch size must be positive")
        self.source = source
        self.packer = packer
        self.batch_size = batch_size
        self.max_samples = max_samples

    def __len__(self) -> int:
        if self.source.training:
            return max(1, (len(self.source.dataset) // self.source.world_size + self.batch_size - 1) // self.batch_size)
        return self.source.validation_batch_count(self.batch_size, self.max_samples)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for index in range(len(self)):
            rows = (
                self.source.get_samples(self.batch_size)
                if self.source.training
                else self.source.get_validation_batch(index, self.batch_size, self.max_samples)
            )

            def pack() -> dict[str, Any]:
                samples = [self.packer.sft_process_sample(row.transitions[0].targets) for row in rows]
                batch = self.packer.sft_collate_fn(samples, self.packer.sft_compute_max_len(samples))
                for row_index, row in enumerate(rows):
                    if row.transitions[0].algo_extra.get("validation_weight", 1) == 0:
                        batch["labels"][row_index].fill_(-100)
                return batch

            batch = run_rank_converged(pack, "Reasoner SFT conversation packing")
            if self.source.training:
                require_supervised_targets(batch["labels"])
            yield batch

    def as_dataloader(self) -> DataLoader:
        # No worker/prefetch may advance the cursor beyond the committed optimizer boundary.
        # A private generator also keeps DataLoader iterator seeding out of model RNG.
        return DataLoader(
            _PackedDataset(self), batch_size=None, num_workers=0, generator=torch.Generator().manual_seed(0)
        )

    def state_dict(self) -> dict[str, Any]:
        return self.source.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.source.load_state_dict(state)


class _PackedDataset(IterableDataset):
    loader: ReasonerSFTLoader

    def __init__(self, loader: ReasonerSFTLoader) -> None:
        self.loader = loader

    def __iter__(self) -> Iterator[dict[str, Any]]:
        while True:
            yield from self.loader
            if not self.loader.source.training:
                return


def require_supervised_targets(labels: torch.Tensor) -> None:
    count = (labels[:, 1:] != -100).sum()
    if dist.is_initialized():
        if dist.get_backend() == "nccl":
            count = count.to(torch.cuda.current_device())
        dist.all_reduce(count)
    if int(count) == 0:
        raise ValueError("SFT training batch contains no supervised tokens across ranks")
