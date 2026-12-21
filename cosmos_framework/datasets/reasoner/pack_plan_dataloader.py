# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Feed each data-parallel rank its ordered share of a CE pretraining pack plan."""

from collections.abc import Iterator
from functools import partial
from typing import Any

import torch
from torch.utils.data import DataLoader, Sampler

from cosmos_framework.contracts.training import IGNORE_INDEX
from cosmos_framework.data.sequence_packing.reasoner.true_packing import TRUE_PACKING_CPU_PREPARED_KEY
from cosmos_framework.datasets.generator.worker_rank import get_data_rank_world_size
from cosmos_framework.datasets.reasoner.pack_plan import PackPlanDataset


def _pack_batch(samples: list[dict[str, torch.Tensor]], *, context_parallel_size: int = 1) -> dict[str, Any]:
    (row,) = samples  # Each row is already a packed microbatch.
    ids = row["input_ids"].unsqueeze(0)  # [1,T]
    targets = row["next_token_labels"].masked_fill(~row["loss_mask"], IGNORE_INDEX).unsqueeze(0)  # [1,T]
    boundaries = row["cu_seqlens"]  # [S+1]
    return {
        "__key__": str(int(row["pack_row"])),
        "context_parallel_size": context_parallel_size,
        "content_tokens": int(row["content_tokens"]),
        "supervised_tokens": int(row["loss_mask"].count_nonzero()),
        "input_ids": ids,  # [1,T]
        "next_token_labels": targets,  # [1,T]
        # Megatron routes every physical position. Loss masking only selects prediction targets.
        "attention_mask": torch.ones_like(ids, dtype=torch.bool),  # [1,T]
        "position_ids": row["position_ids"].expand(3, 1, -1),  # [3,1,T], shared text positions
        "true_packing": True,
        TRUE_PACKING_CPU_PREPARED_KEY: True,
        "seq_lens": boundaries.diff().tolist(),
        "packed_cu_seq_lens": boundaries,  # [S+1]
        "packed_max_length": int(row["max_seqlen"]),
    }


class _PackRowSampler(Sampler[int]):
    def __init__(self, rows: range) -> None:
        self.rows: range = rows
        self.offset: int = 0

    def __iter__(self) -> Iterator[int]:
        yield from self.rows[self.offset :]

    def __len__(self) -> int:
        return len(self.rows) - self.offset


class _PackPlanDataLoader(DataLoader[dict[str, Any]]):
    sampler: _PackRowSampler

    def validate_training_horizon(self, required_batches: int) -> None:
        """Check the total per-rank microbatch budget, including batches consumed before resume."""
        available_batches = len(self.sampler.rows)
        if required_batches > available_batches:
            raise ValueError(
                f"Training requires {required_batches} microbatches per rank, "
                f"but the pack plan provides only {available_batches}"
            )

    def set_start_iteration(self, iteration: int) -> None:
        """Seek by the number of raw batches already consumed on this rank.

        Resume with the same plan, start row and number of global pack rows per optimizer step.
        The trainer reconstructs the cursor from completed steps and the current configuration.
        """
        if iteration < 0:
            raise ValueError("Consumed pack batch count must be nonnegative")
        self.validate_training_horizon(iteration)
        self.sampler.offset = iteration


def build_pack_plan_dataloader(
    plan_dir: str,
    *,
    pad_id: int,
    start_row: int = 0,
    num_workers: int = 0,
    context_parallel_size: int = 1,
    replicate_short_validation_plan: bool = False,
) -> _PackPlanDataLoader:
    """Start at an absolute global row. CP peers read the same pack before the model splits its tokens."""
    data_rank, data_world = get_data_rank_world_size(context_parallel_size)
    dataset = PackPlanDataset(plan_dir, pad_id=pad_id)
    if not 0 <= start_row < len(dataset):
        raise ValueError(f"start_row {start_row} is outside a plan of {len(dataset)} rows")
    remaining = len(dataset) - start_row
    if replicate_short_validation_plan and remaining < data_world:
        # All ranks take part in the FSDP forward. Equal repeats preserve the token-weighted validation CE.
        if data_world % remaining:
            raise ValueError("A short validation plan must divide the number of data-parallel ranks")
        data_world = remaining
        data_rank %= data_world
    # Drop an incomplete final DP microbatch so all ranks execute the same number of collectives.
    stop = start_row + remaining // data_world * data_world
    if stop == start_row:
        raise ValueError(f"Need {data_world} remaining rows for a full data-parallel microbatch at row {start_row}")
    return _PackPlanDataLoader(
        dataset,
        batch_size=1,
        sampler=_PackRowSampler(range(start_row + data_rank, stop, data_world)),
        generator=torch.Generator(device="cpu").manual_seed(torch.initial_seed()),
        num_workers=num_workers,
        collate_fn=partial(_pack_batch, context_parallel_size=context_parallel_size),
    )
