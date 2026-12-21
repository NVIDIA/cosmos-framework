# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Read CE pretraining rows from a dpl.pack_plan_32k/1 plan and its int32 token corpora."""

import json
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset


@lru_cache(maxsize=1)
def _shard_layout(prefix: Path) -> tuple[NDArray[np.int64], int, np.dtype]:
    # A shard covers up to a million rows. Keep the index for the current shard in each worker.
    counts = np.load(f"{prefix}.nblocks.npy", allow_pickle=False)
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.int64, out=offsets[1:])
    # Read only the NPY header here; __getitem__ issues a bounded read for its own records.
    blocks = np.load(f"{prefix}.blocks.npy", mmap_mode="r", allow_pickle=False)
    if blocks.shape != (int(offsets[-1]),):
        raise ValueError(f"{prefix}: row counts do not match the number of blocks")
    return offsets, blocks.offset, blocks.dtype


@cache
def _corpus_path(prefix: str) -> Path:
    with Path(f"{prefix}.idx").open("rb") as stream:
        header = stream.read(18)
    # Plan offsets index int32 tokens. A different dtype would address the wrong bytes.
    if header != b"MMIDIDX\x00\x00" + (1).to_bytes(8, "little") + bytes([4]):
        raise ValueError(f"{prefix}.idx: expected v1 MMIDIDX with int32 token IDs")
    return Path(f"{prefix}.bin")


class PackPlanDataset(Dataset[dict[str, torch.Tensor]]):
    """One sample per physical plan row, with already aligned next-token targets.

    Uses the 59B Phase 1 CE policy: keep EOD as a target, mask predictions across
    document ends, and replace input pad IDs with zero. Pack blocks isolate attention.
    """

    def __init__(self, plan_dir: str | Path, *, pad_id: int) -> None:
        self.plan_dir: Path = Path(plan_dir)
        manifest = json.loads((self.plan_dir / "manifest.json").read_bytes())
        if manifest["format"] != "dpl.pack_plan_32k/1":
            raise ValueError(f"{self.plan_dir}: unsupported pack plan format {manifest['format']!r}")
        params = manifest["params"]
        self.seq_length: int = params["W"]
        self.num_rows: int = params["n_rows"]
        self.rows_per_shard: int = params["rows_per_shard"]
        self.shards: list[str] = []
        for i, record in enumerate(manifest["shards"]):
            if record["row_lo"] != i * self.rows_per_shard:
                raise ValueError(f"{self.plan_dir}: unexpected start row in shard {record['name']}")
            self.shards.append(record["name"])
        prefixes = json.loads((self.plan_dir / "prefixes.json").read_bytes())
        self.prefixes: list[str] = [entry["path"] for entry in prefixes]
        self.pad_id: int = pad_id

    def __len__(self) -> int:
        return self.num_rows

    def __getitem__(self, row: int) -> dict[str, torch.Tensor]:
        if not 0 <= row < self.num_rows:
            raise IndexError(row)
        shard, local_row = divmod(row, self.rows_per_shard)
        prefix = self.plan_dir / self.shards[shard]
        offsets, header_size, dtype = _shard_layout(prefix)
        lo, hi = map(int, offsets[local_row : local_row + 2])
        blocks = np.fromfile(
            f"{prefix}.blocks.npy", dtype=dtype, offset=header_size + lo * dtype.itemsize, count=hi - lo
        )
        if len(blocks) != hi - lo:
            raise OSError(f"{prefix}: short read of block records for row {row}")

        tokens = np.zeros(self.seq_length, dtype=np.int64)  # [T]
        labels = np.zeros_like(tokens)  # [T]
        mask = np.zeros(self.seq_length, dtype=np.bool_)  # [T]
        boundaries = [0]
        previous_ended = False
        for block in blocks:
            size = int(block["len"])
            start = boundaries[-1]
            end = start + size
            if size < 1 or end > self.seq_length:
                raise ValueError(f"{prefix}: invalid block length {size} in row {row}")
            ends_document = bool(int(block["flags"]) & 1)
            # A block cut mid-document gets its final target from the corpus, even at position T-1.
            count = size if ends_document else size + 1
            path = _corpus_path(self.prefixes[int(block["prefix"])])
            raw = np.fromfile(path, dtype="<i4", count=count, offset=4 * int(block["tok"]))  # [count]
            if raw.size != count:
                raise OSError(f"{path}: short token read for pack row {row}")
            tokens[start:end] = raw[:size]  # [size]
            labels[start : start + count - 1] = raw[1:]  # [count-1]
            mask[start : start + count - 1] = True  # [count-1]
            if previous_ended:
                # Preserve the reference target at the previous EOD; its loss mask stays false.
                labels[start - 1] = raw[0]  # []
            previous_ended = ends_document
            boundaries.append(end)

        content_tokens = boundaries[-1]
        # Causal attention lets the final segment include trailing padding, all of which is masked.
        if len(boundaries) == 1:
            boundaries.append(self.seq_length)
        else:
            boundaries[-1] = self.seq_length
        cu = np.asarray(boundaries, dtype=np.int32)  # [S+1]
        lengths = np.diff(cu)  # [S]
        positions = np.arange(self.seq_length, dtype=np.int64) - np.repeat(cu[:-1], lengths)  # [T]
        tokens[tokens == self.pad_id] = 0  # [T]
        return {
            "pack_row": torch.tensor(row, dtype=torch.int64),  # []
            "content_tokens": torch.tensor(content_tokens, dtype=torch.int64),  # []
            "input_ids": torch.from_numpy(tokens),  # [T]
            "next_token_labels": torch.from_numpy(labels),  # [T]
            "loss_mask": torch.from_numpy(mask),  # [T]
            "position_ids": torch.from_numpy(positions),  # [T]
            "cu_seqlens": torch.from_numpy(cu),  # [S+1]
            "max_seqlen": torch.tensor(int(lengths.max()), dtype=torch.int32),  # []
        }
