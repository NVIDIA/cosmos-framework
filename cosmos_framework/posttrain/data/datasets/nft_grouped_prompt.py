# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Replayable plain-text prompt groups with rank-local image geometry."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.posttrain.data.datasets.nft_prompt import NFTPromptImageDataLoader


class NFTGroupedPromptImageDataLoader(NFTPromptImageDataLoader):
    """Partition one deterministic prompt stream among adjacent rank groups.

    Geometry is independently selected for each rank and committed source row.
    Neither source replay nor geometry selection consumes training's global RNG.
    This deliberately replaces the research loader's unseeded shuffle; it does
    not claim to recover a historical run's unpublished random ordering.
    """

    def __init__(
        self,
        path: str,
        *,
        expected_sha256: str,
        expected_rows: int,
        world_size: int,
        ranks_per_group: int,
        canvases: Sequence[Sequence[int]],
        seed: int = 0,
    ) -> None:
        for name, value in (
            ("world_size", world_size),
            ("ranks_per_group", ranks_per_group),
            ("expected_rows", expected_rows),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"grouped NFT {name} must be a positive integer")
        if world_size % ranks_per_group:
            raise ValueError("grouped NFT world_size must be divisible by ranks_per_group")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("grouped NFT source seed must be a non-negative integer")
        if len(expected_sha256) != 64 or any(char not in "0123456789abcdef" for char in expected_sha256):
            raise ValueError("grouped NFT prompts require a lowercase SHA-256 digest")
        normalized = tuple(tuple(canvas) for canvas in canvases)
        if not normalized or any(
            len(canvas) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in canvas)
            for canvas in normalized
        ):
            raise ValueError("grouped NFT canvases must contain positive integer [height,width] pairs")
        self.world_size = world_size
        self.ranks_per_group = ranks_per_group
        self.canvases = normalized
        self.seed = seed
        super().__init__(path, expected_sha256=expected_sha256, expected_rows=expected_rows)

    def _read_rows(self) -> tuple[list[str], str]:
        payload = Path(self.path).read_bytes()
        prompts = [line.strip() for line in payload.decode("utf-8").splitlines() if line.strip()]
        if not prompts:
            raise ValueError("grouped NFT prompt file is empty")
        return prompts, hashlib.sha256(payload).hexdigest()

    def cursor_fingerprint(self) -> str:
        identity = {
            "format": "plain_prompt_lines_v1",
            "sha256": self._file_sha256,
            "rows": len(self._rows),
            "world_size": self.world_size,
            "ranks_per_group": self.ranks_per_group,
            "canvases": self.canvases,
            "seed": self.seed,
            "ordering": "seeded_shuffle_stream_v1",
            "conditioning_fps": None,
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        rank = dist.get_rank() if dist.is_initialized() else 0
        if dist.is_initialized() and dist.get_world_size() != self.world_size:
            raise ValueError("grouped NFT source model world differs from its configured world_size")
        group_index = rank // self.ranks_per_group
        group_count = self.world_size // self.ranks_per_group
        row = self._start_row
        cached_epoch = -1
        indices: list[int] = []
        while True:
            epoch, offset = divmod(row * group_count + group_index, len(self._rows))
            if epoch != cached_epoch:
                indices = list(range(len(self._rows)))
                random.Random(self.seed + epoch).shuffle(indices)
                cached_epoch = epoch
            geometry_key = f"nft_canvas_v1:{self.seed}:{row}:{rank}".encode()
            geometry_rng = random.Random(int.from_bytes(hashlib.sha256(geometry_key).digest(), "big"))
            height, width = geometry_rng.choice(self.canvases)
            image = torch.zeros((3, height, width), dtype=torch.uint8)  # [C,H,W]
            yield {
                "images": [[image]],
                "ai_caption": self._rows[indices[offset]],
                "image_size": [torch.tensor([height, width, height, width], dtype=torch.float32)],  # one sample [4]
                # The source's random ``fps`` field is unused by OmniMoT. Omit the
                # actual conditioning_fps key instead of activating new modulation.
            }
            row += 1
