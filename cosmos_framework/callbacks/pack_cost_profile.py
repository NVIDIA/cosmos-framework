# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bounded per-pack compute capture; catalog harvesting runs as a separate CPU command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.callbacks.base import Callback


class PackCostProfile(Callback):
    trainer: Any
    output_dir: Path
    first_iteration: int
    num_iterations: int
    _profiler: Any
    _marker: Any
    _rows: list[dict[str, Any]]
    _current: dict[str, Any]
    _finished: bool

    def __init__(self, output_dir: str, first_iteration: int = 20, num_iterations: int = 8) -> None:
        super().__init__()
        if first_iteration < 0 or num_iterations < 2:
            raise ValueError("Capture needs a steady-state start and multiple optimizer steps")
        self.output_dir = Path(output_dir)
        self.first_iteration = first_iteration
        self.num_iterations = num_iterations
        self._profiler = None
        self._marker = None
        self._rows = []
        self._current = {}
        self._finished = False

    def on_training_step_batch_start(self, model: Any, data: dict[str, Any], iteration: int = 0) -> None:
        if not self.first_iteration <= iteration < self.first_iteration + self.num_iterations:
            return
        lengths = data["seq_lens"]
        if isinstance(lengths, torch.Tensor):
            lengths = lengths.flatten().tolist()
        lengths = [int(value) for value in lengths]
        gas = int(self.trainer.config.trainer.grad_accum_iter)
        slot = int(self.trainer.grad_accum_iter)
        pack = int(data["offline_pack_local_id"] if "offline_pack_local_id" in data else data["offline_pack_id"])
        manifest_sha256 = data.get("offline_pack_source_manifest_sha256")
        if not isinstance(manifest_sha256, str) or not manifest_sha256:
            raise ValueError("Cost profiling requires a recipe-global loader with source manifest identity")
        self._current = {
            "iteration": iteration * gas + slot,
            "optimizer_iteration": iteration,
            "source_manifest_sha256": manifest_sha256,
            "pack_id": f"segment{int(data.get('offline_pack_segment_index', 0))}:{pack}",
            "tokens": sum(lengths),
            "sum_len_sq": sum(value * value for value in lengths),
            "visual_patches": int(data["visual_patches"]),
            "visual_patch_square_sum": int(data["visual_patch_square_sum"]),
            "audio_encoded_tokens": int(torch.as_tensor(data.get("audio_token_lengths", [])).sum().item()),
        }

    def on_before_forward(self, iteration: int = 0) -> None:
        if not self.first_iteration <= iteration < self.first_iteration + self.num_iterations:
            return
        if self._profiler is None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            self._profiler.__enter__()
        torch.cuda.synchronize()
        row = self._current
        self._marker = torch.profiler.record_function(
            f"PACK_COST_FB:microstep={row['iteration']}:pack={row['pack_id'].split(':')[-1]}"
        )
        self._marker.__enter__()

    def on_after_backward(self, model: Any, iteration: int = 0) -> None:
        if self._marker is None:
            return
        torch.cuda.synchronize()
        self._marker.__exit__(None, None, None)
        self._marker = None
        self._rows.append(self._current)
        gas = int(self.trainer.config.trainer.grad_accum_iter)
        if len(self._rows) == self.num_iterations * gas:
            self._profiler.__exit__(None, None, None)
            rank = dist.get_rank()
            self._profiler.export_chrome_trace(str(self.output_dir / f"rank{rank}_trace.json.gz"))
            (self.output_dir / f"rank{rank}_packs.jsonl").write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in self._rows)
            )
            self._finished = True
            print(f"PACK_COST_CAPTURE_COMPLETE rank={rank} observations={len(self._rows)}", flush=True)

    def on_train_end(self, model: Any, iteration: int = 0) -> None:
        if not self._finished:
            raise RuntimeError("Training ended without a complete cost-profile capture")
