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

"""Persist consumed subdataset exposures independently of the data cursor."""

import json
from numbers import Integral
from typing import Any
from urllib.parse import quote

import torch
import torch.distributed as dist
import wandb

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.datasets.generator.exposure import merge_counts
from cosmos_framework.runtime.logging import log


class DatasetExposure(Callback):
    """Count accepted packing tokens when each rank-owned microbatch completes.

    W&B sample/token shares are cumulative since exposure tracking began, as
    recorded by dataset_exposure/start_iteration, rather than recent-window shares.
    Resuming a checkpoint with exposure state restores the counters and their
    original start iteration. A checkpoint without exposure state starts fresh
    counters at resume, so these shares exclude training before that resume and
    do not represent whole-run exposure.

    Tokens use the packer's admission accounting (including text and controls),
    not a post-tokenizer loss mask or an estimate of unique media coverage.
    Missing provenance uses batch totals under missing_metadata; batches without
    totals increment unaccounted_batches, persisted and reported separately.
    """

    trainer: Any

    def __init__(self, every_n: int = 1000) -> None:
        if every_n <= 0:
            raise ValueError("every_n must be positive")
        self.every_n: int = every_n
        self.counts: dict[str, list[int]] = {}
        self.pending: dict[str, list[int]] = {}
        self.start_iteration: int | None = None
        self.unaccounted_batches: int = 0
        self._pending_unaccounted_batches: int = 0
        self._unaccounted_batch: bool = False
        self._fallback_counts: dict[str, list[int]] = {}
        self._warned_missing_metadata: bool = False
        self._records: list[str] = []
        self._categories: list[str] = []
        self._synchronized_iteration: int | None = None

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        if self.start_iteration is None:
            self.start_iteration = iteration
        dims = getattr(model, "parallel_dims", None)
        if dims is not None and any(
            getattr(dims, name, False) for name in ("tp_enabled", "pp_enabled", "cfgp_enabled")
        ):
            raise ValueError("DatasetExposure supports DP/CP training, not TP/PP/CFGP replication")

    def on_training_step_batch_start(self, model: Any, data_batch: dict[str, Any], iteration: int = 0) -> None:
        self._records = []
        self._fallback_counts = {}
        self._unaccounted_batch = False
        self._categories = list(data_batch.get("_exposure_categories", []))
        dims = getattr(model, "parallel_dims", None)
        owner = getattr(self.trainer, "executor", model)
        if dims is not None and dims.cp_enabled and dims.cp_rank != owner._cp_window_slot:
            return
        if "_dataset_exposure" not in data_batch:
            if not self._warned_missing_metadata:
                log.warning(
                    "DatasetExposure: missing _dataset_exposure; counting available batch totals under "
                    "missing_metadata. Batches without sample/token totals are reported as unaccounted_batches.",
                    rank0_only=False,
                )
                self._warned_missing_metadata = True
            samples, tokens = data_batch.get("_num_samples"), data_batch.get("_num_tokens")
            if (
                isinstance(samples, Integral)
                and isinstance(tokens, Integral)
                and int(samples) >= 0
                and int(tokens) >= 0
            ):
                # Mixed loaders may label samples by task rather than configured stream.
                # Keep a stream only when every sample has the same dataset label.
                stream = data_batch.get("dataset_name", "unknown")
                if isinstance(stream, (list, tuple)):
                    stream = stream[0] if stream and all(name == stream[0] for name in stream) else "unknown"
                if "task_family" in data_batch or not isinstance(stream, str) or not stream:
                    stream = "unknown"
                key = json.dumps([self._categories, stream, "missing_metadata", "", []])
                self._fallback_counts[key] = [int(samples), int(tokens)]
            else:
                # Do not guess batch size or token counts when totals are unavailable.
                self._unaccounted_batch = True
            return
        self._records = list(data_batch["_dataset_exposure"])

    def on_training_step_batch_end(
        self, model: Any, data_batch: dict[str, Any], output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        self._synchronized_iteration = None
        merge_counts(self.pending, self._fallback_counts)
        self._pending_unaccounted_batches += int(self._unaccounted_batch)
        self._fallback_counts = {}
        self._unaccounted_batch = False
        for record in self._records:
            fields = json.loads(record)
            # Dataloader resume can replay already-packed version-2 records.
            # They have no selection identity; never infer one from row source.
            stream, source, task, tokens = fields[:4]
            selection = fields[4] if len(fields) == 5 else []
            key = json.dumps([self._categories, stream, source, task, selection])
            merge_counts(self.pending, {key: [1, tokens]})
        self._records = []

    def _synchronize(self, iteration: int | None = None) -> None:
        """Reduce integer deltas; exchange UTF-8 names only when the registry grows.

        With an established registry this is one int64 all-reduce, with no
        pickling or rank-zero gather. A report immediately after saving the same
        completed iteration reuses the snapshot without another collective.
        """
        if iteration is not None and iteration == self._synchronized_iteration:
            return
        if not (dist.is_available() and dist.is_initialized()):
            merge_counts(self.counts, self.pending)
            self.unaccounted_batches += self._pending_unaccounted_batches
        else:
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if dist.get_backend() == "nccl"
                else torch.device("cpu")
            )
            known = sorted(self.counts)
            new = sorted(self.pending.keys() - self.counts.keys())
            values = [int(bool(new)), self._pending_unaccounted_batches]
            for key in known:
                values.extend(self.pending.get(key, [0, 0]))
            delta = torch.tensor(values, dtype=torch.int64, device=device)  # [2+2*K]
            dist.all_reduce(delta)  # [2+2*K]
            reduced = delta.cpu().tolist()  # [2+2*K] -> list
            self.unaccounted_batches += reduced[1]
            merge_counts(self.counts, {key: reduced[2 + 2 * i : 4 + 2 * i] for i, key in enumerate(known)})
            if reduced[0]:
                # Names are only exchanged for previously unseen identities. Counts
                # remain int64 tensors, including on ranks with no local samples.
                encoded = json.dumps(new, ensure_ascii=False).encode("utf-8")
                length = torch.tensor([len(encoded)], dtype=torch.int64, device=device)  # [1]
                lengths = [torch.empty_like(length) for _ in range(dist.get_world_size())]  # W x [1]
                dist.all_gather(lengths, length)  # W x [1]
                sizes = [int(item.item()) for item in lengths]
                payload = torch.zeros(max(sizes), dtype=torch.uint8, device=device)  # [L]
                payload[: len(encoded)] = torch.tensor(list(encoded), dtype=torch.uint8, device=device)  # [N]
                received = [torch.empty_like(payload) for _ in sizes]  # W x [L]
                dist.all_gather(received, payload)  # W x [L]
                new_keys: set[str] = set()
                for item, size in zip(received, sizes, strict=True):
                    new_keys.update(json.loads(bytes(item[:size].cpu().tolist()).decode("utf-8")))  # [size] -> bytes
                ordered = sorted(new_keys)
                new_delta = torch.tensor(
                    [self.pending.get(key, [0, 0]) for key in ordered], dtype=torch.int64, device=device
                )  # [N,2]
                dist.all_reduce(new_delta)  # [N,2]
                merge_counts(self.counts, dict(zip(ordered, new_delta.cpu().tolist(), strict=True)))  # [N,2] -> lists
        self.pending = {}
        self._pending_unaccounted_batches = 0
        self._synchronized_iteration = iteration

    def on_save_checkpoint(self, model: Any, state_dict: dict[str, Any]) -> None:
        self._synchronize(state_dict["trainer"].get("iteration"))
        # A single string leaf lets DCP restore a growing registry from old metadata.
        state_dict["trainer"]["dataset_exposure"] = json.dumps(
            {
                "version": 3,
                "start_iteration": self.start_iteration,
                "counts": self.counts,
                "unaccounted_batches": self.unaccounted_batches,
            },
            sort_keys=True,
        )

    def on_load_checkpoint(self, model: Any, state_dict: dict[str, Any]) -> None:
        encoded = state_dict.get("dataset_exposure")
        if encoded is None:
            return
        state = json.loads(encoded)
        if state["version"] not in (2, 3):
            raise ValueError("Dataset exposure supports versions 2 and 3; draft version 1 lost stream history")
        self.unaccounted_batches = state.get("unaccounted_batches", 0)
        self._pending_unaccounted_batches = 0
        self._fallback_counts = {}
        self._unaccounted_batch = False
        self.counts = state["counts"]
        if state["version"] == 2:
            # Keep every historical sample/token, explicitly without a selection.
            # Previously merged configured datasets cannot be split retrospectively.
            self.counts = {json.dumps([*json.loads(key), []]): counts for key, counts in self.counts.items()}
        self.start_iteration = state["start_iteration"]
        self.pending = {}
        self._records = []
        self._synchronized_iteration = None

    def on_training_step_end(
        self, model: Any, data_batch: dict[str, Any], output_batch: Any, loss: Any, iteration: int = 0
    ) -> None:
        if iteration == 0 or iteration % self.every_n:
            return
        self._synchronize(iteration)
        if (dist.is_initialized() and dist.get_rank() != 0) or wandb.run is None:
            return
        metrics: dict[str, float | int] = {
            "dataset_exposure/start_iteration": self.start_iteration or 0,
            "dataset_exposure/unaccounted_batches": self.unaccounted_batches,
        }
        pools: dict[str, list[int]] = {"": [0, 0]}
        streams: dict[str, list[int]] = {}
        leaves: dict[str, list[int]] = {}
        leaf_streams: dict[str, str] = {}
        selections: dict[tuple[str, tuple[str, ...]], list[int]] = {}
        unknown_selections: dict[str, list[int]] = {}
        for key, counts in self.counts.items():
            categories, stream, source, task, selection = json.loads(key)
            category_path = "/".join(quote(name, safe="") for name in categories)
            stream_path = "/".join(filter(None, [category_path, quote(stream, safe="")]))
            prefix = f"dataset_exposure/{stream_path}/{quote(source, safe='')}"
            if task:
                prefix += f"/task/{quote(task, safe='')}"
            # Retain source-level chart history by summing all configured selections.
            merge_counts(leaves, {prefix: counts})
            leaf_streams[prefix] = stream_path
            if not selection:
                merge_counts(unknown_selections, {stream_path: counts})
            for depth in range(1, len(selection) + 1):
                identity = (stream_path, tuple(selection[:depth]))
                total = selections.setdefault(identity, [0, 0])
                total[0] += counts[0]
                total[1] += counts[1]
            merge_counts(streams, {stream_path: counts})
            merge_counts(pools, {"": counts})
            for depth in range(1, len(categories) + 1):
                path = "/".join(quote(name, safe="") for name in categories[:depth])
                merge_counts(pools, {path: counts})

        def add_percentages(prefix: str, counts: list[int], parent: list[int]) -> None:
            for index, name in enumerate(("sample", "token")):
                metrics[f"{prefix}/{name}_share_pct"] = 100.0 * counts[index] / parent[index] if parent[index] else 0.0

        for prefix, counts in leaves.items():
            add_percentages(prefix, counts, streams[leaf_streams[prefix]])
        for (stream_path, selection), counts in selections.items():
            path = "/".join(quote(name, safe="") for name in selection)
            parent = selections[(stream_path, selection[:-1])] if len(selection) > 1 else streams[stream_path]
            add_percentages(f"dataset_exposure_selection/{stream_path}/selection/{path}", counts, parent)
        for stream_path, counts in unknown_selections.items():
            add_percentages(f"dataset_exposure_selection/{stream_path}/unknown_selection", counts, streams[stream_path])
        for namespace, totals in (("dataset_exposure_pool", pools), ("dataset_exposure_stream", streams)):
            for path, counts in totals.items():
                if path:
                    parent_path = path.rpartition("/")[0]
                    add_percentages(f"{namespace}/{path}", counts, pools[parent_path])
        wandb.log(metrics, step=iteration)
