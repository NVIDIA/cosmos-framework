# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import json
import os
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.callbacks.base import Callback
from cosmos_framework.datasets.generator.lance.offline_pack_resume import (
    pack_cursor_fingerprint_matches,
)
from cosmos_framework.datasets.generator.lance.resume_state import (
    LANCE_VLM_RESUME_FORMAT as LANCE_VLM_RESUME_FORMAT,
)
from cosmos_framework.datasets.generator.lance.resume_state import (
    LANCE_VLM_RESUME_STATE_KEY as LANCE_VLM_RESUME_STATE_KEY,
)
from cosmos_framework.datasets.generator.lance.resume_state import (
    LANCE_VLM_RESUME_WORKER_ENV_PREFIX as LANCE_VLM_RESUME_WORKER_ENV_PREFIX,
)
from cosmos_framework.datasets.generator.lance.resume_state import (
    LANCE_VLM_VAL_RESUME_BATCH_COUNT_ENV as LANCE_VLM_VAL_RESUME_BATCH_COUNT_ENV,
)
from cosmos_framework.datasets.generator.lance.resume_state import (
    LANCE_VLM_VAL_RESUME_WORKER_ENV_PREFIX as LANCE_VLM_VAL_RESUME_WORKER_ENV_PREFIX,
)
from cosmos_framework.datasets.generator.lance.resume_state import (
    lance_resume_worker_env_prefix as lance_resume_worker_env_prefix,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.trainer import persistent_validation_enabled

VAL_STATE_KEY = "val"
_STATE_LABELS = {"train": "dataloader", "val": "validation dataloader"}


def _cursor_int(value: Any, field: str) -> int:
    # Cursor values are emitted from integer tensors and restored as signed int64.
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"{field} must be a non-negative 64-bit integer")
    return value


def _resume_workers(workers: dict[Any, Any]) -> dict[int, Any]:
    """Accept integer IDs and their decimal JSON keys without aliasing workers."""
    if not isinstance(workers, dict):
        raise TypeError("Checkpoint worker state must be a dictionary")
    result = {}
    for key, state in workers.items():
        worker = int(key) if isinstance(key, str) and key.isascii() and key.isdecimal() and len(key) <= 19 else key
        worker = _cursor_int(worker, "worker_id")
        if isinstance(key, str) and str(worker) != key:
            raise ValueError("Worker IDs must use canonical decimal keys")
        if worker in result:
            raise ValueError(f"Duplicate worker ID {worker}")
        if not isinstance(state, dict):
            raise ValueError(f"Invalid resume state for worker {worker}")
        result[worker] = state
    return result


def _publish_resume_environment(
    environ: MutableMapping[str, str], updates: dict[str, str], previous_keys: set[str]
) -> None:
    """Update only this callback's keys, rolling back a failed environment write."""
    previous = {key: environ.get(key) for key in previous_keys.union(updates)}
    try:
        environ.update(updates)
        for key in previous_keys.difference(updates):
            environ.pop(key, None)
    except (OSError, ValueError):
        for key, value in previous.items():
            if value is None:
                environ.pop(key, None)
            elif environ.get(key) != value:
                environ[key] = value
        raise


def no_replace_resume_env_names(split: str, worker_id: int) -> tuple[str, str]:
    """Return the env vars that carry one worker's last consumed (epoch, index) for a split."""
    prefix = "NSL_STATE_WORKER" if split == "train" else "NSL_STATE_VAL_WORKER"
    return f"{prefix}_{worker_id}_EPOCH", f"{prefix}_{worker_id}_INDEX"


@dataclass
class NoReplaceShardlistState:
    epoch: int = 0
    index: int = 0


class DataLoaderStateCallback(Callback):
    checkpoint_component: str = "dataloader"

    def __init__(
        self,
        distributor_type: str | None = None,
    ) -> None:
        super().__init__()
        self.distributor_type = distributor_type
        self.config: Any = None
        self.state: dict[int, NoReplaceShardlistState] = {}
        self.val_state: dict[int, NoReplaceShardlistState] = {}
        self.lance_state: dict[int, dict[str, Any]] = {}
        self.val_lance_state: dict[int, dict[str, Any]] = {}
        self.val_lance_batches: int = 0
        self.last_validation_iteration: int | None = None
        self._pending_lance_state: dict[str, Any] | list[dict[str, Any]] | None = None
        self._pending_val_lance_state: dict[str, Any] | None = None
        self._resume_env_keys: set[str] = set()
        self.verbose = True

    def _tracks_validation(self) -> bool:
        """Validation cursors only carry over when the trainer keeps one validation iterator alive."""
        return (
            self.distributor_type == "no_replace"
            and self.config is not None
            and persistent_validation_enabled(self.config.trainer)
        )

    def on_training_step_batch_start(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        iteration: int = 0,
    ) -> None:
        """Capture and remove the Lance worker cursor for no-replacement sampling."""
        del model, iteration
        if self.distributor_type != "no_replace":
            return
        lance_state = data_batch.pop(LANCE_VLM_RESUME_STATE_KEY, None)
        if lance_state is not None and not isinstance(lance_state, dict):
            if (
                not isinstance(lance_state, list)
                or not lance_state
                or not all(isinstance(x, dict) for x in lance_state)
            ):
                raise TypeError(f"{LANCE_VLM_RESUME_STATE_KEY} must be a dict or a non-empty list of cursor dicts.")
        self._pending_lance_state = lance_state

    @staticmethod
    def _validate_lance_cursor(update: dict[str, Any]) -> None:
        if update.get("format") != LANCE_VLM_RESUME_FORMAT:
            raise ValueError(f"Unsupported Lance VLM resume state format {update.get('format')!r}.")
        _cursor_int(update.get("worker_id"), "worker_id")
        _cursor_int(update.get("draw_count"), "draw_count")
        fingerprint = update.get("fingerprint")
        source_cursors = update.get("source_cursors")
        source_drops = update.get("source_drops")
        pool = update.get("pool")
        if not isinstance(fingerprint, str) or not fingerprint or not isinstance(source_cursors, dict):
            raise TypeError("Lance VLM resume fingerprint must be non-empty and source_cursors must be a dictionary.")
        if any(
            not isinstance(name, str) or type(cursor) is not int or not 0 <= cursor < 2**63
            for name, cursor in source_cursors.items()
        ):
            raise ValueError("Lance VLM source cursors must map source names to non-negative integers.")
        if not isinstance(source_drops, dict) or any(
            not isinstance(name, str) or type(count) is not int or not 0 <= count < 2**63
            for name, count in source_drops.items()
        ):
            raise ValueError("Lance VLM source drops must map names to non-negative counts")
        if not isinstance(pool, list) or any(
            not isinstance(entry, list)
            or len(entry) != 5
            or not isinstance(entry[0], str)
            or any(type(value) is not int or not 0 <= value < 2**63 for value in entry[1:])
            or entry[4] < 1
            for entry in pool
        ):
            raise ValueError("Lance VLM pool entries must contain source, group, epoch, position and source cursor")

    def _update_lance_state(self, update: dict[str, Any], split: str = "train") -> None:
        self._validate_lance_cursor(update)
        worker_id = update["worker_id"]
        draw_count = update["draw_count"]
        fingerprint = update["fingerprint"]
        source_cursors = update["source_cursors"]
        source_drops = update["source_drops"]
        pool = update["pool"]
        states = self.lance_state if split == "train" else self.val_lance_state
        saved = states.get(worker_id)
        previous_current = saved["current"] if saved is not None else None
        if previous_current is not None:
            # Offline loaders may migrate a validated strict cursor to runtime opt-in.
            # Subsequent checkpoints retain only the new fingerprint.
            if not pack_cursor_fingerprint_matches(
                previous_current["fingerprint"], fingerprint, update.get("strict_fingerprint")
            ):
                raise ValueError(f"Lance VLM resume identity changed for worker {worker_id}.")
            if draw_count < previous_current["draw_count"]:
                raise ValueError(f"Lance VLM draw count moved backwards for worker {worker_id}.")
            previous_cursors = previous_current["source_cursors"]
            for source_name, cursor in source_cursors.items():
                previous_cursor = previous_cursors.get(source_name)
                if previous_cursor is not None and cursor < previous_cursor:
                    raise ValueError(f"Lance VLM source cursor {source_name!r} moved backwards for worker {worker_id}.")
            merged_cursors = {**previous_cursors, **source_cursors}
            previous_drops = previous_current["source_drops"]
            if any(count < previous_drops.get(name, 0) for name, count in source_drops.items()):
                raise ValueError("Lance VLM source drop count moved backwards")
            merged_drops = {**previous_drops, **source_drops}
        else:
            merged_cursors = dict(source_cursors)
            merged_drops = dict(source_drops)
        current = {
            "format": LANCE_VLM_RESUME_FORMAT,
            "worker_id": worker_id,
            "draw_count": draw_count,
            "fingerprint": fingerprint,
            "source_cursors": merged_cursors,
            "source_drops": merged_drops,
            "pool": pool,
        }
        states[worker_id] = {"previous": previous_current, "current": current}

    @staticmethod
    def _update_state_from_batch(
        state: dict[int, NoReplaceShardlistState], data_batch: dict[str, torch.Tensor]
    ) -> None:
        worker_ids = data_batch["sample_worker_id"].tolist()  # [B]
        epochs = data_batch["sample_epoch"].tolist()  # [B]
        indices = data_batch["sample_index"].tolist()  # [B]
        for worker_id, epoch, index in zip(worker_ids, epochs, indices, strict=True):
            if worker_id not in state:
                state[worker_id] = NoReplaceShardlistState(epoch=epoch, index=index)

            elif state[worker_id].epoch < epoch or (state[worker_id].index < index and state[worker_id].epoch == epoch):
                state[worker_id] = NoReplaceShardlistState(epoch=epoch, index=index)

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.distributor_type == "no_replace":
            if self._pending_lance_state is not None:
                updates = self._pending_lance_state
                for update in updates if isinstance(updates, list) else [updates]:
                    self._update_lance_state(update)
                self._pending_lance_state = None
            else:
                self._update_state_from_batch(self.state, data_batch)

    def on_training_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.distributor_type == "no_replace":
            if self.verbose:
                if iteration % self.config.trainer.logging_iter == 0:
                    msg = "\n"
                    if self.lance_state:
                        for worker_id, state_pair in self.lance_state.items():
                            msg += f"worker {worker_id}: draw_count={state_pair['current']['draw_count']}\n"
                    else:
                        for wid, state in self.state.items():
                            msg += f"worker {wid}: epoch={state.epoch}, index={state.index}\n"
                    log.info(msg)

    def on_validation_step_start(
        self,
        model: PipelineBase,
        data_batch: dict[str, Any],
        iteration: int = 0,
    ) -> None:
        if self.distributor_type != "no_replace":
            return
        lance_state = data_batch.pop(LANCE_VLM_RESUME_STATE_KEY, None)
        if lance_state is not None and not isinstance(lance_state, dict):
            raise TypeError(f"{LANCE_VLM_RESUME_STATE_KEY} must be a dict, got {type(lance_state).__name__}.")
        self._pending_val_lance_state = lance_state if self._tracks_validation() else None

    def on_validation_step_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not self._tracks_validation():
            return
        # Lance batches carry a group-schedule cursor instead of a shardlist cursor.
        if self._pending_val_lance_state is not None:
            self._update_lance_state(self._pending_val_lance_state, "val")
            self.val_lance_batches += 1
            self._pending_val_lance_state = None
        elif "sample_worker_id" in data_batch:
            self._update_state_from_batch(self.val_state, data_batch)

    def on_validation_end(self, model: PipelineBase, iteration: int = 0) -> None:
        if self._tracks_validation():
            self.last_validation_iteration = iteration

    def has_checkpoint_state(self) -> bool:
        return self.distributor_type == "no_replace"

    def state_dict(self) -> dict[Any, Any]:
        if self.distributor_type != "no_replace":
            return {}

        state_dict: dict[Any, Any] = {}
        if self.lance_state:
            state_dict.update({"format": LANCE_VLM_RESUME_FORMAT, "workers": self.lance_state})
        else:
            state_dict.update(self._save_shardlist_state(self.state, "train"))
        if self.val_lance_state:
            state_dict[VAL_STATE_KEY] = {
                "format": LANCE_VLM_RESUME_FORMAT,
                "workers": self.val_lance_state,
                "batch_count": self.val_lance_batches,
            }
        elif self.val_state:
            state_dict[VAL_STATE_KEY] = self._save_shardlist_state(self.val_state, "val")
        if VAL_STATE_KEY in state_dict and self.last_validation_iteration is not None:
            state_dict[VAL_STATE_KEY]["last_validation_iteration"] = self.last_validation_iteration
        return state_dict

    def load_state_dict(self, state_dict: dict[Any, Any]) -> None:
        if self.distributor_type != "no_replace":
            return

        if not isinstance(state_dict, dict):
            raise TypeError("Dataloader state must be a dictionary")

        # Validate both splits before publishing any cursor to workers or the trainer.
        environment: dict[str, str] = {}
        state_dict = dict(state_dict)
        val = state_dict.pop(VAL_STATE_KEY, None)
        if val is not None and not isinstance(val, dict):
            raise TypeError("Validation dataloader state must be a dictionary")

        train_lance: dict[int, dict[str, Any]] = {}
        train_shards: dict[int, NoReplaceShardlistState] = {}
        val_lance: dict[int, dict[str, Any]] = {}
        val_shards: dict[int, NoReplaceShardlistState] = {}
        iteration = None
        batch_count = 0
        if state_dict.get("format") == LANCE_VLM_RESUME_FORMAT:
            train_lance = self._load_lance_state(state_dict, "train", environment)
        elif "format" in state_dict:
            raise ValueError(f"Unsupported sampler state {state_dict['format']!r}; finite sampling requires a new run")
        else:
            train_shards = self._load_shardlist_state(state_dict, "train", environment)

        tracks_validation = self._tracks_validation()
        if val is not None and tracks_validation:
            val = val.copy()
            iteration = val.pop("last_validation_iteration", None)
            if iteration is not None:
                _cursor_int(iteration, "last_validation_iteration")
            if val.get("format") == LANCE_VLM_RESUME_FORMAT:
                batch_count = _cursor_int(val.get("batch_count"), "batch_count")
                val_lance = self._load_lance_state(val, "val", environment)
                environment[LANCE_VLM_VAL_RESUME_BATCH_COUNT_ENV] = str(batch_count)
            elif "format" in val:
                raise ValueError(f"Unsupported validation sampler state {val['format']!r}")
            else:
                val_shards = self._load_shardlist_state(val, "val", environment)

        _publish_resume_environment(os.environ, environment, self._resume_env_keys)
        self._resume_env_keys = set(environment)
        self.state, self.lance_state = train_shards, train_lance
        self.val_state, self.val_lance_state = val_shards, val_lance
        self.val_lance_batches = batch_count
        self.last_validation_iteration = iteration
        trainer = getattr(self, "trainer", None)
        if trainer is not None and tracks_validation:
            trainer.last_validation_iteration = iteration

        if val is None and tracks_validation and train_lance:
            log.warning("Checkpoint has no validation dataloader state; validation will start from epoch zero")
        elif val is not None and not tracks_validation:
            log.info("Ignoring validation dataloader state because the validation iterator is not persistent")
        for split, shards, lance in (("train", train_shards, train_lance), ("val", val_shards, val_lance)):
            for worker_id, shard in shards.items():
                log.info(
                    f"Loaded no replace {_STATE_LABELS[split]} state for worker {worker_id}: epoch={shard.epoch}, index={shard.index}"
                )
            for worker_id, pair in lance.items():
                log.info(
                    f"Loaded Lance VLM {_STATE_LABELS[split]} state for worker {worker_id}: draw_count={pair['current']['draw_count']}"
                )

    @staticmethod
    def _load_lance_state(
        state_dict: dict[str, Any], split: str, environment: dict[str, str]
    ) -> dict[int, dict[str, Any]]:
        workers = state_dict.get("workers")
        if not isinstance(workers, dict):
            raise TypeError("Lance VLM checkpoint workers state must be a dictionary.")
        states: dict[int, dict[str, Any]] = {}
        prefix = lance_resume_worker_env_prefix(split)
        for worker_id, raw_pair in _resume_workers(workers).items():
            pair: dict[str, Any] = {"previous": None}
            for name in ("current", "previous"):
                cursor = raw_pair.get(name)
                if name == "previous" and cursor is None:
                    continue
                if not isinstance(cursor, dict) or cursor.get("worker_id") != worker_id:
                    raise ValueError(f"Invalid Lance VLM resume state for worker {worker_id}.")
                # Legacy offline packs have one source and no dynamic pool.
                # Validate a copy so restoring never changes the checkpoint.
                sources = cursor.get("source_cursors")
                if "pool" not in cursor and isinstance(sources, dict) and len(sources) == 1:
                    cursor = {**cursor, "pool": []}
                DataLoaderStateCallback._validate_lance_cursor(cursor)
                pair[name] = {
                    key: cursor[key]
                    for key in (
                        "format",
                        "worker_id",
                        "fingerprint",
                        "draw_count",
                        "source_cursors",
                        "source_drops",
                        "pool",
                    )
                }
            states[worker_id] = pair
            key = f"{prefix}{worker_id}"
            value = json.dumps(pair, separators=(",", ":"), sort_keys=True, allow_nan=False)
            # Use a conservative 128 KiB budget per worker, including '=' and NUL.
            # json.dumps uses ASCII escapes, so character and byte counts agree.
            if len(key) + len(value) + 2 > 128 * 1024:
                raise ValueError(f"Lance VLM resume state for worker {worker_id} exceeds the environment limit")
            environment[key] = value
        return states

    @staticmethod
    def _save_shardlist_state(state: dict[int, NoReplaceShardlistState], split: str) -> dict[int, dict[str, int]]:
        state_dict: dict[int, dict[str, int]] = {}
        for worker_id, per_worker_state in state.items():
            state_dict[worker_id] = {"epoch": per_worker_state.epoch, "index": per_worker_state.index}
            log.info(
                f"Saved {_STATE_LABELS[split]} state for worker {worker_id}: "
                f"epoch={per_worker_state.epoch}, index={per_worker_state.index}"
            )
        return state_dict

    @staticmethod
    def _load_shardlist_state(
        state_dict: dict[Any, Any], split: str, environment: dict[str, str]
    ) -> dict[int, NoReplaceShardlistState]:
        """Restore per-worker cursors and export them to the split's dataloader workers, which start after loading."""
        state: dict[int, NoReplaceShardlistState] = {}
        for worker_id, per_worker_state in _resume_workers(state_dict).items():
            epoch = _cursor_int(per_worker_state.get("epoch"), "epoch")
            index = _cursor_int(per_worker_state.get("index"), "index")
            state[worker_id] = NoReplaceShardlistState(epoch=epoch, index=index)
            epoch_env, index_env = no_replace_resume_env_names(split, worker_id)
            environment[epoch_env] = str(epoch)
            environment[index_env] = str(index)
        return state
