# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Synchronous, same-world-size DCP restart for embedded Diffusers training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.state_dict_saver import save as dcp_save

from cosmos_framework.checkpoint.safe_dcp import SafeFileSystemReader, SafeLoadPlanner
from cosmos_framework.parallelism import context
from cosmos_framework.trainer.optimizer_state import eager_init_optimizer_state
from cosmos_framework.trainer.pipelines.diffusers.pipeline import DiffusersPipeline

if TYPE_CHECKING:
    from cosmos_framework.trainer.trainer import Trainer


_MANIFEST = "diffusers.json"


def _checkpoint_metadata(operation: Callable[[], Any]) -> Any:
    """Run small manifest operations once and propagate failures before the next collective."""
    if context.get_world_size() == 1:
        return operation()
    value = error = None
    if context.get_rank() == 0:
        try:
            value = operation()
        except Exception as exc:  # noqa: BLE001 - peers must not enter DCP while the writer raises
            error = (type(exc).__name__, str(exc))
    value, error = context.broadcast_object((value, error), src=0)
    if error:
        kind, detail = error
        exceptions = {
            "ValueError": ValueError,
            "FileExistsError": FileExistsError,
            "FileNotFoundError": FileNotFoundError,
        }
        raise exceptions.get(kind, RuntimeError)(detail)
    return value


def _contract(
    trainer: Trainer, directory: Path, model_id: str, *, saving: bool, sample_cursor: int = 0
) -> dict[str, Any]:
    pipeline = trainer.executor.pipeline
    if not isinstance(pipeline, DiffusersPipeline) or not isinstance(trainer.optimizer, torch.optim.AdamW):
        raise TypeError("Expected the embedded Diffusers Trainer with AdamW")
    spec = pipeline.runtime.spec
    # A parameter's trainability is part of the optimizer mapping, even for identical shapes.
    layout = [(name, list(p.shape), str(p.dtype), p.requires_grad) for name, p in pipeline.named_parameters()]
    contract = {
        "version": 4,
        "training_recipe": getattr(spec, "training_recipe", None),
        "max_grad_norm": pipeline.config.max_grad_norm,
        # The scheduler changes lr during training. Match its immutable starting recipe
        # before DCP can overwrite the caller's optimizer groups or scheduler state.
        "adamw": [
            {
                "initial_lr": group["initial_lr"],
                "betas": list(group["betas"]),
                "eps": group["eps"],
                "weight_decay": group["weight_decay"],
                "amsgrad": group["amsgrad"],
                "maximize": group["maximize"],
                "foreach": group["foreach"],
                "fused": group["fused"],
            }
            for group in trainer.optimizer.param_groups
        ],
        "snapshot_sha256": getattr(spec, "snapshot_digest", None),
        "model_id": model_id,
        "stage": spec.stage,
        "task": getattr(spec, "task", "text-to-image"),
        "dtype": str(getattr(spec, "dtype", torch.float32)),
        "device": spec.device.type,
        "world_size": context.get_world_size(),
        "grad_accum_iter": trainer.config.trainer.grad_accum_iter,
        "layout": hashlib.sha256(json.dumps(layout).encode()).hexdigest(),
        "scheduler": type(trainer.scheduler).__name__,
    }
    # All ranks must agree before entering DCP. A rank-local invalid cursor or partial
    # update must not strand peers in a collective. Cursor values may differ by rank.
    receipt = trainer.last_step_receipt
    failed = receipt is not None and receipt.outcome == "failed" and receipt.update_started
    valid_cursor = type(sample_cursor) is int and sample_cursor >= 0
    local = (
        contract,
        str(directory.absolute()),
        saving,
        trainer.iteration,
        trainer.optimizer_steps,
        trainer.grad_accum_iter,
        failed,
        valid_cursor,
    )
    if context.get_world_size() > 1 and any(peer != local for peer in context.all_gather_object(local)):
        raise ValueError("All ranks must agree on checkpoint configuration and update boundary")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must identify the pinned snapshot including frozen components")
    if not valid_cursor:
        raise ValueError("sample_cursor must be a nonnegative integer")
    if failed or trainer.grad_accum_iter or (saving and trainer.optimizer_steps < 1):
        raise RuntimeError("Checkpointing requires a completed optimizer step and no partial accumulation")
    return contract


def _state(trainer: Trainer, sample_cursor: int) -> dict[str, Any]:
    # AdamW allocates moments lazily. DCP needs every slot in the destination tree even
    # before the fresh trainer's first step. CF allocates them without a synthetic update.
    eager_init_optimizer_state(trainer.optimizer, "diffusers")
    # CF captures the current device's RNG. Single-process callers may target another GPU.
    with torch.cuda.device_of(next(trainer.executor.pipeline.parameters())):
        state = trainer.capture_training_state()
    # DCP deduplicates replicated leaves. Give each rank's small CPU RNG state and
    # data position a distinct key, with the same tree on every rank.
    local = {"rng": state["trainer"].pop("rng"), "cursor": sample_cursor}
    workers = context.all_gather_object(local) if context.get_world_size() > 1 else [local]
    state["workers"] = {str(rank): values for rank, values in enumerate(workers)}
    return state


def save_training_checkpoint(trainer: Trainer, path: str | Path, *, sample_cursor: int, model_id: str) -> None:
    """Collectively save one applied step in a new or empty shared directory.

    Pass a pinned snapshot identity (e.g. repo@commit or a manifest digest) for the
    frozen encoders and the worker-local index of the next sample in a replayable stream.
    """
    directory = Path(path)
    manifest = _contract(trainer, directory, model_id, saving=True, sample_cursor=sample_cursor)
    manifest.update(iteration=trainer.iteration, optimizer_steps=trainer.optimizer_steps)
    pending = directory / ".diffusers.pending"

    def reserve() -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if next(directory.iterdir(), None) is not None:
            raise FileExistsError(f"Refusing to overwrite checkpoint directory {directory}")
        with pending.open("x", encoding="utf-8") as f:
            json.dump(manifest, f)

    _checkpoint_metadata(reserve)
    dcp_save(_state(trainer, sample_cursor), checkpoint_id=directory)

    # Publish only after the final DCP metadata is durable. Failed saves are not resumable.
    def publish() -> None:
        pending.rename(directory / _MANIFEST)

    _checkpoint_metadata(publish)


def load_training_checkpoint(trainer: Trainer, path: str | Path, *, model_id: str) -> int:
    """Restore into the same recipe and return the next sample index for the calling rank.

    The caller rebuilds the frozen snapshot and the same deterministic data stream.
    As DCP populates live storage, discard the trainer if a shard fails to load.
    """
    directory = Path(path)
    expected = _contract(trainer, directory, model_id, saving=False)

    def read_manifest() -> tuple[int, int]:
        if (directory / ".diffusers.pending").exists():
            raise ValueError("Incomplete Diffusers checkpoint")
        saved = json.loads((directory / _MANIFEST).read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            raise ValueError("Invalid Diffusers checkpoint manifest")
        iteration, steps = saved.pop("iteration", None), saved.pop("optimizer_steps", None)
        if saved.get("version") != expected["version"]:
            raise ValueError(
                "Incompatible Diffusers checkpoint version, expected v4 with training and optimizer recipes"
            )
        if saved.get("adamw") != expected["adamw"]:
            raise ValueError("Incompatible AdamW recipe, check the initial learning rate and optimizer settings")
        if saved != expected:
            raise ValueError("Incompatible Diffusers checkpoint configuration or frozen model_id")
        if type(iteration) is not int or type(steps) is not int or not 0 < steps <= iteration:
            raise ValueError("Invalid checkpoint clocks")
        return iteration, steps

    clocks = _checkpoint_metadata(read_manifest)
    state = _state(trainer, 0)
    dcp_load(state, storage_reader=SafeFileSystemReader(directory), planner=SafeLoadPlanner())
    control = state["trainer"]
    if (control["iteration"], control["optimizer_steps"]) != clocks:
        raise ValueError("DCP trainer clocks do not match the checkpoint manifest")
    workers = state.pop("workers")
    for item in workers.values():
        if type(item["cursor"]) is not int or item["cursor"] < 0:
            raise ValueError("Invalid checkpoint sample cursor")
    worker = workers[str(context.get_rank())]
    control["rng"] = worker["rng"]
    with torch.cuda.device_of(next(trainer.executor.pipeline.parameters())):
        trainer.restore_training_state(state, strict=True)
    return worker["cursor"]
