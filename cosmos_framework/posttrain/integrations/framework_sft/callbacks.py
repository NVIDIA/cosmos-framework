# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Bind SFT cursor/continuation identity to framework DCP, plus metrics, clipping, archiving and termination."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.distributed.tensor import DTensor

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.termination import StopOnTermination
from cosmos_framework.posttrain.checkpoint.archive.publisher import archive_checkpoint
from cosmos_framework.posttrain.checkpoint.retention import prune_local_iterations, prune_local_optimizer_state
from cosmos_framework.posttrain.checkpoint.rng import collect_rng_state, restore_rng_state
from cosmos_framework.posttrain.config.rl import continuation_optimizer_identity
from cosmos_framework.posttrain.integrations.framework_sft.data import ReasonerSFTLoader

logger = logging.getLogger(__name__)


def plain_identity(identity: Any) -> dict[str, Any]:
    """The continuation identity as a plain mapping.

    The callback is instantiated from a LazyCall, which hands the identity over as an OmegaConf ``DictConfig``;
    a checkpoint written with that object pickles omegaconf internals and reads back as a non-``dict`` that
    compares equal to a dict but cannot be inspected key by key. Both sides of a comparison therefore pass
    through the same OmegaConf canonical form (tuples become lists, dataclasses become mappings) and come
    back as plain containers, so a freshly computed identity equals its stored copy field by field.
    """
    config = (
        identity
        if isinstance(identity, DictConfig)
        else OmegaConf.create(dict(identity), flags={"allow_objects": True})
    )
    container = OmegaConf.to_container(config, resolve=True)
    if not isinstance(container, dict):
        raise TypeError("Framework SFT continuation identity must be a mapping")
    identity = {str(key): value for key, value in container.items()}
    if isinstance(identity.get("optimizer"), dict):
        # Both sides of a comparison fold the fusedadam implementation spelling the same way, so an identity stored
        # with an explicit `impl` compares equal to the historical `""` form.
        identity["optimizer"] = continuation_optimizer_identity(identity["optimizer"])
    return identity


class SFTStateCallback(Callback):
    checkpoint_component: str = "dataloader"
    loader: ReasonerSFTLoader
    identity: dict[str, Any]
    restored: bool

    def __init__(self, loader: ReasonerSFTLoader, identity: dict[str, Any]) -> None:
        self.loader = loader
        self.identity = plain_identity(identity)
        self.restored = False

    def has_checkpoint_state(self) -> bool:
        return True

    def state_dict(self) -> dict[str, Any]:
        return {"version": 1, "identity": self.identity, "cursor": self.loader.state_dict()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved = state_dict.get("identity")
        if state_dict.get("version") != 1 or saved is None or plain_identity(saved) != self.identity:
            raise ValueError("Framework SFT checkpoint data/objective identity differs")
        self.loader.load_state_dict(state_dict["cursor"])
        self.restored = True

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        if iteration > 0 and not self.restored:
            raise RuntimeError("Framework SFT resume requires its data cursor and identity component")


class SFTCheckpointArchiveCallback(Callback):
    """Archive and prune framework DCP iterations with the existing entry's lifecycle semantics.

    After each successful save (``latest_checkpoint.txt`` already points at it), rank 0 uploads the
    iteration directory to the configured object store and writes its ``.uploaded`` marker, then
    applies retention: optimizer state is removed from iterations beyond the newest ``keep_optim_last``
    and whole iterations beyond the newest ``keep_model_last`` are deleted, never the latest, and with
    an upload configured only directories whose marker names this run's destination (the bucket is
    the archive; the only copy is never deleted). An upload failure is logged and keeps the local
    artifact, as in the existing entry. The upload runs synchronously on rank 0 after the save.
    """

    config: Any
    trainer: Any
    upload: dict[str, str] | None
    keep_model_last: int
    keep_optim_last: int

    def __init__(self, upload: dict[str, str] | None, keep_model_last: int, keep_optim_last: int) -> None:
        if keep_model_last < 0 or keep_optim_last < 0:
            raise ValueError("checkpoint retention counts must be non-negative (0 keeps everything)")
        self.upload = dict(upload) if upload else None
        self.keep_model_last = int(keep_model_last)
        self.keep_optim_last = int(keep_optim_last)

    def checkpoint_root(self) -> str:
        return str(self.trainer.checkpointer.save_dirname)

    def on_save_checkpoint_success(self, iteration: int = 0, elapsed_time: float = 0) -> None:
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        root = self.checkpoint_root()
        iter_dir = os.path.join(root, f"iter_{iteration:09}")
        if self.upload is not None:
            try:
                archive_checkpoint(iter_dir, dict(self.upload))
            except Exception as error:  # noqa: BLE001 - ordinary training archive is best effort
                logger.warning("checkpoint upload of %s failed (%s); keeping the local artifact", iter_dir, error)
        prune_local_optimizer_state(root, self.keep_optim_last, upload=self.upload)
        prune_local_iterations(root, self.keep_model_last, upload=self.upload)


class SFTTerminationCallback(StopOnTermination):
    """End training at the step boundary after a termination trigger, with the existing entry's emergency-save semantics.

    A thin adapter over the framework's :class:`StopOnTermination`: the watch is polled every optimizer step
    (``check_every_n=1``, the sentinel ``$SLURM_LOG_DIR/SIGUSR1_RECEIVED`` or a trapped SIGUSR1/SIGTERM -- posttrain's
    signal set, the framework defaults to SIGUSR1 alone -- all-reduced so every rank decides identically). On a trigger
    the trainer's horizon is shortened to the current iteration, so the loop exits before fetching another batch and
    the trainer's end-of-training save writes the full checkpoint of this step unless the cadence save already
    produced one (the framework callback saves it itself otherwise) -- the existing entry's ``save_emergency`` rule.
    The run then finishes normally (exit 0, ``exit_code=None``: the framework's 75 is not this entry's contract) and
    ``run()`` reports ``preempted``; the unchanged command with ``rl.resume=auto`` continues from that checkpoint after
    requeue. A validation pass due at the same boundary is skipped: the grace period belongs to the save, as in the
    existing entry's validation boundary, which also defers validation when stopping.
    """

    config: Any
    trainer: Any

    def __init__(self, sentinel: str | None = None) -> None:
        super().__init__(sentinel=sentinel, signals=("SIGUSR1", "SIGTERM"), check_every_n=1, exit_code=None)
        self.sentinel = sentinel

    @property
    def reason(self) -> str | None:
        """The trigger that ended training, or ``None`` (the existing entry's name for the framework's ``stop_reason``)."""
        return self.stop_reason

    @property
    def stopped_at(self) -> int | None:
        return self.stop_iteration

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        already_stopped = self.stop_reason is not None
        super().on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)
        if already_stopped:
            return
        if self.stop_reason is None:
            # The shared callback records no stop when the trigger lands on the final configured step (the loop is
            # ending anyway). The former posttrain callback still recorded the reason there and skipped the validation
            # due at that boundary, so the grace period went to the final save: keep that. The agreement is repeated
            # (every rank alike, the shared callback discarded its result), and the horizon is already at its end.
            if self.watch is None or iteration < self.trainer.max_iterations:
                return
            local_reason = self.watch.local_reason()
            triggered, _ = self._agree(local_reason is not None, self._stride())
            if not triggered:
                return
            self.stop_reason = local_reason or "peer rank signaled"
            self.stop_iteration = iteration
            self._write_record(iteration, "preempted")
        self._skip_pending_validation()
        logger.warning(
            "termination trigger (%s) at iteration %d: saving and exiting for requeue", self.stop_reason, iteration
        )

    def _write_record(self, iteration: int, status: str) -> None:
        # The existing entry reports `preempted` through `run()`'s summary; the framework's `termination.json` is
        # written as well when the trainer config carries a job path (a bare test trainer has none).
        if getattr(self, "config", None) is None:
            return
        super()._write_record(iteration, status)

    def _skip_pending_validation(self) -> None:
        """Keep the trainer from starting a validation pass between this hook and its final save.

        The loop gates validation on ``config.trainer.run_validation`` right after this hook; a long pass could
        exhaust the scheduler's grace period and lose the unsaved step. The flag is flipped on the trainer's own
        config (the entry never freezes it); a frozen config falls back to replacing the bound ``validate``.
        """
        trainer_config = getattr(self.trainer.config, "trainer", None)
        try:
            trainer_config.run_validation = False
            return
        except (AttributeError, TypeError, dataclasses.FrozenInstanceError):
            pass
        self.trainer.validate = lambda *args, **kwargs: logger.info("validation skipped: termination pending")

    @classmethod
    def installed(cls, trainer: Any) -> SFTTerminationCallback:
        """The instance the trainer's callback group built from the recipe configuration."""
        for candidate in trainer.callbacks._callbacks:
            if isinstance(candidate, cls):
                return candidate
        raise RuntimeError("Framework SFT trainer has no termination callback")


class SFTMetricsCallback(Callback):
    config: Any
    trainer: Any
    max_grad_norm: float
    grad_norm: float | None
    training_totals: torch.Tensor | None
    validation_totals: torch.Tensor | None
    validation_rng: dict[int, dict[str, Any]] | None

    def __init__(self, max_grad_norm: float) -> None:
        self.max_grad_norm = max_grad_norm
        self.grad_norm: float | None = None
        self.training_totals: torch.Tensor | None = None
        self.validation_totals: torch.Tensor | None = None
        self.validation_rng: dict[int, dict[str, Any]] | None = None

    def on_before_optimizer_step(
        self, model: Any, optimizer: Any, scheduler: Any, grad_scaler: Any, iteration: int = 0
    ) -> None:
        parameters = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
        maximum = self.max_grad_norm if self.max_grad_norm > 0 else float("inf")
        norm = torch.nn.utils.clip_grad_norm_(parameters, maximum, error_if_nonfinite=False)
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()
        self._require_finite(norm, "gradient norm")
        self.grad_norm = float(norm)

    @staticmethod
    def _require_finite(value: torch.Tensor, name: str) -> None:
        finite = torch.isfinite(value.detach()).all().to(dtype=torch.int32)
        if dist.is_initialized():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not bool(finite):
            raise FloatingPointError(f"Framework SFT nonfinite {name}; optimizer update refused")

    def on_before_backward(self, model: Any, loss: torch.Tensor, iteration: int = 0) -> None:
        self._require_finite(loss, "loss")

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        numerator = output_batch["per_sample_objective_numerator"].detach().sum()
        denominator = output_batch["per_sample_objective_weight"].detach().sum()
        world = dist.get_world_size() if dist.is_initialized() else 1
        auxiliary = output_batch.get("aux_loss", torch.zeros_like(numerator)).detach()
        auxiliary_numerator = auxiliary * output_batch["global_objective_weight"] / world
        totals = torch.stack((numerator, denominator, auxiliary_numerator)).double()
        self.training_totals = totals if self.training_totals is None else self.training_totals + totals

    def _write(self, row: dict[str, Any]) -> None:
        if not dist.is_initialized() or dist.get_rank() == 0:
            path = Path(self.config.job.path_local) / "metrics.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.training_totals is None:
            raise RuntimeError("SFT update has no accumulated objective statistics")
        totals, self.training_totals = self.training_totals, None
        if dist.is_initialized():
            dist.all_reduce(totals)
        numerator, denominator, auxiliary = totals.tolist()
        divisor = max(denominator, 1.0)
        self._write(
            {
                "step": iteration,
                "objective": (numerator + auxiliary) / divisor,
                "ce_loss": numerator / divisor,
                "aux_loss": auxiliary / divisor,
                "grad_norm": self.grad_norm,
            }
        )

    def on_validation_start(self, model: Any, dataloader_val: Any, iteration: int = 0) -> None:
        self.validation_totals = None
        self.validation_rng = collect_rng_state()

    def on_validation_step_end(
        self,
        model: Any,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        totals = torch.stack([output_batch["val_token_ce_sum"], output_batch["val_n_valid_tokens"]]).double()
        self.validation_totals = totals if self.validation_totals is None else self.validation_totals + totals

    def on_validation_end(self, model: Any, iteration: int = 0) -> None:
        if self.validation_rng is not None:
            restore_rng_state(self.validation_rng)
            self.validation_rng = None
        if self.validation_totals is not None:
            if dist.is_initialized():
                dist.all_reduce(self.validation_totals)
            numerator, denominator = self.validation_totals.tolist()
            if denominator <= 0:
                raise RuntimeError("SFT validation contains no supervised tokens")
            self._write({"step": iteration, "val/loss_avg": numerator / denominator, "val/tokens": denominator})
