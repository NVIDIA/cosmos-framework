# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Megatron's offline-KD report and resume check; added automatically to every reasoner run (inert without KD).

Each step's ``offline_kd_metric_sums`` are summed over its microbatches and WORLD and divided (Megatron's
``[sum, count]`` report entries); a log line averages those per-step values over the logging window, as
Megatron's ``training_log``. The KD settings ride in the checkpoint's trainer state as one JSON string (restored by
``checkpoint.dcp`` like ``dataset_exposure``); a resume with other settings, KD on -> off included, stops unless
``kd_change_at_resume`` names the reason (Megatron ``kd_recipe`` check 5). The settings carry the teacher's content
identifier (``teacher_identity``) when the KD loader's cache records one, so another teacher of the same plan stops a
resume and a relocated copy does not. Without KD the callback only does that check.
A warm start that loads only the weights is not checked.
"""

import contextlib
import inspect
import json
from typing import Any

import torch
import torch.distributed as dist
import wandb
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.contracts.offline_kd import (
    METRIC_SUMS,
    STATE_KEY,
    OfflineKDConfig,
    offline_kd_config,
    reduce_metric_sums,
    resume_changes,
)
from cosmos_framework.datasets.reasoner.pack_plan_teacher import (
    build_pack_plan_kd_dataloader,
    teacher_identity,
)
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.logging import log


class OfflineKDMetrics(Callback):
    """Console and W&B ``kd/*`` metrics every ``logging_iter`` steps, and the resume check."""

    def __init__(self) -> None:
        self._step: torch.Tensor | None = None
        self._window: dict[str, float] = {}
        self._steps = 0
        self._teacher: tuple[str | None, str] | None = None  # (identifier, root named in the message), read once

    def _kd(self) -> OfflineKDConfig | None:
        return offline_kd_config(self.config.model.config.policy)

    def _teacher_info(self) -> tuple[str | None, str]:
        """(identifier, root named in a stop) of the KD loader's teacher, read once per rank and logged."""
        if self._teacher is None:
            loader = getattr(self.config, "dataloader_train", None)
            if _is_kd_loader(loader):
                root = loader.get("teacher_root")
                identity = teacher_identity(loader.get("plan_dir"), root)
                self._teacher = (identity, root or "the plan's declared root")
                if distributed.is_rank0():
                    if identity is None:
                        log.warning("[offline-kd] the teacher cache records no row-file digests: a resume will not "
                                    "detect a different teacher")  # fmt: skip
                    else:
                        log.info(f"[offline-kd] teacher identity {identity} ({self._teacher[1]})")
            else:
                self._teacher = (None, "")
        return self._teacher

    def _settings(self, kd: OfflineKDConfig) -> dict[str, Any]:
        """The KD settings with the teacher identifier of the KD loader's root (None without a KD loader or digests)."""
        return kd.settings() | {"teacher": self._teacher_info()[0]}

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        if self._kd() is not None:  # read at start-up on every rank, not first at a checkpoint save hours later
            self._teacher_info()

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        sums = output_batch.get("offline_kd_metric_sums")
        if sums is not None:
            sums = sums.detach().to(torch.float64)
            self._step = sums.clone() if self._step is None else self._step.add_(sums)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self._step is not None:
            sums, self._step = self._step, None
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            for name, value in reduce_metric_sums(sums.cpu(), self._kd().variant).items():  # type: ignore[union-attr]
                self._window[name] = self._window.get(name, 0.0) + value
            self._window["tokens"] = self._window.get("tokens", 0.0) + float(sums[METRIC_SUMS.index("valid")])
            self._steps += 1
        if not self._steps or iteration % self.config.trainer.logging_iter != 0:
            return
        metrics = {name: total / self._steps for name, total in self._window.items()}
        self._window, self._steps = {}, 0
        if distributed.is_rank0():
            tokens = metrics.pop("tokens")
            line = " | ".join(f"{name}: {value:.6E}" for name, value in metrics.items())
            log.info(f"[offline-kd] iteration {iteration} | {line} | tokens per step {tokens:.0f}")
            if wandb.run is not None:
                wandb.log({f"kd/{name.replace(' ', '_')}": value for name, value in metrics.items()}, step=iteration)

    def on_save_checkpoint(self, model: Any, state_dict: dict[str, Any]) -> None:
        kd = self._kd()
        if kd is not None:
            trainer_state = state_dict["trainer"] if "trainer" in state_dict else state_dict
            trainer_state[STATE_KEY] = json.dumps(self._settings(kd), sort_keys=True)

    def on_load_checkpoint(self, model: Any, state_dict: dict[str, Any]) -> None:
        if "iteration" not in state_dict:  # A warm start that restores no trainer state (load_training_state=False).
            return
        kd, encoded = self._kd(), state_dict.get(STATE_KEY)
        reason = self.config.model.config.policy.kd_change_at_resume
        if kd is None:
            changes = [f"KD on in the checkpoint's run {encoded}, off now"] if encoded is not None else []
        else:
            changes = resume_changes(json.loads(encoded) if encoded else None, self._settings(kd))
        if not changes:
            if reason:
                log.warning(
                    "[offline-kd] kd_change_at_resume given, but the KD settings equal the checkpoint's: drop it"
                )
            return
        if self._teacher is not None:  # name the root this run reads next to a teacher change
            changes = [f"{c} (now reading {self._teacher[1]})" if c.startswith("teacher ") else c for c in changes]
        change = f"the KD settings differ from the checkpoint's: {'; '.join(changes)}"
        if not reason:
            raise RuntimeError(f"[offline-kd] {change}: set kd_change_at_resume=<reason> to resume anyway")
        log.warning(f"[offline-kd] {change}; resuming because: {reason}")


# The KD loader's data-side settings and the policy fields they interpolate (configs/base/reasoner/defaults/dataloader.py).
KD_LOADER_FIELDS = {
    "offline_kd": "offline_kd",
    "top_k": "kd_top_k",
    "temperature": "kd_temperature",
    "verify_tokens": "kd_verify_tokens",
    "max_token_mismatch": "kd_max_token_mismatch",
}


def _is_kd_loader(loader: Any) -> bool:
    target = loader.get("_target_") if isinstance(loader, (dict, DictConfig)) else None
    name = f"{build_pack_plan_kd_dataloader.__module__}.{build_pack_plan_kd_dataloader.__qualname__}"
    return target is build_pack_plan_kd_dataloader or target == name


def check_kd_loader(loader: Any, policy: Any) -> None:
    """Stop when the KD loader's resolved settings differ from the policy's: the policy is what the recipe check, the
    report and the resume check read, so a loader override (``dataloader_train.max_token_mismatch=-1``) would let the
    reader drop rows that an on-recipe policy forbids. Change the policy field instead (with ``kd_off_recipe``)."""
    if not _is_kd_loader(loader):
        return
    defaults = inspect.signature(build_pack_plan_kd_dataloader).parameters
    differ = [
        f"dataloader_train.{field}={loader.get(field, defaults[field].default)!r} vs "
        f"model.config.policy.{field_of_policy}={policy.get(field_of_policy)!r}"
        for field, field_of_policy in KD_LOADER_FIELDS.items()
        if loader.get(field, defaults[field].default) != policy.get(field_of_policy)
    ]
    if differ:
        raise ValueError(
            f"[offline-kd] the KD loader's settings differ from the policy's: {'; '.join(differ)}. Set the policy "
            "field (the loader takes it from there), with kd_off_recipe=<reason> off the recipe"
        )


def add_offline_kd_callback(config: Any) -> None:
    """Check the KD settings before the model is built and add :class:`OfflineKDMetrics` to every run whose policy has
    the KD fields (without KD it only stops a resume from a KD checkpoint)."""
    policy = OmegaConf.select(config.model, "config.policy", default=None) if config.model is not None else None
    if policy is None or "offline_kd" not in policy:
        return
    kd = offline_kd_config(policy)
    if kd is not None:
        log.info(kd.check())
    check_kd_loader(getattr(config, "dataloader_train", None), policy)
    if config.trainer.callbacks is None:
        config.trainer.callbacks = {}
    callbacks = config.trainer.callbacks
    listed = isinstance(callbacks, (list, ListConfig))
    names = {f"{OfflineKDMetrics.__module__}.{OfflineKDMetrics.__qualname__}", OfflineKDMetrics.__qualname__}
    for node in callbacks if listed else callbacks.values():
        target = node.get("_target_") if isinstance(node, (dict, DictConfig)) else None
        if target is OfflineKDMetrics or target in names:
            return
    with open_dict(callbacks) if isinstance(callbacks, (DictConfig, ListConfig)) else contextlib.nullcontext():
        if listed:
            callbacks.append(L(OfflineKDMetrics)())
        else:
            callbacks["offline_kd_metrics"] = L(OfflineKDMetrics)()
