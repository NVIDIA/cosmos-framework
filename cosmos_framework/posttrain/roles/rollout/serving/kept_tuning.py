# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Keep the result of vLLM's FlashInfer tuning between runs.

Every start of an engine measures which kernel is the fastest for each operation and shape, which takes about two minutes.
vLLM stores the result under a key that holds the model's path and revision, and each engine has a folder of its own
(``processes.engine_environment``), so no run finds the result of an earlier one. With ``ENVIRONMENT`` set to a folder that
runs share, an engine starts from the result kept there for the same configuration, or keeps its own if there is none.
The first result stays: later engines then choose the same kernels.

Only for engines of one GPU. The tuning of a MoE depends on the rank, so larger ones tune at every start as before.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import importlib.metadata
import logging
import multiprocessing
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

ENVIRONMENT = "POSTTRAIN_KEPT_TUNING_DIR"
VLLM_VERSION = "0.30.0"
_INSTALLED = "_posttrain_kept_tuning"

logger = logging.getLogger("vllm.posttrain.kept_tuning")


def key(vllm_config: Any, gpu: str) -> str:
    """vLLM's own key for the tuning without the checkpoint's name, and with the versions and the GPU."""
    config = copy.copy(vllm_config)
    model = config.model_config = copy.copy(config.model_config)
    model.model = model.model_weights = ""
    model.revision = model.code_revision = None
    for name in ("hf_config", "hf_text_config"):
        hf = copy.deepcopy(getattr(model, name))
        hf._name_or_path = ""
        setattr(model, name, hf)
    versions = [importlib.metadata.version(package) for package in ("vllm", "flashinfer-python", "torch")]
    return hashlib.sha256(repr([config.compute_hash(), *versions, gpu]).encode()).hexdigest()[:32]


def keep(result: Path, kept: Path) -> None:
    """Publish ``result`` as ``kept`` in one step, readable by everyone. The first of several engines wins."""
    try:
        kept.parent.mkdir(parents=True)
    except FileExistsError:
        pass  # its permissions are its owner's choice
    else:
        # The umask may have closed the new folder. Only that folder is opened, not what another process put in its place.
        folder = os.open(kept.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if os.fstat(folder).st_uid != os.geteuid():
                raise PermissionError(f"{kept.parent} was replaced by another user's folder")
            os.fchmod(folder, 0o755)
        finally:
            os.close(folder)
    descriptor, name = tempfile.mkstemp(dir=kept.parent)
    os.close(descriptor)
    try:
        shutil.copyfile(result, name)
        os.chmod(name, 0o644)
        os.link(name, kept)
    except FileExistsError:
        pass
    finally:
        os.unlink(name)


def wrap(tune: Callable[[Any], None], folder: Path) -> Callable[[Any], None]:
    @functools.wraps(tune)
    def flashinfer_autotune(runner: Any) -> None:
        import torch
        from vllm.distributed.parallel_state import get_world_group
        from vllm.model_executor.warmup.flashinfer_autotune_cache import resolve_flashinfer_autotune_file

        if get_world_group().world_size != 1:
            return tune(runner)
        # The folder only saves time: an engine that cannot use it tunes as before.
        own = kept = None
        try:
            own = resolve_flashinfer_autotune_file(runner)
            kept = folder / key(runner.vllm_config, torch.cuda.get_device_name()) / own.name
            if kept.is_file():
                shutil.copyfile(kept, own)
                logger.info("FlashInfer tuning: starting from %s", kept)
        except Exception:
            logger.exception("FlashInfer tuning: %s cannot be used", folder)
        tune(runner)
        try:
            if own and kept and own.is_file() and not kept.exists():
                keep(own, kept)
                logger.info("FlashInfer tuning: kept in %s", kept)
        except Exception:
            logger.exception("FlashInfer tuning: cannot be kept in %s", folder)

    setattr(flashinfer_autotune, _INSTALLED, True)
    return flashinfer_autotune


def install() -> None:
    """Called in every vLLM process. The API server, which nothing spawned, does not tune."""
    folder = os.environ.get(ENVIRONMENT)
    if not folder or multiprocessing.parent_process() is None:
        return
    if (version := importlib.metadata.version("vllm")) != VLLM_VERSION:
        logger.warning("%s is ignored: written for vllm==%s, found %s", ENVIRONMENT, VLLM_VERSION, version)
        return
    from vllm.model_executor.warmup import kernel_warmup

    if not getattr(kernel_warmup.flashinfer_autotune, _INSTALLED, False):
        kernel_warmup.flashinfer_autotune = wrap(kernel_warmup.flashinfer_autotune, Path(folder))
