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

"""Unified Hydra config entry point for interactive Cosmos3 experiments.

This is the simulation counterpart of the base VFM config root.
It registers the shared VFM defaults and the interactive distillation / causal
model presets, then imports the experiment registries listed in
``_DEFAULT_EXPERIMENT_REGISTRIES`` unless the caller names its own.
``cosmos_framework.scripts.train_experiment`` discovers ``make_config`` by convention.
"""

import importlib.util

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.config import Cosmos3Config as VFMConfig
from cosmos_framework.configs.base.config import import_all_modules_from_package, import_module
from cosmos_framework.configs.base.defaults.avae_tokenizer import AVAE_48k_25hzConfig
from cosmos_framework.configs.base.defaults.callbacks import register_callbacks
from cosmos_framework.configs.base.defaults.checkpointer import (
    register_checkpoint,
    register_ckpt_type,
)
from cosmos_framework.configs.base.defaults.cluster import (
    register_cluster,
)
from cosmos_framework.configs.base.defaults.ema import register_ema
from cosmos_framework.configs.base.defaults.interactive_ckpt_type import (
    register_distill_ckpt_type,
)
from cosmos_framework.configs.base.defaults.interactive_distill_callbacks import (
    register_distill_callbacks,
)
from cosmos_framework.configs.base.defaults.interactive_model import (
    _register_causal_distill_model,
    _register_causal_model,
    register_distill_model,
)
from cosmos_framework.configs.base.defaults.interactive_optimizer import (
    register_optimizer,
    register_scheduler,
)
from cosmos_framework.configs.base.defaults.interactive_sfdmd import register_self_forcing_dmd_model
from cosmos_framework.configs.base.defaults.model import register_model
from cosmos_framework.configs.base.defaults.reasoner import (
    register_vlm,  # noqa: F401 - release-only binding of the reasoner defaults
)
from cosmos_framework.configs.base.defaults.tokenizer import (
    register_sound_tokenizer,
    register_tokenizer,
)
from cosmos_framework.configs.base.defaults.wan2pt2_tokenizer import Wan2pt2VAEConfig
from cosmos_framework.trainer.interactive import (
    DistillationTrainer,  # noqa: F401 - release-only binding of the distillation trainer
)
from cosmos_framework.trainer.trainer import Trainer


# Experiment registries imported when make_config() is called without an explicit
# registry. The released copy imports only the families that ship with it.
_DEFAULT_EXPERIMENT_REGISTRIES: tuple[str, ...] = (
    "cosmos_framework.configs.base.experiment.interactive.production.transfer",
    "cosmos_framework.configs.base.experiment.interactive.production.auto",
    "cosmos_framework.configs.base.experiment.interactive.production.bimanual",
)


def _import_experiment_registry(registry: str) -> None:
    spec = importlib.util.find_spec(registry)
    if spec is None:
        raise ModuleNotFoundError(f"Could not find interactive experiment registry {registry}")
    if spec.submodule_search_locations is None:
        import_module(registry, reload=True)
    else:
        import_all_modules_from_package(registry, reload=True)


def register_interactive_tokenizers() -> None:
    """The Sim-Transfer tokenizer groups (Wan2.2 VAE, AVAE 48k audio) of the landed Self-Forcing receiver (tracked change)."""
    cs = ConfigStore.instance()
    cs.store(group="tokenizer", package="model.config.tokenizer", name="wan2pt2_tokenizer", node=Wan2pt2VAEConfig)
    cs.store(
        group="sound_tokenizer", package="model.config.sound_tokenizer", name="avae_48k_25hz", node=AVAE_48k_25hzConfig
    )


def _register_defaults() -> None:
    """Register VFM defaults plus interactive-only config groups."""
    register_model()
    register_distill_model()
    register_checkpoint()
    register_ckpt_type()
    register_distill_ckpt_type()
    register_optimizer()
    register_scheduler()
    register_callbacks()
    # T's register_distill_callbacks() (configs/simulation/defaults/callbacks.py) registers the migrated
    # distilled training/viz and AR groups through their canonical receivers.
    register_distill_callbacks()
    register_tokenizer()
    register_sound_tokenizer()
    register_interactive_tokenizers()
    register_ema()
    register_cluster()
    register_vlm()


def make_config(
    experiment_registries: tuple[str, ...] | None = None,
    experiment_module: str | None = None,
) -> VFMConfig:
    """Build a Hydra config for all interactive training experiments.

    Args:
        experiment_registries: When ``None`` (default) the registries in
            ``_DEFAULT_EXPERIMENT_REGISTRIES`` are imported. Pass an explicit tuple to restrict loading
            to only the listed module/package registries (used by the L0 test
            fixture to avoid re-importing every family).
        experiment_module: Single experiment registry requested by the training
            launcher. This is mutually exclusive with ``experiment_registries``.
    """
    if experiment_module is not None:
        if experiment_registries is not None:
            raise ValueError("experiment_module and experiment_registries are mutually exclusive")
        experiment_registries = (experiment_module,)

    c = VFMConfig(
        model=None,
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
    )

    c.job.project = "cosmos3_simulation"
    c.job.group = "debug"
    c.job.name = "delete_${now:%Y-%m-%d}_${now:%H-%M-%S}"

    c.trainer.type = Trainer
    c.trainer.straggler_detection.enabled = False
    c.trainer.max_iter = 400_000
    c.trainer.logging_iter = 20
    c.trainer.validation_iter = 100
    c.trainer.run_validation = False
    c.trainer.callbacks = None

    c.upload_reproducible_setup = False

    _register_defaults()
    _register_causal_model()
    _register_causal_distill_model()
    # The Self-Forcing preset, its DMD2 optimizer and distill callback groups and the distill checkpointer are the
    # landed Self-Forcing receiver's (tracked change, Area A decision on the tracked change/tracked change overlap).
    register_self_forcing_dmd_model()

    if experiment_registries is None:
        experiment_registries = _DEFAULT_EXPERIMENT_REGISTRIES
    for experiment_registry in experiment_registries:
        _import_experiment_registry(experiment_registry)

    return c
