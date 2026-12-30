# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Shared root-config machinery for the posttrain entrypoints.

The registration + base that the per-algorithm roots build on. `PosttrainConfig` subclasses the
cosmos_framework root `Cosmos3Config` and adds the typed posttrain fields (`rl`/`grid` and model
backends); `build_root` stamps the framework's job/trainer root defaults with the posttrain group,
reuses the framework's config-group registration, and registers the experiment catalogs. The runnable
roots are the thin per-algorithm modules `config_dpo.py` (`rl: DPOConfig`), `config_grpo.py`
(`rl: GRPOConfig`), and its OPD specialization `config_opd.py` (`rl: OPDConfig`) — the `--config`
targets the entries load.

The posttrain schema remains additive via subclassing; `build_root` uses the shared `job.project`;
W&B maps the generator storage namespace at initialization time.
"""

from __future__ import annotations

from typing import TypeVar

import attrs

from cosmos_framework.configs.base.config import (
    Cosmos3Config,
    apply_training_root_defaults,
    import_all_modules_from_package,
    missing_third_party_dependency,
    register_config_groups,
    register_experiment_catalog,
)
from cosmos_framework.posttrain.config.model import HF, NATIVE, QWEN3_VL, HFModelConfig, Qwen3VLModelConfig
from cosmos_framework.posttrain.config.rl import GridConfig, RunConfig
from cosmos_framework.posttrain.utils.log import logger
from cosmos_framework.trainer.trainer import Trainer as Trainer


@attrs.define(slots=False)
class PosttrainConfig(Cosmos3Config):
    # Which algorithm this experiment is for ("dpo" | "grpo" | ...) — metadata / logging.
    # The runnable entry is per-algorithm (entrypoints/dpo.py etc.), so dispatch is the entry you
    # launch, not a field lookup. The per-algorithm roots override `rl` with their typed schema.
    algorithm: str = "dpo"
    rl: RunConfig = attrs.field(factory=RunConfig)
    grid: GridConfig = attrs.field(factory=GridConfig)
    # Model sourcing is top-level, not an RL concern: "native" uses the inherited `model` tree, while
    # the typed load specs below are shared by every algorithm root.
    model_backend: str = "native"
    model_hf: HFModelConfig = attrs.field(factory=HFModelConfig)
    model_qwen3_vl: Qwen3VLModelConfig = attrs.field(factory=Qwen3VLModelConfig)

    def __attrs_post_init__(self) -> None:
        """Reject unknown backend selectors when the typed root is constructed."""
        if self.model_backend not in (NATIVE, HF, QWEN3_VL):
            raise ValueError(
                f"unknown model_backend {self.model_backend!r} "
                f"(expected {NATIVE!r} or {HF!r}; {QWEN3_VL!r} is a compatibility alias)"
            )


_C = TypeVar("_C", bound=PosttrainConfig)


# Experiment catalogs are imported only so `experiment=` can select from them. They reach into
# another project that carries its own optional dependencies (robotics datasets, a database driver,
# video and array codecs), and posttrain installs none of those. A module-scope import failure in
# one experiment must not decide whether an unrelated recipe can load its config. Both catalogs get
# the same treatment: posttrain's own experiments inherit framework experiments through `defaults`, so they
# import the same optional dependencies transitively.
_FRAMEWORK_EXPERIMENT_CATALOG = "cosmos_framework.configs.base.experiment"
_POSTTRAIN_EXPERIMENT_CATALOG = "cosmos_framework.posttrain.config.experiment"


def _warn_skipped_experiments(package_path: str, skipped: dict[str, str]) -> None:
    """Name the absent dependencies so a later `experiment=<name>` resolution failure is diagnosable."""
    if skipped:
        logger.warning(
            f"{package_path}: skipped {len(skipped)} experiment module(s) needing absent "
            f"optional dependencies {sorted(set(skipped.values()))}. Those experiments cannot "
            f"be selected with experiment=<name>."
        )


_missing_optional_dependency = missing_third_party_dependency


def _import_experiment_catalog(package_path: str) -> dict[str, str]:
    """Import a posttrain catalog, skipping only absent third-party modules."""
    return import_all_modules_from_package(package_path, reload=True, skip_tests=True, skip_missing_third_party=True)


def _register_experiment_catalogs() -> None:
    """Register every experiment catalog, degrading rather than failing on absent optional deps.

    Both catalogs are walked by the framework's `import_all_modules_from_package` with
    `skip_missing_third_party=True`: a module (or package) whose import needs an absent third-party
    distribution is skipped, while a first-party import failure still propagates — that is a real bug,
    not a missing wheel. The framework's `register_experiment_catalog` also registers the experiment
    families that live in namespace packages, as the framework's own `make_config` does.

    An experiment whose module was skipped cannot be selected; `experiment=<name>` then fails in
    config resolution. The warning names the absent dependencies so that error is diagnosable.
    """
    _warn_skipped_experiments(_FRAMEWORK_EXPERIMENT_CATALOG, register_experiment_catalog(skip_missing_third_party=True))
    _warn_skipped_experiments(
        _POSTTRAIN_EXPERIMENT_CATALOG,
        _import_experiment_catalog(_POSTTRAIN_EXPERIMENT_CATALOG),
    )
def build_root(
    cls: type[_C], group: str, *, register_experiment_configs: bool = True, register_base_configs: bool = True
) -> _C:
    """Build a per-algorithm root of type `cls`: stamp the framework's job/trainer root defaults with the
    posttrain `group`, reuse the framework's config-group registration, and register the experiment
    catalogs when requested (so `experiment=` selects posttrain experiments; inherited framework
    experiments stay available so a posttrain experiment can `defaults: [/experiment/<framework experiment>]`).
    Concrete recipes that fully populate the root disable experiment registration so they do not import
    unrelated projects and their optional dependencies. Idempotent — the ConfigStore registration is
    safe to repeat. ``register_base_configs=False`` selects a self-contained native root without
    inherited model groups and requires experiment registration to be disabled too."""
    c = cls(model=None, optimizer=None, scheduler=None, dataloader_train=None, dataloader_val=None)
    apply_training_root_defaults(c, group=group)

    if not register_base_configs:
        if register_experiment_configs:
            raise ValueError("standalone roots cannot register inherited experiment catalogs")
        c.defaults = ["_self_"]
        return c

    # Reuse the framework's config-group registration (model/optimizer/tokenizer/cluster/...).
    register_config_groups()

    # Register BOTH framework experiments (so posttrain can inherit them via defaults) AND posttrain
    # experiments (selectable via experiment=). Callers that fully populate the root opt out, as
    # does role-native PPO, which has no experiment-tree dependency: eager discovery pulls unrelated
    # optional action-training packages (for example lerobot) into even ``ppo --validate`` and makes
    # a dense-HF-only entrypoint unusable in its intentionally smaller runtime environment. Existing
    # DPO/GRPO callers retain the default.
    if register_experiment_configs:
        # Register BOTH framework experiments (so posttrain can inherit them via defaults) AND
        # posttrain experiments (selectable via experiment=).
        _register_experiment_catalogs()
    return c
