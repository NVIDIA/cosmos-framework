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

"""Lazy config builders for explicitly selected local simulation experiments."""

from __future__ import annotations

import copy
from typing import Any

from omegaconf import DictConfig, OmegaConf

from cosmos_framework.configs.core.lazy_call import LazyCall as L
from cosmos_framework.datasets.generator.local_simulation.dataloader import (
    LocalSimulationDataLoader,
    LocalSimulationJointDataLoader,
)
from cosmos_framework.datasets.generator.local_simulation.dataset import LocalSimulationDataset
from cosmos_framework.datasets.generator.local_simulation.resume import LocalSimulationResumeCallback


def make_local_dataloader_config(
    model: str,
    *,
    stratum: str | None = None,
    transform_overrides: dict[str, Any] | None = None,
    max_num_frames: int | None = None,
) -> DictConfig:
    """Build a new loader without instantiating a dataset or reading any files."""
    return L(LocalSimulationDataLoader)(
        dataset=L(LocalSimulationDataset)(
            bundle_path=f"${{oc.env:COSMOS_SIM_{model.upper()}_LOCAL_BUNDLE}}",
            model=model,
            stratum=stratum,
            seed=42,
            transform_overrides=dict(transform_overrides or {}),
            max_num_frames=max_num_frames,
        ),
        batch_size=1,
        num_workers=0,
        prefetch_factor=1,
        pin_memory=False,
        shuffle=True,
        group_by_stratum=model == "transfer",
        seed=42,
    )


def make_local_experiment_config(
    source: dict[str, Any] | DictConfig,
    model: str,
    *,
    name: str | None = None,
    transform_overrides: dict[str, Any] | None = None,
    preserve_transfer_streams: bool = False,
) -> dict[str, Any] | DictConfig:
    """Copy a recipe and substitute only its explicitly opted-in data source.

    ``name`` defaults to ``sim_local_<model>``. ``transform_overrides`` replaces bundle data-policy
    fields for this recipe, e.g. the caption dropout a training stage applies.

    Retain the original packing and modality settings. Multi-stream recipes keep
    their per-resolution streams so synchronized stream selection still works.
    No production recipe or registered experiment is mutated.
    """
    job_name = name or f"sim_local_{model}"
    experiment = copy.deepcopy(source)
    loader = experiment["dataloader_train"]
    if isinstance(loader, DictConfig):
        # The copied recipe may be a struct node; the re-targeted loader gains keys (and, at serialization,
        # the local loader's defaults), so it must accept them.
        OmegaConf.set_struct(loader, False)
    # Every Transfer stage reads one local stream through the single-sample packer below; its
    # source loaders differ (indexed Stage 3, joint WebDataset Stage 1/2, or none at all).
    if "dataloaders" in loader and (model != "transfer" or preserve_transfer_streams):
        loader["_target_"] = LocalSimulationJointDataLoader
        for name, stream in loader["dataloaders"].items():
            stratum = ("720" if "720" in name else "480") if model == "auto" else None
            overrides = dict(transform_overrides or {})
            max_frames = None
            batch_size = 1
            if model == "transfer":
                # Transfer strata are latent lengths, not resolution labels.
                # Render the original source at each recipe's model canvas.
                overrides["resolution"] = stream["dataloader"]["dataset"]["resolution"]
                max_frames = stream["dataloader"]["dataset"]["max_num_frames"]
                batch_size = stream["dataloader"]["batch_size"]
            stream["dataloader"] = make_local_dataloader_config(
                model, stratum=stratum, transform_overrides=overrides, max_num_frames=max_frames
            )
            stream["dataloader"]["batch_size"] = batch_size
        loader["lazy_initialize_child_iterators"] = True
    else:
        # Indexed Transfer normally constructs this one-sample packer inside
        # its loader. Keep that training batch contract with a local child.
        # Preserve model interpolations until the full Hydra config is composed.
        settings = dict(loader.items_ex(resolve=False)) if isinstance(loader, DictConfig) else dict(loader)
        dataloader = make_local_dataloader_config(model, transform_overrides=transform_overrides)
        experiment["dataloader_train"] = L(LocalSimulationJointDataLoader)(
            dataloaders={"local_data": {"dataloader": dataloader, "ratio": 1.0}},
            tokenizer_spatial_compression_factor=settings.get(
                "tokenizer_spatial_compression_factor", "${model.config.tokenizer.spatial_compression_factor}"
            ),
            tokenizer_temporal_compression_factor=settings.get(
                "tokenizer_temporal_compression_factor", "${model.config.tokenizer.temporal_compression_factor}"
            ),
            patch_spatial=settings.get("patch_spatial", "${model.config.diffusion_expert_config.patch_spatial}"),
            max_sequence_length=None,
            max_samples_per_batch=1,
            prewarm=False,
            lazy_initialize_child_iterators=True,
        )
    experiment["job"]["name"] = job_name
    experiment["job"]["group"] = "simulation_local_data"
    # A local bundle run loads every backbone from the selected stage checkpoints: no reasoner download, no
    # object-store credentials. The recipe's backbone pointers are replaced, never read.
    # (A loader-only source, e.g. a bundle validator exercising the packer, carries no model section.)
    model_config = experiment.get("model", {}).get("config", {}) if "model" in experiment else {}
    local_weights = {"enabled": False, "backbone_path": "", "credentials_path": "", "enable_gcs_patch_in_boto3": False}
    for key in ("vlm_config", "vlm_config_teacher", "vlm_config_fake_score"):
        if key not in model_config:
            continue
        vlm = model_config[key]
        if isinstance(vlm, (dict, DictConfig)):
            vlm.setdefault("pretrained_weights", {}).update(local_weights)
            continue
        # A structured reasoner config (attrs VLMConfig) carries a PretrainedWeightsConfig instance.
        weights = vlm.pretrained_weights
        if isinstance(weights, (dict, DictConfig)):
            weights.update(local_weights)
        else:
            for field, value in local_weights.items():
                setattr(weights, field, value)
    # DictConfig copies inserted mappings, so setdefault may return a detached dict.
    if "trainer" not in experiment:
        experiment["trainer"] = {}
    trainer = experiment["trainer"]
    if job_name == "sim_local_transfer_stage0_bidir":
        # The whole-window teacher has trainable action parameters that this bundle never exercises.
        trainer["eager_init_optimizer_state"] = True
    if "callbacks" not in trainer:
        trainer["callbacks"] = {}
    callbacks = trainer["callbacks"]
    callbacks["local_simulation_resume"] = L(LocalSimulationResumeCallback)()
    return experiment
