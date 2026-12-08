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

"""Load explicit inference files; compose legacy MODULE configs and full documents with the framework's own config store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from cosmos_framework.configs.base.defaults.interactive_flex_attention import (
    upgrade_saved_model_flex_attention,
)
from cosmos_framework.configs.base.defaults.multiview_attention import (
    upgrade_saved_model_multiview_attention,
)
from cosmos_framework.configs.base.defaults.removed_multiview_action_conditioning import (
    drop_removed_model_multiview_action_conditioning,
)
from cosmos_framework.configs.core.config import CuDNNConfig, JobConfig
from cosmos_framework.configs.core.flags import TRAINING
from cosmos_framework.configs.core.legacy_identities import translate_document
from cosmos_framework.contracts.inference import InferenceConfigView
from cosmos_framework.inference.config.document import (
    INFERENCE_CONFIG_FORMAT,
    INFERENCE_CONFIG_VERSION,
    is_legacy_config_document,
    project_inference_config_document,
    read_config_document,
)


class LegacyConfigExportError(RuntimeError):
    """A legacy configuration cannot be composed in this process."""


def compose_legacy_inference_document(
    config_file: str,
    experiment: str = "",
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Resolve a legacy MODULE or full document into the versioned inference document.

    This is the composition the original ``ConfigArgs`` routes performed, on the framework's own
    config store and serialization: a MODULE config composes ``make_config()`` with
    ``experiment=<name>`` and the dotlist overrides (full-package registration, as legacy
    ``load_config`` did); a full JSON/YAML document is merged with the overrides and structured
    for its model projection. Supported legacy identities are translated to their framework owners
    (``legacy_identities``): a legacy MODULE path composes the framework module, and the effective
    model (after the dotlist overrides) has its ``_type`` / ``_target_`` values rewritten before
    structuring, so neither the frozen tree nor training-only owners are imported here. A saved
    document's training-only subtrees (callbacks, optimizer, dataloaders, checkpointing) are not
    structured at all: inference does not consume them. Errors for malformed model inputs are kept. Composing a
    training config store requires ``COSMOS_TRAINING=1``, exactly as the original routes did; the
    public-checkpoint mode reads exported inference documents and published model documents only.
    """
    if not TRAINING:
        raise LegacyConfigExportError(
            "Legacy MODULE configurations and full configuration documents compose the training config "
            "store, which requires COSMOS_TRAINING=1. Export the configuration once with "
            "tools/export/legacy_inference_config.py in a training environment and pass the exported "
            "inference JSON/YAML file, or pass a published model document."
        )
    # Imported here: the training schema (and the Hydra store behind it) must not load for the
    # exported-document and published-model routes above this call.
    from cosmos_framework.configs.core.serialization import (
        deserialize_config_dict,
        structure_config,
        unstructure_config,
    )
    from cosmos_framework.runtime.assembly import load_config

    overrides = list(overrides or ())
    if config_file.endswith(".py"):
        config = load_config(config_file, experiment, overrides=overrides)
        cudnn_deterministic, cudnn_benchmark = config.trainer.cudnn.deterministic, config.trainer.cudnn.benchmark
        job_name = config.job.name
        # Compose once: custom factories may have observable side effects. This is the same model
        # structuring used by legacy load_model_config(). The identities are checked on the composed
        # (post-override) model: a dotlist override can name a frozen target.
        model = structure_config(translate_document(unstructure_config(config.model)), DictConfig)
    else:
        # The effective document is the saved document with the dotlist overrides merged; identities are
        # translated and checked on it, never on the source alone (an override can reintroduce a frozen one).
        config_omegaconf = OmegaConf.merge(
            deserialize_config_dict(Path(config_file)), OmegaConf.from_dotlist(overrides)
        )
        # Inference consumes the model and the three execution values below. The training-only subtrees
        # (callbacks, optimizer, dataloaders, checkpointing) are not structured: their targets are training
        # owners the route never resolves, and a saved config must not be refused for carrying them.
        model_node = OmegaConf.select(config_omegaconf, "model")
        if model_node is None:
            raise TypeError("The legacy configuration must contain a model mapping")
        # The original document route resolves model interpolations against the full input document
        # before projection (e.g. model.width=${runtime.width}).
        model_dict = OmegaConf.to_container(model_node, resolve=True)
        if not isinstance(model_dict, dict):
            raise TypeError("The legacy configuration must contain a model mapping")
        # A saved document can carry multiview attention nodes the schema has since removed, whose frozen
        # identities have no framework owner; the schema upgrade drops (or refuses) them before translation.
        # The removed separate-camera multiview action conditioning layout is dropped (or refused) the same way.
        model_dict = drop_removed_model_multiview_action_conditioning(model_dict)
        # A causal document repeats the multiview mask schema in its flex_attention block.
        model_dict = upgrade_saved_model_flex_attention(upgrade_saved_model_multiview_attention(model_dict))
        model = structure_config(translate_document(model_dict), DictConfig)
        cudnn = OmegaConf.to_container(
            OmegaConf.select(config_omegaconf, "trainer.cudnn") or OmegaConf.create({}), resolve=True
        )
        defaults = CuDNNConfig()
        cudnn_deterministic = bool(cudnn.get("deterministic", defaults.deterministic))
        cudnn_benchmark = bool(cudnn.get("benchmark", defaults.benchmark))
        job_name = OmegaConf.select(config_omegaconf, "job.name")
        job_name = JobConfig().name if job_name is None else str(job_name)
    # Preserve nested structured-config type metadata before converting the OmegaConf tree:
    # to_container() alone would discard object_type markers.
    model_dict = OmegaConf.to_container(
        OmegaConf.create(unstructure_config(model)), resolve=True, throw_on_missing=True
    )
    if not isinstance(model_dict, dict):
        raise TypeError("The legacy configuration must contain a model mapping")
    document = {
        "format": INFERENCE_CONFIG_FORMAT,
        "version": INFERENCE_CONFIG_VERSION,
        "model": model_dict,
        "cudnn_deterministic": cudnn_deterministic,
        "cudnn_benchmark": cudnn_benchmark,
        "job_name": job_name,
        "_metadata": {"source": config_file, "experiment": experiment, "overrides": overrides},
    }
    # The document keeps the data shape of its serialized form (JSON primitives), as the exported file had.
    return json.loads(json.dumps(document))


def load_inference_config(
    config_file: str,
    experiment: str = "",
    *,
    overrides: list[str] | None = None,
) -> InferenceConfigView:
    """Load a published/exported file, or compose a legacy MODULE config / full document in this process."""
    if not config_file.endswith(".py"):
        document = read_config_document(Path(config_file))
        if not is_legacy_config_document(document):
            return project_inference_config_document(document, overrides=overrides)
        config_file = str(Path(config_file).expanduser().resolve())
    return project_inference_config_document(compose_legacy_inference_document(config_file, experiment, overrides))
