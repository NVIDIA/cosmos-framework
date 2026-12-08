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

"""Compose inference instances of the Interactive (causal) pipeline and executor from a published snapshot (RF-032-4 T4 block 1 S3).

The canonical composer (``runtime/manifests/mot_inference.py``) always builds ``MoTPipeline`` + ``MoTPipelineExecutor``. A causal
student (``video_temporal_causal``) needs the canonical Interactive pair instead -- Liang G11 2026-10-29: every causal student keeps
``InteractiveMoTPipeline`` / ``InteractiveMoTExecutor``, the Self-Forcing manifest is training-only -- and the published causal fields
of ``OmniMoTCausalModelConfig`` (the fields ``inference/config/hf.py`` cannot know: it is shared code and may not import an
Interactive leaf, SPEC T-5). This module is that leaf: ``inference/loading/pipeline.py`` reaches it only by name
(``INTERACTIVE_INFERENCE_MANIFEST``, the D-T4-10 discovery pattern), so the released package, which ships no Interactive leaf,
keeps refusing causal snapshots with one message.

What the original did (``packages/cosmos3/cosmos3/inference.py:2950-2972`` at T f29a23915ed): ``Cosmos3OmniModel.from_pretrained_dcp``
structured the whole published ``model.config`` into the causal config class, built the causal model class (whose ``build_net``
installed the memory-aware attention dispatch) and then ``maybe_install_ar_post_saturation_mode()`` (:3021). Here: the base
``MoTPipelineConfig`` the shared adapter resolved + the published causal fields -> ``OmniMoTCausalModelConfig``; the component loader
is wrapped so the loaded network gets ``install_interactive_attention_dispatch`` (``MoTPipeline.build_net:699`` on the training
path, ``InteractiveMoTPipeline.install_attention_dispatch``); the executor is the Interactive one under the route's
``InferenceExecutionConfig`` (after S2 every AR step reads ``pipeline.config``); post-saturation routing is installed after load.
T4a scope: the single-view students (``teacher_forcing_kv_implementation == "singleview_threeway_kv"``); G3 (2026-10-31) admits
the published ``flex_attention`` block structurally and the Flex students through ``causal_selectors`` (legacy ``build_net``'s
selector resolution). Snapshots of the removed separate-camera multiview action conditioning layout (its robot three-way
students) are refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from typing import Any
from unittest.mock import patch

import attrs
import torch

from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    TeacherForcingReplayPolicyConfig,
)
from cosmos_framework.configs.base.defaults.removed_multiview_action_conditioning import (
    drop_removed_multiview_action_conditioning,
)
from cosmos_framework.contracts.inference import (
    InferencePipelineConstruction,
    LoadedPipelineComponents,
)
from cosmos_framework.inference.config.execution import InferenceExecutionConfig
from cosmos_framework.inference.optimization.interactive.post_saturation_installer import (
    install_ar_post_saturation_mode,
)
from cosmos_framework.model.mot.causal.maskless_attention import require_gapped_replay
from cosmos_framework.model.mot.causal.network import InteractiveCosmos3VFMNetwork
from cosmos_framework.runtime.manifests import mot as mot_manifest
from cosmos_framework.runtime.manifests.interactive import causal_selectors
from cosmos_framework.runtime.manifests.interactive.causal_selectors import (  # the mapping (G3); the loader's callers keep this name
    MultiviewReplayConstruction,
)
from cosmos_framework.runtime.manifests.interactive.mot import install_interactive_attention_dispatch
from cosmos_framework.trainer.pipelines.interactive.config import OmniMoTCausalModelConfig
from cosmos_framework.trainer.pipelines.interactive.executor import InteractiveMoTExecutor
from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline
from cosmos_framework.trainer.pipelines.mot.config import MoTPipelineConfig

#: The module name the shared loader imports when the resolved config is causal (no eager import of this leaf from shared code).
INTERACTIVE_INFERENCE_MANIFEST = "cosmos_framework.runtime.manifests.interactive.mot_inference"

_BASE_FIELDS = frozenset(field.name for field in attrs.fields(MoTPipelineConfig))
#: The fields only the causal config declares; every one the snapshot publishes is structured through the attrs schema.
CAUSAL_ONLY_FIELDS: tuple[str, ...] = tuple(
    field.name for field in attrs.fields(OmniMoTCausalModelConfig) if field.name not in _BASE_FIELDS
)
#: Base fields the shared adapter leaves at their default but a causal snapshot publishes (the executor's and the driver's reads).
PUBLISHED_BASE_FIELDS: tuple[str, ...] = ("causal_training_strategy",)
#: Published blocks structured into their attrs classes (exporter metadata dropped first): the replay policy and the causal Flex
#: attention block (G3: structural only -- legacy reads the field nowhere at inference, omni_mot_causal_model.py:157).
_NESTED_FIELDS: dict[str, Callable[[Mapping[str, Any]], Any]] = {
    "teacher_forcing_replay_policy": lambda value: TeacherForcingReplayPolicyConfig(**value),
    "flex_attention": causal_selectors.structure_flex_attention,
}


def _without_metadata_keys(value: Any) -> Any:
    """A published block without its exporter metadata: ``_``-prefixed keys (``_type``, ``_target``) dropped at every nesting level.

    The structured exporter (hf_snapshot document mode) writes ``_type`` into every nested ``model.config`` block; the attrs classes
    the causal schema constructs from those blocks take no such keyword (F10, 2026-10-30). Non-mapping values pass through.
    """
    if isinstance(value, Mapping):
        return {key: _without_metadata_keys(item) for key, item in value.items() if not str(key).startswith("_")}
    return value


SINGLE_VIEW_KV_IMPLEMENTATIONS: tuple[str, ...] = causal_selectors.SINGLE_VIEW_KV_IMPLEMENTATIONS
#: The multiview replay KV kinds (T4c-A maskless; G3 adds legacy's Flex kind) -- the construction is the mapping module's.
MULTIVIEW_KV_IMPLEMENTATIONS: tuple[str, ...] = causal_selectors.REPLAY_KV_IMPLEMENTATIONS
ADMITTED_KV_IMPLEMENTATIONS: tuple[str, ...] = causal_selectors.ADMITTED_KV_IMPLEMENTATIONS


def published_settings(model_config: Mapping[str, Any]) -> Mapping[str, Any]:
    """The published ``model.config`` block, read as ``inference/config/hf.py`` reads it."""
    published_model = model_config.get("model", {})
    settings = published_model.get("config", {}) if isinstance(published_model, Mapping) else {}
    return settings if isinstance(settings, Mapping) else {}


def causal_pipeline_config(config: MoTPipelineConfig, model_config: Mapping[str, Any]) -> OmniMoTCausalModelConfig:
    """The resolved base config plus the published causal fields, as one ``OmniMoTCausalModelConfig``.

    The original structured the whole published ``model.config`` into the causal config class, so every published key that the
    causal schema declares lands here (validators included); ``causal_training_strategy`` is the one base field the shared
    adapter leaves at its default. Unpublished fields keep the schema defaults, as the original's structuring did.
    A snapshot of the removed separate-camera multiview action conditioning layout is refused.
    """
    if not config.video_temporal_causal:
        raise ValueError("causal_pipeline_config needs a causal (video_temporal_causal) base configuration.")
    if isinstance(config, OmniMoTCausalModelConfig):
        return config
    settings = drop_removed_multiview_action_conditioning(published_settings(model_config))
    values: dict[str, Any] = {}
    for name in (*PUBLISHED_BASE_FIELDS, *CAUSAL_ONLY_FIELDS):
        if name not in settings:
            continue
        value = _without_metadata_keys(settings[name])
        nested = _NESTED_FIELDS.get(name)
        if nested is not None and isinstance(value, Mapping):
            value = nested(value)
        values[name] = value
    # the published base field (causal_training_strategy) overrides the shared adapter's default
    base_values = attrs.asdict(config, recurse=False)
    base_values.update(values)
    return OmniMoTCausalModelConfig(**base_values)


def multiview_replay_construction(pipeline_config: Any) -> MultiviewReplayConstruction | None:
    """The construction dance a multiview replay student needs; ``None`` for the single-view students
    (``causal_selectors.resolve_construction``)."""
    return causal_selectors.resolve_construction(pipeline_config)


def _construction_device() -> torch.device:
    """Where the maskless replay's gapped kernel must exist (legacy: the model's tensor_kwargs device, checked before the build)."""
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def build_interactive_executor_from_hf(
    snapshot: Any,
    *,
    component_loader: Callable[[Any], LoadedPipelineComponents],
    config: MoTPipelineConfig | OmniMoTCausalModelConfig,
) -> InteractiveMoTExecutor:
    """Select HF loading in the Interactive pipeline constructor, then bind the Interactive executor (the causal twin of
    ``runtime/manifests/mot_inference.py::build_mot_executor_from_hf``).

    ``snapshot.config`` is the published ``config.json`` mapping (the causal fields come from it when ``config`` is the shared
    adapter's base config). The loaded network gets the memory-aware attention dispatch before the pipeline binds it.
    """
    pipeline_config = causal_pipeline_config(config, snapshot.config)
    implementation = pipeline_config.teacher_forcing_kv_implementation
    if implementation not in ADMITTED_KV_IMPLEMENTATIONS:
        raise NotImplementedError(
            f"teacher_forcing_kv_implementation={implementation!r} is not on the standalone route (RF-032-4 G3: the single-view, "
            f"multiview replay kinds {ADMITTED_KV_IMPLEMENTATIONS} are)."
        )
    # legacy build_net's selector resolution (omni_mot_causal_model.py:598-686): the construction the student's kind needs, with
    # legacy's strategy rule (G3); None for the single-view students
    replay = causal_selectors.resolve_construction(pipeline_config)

    def load_with_dispatch(resolved_config: Any) -> LoadedPipelineComponents:
        construction = resolved_config if replay is None else replay.construction_config(resolved_config)
        if replay is not None and replay.maskless:
            require_gapped_replay(_construction_device(), forward_only=True)
        # legacy patches the network class to InteractiveCosmos3VFMNetwork for the build (omni_mot_causal_model.py:654-660)
        network_class = (
            patch.object(mot_manifest, "Cosmos3VFMNetwork", InteractiveCosmos3VFMNetwork)
            if replay is not None
            else nullcontext()
        )
        with network_class:
            components = component_loader(construction)
        if replay is not None:
            replay.bind(components.network, pipeline_config)
        install_interactive_attention_dispatch(components.network)
        return components

    pipeline = InteractiveMoTPipeline(InferencePipelineConstruction(pipeline_config, load_with_dispatch))
    executor = InteractiveMoTExecutor(pipeline, InferenceExecutionConfig())
    install_ar_post_saturation_mode(executor)
    return executor
