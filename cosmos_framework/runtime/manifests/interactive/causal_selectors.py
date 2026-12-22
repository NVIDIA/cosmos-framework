# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The published causal selector's construction mapping (RF-032-4 G3; legacy ``OmniMoTCausalModel.build_net``,
``omni_mot_causal_model.py:598-686``).

Legacy resolves ``teacher_forcing_kv_implementation`` only while constructing the network and restores the model config afterwards:

* single-view ``singleview_threeway_kv`` -- the plain build;
* multiview REPLAY (``_uses_multiview_replay_kv`` :827-834; legacy's two kinds ``multiview_flex_kv`` and ``multiview_maskless_kv``) --
  ``joint_attn_implementation="multiview"``, ``video_temporal_causal=False``, the multiview attention mask's scope and cross-view window
  from the replay policy (:631-640); legacy's maskless kind added ``backend="maskless"``, dropped the window and checked
  ``require_gapped_replay`` first (:641-643, :629-630). The framework has one multiview replay, selected as ``multiview_flex_kv``
  (``multiview_maskless_kv`` in published configurations is its former name): it keeps the window and runs one replay run table
  on the backend ``resolve_replay_backend`` picks -- cuDNN Flex where it has kernels, Triton elsewhere (Ada SM89), or an explicitly
  configured Triton or FlashAttention-4 backend. The network class is ``InteractiveCosmos3VFMNetwork`` (:654-660); after the
  restore the causal facts are bound on the network (:666-686), and the network keeps the CONSTRUCTION attention block
  (:661-664).

The legacy robot kind (``multiview_threeway_kv`` with ``multiview_action_conditioning``) was removed with the separate-camera
multiview action layout; its published configurations are refused before they reach this mapping.

``flex_attention`` (``omni_mot_causal_model.py:157``) is declared on the causal config and read by no inference code: the Flex kernels
are selected by the KV implementation. The published block is therefore structured as published (``CausalFlexAttentionConfig``) --
structural only (QA ruling 2026-10-31). The loader (``mot_inference.py``) stays the admission table; this module is the mapping.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from typing import Any

import attrs
import torch

from cosmos_framework.configs.base.defaults.interactive_flex_attention import (
    CausalFlexAttentionConfig,
    CausalFlexAttentionMaskConfig,
    upgrade_saved_flex_attention,
)
from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    canonical_teacher_forcing_kv_implementation,
)
from cosmos_framework.model.mot.causal.cudnn_replay import (
    require_replay_cross_view_supported,
    resolve_replay_backend,
)
from cosmos_framework.trainer.pipelines.interactive.pipeline import (
    _validate_teacher_forcing_kv_strategy,
)

SINGLE_VIEW_KV_IMPLEMENTATIONS: tuple[str, ...] = ("singleview_threeway_kv",)
#: legacy ``_uses_multiview_replay_kv`` (omni_mot_causal_model.py:827-834)
REPLAY_KV_IMPLEMENTATIONS: tuple[str, ...] = ("multiview_flex_kv",)
ADMITTED_KV_IMPLEMENTATIONS: tuple[str, ...] = (
    *SINGLE_VIEW_KV_IMPLEMENTATIONS,
    *REPLAY_KV_IMPLEMENTATIONS,
)


@dataclasses.dataclass(frozen=True)
class MultiviewReplayConstruction:
    """How legacy ``OmniMoTCausalModel.build_net`` (omni_mot_causal_model.py:598-686) builds a multiview replay student's network.

    The public selector (``video_temporal_causal=True`` with ``joint_attn_implementation='multiview'``) is refused by the network
    constructor; legacy resolves it ONLY while constructing -- ``joint_attn_implementation="multiview"``, ``video_temporal_causal=False``,
    the multiview attention mask's scope and cross-view window from the replay policy, and the replay backend -- builds
    ``InteractiveCosmos3VFMNetwork``, then restores the model config and binds the causal facts on the network (F13, 2026-10-30).

    ``device`` is where replay will run; ``None`` is architecture-only construction (weight conversion and export, which run no
    attention and may have no CUDA device). :func:`resolve_replay_backend` picks the backend from it and the published preference.
    """

    device: torch.device | None

    def _bounds(self, policy: Any) -> tuple[float, float] | None:
        window = policy.decomposed_temporal_window_seconds
        return None if window is None else (-float(window), 0.0)

    def backend(self, published: str) -> str:
        """The replay backend this construction builds for the published multiview attention ``backend``."""
        return resolve_replay_backend(published, self.device)

    def construction_attention(self, attention: Any, policy: Any) -> Any:
        """The attrs multiview attention block as legacy left it on the model config during the build (:634-643)."""
        mask = attrs.evolve(
            attention.mask,
            attention_scope=policy.multiview_attention_scope,
            cross_view=attrs.evolve(attention.mask.cross_view, temporal_window_bounds=self._bounds(policy)),
        )
        return attrs.evolve(attention, mask=mask, backend=self.backend(attention.backend))

    def construction_config(self, resolved: Any) -> Any:
        """The configuration the network is constructed from: a deep copy of what the pipeline hands the loader (an attrs config or
        its OmegaConf form) with legacy's construction-time values set; the pipeline's own config stays untouched."""
        construction = copy.deepcopy(resolved)
        # Fail at setup rather than run with a cross-view rule the replay predicate ignores.
        require_replay_cross_view_supported(construction.multiview_attention.mask.cross_view)
        policy = construction.teacher_forcing_replay_policy
        construction.joint_attn_implementation = "multiview"
        construction.video_temporal_causal = False
        construction.multiview_attention.mask.attention_scope = policy.multiview_attention_scope
        construction.multiview_attention.mask.cross_view.temporal_window_bounds = self._bounds(policy)
        construction.multiview_attention.backend = self.backend(construction.multiview_attention.backend)
        return construction

    def bind(self, network: Any, published: Any) -> None:
        """Legacy's post-construction binding (omni_mot_causal_model.py:661-686): the causal facts back on the network, read from the
        published (attrs) causal configuration. The network owns the construction attention block (:661-664)."""
        network.config.multiview_attention_config = copy.deepcopy(
            self.construction_attention(published.multiview_attention, published.teacher_forcing_replay_policy)
        )
        network.config.video_temporal_causal = published.video_temporal_causal
        network.video_temporal_causal = published.video_temporal_causal
        network.teacher_forcing_replay_policy = published.teacher_forcing_replay_policy
        network.teacher_forcing_frames_per_chunk = published.teacher_forcing_frames_per_chunk


def resolve_construction(pipeline_config: Any, *, device: torch.device | None) -> MultiviewReplayConstruction | None:
    """Legacy ``build_net``'s selector resolution for a published causal configuration: the construction a multiview replay
    student needs on ``device`` (``None``: architecture only), ``None`` for the single-view students. Raises legacy's text for the
    strategy rule (``_validate_teacher_forcing_kv_strategy``)."""
    implementation = canonical_teacher_forcing_kv_implementation(pipeline_config.teacher_forcing_kv_implementation)
    _validate_teacher_forcing_kv_strategy(implementation, pipeline_config.causal_training_strategy)
    if implementation in REPLAY_KV_IMPLEMENTATIONS:
        return MultiviewReplayConstruction(device=device)
    return None


def structure_flex_attention(block: Mapping[str, Any]) -> CausalFlexAttentionConfig:
    """The published ``flex_attention`` block (exporter metadata already dropped) as the causal schema's attrs class; the nested
    ``mask`` becomes ``CausalFlexAttentionMaskConfig`` (its temporal windows structure through the mask class's own converters).

    The block is first brought to the current multiview-attention schema. A document exported before main 4eb6d6044f6 removed
    the maskless cross-view band settings (nvidia/Cosmos3-Nano-Sim-Auto 612c1ce317e publishes ``maskless_cross_view_band_keys`` /
    ``_band_radius`` / ``_include_frame_zero`` here) no longer matches the attrs class's fields. The original never reads this
    block at inference (omni_mot_causal_model.py:163; its DictConfig keeps the stale keys), so those settings were inert there
    whatever their values: they are dropped first, then the block takes ``upgrade_saved_multiview_attention`` -- the translation
    the original applies to every saved ``multiview_attention`` block (model.py:582 and the network's own config) and the route
    applies to the published base block (runtime/manifests/mot_hf.py) -- for the rest of the saved schema (the cross-view action
    flags into the mask, fields a document predates). The translation's band-expansion refusal belongs to the live base block;
    this block never refuses where the original generates.
    """
    values = upgrade_saved_flex_attention(block)
    mask = values.get("mask")
    if isinstance(mask, Mapping):
        values["mask"] = CausalFlexAttentionMaskConfig(**mask)
    return CausalFlexAttentionConfig(**values)
