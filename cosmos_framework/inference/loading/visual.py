# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The reasoner's visual tower and multimodal processor of a published snapshot.

The original built both only for the models whose registry document set ``include_visual: true`` (Cosmos3-Nano and
Cosmos3-Super, ``packages/cosmos3/cosmos3/configs/model``). Their publications carry no such flag: they bundle the tower's
weights under ``vision_encoder/`` and the Qwen3-VL processor files at the snapshot root.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot


def bundles_visual_tower(snapshot: DiffusersSnapshot) -> bool:
    """Whether a snapshot is a Qwen3-VL publication that ships the reasoner's visual tower (never Edge)."""
    return (
        any(shard.startswith("vision_encoder/") for shard in snapshot.weight_map.values())
        and snapshot.family == "qwen3_vl"
    )


def bundles_edge_visual_tower(snapshot: DiffusersSnapshot) -> bool:
    """Edge hydrates its SigLIP tower on the first image or video request."""
    return (
        any(shard.startswith("vision_encoder/") for shard in snapshot.weight_map.values())
        and snapshot.family == "nemotron"
    )


def load_snapshot_vlm_processor(snapshot: DiffusersSnapshot) -> Any:
    """The multimodal processor the reasoner prefill templates a medium with, from the snapshot's own files."""
    from cosmos_framework.data.reasoner.processors.factory import build_processor
    from cosmos_framework.data.sequence_packing.common.modality import add_special_tokens

    if bundles_edge_visual_tower(snapshot):
        return build_processor(str(snapshot.path), use_native_edge_processor=True)
    if not bundles_visual_tower(snapshot):
        raise ValueError(
            f"The reasoner requires a snapshot that bundles vision_encoder/ weights; '{snapshot.path}' has none."
        )
    # legacy: Cosmos3-Nano.yaml / Cosmos3-Super.yaml ``build_processor_lazy`` -- here the local artifact mode
    processor = build_processor(str(snapshot.path))
    add_special_tokens(processor.tokenizer)  # legacy: omni_mot_model.py:set_up_tokenizers
    return processor
