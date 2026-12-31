# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Native-VLM context-parallel selectors: the model's CP bindings and its batch layout policy."""

from dataclasses import dataclass
from typing import Any

from torch import nn


@dataclass(frozen=True)
class ContextParallelBatchPolicy:
    """Preserve the native position layout and input-sharding stage.

    ``position_axes=None`` denotes [B,T]; an integer denotes [A,B,T].
    Packed positions are prepared by the model's native position routine.
    ``keep_full_inputs`` also retains text-only tokens until decoder entry.
    Otherwise only enabled multimodal batches defer sharding until fusion.
    """

    position_axes: int | None = None
    allow_multimodal: bool = False
    keep_full_inputs: bool = False
    requires_packed: bool = False


@dataclass(frozen=True)
class ContextParallelModelSpec:
    """Explicit native-model bindings for ``parallelize_vlm.apply_cp``.

    Module references are metadata, not additional registered parameters.
    Integrations validate native variants before returning this spec. Merely
    exposing q/k/v projections does not establish CP support. Position
    generation, attention kernels and loss precision stay with the model.

    Exactly one objective consumes the shard-local outputs. The native fused
    weighted CE (``fused_ce_enabled``) does so itself. ``external_objective``
    declares that the caller computes its own objective from those outputs. The
    caller must score each local position against its full-sequence next-token
    target and scale any trained loss so WORLD gradient averaging recovers the
    full-sequence objective; ``apply_cp`` cannot verify this.
    """

    decoder: nn.Module
    attention_modules: tuple[nn.Module, ...]
    text_config: Any
    fused_ce_enabled: bool
    position_axes: int | None
    keep_full_inputs: bool = False
    requires_packed: bool = False
    require_default_rope: bool = False
    decoder_packing_key: str | None = None
    fusion_module: nn.Module | None = None
    # The module whose forward encodes media into the complete row (the single-vision forward). When set,
    # each CP rank encodes only the frames whose visual tokens fall in its own token span.
    vision_module: nn.Module | None = None
    external_objective: bool = False
