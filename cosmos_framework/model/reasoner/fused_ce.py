# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared fused weighted loss and explicit native-model bindings.

A binding supplies hidden states from its native fusion/decoder path and reads
the current gathered output weight. The loss adapter owns backend selection,
CP-global weighting and the shared scalar result; it does not discover model
support from class names or replace native positions, attention or fusion.

Both backends fuse the LM-head projection and cross entropy while the FSDP
root still holds its gathered weight, without materializing full [B,T,V]
logits. Model bindings only supply native hidden states and the current head.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch

from cosmos_framework.contracts.loss_statistics import LossStatistics


class FusedWeightedCEOutput(NamedTuple):
    """Scalar objective produced inside the FSDP root, before its weights reshard."""

    loss: torch.Tensor
    stats: LossStatistics


@dataclass(frozen=True)
class FusedWeightedCEModelSpec:
    """Native hidden forward and its bias-free vocabulary-projection weight.

    Callbacks are metadata, not registered modules or additional parameters.
    Read the weight on every forward so FSDP re-gathers and native module
    replacements do not leave the loss pointing at an old parameter. The
    hidden callback preserves the integration's projection-input precision.
    """

    forward_hidden: Callable[..., torch.Tensor]
    head_weight: Callable[[], torch.Tensor]


def native_packed_forward_kwargs(kwargs: dict[str, Any], *, packing_key: str) -> dict[str, Any]:
    """Translate shared prepared boundaries to a native packed-forward keyword.

    This changes only the calling convention. It neither repacks tokens nor
    regenerates positions; the native integration still owns those semantics.
    """
    native = dict(kwargs)
    boundaries = native.pop("cu_seq_lens_q", None)
    kv_boundaries = native.pop("cu_seq_lens_k", None)
    maximum = native.pop("max_length_q", None)
    kv_maximum = native.pop("max_length_k", None)
    if boundaries is None:
        if kv_boundaries is not None or maximum is not None or kv_maximum is not None:
            raise ValueError("Incomplete native packed attention metadata")
        return native
    if (
        not isinstance(boundaries, torch.Tensor)
        or boundaries.dtype != torch.int32
        or boundaries.ndim != 1
        or boundaries is not kv_boundaries
        or not isinstance(maximum, int)
        or maximum <= 0
        or maximum != kv_maximum
    ):
        raise ValueError("Native packing requires shared int32 Q/KV boundaries and Python maximum lengths")
    native[packing_key] = {"cu_seqlens": boundaries, "max_seqlen_in_batch": maximum}
    return native
