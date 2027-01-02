# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The settings suffix-first drafting supports, checked the same way for a recipe and for a service file.

``GRPORolloutConfig`` checks its ``speculative_config`` and ``max_num_seqs``; ``RuntimeConfig`` checks the
``--speculative-config`` its engines receive and its ``max_num_seqs``, so a service built directly from JSON
cannot enable what the recipe refuses. Imports no vLLM.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cosmos_framework.posttrain.config.speculative import effective_speculative_method, normalize_speculative_config

_REQUIRED = {
    "method": ("dspark",),
    "draft_sample_method": ("probabilistic",),
    # The suffix draft is a point mass, which token-wise (standard) and block rejection sampling both verify exactly
    # (``speculator``); vLLM's default is standard.
    "rejection_sample_method": ("standard", "block"),
}
# Request slots are packed into 12 bits of an index value (``index.SLOT_BITS``).
_MAX_SEQS = 4096


def require_suffix_first_speculation(
    speculative_config: Mapping[str, Any] | None,
    max_num_seqs: int | None,
    *,
    setting: str,
    source: str,
    seqs_field: str,
) -> None:
    """Refuse settings that suffix-first drafting does not support or was not validated with (vLLM 0.30.0).

    Adaptive verification is refused because its confidence estimates come from DSpark's drafts, which the
    suffix drafts replace. ``setting``, ``source`` and ``seqs_field`` name the caller's fields in the errors.
    """
    config = normalize_speculative_config(speculative_config or {})
    # The method is the one the engine runs: an omitted method is inferred from the draft as vLLM infers it.
    resolved = {**config, "method": effective_speculative_method(config)}
    resolved.setdefault("rejection_sample_method", "standard")
    wrong = {key: resolved.get(key) for key, allowed in _REQUIRED.items() if resolved.get(key) not in allowed}
    if wrong:
        raise ValueError(f"{setting} requires {source} {_REQUIRED}; got {wrong}")
    if config.get("enable_adaptive_verification"):
        raise ValueError(f"{setting} cannot run with enable_adaptive_verification")
    if config.get("num_speculative_tokens_per_batch_size") is not None:
        raise ValueError(f"{setting} needs a fixed num_speculative_tokens (no num_speculative_tokens_per_batch_size)")
    if max_num_seqs is not None and max_num_seqs >= _MAX_SEQS:
        raise ValueError(f"{setting} supports {seqs_field} below {_MAX_SEQS}")
