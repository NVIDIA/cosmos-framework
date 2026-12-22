# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Backend-neutral teacher-forcing replay attention configuration."""

from collections.abc import Mapping
from typing import Any, Literal, get_args

import attrs

from cosmos_framework.configs.base.defaults.multiview_attention import (
    ATTENTION_SCOPES,
    AttentionScope,
)

TeacherForcingKVImplementation = Literal["multiview_flex_kv", "singleview_threeway_kv"]
TEACHER_FORCING_KV_IMPLEMENTATIONS = get_args(TeacherForcingKVImplementation)

# Former selector names that saved and published configurations still carry, and the name each
# now means. ``multiview_maskless_kv`` selected run-table multiview replay when it was a separate
# implementation; multiview replay now has that one implementation on every Flex backend (cuDNN,
# Triton or FlashAttention-4), selected as ``multiview_flex_kv``.
TEACHER_FORCING_KV_IMPLEMENTATION_ALIASES: dict[str, TeacherForcingKVImplementation] = {
    "multiview_maskless_kv": "multiview_flex_kv",
}


def canonical_teacher_forcing_kv_implementation(value: Any) -> Any:
    """The current selector name for ``value``: a former name maps to its replacement, anything else is returned as is."""
    return TEACHER_FORCING_KV_IMPLEMENTATION_ALIASES.get(value, value) if isinstance(value, str) else value


TeacherForcingControlVisibility = Literal["global", "causal", "current"]
TEACHER_FORCING_CONTROL_VISIBILITIES = get_args(TeacherForcingControlVisibility)

TeacherForcingCleanPassCausality = Literal["frame", "chunk"]
TEACHER_FORCING_CLEAN_PASS_CAUSALITIES = get_args(TeacherForcingCleanPassCausality)


@attrs.define(slots=False)
class TeacherForcingReplayPolicyConfig:
    """Connectivity shared by every teacher-forcing K/V implementation."""

    # Which same-view control frames control, target-condition, and generated-target queries may read.
    control_visibility: TeacherForcingControlVisibility = attrs.field(
        default="global",
        validator=attrs.validators.in_(TEACHER_FORCING_CONTROL_VISIBILITIES),
    )

    # Let control queries additionally read target-conditioning RGB and cached/generated
    # clean RGB from strictly earlier replay chunks, intersected with the multiview scope.
    controls_read_strict_past_clean_rgb: bool = attrs.field(
        default=False,
        validator=attrs.validators.instance_of(bool),
    )

    # Whether clean-pass targets use frame-level or replay-chunk-level causal ordering.
    clean_pass_causality: TeacherForcingCleanPassCausality = attrs.field(
        default="frame",
        validator=attrs.validators.in_(TEACHER_FORCING_CLEAN_PASS_CAUSALITIES),
    )

    # The view/time footprint shared by replay target and control-to-clean-RGB edges.
    multiview_attention_scope: AttentionScope = attrs.field(
        default="all_views",
        validator=attrs.validators.in_(ATTENTION_SCOPES),
    )

    # Under the decomposed scope, replace equal frame indexes with a bounded
    # non-negative capture-time gap so sensors with different rates can align.
    decomposed_temporal_window_seconds: float | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),
    )

    def __attrs_post_init__(self) -> None:
        """Reject replay graphs that can relay future RGB through global control K/V."""
        self.validate()

    def validate(self) -> None:
        """Recheck cross-field invariants after config resolution or mutation."""
        if self.control_visibility == "global" and self.controls_read_strict_past_clean_rgb:
            raise ValueError(
                "controls_read_strict_past_clean_rgb requires causal or current control_visibility; "
                "global control visibility can relay future clean RGB through control states."
            )


# Keys saved and published replay policies may carry but this class no longer has.
# ``deduplicate_cross_view``: the removed maskless replay merged same-view and cross-view
# partitions and, unless it was set, counted their overlapping keys twice. Replay now evaluates
# one visibility rule (cuDNN intervals or a Triton block mask) that counts every visible key once,
# as its True setting did, so the key has nothing left to select. A saved True is dropped. A saved
# False (including the omitted default) under maskless decomposed replay asked for double
# counting. The old Flex path never used the flag. No replay implements double counting any
# more, so it is refused. Other scopes have no cross-view partition, so False there (the field's old
# default, saved by every older single-view student) never changed anything and is dropped too.
REMOVED_REPLAY_POLICY_KEYS: tuple[str, ...] = ("deduplicate_cross_view",)


def upgrade_saved_replay_policy(values: Mapping[str, Any], *, implementation: str) -> dict[str, Any]:
    """A saved replay-policy block as constructor arguments: exporter metadata (``_``-prefixed keys) and removed keys dropped.

    Use the original selector before aliasing. Only maskless replay could count a key twice.
    """
    decomposed = values.get("multiview_attention_scope", "all_views") == "decomposed"
    if implementation == "multiview_maskless_kv" and decomposed and not values.get("deduplicate_cross_view", False):
        raise ValueError(
            "teacher_forcing_replay_policy.deduplicate_cross_view=False is no longer supported: the option was "
            "removed and decomposed multiview replay always counts each visible key once (the former True "
            "behavior). Older maskless configs defaulted to False. Set it to True only to opt into the new weighting."
        )
    return {
        key: value for key, value in values.items() if not key.startswith("_") and key not in REMOVED_REPLAY_POLICY_KEYS
    }
