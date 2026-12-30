# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Model-owned vision checks shared by live TITO and independently read recordings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

INVALID_VISION_TOKENS = "invalid_vision_tokens"


@dataclass(frozen=True)
class VisionIssue:
    """One fault, never a reference to a prompt, media or an exception traceback."""

    source: Literal["generated", "prompt"]
    position: int
    token: int | None
    token_type: str
    message: str
    request_id: str | None = None
    segment: int | None = None
    weight_version: int | None = None

    def locate(
        self,
        request_id: str,
        weight_version: int | None,
        *,
        offset: int = 0,
        segment: int | None = None,
        output_start: int = 0,
        spans: Sequence[Mapping[str, Any]] = (),
    ) -> VisionIssue:
        """Rebase a delta to the unshifted sequence. Retract may have changed the sampler mid-request."""
        position = offset + self.position
        if self.source == "generated" and spans:
            weight_version = next(
                s["weight_version"] for s in spans if s["start"] <= position - output_start < s["end"]
            )
        return replace(self, request_id=request_id, segment=segment, position=position, weight_version=weight_version)


class VisionValidator(Protocol):
    @property
    def identity(self) -> dict[str, int]: ...

    def validate_generated_tokens(self, token_ids: Sequence[int]) -> VisionIssue | None: ...

    def validate_prompt_tokens(
        self,
        token_ids: Sequence[int],
        *,
        placeholders: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        grids: Mapping[str, Sequence[Sequence[int]]] | None = None,
    ) -> VisionIssue | None: ...
