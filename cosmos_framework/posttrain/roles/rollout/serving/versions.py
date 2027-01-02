# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The engine weight version of every generated token.

The patched engine (``runtime/vllm-0.30.0.diff``, extension ``agent-token-trace-v5``) stamps each scheduler step with
the weight version it runs under and returns, per choice, ``weight_version_spans``: half-open
``{"start", "end", "weight_version"}`` intervals over exactly that choice's ``token_ids``. The engine takes a new
version only while paused with no step in flight, so a token's version names the weights that sampled it, never the
moment an HTTP chunk arrived.

A request record keeps the same shape over its ``output_token_ids``: offsets relative to the request's output,
contiguous from 0, equal neighbors merged, so a request no weight update interrupted holds one span and one that
sampled nothing holds none. On the wire a version is the engine's string; the record holds it as an int, or ``None``
for an engine that never received one (vLLM starts at ``"default"``: fixed-weight serving).

This module raises ``ValueError``; the proxy and the session turn it into ``EvidenceError``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

_SPAN_KEYS = frozenset({"start", "end", "weight_version"})


def _engine_weight_version(stamp: Any) -> int | None:
    """An engine's version string as the committed int version, ``None`` for an engine that holds none."""
    if stamp == "default":
        return None
    if not isinstance(stamp, str) or not (stamp.isascii() and stamp.isdigit()):
        raise ValueError(f"engine weight version {stamp!r} is not a committed version")
    return int(stamp)


def _span_bounds(span: Any, end: int) -> tuple[int, int]:
    if not isinstance(span, dict) or set(span) != _SPAN_KEYS:
        raise ValueError(f"malformed weight version span {span!r}")
    start, stop = span["start"], span["end"]
    if type(start) is not int or type(stop) is not int or start != end or stop <= start:
        raise ValueError(f"weight version span {span!r} does not continue the tokens at offset {end}")
    return start, stop


def extend_weight_version_spans(spans: list[JsonObject], delta: Any, tokens: int) -> None:
    """Append one engine choice's ``weight_version_spans``, covering exactly its ``tokens`` token ids, to a request's
    spans: offsets rebased past the tokens already held, versions parsed, the last span extended when its version
    continues."""
    if not isinstance(delta, list):
        raise ValueError("engine output carries no weight_version_spans (agent-token-trace-v5)")
    end = 0
    parsed: list[tuple[int, int, int | None]] = []
    for span in delta:
        start, end = _span_bounds(span, end)
        parsed.append((start, end, _engine_weight_version(span["weight_version"])))
    if end != tokens:
        raise ValueError(f"engine weight_version_spans cover {end} of {tokens} output tokens")
    offset = spans[-1]["end"] if spans else 0
    for start, stop, version in parsed:
        if spans and spans[-1]["weight_version"] == version:
            spans[-1]["end"] = offset + stop
        else:
            spans.append({"start": offset + start, "end": offset + stop, "weight_version": version})


def _span_versions(spans: Sequence[Any], tokens: int) -> list[tuple[int | None, int]]:
    """A request record's ``weight_version_spans`` as ``(weight_version, token count)`` in order, refusing spans that
    do not partition exactly its ``tokens`` output tokens or repeat a version across a boundary."""
    if not isinstance(spans, list):
        raise ValueError(f"weight_version_spans {spans!r} is not an array")
    parsed: list[tuple[int | None, int]] = []
    end = 0
    for span in spans:
        start, end = _span_bounds(span, end)
        version = span["weight_version"]
        if version is not None and (type(version) is not int or version < 0):
            raise ValueError(f"weight version span {span!r} names no committed version")
        if parsed and parsed[-1][0] == version:
            raise ValueError(f"weight version span {span!r} repeats the version of the span before it")
        parsed.append((version, end - start))
    if end != tokens:
        raise ValueError(f"weight version spans cover {end} of {tokens} output tokens")
    return parsed


def check_weight_version_spans(spans: Sequence[Any], tokens: int, admitted: int | None) -> None:
    """Refuse a completed generation whose spans do not partition its ``tokens`` output tokens, or, for a session
    admitted under a version, that holds a token sampled before it or versions that go back: the admission gate and
    the publication order make both impossible, so either is evidence of a broken engine contract."""
    versions = [version for version, _ in _span_versions(spans, tokens)]
    if admitted is not None and (
        any(type(version) is not int or version < admitted for version in versions) or versions != sorted(versions)
    ):
        raise ValueError(f"engines sampled under weight versions {versions} a session admitted under {admitted}")


def check_single_weight_version(spans: Sequence[Any], tokens: int, version: int | None) -> None:
    """Refuse spans that do not partition ``tokens`` output tokens or name any version but ``version``: an
    exact-version trainer trains every token as sampled by ``version``'s weights."""
    versions = [found for found, _ in _span_versions(spans, tokens)]
    if any(found != version for found in versions):
        raise ValueError(f"tokens sampled under weight versions {versions}, not only {version}")


def check_weight_version_window(spans: Sequence[Any], tokens: int, window_start: int, window_end: int) -> None:
    """Refuse spans that do not partition ``tokens`` output tokens or name a version outside the trainable window
    ``[window_start, window_end]``: a trainer at ``window_end`` that admits episodes a ``retract`` publication crossed
    trains tokens of every version in its window."""
    versions = [found for found, _ in _span_versions(spans, tokens)]
    if any(type(found) is not int or not window_start <= found <= window_end for found in versions):
        raise ValueError(f"tokens sampled under weight versions {versions}, outside [{window_start}, {window_end}]")


def trainable_window_start(admitted: Any, mode: Any, weight_version: int, min_weight_version: int | None) -> int | None:
    """The start of the window of weight versions a trainer at ``weight_version`` may train from a sample admitted
    under ``admitted`` in ``weight_update_mode`` ``mode``: ``None`` for exact-version training (its tokens must all
    name ``weight_version``); with ``min_weight_version``, a ``retract`` sample admitted in
    ``[min_weight_version, weight_version]`` trains tokens of ``[max(min_weight_version, admitted), weight_version]``
    (``check_weight_version_window``). Refuses any other admission."""
    if min_weight_version is not None and mode == "retract":
        if type(admitted) is not int or not min_weight_version <= admitted <= weight_version:
            raise ValueError(
                f"admitted under weight version {admitted}, outside [{min_weight_version}, {weight_version}]"
            )
        return max(min_weight_version, admitted)
    if admitted != weight_version:
        raise ValueError(f"admitted under weight version {admitted}, expected {weight_version}")
    return None


@dataclass(frozen=True)
class TokenVersionBounds:
    """The oldest and newest weight versions that sampled a set of tokens, and how many tokens there are.

    Used for the output of one request (``ActionSpan.sampled_versions``) and for the tokens one trajectory or group
    trains on (``trained_versions``: its final loss mask). The trained bounds leave out tokens the loss never sees: a
    shared prompt prefix, a subagent's generations, copied history, a masked truncated answer.
    """

    oldest_version: int
    newest_version: int
    tokens: int

    def __post_init__(self) -> None:
        if not (
            type(self.oldest_version) is int
            and type(self.newest_version) is int
            and type(self.tokens) is int
            and 0 <= self.oldest_version <= self.newest_version
            and self.tokens > 0
        ):
            raise ValueError(f"invalid token version bounds {self!r}")

    def to_json(self) -> dict[str, int]:
        return {"oldest_version": self.oldest_version, "newest_version": self.newest_version, "tokens": self.tokens}

    @classmethod
    def from_json(cls, raw: Any) -> TokenVersionBounds | None:
        """The bounds an event or checkpoint recorded, ``None`` for ``None``; refuses anything malformed."""
        if raw is None:
            return None
        if not isinstance(raw, dict) or set(raw) != {"oldest_version", "newest_version", "tokens"}:
            raise ValueError(f"invalid token version bounds {raw!r}")
        return cls(raw["oldest_version"], raw["newest_version"], raw["tokens"])


def span_version_bounds(spans: Sequence[Any], ranges: Iterable[tuple[int, int]]) -> TokenVersionBounds | None:
    """The bounds of the tokens in the half-open ``ranges``, read from one record's ``weight_version_spans`` in the
    same coordinates; ``None`` when the ranges hold no token.

    Every token in ``ranges`` must fall inside a span that names an int version: a gap, a ``None`` version
    (fixed-weight serving) or a range past the spans is refused rather than guessed."""
    placed: list[tuple[int, int, Any]] = []
    for span in spans:
        if not isinstance(span, dict) or set(span) != _SPAN_KEYS:
            raise ValueError(f"weight version span {span!r} is not {{start, end, weight_version}}")
        placed.append((span["start"], span["end"], span["weight_version"]))
    oldest: int | None = None
    newest: int | None = None
    count = 0
    for start, stop in ranges:
        if stop <= start:
            continue
        covered = 0
        for low, high, version in placed:
            lo, hi = max(start, low), min(stop, high)
            if lo >= hi:
                continue
            if type(version) is not int:
                raise ValueError(f"tokens [{lo}, {hi}) carry no committed weight version")
            covered += hi - lo
            oldest = version if oldest is None else min(oldest, version)
            newest = version if newest is None else max(newest, version)
        if covered != stop - start:
            raise ValueError(f"weight version spans cover {covered} of tokens [{start}, {stop})")
        count += covered
    if count == 0:
        return None
    assert oldest is not None and newest is not None
    return TokenVersionBounds(oldest, newest, count)


def merge_version_bounds(parts: Iterable[TokenVersionBounds | None]) -> TokenVersionBounds | None:
    """The bounds of the union of ``parts`` (rows, requests, answers); ``None`` when every part is ``None``."""
    found = [part for part in parts if part is not None]
    if not found:
        return None
    return TokenVersionBounds(
        min(part.oldest_version for part in found),
        max(part.newest_version for part in found),
        sum(part.tokens for part in found),
    )


__all__ = [
    "TokenVersionBounds",
    "check_single_weight_version",
    "check_weight_version_spans",
    "check_weight_version_window",
    "extend_weight_version_spans",
    "merge_version_bounds",
    "trainable_window_start",
    "span_version_bounds",
]
