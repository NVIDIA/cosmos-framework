# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Validate recipe-supplied caption examples and select replies for RoboLab evaluation.

The benchmark recipes define the style rules and optional in-context examples
(``icl``). V18 uses one greedy response. V66 also requests sampled responses
(``mbr``) and selects a valid caption based on length and word overlap.

With at least two valid candidates, ``fuse`` requests a second round of captions
that combine the candidates. The valid response closest to the target length
wins. If fusion fails, the first-round selection stands.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

EXEMPLAR_HEADER = (
    "\n\nExamples of expanded prompts in the expected style, written for other robot episodes "
    "(match their style, level of detail and length; do not copy their content):\n"
)
# The sentence opener the caption validator requires.
_NEXT_SENTENCE = re.compile(r"(?:^|[.!?]\s+)The immediate next action is\b")
_VARIANT_KEYS = {"embodiment", "name", "desc", "prompt_suffix", "icl", "mbr", "fuse"}
_ICL_KEYS = {"mode", "k", "select", "pool", "rewrite_next", "max_chars", "require_next", "ids"}
_MBR_KEYS = {"n", "temperature", "pick", "target_chars", "len_tol"}
_FUSE_KEYS = {"prompt", "max_cands", "n", "temperature", "target_chars"}


def word_f1(first: str, second: str) -> float:
    """Bag-of-words F1 between two captions."""
    a, b = Counter(re.findall(r"[a-z]+", first.lower())), Counter(re.findall(r"[a-z]+", second.lower()))
    overlap = sum((a & b).values())
    return 0.0 if not overlap else 2 * overlap / (sum(a.values()) + sum(b.values()))


def _keys(section: str, spec: dict[str, Any], allowed: set[str]) -> None:
    if unknown := set(spec) - allowed:
        raise ValueError(f"Unsupported caption variant {section} keys: {sorted(unknown)}")


def _positive(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"Caption variant {name} must be a positive integer")
    return value


def _temperature(value: Any) -> float:
    if not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Caption variant sampling temperature must be positive")
    return float(value)


@dataclass(frozen=True)
class CaptionExemplar:
    """One caption shown as a style example."""

    exemplar_id: str
    caption: str


@dataclass(frozen=True)
class CandidateSampling:
    """Sampled replies next to the greedy one, and the length-aware pick among the valid ones."""

    samples: int
    temperature: float
    target_chars: int
    len_tol: int


@dataclass(frozen=True)
class CandidateFusion:
    """One more turn in which the model merges its valid candidates into a final caption."""

    prompt: str
    max_candidates: int
    samples: int
    temperature: float
    target_chars: int


@dataclass(frozen=True)
class CaptionVariant:
    name: str
    embodiment: str
    prompt_suffix: str
    exemplars: tuple[CaptionExemplar, ...]
    sampling: CandidateSampling | None
    fusion: CandidateFusion | None

    @classmethod
    def from_config(cls, spec: dict[str, Any]) -> CaptionVariant:
        """Validate the fully composed variant. Workers need no access to recipe files."""
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) or not spec["name"].strip():
            raise ValueError("dense_caption.variant must be a mapping with a nonempty name")
        _keys("top-level", spec, _VARIANT_KEYS)
        exemplars: tuple[CaptionExemplar, ...] = ()
        if icl := spec.get("icl"):
            _keys("icl", icl, _ICL_KEYS)
            if icl.get("mode") != "text" or icl.get("select") != "fixed" or icl.get("rewrite_next") is not True:
                raise ValueError("Caption variants support only fixed text exemplars")
            num_exemplars = _positive(icl.get("k"), "icl.k")
            max_chars = icl.get("max_chars") or math.inf
            rows = icl.get("pool")
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) and isinstance(row.get("iid"), str) and isinstance(row.get("caption"), str)
                for row in rows
            ):
                raise ValueError("Caption variant icl.pool must be a list of examples with iid and caption")
            exemplars = tuple(
                CaptionExemplar(row["iid"], row["caption"])
                for row in rows
                if len(row["caption"]) <= max_chars
                and (not icl.get("require_next") or _NEXT_SENTENCE.search(row["caption"]))
            )
            if len({exemplar.exemplar_id for exemplar in exemplars}) != len(exemplars):
                raise ValueError("Caption exemplar ids must be unique")
            if len(exemplars) < num_exemplars:
                raise ValueError("The caption exemplar pool is smaller than icl.k")
            ids = icl.get("ids")
            if (
                not isinstance(ids, list)
                or len(ids) != num_exemplars
                or len(set(ids)) != len(ids)
                or not all(isinstance(i, str) for i in ids)
            ):
                raise ValueError("A fixed caption exemplar set lists icl.k distinct pool ids in icl.ids")
            by_id = {exemplar.exemplar_id: exemplar for exemplar in exemplars}
            if missing := [i for i in ids if i not in by_id]:
                raise ValueError(f"Fixed caption exemplars missing from the filtered pool: {missing}")
            exemplars = tuple(by_id[i] for i in ids)
        sampling = None
        if mbr := spec.get("mbr"):
            _keys("mbr", mbr, _MBR_KEYS)
            if mbr.get("pick") != "len_greedy":
                raise ValueError("Caption variants support the len_greedy candidate pick")
            sampling = CandidateSampling(
                samples=_positive(mbr.get("n"), "mbr.n"),
                temperature=_temperature(mbr.get("temperature", 0.7)),
                target_chars=_positive(mbr.get("target_chars", 1450), "mbr.target_chars"),
                len_tol=_positive(mbr.get("len_tol", 150), "mbr.len_tol"),
            )
        fusion = None
        if fuse := spec.get("fuse"):
            _keys("fuse", fuse, _FUSE_KEYS)
            if sampling is None:
                raise ValueError("Caption fusion needs sampled candidates (mbr)")
            if "{candidates}" not in fuse.get("prompt", ""):
                raise ValueError("The caption fusion prompt must contain {candidates}")
            fusion = CandidateFusion(
                prompt=fuse["prompt"],
                max_candidates=_positive(fuse.get("max_cands", 9), "fuse.max_cands"),
                samples=_positive(fuse.get("n"), "fuse.n"),
                temperature=_temperature(fuse.get("temperature", 0.7)),
                target_chars=_positive(fuse.get("target_chars", 1450), "fuse.target_chars"),
            )
        return cls(
            name=spec["name"],
            embodiment=spec["embodiment"],
            prompt_suffix=str(spec.get("prompt_suffix", "")),
            exemplars=exemplars,
            sampling=sampling,
            fusion=fusion,
        )

    @staticmethod
    def exemplar_block(exemplars: tuple[CaptionExemplar, ...]) -> str:
        if not exemplars:
            return ""
        return EXEMPLAR_HEADER + "\n".join(f"Example {j}: {x.caption}" for j, x in enumerate(exemplars, 1))


@dataclass
class CandidatePick:
    """Valid candidates (greedy first when it is valid) and the reply kept before fusion."""

    reply: str
    candidates: list[str]
    reply_index: int | None
    near_target: int | None


def pick_len_greedy(
    replies: list[str], has_greedy: bool, validate: Callable[[str], str | None], sampling: CandidateSampling
) -> CandidatePick:
    """Keep the greedy reply when its length is near the target, else the near-target sample closest to it.

    ``replies`` holds the greedy reply first when ``has_greedy``. With no greedy reply, or no valid reply near the
    target, the valid reply closest to the target length is kept. Fewer than two valid replies keep the first
    valid one (or the first reply, which then fails validation and falls back to the instruction).
    """
    valid = [(reply, caption) for reply in replies if (caption := validate(reply)) is not None]
    candidates = [caption for _, caption in valid]
    if len(valid) < 2:
        reply = valid[0][0] if valid else replies[0]
        return CandidatePick(reply, candidates, replies.index(reply) if valid else None, None)
    target, tolerance = sampling.target_chars, sampling.len_tol
    greedy = valid[0][1] if has_greedy and valid[0][0] == replies[0] else None
    near = [i for i, caption in enumerate(candidates) if abs(len(caption) - target) <= tolerance]
    if greedy is not None and 0 in near:
        best = 0
    elif greedy is not None and near:
        best = max(near, key=lambda i: (word_f1(candidates[i], greedy), -i))
    else:
        best = min(range(len(candidates)), key=lambda i: (abs(len(candidates[i]) - target), i))
    return CandidatePick(valid[best][0], candidates, replies.index(valid[best][0]), len(near))


def fusion_messages(
    messages: list[dict[str, Any]], candidates: list[str], fusion: CandidateFusion
) -> list[dict[str, Any]]:
    """Continue the caption conversation: the first candidate as the model's turn, then the fusion request."""
    listing = "\n".join(f"Candidate {j}: {c}" for j, c in enumerate(candidates[: fusion.max_candidates], 1))
    return [
        *messages,
        {"role": "assistant", "content": candidates[0]},
        {"role": "user", "content": fusion.prompt.replace("{candidates}", listing)},
    ]


def closest_valid(outputs: list[str], validate: Callable[[str], str | None], target: int) -> int | None:
    """Index of the valid output closest to ``target`` characters (earliest on ties), or None."""
    valid = [(i, caption) for i, output in enumerate(outputs) if (caption := validate(output)) is not None]
    return min(valid, key=lambda item: (abs(len(item[1]) - target), item[0]))[0] if valid else None
