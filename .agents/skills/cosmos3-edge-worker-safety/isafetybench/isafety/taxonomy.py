# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Task definition for binary industrial-hazard classification on iSafetyBench.

Single source of truth for the label set, the prompt and the answer schema, so a
training target can never drift from what is asked at inference time.

**Why binary.** iSafetyBench is described as an open-vocabulary *multi-label*
action-recognition benchmark, but the Hugging Face distribution contains only
``hazard/`` and ``normal/`` directories of MP4s — no caption fields, no
per-action annotations, no splits. The richer multi-label annotations live in
the project's GitHub repo, not in the download. Binary hazard-vs-normal is
therefore the task the data as-published supports; multi-label is a documented
extension, not something this recipe silently pretends to do.

**Do not compare these scores to an 8-way task.** Chance here is 50%, not 12.5%.
A binary accuracy of 0.75 is a far weaker result than an 8-way accuracy of 0.50,
and the two must not be put in the same column.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class HazardClass:
    class_id: int
    label: str  # the exact token the model must emit
    directory: str  # as distributed


CLASSES: tuple[HazardClass, ...] = (
    HazardClass(0, "normal", "normal"),
    HazardClass(1, "hazard", "hazard"),
)

BY_ID: dict[int, HazardClass] = {c.class_id: c for c in CLASSES}
BY_DIRECTORY: dict[str, HazardClass] = {c.directory: c for c in CLASSES}

# Chance level for a balanced binary test set — quoted next to every result so
# the number is read against the right floor.
CHANCE_ACCURACY = 0.5

CLASSIFY_PROMPT = """You are an industrial workplace-safety video analyst. Watch this video from an \
industrial or construction environment and decide whether it shows a hazardous incident or normal \
operation.

Answer "hazard" if the video shows an accident, a near-miss, unsafe behaviour, equipment failure, \
fire, a fall, a collision, or any event that endangers people or property.
Answer "normal" if the video shows routine work proceeding safely, with no incident.

Judge only what is visible. Neither answer is preferred: report what the video actually shows.

Respond with one line of JSON and nothing else, in exactly this form:
{"label": "<hazard|normal>"}"""

CAPTION_PROMPT = """You are an industrial workplace-safety video analyst. Describe what happens in \
this industrial or construction video in two or three sentences.

Cover, when visible: the setting and the equipment involved, how many people appear and what they \
are doing, and any sudden event such as a fall, collision, fire or equipment failure. Describe only \
what you can see; do not judge whether it is safe."""

# Cosmos3-Edge is a thinking model. Its chat template renders an assistant turn
# containing no think tags as "<think></think>" + content, while a generation
# prompt ends with an OPEN "<think>\n". Training on a bare target therefore puts
# the model in a state at inference it never saw, and it reasons for hundreds of
# tokens instead of answering. Prefixing the target makes the rendered training
# text start with exactly the inference prompt. (Learned the hard way on the
# worker-safety recipe; the notebook asserts this property.)
THINK_PREFIX = "<think>\n</think>\n"


def target_answer(class_id: int) -> str:
    """The JSON answer for ``class_id`` (no think block)."""
    return json.dumps({"label": BY_ID[class_id].label})


def training_target(class_id: int) -> str:
    """The assistant turn written into the SFT conversation."""
    return THINK_PREFIX + target_answer(class_id)


_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_WORD_RE = re.compile(r"\b(hazard|hazardous|normal|safe|unsafe)\b", re.IGNORECASE)

# Bare words the model may fall back to, mapped onto the two classes. "safe" and
# "unsafe" are accepted because the base model reaches for them unprompted.
_WORD_TO_ID = {
    "hazard": 1, "hazardous": 1, "unsafe": 1,
    "normal": 0, "safe": 0,
}


def parse_prediction(text: str) -> tuple[int | None, bool]:
    """Extract a predicted class id from a raw generation.

    Returns ``(class_id, json_ok)``. ``json_ok`` is tracked separately from
    accuracy because a model that classifies well but stops honouring the output
    contract is a different, separately actionable regression from one that
    simply guesses wrong. A bare word is accepted as a fallback so format
    collapse is scored as a format failure rather than an accuracy failure.
    """
    if not isinstance(text, str):
        return None, False

    for match in _JSON_OBJECT_RE.finditer(text):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        value = obj.get("label")
        if isinstance(value, str) and value.strip().lower() in _WORD_TO_ID:
            return _WORD_TO_ID[value.strip().lower()], True

    fallback = _WORD_RE.search(text)
    if fallback:
        return _WORD_TO_ID[fallback.group(1).lower()], False
    return None, False
