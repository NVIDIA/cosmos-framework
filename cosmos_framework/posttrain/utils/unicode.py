# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Text of a trajectory as Unicode scalar values, which UTF-8 and the ATIF reader both accept.

A model can emit half of a UTF-16 surrogate pair as a JSON ``\\udXXX`` escape, for example inside a tool call's
arguments. Decoding that JSON (``json.loads``, Node's ``JSON.parse``) keeps the lone half in the string, where it
cannot be encoded as UTF-8, and the escape a JSON writer falls back to is refused by Harbor's ATIF reader
(``Trajectory.model_validate_json``). Each ATIF producer (the Harbor agent adapters' converters and the rollout
proxy's session ATIF) passes its trajectory through ``scalar_text`` before writing it. The dsh SILA bundle, a training
record, uses it only to detect such text and refuses the episode instead of repairing it.
"""

from __future__ import annotations

import re
from typing import cast

from pydantic import JsonValue

_SURROGATE = re.compile("[\ud800-\udfff]")


def scalar_text(value: JsonValue) -> JsonValue:
    """``value`` with each unpaired surrogate replaced by U+FFFD; a complete pair becomes its character.

    U+FFFD is what a UTF-8 encoder substitutes; Claude Code's next request carried it in the same place. An object
    keeps every field: a key that needs no repair keeps its name, and a repaired key that would take a name already
    used gets the first free ``#2``, ``#3``, … suffix, so neither value overwrites the other.
    """
    if isinstance(value, str):
        if _SURROGATE.search(value) is None:
            return value
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    if isinstance(value, list):
        return [scalar_text(item) for item in value]
    if isinstance(value, dict):
        names = {key: key for key in value if _SURROGATE.search(key) is None}
        taken = set(names)
        for key in value:
            if key in names:
                continue
            name = base = cast(str, scalar_text(key))
            number = 1
            while name in taken:
                number += 1
                name = f"{base}#{number}"
            names[key] = name
            taken.add(name)
        return {names[key]: scalar_text(item) for key, item in value.items()}
    return value
