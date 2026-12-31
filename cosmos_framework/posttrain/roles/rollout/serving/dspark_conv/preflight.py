# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""What a target checkpoint and a ``Qwen3DSparkConvModel`` draft must agree on, read from their files.

A draft is tied to a target by shape, not by identity: it shares the target's embedding and LM head and reads the
hidden states after a few of its layers. Any checkpoint of the same shape is accepted, whichever iteration or chat
template it serves; how well the draft predicts it is a measured property (accepted tokens per verification step),
not a check. One token is checked as well: the draft feeds its masked positions the embedding row ``mask_token_id``,
which training kept free of any token of the target's tokenizer.

Used by the service configuration before any engine starts and by the draft class when an engine builds it, so a
service built directly from JSON is checked too. Reads JSON files and safetensors headers only.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import ARCHITECTURE

# Tensor name parts of a draft export that carries its own vocabulary: input embedding, LM head, and the map of a
# reduced draft vocabulary (vLLM's ``d2t``; ``t2d`` is training-only and never loaded).
_VOCABULARY_PARTS = ("embed_tokens", "lm_head", "d2t")


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) else {}


def is_dspark_conv_draft(draft: str | None) -> bool:
    """Whether ``draft`` is a local draft export of this architecture."""
    if not isinstance(draft, str) or not draft:
        return False
    return ARCHITECTURE in (_json(Path(draft) / "config.json").get("architectures") or ())


def safetensors_names(path: Path) -> list[str]:
    """The tensor names of one safetensors file, from its header."""
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
    return [name for name in header if name != "__metadata__"]


def draft_vocabulary_tensors(draft: str) -> list[str]:
    """The embedding, LM-head and vocabulary-map tensors a draft export carries; empty when it shares the target's."""
    names: list[str] = []
    for file in sorted(Path(draft).glob("*.safetensors")):
        names.extend(name for name in safetensors_names(file) if any(part in name for part in _VOCABULARY_PARTS))
    return names


def _target_text_config(target: str) -> dict[str, Any]:
    config = _json(Path(target) / "config.json")
    if not config:
        raise ValueError(f"target checkpoint {target!r} has no config.json")
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def target_token_ids(target: str) -> set[int]:
    """Every token id the target's tokenizer defines: its vocabulary and its added tokens."""
    directory = Path(target)
    ids: set[int] = set()
    ids.update(int(key) for key in _json(directory / "tokenizer_config.json").get("added_tokens_decoder", {}))
    ids.update(int(value) for value in _json(directory / "added_tokens.json").values())
    vocabulary = _json(directory / "vocab.json")
    tokenizer = _json(directory / "tokenizer.json")
    if vocabulary:
        ids.update(int(value) for value in vocabulary.values())
    else:
        ids.update(int(value) for value in (tokenizer.get("model") or {}).get("vocab", {}).values())
    # Added tokens may live only in tokenizer.json, whichever file holds the base vocabulary.
    ids.update(int(token["id"]) for token in tokenizer.get("added_tokens") or ())
    if not ids:
        raise ValueError(f"target checkpoint {target!r} has no tokenizer files to read its token ids from")
    return ids


def check_draft_pair(target: str, draft: str) -> None:
    """Refuse a target and a draft that cannot run together; the message names both checkpoints.

    Checked: hidden size, attention head counts and vocabulary size are equal; the highest layer the draft reads
    exists in the target; the target runs each layer once (no loop); the draft's mask token id is an embedding row
    that the target's tokenizer leaves free.
    """
    draft_config = _json(Path(draft) / "config.json")
    if ARCHITECTURE not in (draft_config.get("architectures") or ()):
        raise ValueError(f"draft {draft!r} is not a {ARCHITECTURE} export (config.json architectures)")
    text = _target_text_config(target)
    dflash = draft_config.get("dflash_config") or {}
    problems: list[str] = []
    for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "vocab_size"):
        if draft_config.get(key) != text.get(key):
            problems.append(f"{key}: draft {draft_config.get(key)!r}, target {text.get(key)!r}")
    draft_vocab = draft_config.get("draft_vocab_size")
    if (
        draft_vocab is not None
        and draft_vocab != draft_config.get("vocab_size")
        and not draft_vocabulary_tensors(draft)
    ):
        problems.append(
            f"draft_vocab_size {draft_vocab!r} differs from vocab_size {draft_config.get('vocab_size')!r}, but the "
            "export carries no LM head or vocabulary map of its own"
        )
    layers = text.get("num_hidden_layers")
    taps = list(dflash.get("target_layer_ids") or ())
    if not taps:
        problems.append("the draft's dflash_config names no target_layer_ids")
    elif not isinstance(layers, int) or max(taps) + 1 > layers or min(taps) < 0:
        # vLLM reads id i as the state after i + 1 layers.
        problems.append(f"the draft reads the outputs of layers {taps}, the target has {layers!r} layers")
    if text.get("loop_enabled") or text.get("loop_v2_enabled"):
        problems.append("the target is a loop checkpoint: its core layers run more than once and have no single output")
    mask = dflash.get("mask_token_id", draft_config.get("mask_token_id"))
    vocab_size = text.get("vocab_size")
    if not isinstance(mask, int):
        problems.append("the draft's config names no mask_token_id")
    elif isinstance(vocab_size, int) and not 0 <= mask < vocab_size:
        problems.append(f"mask_token_id {mask} is outside the target's embedding table of {vocab_size} rows")
    elif mask in target_token_ids(target):
        problems.append(f"mask_token_id {mask} is a token of the target's tokenizer; the draft needs a free row")
    if problems:
        raise ValueError(f"speculative draft {draft!r} cannot run with target {target!r}: " + "; ".join(problems))
