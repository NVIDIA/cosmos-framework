# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Record one generation through a rollout Session's production begin/chunk/finish path."""

from __future__ import annotations

import json
from collections.abc import Callable
from uuid import uuid4

from cosmos_framework.posttrain.roles.rollout.serving.media import RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.tito import PreparedPrompt, condition_key
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject

REPLY = {"role": "assistant", "content": "The observation is consistent.", "reasoning": "Check the evidence."}


def admitted_spans(session: Session, tokens: int) -> list[JsonObject]:
    """The ``weight_version_spans`` of ``tokens`` output tokens no weight update interrupted: one span at the
    session's admitted version, none for no tokens."""
    return [{"start": 0, "end": tokens, "weight_version": session.metadata.get("weight_version")}] if tokens else []


def record_generation(
    session: Session,
    *,
    error: str | None = None,
    reply: dict = REPLY,
    spans: Callable[[Session, int], list[JsonObject]] = admitted_spans,
) -> dict:
    """``spans``: the ``weight_version_spans`` its output tokens arrive with (session, token count)."""
    chat = {"messages": [{"role": "user", "content": "Explain the observation."}]}
    prompt = tuple(json.dumps(chat).encode())
    output = list(json.dumps(reply).encode()) + [0]
    probabilities = [-float(index + 1) for index in range(len(output))]
    prepared = PreparedPrompt(
        uuid4().hex,
        uuid4().hex,
        None,
        "initial",
        prompt,
        prompt,
        None,
        RenderedPrompt(prompt, None, {}, ()),
        chat,
        condition_key(chat),
        False,
    )
    chunk = {
        "request_id": uuid4().hex,
        "worker_id": "lifecycle-wire-input",
        "prompt_token_ids": list(prompt),
        "choices": [
            {
                "index": 0,
                "text": reply["content"],
                "token_ids": output,
                "logprobs": {
                    "content": [
                        {"token": f"token_id:{token}", "logprob": probability}
                        for token, probability in zip(output, probabilities, strict=True)
                    ]
                },
                "finish_reason": None if error else "stop",
            }
        ],
    }
    session.begin(prepared, chat, NormalizedRequest("chat", chat, False, ()))
    session.chunk(prepared.request_id, chunk)
    session.finish(
        prepared,
        output,
        probabilities,
        reply,
        uuid4().hex,
        None if error else "stop",
        error,
        weight_version_spans=spans(session, len(output)),
    )
    return chunk
