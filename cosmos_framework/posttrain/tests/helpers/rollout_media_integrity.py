# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Small image-bearing generation recorded through the production Session lifecycle.

The image's data URL is long enough to be stored as a reference to its original (``trace_refs``), and the
request's features name one processed object, as an engine's render returns them.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image

from cosmos_framework.posttrain.roles.rollout.serving.media import MediaOccurrence, RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.tito import PreparedPrompt, condition_key
from cosmos_framework.posttrain.tests.helpers.agent_session import admitted_spans
from cosmos_framework.posttrain.tests.helpers.byte_family import QwenBytes


def media_generation(directory: Path) -> tuple[Session, dict]:
    directory.mkdir(parents=True)
    # Incompressible pixels: the PNG's data URL is several kilobytes.
    noise = b"".join(hashlib.sha256(index.to_bytes(4, "big")).digest() for index in range(96))
    image = Image.frombytes("RGB", (32, 32), noise)
    original, decoded = directory / "original.png", directory / "decoded.rgb"
    image.save(original)
    decoded.write_bytes(image.tobytes())
    item = b"\x82processed image item" * 8
    processed = directory / (hashlib.sha256(item).hexdigest() + ".mm")
    processed.write_bytes(item)
    artifacts = {
        key: {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
        }
        for key, path in (("original", original), ("decoded", decoded))
    }
    url = "data:image/png;base64," + base64.b64encode(original.read_bytes()).decode()
    chat = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}
    prompt = tuple(json.dumps(chat).encode())
    media = MediaOccurrence(0, 0, "image", artifacts["original"]["sha256"], artifacts["decoded"]["sha256"], artifacts)
    features = {
        "mm_hashes": {"image": ["image-hash"]},
        "mm_placeholders": {"image": [{"offset": 0, "length": 1}]},
        "kwargs_refs": {
            "image": [{"path": str(processed.resolve()), "sha256": hashlib.sha256(item).hexdigest(), "size": len(item)}]
        },
    }
    prepared = PreparedPrompt(
        uuid4().hex,
        uuid4().hex,
        None,
        "initial",
        prompt,
        prompt,
        features,
        RenderedPrompt(prompt, features, {}, (media,)),
        chat,
        condition_key(chat),
        False,
    )
    session = Session(
        {"task_id": "media-evidence", "agent": "codex", "agent_version": "0.155.1"}, QwenBytes((0,)), "wire-input"
    )
    original_request = {**chat, "max_tokens": 2}
    reply = {"role": "assistant", "content": "A blue image."}
    session.begin(prepared, original_request, NormalizedRequest("chat", prepared.chat, False, ()))
    session.chunk(
        prepared.request_id,
        {
            "request_id": uuid4().hex,
            "worker_id": "media-worker",
            "prompt_token_ids": list(prompt),
            "mm_placeholders": features["mm_placeholders"],
            "choices": [
                {
                    "index": 0,
                    "text": reply["content"],
                    "token_ids": [1, 0],
                    "finish_reason": "stop",
                    "logprobs": {
                        "content": [{"token": "token_id:1", "logprob": -0.5}, {"token": "token_id:0", "logprob": -0.25}]
                    },
                }
            ],
        },
    )
    session.finish(
        prepared, [1, 0], [-0.5, -0.25], reply, uuid4().hex, "stop", weight_version_spans=admitted_spans(session, 2)
    )
    return session, original_request
