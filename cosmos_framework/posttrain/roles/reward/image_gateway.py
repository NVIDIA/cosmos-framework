# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Scalar image rewards from a synchronous chat-completions gateway."""

from __future__ import annotations

import base64
import io
import json
import time
from math import isfinite

import torch
from PIL import Image

from cosmos_framework.posttrain.config.rl import ImageRewardConfig
from cosmos_framework.posttrain.roles.reward.image import HTTPImageRewardClient, ImageRewardClient, ImageRewardRequest
from cosmos_framework.posttrain.roles.reward.video import (
    BoundedHTTPRewardClient,
    VideoRewardError,
    VideoRewardFailureCategory,
    VideoRewardResult,
    _HTTPResponse,
)

# curl exits with these before any HTTP request bytes are sent: DNS failure, refused connection,
# and a failed TLS handshake.
_UNSENT_TRANSPORT_EXIT_CODES = frozenset({6, 7, 35})


class ChatImageRewardClient(BoundedHTTPRewardClient):
    """Submit one image, accepting only one finite scalar assistant response.

    Compatible with the reward gateway in tracked change. The service exposes no idempotency
    key or cancellation, so a request is resent only when it cannot have been scored.
    Deployment revision is operator-declared provenance, not an attestation of remote
    model weights.
    """

    def __init__(self, config: ImageRewardConfig) -> None:
        if not config.image_gateway.model:
            raise ValueError("chat image reward client requires image_gateway configuration")
        super().__init__(config)
        self.model: str = config.image_gateway.model
        self.response_model: str = config.image_gateway.response_model or self.model
        self.url: str = self.endpoints["REMOTE_REWARD_CHAT_URL"]

    def _post_with_retries(self, payload: bytes, *, deadline_monotonic: float) -> tuple[_HTTPResponse, int]:
        """Resend identical request bytes only when the scorer cannot have scored the request.

        Only pre-send curl failures establish that guarantee. HTTP 429/503 alone do not:
        no deployed service contract proves they precede scoring. A read timeout,
        dropped connection or HTTP response is final, with no ambiguous POST replay.
        """
        last_error: VideoRewardError | None = None
        for attempt in range(self.config.pull_max_attempts):
            try:
                response = self._post(
                    self.url,
                    payload=payload,
                    content_type="application/json",
                    deadline_monotonic=deadline_monotonic,
                )
                return response, attempt
            except VideoRewardError as error:
                if error.transport_exit_code not in _UNSENT_TRANSPORT_EXIT_CODES:
                    raise
                last_error = error
            if attempt + 1 == self.config.pull_max_attempts:
                break
            time.sleep(min(self.config.poll_interval_s, self._remaining(deadline_monotonic)))
        if last_error is None:
            raise RuntimeError("image reward retries ended without a response or error")
        raise last_error

    def score(self, request: ImageRewardRequest, *, deadline_monotonic: float) -> VideoRewardResult:
        self._remaining(deadline_monotonic)
        if request.image.dtype is not torch.uint8 or request.image.device.type != "cpu":
            raise VideoRewardError("protocol", "image reward wire tensor must be CPU uint8")
        if request.image.ndim != 4 or request.image.shape[0] != 1 or request.image.shape[-1] != 3:
            raise VideoRewardError("protocol", "chat image reward wire tensor must be [1,H,W,3]")
        if request.image.shape[1] < 1 or request.image.shape[2] < 1:
            raise VideoRewardError("protocol", "chat image reward requires a non-empty image")
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise VideoRewardError("protocol", "chat image reward requires a non-empty prompt")
        image_bytes = io.BytesIO()
        Image.fromarray(request.image[0].numpy()).save(image_bytes, format="PNG")  # [H,W,3]
        encoded = base64.b64encode(image_bytes.getvalue()).decode("ascii")
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": request.prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                    ],
                }
            ],
        }
        response, transport_retries = self._post_with_retries(
            json.dumps(payload, allow_nan=False).encode("utf-8"),
            deadline_monotonic=deadline_monotonic,
        )
        if response.status_code != 200:
            category: VideoRewardFailureCategory = "timeout" if response.status_code in (408, 504) else "protocol"
            raise VideoRewardError(category, f"image reward gateway returned HTTP {response.status_code}")
        body = response.json_object(operation="chat completion")
        service_id = body.get("id")
        if not isinstance(service_id, str) or not service_id.strip() or body.get("model") != self.response_model:
            raise VideoRewardError("protocol", "image reward response requires an id and the expected response model")
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise VideoRewardError("protocol", "image reward response requires exactly one choice")
        choice = choices[0]
        message = choice.get("message")
        if (
            choice.get("finish_reason") != "stop"
            or not isinstance(message, dict)
            or message.get("role") != "assistant"
            or message.get("tool_calls")
            or message.get("function_call")
            or message.get("refusal")
            or not isinstance(message.get("content"), str)
        ):
            raise VideoRewardError(
                "protocol", "image reward response must contain a completed scalar assistant message"
            )
        try:
            score = float(message["content"].strip())
        except ValueError as error:
            raise VideoRewardError("protocol", "image reward assistant content must be numeric") from error
        if not isfinite(score):
            raise VideoRewardError("nonfinite", "image reward assistant score must be finite")
        self._remaining(deadline_monotonic)
        return VideoRewardResult(
            score=score, service_id=service_id, poll_attempts=0, transport_retries=transport_retries
        )


def build_image_reward_client(config: ImageRewardConfig) -> ImageRewardClient:
    """Select the configured image wire protocol without changing reward ownership."""
    if config.image_gateway.model:
        return ChatImageRewardClient(config)
    return HTTPImageRewardClient(config)
