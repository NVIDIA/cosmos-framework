# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""The streaming API on `vllm serve`, as a vLLM endpoint plugin.

vLLM calls `attach_router` while building its API app and `init_state` once its
engine client exists: the streaming routes then share the process and engine
with the OpenAI API in one server process. vLLM loads endpoint plugins only
when VLLM_PLUGINS names them; see `cosmos3_serving.plugins`.
"""

from ..configs.reasoner import StreamingSettings


class StreamingEndpointPlugin:
    """`vllm.endpoint_plugins` entry point registered by the cosmos3-serving wheel."""

    name = "cosmos3_streaming"
    required_tasks = ("generate",)

    def __init__(self):
        self._app = None

    def attach_router(self, app) -> None:
        if not StreamingSettings().enabled:
            return
        # Imports vLLM, so it loads only once streaming is enabled.
        from ..streaming.ws_router import attach_router

        self._app = app
        attach_router(app)

    async def init_state(self, engine_client, state, args) -> None:
        options = StreamingSettings()
        if not options.enabled:
            return
        from ..streaming.ws_router import init_streaming_state

        init_streaming_state(
            engine_client,
            self._app,
            max_sessions=options.max_sessions,
            max_video_segments=options.max_video_segments,
            idle_timeout_s=options.idle_timeout_s,
            rest_idle_timeout_s=options.rest_idle_timeout_s,
        )
