# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming-video caption API for the Cosmos3 Reasoner (WebSocket).

Exposes the per-frame streaming-VLM caption loop (one rendered frame in, one
text report out, with engine-side rolling KV/encoder/mRoPE retention) over a
single stateful WebSocket so external harnesses can drive the real model:

    WS /v1/streaming/ws
        -> {"op": "create", ...}  -> {"op": "created", "session_id": ...}
        -> <binary frame> | {"op": "frame", "image_b64": ...}
                                  -> {"op": "frame", "frame_index": N, ...}
        -> {"op": "delete"}       -> {"op": "closed", "frames": N}

One session per connection: connecting creates it, disconnecting deletes it.
That binding is the point — a dropped TCP connection cannot leak a session's
KV and encoder-cache state, which is the dominant failure mode of a
request-scoped HTTP equivalent.

``protocol``/``chunking``/``session``/``serving`` are carried over from the
streaming-vLLM branch (``vllm/entrypoints/openai/streaming/``) so the engine
contract stays identical; only ``ws_router`` and the multi-session admission
policy in ``serving`` are Cosmos3-specific. Keep divergence minimal so fixes can
flow both ways.
"""
