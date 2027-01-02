# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Public Proxy test harness: official Qwen rendering/parser, controlled Engine HTTP evidence."""

from __future__ import annotations

import asyncio
import base64
import copy
import importlib.metadata
import io
import json
import os
import secrets
import socket
import tarfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.families import DEFAULT_FAMILY, load_family
from cosmos_framework.posttrain.roles.rollout.serving.identity import EXTENSION, SINGLE_TURN_ENGINE_KEY
from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app
from cosmos_framework.posttrain.roles.rollout.serving.types import ClientProtocol, JsonObject

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from vllm.config import ModelConfig


@dataclass(frozen=True)
class AgentModel:
    path: Path
    revision: str
    tokenizer: PreTrainedTokenizerBase
    config: ModelConfig


@pytest.fixture(scope="module")
def agent_model() -> AgentModel:
    return load_agent_model("POSTTRAIN_AGENT_TEST_MODEL")


@pytest.fixture(scope="module")
def qwen3_model() -> AgentModel:
    """A Qwen3 checkpoint directory (tokenizer and config suffice), for the ``Qwen3`` model family."""
    return load_agent_model("POSTTRAIN_QWEN3_TEST_MODEL", max_model_len=32768)


def load_agent_model(variable: str, *, max_model_len: int = 65536, revision: str | None = None) -> AgentModel:
    """Local exports can supply their revision explicitly instead of HF download metadata."""
    value = os.environ.get(variable)
    if not value:
        pytest.skip(f"Requires the pinned agent runtime and {variable}")
    if importlib.metadata.version("vllm") != "0.30.0":
        pytest.skip("Requires the serving runtime's vLLM 0.30.0")
    from transformers import AutoTokenizer
    from vllm.config import ModelConfig
    from vllm.tokenizers.hf import get_cached_tokenizer

    path = Path(value)
    if revision is None:
        revision = (path / ".cache/huggingface/download/tokenizer_config.json.metadata").read_text().splitlines()[0]
    tokenizer = get_cached_tokenizer(AutoTokenizer.from_pretrained(path, local_files_only=True))
    config = ModelConfig(model=str(path), tokenizer=str(path), dtype="bfloat16", max_model_len=max_model_len)
    return AgentModel(path, revision, tokenizer, config)


def family_template(model_family: str) -> str | None:
    """The chat template the engines load for ``model_family`` (``vllm serve --chat-template``); None is the
    model's own."""
    template_file = load_family(model_family).chat_template
    return Path(template_file).read_text() if template_file is not None else None


def render_text(model: AgentModel, template: str | None, chat: JsonObject) -> list[int]:
    """The prompt token ids vLLM's chat pipeline renders for a text-only render request."""
    from vllm.entrypoints.chat_utils import parse_chat_messages
    from vllm.renderers.hf import resolve_chat_template_content_format, safe_apply_chat_template

    content_format = resolve_chat_template_content_format(
        chat_template=template,
        tools=chat.get("tools"),
        given_format="auto",
        tokenizer=model.tokenizer,
        model_config=model.config,
    )
    conversation, mm_data, _ = parse_chat_messages(
        copy.deepcopy(chat["messages"]), model.config, content_format=content_format
    )
    assert mm_data is None
    return safe_apply_chat_template(
        model.config,
        model.tokenizer,
        conversation,
        tokenize=True,
        tools=chat.get("tools"),
        chat_template=template,
        add_generation_prompt=chat.get("add_generation_prompt", True),
        **chat.get("chat_template_kwargs", {}),
    )


def version_spans(versions: list[str]) -> list[JsonObject]:
    """The patched engine's ``weight_version_spans`` of tokens sampled under ``versions``, one per token."""
    spans: list[JsonObject] = []
    for offset, version in enumerate(versions):
        if spans and spans[-1]["weight_version"] == version:
            spans[-1]["end"] = offset + 1
        else:
            spans.append({"start": offset, "end": offset + 1, "weight_version": version})
    return spans


def request_body(protocol: ClientProtocol, *, stream: bool, budget: int = 128) -> JsonObject:
    body: JsonObject = {"model": "fixture", "stream": stream}
    user = {"role": "user", "content": "Use run_command to echo hello."}
    tool = {"name": "run_command", "description": "Run a shell command."}
    parameters = {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}
    if protocol == "chat":
        body.update(
            messages=[user],
            tools=[{"type": "function", "function": {**tool, "parameters": parameters}}],
            tool_choice="auto",
            max_tokens=budget,
            chat_template_kwargs={"enable_thinking": False},
        )
    elif protocol == "responses":
        body.update(
            input=[user],
            tools=[{"type": "function", **tool, "parameters": parameters}],
            tool_choice="auto",
            max_output_tokens=budget,
            reasoning={"effort": "none"},
        )
    else:
        body.update(
            messages=[user],
            tools=[{**tool, "input_schema": parameters}],
            max_tokens=budget,
            thinking={"type": "disabled"},
        )
    return body


@dataclass
class ProxyHarness:
    model: AgentModel
    app: FastAPI
    client: httpx.AsyncClient
    admin: dict[str, str]
    producer: dict[str, str]
    text: str = "The observation is consistent."
    reason: str = "stop"
    requests: list[JsonObject] = field(default_factory=list)
    aborts: list[JsonObject] = field(default_factory=list)
    # The worker id of the engine that served each render, in order.
    renders: list[str] = field(default_factory=list)
    # The chat request the proxy sent with each render, in order: its sampling keys are what the engine samples with.
    render_requests: list[JsonObject] = field(default_factory=list)
    # When set, the Engine holds each generation after its first chunk until the event is set.
    hold: asyncio.Event | None = None
    # The routed experts the Engine returned for each generation, in order (``routed_experts`` engines).
    routing: list[np.ndarray] = field(default_factory=list)
    # The weight version the engines hold, as vLLM reports it: "default" until a replica loads a version.
    engine_version: str = "default"
    # When set, the engine weight version of each generated token instead of ``engine_version`` for all of them.
    token_versions: list[str] | None = None
    # When set, the Engine answers each generation with this HTTP status and JSON body instead of a stream.
    reject: tuple[int, JsonObject] | None = None
    # When set, the Engine sends no response headers for a generation until the event is set.
    accept: asyncio.Event | None = None
    # When set, the Engine answers no render until the event is set.
    render_hold: asyncio.Event | None = None
    # When set, a streaming Engine sends this error record after its first chunk, as vLLM reports what it refuses
    # after its own 200 (``ErrorResponse.error``), and ends the stream.
    stream_error: JsonObject | None = None

    fence: str | None = None

    async def weight(self, action: str, **body: Any) -> httpx.Response:
        return await self.client.post(
            "/admin/weights/" + action, headers=self.producer, json={"fence": self.fence, **body}
        )

    async def suspend(self) -> None:
        result = (await self.weight("suspend")).raise_for_status().json()
        self.fence = result["fence"]

    async def load_replica(self, index: int, version: int) -> None:
        plan = [[["fixture", [1], "torch.float32"]]]
        bucket = {"names": ["fixture"], "shapes": [[1]], "dtype_names": ["float32"], "tensor_sizes": [4]}
        for action, body in (
            ("plan", {"weight_version": version, "plan": plan}),
            ("start", {}),
            ("bucket", {"index": 0, "update_info": bucket}),
            ("finish", {}),
            ("ready", {"weight_version": version}),
        ):
            (await self.weight(f"replicas/{index}/{action}", **body)).raise_for_status()
        self.engine_version = str(version)

    async def publish(self, version: int, *, suspended: bool = False) -> None:
        if not suspended:
            await self.suspend()
        for index in range(len(self.app.state.proxy.pool.urls)):
            await self.load_replica(index, version)
        (await self.weight("publish", weight_version=version)).raise_for_status()

    async def open(self, purpose: str = "evaluation", **session: object) -> tuple[str, dict[str, str]]:
        response = await self.client.post(
            "/admin/sessions",
            headers=self.admin,
            json={
                "attempt_id": secrets.token_hex(8),
                "agent": "regression",
                "task_id": "controlled-engine",
                "purpose": purpose,
                **session,
            },
        )
        response.raise_for_status()
        body = response.json()
        return body["session_id"], {"Authorization": "Bearer " + body["access_token"]}

    async def summary(self, session_id: str) -> dict:
        response = await self.client.get("/admin/sessions/" + session_id, headers=self.admin)
        response.raise_for_status()
        return response.json()

    async def action(self, session_id: str, action: str) -> dict:
        response = await asyncio.wait_for(
            self.client.post(f"/admin/sessions/{session_id}/{action}", headers=self.admin), 5
        )
        response.raise_for_status()
        return response.json()

    async def trajectory(
        self, session_id: str, parts: tuple[str, ...] = ("segments", "requests", "atif")
    ) -> dict[str, object]:
        """The JSON members of the session's trajectory archive, and each ``routing/*.npy`` member as an array."""
        response = await self.client.post(
            f"/admin/sessions/{session_id}/trajectory", headers=self.admin, json={"parts": list(parts)}
        )
        response.raise_for_status()
        members: dict[str, object] = {}
        with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:*") as archive:
            for member in archive.getmembers():
                if member.isfile() and member.name.endswith(".json"):
                    members[member.name] = json.load(archive.extractfile(member))
                elif member.isfile() and member.name.endswith(".npy"):
                    members[member.name] = np.load(io.BytesIO(archive.extractfile(member).read()), allow_pickle=False)
                elif member.isfile() and member.name.endswith(".jsonl"):
                    members[member.name] = archive.extractfile(member).read().decode()
        return members


@asynccontextmanager
async def proxy_harness(
    model: AgentModel,
    root: Path,
    *,
    weight_updates: bool = False,
    model_family: str = DEFAULT_FAMILY,
    engines: int = 1,
    sampling: JsonObject | None = None,
    evaluation_sampling: JsonObject | None = None,
    clamp_output_budget: bool = False,
    max_model_len: int = 65536,
    max_tokens: int = 32768,
    routed_experts: bool = False,
    engine_routed_experts: bool | None = None,
    serving: JsonObject | None = None,
) -> AsyncIterator[ProxyHarness]:
    """A real Proxy over ``engines`` controlled engines; the first one also answers as the router. The engines
    record processed logprobs exactly when the service takes weight updates, as training engines do; ``sampling``
    replaces the service's sampling defaults.

    ``routed_experts`` serves with routing recorded; the engines then return each generation's routed experts on its
    finished chunk, as vLLM's scale-out server does, unless ``engine_routed_experts`` says otherwise. ``serving``
    sets further ``ServingConfig`` fields.
    """
    engine_routing = routed_experts if engine_routed_experts is None else engine_routed_experts
    template = family_template(model_family)
    family = load_family(model_family)

    def engine(name: str) -> FastAPI:
        backend = FastAPI()

        @backend.get("/workers")
        async def workers() -> dict:
            return {"total": engines, "workers": [{"url": url, "is_healthy": True} for url in urls]}

        @backend.get("/v1/agent/identity")
        async def identity() -> dict:
            return {
                "worker_id": name,
                "model": "fixture",
                "revision": model.revision,
                "extension": EXTENSION,
                SINGLE_TURN_ENGINE_KEY: "fixture",
                "logprobs_mode": family.training_logprobs_mode if weight_updates else "raw_logprobs",
                **{key: "fixture" for key in ("chat_template_sha256", "tokenizer_sha256", "processor_config_sha256")},
                "return_routed_experts": engine_routing,
            }

        @backend.post("/v1/chat/completions/render")
        async def render(request: Request) -> dict:
            chat = await request.json()
            harness.renders.append(name)
            harness.render_requests.append(chat)
            if harness.render_hold is not None:
                await harness.render_hold.wait()
            return {
                "token_ids": render_text(model, template, chat),
                "features": None,
                "sampling_params": {},
                "media_processing": {},
                "media_artifacts": [],
            }

        @backend.post("/inference/v1/generate")
        async def generate(request: Request) -> Response:
            body = await request.json()
            harness.requests.append(body)
            if harness.accept is not None:
                await harness.accept.wait()
            if harness.reject is not None:
                return JSONResponse(harness.reject[1], status_code=harness.reject[0])
            ids = model.tokenizer.encode(harness.text, add_special_tokens=False)
            reason = harness.reason
            if reason == "length":
                assert body["sampling_params"]["max_tokens"] == len(ids)
            routing = None
            if engine_routing:
                # Every computed position but the last sampled token's, from the requested prompt start.
                start = body["sampling_params"].get("routed_experts_prompt_start", 0)
                rows = len(body["token_ids"]) + len(ids) - 1 - start
                position = np.arange(start, start + rows)[:, None, None]
                routing = ((position + np.arange(2)[None, :, None] + 7 * np.arange(4)[None, None, :]) % 128).astype(
                    np.int32
                )  # [rows,2,4]
                harness.routing.append(routing)

            versions = harness.token_versions or [harness.engine_version] * len(ids)

            async def chunks() -> AsyncIterator[str]:
                batches = [[token] for token in ids] if body["stream"] else [ids]
                offset = 0
                for index, batch in enumerate(batches):
                    scores = [-(offset + j + 1) / len(ids) for j in range(len(batch))]
                    logprobs: dict[str, Any] = {}
                    if config.sampling_support_replay and (width := body["sampling_params"]["logprobs"]):
                        # The controlled engine always selects its scripted token. Include the
                        # masked tail so the proxy can verify the full support on training turns.
                        scores = [0.0] * len(batch)
                        candidates = (np.asarray(batch)[:, None] + np.arange(width)) % len(model.tokenizer)
                        ranked = np.full(candidates.shape, -np.inf, dtype="<f4")
                        ranked[:, 0] = 0.0
                        logprobs["sampler_head"] = {
                            "k": width,
                            "sampled_logprobs": scores,
                            "token_ids": base64.b64encode(candidates.astype("<i4").tobytes()).decode(),
                            "logprobs": base64.b64encode(ranked.tobytes()).decode(),
                        }
                    logprobs["content"] = [
                        {"token": f"token_id:{token}", "logprob": score}
                        for token, score in zip(batch, scores, strict=True)
                    ]
                    chunk = {
                        "request_id": "generate-tokens-" + body["request_id"],
                        "worker_id": name,
                        "choices": [
                            {
                                "index": 0,
                                "text": model.tokenizer.decode(
                                    batch, skip_special_tokens=False, clean_up_tokenization_spaces=False
                                ),
                                "token_ids": batch,
                                "logprobs": logprobs,
                                "finish_reason": reason if index + 1 == len(batches) else None,
                            }
                        ],
                    }
                    chunk["choices"][0]["weight_version_spans"] = version_spans(versions[offset : offset + len(batch)])
                    if routing is not None and index + 1 == len(batches):
                        sink = io.BytesIO()
                        np.save(sink, routing, allow_pickle=False)
                        chunk["choices"][0]["routed_experts"] = base64.b64encode(sink.getvalue()).decode()
                    if index == 0:
                        chunk["prompt_token_ids"] = body["token_ids"]
                    offset += len(batch)
                    encoded = json.dumps(chunk)
                    yield ("data: " + encoded + "\n\n") if body["stream"] else encoded
                    if index == 0 and harness.hold is not None:
                        await harness.hold.wait()
                    if body["stream"] and harness.stream_error is not None:
                        yield "data: " + json.dumps({"error": harness.stream_error}) + "\n\n"
                        break
                if body["stream"]:
                    yield "data: [DONE]\n\n"

            return StreamingResponse(chunks(), media_type="text/event-stream" if body["stream"] else "application/json")

        @backend.post("/abort_requests")
        async def abort(request: Request) -> dict:
            harness.aborts.append(await request.json())
            return {"status": "ok"}

        return backend

    root.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    token_file = root / "admin.token"
    with token_file.open("x") as stream:
        os.chmod(token_file, 0o600)
        stream.write(token)
    private = secrets.token_urlsafe(32)
    backend_token = root / "backend.token"
    with backend_token.open("x") as stream:
        os.chmod(backend_token, 0o600)
        stream.write(private)
    servers, sockets, tasks, urls = [], [], [], []
    for index in range(engines):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sockets.append(sock)
        urls.append(f"http://127.0.0.1:{sock.getsockname()[1]}")
        server = uvicorn.Server(
            uvicorn.Config(
                engine("controlled-engine" if index == 0 else f"controlled-engine-{index}"),
                log_level="warning",
                lifespan="off",
            )
        )
        servers.append(server)
        tasks.append(asyncio.create_task(server.serve(sockets=[sock])))
    try:
        async with asyncio.timeout(10):
            for server, server_task in zip(servers, tasks, strict=True):
                while not server.started:
                    if server_task.done():
                        server_task.result()
                    await asyncio.sleep(0.01)
        config = ServingConfig(
            model="fixture",
            revision=model.revision,
            router_url=urls[0],
            worker_urls=tuple(urls),
            tokenizer_path=str(model.path),
            output_dir=str(root),
            admin_token_file=str(token_file),
            backend_token_file=str(backend_token),
            weight_updates=weight_updates,
            model_family=model_family,
            **({} if sampling is None else {"sampling": sampling}),
            evaluation_sampling=evaluation_sampling,
            clamp_output_budget=clamp_output_budget,
            max_model_len=max_model_len,
            max_tokens=max_tokens,
            routed_experts=routed_experts,
            **(serving or {}),
        )
        app = create_app(config)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
                harness = ProxyHarness(
                    model, app, client, {"Authorization": "Bearer " + token}, {"Authorization": "Bearer " + private}
                )
                if weight_updates:
                    from unittest.mock import Mock

                    import torch
                    from safetensors.torch import save_file

                    from cosmos_framework.posttrain.roles.rollout.serving.weights import EngineControl

                    save_file({"fixture": torch.zeros(1)}, root / "model.safetensors")
                    app.state.proxy.weights.model_path = str(root)
                    for replica in app.state.proxy.weights.replicas:
                        replica.engine.close()
                        replica.engine = Mock(spec=EngineControl)
                yield harness
    finally:
        for server in servers:
            server.should_exit = True
        for server_task in tasks:
            await asyncio.wait_for(server_task, 10)
        for sock in sockets:
            sock.close()
        token_file.unlink(missing_ok=True)
        backend_token.unlink(missing_ok=True)
