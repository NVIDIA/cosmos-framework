# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Continuations on a live Qwen3.6 service give the model the previous full/base algorithm's input.

Sessions run through the Proxy with real generation, renderer and processor: tool results and user turns
carrying images as data URLs, an HTTP URL and a local file, a repeated image, a video appended as a new
message, a branch, and ``add_vision_id``. Every continuation is then recomputed with the previous algorithm
(``helpers.tito_reference``) on an engine's render: prompt token ids, media hashes, placeholders, metadata and
media occurrences (processed semantic SHA-256) must be equal, and each continuation must have rendered only the
dummy (no media) and the dummy with the new messages. With images in the history, ``add_vision_id`` numbers a
new image from 1 (the known difference): only that number may differ.

    POSTTRAIN_AGENT_PROXY_URL, POSTTRAIN_AGENT_ADMIN_TOKEN_FILE: the service's ``ServiceHandle``
    POSTTRAIN_AGENT_ENGINE_URLS (JSON list), POSTTRAIN_AGENT_BACKEND_TOKEN_FILE: its engines and backend token
    POSTTRAIN_AGENT_TEST_MODEL: the served model directory
    POSTTRAIN_AGENT_MEDIA_INPUTS: media written by ``test_agent_proxy_e2e --prepare-media-only``, in a directory
        the engines read local files from (``runtime.engine_arguments: ["--allowed-local-media-path", <dir>]``)
        and reachable from them over HTTP at this host
    POSTTRAIN_AGENT_E2E_OUTPUT: a new directory for the trajectories and ``report.json``
"""

from __future__ import annotations

import asyncio
import base64
import functools
import http.server
import json
import os
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from cosmos_framework.posttrain.roles.rollout.serving.engines import EnginePool
from cosmos_framework.posttrain.roles.rollout.serving.families import Qwen36
from cosmos_framework.posttrain.roles.rollout.serving.media import MediaOccurrence, render
from cosmos_framework.posttrain.roles.rollout.serving.tito import Snapshot, condition_key
from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import restore, trajectory_reader
from cosmos_framework.posttrain.tests.helpers.agent_proxy import load_agent_model
from cosmos_framework.posttrain.tests.helpers.agent_trace import fetch_trajectory, input_file, validate_trace
from cosmos_framework.posttrain.tests.helpers.tito_reference import reference_continuation

pytestmark = [pytest.mark.L2, pytest.mark.GPU]

VARIABLES = (
    "POSTTRAIN_AGENT_PROXY_URL",
    "POSTTRAIN_AGENT_ADMIN_TOKEN_FILE",
    "POSTTRAIN_AGENT_ENGINE_URLS",
    "POSTTRAIN_AGENT_BACKEND_TOKEN_FILE",
    "POSTTRAIN_AGENT_MEDIA_INPUTS",
    "POSTTRAIN_AGENT_E2E_OUTPUT",
)
TOOL = {
    "type": "function",
    "function": {
        "name": "open_image",
        "description": "Return the next image to inspect.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}
CALL = {"type": "function", "function": {"name": "open_image"}}


def _part(url: str, modality: str = "image") -> dict:
    return {"type": modality + "_url", modality + "_url": {"url": url}}


def _data_url(path: Path) -> str:
    mime = "video/mp4" if path.suffix == ".mp4" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


@contextmanager
def _http_server(directory: Path) -> Iterator[str]:
    """Serve ``directory`` to the engines; yields its base URL."""

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("0.0.0.0", 0), functools.partial(Quiet, directory=str(directory)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{socket.gethostname()}:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class _Session:
    """One Proxy session: each request sends the conversation so far and must complete."""

    def __init__(self, admin: httpx.Client, proxy_url: str, name: str) -> None:
        response = admin.post(
            "/admin/sessions",
            json={"attempt_id": uuid4().hex, "agent": "tito-e2e", "task_id": name, "purpose": "evaluation"},
        )
        response.raise_for_status()
        connection = response.json()
        self.admin, self.id = admin, connection["session_id"]
        self.client = httpx.Client(
            base_url=proxy_url,
            headers={"Authorization": "Bearer " + connection["access_token"]},
            timeout=httpx.Timeout(900, connect=30),
        )
        models = self.client.get("/v1/models")
        models.raise_for_status()
        self.model = models.json()["data"][0]["id"]

    def ask(self, messages: list[dict], *, forced: bool = False, kwargs: dict | None = None) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "tools": [TOOL],
            "tool_choice": CALL if forced else "auto",
            "temperature": 0,
            "max_tokens": 4096,
            **({"chat_template_kwargs": kwargs} if kwargs else {}),
        }
        response = self.client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200, response.text
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] != "length", "A reply ran out of tokens; it cannot be continued"
        reply = {key: value for key, value in choice["message"].items() if value is not None}
        assert not forced or reply.get("tool_calls"), "The forced tool call is missing"
        return reply

    def trajectory(self, directory: Path) -> Path:
        self.client.close()
        self.admin.post(f"/admin/sessions/{self.id}/seal", json={}).raise_for_status()
        artifact_dir = fetch_trajectory(self.admin, self.id, directory)
        self.admin.post(f"/admin/sessions/{self.id}/release", json={}).raise_for_status()
        validate_trace(artifact_dir)
        return artifact_dir


def _tool(reply: dict, *content: dict) -> dict:
    return {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": list(content)}


def _sources_session(session: _Session, media: Path, base_url: str, frames: list[Path], video: Path) -> None:
    """Tool and user media from every source, a repeated image, a video turn, then a branch."""
    task = {"role": "user", "content": "Call open_image twice, one call at a time, then compare the images briefly."}
    first = session.ask([task], forced=True)
    history = [task, first, _tool(first, {"type": "text", "text": "image one"}, _part(_data_url(frames[0])))]
    second = session.ask(history, forced=True)
    after_second = [*history, second]
    history = [*after_second, _tool(second, _part(f"{base_url}/{frames[1].name}"))]
    answer = session.ask(history)
    history += [
        answer,
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these two with the first image in one sentence."},
                _part(frames[2].resolve().as_uri()),
                _part(_data_url(frames[0])),
            ],
        },
    ]
    compared = session.ask(history)
    history += [
        compared,
        {
            "role": "user",
            "content": [{"type": "text", "text": "Describe this clip briefly."}, _part(_data_url(video), "video")],
        },
    ]
    session.ask(history)
    # The second tool call answered differently, after its segment moved on.
    session.ask([*after_second, _tool(second, _part(_data_url(frames[2])))])


def _vision_id_session(session: _Session, frames: list[Path]) -> None:
    """Numbered images: the first image follows a text-only history, the second follows an image."""
    kwargs = {"add_vision_id": True}
    history = [{"role": "user", "content": "Reply with one word: ready."}]
    for frame in frames[:2]:
        history += [
            session.ask(history, kwargs=kwargs),
            {
                "role": "user",
                "content": [{"type": "text", "text": "Name this image's color."}, _part(_data_url(frame))],
            },
        ]
    session.ask(history, kwargs=kwargs)


def _identity(features: dict | None, media: list[MediaOccurrence] | tuple[MediaOccurrence, ...]) -> dict:
    features = features or {}
    return {key: features.get(key) for key in ("mm_hashes", "mm_placeholders", "mm_metadata")} | {
        "media": [(m.message_index, m.part_index, m.modality, m.source_digest, m.semantic_sha256) for m in media]
    }


async def _compare(artifact_dir: Path, route: object, family: Qwen36, tokenizer: object) -> list[dict]:
    """Each continuation's recorded input next to the previous algorithm's for its recorded parent."""
    read = trajectory_reader(artifact_dir)
    trace = json.loads((artifact_dir / "trace.json").read_text())
    records = {record["request_id"]: record for record in trace["requests"]}

    def load(record: dict) -> dict:
        return restore(json.loads((artifact_dir / input_file(record)).read_text()), read)

    results = []
    for record in trace["requests"]:
        current = load(record)
        renders = sorted(attempt["media_parts"] for attempt in record["renders"])
        if record["split_reason"] not in ("append", "branch"):
            assert len(renders) == 1, "A new segment renders its input once"
            continue
        parent_record = records[record["parent_request_id"]]
        parent_input = load(parent_record)
        chat = parent_input["chat"]
        parent = Snapshot(
            parent_record["request_id"],
            parent_record["response_id"],
            parent_record["segment_id"],
            [*chat["messages"], parent_record["reply"]],
            condition_key(chat, family.consistent_kwargs),
            chat.get("chat_template_kwargs") or {},
            (*parent_input["token_ids"], *parent_record["output_token_ids"]),
            parent_input["features"],
            tuple(MediaOccurrence(**occurrence) for occurrence in parent_input["media"]),
            parent_record["finish_reason"],
            family,
        )
        ids, features, media = await reference_continuation(
            lambda request: render(route, request), family, parent, current["chat"]
        )
        recorded = (tuple(current["token_ids"]), current["features"], [MediaOccurrence(**m) for m in current["media"]])
        new_media = len(current["media"]) - len(parent_input["media"])
        differing = [index for index, (a, b) in enumerate(zip(recorded[0], ids, strict=False)) if a != b]
        results.append(
            {
                "request_id": record["request_id"],
                "split_reason": record["split_reason"],
                "add_vision_id": bool((current["chat"].get("chat_template_kwargs") or {}).get("add_vision_id")),
                "history_media": len(parent_input["media"]),
                "new_media": new_media,
                "renders_media_parts": renders,
                "prompt_tokens": len(recorded[0]),
                "tokens_equal": recorded[0] == ids,
                "differing_tokens": [
                    (tokenizer.decode([recorded[0][i]]).strip(), tokenizer.decode([ids[i]]).strip()) for i in differing
                ],
                "features_equal": _identity(recorded[1], recorded[2]) == _identity(features, media),
            }
        )
    return results


def run(output: Path) -> dict:
    model = load_agent_model("POSTTRAIN_AGENT_TEST_MODEL")
    family = Qwen36(model.tokenizer)
    media = Path(os.environ["POSTTRAIN_AGENT_MEDIA_INPUTS"])
    manifest = json.loads((media / "manifest.json").read_text())
    frames = [media / frame["path"] for frame in manifest["frames"]]
    output.mkdir(parents=True)
    admin = httpx.Client(
        base_url=os.environ["POSTTRAIN_AGENT_PROXY_URL"],
        headers={"Authorization": "Bearer " + Path(os.environ["POSTTRAIN_AGENT_ADMIN_TOKEN_FILE"]).read_text().strip()},
        timeout=httpx.Timeout(900, connect=30),
    )

    async def compare() -> dict[str, list[dict]]:
        token = Path(os.environ["POSTTRAIN_AGENT_BACKEND_TOKEN_FILE"]).read_text().strip()
        async with httpx.AsyncClient(headers={"Authorization": "Bearer " + token}, timeout=900) as client:
            urls = tuple(json.loads(os.environ["POSTTRAIN_AGENT_ENGINE_URLS"]))
            revision = (await client.get(urls[0] + "/v1/agent/identity")).json()["revision"]
            pool = EnginePool(client, urls, revision, 300.0)
            await pool.start()
            assert await pool.assign("reference")
            return {
                name: await _compare(directory, pool.route("reference"), family, model.tokenizer)
                for name, directory in trajectories.items()
            }

    trajectories: dict[str, Path] = {}
    with admin, _http_server(media) as base_url:
        for name, scenario in (
            ("sources", lambda s: _sources_session(s, media, base_url, frames, media / manifest["video"])),
            ("vision-ids", lambda s: _vision_id_session(s, frames)),
        ):
            session = _Session(admin, os.environ["POSTTRAIN_AGENT_PROXY_URL"], name)
            scenario(session)
            trajectories[name] = session.trajectory(output / name)

        # The previous algorithm renders the whole history again, the HTTP image included.
        report = asyncio.run(compare())
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


@pytest.mark.skipif(
    any(name not in os.environ for name in VARIABLES), reason="Requires a live service: " + ", ".join(VARIABLES)
)
def test_continuations_on_the_live_service_give_the_previous_algorithms_input() -> None:
    report = run(Path(os.environ["POSTTRAIN_AGENT_E2E_OUTPUT"]))
    sources, numbered = report["sources"], report["vision-ids"]
    assert [result["split_reason"] for result in sources] == ["append"] * 4 + ["branch"]
    assert [result["split_reason"] for result in numbered] == ["append", "append"]
    for result in sources + numbered:
        # The dummy carries no media; the dummy with the new messages carries exactly the new ones.
        assert result["renders_media_parts"] == sorted([0, result["new_media"]]), result
        assert result["features_equal"], result
    for result in sources + numbered[:1]:
        assert result["tokens_equal"], result
    known = numbered[1]
    assert known["history_media"] == 1 and known["differing_tokens"] == [("1", "2")], known
