# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import base64
import json
import sys
from collections.abc import Callable
from pathlib import Path

import httpx
import openai
import pytest
from PIL import Image

import cosmos_framework.inference.preprocessing.omni_requests as omni_requests
from cosmos_framework.inference.preprocessing.omni_requests import (
    DEFAULT_CHECKPOINT_NAME,
    OmniSampleOverrides,
    OmniSetupOverrides,
)
from cosmos_framework.inference.services import upsample_prompts as upsample_prompts_module
from cosmos_framework.inference.services.prompts import build_messages
from cosmos_framework.inference.services.upsample_prompts import (
    Args,
    PromptUpsamplerArgs,
    main,
    upsample_prompts,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_ENDPOINT_URL = "http://upsampler.test/v1"
_SERVED_MODEL = "served-upsampler"
_UPSAMPLED = {"scene_imagination": "A dense scene.", "subjects": ["robot arm"]}


def _completion(content: str | None, *, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": _SERVED_MODEL,
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}],
    }


def _fenced(prompt_json: object) -> str:
    return f"```json\n{json.dumps(prompt_json)}\n```"


class _Server:
    """OpenAI-compatible endpoint behind the real ``openai.AsyncOpenAI`` client (in-process transport)."""

    def __init__(self, reply: Callable[[dict], httpx.Response]):
        self.reply = reply
        self.client_options: list[dict] = []
        self.model_list_calls = 0
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(_ENDPOINT_URL)
        assert request.headers["authorization"] == "Bearer EMPTY"
        if request.method == "GET" and request.url.path == "/v1/models":
            self.model_list_calls += 1
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": _SERVED_MODEL, "object": "model", "created": 0, "owned_by": "test"},
                        {"id": "second-model", "object": "model", "created": 0, "owned_by": "test"},
                    ],
                },
            )
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        self.requests.append(body)
        return self.reply(body)

    def requests_for(self, description: str) -> list[dict]:
        return [body for body in self.requests if description in body["messages"][1]["content"][-1]["text"]]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[[dict], httpx.Response]], _Server]:
    monkeypatch.setattr(omni_requests, "_get_device_memory_bytes", lambda: 80 * 1024**3)
    real_client = openai.AsyncOpenAI

    def install(reply: Callable[[dict], httpx.Response]) -> _Server:
        server = _Server(reply)

        def client(**options) -> openai.AsyncOpenAI:
            server.client_options.append(options)
            return real_client(**options, http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)))

        monkeypatch.setattr(upsample_prompts_module.openai, "AsyncOpenAI", client)
        return server

    return install


def _write_requests(input_dir: Path) -> dict[str, dict]:
    input_dir.mkdir()
    image_path = input_dir / "first_frame.png"
    Image.new("RGB", (64, 36), color=(200, 30, 30)).save(image_path)
    requests = {
        "t2i": {"model_mode": "text2image", "prompt": "A robot arm above a workbench."},
        "t2v": {"model_mode": "text2video", "prompt": "A robot arm bags a pear."},
        "i2v": {
            "model_mode": "image2video",
            "prompt": "The right hand lifts the ball.",
            "vision_path": str(image_path),
        },
        "i2i": {"model_mode": "image2image", "prompt": "Add a red car.", "vision_path": str(image_path)},
    }
    for name, request in requests.items():
        (input_dir / f"{name}.json").write_text(json.dumps(request))
    return requests


def _args(tmp_path: Path, **prompt_upsampler) -> Args:
    return Args(
        input_files=[tmp_path / "inputs" / "*.json"],
        setup=OmniSetupOverrides(checkpoint_path=DEFAULT_CHECKPOINT_NAME, output_dir=tmp_path / "outputs"),
        prompt_upsampler=PromptUpsamplerArgs(endpoint_url=_ENDPOINT_URL, **prompt_upsampler),
    )


def _expected_user_text(args: Args, request: dict, name: str, task: str) -> str:
    """The canonical upsampler text for the geometry the model config resolves for this request."""
    setup_args = args.setup.model_copy(deep=True).build_setup()
    sample_args = OmniSampleOverrides(name=name, output_dir=setup_args.output_dir / name, **request).build_sample(
        model_config=setup_args.load_model_config().config
    )
    is_video = task != "t2i"
    assert (sample_args.num_frames > 1) == is_video
    width, height = sample_args.vision_size
    return build_messages(
        task=task,
        description=request["prompt"],
        aspect_ratio=str(sample_args.aspect_ratio),
        resolution_w=width,
        resolution_h=height,
        fps=sample_args.fps if is_video else None,
        duration_secs=-(-sample_args.num_frames // sample_args.fps) if is_video else None,
    )[1]["content"]


def test_rewrites_supported_requests_and_copies_the_rest(tmp_path: Path, serve) -> None:
    requests = _write_requests(tmp_path / "inputs")
    server = serve(lambda body: httpx.Response(200, json=_completion(_fenced(_UPSAMPLED))))
    args = _args(tmp_path)

    asyncio.run(upsample_prompts(args))

    output_dir = tmp_path / "outputs"
    assert sorted(path.name for path in output_dir.iterdir()) == ["i2i.json", "i2v.json", "t2i.json", "t2v.json"]
    for name in ("t2i", "t2v", "i2v"):
        assert json.loads((output_dir / f"{name}.json").read_text()) == requests[name] | {
            "name": name,
            "prompt": json.dumps(_UPSAMPLED),
        }
    assert json.loads((output_dir / "i2i.json").read_text()) == requests["i2i"] | {"name": "i2i"}
    assert (output_dir / "t2v.json").read_text() == json.dumps(
        requests["t2v"] | {"name": "t2v", "prompt": json.dumps(_UPSAMPLED)}, indent=2, sort_keys=True
    )

    assert server.client_options == [{"api_key": "EMPTY", "base_url": _ENDPOINT_URL, "timeout": 3600}]
    assert server.model_list_calls == 1
    assert args.prompt_upsampler.model == _SERVED_MODEL
    assert len(server.requests) == 3
    for body in server.requests:
        assert {key: value for key, value in body.items() if key != "messages"} == {
            "model": _SERVED_MODEL,
            "seed": 0,
            "max_tokens": 20000,
            "temperature": 0.7,
            "top_p": 0.8,
            "presence_penalty": 1.5,
            "top_k": 20,
            "min_p": 0.0,
        }
        assert [message["role"] for message in body["messages"]] == ["system", "user"]

    for name, task in (("t2i", "t2i"), ("t2v", "t2v"), ("i2v", "i2v")):
        (body,) = server.requests_for(requests[name]["prompt"])
        *media, text = body["messages"][1]["content"]
        assert text == {"type": "text", "text": _expected_user_text(args, requests[name], name, task)}
        if name == "i2v":
            image_bytes = Path(requests[name]["vision_path"]).read_bytes()
            assert media == [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")},
                }
            ]
        else:
            assert media == []


def test_retries_invalid_responses_with_the_retry_index_as_seed(tmp_path: Path, serve) -> None:
    _write_requests(tmp_path / "inputs")
    replies = {
        0: httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}}),
        1: httpx.Response(200, json=_completion(_fenced(_UPSAMPLED), finish_reason="length")),
        2: httpx.Response(200, json=_completion("not json")),
        3: httpx.Response(200, json=_completion(_fenced(["a", "list"]))),
        4: httpx.Response(200, json=_completion(_fenced({"scene_imagination": ""}))),
        5: httpx.Response(200, json=_completion(f"<think>plan</think>\n{_fenced(_UPSAMPLED)}")),
    }
    server = serve(lambda body: replies[body["seed"]])
    args = _args(tmp_path, model="explicit-model", max_retries=6)
    args.input_files = [tmp_path / "inputs" / "t2v.json"]

    asyncio.run(upsample_prompts(args))

    assert server.model_list_calls == 0
    assert [(body["model"], body["seed"]) for body in server.requests] == [("explicit-model", i) for i in range(6)]
    assert json.loads((tmp_path / "outputs" / "t2v.json").read_text())["prompt"] == json.dumps(_UPSAMPLED)


def test_request_without_a_valid_response_writes_no_file(tmp_path: Path, serve) -> None:
    _write_requests(tmp_path / "inputs")
    server = serve(lambda body: httpx.Response(200, json=_completion(None, finish_reason="length")))
    args = _args(tmp_path, max_retries=2)
    args.input_files = [tmp_path / "inputs" / "t2i.json", tmp_path / "inputs" / "i2i.json"]

    asyncio.run(upsample_prompts(args))

    assert [body["seed"] for body in server.requests] == [0, 1]
    assert [path.name for path in (tmp_path / "outputs").iterdir()] == ["i2i.json"]


def test_debug_keeps_the_sample_messages_and_responses(tmp_path: Path, serve) -> None:
    _write_requests(tmp_path / "inputs")
    server = serve(lambda body: httpx.Response(200, json=_completion(_fenced(_UPSAMPLED))))
    args = _args(tmp_path, debug=True)
    args.input_files = [tmp_path / "inputs" / "t2i.json"]

    asyncio.run(upsample_prompts(args))

    debug_dir = tmp_path / "outputs" / "t2i"
    assert json.loads((debug_dir / "sample_args.json").read_text())["name"] == "t2i"
    assert json.loads((debug_dir / "prompt_upsampler_messages.json").read_text()) == server.requests[0]["messages"]
    response = json.loads((debug_dir / "0" / "prompt_upsampler_response.json").read_text())
    assert response["choices"][0]["message"]["content"] == _fenced(_UPSAMPLED)
    assert (tmp_path / "outputs" / "t2i.json").is_file()


def test_no_matching_request_file_is_an_error(tmp_path: Path, serve) -> None:
    (tmp_path / "inputs").mkdir()
    serve(lambda body: httpx.Response(500))

    with pytest.raises(ValueError, match="No samples found"):
        asyncio.run(upsample_prompts(_args(tmp_path)))


def test_main_parses_the_documented_command_line(tmp_path: Path, serve, monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _write_requests(tmp_path / "inputs")
    server = serve(lambda body: httpx.Response(200, json=_completion(_fenced(_UPSAMPLED))))
    command = [
        "upsample_prompts",
        *("-i", str(tmp_path / "inputs" / "*.json*")),
        *("-o", str(tmp_path / "outputs")),
        *("--checkpoint-path", DEFAULT_CHECKPOINT_NAME),
        *("--prompt-upsampler.endpoint-url", _ENDPOINT_URL),
    ]
    monkeypatch.setattr(sys, "argv", command)

    main()

    assert len(server.requests) == 3
    assert sorted(path.name for path in (tmp_path / "outputs").iterdir()) == [
        f"{name}.json" for name in sorted(requests)
    ]
