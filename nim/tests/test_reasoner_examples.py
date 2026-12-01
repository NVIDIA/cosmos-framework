# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Stable offline contracts for the editable Reasoner examples."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
from openai import OpenAI
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples import (  # noqa: E402
    common,
    reasoner,
    reasoner_client,
    reasoner_responses,
    reasoner_stream,
    run_reasoner,
)


def test_reasoner_examples_import_with_local_media_requests():
    assert reasoner.REQUESTS
    assert reasoner_stream.REQUEST["stream"] is True
    assert reasoner_responses.REQUEST["store"] is False

    served_models = {
        *(payload["model"] for payload in reasoner.REQUESTS.values()),
        reasoner_responses.REQUEST["model"],
        reasoner_stream.REQUEST["model"],
    }
    assert served_models == {"nvidia/cosmos3-nano-reasoner"}

    for payload in reasoner.REQUESTS.values():
        content = payload["messages"][0]["content"]
        assert content[0]["type"] in {"image_url", "video_url"}
        assert content[1]["type"] == "text"
        media = content[0][content[0]["type"]]["url"]
        assert media.startswith("data:")


@pytest.mark.parametrize(
    ("model_override", "expected_model"),
    [
        (None, "nvidia/cosmos3-nano-reasoner"),
        ("nvidia/cosmos3-edge-reasoner", "nvidia/cosmos3-edge-reasoner"),
    ],
)
def test_reasoner_runner_routes_all_public_api_cases(
    monkeypatch, tmp_path, model_override, expected_model
):
    calls = []

    def run_chat(request, output_name, **kwargs):
        calls.append(("chat", request, output_name, kwargs))

    def run_responses(request, output_name, **kwargs):
        calls.append(("responses", request, output_name, kwargs))

    def run_stream(request, **kwargs):
        calls.append(("stream", request, None, kwargs))

    monkeypatch.setattr(run_reasoner, "run_chat_completion_request", run_chat)
    monkeypatch.setattr(run_reasoner, "run_responses_request", run_responses)
    monkeypatch.setattr(run_reasoner, "run_streaming_request", run_stream)
    monkeypatch.setattr(run_reasoner, "run_frame_session",
                        lambda case_id, **kwargs: calls.append(("frames", case_id, None, kwargs)))

    model_kwargs = {} if model_override is None else {"model": model_override}
    run_reasoner.run_selected_cases(
        "all",
        server_url="http://reasoner.test:8000",
        output_root=tmp_path,
        **model_kwargs,
    )

    assert {call[0] for call in calls} == {"chat", "responses", "stream", "frames"}
    assert {
        output_name for kind, _, output_name, _ in calls if kind == "chat"
    } == set(reasoner.OUTPUT_NAMES.values())
    assert next(call for call in calls if call[0] == "responses")[1] == (
        {**reasoner_responses.REQUEST, "model": expected_model}
    )
    assert next(call for call in calls if call[0] == "stream")[1] == (
        {**reasoner_stream.REQUEST, "model": expected_model}
    )
    assert {call[1] for call in calls if call[0] == "frames"} == {
        "streaming_frames", "streaming_frames_with_text",
    }
    for _, _, _, kwargs in calls:
        assert kwargs["server_url"] == "http://reasoner.test:8000"
        if "outputs_root" in kwargs:
            assert kwargs["outputs_root"] == tmp_path
    assert reasoner_responses.REQUEST["model"] == "nvidia/cosmos3-nano-reasoner"
    assert reasoner_stream.REQUEST["model"] == "nvidia/cosmos3-nano-reasoner"


def test_reasoner_runner_selects_one_case_and_rejects_unknown_case():
    assert run_reasoner.select_reasoner_cases("video_caption") == (
        "video_caption",
    )
    with pytest.raises(ValueError, match="Unknown Reasoner case"):
        run_reasoner.select_reasoner_cases("not-a-case")


def test_chat_request_mapping_moves_only_server_extensions():
    request = {
        "model": "model",
        "messages": [],
        "temperature": 0.4,
        "top_k": 20,
        "media_io_kwargs": {"video": {"fps": 4.0}},
        "skip_early_mm_lookup": False,
        "structured_outputs": {"regex": "[a-z]+"},
    }
    original = json.loads(json.dumps(request))

    prepared = reasoner_client.prepare_chat_completion_request(request)

    assert prepared == {
        "model": "model",
        "messages": [],
        "temperature": 0.4,
        "extra_body": {
            "top_k": 20,
            "media_io_kwargs": {"video": {"fps": 4.0}},
            "skip_early_mm_lookup": False,
            "structured_outputs": {"regex": "[a-z]+"},
        },
    }
    assert request == original


def test_request_artifacts_keep_exact_json_and_safe_console_summary(
    tmp_path, capsys
):
    request = {
        "model": "model",
        "messages": [
            {
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,aGVsbG8="
                        },
                    }
                ]
            }
        ],
    }

    output_dir, payload = reasoner_client._prepare_request_artifacts(
        request,
        "image_caption",
        tmp_path,
    )

    assert (output_dir / "request.json").read_bytes() == payload
    assert json.loads(payload) == request
    printed = capsys.readouterr().out
    assert "aGVsbG8=" not in printed


@pytest.mark.parametrize("output_name", ["", ".", "..", "nested/name"])
def test_request_artifacts_reject_unsafe_output_names(tmp_path, output_name):
    with pytest.raises(common.ExampleRequestError, match="one directory name"):
        reasoner_client._prepare_request_artifacts(
            {"model": "model"},
            output_name,
            tmp_path,
        )


def test_request_artifacts_classify_serialization_failure(tmp_path):
    with pytest.raises(common.ExampleRequestError, match="not JSON serializable"):
        reasoner_client._prepare_request_artifacts(
            {"invalid": object()},
            "invalid",
            tmp_path,
        )


class _ChatResponse:
    choices = [
        SimpleNamespace(
            message=SimpleNamespace(content="A robot moves."),
            finish_reason="stop",
        )
    ]

    @staticmethod
    def model_dump(*, mode):
        assert mode == "json"
        return {
            "id": "chat-1",
            "model": "model",
            "choices": [
                {
                    "message": {"content": "A robot moves."},
                    "finish_reason": "stop",
                }
            ],
        }


def test_chat_response_artifacts_write_text_and_metadata(tmp_path):
    result = reasoner_client.write_chat_completion_artifacts(
        tmp_path,
        _ChatResponse(),
        status=200,
        elapsed=1.2345,
    )

    assert (tmp_path / "response.txt").read_text() == "A robot moves.\n"
    assert json.loads((tmp_path / "response.json").read_text())["id"] == "chat-1"
    assert result["text"]["characters"] == len("A robot moves.")
    assert result["finish_reason"] == "stop"


def test_chat_response_without_text_fails_meaningfully(tmp_path):
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None),
                finish_reason=None,
            )
        ]
    )
    with pytest.raises(common.ExampleRequestError, match="no string content"):
        reasoner_client.write_chat_completion_artifacts(
            tmp_path,
            response,
            status=200,
            elapsed=0,
        )


def _stub_chat_http(monkeypatch, replies):
    requests = []
    replies = iter(replies)

    def respond(request):
        requests.append(json.loads(request.content))
        status, message = next(replies)
        body = (
            {
                "id": "chat-uuid-test",
                "object": "chat.completion",
                "created": 0,
                "model": reasoner.MODEL,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": message},
                    "finish_reason": "stop",
                }],
            }
            if status == 200 else {"error": {"message": message}}
        )
        return httpx.Response(status, json=body)

    def client(**kwargs):
        return OpenAI(
            **kwargs,
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        )

    monkeypatch.setattr(reasoner_client, "OpenAI", client)
    monkeypatch.setattr(reasoner_client, "check_health", lambda url: None)
    return requests


@pytest.mark.parametrize("early_lookup", [False, True])
def test_video_uuid_example_proves_reuse_with_decode_controls(
    monkeypatch, tmp_path, early_lookup
):
    replies = [
        (400, "Cache miss for video at index 0 but data is not provided."),
        (200, "Two robots beside a box."),
        (200, "A box between two robot arms."),
    ]
    if early_lookup:
        replies.extend([
            (400, "Unsupported or malformed video input"),
            (200, "Two robotic arms and a box."),
        ])
    requests = _stub_chat_http(monkeypatch, replies)
    original = deepcopy(reasoner.REQUESTS)

    case = "video_uuid_early_lookup" if early_lookup else "video_uuid_cache"
    run_reasoner.run_selected_cases(
        case, server_url="http://reasoner.test:8000", output_root=tmp_path
    )

    media = [request["messages"][0]["content"][0] for request in requests]
    assert media[0]["uuid"]
    assert {part["uuid"] for part in media} == {media[0]["uuid"]}
    assert media[0]["video_url"]["url"] is None
    assert media[1]["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert media[2]["video_url"]["url"] is None
    assert all(
        request["media_io_kwargs"] == requests[0]["media_io_kwargs"]
        for request in requests
    )
    if early_lookup:
        assert media[3] == media[4]
        assert requests[3]["skip_early_mm_lookup"] is True
        assert requests[4]["skip_early_mm_lookup"] is False
    summary = json.loads((tmp_path / f"reasoner_{case}" / "result.json").read_text())
    assert summary["checks"]["uuid_only"]["http_status"] == 200
    assert summary["checks"]["cold_uuid"]["expected_http_status"] == 400
    assert reasoner.REQUESTS == original


@pytest.mark.parametrize("status,message", [
    (200, "Video was ignored"),
    (400, "Unrelated validation error"),
    (503, "Service unavailable"),
])
def test_video_uuid_example_rejects_false_positive_controls(
    monkeypatch, tmp_path, status, message
):
    summary = tmp_path / "reasoner_video_uuid_cache" / "result.json"
    summary.parent.mkdir()
    summary.write_text('{"checks": "stale success"}')
    _stub_chat_http(monkeypatch, [(status, message)])
    with pytest.raises(common.ExampleRequestError):
        reasoner.run_video_uuid_cache(outputs_root=tmp_path)
    assert not summary.exists()


def test_early_uuid_example_fails_when_repeat_still_decodes(monkeypatch, tmp_path):
    _stub_chat_http(monkeypatch, [
        (400, "Cache miss for video at index 0 but data is not provided."),
        (200, "Video caption"),
        (200, "Video caption"),
        (400, "Unsupported or malformed video input"),
        (400, "Unsupported or malformed video input"),
    ])
    with pytest.raises(common.ExampleRequestError, match="malformed video"):
        reasoner.run_video_uuid_cache(outputs_root=tmp_path, verify_early_lookup=True)
    assert not (tmp_path / "reasoner_video_uuid_early_lookup" / "result.json").exists()


@pytest.mark.parametrize("case_id", ["streaming_frames", "streaming_frames_with_text"])
@pytest.mark.parametrize("failure", [None, "empty", "index", "http", "close"])
def test_frame_session_smoke_validates_replies_and_cleans_up(
    monkeypatch, tmp_path, case_id, failure
):
    import base64
    from io import BytesIO

    import requests
    from PIL import Image
    from examples import reasoner_streaming

    uploads = []
    deleted = []

    class HTTP:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, method, url, **kwargs):
            assert url.startswith("http://reasoner.test/v1/streaming/sessions")
            status = 200
            if method == "DELETE":
                deleted.append(url)
                data = {"session_id": "test-session", "frames": 0 if failure == "close" else len(uploads)}
            elif url.endswith("/frame"):
                uploads.append(kwargs["json"])
                data = {"frame_index": 99 if failure == "index" else len(uploads) - 1,
                        "text": "" if failure == "empty" else "A scene."}
                if failure == "http":
                    status, data = 503, {"error": "engine unavailable"}
            else:
                assert method == "POST"
                status, data = 201, {"session_id": "test-session"}
            response = requests.Response()
            response.status_code = status
            response._content = json.dumps(data).encode()
            return response

    monkeypatch.setattr(reasoner_streaming.requests, "Session", HTTP)
    result_path = tmp_path / f"reasoner_{case_id}" / "result.json"
    result_path.parent.mkdir()
    result_path.write_text('{"stale": true}')
    if failure:
        with pytest.raises(common.ExampleRequestError):
            run_reasoner.run_selected_cases(case_id, server_url="http://reasoner.test", output_root=tmp_path)
        assert not result_path.exists()
    else:
        run_reasoner.run_selected_cases(case_id, server_url="http://reasoner.test", output_root=tmp_path)
        result = json.loads(result_path.read_text())
        assert [frame["frame_index"] for frame in result["frames"]] == [0, 1]
        assert result["closed"]["frames"] == 2
        for upload, (filename, text) in zip(uploads, reasoner_streaming.FRAME_INPUTS, strict=True):
            source = (reasoner_streaming.ASSETS / filename).read_bytes()
            payload = base64.b64decode(upload["image_b64"])
            with Image.open(BytesIO(source)) as original, Image.open(BytesIO(payload)) as frame:
                assert frame.width * frame.height <= 4 * 1024 * 1024
                assert frame.width / frame.height == pytest.approx(original.width / original.height, rel=0.001)
                if original.width * original.height <= 4 * 1024 * 1024:
                    assert payload == source
            if case_id == "streaming_frames_with_text":
                assert upload["text"] == text
            else:
                assert "text" not in upload
    assert deleted == ["http://reasoner.test/v1/streaming/sessions/test-session"]
