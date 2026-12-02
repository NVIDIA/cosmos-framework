# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Stable offline contracts for the editable Reasoner examples."""

from __future__ import annotations

from copy import deepcopy
import json
import os
import shutil
import subprocess
import urllib.error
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
        calls.append(("chat", request(), output_name, kwargs))

    def run_responses(request, output_name, **kwargs):
        calls.append(("responses", request(), output_name, kwargs))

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

    output_dir, prepared = reasoner_client._prepare_request_artifacts(
        request,
        "image_caption",
        tmp_path,
    )

    assert prepared == request
    assert (output_dir / "request.json").read_bytes() == common.json_bytes(request)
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
            if 200 <= status < 300 else {"error": {"message": message}}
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


@pytest.mark.parametrize("reply", ["", "  \n\t", "Robot arms on a workbench."])
def test_caption_records_received_http_status(monkeypatch, tmp_path, reply):
    _stub_chat_http(monkeypatch, [(201, reply)])
    case = tmp_path / "caption"
    request = {"model": "model", "messages": []}
    if reply.strip():
        reasoner_client.run_chat_completion_request(request, "caption", outputs_root=tmp_path)
        assert (case / "response.txt").read_text().strip() == reply
    else:
        with pytest.raises(common.ExampleRequestError, match="blank caption"):
            reasoner_client.run_chat_completion_request(request, "caption", outputs_root=tmp_path)
        assert not (case / "response.txt").exists()
        assert "error" in json.loads((case / "result.json").read_text())
    assert json.loads((case / "result.json").read_text())["http_status"] == 201


def test_unhydrated_media_fails_with_path_and_recovery(tmp_path):
    image = tmp_path / "robot_153.jpg"
    image.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 100\n")
    with pytest.raises(common.ExampleRequestError) as failure:
        common.media_to_data_url(image)
    assert str(image) in str(failure.value)
    assert 'git lfs pull --include="nim/examples/assets/*"' in str(failure.value)


def test_first_cases_in_a_pointer_only_checkout(tmp_path):
    examples = tmp_path / "examples"
    shutil.copytree(ROOT / "examples", examples, ignore=shutil.ignore_patterns("outputs", "__pycache__"))
    for pattern in ("*.jpg", "*.mp4"):
        for asset in (examples / "assets").glob(pattern):
            asset.write_text("version https://git-lfs.github.com/spec/v1\n")
    # Text-to-video and case discovery do not need any local sample image.
    subprocess.run([sys.executable, "-c",
                    "from examples.generator_cases import select_generator_cases; "
                    "assert select_generator_cases('t2v')[0][0] == 't2v'"], cwd=tmp_path, check=True)
    subprocess.run([sys.executable, "-m", "examples.run_reasoner", "--list"], cwd=tmp_path, check=True)
    for _ in range(2):
        run = subprocess.run([sys.executable, "-m", "examples.run_reasoner", "image_caption"],
                             cwd=tmp_path, capture_output=True, text=True)
        assert run.returncode != 0
        assert 'git lfs pull --include="nim/examples/assets/*"' in run.stderr
        assert str(examples / "assets/robot_153.jpg") in run.stderr
    attempts = list((examples / "outputs").glob("attempt.*"))
    assert len(attempts) == 2
    for attempt in attempts:
        result = json.loads((attempt / "reasoner_image_caption/result.json").read_text())
        assert result["stage"] == "preparation" and "Git LFS pointer" in result["error"]
        assert "http_status" not in result


def test_unready_caption_records_received_status(monkeypatch, tmp_path):
    def unready(url, **kwargs):
        raise urllib.error.HTTPError(url, 503, "loading", {}, None)

    monkeypatch.setattr(reasoner_client.urllib.request, "urlopen", unready)
    with pytest.raises(common.ExampleRequestError, match="503"):
        reasoner_client.run_chat_completion_request({}, "caption", outputs_root=tmp_path)
    assert json.loads((tmp_path / "caption/result.json").read_text())["http_status"] == 503


@pytest.mark.parametrize(("runtime", "case"), [("reasoner", "reasoner_image_caption"), ("generator", "t2v")])
def test_first_request_isolates_failed_readiness_from_previous_success(tmp_path, runtime, case):
    root = tmp_path / "outputs"
    previous = root / case
    previous.mkdir(parents=True)
    (previous / "result.json").write_text('{"http_status": 200}')
    (previous / "response.txt").write_text("previous caption")
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/sh\necho 503\n")
    curl.chmod(0o755)
    run = subprocess.run(
        ["bash", "examples/first_request.sh", runtime], cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "OUTPUT_DIR": str(root)},
    )
    assert run.returncode != 0
    attempt = Path(run.stdout.split("Attempt directory: ")[1].strip())
    assert attempt.parent.parent == root and attempt != previous
    assert (attempt / "readiness.http").read_text().strip() == "503"
    assert not (attempt / "response.txt").exists() and not (attempt / "result.json").exists()
    assert "previous caption" not in run.stdout


def test_failed_caption_retry_replaces_previous_success(monkeypatch, tmp_path):
    _stub_chat_http(monkeypatch, [(200, "First caption"), (400, "Rejected")])
    request = {"model": "model", "messages": []}
    case = tmp_path / "caption"
    run = reasoner_client.run_chat_completion_request
    run(request, "caption", outputs_root=tmp_path)
    assert (case / "response.txt").read_text().strip() == "First caption"
    with pytest.raises(common.ExampleRequestError, match="Rejected"):
        run(request, "caption", outputs_root=tmp_path)
    assert json.loads((case / "result.json").read_text())["http_status"] == 400
    assert not (case / "response.txt").exists()
    assert not (case / "response.json").exists()


@pytest.mark.parametrize("run", [
    reasoner_client.run_chat_completion_request, reasoner_client.run_responses_request,
])
def test_unready_caption_records_current_failure(monkeypatch, tmp_path, run):
    case = tmp_path / "caption"
    case.mkdir()
    for name in ("response.txt", "response.json", "result.json"):
        (case / name).write_text("previous success")

    def unready(url):
        raise common.ExampleRequestError("Server is not ready")

    monkeypatch.setattr(reasoner_client, "check_health", unready)
    with pytest.raises(common.ExampleRequestError, match="not ready"):
        run({"model": "model"}, "caption", outputs_root=tmp_path)
    assert json.loads((case / "result.json").read_text()) == {"error": "Server is not ready"}
    assert not (case / "response.txt").exists()
    assert not (case / "response.json").exists()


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
