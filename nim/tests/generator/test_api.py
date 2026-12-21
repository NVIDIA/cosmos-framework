# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator.api import create_app
from conftest import RecordingBackend


@pytest.fixture
def backend(tmp_path):
    return RecordingBackend(tmp_path)


@pytest.mark.parametrize("mode,field", [("text2image", "b64_image"), ("text2video", "b64_video")])
def test_inference_normalizes_and_encodes(mode, field, backend):
    client = TestClient(create_app(GeneratorConfig().resolve(), backend))
    response = client.post("/v1/infer", json={"model_mode": mode, "prompt": "a robot", "seed": 7})
    assert response.status_code == 200, response.text
    assert response.json() == {field: base64.b64encode(b"generated media").decode()}
    [request] = backend.requests
    assert request["model_mode"] == mode
    assert request["seed"] == 7
    assert not Path(request["request_dir"]).exists()
    assert not (backend.tmp_path / "generated-media").exists()


def test_readiness_tracks_backend(backend):
    client = TestClient(create_app(GeneratorConfig().resolve(), backend))
    backend.healthy = False
    assert client.get("/v1/health/ready").status_code == 503
    assert client.get("/v1/health/live").status_code == 200
    assert client.post("/v1/infer", json={"model_mode": "text2video", "prompt": "robot"}).status_code == 503
    assert backend.requests == []
    backend.healthy = True
    assert client.get("/v1/health/ready").json()["status"] == "ready"


def test_specialized_profile_rejects_wrong_mode_and_applies_steps(backend, monkeypatch):
    monkeypatch.setenv("COSMOS3_CORE__MODEL_VARIANT", "super-t2i-4step")
    client = TestClient(create_app(GeneratorConfig().resolve(), backend))
    rejected = client.post("/v1/infer", json={"model_mode": "text2video", "prompt": "a robot"})
    assert rejected.status_code == 422
    assert backend.requests == []
    accepted = client.post("/v1/infer", json={"model_mode": "text2image", "prompt": "a robot"})
    assert accepted.status_code == 200, accepted.text
    assert backend.requests[0]["num_inference_steps"] == 4
    assert backend.requests[0]["flow_shift"] == 1.0


@pytest.mark.parametrize("failure", [RuntimeError("private engine details"), ValueError("private engine details")])
def test_engine_errors_are_500_and_do_not_expose_details(backend, failure):
    backend.failure = failure
    client = TestClient(create_app(GeneratorConfig().resolve(), backend), raise_server_exceptions=False)
    response = client.post("/v1/infer", json={"model_mode": "text2video", "prompt": "a robot"})
    assert response.status_code == 500
    assert "private engine details" not in response.text


def test_guardrail_decision_is_a_policy_error(backend, caplog):
    backend.policy = {"decision": "blocked", "guardrail": "qwen3guard"}
    client = TestClient(create_app(GeneratorConfig().resolve(), backend))
    with caplog.at_level("INFO", logger="cosmos3_serving"):
        response = client.post("/v1/infer", json={"model_mode": "text2video", "prompt": "a robot"})
    assert response.status_code == 422
    assert "blocked by our AI guidelines" in response.json()["error"]["message"]
    [record] = [r for r in caplog.records if getattr(r, "event", None) == "guardrail_policy_decision"]
    assert record.getMessage() == (
        "[GUARDRAIL_POLICY] decision=blocked guardrail=qwen3guard status_code=422"
    )
    assert (record.policy_decision, record.guardrail, record.status_code) == (
        "blocked", "qwen3guard", 422
    )


def test_url_policy_rejects_before_fetch(backend):
    base = GeneratorConfig().resolve()
    config = base.model_copy(
        update={"runtime": base.runtime.model_copy(update={"allow_url_input": False})}
    )
    client = TestClient(create_app(config, backend))
    response = client.post("/v1/infer", json={
        "model_mode": "image2video", "prompt": "a robot", "input_reference": "https://example.com/image.png",
    })
    assert response.status_code == 422
    assert "URL inputs are not allowed" in response.json()["error"]["message"]
    assert backend.requests == []


def test_missing_nvdec_is_reported_as_server_error_not_bad_media(backend, monkeypatch):
    from cosmos3_serving.generator.api import app
    from cosmos3_serving.generator.media import MediaDecoderUnavailableError

    message = "Cannot decode 'h264' video: it requires NVDEC"

    def unavailable(*_):
        raise MediaDecoderUnavailableError(message)

    monkeypatch.setattr(app, "prepare_request", unavailable)
    client = TestClient(create_app(GeneratorConfig().resolve(), backend), raise_server_exceptions=False)
    response = client.post("/v1/infer", json={"model_mode": "text2video", "prompt": "a robot"})
    assert response.status_code == 500
    assert response.json() == {"error": {"message": message, "type": "InternalServerError", "code": 500}}


@pytest.mark.parametrize(
    ("model_variant", "model_mode", "expected"),
    [
        ("multiview", "text2video", "requires a multiview field; supply per-camera captions"),
        ("multiview", "text2image", "supports text2video and image2video requests only"),
        ("nano", "text2video", "prompt"),
    ],
)
def test_missing_multiview_payload_names_the_missing_field(backend, monkeypatch, model_variant, model_mode, expected):
    monkeypatch.setenv("COSMOS3_CORE__MODEL_VARIANT", model_variant)
    client = TestClient(create_app(GeneratorConfig().resolve(), backend))
    response = client.post("/v1/infer", json={"model_mode": model_mode})
    assert response.status_code == 422
    assert expected in response.json()["error"]["message"]


@pytest.mark.parametrize(("variant", "timeout", "keep_alive"), [("nano", 1800.0, None), ("multiview", 14400.0, 10)])
def test_multiview_serves_long_requests_with_a_longer_keep_alive(monkeypatch, variant, timeout, keep_alive):
    monkeypatch.setenv("COSMOS3_CORE__MODEL_VARIANT", variant)
    server = GeneratorConfig().resolve().server
    assert (server.request_timeout_s, server.keep_alive_timeout_s) == (timeout, keep_alive)


@pytest.mark.parametrize("method,path,message", [
    ("post", "/v1/chat/completions",
     "The selected runtime is 'generator', which serves POST /v1/infer. "
     "POST /v1/chat/completions requires a reasoner deployment."),
    ("get", "/missing",
     "Route GET /missing was not found on the selected 'generator' runtime. "
     "This runtime serves POST /v1/infer."),
])
def test_unknown_routes_name_the_served_endpoint(backend, method, path, message):
    client = TestClient(create_app(GeneratorConfig().resolve(), backend))
    response = getattr(client, method)(path)
    assert response.status_code == 404
    assert response.json()["error"] == {"message": message, "type": "NotFoundError", "code": 404}
