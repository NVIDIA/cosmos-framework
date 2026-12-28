# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The session client names itself: an ingress in front of the Proxy (Lepton's, behind Cloudflare) refuses urllib's
default User-Agent with 403."""

import io
import json
import urllib.request

import pytest

from cosmos_framework.posttrain.roles.rollout.serving import client as session_client

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_every_proxy_request_sends_an_explicit_user_agent(tmp_path, monkeypatch):
    token = tmp_path / "admin"
    token.write_text("secret\n")
    seen = []

    def urlopen(request, timeout):
        seen.append(request.get_header("User-agent"))
        body = {"status": "ok", "identity": {"model": "m"}} if request.full_url.endswith("/health") else {"ok": True}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    sessions = session_client.SessionClient("https://proxy.invalid", str(token))
    assert sessions.backend_identity() == {"model": "m"}
    assert sessions.admission() == {"ok": True}
    assert seen == [session_client.USER_AGENT] * 2
    assert not session_client.USER_AGENT.startswith("Python-urllib")


def test_internal_proxy_proceeds_on_first_open_admission(tmp_path, monkeypatch):
    token = tmp_path / "admin"
    token.write_text("secret")
    client = session_client.SessionClient("https://published.example", str(token), "http://controller.example")
    identity = {"proxy_configuration": {"model": "test-model", "revision": "checkpoint-2"}}
    responses = iter([503, False, True])
    calls = []

    def open_health(request, timeout):
        calls.append(request.full_url)
        admission = next(responses)
        if admission == 503:
            raise urllib.error.HTTPError(request.full_url, 503, "unavailable", {}, None)
        return io.BytesIO(json.dumps({"status": "ok", "identity": identity, "admission": {"open": admission}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", open_health)
    monkeypatch.setattr(session_client.time, "sleep", lambda _: None)
    deadline = session_client.time.monotonic() + 10
    assert client.wait_for_admission("test-model", "checkpoint-2", deadline, lambda: None) == identity
    assert calls == ["http://controller.example/health"] * 3


@pytest.mark.parametrize(("model", "revision"), [("wrong", "rev"), ("model", "wrong")])
def test_mismatched_serving_identity_fails_immediately(tmp_path, monkeypatch, model, revision):
    token = tmp_path / "admin"
    token.write_text("secret")
    client = session_client.SessionClient("http://proxy", str(token))
    health = {"status": "ok", "identity": {"proxy_configuration": {"model": "model", "revision": "rev"}}}
    monkeypatch.setattr(client, "_health", lambda _: health)
    with pytest.raises(ValueError, match="does not serve"):
        client.wait_for_admission(model, revision, session_client.time.monotonic() + 10, lambda: None)


def test_proxy_wait_honors_startup_deadline_and_cancellation(tmp_path, monkeypatch):
    token = tmp_path / "admin"
    token.write_text("secret")
    client = session_client.SessionClient("http://proxy", str(token))
    monkeypatch.setattr(client, "_health", lambda _: {"status": "starting"})
    clock = iter([0, 0, 1])
    monkeypatch.setattr(session_client.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(session_client.time, "sleep", lambda _: None)
    with pytest.raises(TimeoutError, match="starting"):
        client.wait_for_admission("model", "rev", 1, lambda: None)
    with pytest.raises(InterruptedError, match="cancelled"):
        client.wait_for_admission("model", "rev", 1, lambda: "cancelled")
