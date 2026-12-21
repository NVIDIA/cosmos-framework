# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Real HTTP contract checks without model weights or XPolicy transport."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
from pathlib import Path

import httpx
import msgpack
import msgpack_numpy
import numpy as np
import pytest

from cosmos_framework.posttrain.model.serving import create_model_app, serve_model
from cosmos_framework.posttrain.model.vpp2.serving.server import VPP2Serving
from cosmos_framework.posttrain.roles.rollout.serving.policy import PolicyProxyConfig
from cosmos_framework.posttrain.roles.rollout.serving.policy_backend import probe_service
from cosmos_framework.posttrain.roles.rollout.serving.policy_config import RobotServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app
from cosmos_framework.posttrain.tests.helpers.policy_http import server
from cosmos_framework.posttrain.tests.helpers.vpp2_transport import serving

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class ArithmeticModel:
    """A second model with a different schema demonstrates the common service seam."""

    def describe(self):
        return {"input": "numbers", "output": "sum"}

    def is_ready(self):
        return True

    async def infer(self, request):
        return sum(request["numbers"])

    async def infer_batch(self, requests):
        return [await self.infer(request) for request in requests]

    async def close(self):
        return None


class SeedModel:
    def __init__(self, replan_steps=24):
        self.replan_steps = replan_steps
        self.calls = []
        self.instructions = []
        self.concurrent = asyncio.Event()

    def describe(self):
        return dict(
            protocol="vpp2-history-v1",
            history_frames=8,
            history_stride=25,
            replan_steps=self.replan_steps,
            seed=1,
            video_seed_offset=10,
        )

    async def predict(self, request):
        self.calls.append(request["action_seed"])
        self.instructions.append(request.get("instruction"))
        if len(self.calls) == 2:
            self.concurrent.set()
        await asyncio.wait_for(self.concurrent.wait(), 3)
        return [{"action": np.array([request["action_seed"]], dtype=np.float32)}]


def test_common_model_api_auth_identity_and_batch(tmp_path):
    async def exercise():
        backend, description = create_model_app(ArithmeticModel(), identity="arithmetic", token="private")
        (tmp_path / "token").write_text("public")
        (tmp_path / "private").write_text("private")
        async with serving(backend) as origin:
            config = PolicyProxyConfig(
                "model", origin, str(tmp_path / "token"), str(tmp_path / "private"), "arithmetic", max_body_bytes=256
            )
            async with serving(create_app(config)) as endpoint:
                (tmp_path / "binding.json").write_text(json.dumps(dict(description, endpoint=endpoint)))
                binding_config = RobotServingConfig(("/python",), "/", "model", "arithmetic")
                assert (
                    await asyncio.to_thread(probe_service, binding_config, tmp_path, endpoint)
                ).identity == "arithmetic"
                headers = {
                    "Authorization": "Bearer public",
                    "X-Lepton-Replica-Target": socket.gethostname(),
                    "X-Policy-Incarnation": description["server_instance_id"],
                }
                async with httpx.AsyncClient(base_url=endpoint, headers=headers, trust_env=False) as client:
                    assert (await client.get("/describe")).json()["metadata"] == ArithmeticModel().describe()
                    response = await client.post(
                        "/infer_batch", content=msgpack.packb([{"numbers": [1, 2]}, {"numbers": [4]}])
                    )
                    assert msgpack.unpackb(response.content) == [3, 4]
                    assert (await client.post("/infer", content=msgpack.packb({"numbers": [2, 5]}))).status_code == 200
                    assert (
                        await client.post("/infer", content=b"", headers={"Authorization": "Bearer invalid"})
                    ).status_code == 401
                    assert (
                        await client.post("/infer", content=b"", headers={"X-Policy-Incarnation": "old"})
                    ).status_code == 409
                    assert (
                        await client.post("/infer", content=b"", headers={"X-Lepton-Replica-Target": ""})
                    ).status_code == 400
                    assert (await client.post("/infer", content=b"x" * 257)).status_code == 413
                    assert (
                        await client.post("/session/open", content=msgpack.packb({"session_id": "episode"}))
                    ).status_code == 404
                    assert (await client.post("/vpp2/call", content=b"")).status_code == 404
                (tmp_path / "binding.json").write_text(
                    json.dumps(dict(description, endpoint=endpoint, server_instance_id="stale"))
                )
                with pytest.raises(ValueError, match="incarnation"):
                    await asyncio.to_thread(probe_service, binding_config, tmp_path, endpoint)

    asyncio.run(exercise())


@pytest.mark.parametrize("replan_steps", [24, 25])
def test_sessions_preserve_history_replay_and_concurrency(tmp_path, replan_steps):
    async def exercise():
        model = SeedModel(replan_steps)
        history_upload_mode = "sampled" if replan_steps == 25 else "dense"
        service = VPP2Serving(model, omni=True)
        backend, description = create_model_app(service, identity="vpp2", token="private")
        assert description["metadata"]["supported_history_upload_modes"] == ["dense", "sampled"]
        assert description["metadata"]["history_upload_mode"] == history_upload_mode
        assert description["metadata"]["observation_stride"] == (25 if history_upload_mode == "sampled" else 1)
        (tmp_path / "token").write_text("public")
        (tmp_path / "private").write_text("private")
        async with serving(backend) as origin:
            config = PolicyProxyConfig("model", origin, str(tmp_path / "token"), str(tmp_path / "private"), "vpp2")
            async with serving(create_app(config)) as endpoint:
                headers = {
                    "Authorization": "Bearer public",
                    "X-Lepton-Replica-Target": socket.gethostname(),
                    "X-Policy-Incarnation": description["server_instance_id"],
                }
                async with httpx.AsyncClient(base_url=endpoint, headers=headers, trust_env=False) as client:

                    async def post(path, value):
                        response = await client.post(path, content=msgpack.packb(value, use_bin_type=True))
                        response.raise_for_status()
                        return msgpack.unpackb(response.content, raw=False)

                    requests = []
                    for name in ("first-session-0001", "second-session-0002"):
                        reference = dict(await post("/session/open", {"session_id": name}), session_id=name)
                        observation = {
                            "vision": {
                                camera: {"color": b"rgb"}
                                for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                            },
                            "state": {},
                            "instruction": "pick",
                        }
                        payload = (
                            {"observation": observation}
                            if not requests and history_upload_mode == "dense"
                            else {"observations": [{"step": 0, "observation": observation}]}
                        )
                        response = await client.post(
                            "/session/observe",
                            content=msgpack.packb(dict(reference, observation=observation, observations=[])),
                        )
                        assert response.status_code == 400
                        observed = await post("/session/observe", dict(reference, **payload))
                        assert observed["sequence"] == 0
                        assert await post("/session/observe", dict(reference, **payload)) == observed
                        requests.append(dict(reference, sequence=1, context={"step": 0, "instruction": "place"}))
                    answers = await asyncio.gather(
                        *(post("/session/infer", request) for request in [*requests, requests[0]])
                    )
                    expected = msgpack.unpackb(
                        msgpack.packb([{"action": np.array([1], dtype=np.float32)}], default=msgpack_numpy.encode),
                        raw=False,
                    )
                    assert answers == [{"sequence": 1, "result": expected}] * 3
                    assert await post("/session/infer", requests[0]) == answers[0]
                    assert model.calls == [1, 1]
                    assert model.instructions == ["place", "place"]
                    assert await post("/infer", {"action_seed": 1}) == expected
                    assert await post("/infer_batch", [{"action_seed": 1}] * 2) == [expected] * 2
                    response = await client.post(
                        "/session/infer", content=msgpack.packb(dict(requests[0], operation="close"))
                    )
                    assert response.status_code == 400
                    assert (
                        await post("/session/close", {k: v for k, v in requests[0].items() if k != "context"}) is None
                    )
                    assert service.sessions.sessions[requests[0]["session_id"]].closed
                    reset = await post("/session/open", {"session_id": requests[0]["session_id"]})
                    assert reset["generation"] != requests[0]["generation"] and reset["sequence"] == 0
                    history = service.sessions.sessions[requests[0]["session_id"]].history
                    assert history.step == -1 and history.inferences == 0

    asyncio.run(exercise())


@pytest.mark.parametrize("status", [401, 503])
def test_readiness_preserves_ingress_http_status(tmp_path, status):
    from fastapi import FastAPI
    from fastapi.responses import Response

    async def exercise():
        app = FastAPI()

        @app.get("/describe")
        async def reject():
            return Response(status_code=status)

        async with serving(app) as endpoint:
            (tmp_path / "token").write_text("secret")
            (tmp_path / "binding.json").write_text(
                json.dumps(dict(endpoint=endpoint, model="model", server_instance_id="id"))
            )
            config = RobotServingConfig(("/python",), "/", "model", "model")
            with pytest.raises(urllib.error.HTTPError) as error:
                await asyncio.to_thread(probe_service, config, tmp_path, endpoint)
            assert error.value.code == status

    asyncio.run(exercise())


def test_common_host_removes_binding_and_closes_failed_model(tmp_path):
    class AvailableModel(ArithmeticModel):
        ready = True
        closed = False

        def is_ready(self):
            return self.ready

        async def close(self):
            self.closed = True

    async def exercise():
        model = AvailableModel()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        task = asyncio.create_task(
            serve_model(model, identity="arithmetic", token="private", host="127.0.0.1", port=port, output=tmp_path)
        )
        try:
            async with asyncio.timeout(10):
                while not (tmp_path / "binding.json").exists():
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)
            binding = json.loads((tmp_path / "binding.json").read_text())
            async with httpx.AsyncClient(
                base_url=binding["endpoint"], headers={"Authorization": "Bearer private"}, trust_env=False
            ) as client:
                assert (await client.get("/health")).json()["ready"]
                model.ready = False
                # The HTTP host rejects work immediately, before its monitor shuts it down.
                app, _ = create_model_app(model, identity="arithmetic", token="private")
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://model") as probe:
                    for path in ("/health", "/infer"):
                        response = await probe.request(
                            "GET" if path == "/health" else "POST",
                            path,
                            headers={"Authorization": "Bearer private"},
                        )
                        assert response.status_code == 503
            with pytest.raises(RuntimeError, match="unavailable"):
                await asyncio.wait_for(task, 10)
            assert model.closed
            assert not (tmp_path / "binding.json").exists()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("protocol,path", [("yang", "/policy/v1/infer-batch"), ("robodojo_frozen", "/infer")])
def test_wire_credentials_limits_and_no_retry(tmp_path, protocol, path):
    upstream = server()
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    (tmp_path / "client").write_text("client-secret")
    (tmp_path / "backend").write_text(upstream.token)
    config = PolicyProxyConfig(
        protocol,
        f"http://127.0.0.1:{upstream.server_port}",
        str(tmp_path / "client"),
        str(tmp_path / "backend"),
        "checkpoint",
        max_body_bytes=16,
    )

    async def run():
        app = create_app(config)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
                assert (await client.post(path, content=b"denied")).status_code == 401
                assert not upstream.requests
                headers = {"Authorization": "Bearer client-secret", "Content-Type": "application/x-msgpack"}
                wire = b"\x81\xa5array\xc4\x03\x00\xff\x01"
                response = await client.post(path, content=wire, headers=headers)
                assert response.status_code == 200 and response.content == wire
                assert "set-cookie" not in response.headers
                assert upstream.requests == [(path, "Bearer backend-secret", wire)]
                assert (await client.post(path, content=b"x" * 17, headers=headers)).status_code == 413
                assert (await client.post("/policy/v1/register-server", headers=headers)).status_code == 404
                assert (await client.get("/health", headers=headers)).status_code == 200
                upstream.response_status = 503
                response = await client.post(path, content=wire, headers=headers)
                assert response.status_code == 503
                assert len(upstream.requests) == 2  # An ambiguous outcome must not replay inference.

    try:
        asyncio.run(run())
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join()


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_supervisor_publishes_only_proxy_and_cleans_on_parent_eof(tmp_path):
    root = tmp_path / "service"
    root.mkdir()
    proxy_port, backend_port = unused_port(), unused_port()
    while backend_port == proxy_port:
        backend_port = unused_port()
    cwd = str(Path(__file__).resolve().parents[3])
    config = tmp_path / "serving.json"
    config.write_text(
        json.dumps(
            {
                "command": [
                    sys.executable,
                    "-m",
                    "cosmos_framework.posttrain.tests.helpers.policy_http",
                    "--port",
                    "{port}",
                    "--token",
                    "{token_file}",
                ],
                "cwd": cwd,
                "protocol": "robodojo_frozen",
                "identity": "checkpoint",
                "port": proxy_port,
                "backend_port": backend_port,
                "startup_timeout": 10,
            }
        )
    )
    endpoint = f"http://127.0.0.1:{proxy_port}"
    with (tmp_path / "process.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "cosmos_framework.posttrain.roles.rollout.serving.processes",
                "--config",
                str(config),
                "--hosts",
                json.dumps([endpoint]),
                "--rank",
                "0",
                "--launch-id",
                "test",
                "--policy-directory",
                str(root),
            ],
            cwd=cwd,
            env={**os.environ, "PYTHONPATH": cwd},
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 15
            while not (root / "binding.json").exists():
                assert process.poll() is None, (tmp_path / "process.log").read_text()
                assert time.monotonic() < deadline, (tmp_path / "process.log").read_text()
                time.sleep(0.05)
            assert json.loads((root / "binding.json").read_text())["frozen_endpoint"] == endpoint
            assert (root / "token").read_text() != (root / "backend/token").read_text()
            response = httpx.post(
                endpoint + "/infer",
                content=b"observation",
                trust_env=False,
                headers={"Authorization": "Bearer " + (root / "token").read_text().strip()},
            )
            assert response.status_code == 200 and response.content == b"observation"
            process.stdin.close()
            process.wait(timeout=15)
            assert process.returncode == 0, (tmp_path / "process.log").read_text()
            assert not (root / "token").exists() and not (root / "backend/token").exists()
            with pytest.raises(httpx.ConnectError):
                httpx.get(f"http://127.0.0.1:{backend_port}/health", trust_env=False)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


def test_policy_proxy_import_does_not_require_optional_engines():
    # A clean interpreter catches transitive imports hidden by pytest's module cache.
    code = """
import importlib.abc
import sys

class RejectOptionalEngines(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'vllm', 'vllm_omni'}:
            raise AssertionError('Policy HTTP serving must not import ' + fullname)

sys.meta_path.insert(0, RejectOptionalEngines())
from cosmos_framework.posttrain.roles.rollout.serving.proxy import create_app
from cosmos_framework.posttrain.roles.rollout.serving.policy import PolicyProxyConfig
from cosmos_framework.posttrain.roles.rollout.serving.policy_process import run_policy
config = PolicyProxyConfig('yang', 'http://127.0.0.1:8080', '/unused/client', '/unused/backend', 'model')
app = create_app(config)
assert '/policy/v1/infer-batch' in {route.path for route in app.routes}
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
