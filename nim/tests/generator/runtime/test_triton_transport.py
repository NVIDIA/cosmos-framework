# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise the real PyTriton/gRPC/HTTP transport with a tiny engine substitute."""

import json
import socket
from contextlib import ExitStack

import numpy as np
import pytest

pytest.importorskip("pytriton")

from fastapi.testclient import TestClient
from pytriton.client import ModelClient
from pytriton.decorators import sample
from pytriton.model_config import ModelConfig, Tensor
from pytriton.triton import Triton, TritonConfig, TritonLifecyclePolicy

from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator.api import TritonBackend, create_app


def test_http_request_through_triton(tmp_path):
    # Reserve distinct free ports before starting Triton, without assuming 8001 is free.
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(2)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        grpc_port, metrics_port = [sock.getsockname()[1] for sock in sockets]
    base = GeneratorConfig().resolve()
    config = base.model_copy(
        update={
            "server": base.server.model_copy(
                update={"triton_grpc_port": grpc_port, "triton_metrics_port": metrics_port}
            )
        }
    )
    seen = []

    @sample
    def engine(**inputs):
        seen.append(json.loads(inputs["request_json"].item()))
        output = tmp_path / "image.jpg"
        output.write_bytes(b"jpeg-result")
        return {
            "media": np.array([str(output).encode()], dtype=np.bytes_),
            "action_json": np.array([b"null"], dtype=np.bytes_),
            "policy_json": np.array([b"null"], dtype=np.bytes_),
        }

    triton = Triton(
        config=TritonConfig(
            allow_http=False, grpc_address="127.0.0.1", grpc_port=grpc_port,
            metrics_address="127.0.0.1", metrics_port=metrics_port, exit_timeout_secs=1,
        ),
        triton_lifecycle_policy=TritonLifecyclePolicy(launch_triton_on_startup=False),
    )
    with triton:
        triton.bind(
            model_name="Cosmos3", infer_func=engine,
            inputs=[Tensor(name="request_json", dtype=np.bytes_, shape=(1,))],
            outputs=[Tensor(name=name, dtype=np.bytes_, shape=(1,))
                     for name in ("media", "action_json", "policy_json")],
            config=ModelConfig(batching=False), strict=True,
        )
        triton.run()
        with ModelClient(f"grpc://127.0.0.1:{grpc_port}", "Cosmos3", init_timeout_s=30) as client:
            client.wait_for_model(30)
        backend = TritonBackend(config)
        assert backend.ready()
        http = TestClient(create_app(config, backend))
        response = http.post("/v1/infer", json={"model_mode": "text2image", "prompt": "robot", "seed": 42})
        assert response.status_code == 200, response.text
        assert response.json() == {"b64_image": "anBlZy1yZXN1bHQ="}
        assert seen[0]["model_mode"] == "text2image"
        assert seen[0]["seed"] == 42
    assert not backend.ready()
