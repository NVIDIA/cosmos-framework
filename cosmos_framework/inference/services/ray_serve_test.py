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

import importlib
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pydantic
import pytest
import requests
import yaml

pytest.importorskip("fastapi", reason="online serving needs the serve dependencies (fastapi)")
pytest.importorskip("httpx", reason="online serving needs the serve dependencies (httpx)")
pytest.importorskip("ray.serve", reason="online serving needs the serve dependencies (ray[serve])")

import fastapi  # noqa: E402
import numpy as np  # noqa: E402
import ray  # noqa: E402
import ray.serve  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from cosmos_framework.inference.inferencer import Inferencer  # noqa: E402
from cosmos_framework.inference.pipelines.omni import OmniInference  # noqa: E402
from cosmos_framework.inference.preprocessing.control_media_test import (  # noqa: E402
    write_ffv1_video,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides  # noqa: E402
from cosmos_framework.inference.preprocessing.requests import (  # noqa: E402
    SampleOutput,
    SampleOutputs,
)
from cosmos_framework.inference.runner_test import RecordingPipeline, _snapshot  # noqa: E402
from cosmos_framework.inference.services import ray_serve as ray_serve_module  # noqa: E402
from cosmos_framework.inference.services.ray_serve import (  # noqa: E402
    OmniModelWorker,
    OmniRouterDeployment,
    OmniRouterDeploymentArgs,
)
from cosmos_framework.inference.services.submit import Args as SubmitArgs  # noqa: E402
from cosmos_framework.inference.services.submit import submit  # noqa: E402
from cosmos_framework.runtime.launch.script_init import get_free_port  # noqa: E402

_CONFIGS_DIR = Path(__file__).parent / "ray_serve_configs"
_MEDIA = b"\x00\x01generated media\xff"


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("config_path", sorted(_CONFIGS_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_config(monkeypatch: pytest.MonkeyPatch, config_path: Path):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    config = yaml.safe_load(config_path.read_text())
    application = config["applications"][0]
    args = OmniRouterDeploymentArgs.model_validate(application["args"])
    assert "Cosmos3-Nano" in args.models
    assert args.models["Cosmos3-Nano"].setup.parallelism_preset == config_path.stem

    # `serve run <config>` imports the application builder from this path.
    module_name, _, builder_name = application["import_path"].partition(":")
    assert getattr(importlib.import_module(module_name), builder_name) is ray_serve_module.router_app_builder


@pytest.mark.L0
@pytest.mark.CPU
def test_configs_are_present():
    assert sorted(path.stem for path in _CONFIGS_DIR.glob("*.yaml")) == ["latency", "throughput"]


def _make_generate_app(mock_handle: AsyncMock) -> fastapi.FastAPI:
    app = fastapi.FastAPI()

    @app.post("/generate")
    async def generate(sample_overrides: OmniSampleOverrides) -> SampleOutputs:
        return await mock_handle.generate.remote(sample_overrides)

    return app


@pytest.mark.L0
@pytest.mark.CPU
def test_generate_e2e():
    mock_handle = AsyncMock()
    sample_kwargs = {"name": "test", "prompt": "a city"}
    mock_handle.generate.remote.return_value = SampleOutputs(
        args=sample_kwargs, status="success", outputs=[SampleOutput(content={}, files=[])]
    )
    client = TestClient(_make_generate_app(mock_handle))
    response = client.post("/generate", json=sample_kwargs)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["args"] == sample_kwargs
    mock_handle.generate.remote.assert_called_once()


@pytest.mark.L0
@pytest.mark.CPU
def test_generate_error_response():
    mock_handle = AsyncMock()
    sample_kwargs = {"name": "test", "prompt": "a city"}
    mock_handle.generate.remote.return_value = SampleOutputs(
        args=sample_kwargs, status="error", message="Out of memory", stack_trace="Traceback ..."
    )
    client = TestClient(_make_generate_app(mock_handle))
    response = client.post("/generate", json=sample_kwargs)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "error"
    assert data["message"] == "Out of memory"
    assert data["stack_trace"] is not None


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_resolves_requests_with_the_route_settings(tmp_path: Path) -> None:
    """The worker builds samples against the route's request settings, not the loaded pipeline's own config.

    The pipeline loaded from the released Cosmos3-Nano checkpoint carries a resolution outside the request literals
    ("512"); a worker that read it answered every request with a 500.
    """
    settings = SimpleNamespace(
        action_gen=False,
        sound_gen=False,
        resolution="480",
        tokenizer=SimpleNamespace(temporal_compression_factor=4),
        video_temporal_causal=False,
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
    )
    outputs = SampleOutputs(args={"name": "city"}, status="success", outputs=[SampleOutput(content={}, files=[])])
    pipe = MagicMock()
    pipe.model.config = SimpleNamespace(**(vars(settings) | {"resolution": "512"}))
    pipe.inferencer.settings = settings
    pipe.create_batches.side_effect = lambda sample_args_list: [(sample_args_list, {"batch": 1})]
    pipe.generate_batch.return_value = [outputs]

    # The class behind the Ray actor handle: the method runs here without a cluster.
    worker_cls = OmniModelWorker.__ray_metadata__.modified_class
    request = OmniSampleOverrides(name="city", output_dir=tmp_path / "city", prompt="A bustling city street at night")
    assert worker_cls.generate_batch(SimpleNamespace(pipe=pipe), [request]) == [outputs]

    (sample_args,), data_batch = pipe.generate_batch.call_args.args
    assert sample_args.name == "city"
    assert sample_args.resolution == "480"
    assert data_batch == {"batch": 1}


@pytest.mark.L0
@pytest.mark.CPU
def test_worker_generates_a_single_view_transfer_hint_request(tmp_path: Path) -> None:
    """A ``/generate`` request with a depth hint runs through the worker, as the ``packages/cosmos3`` worker ran it.

    Its raw batch is ``{}`` (legacy ``get_sample_data``); the resident route's prepared-batch entry loads the control
    and generates the chunk.
    """
    executor = RecordingPipeline(_snapshot(tmp_path))
    route = Inferencer.from_executor(cast(Any, executor))
    setup = SimpleNamespace(max_model_len=None, max_num_seqs=1)
    pipe = OmniInference(setup_args=cast(Any, setup), model=executor, inferencer=route)
    control = tmp_path / "control.mkv"
    write_ffv1_video(control, np.zeros((5, 32, 48, 3), dtype=np.uint8), fps=12)
    request = OmniSampleOverrides(
        name="hinted",
        output_dir=tmp_path / "hinted",
        prompt="A red cube.",
        num_frames=17,
        resolution="256",
        depth={"control_path": str(control)},
    )

    worker_cls = OmniModelWorker.__ray_metadata__.modified_class
    (outputs,) = worker_cls.generate_batch(SimpleNamespace(pipe=pipe), [request])
    assert outputs.status == "success"
    (call,) = executor.calls
    (entry,) = call["control"]
    (item,) = entry["items"]
    # legacy transfer.py:2047-2049: the 5-frame control is padded to the default 93-frame chunk
    assert call["num_frames"] == 93 and tuple(item.shape) == (3, 93, call["height"], call["width"])
    assert (tmp_path / "hinted" / "vision.mp4").is_file()  # a single output is written directly under <name>/

    sample = request.build_sample(model_config=route.settings)
    assert route.sample_data(sample) == {}
    assert [data for _, data in route.iter_batches([sample])] == [{}]
    assert len(executor.calls) == 1  # the raw-batch readers generate nothing


@ray.serve.deployment
class _FakeModelDeployment:
    """Stands in for ``OmniModelDeployment``: writes one file below the directory the router asked for, in the model's
    layout (``<request dir>/<output index>/<file>``), and returns it relative to the root."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir

    async def generate(self, sample_overrides: OmniSampleOverrides) -> SampleOutputs:
        assert sample_overrides.output_dir is not None
        output_file = sample_overrides.output_dir / "0" / "vision.mp4"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_bytes(_MEDIA + str(sample_overrides.seed).encode())
        return SampleOutputs(
            args=sample_overrides.model_dump(mode="json"),
            status="success",
            outputs=[SampleOutput(content={}, files=[output_file.relative_to(self.output_dir)])],
        )


@pytest.mark.L1
@pytest.mark.CPU
@pytest.mark.timeout(600)
def test_ray_serve_integration(tmp_path: Path):
    server_dir = tmp_path / "server"
    # Ray binds AF_UNIX sockets below its temp dir (<dir>/session_*/sockets/*, 107 bytes at most): keep it short.
    ray_temp_dir = tempfile.mkdtemp(prefix="ray-", dir="/tmp")
    ray.init(num_cpus=2, num_gpus=0, _temp_dir=ray_temp_dir)  # type: ignore
    try:
        port = get_free_port()
        ray.serve.start(http_options={"host": "127.0.0.1", "port": port})

        app = cast(ray.serve.Deployment, OmniRouterDeployment).bind(
            {"test-model": cast(ray.serve.Deployment, _FakeModelDeployment).bind(server_dir)},
            output_dir=server_dir,
        )
        ray.serve.run(app, name="test")
        base_url = f"http://127.0.0.1:{port}"

        response = requests.get(f"{base_url}/models")
        assert response.status_code == 200
        assert response.json() == ["test-model"]

        response = requests.get(f"{base_url}/info")
        assert response.status_code == 200
        info = response.json()
        assert info["models"] == ["test-model"]
        assert "output_dir" not in info  # the server directory is not reported to clients
        assert set(info["environment"]) == {"cosmos3_version", "commit_sha"}

        sample_kwargs = {"name": "test", "prompt": "A city at night"}
        response = requests.post(
            f"{base_url}/generate",
            json=sample_kwargs,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        for k, v in sample_kwargs.items():
            assert data["args"][k] == v
        # The router assigns the per-request output directory and a seed; the files come back relative to the root.
        assert 0 <= data["args"]["seed"] <= 10000
        (remote_file,) = data["outputs"][0]["files"]
        assert Path(data["args"]["output_dir"]) == server_dir / Path(remote_file).parts[0]
        assert Path(remote_file).parts[0].startswith("generate_")
        assert Path(remote_file).parts[1:] == ("0", "vision.mp4")
        response = requests.get(f"{base_url}/outputs/{remote_file}")
        assert response.status_code == 200
        assert response.content == _MEDIA + str(data["args"]["seed"]).encode()

        response = requests.post(
            f"{base_url}/generate",
            json={"name": "test", "prompt": "A city", "model": "nonexistent"},
        )
        assert response.status_code == 404
        assert "Model 'nonexistent' not found" in response.json()["detail"]

        # The submit client against the same router: request file in, downloaded outputs out.
        request_file = tmp_path / "city.json"
        request_file.write_text(json.dumps({"name": "city", "prompt": "A city at night", "model": "test-model"}))
        client_dir = tmp_path / "client"
        submit(
            SubmitArgs(
                output_dir=client_dir,
                input_files=[request_file],
                overrides=OmniSampleOverrides(seed=7),
                host="127.0.0.1",
                port=port,
            )
        )
        assert (client_dir / "city" / "0" / "vision.mp4").read_bytes() == _MEDIA + b"7"
        sample_outputs = json.loads((client_dir / "city" / "sample_outputs.json").read_text())
        assert sample_outputs["status"] == "success"
        assert sample_outputs["outputs"][0]["files"] == [str(client_dir / "city" / "0" / "vision.mp4")]
    finally:
        ray.serve.shutdown()
        ray.shutdown()  # type: ignore
        shutil.rmtree(ray_temp_dir, ignore_errors=True)


@pytest.mark.parametrize("field", ["pickle_file", "tensors_file"])
def test_generate_rejects_cli_only_replay_files(tmp_path: Path, field: str) -> None:
    """``POST /generate`` refuses the debug-replay file inputs: they name (and ``pickle_file`` unpickles) server files."""
    replay = tmp_path / "replay.bin"
    replay.write_bytes(b"\x80\x04N.")
    with pytest.raises(pydantic.ValidationError, match="cannot be set in a server request"):
        ray_serve_module.OmniServeSampleOverrides.model_validate({"prompt": "a cat", field: str(replay)})
    # The CLI overrides keep accepting them.
    OmniSampleOverrides.model_validate({"prompt": "a cat", field: str(replay)})
