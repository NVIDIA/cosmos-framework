# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise native async diffusion callbacks through the installed Triton server."""

import asyncio
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytriton")
pytest.importorskip("vllm_omni")
from PIL import Image  # noqa: E402
from pytriton.client import ModelClient  # noqa: E402
from pytriton.client.exceptions import PyTritonClientInferenceServerError  # noqa: E402
from pytriton.triton import Triton, TritonConfig  # noqa: E402

from cosmos3_serving.generator.runtime.diffusion import Cosmos3OmniDiffusion  # noqa: E402


class _Engine:
    def __init__(self, shared):
        self.shared = shared
        self.active = 0
        self.maximum = 0
        self.loops = set()
        self.threads = set()
        self.seeds = []
        self.dispatcher = None
        self.closed = False

    async def check_health(self):
        assert not self.closed
        self.loops.add(asyncio.get_running_loop())
        self.threads.add(threading.current_thread())
        if self.dispatcher is None:
            # Like AsyncOmni, leave an output task alive between requests.
            self.dispatcher = asyncio.create_task(asyncio.Event().wait())

    async def generate(self, *, prompt, sampling_params_list, output_modalities):
        seed = sampling_params_list[0].seed
        assert output_modalities == ["image"]
        with self.shared.lock:
            self.seeds.append(seed)
            self.active += 1
            self.maximum = max(self.maximum, self.active)
            self.shared.active += 1
            self.shared.maximum = max(self.shared.maximum, self.shared.active)
            if self.shared.active == self.shared.replicas:
                self.shared.release.set()
        try:
            if self.shared.parallel:
                async with asyncio.timeout(10):
                    while not self.shared.release.is_set():
                        await asyncio.sleep(0.01)
            await asyncio.sleep(0.02)
            if seed == 0:
                raise ValueError("invalid conditioning")
            yield SimpleNamespace(images=[Image.new("RGB", (2, 2), (seed, 0, 0))])
        finally:
            with self.shared.lock:
                self.active -= 1
                self.shared.active -= 1

    def shutdown(self):
        assert all(loop.is_closed() for loop in self.loops)
        assert all(not thread.is_alive() for thread in self.threads)
        if self.dispatcher is not None:
            assert self.dispatcher.cancelled()
        self.closed = True


def _request(url, seed, ready=None):
    data = {
        "model_mode": "text2image",
        "input_path": "",
        "prompt": "a park",
        "negative_prompt": "",
        "height": 2,
        "width": 2,
        "num_frames": 1,
        "num_inference_steps": 1,
        "guidance_scale": 4.0,
        "flow_shift": 10.0,
        "seed": seed,
        "fps": 24.0,
    }
    with ModelClient(
        url,
        Cosmos3OmniDiffusion.__name__,
        init_timeout_s=30,
        inference_timeout_s=15,
    ) as client:
        if ready is not None:
            ready.wait(timeout=10)
        result = client.infer_sample(
            request_json=np.array([json.dumps(data).encode()], dtype=np.bytes_)
        )
    frames_path = Path(result["output_frames_path"].item().decode())
    try:
        pixel = int(np.load(frames_path, allow_pickle=False)[0, 0, 0, 0])
    finally:
        frames_path.unlink(missing_ok=True)
    assert json.loads(result["action_json"].item()) is None
    assert json.loads(result["policy_json"].item()) is None
    assert json.loads(result["metadata_json"].item())["timing"]["steps"] == 1
    return pixel


@pytest.mark.parametrize("replicas", [1, 2])
def test_coupled_diffusion_isolates_requests_and_owns_callback_loops(replicas, monkeypatch):
    shared = SimpleNamespace(
        lock=threading.Lock(), release=threading.Event(), replicas=replicas,
        active=0, maximum=0, parallel=False,
    )
    engines = [_Engine(shared) for _ in range(replicas)]
    components = [
        Cosmos3OmniDiffusion(engine, index, max_sequence_length=8192)
        for index, engine in enumerate(engines)
    ]
    monkeypatch.setattr(Cosmos3OmniDiffusion, "_triton_url", None)
    with socket.socket() as available_port:
        available_port.bind(("127.0.0.1", 0))
        port = available_port.getsockname()[1]
    url = f"grpc://127.0.0.1:{port}"
    config = TritonConfig(
        grpc_address="127.0.0.1", grpc_port=port,
        allow_http=False, allow_metrics=False, exit_timeout_secs=5,
    )
    try:
        with Triton(config=config) as triton:
            Cosmos3OmniDiffusion.bind_instances(triton, components)
            triton.run()
            with pytest.raises(PyTritonClientInferenceServerError, match="invalid conditioning"):
                _request(url, 0)
            assert _request(url, 1) == 1
            assert not any(engine.closed for engine in engines)

            shared.parallel = True
            shared.release.clear()
            ready = threading.Barrier(4)
            with ThreadPoolExecutor(max_workers=4) as clients:
                futures = [clients.submit(_request, url, seed, ready) for seed in range(2, 6)]
                assert [future.result(timeout=30) for future in futures] == list(range(2, 6))

            assert all(engine.maximum == 1 for engine in engines)
            assert shared.maximum == replicas
            assert all(len(engine.loops) == len(engine.threads) == 1 for engine in engines)
            failed_engine = next(engine for engine in engines if 0 in engine.seeds)
            assert failed_engine.seeds[-1] != 0
    finally:
        # Triton must drain callbacks and their background tasks before engines close.
        for engine in engines:
            engine.shutdown()
    assert all(engine.closed for engine in engines)
