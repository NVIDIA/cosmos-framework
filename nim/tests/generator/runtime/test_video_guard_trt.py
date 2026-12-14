# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""TensorRT video guardrail plumbing, with fake engines."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytriton")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from cosmos3_serving.generator.runtime.guardrails import trt, video
from cosmos3_serving.generator.runtime.guardrails.trt import batched


class FakeEngine:
    max_batch = 4

    def __init__(self):
        self.shapes = []

    def infer(self, x):
        self.shapes.append(tuple(x.shape))
        return {"y": x * 2}


def test_batched_pads_last_slice_and_trims_outputs():
    engine = FakeEngine()
    x = torch.arange(10).reshape(10, 1)

    outputs = batched(engine, x, pad=True)

    assert engine.shapes == [(4, 1), (4, 1), (4, 1)]
    assert torch.equal(torch.cat([o["y"] for o in outputs]), x * 2)


def test_batched_without_pad_keeps_short_last_slice():
    engine = FakeEngine()

    batched(engine, torch.zeros(6, 1))

    assert engine.shapes == [(4, 1), (2, 1)]


def video_guard(*detectors, siglip_models=()):
    guard = object.__new__(video.VideoGuard)
    guard.face_detectors = list(detectors)
    guard.siglip_models = list(siglip_models)
    guard.siglip_processor = None
    return guard


def add_to_chunk(amount):
    def pixelate(chunk, loc, conf):
        assert len(chunk) == len(loc) == len(conf)
        chunk += amount

    return pixelate


def test_blur_keeps_frame_order_across_devices(monkeypatch):
    frames = np.arange(11, dtype=np.uint8).reshape(11, 1, 1, 1).repeat(3, axis=-1)
    seen = []

    class FakeDetector:
        CHUNK_FRAMES = 3
        DETECT_WORKERS_PER_GPU = 1

        def __init__(self, name):
            self.name = name

        def detect(self, chunk):
            seen.append((self.name, int(chunk[0, 0, 0, 0])))
            n = chunk.shape[0]
            return np.zeros((n, 1, 4), np.float16), np.zeros((n, 1, 2), np.float16)

    monkeypatch.setattr(video, "_pixelate_faces", add_to_chunk(100))
    out = video_guard(FakeDetector("gpu0"), FakeDetector("gpu1"))._blur_faces(frames)

    np.testing.assert_array_equal(out, frames + 100)
    assert sorted(seen) == [("gpu0", 0), ("gpu0", 6), ("gpu1", 3), ("gpu1", 9)]


def test_siglip_policy_over_chunks():
    frames = np.zeros((10, 2, 2, 3), dtype=np.uint8)
    unsafe = next(iter(video._SIGLIP_UNSAFE_CLASSES))

    class FakeModel:
        CHUNK_FRAMES = 4

        def __init__(self, label):
            self.label = label

        @staticmethod
        def prepare(frames, processor):
            return frames

        def classify(self, chunk, processor):
            return np.full(len(chunk), self.label, np.uint8)

    assert video_guard(siglip_models=[FakeModel(0)])._siglip_is_safe(frames) is True
    # Chunks 0 and 2 go to the first model, so most frames are unsafe.
    assert video_guard(siglip_models=[FakeModel(unsafe), FakeModel(0)])._siglip_is_safe(frames) is False


@pytest.fixture
def fake_gpu(monkeypatch):
    gpu = SimpleNamespace(name="NVIDIA H100", major=9, minor=0, multi_processor_count=132)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: gpu)
    return gpu


def test_engine_cache_key_separates_incompatible_engines(tmp_path, fake_gpu):
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"weights")
    profile = ((1, 3), (4, 3), (8, 3))

    def path(trt_version="11.4.0.106"):
        fingerprint = trt.engine_fingerprint(
            "TrtSiglip", onnx, profile, torch.device("cuda:0"), trt_version
        )
        return trt.plan_path(Path("/cache"), fingerprint)

    base = path()
    assert path() == base
    assert path(trt_version="11.5.0.1") != base
    fake_gpu.name = "NVIDIA H200"
    assert path() != base
    fake_gpu.name = "NVIDIA H100"
    fake_gpu.multi_processor_count = 16  # MIG slice
    assert path() != base
    fake_gpu.multi_processor_count = 132
    onnx.write_bytes(b"new weights")
    assert path() != base


def test_blur_with_two_workers_per_gpu_keeps_order_and_gpu_assignment(monkeypatch):
    frames = np.arange(11, dtype=np.uint8).reshape(11, 1, 1, 1).repeat(3, axis=-1)
    seen = []

    class FakeDetector:
        CHUNK_FRAMES = 2
        DETECT_WORKERS_PER_GPU = 2

        def __init__(self, name):
            self.name = name

        def detect(self, chunk):
            seen.append((self.name, int(chunk[0, 0, 0, 0])))
            n = chunk.shape[0]
            return np.zeros((n, 1, 4), np.float16), np.zeros((n, 1, 2), np.float16)

    monkeypatch.setattr(video, "_pixelate_faces", add_to_chunk(1))
    out = video_guard(FakeDetector("gpu0"), FakeDetector("gpu1"))._blur_faces(frames)

    np.testing.assert_array_equal(out, frames + 1)
    # Chunk k still runs on GPU k mod 2.
    assert sorted(seen) == [("gpu0", 0), ("gpu0", 4), ("gpu0", 8), ("gpu1", 2), ("gpu1", 6), ("gpu1", 10)]
