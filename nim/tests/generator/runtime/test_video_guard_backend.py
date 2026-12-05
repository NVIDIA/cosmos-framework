# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Video guardrail backend selection: ONNX Runtime by default, TensorRT for multiview."""

import threading
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pytriton")
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator.runtime.guardrails import onnx, trt, video
from cosmos3_serving.model.profile_contract import MODEL_VARIANTS


def video_backend(variant):
    return GeneratorConfig(core={"model_variant": variant}).resolve().guardrails.video_backend


@pytest.mark.parametrize("variant", MODEL_VARIANTS)
def test_default_backend_is_onnx_except_multiview(variant):
    assert video_backend(variant) == ("tensorrt" if variant == "multiview" else "onnx")


@pytest.mark.parametrize("value,expected", [("onnx", "onnx"), ("TensorRT", "tensorrt")])
@pytest.mark.parametrize("variant", ["nano", "super", "multiview"])
def test_backend_override_applies_to_every_variant(monkeypatch, variant, value, expected):
    monkeypatch.setenv("COSMOS3_GUARDRAILS__VIDEO_BACKEND", value)
    assert video_backend(variant) == expected


def test_invalid_backend_override_fails(monkeypatch):
    monkeypatch.setenv("COSMOS3_GUARDRAILS__VIDEO_BACKEND", "trt")
    with pytest.raises(ValueError, match="video_backend"):
        GeneratorConfig().resolve()


def _record(calls, name):
    def build(path, *, device, **kwargs):
        calls.append((name, Path(path).parent.name, device, kwargs))
        return SimpleModel(name)

    return build


class SimpleModel:
    def __init__(self, name):
        self.name = name


@pytest.fixture
def processor(monkeypatch):
    monkeypatch.setattr(video.AutoImageProcessor, "from_pretrained", lambda path: "processor")


def test_onnx_backend_builds_onnx_sessions_without_engine_cache(monkeypatch, processor, tmp_path):
    calls = []
    monkeypatch.setattr(video, "OnnxFaceDetector", _record(calls, "OnnxFaceDetector"))
    monkeypatch.setattr(video, "OnnxSiglip", _record(calls, "OnnxSiglip"))
    monkeypatch.setattr(video, "TrtFaceDetector", lambda *a, **k: pytest.fail("TensorRT"))
    monkeypatch.setattr(video, "TrtSiglip", lambda *a, **k: pytest.fail("TensorRT"))
    cache = tmp_path / "tensorrt-engines"

    guard = video.VideoGuard(
        tmp_path, [0, 1], backend="onnx", trt_engine_cache=cache, enable_siglip=True, throughput=False, offload=False
    )

    assert [model.name for model in guard.face_detectors] == ["OnnxFaceDetector"] * 2
    assert [model.name for model in guard.siglip_models] == ["OnnxSiglip"]
    assert sorted(calls) == [
        ("OnnxFaceDetector", "detect_faces", "cuda:0", {}),
        ("OnnxFaceDetector", "detect_faces", "cuda:1", {}),
        ("OnnxSiglip", "siglip_filter", "cuda:1", {}),
    ]
    assert not cache.exists()


def test_tensorrt_backend_builds_cached_engines(monkeypatch, tmp_path):
    calls = []
    cache = tmp_path / "tensorrt-engines"
    monkeypatch.setattr(video, "TrtFaceDetector", _record(calls, "TrtFaceDetector"))

    guard = video.VideoGuard(
        tmp_path, [0], backend="tensorrt", trt_engine_cache=cache, enable_siglip=False, throughput=False, offload=False
    )

    assert [model.name for model in guard.face_detectors] == ["TrtFaceDetector"]
    assert guard.siglip_models == []
    assert calls == [("TrtFaceDetector", "detect_faces", "cuda:0", {"cache_dir": cache})]


def test_onnx_detector_pads_runs_to_its_batch_with_the_last_frame():
    frames = np.arange(10, dtype=np.uint8).reshape(10, 1, 1, 1).repeat(3, axis=-1)
    inputs = []

    def infer(x):
        inputs.append(x.copy())
        n = x.shape[0]
        return {"loc": np.arange(n)[:, None], "conf": np.arange(n)[:, None]}

    detector = object.__new__(onnx.OnnxFaceDetector)
    detector.infer = infer

    loc, conf = detector.detect(frames)

    assert loc.shape[0] == conf.shape[0] == 10
    assert [x.shape[0] for x in inputs] == [4, 4, 4]
    assert all(x.dtype == np.float16 for x in inputs)
    assert inputs[-1][:, 0, 0, 0].tolist() == [8, 9, 9, 9]


@pytest.mark.parametrize(
    "faces_cls, siglip_cls",
    [(onnx.OnnxFaceDetector, onnx.OnnxSiglip), (trt.TrtFaceDetector, trt.TrtSiglip)],
)
def test_backends_share_one_inference_interface(faces_cls, siglip_cls):
    for cls, methods in ((faces_cls, ("detect",)), (siglip_cls, ("prepare", "classify"))):
        assert all(callable(getattr(cls, method)) for method in methods)
        assert isinstance(cls.CHUNK_FRAMES, int) and cls.CHUNK_FRAMES > 0
    assert faces_cls.DETECT_WORKERS_PER_GPU >= 1


class Detector:
    CHUNK_FRAMES = 4
    DETECT_WORKERS_PER_GPU = 2

    @staticmethod
    def detect(frames):
        n = frames.shape[0]
        return np.zeros((n, 1)), np.zeros((n, 1))


def video_guard(**attributes):
    guard = object.__new__(video.VideoGuard)
    guard.offload = False
    guard.face_detectors = [Detector()]
    guard.siglip_models = [object()]
    guard.__dict__.update(attributes)
    return guard


def test_video_check_pixelates_and_runs_siglip_on_the_same_frames(monkeypatch):
    frames = np.zeros((6, 1, 1, 3), dtype=np.uint8)
    seen = []

    def pixelate(chunk, loc, conf):
        assert len(chunk) == len(loc) == len(conf)
        chunk += 1

    monkeypatch.setattr(video, "_pixelate_faces", pixelate)
    monkeypatch.setattr(video.VideoGuard, "_siglip_is_safe", lambda self, f: seen.append(len(f)) or False)

    out, blocked = video_guard().check(frames)

    assert blocked == "siglip"
    np.testing.assert_array_equal(out, frames + 1)
    assert seen == [6]


def test_siglip_classifies_the_original_frames_while_pixelation_edits_its_own_copy(monkeypatch):
    frames = np.arange(8, dtype=np.uint8).reshape(8, 1, 1, 1).repeat(3, axis=-1)
    original = frames.copy()
    pixelated = []
    all_pixelated = threading.Event()

    def pixelate(chunk, loc, conf):
        # Like the CPU pixelation: the chunk is edited in place.
        chunk[...] = 255
        pixelated.append(len(chunk))
        if sum(pixelated) == len(frames):
            all_pixelated.set()

    def is_safe(self, f):
        # Reading after every chunk was pixelated exposes any shared memory.
        assert all_pixelated.wait(timeout=5)
        np.testing.assert_array_equal(f, original)
        return True

    monkeypatch.setattr(video, "_pixelate_faces", pixelate)
    monkeypatch.setattr(video.VideoGuard, "_siglip_is_safe", is_safe)

    out, blocked = video_guard().check(frames)

    assert blocked is None
    np.testing.assert_array_equal(frames, original)
    assert (out == 255).all()


def _random_frames():
    return np.random.default_rng(0).integers(0, 255, (2, 20, 20, 3), dtype=np.uint8)


def test_frames_without_confident_faces_are_untouched(monkeypatch):
    monkeypatch.setattr(video, "_face_boxes", lambda *_: pytest.fail("no-face frames must not decode boxes"))
    frames = _random_frames()
    original = frames.copy()
    video._pixelate_faces(frames, np.zeros((2, 3, 4), np.float16), np.zeros((2, 3, 2), np.float16))
    np.testing.assert_array_equal(frames, original)


def test_confident_faces_are_pixelated_in_their_own_frame(monkeypatch):
    monkeypatch.setattr(video, "_face_boxes", lambda *_: torch.tensor([[0, 0, 10, 10]]))
    frames = _random_frames()
    original = frames.copy()
    confs = np.zeros((2, 3, 2), np.float16)
    confs[1, 0] = (0.0, 1.0)
    video._pixelate_faces(frames, np.zeros((2, 3, 4), np.float16), confs)
    np.testing.assert_array_equal(frames[0], original[0])
    assert not np.array_equal(frames[1, :10, :10], original[1, :10, :10])
    np.testing.assert_array_equal(frames[1, 10:], original[1, 10:])


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_onnx_inference_restores_the_callers_cuda_device():
    model = object.__new__(onnx.OnnxModel)
    model._device = torch.device("cuda:1")
    model.input_names, model.output_names = ["input"], ["output"]
    model.input_types = {"input": np.float32}
    seen = []
    model.session = SimpleNamespace(
        run=lambda _names, _feeds: seen.append(torch.cuda.current_device()) or [np.ones((1, 1), np.float32)]
    )
    original = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        outputs = model.infer(np.ones((1, 1), np.float32))
        assert seen == [1]
        assert torch.cuda.current_device() == 0
        np.testing.assert_array_equal(outputs["output"], np.ones((1, 1), np.float32))
    finally:
        torch.cuda.set_device(original)
