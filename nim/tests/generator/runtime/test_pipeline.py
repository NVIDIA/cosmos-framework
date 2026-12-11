# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Runtime pipeline contracts using the installed PyTriton and vLLM-Omni stack."""

import json
import logging
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pytriton")
pytest.importorskip("vllm_omni")
from cosmos3_serving.configs import GeneratorConfig
from cosmos3_serving.generator import multiview
from cosmos3_serving.generator.runtime import diffusion, pipeline, server
from cosmos3_serving.generator.runtime.guardrails import onnx, text, video


def with_group(config, **groups):
    """``config`` with fields of its groups replaced, e.g. ``runtime={"enable_warmup": False}``."""
    return config.model_copy(
        update={name: getattr(config, name).model_copy(update=fields) for name, fields in groups.items()}
    )


def request_json(**overrides):
    payload = {
        "model_mode": "text2video",
        "prompt": "",
        "negative_prompt": None,
        "height": 2,
        "width": 3,
        "num_frames": 29,
        "num_inference_steps": 1,
        "guidance_scale": 1.0,
        "flow_shift": 1.0,
        "seed": 1,
        "fps": 24.0,
        "request_dir": "",
        "input_path": "",
        "action_args": None,
        "video_args": None,
    }
    payload.update(overrides)
    return np.array([json.dumps(payload, separators=(",", ":")).encode()], dtype=np.bytes_)


DIFFUSION_TIMING = {
    "diffusion_replica": 1,
    "steps": 4,
    "video_decode": 0.0,
    "omni": 2.5,
    "total": 2.75,
}
DIFFUSION_METADATA = {"timing": DIFFUSION_TIMING}


def make_pipeline(generate=None, **attributes):
    """A pipeline without engines; ``generate`` stands in for diffusion."""
    component = object.__new__(pipeline.Cosmos3)
    component.config = GeneratorConfig().resolve()
    component.replica_idx = 0
    component._warmed_up = False
    component.diffusion_replicas = []
    component.text_guard = None
    component.video_guard = None
    if generate is not None:
        component.generate_diffusion = generate
    component.__dict__.update(attributes)
    return component


class Guard:
    def __init__(self, check):
        self.check = check
        self.sleeps = 0

    def await_sleep(self):
        self.sleeps += 1


@pytest.mark.parametrize(("engines", "offload", "pipelines"), [(2, False, 4), (1, False, 2), (1, True, 1)])
def test_bind_registers_guard_diffusion_then_shallow_pipeline_replicas(engines, offload, pipelines):
    class TritonStub:
        _url = "grpc://test"

        def __init__(self):
            self.models = []

        def bind(self, **kwargs):
            self.models.append(kwargs)

    bound_guards = []
    text_guard = SimpleNamespace(bind=lambda triton, enable_warmup: bound_guards.append(enable_warmup))
    root = make_pipeline(
        diffusion_replicas=[object() for _ in range(engines)],
        text_guard=text_guard,
        replica_idx=99,
        _warmed_up=True,
    )
    root.config = with_group(
        root.config,
        parallelism={"dp_replicas": engines},
        memory={"text_guard_offload": offload},
        runtime={"enable_warmup": False},
    )
    triton = TritonStub()
    root.bind(triton)

    assert bound_guards == [False]
    assert [model["model_name"] for model in triton.models] == ["Cosmos3OmniDiffusion", "Cosmos3"]
    assert triton.models[0]["infer_func"] == root.diffusion_replicas
    instances = triton.models[1]["infer_func"]
    assert instances[0] is root
    assert [instance.replica_idx for instance in instances] == list(range(pipelines))
    assert all(instance.diffusion_replicas is root.diffusion_replicas for instance in instances)
    assert all(instance.text_guard is text_guard for instance in instances)
    assert all(instance._warmed_up is False for instance in instances)


def test_partial_startup_failure_closes_initialized_engine(monkeypatch):
    failure = RuntimeError("guardrail initialization failed")
    closed = []

    def start(self, gpus):
        self.diffusion_replicas.append(
            SimpleNamespace(replica_idx=0, omni=SimpleNamespace(shutdown=lambda: closed.append(0)))
        )
        raise failure

    monkeypatch.setattr(pipeline.Cosmos3, "_start", start)
    with pytest.raises(RuntimeError) as raised:
        pipeline.Cosmos3(GeneratorConfig().resolve())
    assert raised.value is failure
    assert closed == [0]


def test_disabled_guardrails_do_not_require_a_path(monkeypatch):
    config = GeneratorConfig(guardrails={"enable_text": False, "enable_video": False}).resolve()
    assert config.guardrails.path is None
    root = make_pipeline(config=config)
    monkeypatch.setattr(pipeline, "build_omni", lambda *_: object())
    monkeypatch.setattr(pipeline, "Cosmos3OmniDiffusion", lambda *_, **__: object())
    monkeypatch.setattr(pipeline, "TextGuard", lambda *_, **__: pytest.fail("text guard disabled"))
    monkeypatch.setattr(pipeline, "VideoGuard", lambda *_, **__: pytest.fail("video guard disabled"))
    root._start([0])
    assert root.text_guard is root.video_guard is None
    assert len(root.diffusion_replicas) == 1


@pytest.mark.parametrize("failure_stage", ["bind", "serve", None])
def test_serve_stops_triton_before_closing_engine(monkeypatch, failure_stage):
    events = []
    failure = RuntimeError("Triton failed")

    class TritonStub:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            events.append("start")
            return self

        def __exit__(self, *args):
            events.append("stop")

        def serve(self):
            if failure_stage == "serve":
                raise failure

    def bind(triton):
        if failure_stage == "bind":
            raise failure

    engine = SimpleNamespace(bind=bind, finalize=lambda: events.append("close engine"))
    monkeypatch.setattr(server, "Triton", TritonStub)
    monkeypatch.setattr(server, "Cosmos3", lambda config: engine)
    monkeypatch.setattr(server.signal, "signal", lambda *args: None)
    if failure_stage is None:
        server.serve(GeneratorConfig().resolve())
    else:
        with pytest.raises(RuntimeError) as raised:
            server.serve(GeneratorConfig().resolve())
        assert raised.value is failure
    assert events == ["start", "stop", "close engine"]


def test_diffusion_client_loads_and_removes_frame_file(monkeypatch, tmp_path):
    frames = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape((2, 3, 4, 3))
    frames_path = tmp_path / "frames.npy"
    np.save(frames_path, frames, allow_pickle=False)
    captured = {}
    metadata = {
        "timing": DIFFUSION_TIMING,
        "multiview": {"frames_per_view": 2},
        "lidar": {"path": "/tmp/lidar.safetensors"},
    }

    def infer_sample(*, request_json, timeout_s):
        captured["payload"] = json.loads(request_json.item())
        captured["timeout_s"] = timeout_s
        return {
            "output_frames_path": np.array([str(frames_path).encode()], dtype=np.bytes_),
            "action_json": np.array([b'{"shape":[1,2]}'], dtype=np.bytes_),
            "policy_json": np.array([b"null"], dtype=np.bytes_),
            "metadata_json": np.array([json.dumps(metadata).encode()], dtype=np.bytes_),
        }

    monkeypatch.setattr(diffusion.Cosmos3OmniDiffusion, "infer_sample", infer_sample)
    data = json.loads(request_json().item())
    loaded, action, loaded_metadata = make_pipeline().generate_diffusion(data)

    np.testing.assert_array_equal(loaded, frames)
    assert action == {"shape": [1, 2]}
    assert loaded_metadata == metadata
    assert captured == {"payload": data, "timeout_s": 3600 * 30}
    assert not frames_path.exists()


def test_frame_normalization_accepts_model_ranges_and_channel_first():
    channel_first = np.zeros((3, 2, 4, 5), dtype=np.float32)
    channel_first[0] = -1.0
    channel_first[1] = 0.0
    channel_first[2] = 1.0
    normalized = pipeline._normalize_video_frames(channel_first)
    assert normalized.shape == (2, 4, 5, 3)
    assert normalized.dtype == np.uint8
    assert normalized.flags.c_contiguous
    assert tuple(normalized[0, 0, 0]) == (0, 128, 255)


def test_uint8_frames_are_not_copied_by_normalization():
    frames = np.zeros((2, 3, 4, 3), dtype=np.uint8)
    assert pipeline._normalize_video_frames(frames) is frames


def test_image_response_is_jpeg():
    frames = np.full((1, 2, 3, 3), 127, dtype=np.uint8)
    with Image.open(BytesIO(pipeline._encode_image(frames))) as image:
        assert image.format == "JPEG"
        assert image.size == (3, 2)


class _Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return self.value


def siglip_guard(labels, sessions=1):
    """A SigLIP-only video guard whose sessions return ``labels`` in frame order."""
    calls = []
    offset = 0

    def processor(frames, *, return_tensors):
        assert return_tensors == "pt"
        return {"pixel_values": _Tensor(np.zeros((len(frames), 2), dtype=np.float32))}

    def infer(chunk):
        nonlocal offset
        calls.append(len(chunk))
        start, offset = offset, offset + len(chunk)
        return {"labels": np.asarray(labels[start : start + len(chunk)], dtype=np.int64)}

    def session():
        model = object.__new__(onnx.OnnxSiglip)
        model.infer = infer
        return model

    guard = object.__new__(video.VideoGuard)
    guard.siglip_processor = processor
    guard.siglip_models = [session() for _ in range(sessions)]
    return guard, calls


@pytest.mark.parametrize(
    ("labels", "safe"),
    [([1] + [0] * 9, True), ([0] * 15 + [1, 3], False), ([1, 0, 0, 0, 0, 3, 0, 0, 0, 0], False)],
)
def test_siglip_batches_frames_and_blocks_above_ten_percent(labels, safe):
    guard, calls = siglip_guard(labels)
    frames = np.zeros((len(labels), 2, 3, 3), dtype=np.uint8)
    assert guard._siglip_is_safe(frames) is safe
    assert calls == [min(8, len(labels) - start) for start in range(0, len(labels), 8)]


def test_request_failure_removes_temporary_directory(tmp_path):
    directory = tmp_path / "request"
    directory.mkdir()

    def generate(_data):
        raise RuntimeError("engine failed")

    with pytest.raises(RuntimeError, match="engine failed"):
        make_pipeline(generate).run(request_json(model_mode="text2image", num_frames=1, request_dir=str(directory)))
    assert not directory.exists()


def test_request_prompt_is_not_logged(caplog):
    secret_prompt = "customer-confidential expanded prompt"

    def generate(_data):
        raise RuntimeError("stop after request logging")

    caplog.set_level(logging.DEBUG, logger=pipeline.__name__)
    with pytest.raises(RuntimeError, match="stop after request logging"):
        make_pipeline(generate, text_guard=Guard(lambda _texts: None)).run(request_json(prompt=secret_prompt))
    assert secret_prompt not in caplog.text


def test_malformed_internal_json_is_an_internal_failure():
    with pytest.raises(json.JSONDecodeError):
        make_pipeline().run(np.array([b"{malformed"], dtype=np.bytes_))


def test_successful_video_request_emits_one_media_tensor(monkeypatch):
    generated = np.zeros((29, 2, 3, 3), dtype=np.float32)
    safe = np.full((29, 2, 3, 3), 127, dtype=np.uint8)

    def check(frames):
        assert frames.dtype == np.uint8
        return safe, None

    video_guard = Guard(check)
    monkeypatch.setattr(pipeline, "encode_video_frames", lambda *_args, **_kwargs: b"encoded-video")
    monkeypatch.setattr(pipeline, "write_media_file", lambda data: "/tmp/encoded-video.mp4")
    component = make_pipeline(lambda _data: (generated, None, DIFFUSION_METADATA), video_guard=video_guard)
    result = component.run(request_json())
    assert set(result) == {"media", "action_json", "policy_json", "multiview_json"}
    assert result["media"].item() == b"/tmp/encoded-video.mp4"
    assert json.loads(result["action_json"].item()) is None
    assert json.loads(result["policy_json"].item()) is None
    assert json.loads(result["multiview_json"].item()) is None
    assert video_guard.sleeps == 1


def test_video_request_rejects_an_output_frame_count_mismatch():
    video_guard = Guard(lambda _frames: pytest.fail("mismatched output must fail before safety"))
    component = make_pipeline(
        lambda _data: (np.zeros((28, 2, 3, 3), dtype=np.float32), None, DIFFUSION_METADATA),
        video_guard=video_guard,
    )
    with pytest.raises(RuntimeError, match="requested 29, got 28"):
        component.run(request_json())


def test_warmup_output_is_not_staged_for_the_api(monkeypatch):
    monkeypatch.setattr(pipeline, "encode_video_frames", lambda *_args, **_kwargs: b"encoded-video")
    monkeypatch.setattr(pipeline, "write_media_file", lambda data: pytest.fail("warmup output must not be staged"))
    component = make_pipeline(lambda _data: (np.zeros((29, 2, 3, 3), dtype=np.float32), None, DIFFUSION_METADATA))
    result = component.run(request_json(), is_warmup=True)
    assert result["media"].item() == b""


def test_action_only_request_skips_visual_processing(monkeypatch):
    predicted = {
        "data": [[0.0] * 8 for _ in range(32)],
        "shape": [32, 8],
        "dtype": "float32",
        "raw_action_dim": 8,
        "action_mode": "policy",
        "domain_id": 8,
    }
    monkeypatch.setattr(
        pipeline, "_normalize_video_frames", lambda *_args: pytest.fail("visual processing must not run")
    )
    result = make_pipeline(lambda _data: (None, predicted, DIFFUSION_METADATA)).run(
        request_json(
            model_mode="policy",
            num_frames=33,
            num_inference_steps=4,
            guidance_scale=3.0,
            flow_shift=5.0,
            fps=15.0,
            input_path="image.jpg",
            action_args={"action_mode": "policy"},
        )
    )
    assert result["media"].item() == b""
    assert json.loads(result["action_json"].item()) == predicted
    assert json.loads(result["policy_json"].item()) is None


def test_text_policy_block_is_returned_without_running_generation():
    text_guard = Guard(lambda texts: "blocklist" if texts == ["blocked input"] else None)
    component = make_pipeline(
        lambda _data: pytest.fail("blocked requests must not run generation"), text_guard=text_guard
    )
    result = component.run(request_json(prompt="blocked input"))

    assert result["media"].item() == b""
    assert json.loads(result["action_json"].item()) is None
    assert json.loads(result["policy_json"].item()) == {"decision": "blocked", "guardrail": "blocklist"}
    assert text_guard.sleeps == 1


def test_video_policy_block_is_returned_without_encoding(monkeypatch):
    monkeypatch.setattr(
        pipeline, "encode_video_frames", lambda *_args, **_kwargs: pytest.fail("blocked output must not be encoded")
    )
    component = make_pipeline(
        lambda _data: (np.zeros((29, 2, 3, 3), dtype=np.float32), None, DIFFUSION_METADATA),
        video_guard=Guard(lambda frames: (frames, "siglip")),
    )
    result = component.run(request_json())
    assert json.loads(result["policy_json"].item()) == {"decision": "blocked", "guardrail": "siglip"}


@pytest.mark.parametrize("enable_perf_log", [True, False])
def test_perf_log_reports_request_phases(caplog, monkeypatch, enable_perf_log):
    monkeypatch.setattr(pipeline, "encode_video_frames", lambda *_args, **_kwargs: b"mp4")
    monkeypatch.setattr(pipeline, "write_media_file", lambda data: "/tmp/encoded-video.mp4")
    component = make_pipeline(
        lambda _data: (np.zeros((29, 2, 3, 3), dtype=np.float32), None, DIFFUSION_METADATA),
        text_guard=Guard(lambda _texts: None),
        video_guard=Guard(lambda frames: (frames, None)),
    )
    component.config = with_group(component.config, server={"enable_perf_log": enable_perf_log})
    caplog.set_level(logging.INFO, logger=pipeline.__name__)

    component.run(request_json())

    phases = [r.getMessage() for r in caplog.records if " phases: " in r.getMessage()]
    if not enable_perf_log:
        assert phases == []
        return
    [line] = phases
    assert line.startswith("Request[pipeline_replica=0] phases: text-safety=")
    fields = dict(token.strip("[]").split("=", 1) for token in line.split(" phases: ")[1].split())
    assert fields["diffusion_replica"] == "1"
    assert fields["omni"] == "2.50s"
    assert fields["steps"] == "4"
    assert {"generate", "handoff", "visual-safety", "mp4-encode", "total"} <= set(fields)


def test_failed_generation_still_waits_for_the_text_guard_to_sleep():
    text_guard = Guard(lambda _texts: None)

    def generate(_data):
        raise ValueError("invalid conditioning")

    with pytest.raises(ValueError, match="invalid conditioning"):
        make_pipeline(generate, text_guard=text_guard).run(request_json(prompt="robot"))
    assert text_guard.sleeps == 1


def test_offloaded_text_guard_accepts_a_model_woken_by_warmup(monkeypatch):
    from cosmos3_serving.generator.runtime.component import Offloadable

    class Model(Offloadable):
        def _sleep(self):
            pass

        def _wake_up(self):
            pass

    guard = object.__new__(text.TextGuard)
    guard.model, guard.offload = Model(), True
    guard.blocklist = SimpleNamespace(is_safe=lambda prompt: (True, ""))
    monkeypatch.setattr(text.Qwen3GuardFilter, "is_blocked", classmethod(lambda cls, texts: False))
    # Triton's warmup leaves the model awake; the pipeline must not fail to wake it again.
    assert guard.check(["a robot"]) is None
    guard.await_sleep()
    assert guard.model._is_asleep
    assert guard.check(["a robot"]) is None
    guard.await_sleep()


@pytest.mark.parametrize(("enable_warmup", "flags"), [(False, [False, False]), (True, [True, False])])
def test_only_an_enabled_warmup_flags_the_first_call(enable_warmup, flags):
    """With warmup off, the first call is the user's request and must return media."""
    component = make_pipeline()
    component.config = with_group(component.config, runtime={"enable_warmup": enable_warmup})
    seen = []
    component.run = lambda request, *, is_warmup=False: seen.append(is_warmup)
    call = pipeline.Cosmos3.__call__.__wrapped__
    call(component, request_json())
    call(component, request_json())
    assert seen == flags


def test_flagged_warmup_request_is_not_staged_for_the_api(monkeypatch):
    monkeypatch.setattr(pipeline, "encode_video_frames", lambda *_args, **_kwargs: b"encoded-video")
    monkeypatch.setattr(pipeline, "write_media_file", lambda data: pytest.fail("warmup output must not be staged"))
    component = make_pipeline(lambda _data: (np.zeros((29, 2, 3, 3), dtype=np.float32), None, DIFFUSION_METADATA))
    result = component.run(request_json(warmup=True))
    assert result["media"].item() == b""


MV_CAMERAS = ["camera_front_wide_120fov", "camera_cross_right_120fov"]


def multiview_request(**overrides):
    return request_json(
        num_frames=2,
        fps=10.0,
        video_args={
            "multiview": {"views": [{"camera_key": camera, "prompt": f"{camera} caption"} for camera in MV_CAMERAS]},
            "per_view_negative_prompt": "negative caption",
        },
        **overrides,
    )


def test_multiview_text_guard_screens_every_caption_but_not_negatives():
    checked = []

    def check(texts):
        checked.extend(texts)
        return None

    component = make_pipeline(lambda _data: (None, {"shape": [1, 1]}, DIFFUSION_METADATA), text_guard=Guard(check))
    component.run(multiview_request(prompt="shared caption", negative_prompt="shared negative"))
    assert checked == ["shared caption", *(f"{camera} caption" for camera in MV_CAMERAS)]


def multiview_run(monkeypatch, tmp_path, *, frames=None, check=None, encode=None, perf_log=False):
    """Run a LiDAR multiview request; return (outcome, staged lidar file, camera files)."""
    lidar_path = tmp_path / "lidar.safetensors"
    lidar_path.write_bytes(b"lidar")
    metadata = {
        "timing": DIFFUSION_TIMING,
        "multiview": {"cameras": MV_CAMERAS, "frames_per_view": 2, "fps": 10.0},
        "lidar": {
            "path": str(lidar_path),
            "fps": 10.0,
            "num_frames": 2,
            "shape": [3, 2, 128, 1800],
            "channels": ["range"],
            "units": ["meters"],
            "apply_validity_mask": True,
            "validity_threshold": 0.5,
        },
    }
    output = np.zeros((4, 2, 3, 3), dtype=np.uint8) if frames is None else frames
    camera_files = []

    def stage(data):
        path = tmp_path / f"camera{len(camera_files)}.mp4"
        path.write_bytes(data)
        camera_files.append(path)
        return str(path)

    monkeypatch.setattr(multiview, "encode_video_frames", encode or (lambda *args, **kwargs: b"video"))
    monkeypatch.setattr(multiview, "write_media_file", stage)
    component = make_pipeline(
        lambda _data: (output, None, metadata),
        video_guard=Guard(check or (lambda clip: (clip, None))),
    )
    component.config = with_group(component.config, server={"enable_perf_log": perf_log})
    try:
        outcome = component.run(multiview_request())
    except Exception as exc:
        outcome = exc
    return outcome, lidar_path, camera_files


def test_multiview_request_preserves_camera_boundaries_and_lidar(monkeypatch, tmp_path):
    guarded = []

    def check(clip):
        guarded.append(clip.shape[0])
        return clip, None

    outcome, lidar_path, camera_files = multiview_run(monkeypatch, tmp_path, check=check)
    # Guardrails run once over the full camera-major output.
    assert guarded == [4]
    assert outcome["media"].item() == b""
    output = json.loads(outcome["multiview_json"].item())
    assert output["camera_order"] == MV_CAMERAS
    assert output["frames_per_view"] == 2
    assert output["lidar"]["path"] == str(lidar_path)
    # The response owns the staged files.
    assert lidar_path.exists() and len(camera_files) == 2 and all(path.exists() for path in camera_files)


def test_multiview_guardrail_block_removes_staged_lidar(monkeypatch, tmp_path):
    outcome, lidar_path, camera_files = multiview_run(monkeypatch, tmp_path, check=lambda clip: (clip, "siglip"))
    assert json.loads(outcome["policy_json"].item())["guardrail"] == "siglip"
    assert not lidar_path.exists() and camera_files == []


def test_multiview_frame_count_mismatch_removes_staged_lidar(monkeypatch, tmp_path):
    outcome, lidar_path, _ = multiview_run(monkeypatch, tmp_path, frames=np.zeros((3, 2, 3, 3), dtype=np.uint8))
    assert isinstance(outcome, RuntimeError)
    assert not lidar_path.exists()


def test_multiview_encode_failure_removes_staged_lidar(monkeypatch, tmp_path):
    def encode(*args, **kwargs):
        raise RuntimeError("ffmpeg failed")

    outcome, lidar_path, camera_files = multiview_run(monkeypatch, tmp_path, encode=encode)
    assert isinstance(outcome, RuntimeError)
    assert not lidar_path.exists() and camera_files == []


def test_multiview_failure_after_the_json_is_built_removes_every_staged_file(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "_log_phases", lambda *args: (_ for _ in ()).throw(KeyError("x")))
    outcome, lidar_path, camera_files = multiview_run(monkeypatch, tmp_path, perf_log=True)
    assert isinstance(outcome, KeyError)
    assert camera_files and not lidar_path.exists()
    assert not any(path.exists() for path in camera_files)


def frames_response(frames_path, metadata):
    return {
        "output_frames_path": np.array([str(frames_path).encode()], dtype=np.bytes_),
        "action_json": np.array([b"null"], dtype=np.bytes_),
        "policy_json": np.array([b"null"], dtype=np.bytes_),
        "metadata_json": np.array([json.dumps(metadata).encode()], dtype=np.bytes_),
    }


def test_diffusion_load_failure_removes_the_staged_lidar(monkeypatch, tmp_path):
    lidar_path = tmp_path / "lidar.safetensors"
    lidar_path.write_bytes(b"lidar")
    corrupt = tmp_path / "frames.npy"
    corrupt.write_bytes(b"not an npy file")
    metadata = {"timing": DIFFUSION_TIMING, "lidar": {"path": str(lidar_path)}}
    monkeypatch.setattr(
        diffusion.Cosmos3OmniDiffusion, "infer_sample", lambda **_: frames_response(corrupt, metadata)
    )
    with pytest.raises(ValueError):
        make_pipeline().generate_diffusion(json.loads(request_json().item()))
    assert not lidar_path.exists() and not corrupt.exists()


@pytest.mark.parametrize(
    ("video_args", "memory_mapped"),
    [(None, False), ({"wsm": {}}, False), ({"multiview": {"views": []}}, True)],
)
def test_only_multiview_output_is_memory_mapped(monkeypatch, tmp_path, video_args, memory_mapped):
    frames_path = tmp_path / "frames.npy"
    np.save(frames_path, np.zeros((2, 3, 4, 3), dtype=np.uint8), allow_pickle=False)
    monkeypatch.setattr(
        diffusion.Cosmos3OmniDiffusion,
        "infer_sample",
        lambda **_: frames_response(frames_path, {"timing": DIFFUSION_TIMING}),
    )
    loaded, _, _ = make_pipeline().generate_diffusion(json.loads(request_json(video_args=video_args).item()))
    assert isinstance(loaded, np.memmap) is memory_mapped
    assert not frames_path.exists()


def text_guard(monkeypatch, *, blocklisted=(), qwen_blocked=()):
    """A text guard whose Qwen3Guard call records each batch of texts it receives."""
    batches = []

    def is_blocked(cls, texts):
        batches.append(list(texts))
        return any(text in qwen_blocked for text in texts)

    monkeypatch.setattr(text.Qwen3GuardFilter, "is_blocked", classmethod(is_blocked))
    guard = object.__new__(text.TextGuard)
    guard.offload = False
    guard.blocklist = SimpleNamespace(is_safe=lambda text: (text not in blocklisted, ""))
    return guard, batches


def test_text_guard_classifies_all_texts_in_one_request_and_skips_blank_ones(monkeypatch):
    guard, batches = text_guard(monkeypatch)
    assert guard.check(["shared", "  ", "front", "rear"]) is None
    assert batches == [["shared", "front", "rear"]]


@pytest.mark.parametrize(
    ("blocklisted", "qwen_blocked", "expected", "classified"),
    [
        (("rear",), (), "blocklist", ["shared", "front"]),
        (("rear",), ("front",), "qwen3guard", ["shared", "front"]),
        ((), ("rear",), "qwen3guard", ["shared", "front", "rear"]),
        (("shared",), ("front",), "blocklist", []),
    ],
)
def test_text_guard_reports_the_first_blocking_text_in_order(
    monkeypatch, blocklisted, qwen_blocked, expected, classified
):
    guard, batches = text_guard(monkeypatch, blocklisted=blocklisted, qwen_blocked=qwen_blocked)
    assert guard.check(["shared", "front", "rear"]) == expected
    assert (batches or [[]])[0] == classified


def test_video_guard_pixelates_a_copy_in_detector_sized_chunks(monkeypatch):
    frames = np.full((10, 4, 4, 3), 100, dtype=np.uint8)
    seen = []

    class Detector:
        CHUNK_FRAMES = 4
        DETECT_WORKERS_PER_GPU = 1

        def detect(self, chunk):
            seen.append(len(chunk))
            return np.zeros((len(chunk), 1, 4)), np.zeros((len(chunk), 1, 2))

    def pixelate(chunk, loc, conf):
        chunk[...] = 0

    monkeypatch.setattr(video, "_pixelate_faces", pixelate)
    guard = object.__new__(video.VideoGuard)
    guard.face_detectors = [Detector()]
    blurred = guard._blur_faces(frames)
    assert sorted(seen) == [2, 4, 4]
    assert not blurred.any() and (frames == 100).all()
