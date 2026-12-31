# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The inferencer's hand-off to the Interactive driver, exercised with stand-ins for the two block-3 modules: the ARRequest
the driver receives, the arguments of the two frozen entry signatures, the receipt, and the loud failure when the driver
modules are missing although the admission gate saw them."""

from __future__ import annotations

import contextlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.inference import ar_dispatch
from cosmos_framework.inference.preprocessing import ar_requests
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides
from cosmos_framework.inference.preprocessing.requests import SampleOutputs

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_FIXTURES = Path(__file__).resolve().parent / "config" / "tests" / "fixtures"


def _root(name: str) -> dict[str, Any]:
    return json.loads((_FIXTURES / f"causal-student.{name}.config.json").read_text())


def _document(name: str) -> dict[str, Any]:
    return _root(name)["model"]["config"]


def _settings(name: str) -> SimpleNamespace:
    document = _document(name)
    policy = document.get("teacher_forcing_replay_policy") or {}
    fixed = document.get("fixed_step_sampler_config")
    return SimpleNamespace(
        action_gen=False,
        sound_gen=False,
        resolution="480",
        tokenizer=SimpleNamespace(temporal_compression_factor=4),
        video_temporal_causal=True,
        causal_training_strategy=document.get("causal_training_strategy"),
        fixed_step_sampler_config=None if fixed is None else SimpleNamespace(**fixed),
        simulation_mode=None,
        teacher_forcing_frames_per_chunk=document.get("teacher_forcing_frames_per_chunk"),
        teacher_forcing_replay_policy=SimpleNamespace(**policy),
        vlm_config=SimpleNamespace(model_name="Qwen/Qwen3-VL-8B-Instruct"),
    )


def _sample(tmp_path: Path, name: str):
    overrides = OmniSampleOverrides(name="ar", output_dir=tmp_path / "ar", prompt="A red cube rolls.", num_frames=93)
    return overrides.build_sample(model_config=_settings(name))


def _pipeline(events: list[str] | None = None) -> SimpleNamespace:
    """The pipeline surface the dispatch touches: decode + the cached-decoder switch (G13), the latter recording its
    enter / exit into ``events`` so a test can order it against the driver calls."""
    log: list[str] = [] if events is None else events

    @contextlib.contextmanager
    def use_cached_decoder():
        log.append("cached-decoder:enter")
        yield
        log.append("cached-decoder:exit")

    return SimpleNamespace(
        decode=lambda latent: latent,
        decode_lidar=lambda latent: ("lidar", latent),
        tokenizer_vision_gen=SimpleNamespace(use_cached_decoder=use_cached_decoder),
    )


def _config_sigma(pipeline: Any) -> float | None:
    """What the K/V seeding pass would read when the driver is entered (trainer/pipelines/interactive/ar_generation.py)."""
    return getattr(getattr(pipeline, "config", None), "sigma_diffusion_forcing", None)


_SETUP = ar_requests.pin_ar_setup(
    use_torch_compile=True,
    use_cuda_graphs=True,
    compiled_region="language",
    diffusion_cache=False,
    cp_size=1,
    cfgp_size=1,
)


@pytest.fixture
def driver_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stand-ins for ar_video / ar_outputs registered under their real names; they record what they were called with."""
    calls: dict[str, Any] = {}

    def iter_ar_video(request, *, executor, pipeline, control, on_clean_vision_chunk=None):
        # a plain function returning the generator: the call itself is the event (a generator body would only run once
        # the writer consumes the frames, after its own event)
        calls.setdefault("events", []).append("iter_ar_video")
        calls["iter_ar_video"] = {
            "request": request,
            "executor": executor,
            "pipeline": pipeline,
            "control": control,
            "on_clean_vision_chunk": on_clean_vision_chunk,
            "sigma_diffusion_forcing": _config_sigma(pipeline),
        }

        def frames():
            yield {"vision": "frame-0"}
            yield {"vision": "frame-1"}

        return frames()

    def iter_ar_video_from_batch(request, data_batch, *, executor, pipeline=None, on_clean_vision_chunk=None):
        calls.setdefault("events", []).append("iter_ar_video_from_batch")
        calls["iter_ar_video_from_batch"] = {
            "request": request,
            "data_batch": data_batch,
            "executor": executor,
            "pipeline": pipeline,
            "on_clean_vision_chunk": on_clean_vision_chunk,
            "sigma_diffusion_forcing": _config_sigma(pipeline),
        }
        return iter([{"vision": "supplied-frame-0"}])

    def run(request, *, frames, decode, writer, debug=False, content=None, guardrail=None):
        calls.setdefault("events", []).append("run")
        calls["run"] = {
            "request": request,
            "frames": list(frames),
            "decode": decode,
            "writer": writer,
            "debug": debug,
            "content": content,
            "guardrail": guardrail,
        }
        if content is not None:  # what T1c's save_transfer_rgb adds to the receipt dict (D-T4-18)
            content["transfer_geometry"] = {"source": "save_transfer_rgb"}
        return [request.sample.output_dir / "vision.mp4"]

    def mv_run(request, *, frames, decode, writer, content=None, run_text_guardrail=None, **kwargs):
        calls.setdefault("events", []).append("mv_run")
        calls["mv_run"] = {
            "request": request,
            "frames": list(frames),
            "decode": decode,
            "writer": writer,
            "content": content,
            "run_text_guardrail": run_text_guardrail,
            "kwargs": kwargs,
        }
        return [request.sample.output_dir / "vision_view00_camera.mp4"]

    def sample_joint_ar_video(request, *, executor, pipeline=None):
        calls.setdefault("events", []).append("sample_joint_ar_video")
        calls["sample_joint_ar_video"] = {"request": request, "executor": executor, "pipeline": pipeline}
        return SimpleNamespace(
            vision_latent="VL",
            lidar_latent="LL",
            lidar_control=request.multiview.lidar.control,
            caption_chunks=[{"frame_start": 0}],
            rolling_prompt_schedule="sched",
        )

    def joint_run(
        request,
        *,
        vision_latent,
        lidar_latent,
        lidar_control,
        decode,
        decode_lidar,
        range_projection,
        lidar_fps,
        writer,
        caption_chunks,
        rolling_prompt_schedule=None,
        content=None,
        run_text_guardrail=None,
        **kwargs,
    ):
        calls.setdefault("events", []).append("joint_run")
        calls["joint_run"] = {
            "request": request,
            "vision_latent": vision_latent,
            "lidar_latent": lidar_latent,
            "lidar_control": lidar_control,
            "decode": decode,
            "decode_lidar": decode_lidar,
            "range_projection": range_projection,
            "lidar_fps": lidar_fps,
            "writer": writer,
            "caption_chunks": caption_chunks,
            "rolling_prompt_schedule": rolling_prompt_schedule,
            "content": content,
            "run_text_guardrail": run_text_guardrail,
            "kwargs": kwargs,
        }
        if content is not None:
            content["lidar_file"] = "lidar.safetensors"
        return [request.sample.output_dir / "vision_view00_camera.mp4", request.sample.output_dir / "lidar.safetensors"]

    ar_video = types.ModuleType(ar_requests.AR_DRIVER_MODULE)
    ar_video.iter_ar_video = iter_ar_video  # type: ignore[attr-defined]
    ar_video.iter_ar_video_from_batch = iter_ar_video_from_batch  # type: ignore[attr-defined]
    ar_outputs = types.ModuleType(ar_dispatch.AR_OUTPUTS_MODULE)
    ar_outputs.run = run  # type: ignore[attr-defined]
    ar_multiview_outputs = types.ModuleType(ar_dispatch.AR_MULTIVIEW_OUTPUTS_MODULE)
    ar_multiview_outputs.run = mv_run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, ar_requests.AR_DRIVER_MODULE, ar_video)
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_OUTPUTS_MODULE, ar_outputs)
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_MULTIVIEW_OUTPUTS_MODULE, ar_multiview_outputs)
    ar_joint = types.ModuleType(ar_dispatch.AR_JOINT_DRIVER_MODULE)
    ar_joint.sample_joint_ar_video = sample_joint_ar_video  # type: ignore[attr-defined]
    ar_joint_outputs = types.ModuleType(ar_dispatch.AR_MULTIVIEW_JOINT_OUTPUTS_MODULE)
    ar_joint_outputs.run = joint_run  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_JOINT_DRIVER_MODULE, ar_joint)
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_MULTIVIEW_JOINT_OUTPUTS_MODULE, ar_joint_outputs)
    return calls


def test_the_sample_reaches_the_driver_as_an_ar_request_and_comes_back_as_a_receipt(
    tmp_path: Path, driver_stubs: dict[str, Any]
) -> None:
    sample = _sample(tmp_path, "tf")
    student = ar_requests.recognise_causal_student(_document("tf"))
    assert student is not None
    events = driver_stubs.setdefault("events", [])
    pipeline = _pipeline(events)
    executor = SimpleNamespace(pipeline=pipeline)
    timers: list[str] = []
    conditioning = torch.zeros(3, 8, 8)  # the prepare loop's loaded clip (images[0]) for the generic modes
    action_inputs = None  # text2video: no action arm; the forward_dynamics pass-through is pinned in ar_requests_test

    @contextlib.contextmanager
    def timer(name: str):
        timers.append(name)
        yield

    receipt = ar_dispatch.run_autoregressive_sample(
        sample,
        student=student,
        setup=_SETUP,
        settings=_settings("tf"),
        executor=executor,
        control=None,
        seed=5,
        saving=True,
        timer=timer,
        debug=True,
        conditioning_image=conditioning,
        action=action_inputs,
    )
    call = driver_stubs["iter_ar_video"]
    request = call["request"]
    assert isinstance(request, ar_requests.ARRequest)
    assert request.student == student and request.setup is _SETUP and request.seed == 5 and request.mode == "text2video"
    assert request.temporal_compression_factor == 4 and request.latent_frames == 24
    assert request.conditioning_image is conditioning  # carried as-is for D's adapter (generic modes)
    assert request.action is None  # no action arm on text2video; the forward_dynamics pass-through: ar_requests_test
    assert call["executor"] is executor and call["pipeline"] is pipeline
    assert call["control"] is None and call["on_clean_vision_chunk"] is None
    run_call = driver_stubs["run"]
    assert run_call["request"] is request and run_call["frames"] == [{"vision": "frame-0"}, {"vision": "frame-1"}]
    assert run_call["decode"]("latent") == pipeline.decode("latent") and run_call["writer"] is True
    # decode runs inside the active scope: the wrapper delegates to pipeline.decode
    assert run_call["debug"] is True and isinstance(run_call["content"], dict)  # D-T4-18 pass-through
    assert isinstance(receipt, SampleOutputs) and receipt.status == "success"
    assert receipt.args["name"] == "ar" and receipt.outputs[0].files == [sample.output_dir / "vision.mp4"]
    assert receipt.outputs[0].content == {
        "transfer_geometry": {"source": "save_transfer_rgb"}
    }  # the writer's keys survive
    assert timers == ["OmniMoTModel.generate_samples_from_batch"]
    # G13: the cached causal decoder is entered before the driver runs and left after the writer finished
    assert events == ["cached-decoder:enter", "iter_ar_video", "run", "cached-decoder:exit"]


def test_a_camera_trajectory_sample_bounds_the_benchmark_by_the_requests_num_frames(
    tmp_path: Path, driver_stubs: dict[str, Any]
) -> None:
    """legacy inference.py:4407: the interactive timers count the request's num_frames, which camera_num_frames does not
    change; every other sample keeps the admitted request's latent frames."""
    student = ar_requests.recognise_causal_student(_document("tf"))
    pipeline = _pipeline()
    pipeline.config = SimpleNamespace(teacher_forcing_frames_per_chunk=4)
    bound: list[tuple[int, int | None]] = []

    def for_request(request: Any, *, chunk_size: int, latent_frame_count: int | None = None) -> None:
        bound.append((chunk_size, latent_frame_count))

    plain = _sample(tmp_path, "tf")
    camera = plain.model_copy(update={"camera_trajectory": "w-4", "camera_num_frames": 5})
    for sample in (plain, camera):
        ar_dispatch.run_autoregressive_sample(
            sample,
            student=student,
            setup=_SETUP,
            settings=_settings("tf"),
            executor=SimpleNamespace(pipeline=pipeline),
            control=None,
            seed=5,
            saving=True,
            timer=lambda name: contextlib.nullcontext(),
            interactive_clock=SimpleNamespace(for_request=for_request),
        )
    assert bound == [(4, None), (4, 24)]  # 1 + (93 - 1) // 4


def test_a_supplied_batch_runs_the_raw_batch_loop_and_the_benchmark_counts_the_requests_frames(
    tmp_path: Path, driver_stubs: dict[str, Any]
) -> None:
    """legacy inference.py:4422-4434: generate_batch hands its supplied forward_dynamics batch to the loop as the caller built
    it (no request prep); :4407 bounds the interactive timers by the request's num_frames, not by the batch's clip."""
    student = ar_requests.recognise_causal_student(_document("tf"))
    events = driver_stubs.setdefault("events", [])
    pipeline = _pipeline(events)
    pipeline.config = SimpleNamespace(teacher_forcing_frames_per_chunk=4)
    executor = SimpleNamespace(pipeline=pipeline)
    bound: list[tuple[int, int | None]] = []

    def for_request(request: Any, *, chunk_size: int, latent_frame_count: int | None = None) -> None:
        bound.append((chunk_size, latent_frame_count))

    sample = _sample(tmp_path, "tf").model_copy(update={"action_condition": True})
    data = {"video": [torch.zeros(3, 61, 8, 8)], "ai_caption": ["Move forward."], "action": [[torch.zeros(60, 64)]]}
    supplied = ar_requests.supplied_ar_batch(sample, data, input_video_key="video")
    assert supplied is not None
    receipt = ar_dispatch.run_autoregressive_sample(
        sample,
        student=student,
        setup=_SETUP,
        settings=_settings("tf"),
        executor=executor,
        control=None,
        seed=5,
        saving=True,
        timer=lambda name: contextlib.nullcontext(),
        action=supplied,
        interactive_clock=SimpleNamespace(for_request=for_request),
    )
    assert "iter_ar_video" not in driver_stubs  # the request prep is not entered
    call = driver_stubs["iter_ar_video_from_batch"]
    request = call["request"]
    assert request.mode == "forward_dynamics" and request.action is supplied and request.total_frames == 61
    assert call["data_batch"] is data and call["executor"] is executor and call["pipeline"] is pipeline
    assert call["on_clean_vision_chunk"] is None
    assert driver_stubs["run"]["request"] is request and driver_stubs["run"]["frames"] == [
        {"vision": "supplied-frame-0"}
    ]
    assert bound == [(4, 24)]  # 1 + (93 - 1) // 4, the request's frames (the 61-frame clip has 16)
    assert receipt.status == "success" and receipt.outputs[0].files == [sample.output_dir / "vision.mp4"]
    assert events == ["cached-decoder:enter", "iter_ar_video_from_batch", "run", "cached-decoder:exit"]


@pytest.mark.parametrize(("override", "seen"), [(None, 0.02), (0.5, 0.5)])
def test_the_samples_sigma_diffusion_forcing_is_on_the_model_config_when_the_loop_is_entered(
    tmp_path: Path, driver_stubs: dict[str, Any], override: float | None, seen: float
) -> None:
    """legacy inference.py:4377-4383: generate_batch puts the sample's sigma_diffusion_forcing on the model config before its
    autoregressive loop -- the supplied batch and the request loop alike -- and leaves it there; a sample without one keeps
    the model's own value. ar_generation_test pins that the K/V seeding pass reads that attribute when it runs."""
    student = ar_requests.recognise_causal_student(_document("tf"))
    common: dict[str, Any] = {
        "student": student,
        "setup": _SETUP,
        "settings": _settings("tf"),
        "control": None,
        "seed": 5,
        "saving": True,
        "timer": lambda name: contextlib.nullcontext(),
    }

    def pipeline_with_model_sigma() -> SimpleNamespace:
        pipeline = _pipeline()
        pipeline.config = SimpleNamespace(causal_training_strategy="diffusion_forcing", sigma_diffusion_forcing=0.02)
        return pipeline

    plain = _sample(tmp_path, "tf").model_copy(update={"sigma_diffusion_forcing": override})
    forward_dynamics = plain.model_copy(update={"action_condition": True})
    data = {"video": [torch.zeros(3, 61, 8, 8)], "ai_caption": ["Move forward."], "action": [[torch.zeros(60, 64)]]}
    supplied = ar_requests.supplied_ar_batch(forward_dynamics, data, input_video_key="video")
    assert supplied is not None

    pipeline = pipeline_with_model_sigma()
    ar_dispatch.run_autoregressive_sample(
        forward_dynamics, executor=SimpleNamespace(pipeline=pipeline), action=supplied, **common
    )
    assert driver_stubs["iter_ar_video_from_batch"]["data_batch"] is data
    assert driver_stubs["iter_ar_video_from_batch"]["sigma_diffusion_forcing"] == seen
    assert pipeline.config.sigma_diffusion_forcing == seen  # not restored after the sample, as legacy

    pipeline = pipeline_with_model_sigma()
    ar_dispatch.run_autoregressive_sample(plain, executor=SimpleNamespace(pipeline=pipeline), **common)
    assert driver_stubs["iter_ar_video"]["sigma_diffusion_forcing"] == seen


def test_a_non_writer_rank_hands_writer_false_to_the_outputs(tmp_path: Path, driver_stubs: dict[str, Any]) -> None:
    sample = _sample(tmp_path, "sf_dmd")
    student = ar_requests.recognise_causal_student(_document("sf_dmd"))
    assert student is not None
    ar_dispatch.run_autoregressive_sample(
        sample,
        student=student,
        setup=_SETUP,
        settings=_settings("sf_dmd"),
        executor=_pipeline(),  # an executor without .pipeline is its own pipeline surface
        control=None,
        seed=0,
        saving=False,
        timer=lambda name: contextlib.nullcontext(),
    )
    assert driver_stubs["run"]["writer"] is False
    assert driver_stubs["iter_ar_video"]["request"].student.sampler_mode == "distilled"
    assert driver_stubs["iter_ar_video"]["request"].conditioning_image is None  # default when the hook has none


def test_missing_driver_modules_fail_loudly_after_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, ar_requests.AR_DRIVER_MODULE, None)  # import raises ModuleNotFoundError
    sample = _sample(tmp_path, "tf")
    student = ar_requests.recognise_causal_student(_document("tf"))
    assert student is not None
    with pytest.raises(ValueError, match="autoregressive driver"):
        ar_dispatch.run_autoregressive_sample(
            sample,
            student=student,
            setup=_SETUP,
            settings=_settings("tf"),
            executor=SimpleNamespace(),
            control=None,
            seed=0,
            saving=True,
            timer=lambda name: contextlib.nullcontext(),
        )


def test_the_request_carries_the_call_sites_guidance_rule(tmp_path: Path) -> None:
    """Legacy's callers, not the loop, set guidance 1.0 for a distilled student (inference.py:4085-4086,
    transfer.py:1406-1407); the rf student keeps the request's guidance."""
    for name, expected in (("sf_dmd", 1.0), ("tf", None)):
        sample = _sample(tmp_path, name)
        student = ar_requests.recognise_causal_student(_document(name))
        assert student is not None
        request = ar_requests.admit_ar_request(
            sample, student=student, setup=_SETUP, temporal_compression_factor=4, seed=0
        )
        assert request.guidance == (float(sample.guidance) if expected is None else expected)
        if expected == 1.0:
            assert request.cfg_active is False


def test_the_video_guardrail_reaches_the_writer_bound_and_unchanged(
    tmp_path: Path, driver_stubs: dict[str, Any]
) -> None:
    """The writer applies the inferencer's video guardrail to the assembled generic-mode clip before the save (original
    inference.py:4403 order) and never on Transfer (D-T2-5); the dispatch only hands the bound callable through -- None when
    --guardrails is off."""
    sample = _sample(tmp_path, "tf")
    student = ar_requests.recognise_causal_student(_document("tf"))
    assert student is not None
    common = dict(
        student=student,
        setup=_SETUP,
        settings=_settings("tf"),
        executor=SimpleNamespace(pipeline=_pipeline()),
        control=None,
        seed=0,
        saving=True,
        timer=lambda name: contextlib.nullcontext(),
    )
    ar_dispatch.run_autoregressive_sample(sample, **common)
    assert driver_stubs["run"]["guardrail"] is None

    def guardrail(video):
        return video

    ar_dispatch.run_autoregressive_sample(sample, video_guardrail=guardrail, **common)
    assert driver_stubs["run"]["guardrail"] is guardrail


def test_a_multiview_sample_hands_its_view_inputs_to_the_driver(tmp_path: Path, driver_stubs: dict[str, Any]) -> None:
    """T4c: the chunk-0 entries ride on ARRequest.multiview; mode video_transfer, control None (the camera-major control is in
    the entries), frames per view; a save_latents sample is admitted and reaches the multiview writer with the flag (the writer
    owns ``latents.pt``, legacy inference_simulation.py:743-750)."""
    views = []
    for camera in ("camera_front_wide_120fov", "camera_cross_left_120fov"):
        control = tmp_path / f"{camera}.mp4"
        control.touch()
        views.append({"camera_key": camera, "control_path": str(control)})
    settings = _settings("mv_simauto")
    settings.teacher_forcing_kv_implementation = "multiview_maskless_kv"
    settings.diffusion_expert_config = SimpleNamespace(base_fps=30, num_view_embeddings=12)
    settings.rolling_prompt_policy = "segmented"  # the public student: one rolling sample through the streaming driver
    settings.rolling_kv_cache_chunks = 2
    document = _document("mv_simauto")
    student = ar_requests.recognise_causal_student(document)
    assert student is not None and student.multiview is not None

    def request(**fields: Any):
        return OmniSampleOverrides(
            name="mv",
            output_dir=tmp_path / "mv",
            prompt="A car.",
            num_frames=49,
            wsm={},
            multiview={"views": views, "load_caption_from_data": False},
            **fields,
        ).build_sample(model_config=settings)

    entries = SimpleNamespace(
        inputs=SimpleNamespace(
            num_frames_per_view=49, condition_frame_indexes_vision=[], share_vision_temporal_positions=True
        ),
        control={"stub": "control"},
        multiview={"stub": "multiview"},
        captions=None,  # the merged-prompt layout of this stub
    )
    common = dict(
        student=student,
        setup=_SETUP,
        settings=settings,
        executor=SimpleNamespace(pipeline=_pipeline()),
        control=None,
        seed=0,
        saving=True,
        timer=lambda name: contextlib.nullcontext(),
    )
    ar_dispatch.run_autoregressive_sample(request(), multiview=entries, **common)
    admitted = driver_stubs["iter_ar_video"]["request"]
    assert admitted.mode == "video_transfer" and admitted.control is None
    assert admitted.multiview is not None and admitted.multiview.entries is entries
    assert admitted.total_frames == 49 and admitted.prefix_frame_count == 0 == admitted.multiview.condition_count
    assert admitted.guidance == 1.0 and admitted.cfg_active is False
    assert admitted.save_latents is False
    ar_dispatch.run_autoregressive_sample(request(save_latents=True), multiview=entries, **common)
    assert driver_stubs["iter_ar_video"]["request"].save_latents is True
    written = driver_stubs["mv_run"]["request"]
    assert written is driver_stubs["iter_ar_video"]["request"] and written.sample.save_latents is True


def test_a_multiview_sample_runs_the_multiview_writer_with_the_text_cache_flag_and_the_text_guardrail(
    tmp_path: Path, driver_stubs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """T4c slice 4: the dispatch selects D's ar_multiview_outputs.run for a multiview sample (the single-view writer is untouched),
    sets pipeline.ar_use_text_cache from the request at legacy's point (inference_simulation.py:286), hands the text guardrail through,
    and fails loudly when the multiview writer module is missing although the admission gate saw the driver."""
    views = []
    for camera in ("camera_front_wide_120fov", "camera_cross_left_120fov"):
        control = tmp_path / f"{camera}.mp4"
        control.touch()
        views.append({"camera_key": camera, "control_path": str(control)})
    settings = _settings("mv_simauto")
    settings.teacher_forcing_kv_implementation = "multiview_maskless_kv"
    settings.diffusion_expert_config = SimpleNamespace(base_fps=30, num_view_embeddings=12)
    settings.rolling_prompt_policy = "segmented"
    settings.rolling_kv_cache_chunks = 2
    settings.compile = SimpleNamespace(enabled=False, use_cuda_graphs=False, ar_post_saturation_mode="default")
    student = ar_requests.recognise_causal_student(_document("mv_simauto"), root_config=_root("mv_simauto"))
    assert student is not None and student.multiview is not None and student.multiview.rolling is True

    def request(**fields: Any):
        return OmniSampleOverrides(
            name="mv",
            output_dir=tmp_path / "mv",
            prompt="A car.",
            num_frames=49,
            wsm={},
            multiview={"views": views, "load_caption_from_data": False},
            **fields,
        ).build_sample(model_config=settings)

    entries = SimpleNamespace(
        inputs=SimpleNamespace(
            num_frames_per_view=49, condition_frame_indexes_vision=[0], share_vision_temporal_positions=True
        ),
        control={"stub": "control"},
        multiview={"stub": "multiview"},
        captions=None,
    )
    pipeline = _pipeline()

    def text_guardrail(name: str, text: str) -> None:
        return None

    common = dict(
        student=student,
        setup=_SETUP,
        settings=settings,
        executor=SimpleNamespace(pipeline=pipeline),
        control=None,
        seed=0,
        saving=True,
        timer=lambda name: contextlib.nullcontext(),
    )
    receipt = ar_dispatch.run_autoregressive_sample(
        request(ar_use_text_cache=True), multiview=entries, text_guardrail=text_guardrail, **common
    )
    run = driver_stubs["mv_run"]
    assert "run" not in driver_stubs  # the single-view writer never ran
    assert run["request"].multiview.entries is entries and run["writer"] is True
    assert run["frames"] == [{"vision": "frame-0"}, {"vision": "frame-1"}]
    assert run["decode"]("latent") == pipeline.decode("latent")  # the active wrapper delegates to pipeline.decode
    # row 11 (DECLARED): the multiview writer takes the pipeline's replica partitioner (None on this stub pipeline), as legacy's
    # streaming RGB decode read ``model.replica_partitioner`` (inference_simulation.py:215)
    assert run["run_text_guardrail"] is text_guardrail and isinstance(run["content"], dict)
    assert run["kwargs"] == {"partitioner": None}
    assert pipeline.ar_use_text_cache is True  # legacy's `model.ar_use_text_cache = sample.ar_use_text_cache`
    assert receipt.outputs[0].files == [tmp_path / "mv" / "vision_view00_camera.mp4"]
    assert driver_stubs["events"] == ["iter_ar_video", "mv_run"]
    ar_dispatch.run_autoregressive_sample(request(), multiview=entries, **common)
    assert pipeline.ar_use_text_cache is False and driver_stubs["mv_run"]["run_text_guardrail"] is None
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_MULTIVIEW_OUTPUTS_MODULE, None)
    with pytest.raises(ValueError, match="autoregressive driver"):
        ar_dispatch.run_autoregressive_sample(request(), multiview=entries, **common)


def test_a_camera_only_sample_of_a_student_without_segmented_prompts_runs_the_caption_chunk_loop(
    tmp_path: Path, driver_stubs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """tracked change follow-up 3c: without ``rolling_prompt_policy == "segmented"`` a camera-only multiview sample goes to
    ``ar_multiview_chunking.run_caption_chunks`` (legacy inference_simulation.py:302-386) instead of the single streaming sample: the
    dispatch hands it the request sample, chunk 0's entries, a per-chunk admission (the chunk sample and its seed), the streaming
    driver, the decode and the cached-decoder switch (the loop opens one scope per chunk, :250), and opens no scope itself."""
    views = []
    for camera in ("camera_front_wide_120fov", "camera_cross_left_120fov"):
        control = tmp_path / f"{camera}.mp4"
        control.touch()
        views.append({"camera_key": camera, "control_path": str(control)})
    settings = _settings("mv_simauto")
    settings.teacher_forcing_kv_implementation = "multiview_maskless_kv"
    settings.diffusion_expert_config = SimpleNamespace(base_fps=30, num_view_embeddings=12)
    settings.rolling_kv_cache_chunks = 2  # a rolling-KV student without the segmented policy takes the loop too
    settings.input_caption_key = "ai_caption"
    student = ar_requests.recognise_causal_student(_document("mv_simauto"), root_config=_root("mv_simauto"))
    assert student is not None and student.multiview is not None

    def request(**fields: Any):
        return OmniSampleOverrides(
            name="mv",
            output_dir=tmp_path / "mv",
            prompt="A car.",
            wsm={},
            multiview={"views": views, "load_caption_from_data": False},
            **{"num_frames": 49, **fields},
        ).build_sample(model_config=settings)

    def entries_of(chunk_sample: Any, frames: int = 49) -> SimpleNamespace:
        return SimpleNamespace(
            inputs=SimpleNamespace(
                num_frames_per_view=frames, condition_frame_indexes_vision=[0], share_vision_temporal_positions=True
            ),
            control={"stub": "control"},
            multiview={"stub": "multiview"},
            captions=SimpleNamespace(captions=["front caption", "left caption"]),
            sample=chunk_sample,
        )

    calls: dict[str, Any] = {}

    def run_caption_chunks(sample, entries, **keywords):
        driver_stubs.setdefault("events", []).append("run_caption_chunks")
        calls.update(sample=sample, entries=entries, **keywords)
        keywords["content"]["caption_chunks"] = [{"frame_range": [0, 48]}]
        return [sample.output_dir / "vision_view00_camera.mp4"]

    chunking = types.ModuleType(ar_dispatch.AR_MULTIVIEW_CHUNKING_MODULE)
    chunking.run_caption_chunks = run_caption_chunks  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_MULTIVIEW_CHUNKING_MODULE, chunking)
    events = driver_stubs.setdefault("events", [])
    pipeline = _pipeline(events)
    executor = SimpleNamespace(pipeline=pipeline, device="device")

    def text_guardrail(name: str, text: str) -> None:
        return None

    common = dict(
        student=student,
        setup=_SETUP,
        settings=settings,
        executor=executor,
        control=None,
        seed=0,
        timer=lambda name: contextlib.nullcontext(),
    )
    sample = request(seed=7)
    first = entries_of(request(seed=7))
    first.plan = SimpleNamespace(
        chunks=(SimpleNamespace(index=0),)
    )  # Caption files provide a chunk plan; request-only prompts do not.
    receipt = ar_dispatch.run_autoregressive_sample(
        sample, multiview=first, saving=True, text_guardrail=text_guardrail, **common
    )
    assert events == ["run_caption_chunks"]  # neither the single streaming sample nor a dispatch-level decoder scope
    assert "iter_ar_video" not in driver_stubs and "mv_run" not in driver_stubs
    assert calls["sample"] is sample and calls["entries"] is first
    assert calls["decode"]("latent") == pipeline.decode("latent")  # the active wrapper delegates to pipeline.decode
    assert calls["writer"] is True and calls["partitioner"] is None
    assert calls["cached_decoder"] is pipeline.tokenizer_vision_gen.use_cached_decoder
    assert calls["prompt_port"].input_caption_key == "ai_caption" and calls["device"] == "device"
    assert calls["run_text_guardrail"] is text_guardrail
    assert "output_range" not in calls  # the Wan range is the loop's own default
    assert pipeline.ar_use_text_cache is False  # SIM:286, before the loop (the flag itself needs the segmented student)
    assert receipt.outputs[0].content == {"caption_chunks": [{"frame_range": [0, 48]}]}
    assert receipt.outputs[0].files == [tmp_path / "mv" / "vision_view00_camera.mp4"]
    # the per-chunk admission: the chunk sample's own frames and seed (inference.py:2097-2106), the chunk's entries on the request
    later = entries_of(request(seed=8, num_frames=13), frames=13)
    admitted = calls["admit"](later)
    assert admitted.seed == 8 and admitted.total_frames == 13 and admitted.multiview.entries is later
    assert admitted.mode == "video_transfer" and admitted.prefix_frame_count == 1
    # ... which passes the iterator's refusals like the first (a non-prefix conditioning is legacy's in-iterator error)
    broken = entries_of(request(seed=8), frames=49)
    broken.inputs.condition_frame_indexes_vision = [1]
    with pytest.raises(ValueError):
        calls["admit"](broken)
    # the streaming driver per chunk request, without a single-view control
    frames = list(calls["iter_frames"](admitted))
    assert frames == [{"vision": "frame-0"}, {"vision": "frame-1"}]
    assert driver_stubs["iter_ar_video"]["request"] is admitted and driver_stubs["iter_ar_video"]["control"] is None
    assert (
        driver_stubs["iter_ar_video"]["executor"] is executor and driver_stubs["iter_ar_video"]["pipeline"] is pipeline
    )
    # a non-writer rank runs the loop with writer False; a missing loop module fails like a missing driver
    ar_dispatch.run_autoregressive_sample(sample, multiview=first, saving=False, **common)
    assert calls["writer"] is False and calls["run_text_guardrail"] is None
    # legacy inference_simulation.py:195: the loop's decode normalizes by the active decoder's declared range
    pipeline.tokenizer_vision_gen.get_output_range = lambda: "[0,1]"
    ar_dispatch.run_autoregressive_sample(sample, multiview=first, saving=True, **common)
    assert calls["output_range"] == "[0,1]"
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_MULTIVIEW_CHUNKING_MODULE, None)
    with pytest.raises(ValueError, match="autoregressive driver"):
        ar_dispatch.run_autoregressive_sample(sample, multiview=first, saving=True, **common)


def _joint_case(tmp_path: Path) -> dict[str, Any]:
    """A joint camera + LiDAR sample with what the dispatch takes for it: sample, student, settings, multiview."""
    root = _root("mv_simauto")
    document = root["model"]["config"]
    views = []
    for camera in ("camera_front_wide_120fov", "camera_cross_left_120fov"):
        control = tmp_path / f"{camera}.mp4"
        control.touch()
        views.append({"camera_key": camera, "control_path": str(control)})
    lidar_control = tmp_path / "lidar_control.pt"
    torch.save(torch.rand(3, 2, 128, 1808), lidar_control)
    settings = _settings("mv_simauto")
    settings.teacher_forcing_kv_implementation = "multiview_maskless_kv"
    settings.diffusion_expert_config = SimpleNamespace(base_fps=30, num_view_embeddings=12)
    settings.lidar_tokenizer = SimpleNamespace(range_projection=document["lidar_tokenizer"]["range_projection"])
    settings.lidar_fps = 10.0
    student = ar_requests.recognise_causal_student(document, root_config=root)
    assert student is not None and student.multiview is not None and student.multiview.has_lidar_tokenizer
    sample = OmniSampleOverrides(
        name="joint",
        output_dir=tmp_path / "joint",
        prompt="A car.",
        num_frames=7,
        fps=30,
        wsm={},
        lidar={"control_path": str(lidar_control)},
        multiview={"views": views, "load_caption_from_data": False},
    ).build_sample(model_config=settings)
    assert sample.is_joint_cam_lidar_transfer
    entries = SimpleNamespace(
        inputs=SimpleNamespace(
            num_frames_per_view=7, condition_frame_indexes_vision=[], share_vision_temporal_positions=True
        ),
        control={"stub": "control"},
        multiview={"stub": "multiview"},
        captions=None,
    )
    return {"sample": sample, "student": student, "settings": settings, "multiview": entries}


def test_a_joint_camera_lidar_sample_runs_the_joint_entry_and_the_joint_writer_in_the_cached_decoder_scope(
    tmp_path: Path, driver_stubs: dict[str, Any]
) -> None:
    """T4d J4 + J5 (+ F16): the dispatch reads the LiDAR control (legacy prepare_joint_batch semantics) before the admission, carries it on
    request.multiview.lidar, and runs D's non-streaming joint entry and the joint writer WITHOUT a cached-decoder scope -- legacy's joint
    path decodes every view through model.decode with none (transfer.py:3154-3230; SIM:250's scope is generate_rgb_chunk's) -- with the
    LiDAR side of the writer's keywords taken from the admitted LidarARInputs."""
    events = driver_stubs.setdefault("events", [])  # the stubs and the cached-decoder switch log into one list
    pipeline = _pipeline(events)

    def guardrail(label: str, text: str) -> None:
        pass

    receipt = ar_dispatch.run_autoregressive_sample(
        **_joint_case(tmp_path),
        setup=_SETUP,
        executor=SimpleNamespace(pipeline=pipeline),  # no snapshot: the projection cross-check is skipped
        control=None,
        seed=0,
        saving=True,
        timer=lambda name: contextlib.nullcontext(),
        text_guardrail=guardrail,
    )
    # F16: no cached-decoder scope around the joint sample (a shared scope made views 1-6 differ on D's LiDAR GPU row); the streaming
    # driver and the RGB writer stay out
    assert events == ["sample_joint_ar_video", "joint_run"]
    assert "iter_ar_video" not in driver_stubs and "mv_run" not in driver_stubs
    entry = driver_stubs["sample_joint_ar_video"]
    request = entry["request"]
    assert entry["executor"].pipeline is pipeline and entry["pipeline"] is pipeline
    assert request.multiview is not None and request.multiview.lidar.num_lidar_sweeps == 2
    assert tuple(request.multiview.lidar.control.shape) == (3, 2, 128, 1808)
    assert pipeline.ar_use_text_cache == bool(
        request.ar_use_text_cache
    )  # SIM:286 before the generation, the joint arm too
    run = driver_stubs["joint_run"]
    assert run["request"] is request and run["vision_latent"] == "VL" and run["lidar_latent"] == "LL"
    assert run["lidar_control"] is request.multiview.lidar.control  # the entry's receipt of the request's control clip
    assert run["decode"]("latent") == pipeline.decode("latent")  # the active wrappers delegate to the pipeline
    assert run["decode_lidar"]("latent") == pipeline.decode_lidar("latent")
    assert run["range_projection"] is request.multiview.lidar.range_projection and run["lidar_fps"] == 10.0
    assert run["writer"] is True and run["caption_chunks"] == [{"frame_start": 0}]
    assert run["rolling_prompt_schedule"] == "sched" and run["run_text_guardrail"] is guardrail and run["kwargs"] == {}
    assert receipt.outputs[0].content == {"lidar_file": "lidar.safetensors"}
    assert [path.name for path in receipt.outputs[0].files] == ["vision_view00_camera.mp4", "lidar.safetensors"]


def test_the_joint_modules_go_through_the_drivers_import_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """T4d J5: the joint entry and the joint writer are selected for a joint sample and gated like the streaming driver; D's real modules
    on the chain import and expose the two callables the dispatch calls."""
    driver, outputs = ar_dispatch._driver_modules(multiview=True, joint=True)
    assert driver.__name__ == ar_dispatch.AR_JOINT_DRIVER_MODULE and callable(driver.sample_joint_ar_video)
    assert outputs.__name__ == ar_dispatch.AR_MULTIVIEW_JOINT_OUTPUTS_MODULE and callable(outputs.run)
    streaming, multiview_outputs = ar_dispatch._driver_modules(multiview=True)
    assert streaming.__name__ == ar_requests.AR_DRIVER_MODULE
    assert multiview_outputs.__name__ == ar_dispatch.AR_MULTIVIEW_OUTPUTS_MODULE
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_JOINT_DRIVER_MODULE, None)  # import raises ModuleNotFoundError
    with pytest.raises(ValueError, match="autoregressive driver"):
        ar_dispatch._driver_modules(multiview=True, joint=True)
    monkeypatch.setitem(
        sys.modules, ar_dispatch.AR_JOINT_DRIVER_MODULE, types.ModuleType(ar_dispatch.AR_JOINT_DRIVER_MODULE)
    )
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_MULTIVIEW_JOINT_OUTPUTS_MODULE, None)
    with pytest.raises(ValueError, match="autoregressive driver"):
        ar_dispatch._driver_modules(multiview=True, joint=True)


def _multiview_case(tmp_path: Path) -> dict[str, Any]:
    """A camera-only sample of a segmented rolling student with what the dispatch takes for it: sample, student, settings, multiview."""
    views = []
    for camera in ("camera_front_wide_120fov", "camera_cross_left_120fov"):
        control = tmp_path / f"{camera}.mp4"
        control.touch()
        views.append({"camera_key": camera, "control_path": str(control)})
    settings = _settings("mv_simauto")
    settings.teacher_forcing_kv_implementation = "multiview_maskless_kv"
    settings.diffusion_expert_config = SimpleNamespace(base_fps=30, num_view_embeddings=12)
    settings.rolling_prompt_policy = "segmented"
    settings.rolling_kv_cache_chunks = 2
    settings.compile = SimpleNamespace(enabled=False, use_cuda_graphs=False, ar_post_saturation_mode="default")
    student = ar_requests.recognise_causal_student(_document("mv_simauto"), root_config=_root("mv_simauto"))
    assert student is not None and student.multiview is not None and student.multiview.rolling is True
    sample = OmniSampleOverrides(
        name="mv",
        output_dir=tmp_path / "mv",
        prompt="A car.",
        num_frames=49,
        wsm={},
        multiview={"views": views, "load_caption_from_data": False},
    ).build_sample(model_config=settings)
    entries = SimpleNamespace(
        inputs=SimpleNamespace(
            num_frames_per_view=49, condition_frame_indexes_vision=[0], share_vision_temporal_positions=True
        ),
        control={"stub": "control"},
        multiview={"stub": "multiview"},
        captions=None,
    )
    return {"sample": sample, "student": student, "settings": settings, "multiview": entries}


def test_a_display_range_decoder_is_declared_to_every_writer(
    tmp_path: Path, driver_stubs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """legacy inference.py:3948-3949 / inference_simulation.py:195: the AR writers normalize by the range the active decoder declares.
    A ``[0,1]`` decoder (--use-taehv-super-decoder) reaches the single-view, multiview and joint writers as ``output_range``; the
    Wan range is the writers' own default and is not forwarded (the exact keywords of the tests above)."""
    pipeline = _pipeline()
    pipeline.tokenizer_vision_gen.get_output_range = lambda: "[0,1]"
    single_view: dict[str, Any] = {}

    def run(request, *, frames, decode, writer, debug=False, content=None, guardrail=None, **kwargs):
        single_view.update(kwargs)
        return [request.sample.output_dir / "vision.mp4"]

    monkeypatch.setattr(sys.modules[ar_dispatch.AR_OUTPUTS_MODULE], "run", run)
    student = ar_requests.recognise_causal_student(_document("tf"))
    assert student is not None
    cases = {
        "run": {"sample": _sample(tmp_path, "tf"), "student": student, "settings": _settings("tf")},
        "mv_run": _multiview_case(tmp_path),
        "joint_run": _joint_case(tmp_path),
    }
    for case in cases.values():
        ar_dispatch.run_autoregressive_sample(
            **case,
            setup=_SETUP,
            executor=SimpleNamespace(pipeline=pipeline),
            control=None,
            seed=0,
            saving=True,
            timer=lambda name: contextlib.nullcontext(),
        )
    assert single_view == {"output_range": "[0,1]"}
    assert driver_stubs["mv_run"]["kwargs"]["output_range"] == "[0,1]"
    assert driver_stubs["joint_run"]["kwargs"] == {"output_range": "[0,1]"}


def test_the_active_scope_covers_the_model_and_decode_in_one_scope_but_not_the_writer(
    tmp_path: Path, driver_stubs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = _sample(tmp_path, "tf")
    student = ar_requests.recognise_causal_student(_document("tf"))
    assert student is not None
    trace: list[str] = []
    depth = 0

    @contextlib.contextmanager
    def active():
        nonlocal depth
        depth += 1
        trace.append("open")
        try:
            yield
        finally:
            depth -= 1
            trace.append("close")

    pipeline = _pipeline()
    pipeline.decode = lambda latent: trace.append(f"decode@{depth}") or latent

    def frames_run(request, *, frames, decode, writer, debug=False, content=None, guardrail=None):
        for _ in frames:
            trace.append(f"consume@{depth}")
            decode("latent")
        trace.append(f"write@{depth}")  # the writer, the guardrails and the saving
        return [request.sample.output_dir / "vision.mp4"]

    monkeypatch.setattr(sys.modules[ar_dispatch.AR_OUTPUTS_MODULE], "run", frames_run)
    ar_dispatch.run_autoregressive_sample(
        sample,
        student=student,
        setup=_SETUP,
        settings=_settings("tf"),
        executor=pipeline,
        control=None,
        seed=0,
        saving=True,
        timer=lambda name: contextlib.nullcontext(),
        active=active,
    )
    # One scope for the whole iterator, so a device barrier at its end runs once per sample, not per latent frame.
    assert trace.count("open") == trace.count("close") == 1
    assert "write@0" in trace and "consume@0" not in trace
    assert trace.count("consume@1") == 2 and trace.count("decode@1") == 2 and "decode@0" not in trace


def test_a_consumer_that_fails_mid_iteration_closes_the_one_active_scope_while_the_traceback_is_alive(
    tmp_path: Path, driver_stubs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = _sample(tmp_path, "tf")
    student = ar_requests.recognise_causal_student(_document("tf"))
    assert student is not None
    trace: list[str] = []

    @contextlib.contextmanager
    def active():
        trace.append("open")
        try:
            yield
        finally:
            trace.append("close")  # a device barrier runs here, and a failed interval still counts

    def failing_run(request, *, frames, decode, writer, debug=False, content=None, guardrail=None):
        for _ in frames:
            raise RuntimeError("decode failed")  # the iterator is left suspended inside its scope
        return []

    monkeypatch.setattr(sys.modules[ar_dispatch.AR_OUTPUTS_MODULE], "run", failing_run)
    caught: BaseException | None = None
    try:
        ar_dispatch.run_autoregressive_sample(
            sample,
            student=student,
            setup=_SETUP,
            settings=_settings("tf"),
            executor=_pipeline(),
            control=None,
            seed=0,
            saving=True,
            timer=lambda name: contextlib.nullcontext(),
            active=active,
        )
    except RuntimeError as error:
        caught = error  # keep the exception, and with it the traceback and the writer's frame, alive
    assert caught is not None and caught.__traceback__ is not None
    # No garbage collection has run: the dispatch itself must have ended the scope, not the end of the object's life.
    assert trace == ["open", "close"]


def test_a_caption_chunk_that_fails_mid_iteration_closes_its_active_scope_while_the_traceback_is_alive(
    tmp_path: Path, driver_stubs: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    views = []
    for camera in ("camera_front_wide_120fov", "camera_cross_left_120fov"):
        control = tmp_path / f"{camera}.mp4"
        control.touch()
        views.append({"camera_key": camera, "control_path": str(control)})
    settings = _settings("mv_simauto")
    settings.teacher_forcing_kv_implementation = "multiview_maskless_kv"
    settings.diffusion_expert_config = SimpleNamespace(base_fps=30, num_view_embeddings=12)
    settings.rolling_kv_cache_chunks = 2
    settings.input_caption_key = "ai_caption"
    student = ar_requests.recognise_causal_student(_document("mv_simauto"), root_config=_root("mv_simauto"))
    assert student is not None and student.multiview is not None
    sample = OmniSampleOverrides(
        name="mv",
        output_dir=tmp_path / "mv",
        prompt="A car.",
        wsm={},
        multiview={"views": views, "load_caption_from_data": False},
        num_frames=49,
        seed=7,
    ).build_sample(model_config=settings)
    entries = SimpleNamespace(
        inputs=SimpleNamespace(
            num_frames_per_view=49, condition_frame_indexes_vision=[0], share_vision_temporal_positions=True
        ),
        control={"stub": "control"},
        multiview={"stub": "multiview"},
        captions=SimpleNamespace(captions=["front caption", "left caption"]),
        sample=sample,
        plan=SimpleNamespace(chunks=(SimpleNamespace(index=0),)),
    )
    trace: list[str] = []

    @contextlib.contextmanager
    def active():
        trace.append("open")
        try:
            yield
        finally:
            trace.append("close")

    def consume(payloads):
        for _ in payloads:
            raise RuntimeError("decode failed")  # the decoder fails on the first frame of the chunk

    def run_caption_chunks(chunk_sample, chunk_entries, *, iter_frames, **keywords):
        # the real loop hands the decoder a generator expression over the driver's iterator (ar_multiview_chunking.py:119)
        consume(payload for payload in iter_frames(chunk_entries))
        return []

    chunking = types.ModuleType(ar_dispatch.AR_MULTIVIEW_CHUNKING_MODULE)
    chunking.run_caption_chunks = run_caption_chunks  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, ar_dispatch.AR_MULTIVIEW_CHUNKING_MODULE, chunking)
    caught: BaseException | None = None
    try:
        ar_dispatch.run_autoregressive_sample(
            sample,
            multiview=entries,
            student=student,
            setup=_SETUP,
            settings=settings,
            executor=SimpleNamespace(pipeline=_pipeline(), device="device"),
            control=None,
            seed=0,
            saving=True,
            text_guardrail=lambda name, text: None,
            timer=lambda name: contextlib.nullcontext(),
            active=active,
        )
    except RuntimeError as error:
        caught = error  # keeps the traceback, and the suspended iterator it references, alive
    assert caught is not None and caught.__traceback__ is not None
    assert trace == ["open", "close"]
