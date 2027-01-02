# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Joint sensor generation, including causal radar replay, and shared sensor decoding (retirement map item 3a, row 14): legacy ``transfer.py``'s
``generate_joint_cam_lidar_sample`` (:3388), ``generate_joint_cam_radar_sample`` (:3717) and
``generate_joint_cam_lidar_radar_sample`` (:3976) on the route's executor.

The bidirectional route uses the shared camera side, the sensor controls, the formatted prompt, the training-shaped batch
(``joint_sensor_requests``), ONE ``generate_samples_from_batch`` call with legacy's arguments (the distilled solver + guidance
1.0 when the executor runs a distilled student -- ``batching.distilled_sampling_options`` is the route's form of legacy's
``fixed_step_sampler_config`` branch -- the request's guidance otherwise, ``build_control_cfg_postprocess`` for the control
CFG, the inferencer's resolved seed), then the decodes: the camera views through ``_decode_joint_outputs`` (round-robin
over the replica partitioner, as the causal joint writer does) or ``decode_multiview_latent_per_view`` (the radar arms,
:3822 / :4113), the LiDAR clip through ``decode_lidar``, the radar grid through ``decode_radar``. The output dataclasses are
legacy's (:243-330) so the savers (``postprocessing/joint_sensor_outputs``) read the same fields.
Causal camera + radar and camera + LiDAR + radar requests use the same inputs and decoders
and generate one chunk at a time through the executor's causal radar sampler.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from cosmos_framework.data.generator.processors.multiview import (
    decode_multiview_latent_per_view,
    resident_host_tensor,
)
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.datasets.generator.multiview.surround_radar import FRONT_SENSOR_NAME
from cosmos_framework.inference.pipelines.transfer import build_control_cfg_postprocess
from cosmos_framework.inference.postprocessing.ar_multiview_joint_outputs import _decode_joint_outputs
from cosmos_framework.inference.preprocessing import joint_sensor_requests as joint
from cosmos_framework.inference.preprocessing.batching import distilled_sampling_options
from cosmos_framework.inference.preprocessing.lidar_ar_requests import (
    joint_lidar_num_sweeps,
    joint_lidar_sweep_ids,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.runtime.logging import log

# --- legacy transfer.py:243-330 -------------------------------------------------------------------------------------------------


@dataclass
class JointReplicaShare:
    """What each rank of a joint replica still holds for its own camera saves (legacy sharded the camera writes across
    the replica; the route's single-writer gate saves every camera on the writing rank, O2)."""

    local_decoded: dict[int, torch.Tensor]  # view index -> [1,C,F,H,W] on the device
    camera_control_item: torch.Tensor  # [1,3,V*F_padded,H,W]
    num_padded_frames_per_view: int


@dataclass
class JointCamLidarGenerationOutput:
    prompt: str | list[str]
    output_video: torch.Tensor | None  # [1,3,V*F,H,W] on the output rank, None elsewhere
    output_lidar: torch.Tensor | None  # [1,3,T_lidar,H,W] on the output rank, None elsewhere
    control_video: torch.Tensor | None  # [3,V*F,H,W]
    control_lidar: torch.Tensor  # [1,C,T_lidar,H,W]
    fps: float  # Camera FPS and MADS source-frame clock.
    lidar_fps: float  # Physical LiDAR sweep cadence used for model sampling and previews.
    original_hw: tuple[int, int]
    sample_n_views: int
    num_video_frames_per_view: int
    lidar_frame_ids: torch.Tensor | None  # [T_lidar]
    replica_share: JointReplicaShare | None = None
    lidar_condition_frames: list[int] = field(default_factory=list)


@dataclass
class SurroundRadarOutput:
    """One corner radar of a surround request: its generated scans and the inputs its KPI dump needs."""

    name: str  # multi_radar sensor name
    output_radar: torch.Tensor  # [1,6,T,H,W] generated, the corner's own polar grid
    control_radar: torch.Tensor  # [1,6,T,H,W] SD map
    real_radar: torch.Tensor  # [1,6,T,H,W] measured scans of the window
    frame_ids: torch.Tensor  # [T] camera-clock id of each scan
    scan_seconds: torch.Tensor  # [T] seconds from the first camera frame
    true_ambiguity: torch.Tensor  # [T] the sensor's true Doppler ambiguity (m/s)
    model_ambiguity: torch.Tensor  # [T] A' the model reads (ARS 620 band)
    ego_velocity: torch.Tensor  # [T,3] the corner mount's own velocity in its frame (m/s)
    radar_latent: torch.Tensor | None  # [1,C,T,h,w] generated latent on the host; None unless radar.write_kpi_dump
    generated_a_hat: torch.Tensor | None = None  # [T] decoded A_hat in the sensor's units, phase_plus_a tokenizers only


@dataclass
class JointCamRadarGenerationOutput:
    prompt: str | list[str]
    output_video: torch.Tensor  # [1,3,V*F,H,W]
    output_radar: (
        torch.Tensor | None
    )  # [1,6,T_radar,H,W] on the native polar grid; None when the front is not generated
    control_video: torch.Tensor  # [3,V*F,H,W]
    control_radar: torch.Tensor  # [1,6,T_radar,H,W]
    fps: float  # Camera FPS and MADS source-frame clock.
    radar_fps: float  # ARS 620 cycle rate used for model sampling and previews.
    original_hw: tuple[int, int]
    sample_n_views: int
    num_video_frames_per_view: int
    # Camera-clock id of each scan. Unlike LiDAR this is never None: the packer needs it.
    radar_frame_ids: torch.Tensor  # [T_radar]
    doppler_ambiguity: torch.Tensor | None  # [T_radar]
    # The generated radar latent [1,C,T,H,W] on the host, in the DiT's normalised scale: the radar KPI dump stores it so the
    # scorer can re-decode the scans at its own calibrated occupancy cutoff. None unless ``radar.write_kpi_dump`` is set (the
    # dump is the latent's only consumer, so ordinary requests skip the device-to-host copy).
    radar_latent: torch.Tensor | None = None
    # Surround radar (``radar.surround``): the corner radars, in group order after the front; None for front only.
    surround: list[SurroundRadarOutput] | None = None
    generated_a_hat: torch.Tensor | None = None  # [T] the generated scans' decoded A_hat (phase_plus_a tokenizers)
    # [T_radar] the front's measured scan times (s from the first camera frame); None when it sits on the radar grid.
    radar_scan_seconds: torch.Tensor | None = None


@dataclass
class JointCamLidarRadarGenerationOutput:
    """Cameras, LiDAR and radar generated together on one shared time axis; ``as_cam_lidar`` / ``as_cam_radar`` re-present
    the result as the pairwise outputs so the per-sensor savers run against it unchanged (:292-330)."""

    prompt: str | list[str]
    output_video: torch.Tensor
    output_lidar: torch.Tensor
    output_radar: (
        torch.Tensor | None
    )  # [1,6,T_radar,H,W] on the native polar grid; None when the front is not generated
    control_video: torch.Tensor
    control_lidar: torch.Tensor
    control_radar: torch.Tensor  # [1,6,T_radar,H,W]
    fps: float  # Camera FPS and MADS source-frame clock.
    lidar_fps: float
    radar_fps: float
    original_hw: tuple[int, int]
    sample_n_views: int
    num_video_frames_per_view: int
    lidar_frame_ids: torch.Tensor | None  # [T_lidar]
    radar_frame_ids: torch.Tensor  # [T_radar]
    doppler_ambiguity: torch.Tensor | None  # [T_radar]
    radar_latent: torch.Tensor | None = None  # [1,C,T,H,W] on the host, as the camera + radar output's
    surround: list[SurroundRadarOutput] | None = None  # the corner radars, as the camera + radar output's
    generated_a_hat: torch.Tensor | None = None  # [T], as the camera + radar output's
    radar_scan_seconds: torch.Tensor | None = None  # [T_radar], as the camera + radar output's
    lidar_condition_frames: list[int] = field(default_factory=list)

    def as_cam_lidar(self) -> JointCamLidarGenerationOutput:
        return JointCamLidarGenerationOutput(
            prompt=self.prompt,
            output_video=self.output_video,
            output_lidar=self.output_lidar,
            control_video=self.control_video,
            control_lidar=self.control_lidar,
            fps=self.fps,
            lidar_fps=self.lidar_fps,
            original_hw=self.original_hw,
            sample_n_views=self.sample_n_views,
            num_video_frames_per_view=self.num_video_frames_per_view,
            lidar_frame_ids=self.lidar_frame_ids,
            lidar_condition_frames=self.lidar_condition_frames,
        )

    def as_cam_radar(self) -> JointCamRadarGenerationOutput:
        return JointCamRadarGenerationOutput(
            prompt=self.prompt,
            output_video=self.output_video,
            output_radar=self.output_radar,
            control_video=self.control_video,
            control_radar=self.control_radar,
            fps=self.fps,
            radar_fps=self.radar_fps,
            original_hw=self.original_hw,
            sample_n_views=self.sample_n_views,
            num_video_frames_per_view=self.num_video_frames_per_view,
            radar_frame_ids=self.radar_frame_ids,
            doppler_ambiguity=self.doppler_ambiguity,
            radar_latent=self.radar_latent,
            surround=self.surround,
            generated_a_hat=self.generated_a_hat,
            radar_scan_seconds=self.radar_scan_seconds,
        )


JointSensorOutput = JointCamLidarGenerationOutput | JointCamRadarGenerationOutput | JointCamLidarRadarGenerationOutput


# --- the one-shot call (transfer.py:3482-3514 and its two twins) ----------------------------------------------------------------


def _pipeline(executor: Any) -> Any:
    return getattr(executor, "pipeline", executor)


def _generate(
    executor: Any, sample: OmniSampleArgs, data_batch: dict[str, object], *, seed: int, negative_prompt: Any
) -> dict[str, list[torch.Tensor]]:
    """Dispatch joint sampling to the causal radar or bidirectional executor entry point."""
    if sample.radar is not None and getattr(
        getattr(_pipeline(executor), "config", None), "video_temporal_causal", False
    ):
        replay: Callable[..., dict[str, list[torch.Tensor]]] | None = getattr(
            executor, "generate_causal_radar_samples_from_batch", None
        )
        if not callable(replay):
            raise RuntimeError("Causal radar replay is not supported by this executor.")
        return replay(
            data_batch,
            seed=seed,
            guidance=sample.guidance,
            num_steps=sample.num_steps,
            shift=sample.shift,
            shift_radar=sample.shift_radar,
            sigma_max=sample.sigma_max,
            has_negative_prompt=negative_prompt is not None,
        )
    options: dict[str, Any] = dict(
        sampler=None,
        guidance=sample.guidance,
        guidance_interval=sample.guidance_interval,
        velocity_postprocess_builder=build_control_cfg_postprocess(
            control_guidance=sample.control_guidance,
            control_guidance_interval=sample.control_guidance_interval,
        ),
        seed=[seed],
        n_sample=1,
        has_negative_prompt=negative_prompt is not None,
        num_steps=sample.num_steps,
        shift=sample.shift,
        # Bidirectional only: None uses rectified_flow_inference_config.shift_radar, or the shared grid if unset.
        # Causal radar uses the request field directly and defaults to the shared grid.
        # A camera + LiDAR request carries no radar: request admission refuses shift_radar without a radar hint, and the executor
        # refuses a radar shift without radar, so it is not sent.
        radar_shift=sample.shift_radar if sample.radar is not None else None,
        sigma_max=sample.sigma_max,
        normalize_cfg=sample.normalize_cfg,
    )
    options.update(distilled_sampling_options(executor))
    sampling_scope = getattr(executor, "_sampling_scope", None)
    with sampling_scope() if sampling_scope is not None else contextlib.nullcontext():
        return getattr(executor, "generate_samples_from_batch")(data_batch, **options)


def _latent(outputs: dict[str, list[torch.Tensor]], stream: str, *, mode_name: str) -> torch.Tensor:
    if stream not in outputs or not outputs[stream]:
        label = {"vision": "camera", "lidar": "LiDAR", "radar": "radar"}[stream]
        raise RuntimeError(f"Joint {mode_name} generation returned no {label} latents")
    latent = outputs[stream][-1]
    return latent.unsqueeze(0) if latent.ndim == 4 else latent


def _radar_latents(outputs: dict[str, list[torch.Tensor]], *, mode_name: str, num_sensors: int) -> list[torch.Tensor]:
    """The generated radar latents ``[1,C,T,h,w]``, one per radar sensor in group order (front first)."""
    latents = outputs.get("radar") or []
    if not latents:
        _latent(outputs, "radar", mode_name=mode_name)  # raises legacy's "returned no radar latents"
    if len(latents) != num_sensors:
        raise RuntimeError(
            f"Joint {mode_name} generation returned {len(latents)} radar latents for {num_sensors} sensors"
        )
    return [latent.unsqueeze(0) if latent.ndim == 4 else latent for latent in latents]


def _source_window(camera: Any) -> tuple[int, int]:
    """``(first source frame, source frames spanned)`` of the kept camera window (legacy requests: ``(0, F_output)``)."""
    ids = getattr(camera, "source_frame_ids", None)
    if ids is None or ids.numel() == 0:
        return 0, camera.output_camera_frames
    return int(ids[0]), int(ids[-1]) - int(ids[0]) + 1


def _lidar_sweeps(camera: Any, *, lidar_fps: float) -> int | None:
    """The sweep cap of the LiDAR read: legacy requests take ``round(F * lidar_fps / fps)`` from the start of the file; a
    source-clock request takes every sweep inside its kept source frames (None = no cap)."""
    if getattr(camera, "source_frame_ids", None) is not None:
        return None
    return joint_lidar_num_sweeps(camera.output_camera_frames, camera_fps=camera.camera_fps, lidar_fps=lidar_fps)


def _radar_window_kwargs(camera: Any) -> dict[str, int]:
    """The front radar's window arguments: the kept camera frames' source span (legacy: the first F_output frames)."""
    first, span = _source_window(camera)
    return {"num_camera_frames": span} if first == 0 else {"num_camera_frames": span, "first_camera_frame_id": first}


def _lidar_window_kwargs(camera: Any) -> dict[str, int]:
    """The LiDAR sweeps inside the kept camera window's source frames, when the window is not the legacy one."""
    if getattr(camera, "source_frame_ids", None) is None:
        return {}
    first, span = _source_window(camera)
    return {"min_source_frame_id": first, "max_source_frame_id": first + span - 1}


# The 10 Hz sweep grid on the 30 fps source clock (joint_lidar_sweep_ids places sweeps every 3 source frames).
SOURCE_FRAMES_PER_LIDAR_SWEEP = joint.SOURCE_FRAMES_PER_LIDAR_SWEEP


def _check_lidar_window(camera: Any, lidar_frame_ids: torch.Tensor | None) -> None:
    """The packer places sweep 0 at camera time 0: on a windowed request the first sweep must be the window's first
    camera frame (training aligns the opening to a shared RGB / LiDAR frame), and no sweep may fall after its last."""
    ids = getattr(camera, "source_frame_ids", None)
    if ids is None or lidar_frame_ids is None or lidar_frame_ids.numel() == 0:
        return
    first, _ = _source_window(camera)
    if int(lidar_frame_ids[0]) != first:
        raise ValueError(
            f"multiview.source_frame_start {first} is not a LiDAR sweep frame (first sweep in the window: "
            f"{int(lidar_frame_ids[0])}); start the window on a sweep"
        )
    # The packer places sweeps on a fixed grid (sweep i at camera time i / lidar_fps): a missing interior sweep would shift
    # every later one.
    # The expected grid runs through the window's last kept frame, so a truncated archive (tail missing) is caught too.
    step = SOURCE_FRAMES_PER_LIDAR_SWEEP
    expected = torch.arange(first, int(ids[-1]) + 1, step, dtype=torch.int64)
    if not torch.equal(lidar_frame_ids.to(torch.int64).cpu(), expected):
        raise ValueError(
            f"the LiDAR archive does not hold every sweep of the window {first}..{int(ids[-1])}: ids {lidar_frame_ids.tolist()}"
        )


# Auto V2 training lets the front radar's first scan trail the window opening by at most one source frame.
MAX_FRONT_RADAR_OPENING_LAG = joint.MAX_FRONT_RADAR_OPENING_LAG


def _check_front_radar_window(camera: Any, radar_frame_ids: torch.Tensor, names: list[str]) -> None:
    """On a windowed request the front radar's first scan must open the window (lag <= 1 source frame).

    The front archive is read for every radar request, and training aligns on it before it selects the radars to keep, so
    the bound holds even when ``names`` leaves the front out.
    """
    del names  # the bound does not depend on the generated subset
    if getattr(camera, "source_frame_ids", None) is None or radar_frame_ids.numel() == 0:
        return
    first, _ = _source_window(camera)
    lag = int(radar_frame_ids[0]) - first
    if not 0 <= lag <= MAX_FRONT_RADAR_OPENING_LAG:
        raise ValueError(
            f"the front radar's first scan (source frame {int(radar_frame_ids[0])}) trails the window start {first} by {lag} "
            f"frames (training allows {MAX_FRONT_RADAR_OPENING_LAG}); move multiview.source_frame_start"
        )


def _surround_clips(sample: OmniSampleArgs, camera: Any, names: list[str]) -> list[Any] | None:
    """The corner radars a surround request generates (``names`` less the front), over the kept camera window."""
    surround = getattr(sample.radar, "surround", None) if sample.radar is not None else None
    corners = [name for name in names if name != FRONT_SENSOR_NAME]
    if surround is None or not corners:
        return None
    if sample.radar.rig_path is None:
        raise ValueError("radar.surround needs radar.rig_path (the clip's MADS rig: the corner mounts)")
    ids = camera.source_frame_ids
    if ids is None:
        raise ValueError("surround radar needs the camera window's source frame ids")
    return joint.load_surround_radar_clips(
        surround,
        front_control_path=str(sample.radar.control_path),
        sensors=corners,
        rig_path=sample.radar.rig_path,
        kept_camera_frame_ids=ids,
        camera_fps=camera.camera_fps,
    )


def _front_scan_seconds(sample: OmniSampleArgs, camera: Any) -> tuple[torch.Tensor | None, float | None]:
    """The front's measured scan times ``[T]`` and the source frame they are measured from, for a front + corner request;
    ``(None, None)`` keeps the front on the radar grid."""
    if not joint.measured_front_scan_times(sample):
        return None, None
    first, span = _source_window(camera)
    seconds = joint.load_front_scan_seconds(
        sample.radar.control_path, num_camera_frames=span, first_camera_frame_id=first
    )
    return seconds, float(first)


def _split_radar_latents(
    latents: list[torch.Tensor], names: list[str]
) -> tuple[torch.Tensor | None, list[torch.Tensor]]:
    """The front's generated latent (None when the request leaves the front out) and the corners', in packing order."""
    front = latents[names.index(FRONT_SENSOR_NAME)] if FRONT_SENSOR_NAME in names else None
    corners = [latent for name, latent in zip(names, latents, strict=True) if name != FRONT_SENSOR_NAME]
    return front, corners


def decoded_radar_a_hat(pipeline: Any, decoded: torch.Tensor, sensor: str | None = None) -> torch.Tensor | None:
    """The decoded per-scan ``A_hat`` ``[T]`` of the latest radar decode (frees the tokenizer's raw decode), in the
    sensor's own units: a corner's decoded ``A'`` is mapped back from the ARS 620 band, as the training callback does."""
    read = getattr(pipeline, "decoded_radar_ambiguity", None)
    a_hat = read(decoded) if callable(read) else None
    if a_hat is None:
        return None
    a_hat = a_hat.detach().float().reshape(-1).cpu()
    if sensor is not None:
        from cosmos_framework.data.tokenizer.radar import multi_radar

        family = multi_radar.SENSORS_BY_NAME[sensor].family
        if family != multi_radar.FAMILY_ARS620:
            a_hat = torch.from_numpy(multi_radar.true_ambiguity(a_hat.numpy(), family))
    return a_hat


def _kpi_latent(radar: Any, latent: torch.Tensor | None) -> torch.Tensor | None:
    """The generated radar latent on the host for the KPI dump, or None when ``radar.write_kpi_dump`` is off: the dump
    is the only consumer, so ordinary inference skips the GPU-to-CPU copy."""
    if latent is None or not getattr(radar, "write_kpi_dump", False):
        return None
    return latent.detach().cpu()


def _surround_outputs(
    pipeline: Any, clips: list[Any] | None, latents: list[torch.Tensor], *, radar: Any
) -> list[SurroundRadarOutput] | None:
    """Decode each corner's generated latent (``latents`` are the corners', in ``clips`` order); each corner keeps its
    latent on the host only when ``radar.write_kpi_dump`` is set."""
    if not clips:
        return None
    outputs = []
    for clip, latent in zip(clips, latents, strict=True):
        decoded = pipeline.decode_radar(latent).cpu()
        outputs.append(
            SurroundRadarOutput(
                name=clip.name,
                output_radar=decoded,
                control_radar=clip.map_grid.unsqueeze(0).float(),
                real_radar=clip.radar_grid.unsqueeze(0).float(),
                frame_ids=clip.frame_ids.cpu(),
                scan_seconds=clip.scan_seconds.cpu(),
                true_ambiguity=clip.true_ambiguity.cpu(),
                model_ambiguity=clip.model_ambiguity.cpu(),
                ego_velocity=clip.ego_velocity.cpu(),
                radar_latent=_kpi_latent(radar, latent),
                generated_a_hat=decoded_radar_a_hat(pipeline, decoded, clip.name),
            )
        )
    return outputs


def _trimmed_control_video(
    camera_control_item: torch.Tensor, *, sample_n_views: int, num_camera_frames: int, output_camera_frames: int
) -> torch.Tensor:  # [3,V*F_output,H,W] on the host
    control_video = camera_control_item[0]  # [3,V*F_padded,H,W]
    if control_video.is_cuda:
        host = resident_host_tensor(control_video.shape, control_video.dtype)
        control_video = host.copy_(control_video)
    else:
        control_video = control_video.cpu()
    control_video = control_video.unflatten(1, (sample_n_views, num_camera_frames))  # [3,V,F_padded,H,W]
    return control_video[:, :, :output_camera_frames].flatten(1, 2)  # [3,V*F_output,H,W]


def _rgb_decoder(pipeline: Any, output_camera_frames: int) -> Any:
    return lambda latent: pipeline.decode(latent).clamp(-1, 1)[:, :, :output_camera_frames]


def _camera_given(sample: OmniSampleArgs) -> bool:
    """RGB-to-sensor (``multiview.camera_given``): every camera is real input and only the range sensors are generated."""
    return bool(sample.multiview is not None and getattr(sample.multiview, "camera_given", False))


def _given_camera_video(
    data_batch: dict[str, object], *, sample_n_views: int, num_camera_frames: int, output_camera_frames: int
) -> torch.Tensor:  # [1,3,V*F_output,H,W] in [-1, 1] on the host
    """RGB-to-sensor's camera output: the real clips the request gave (the batch's camera target item), trimmed to the
    kept frames and put in the decoder's ``[-1, 1]`` range, so the saved cameras are the inputs rather than a decode of
    their re-encoded latents (which the sampler never changes: every camera token is clean)."""
    target = data_batch["video"][1]  # type: ignore[index]
    assert isinstance(target, torch.Tensor)  # [1,3,V*F_padded,H,W] uint8
    frames = _trimmed_control_video(
        target,
        sample_n_views=sample_n_views,
        num_camera_frames=num_camera_frames,
        output_camera_frames=output_camera_frames,
    )  # [3,V*F_output,H,W]
    return (frames.float() / 127.5 - 1.0).unsqueeze(0)


def _camera_output(
    outputs: dict[str, list[torch.Tensor]],
    given_video: torch.Tensor | None,
    pipeline: Any,
    *,
    mode_name: str,
    sample_n_views: int,
    output_camera_frames: int,
) -> torch.Tensor:  # [1,3,V*F_output,H,W] on the host
    """The radar modes' camera output: the given clips under RGB-to-sensor, else the per-view decode (:3822 / :4113)."""
    if given_video is not None:
        return given_video
    return decode_multiview_latent_per_view(
        _rgb_decoder(pipeline, output_camera_frames),
        _latent(outputs, "vision", mode_name=mode_name),
        sample_n_views,
        output_camera_frames,
        assemble_on_cpu=True,
    ).cpu()


# --- camera + LiDAR (transfer.py:3388-3575) ---------------------------------------------------------------------------------------


def generate_joint_cam_lidar_sample(
    sample: OmniSampleArgs, executor: Any, *, per_view_captions: bool, seed: int, device: Any = "cuda"
) -> JointCamLidarGenerationOutput:
    """Generate camera clips and a LiDAR rangemap from WSM + HD-map controls."""
    if not sample.is_joint_cam_lidar_transfer:
        raise ValueError("generate_joint_cam_lidar_sample requires wsm, lidar.control_path, and multiview")
    pipeline = _pipeline(executor)
    multiview, lidar = sample.multiview, sample.lidar
    assert multiview is not None and lidar is not None
    partitioner = getattr(pipeline, "replica_partitioner", None)
    camera_view_ids = joint.joint_camera_view_ids(sample, pipeline, mode_name="camera+LiDAR")
    camera = joint.prepare_joint_camera_side(
        sample, pipeline, per_view_captions=per_view_captions, mode_name="camera+LiDAR", partitioner=partitioner
    )
    sample = camera.sample

    lidar_fps = float(joint._read(getattr(pipeline, "config", None), "lidar_fps") or joint.JOINT_DEFAULT_LIDAR_FPS)
    sweep_cap = _lidar_sweeps(camera, lidar_fps=lidar_fps)
    lidar_control_path, lidar_control, lidar_frame_ids = joint.load_joint_lidar_control(
        pipeline, lidar, max_frames=sweep_cap, **_lidar_window_kwargs(camera)
    )
    _check_lidar_window(camera, lidar_frame_ids)
    # A source-clock request keeps every sweep inside its window; a legacy request the formula's count.
    num_lidar_sweeps = (
        sweep_cap
        if sweep_cap is not None
        else int(lidar_frame_ids.numel())
        if lidar_frame_ids is not None
        else joint_lidar_num_sweeps(camera.output_camera_frames, camera_fps=camera.camera_fps, lidar_fps=lidar_fps)
    )
    if lidar_frame_ids is not None and lidar_frame_ids.shape[0] != num_lidar_sweeps:
        raise ValueError(
            f"Joint LiDAR control needs {num_lidar_sweeps} sweeps but selected {lidar_frame_ids.shape[0]} source IDs"
        )
    lidar_condition = joint.load_joint_lidar_condition(
        pipeline, lidar, num_lidar_sweeps=num_lidar_sweeps, control_frame_ids=lidar_frame_ids
    )  # [3,T_prefix,H,W] or None
    # A prepared ``.pt`` clip records no source IDs; the sweep rate is fixed, so place them on the camera clock.
    batch_lidar_frame_ids = (
        joint_lidar_sweep_ids(num_lidar_sweeps, camera_fps=camera.camera_fps, lidar_fps=lidar_fps)
        if lidar_frame_ids is None
        else lidar_frame_ids
    )
    log.info(
        f"Loaded joint controls: {len(camera.camera_controls)} camera views "
        f"{[tuple(clip.shape) for clip in camera.camera_controls]} and "
        f"LiDAR {tuple(lidar_control.shape)} from {lidar_control_path}"
    )
    prompt, negative_prompt = joint.joint_prompt(
        sample, pipeline, camera, control_emphasis=joint.JOINT_CAM_LIDAR_CONTROL_EMPHASIS, device=device
    )
    log.info(f"[joint cam+lidar] final user prompt: {prompt}")

    data_batch = joint.build_joint_cam_lidar_batch(
        camera_control=camera.camera_controls,
        camera_conditions=camera.camera_conditions,
        camera_geometry=camera.camera_geometry,
        camera_view_ids=camera_view_ids,
        lidar_control=lidar_control,
        lidar_condition=lidar_condition,
        lidar_frame_ids=batch_lidar_frame_ids,
        num_camera_frames=camera.num_camera_frames,
        num_lidar_sweeps=num_lidar_sweeps,
        camera_height=camera.camera_height,
        camera_width=camera.camera_width,
        camera_fps=camera.camera_fps,
        prompt_key=pipeline.input_caption_key,
        prompt=prompt,
        negative_prompt=negative_prompt,
        condition_frame_indexes_vision=sample.condition_frame_indexes_vision,
        condition_view_indexes_vision=camera.condition_view_indexes_vision,
        control_weight=joint.wsm_control_weight(sample),
        device=device,
        optimize_raw_pixel_memory=multiview.optimize_raw_pixel_memory,
    )
    (plan,) = cast("list[SequencePlan]", data_batch["sequence_plan"])
    lidar_condition_frames = list(plan.condition_frame_indexes_lidar)
    # The batch holds its own padded copies now; drop the per-view clips through sampling and decode.
    sample_n_views = len(camera.camera_controls)
    num_camera_frames, output_camera_frames = camera.num_camera_frames, camera.output_camera_frames
    # RGB-to-sensor: the given cameras, taken from the batch before sampling (optimize_raw_pixel_memory releases them
    # after the VAE encode).
    given_video = (
        _given_camera_video(
            data_batch,
            sample_n_views=sample_n_views,
            num_camera_frames=num_camera_frames,
            output_camera_frames=output_camera_frames,
        )
        if _camera_given(sample)
        else None
    )
    camera_height, camera_width, camera_fps = camera.camera_height, camera.camera_width, camera.camera_fps
    del camera

    outputs = _generate(executor, sample, data_batch, seed=seed, negative_prompt=negative_prompt)
    lidar_latent = _latent(outputs, "lidar", mode_name="camera+LiDAR")
    camera_given = _camera_given(sample)
    if camera_given:
        # RGB-to-sensor: the cameras are the given clips; only the LiDAR is decoded (on every rank, no replica split).
        assert given_video is not None
        output_video = given_video
        output_lidar = pipeline.decode_lidar(lidar_latent).cpu()
        local_decoded: dict[int, torch.Tensor] = {}
    else:
        vision_latent = _latent(outputs, "vision", mode_name="camera+LiDAR")
        output_video, output_lidar, local_decoded = _decode_joint_outputs(
            _rgb_decoder(pipeline, output_camera_frames),
            pipeline.decode_lidar,
            vision_latent,
            lidar_latent,
            sample_n_views=sample_n_views,
            output_camera_frames=output_camera_frames,
            partitioner=partitioner,
        )

    camera_control_item = data_batch["video"][0]  # type: ignore[index]
    assert isinstance(camera_control_item, torch.Tensor)
    control_lidar = lidar_control.unsqueeze(0).cpu()  # [1,C,T_lidar,H,W]
    replica_share: JointReplicaShare | None = None
    if partitioner is not None and not camera_given:
        replica_share = JointReplicaShare(
            local_decoded=local_decoded,
            camera_control_item=camera_control_item,
            num_padded_frames_per_view=num_camera_frames,
        )
    # Every rank keeps the trimmed control video (legacy read it off the batch on the saving ranks; the route's writer
    # saves every camera from the output rank's collected views, O2).
    control_video = _trimmed_control_video(
        camera_control_item,
        sample_n_views=sample_n_views,
        num_camera_frames=num_camera_frames,
        output_camera_frames=output_camera_frames,
    )
    return JointCamLidarGenerationOutput(
        prompt=prompt,
        output_video=output_video,
        output_lidar=output_lidar,
        control_video=control_video,
        control_lidar=control_lidar,
        fps=camera_fps,
        lidar_fps=lidar_fps,
        original_hw=(camera_height, camera_width),
        sample_n_views=sample_n_views,
        num_video_frames_per_view=output_camera_frames,
        lidar_frame_ids=lidar_frame_ids,
        replica_share=replica_share,
        lidar_condition_frames=lidar_condition_frames,
    )


# --- camera + radar (transfer.py:3717-3870) -----------------------------------------------------------------------------------------


def generate_joint_cam_radar_sample(
    sample: OmniSampleArgs,
    executor: Any,
    *,
    per_view_captions: bool,
    seed: int,
    device: Any = "cuda",
    check_prompt: Callable[[str | list[str]], None] | None = None,
    sync_preparation: Callable[[], Any] = contextlib.nullcontext,
) -> JointCamRadarGenerationOutput:
    """Generate camera clips and radar BEV scans from WSM + HD-map controls."""
    if not sample.is_joint_cam_radar_transfer:
        raise ValueError("generate_joint_cam_radar_sample requires wsm, radar.control_path, and multiview")
    pipeline = _pipeline(executor)
    multiview, radar = sample.multiview, sample.radar
    assert multiview is not None and radar is not None
    partitioner = getattr(pipeline, "replica_partitioner", None)
    with sync_preparation():
        camera = joint.prepare_joint_camera_side(
            sample,
            pipeline,
            per_view_captions=per_view_captions,
            mode_name="camera+radar",
            partitioner=partitioner,
            sync_before_media=sync_preparation,
        )
        sample = camera.sample

        radar_fps = float(joint._read(getattr(pipeline, "config", None), "radar_fps") or joint.JOINT_DEFAULT_RADAR_FPS)
        # The radar window follows the frames the caller keeps, not the VAE-padded count: padded frames are not generated
        # output, so scans falling in them belong to no camera frame.
        radar_control_path, radar_control, radar_frame_ids, doppler_ambiguity = joint.load_joint_radar_control(
            pipeline, radar, **_radar_window_kwargs(camera)
        )
        log.info(
            f"Loaded joint controls: {len(camera.camera_controls)} camera views "
            f"{[tuple(clip.shape) for clip in camera.camera_controls]} and "
            f"radar {tuple(radar_control.shape)} from {radar_control_path}"
        )
        prompt, negative_prompt = joint.joint_prompt(
            sample, pipeline, camera, control_emphasis=joint.JOINT_CAM_RADAR_CONTROL_EMPHASIS, device=device
        )
        radar_names = joint.generated_radar_sensors(radar)
        if not joint.measured_front_scan_times(sample):  # measured times place the scans: no one-frame lag limit
            _check_front_radar_window(camera, radar_frame_ids, radar_names)
        surround_clips = _surround_clips(sample, camera, radar_names)
        front_scan_seconds, first_camera_frame_id = _front_scan_seconds(sample, camera)

        data_batch = joint.build_joint_cam_radar_batch(
            camera_control=camera.camera_controls,
            camera_conditions=camera.camera_conditions,
            camera_geometry=camera.camera_geometry,
            camera_view_ids=joint.joint_camera_view_ids(sample, pipeline, mode_name="camera+radar"),
            radar_control=radar_control,
            radar_frame_ids=radar_frame_ids,
            radar_doppler_ambiguity=doppler_ambiguity,
            radar_attends_captions=radar.attends_captions,
            surround_clips=surround_clips,
            radar_sensors=radar_names if surround_clips else None,
            front_scan_seconds=front_scan_seconds,
            first_camera_frame_id=first_camera_frame_id,
            num_camera_frames=camera.num_camera_frames,
            camera_height=camera.camera_height,
            camera_width=camera.camera_width,
            camera_fps=camera.camera_fps,
            prompt_key=pipeline.input_caption_key,
            prompt=prompt,
            negative_prompt=negative_prompt,
            condition_frame_indexes_vision=sample.condition_frame_indexes_vision,
            condition_view_indexes_vision=camera.condition_view_indexes_vision,
            control_weight=joint.wsm_control_weight(sample),
            device=device,
            optimize_raw_pixel_memory=multiview.optimize_raw_pixel_memory,
        )
        sample_n_views = len(camera.camera_controls)
        num_camera_frames, output_camera_frames = camera.num_camera_frames, camera.output_camera_frames
        # RGB-to-sensor: the given cameras, taken from the batch before sampling (optimize_raw_pixel_memory releases them
        # after the VAE encode).
        given_video = (
            _given_camera_video(
                data_batch,
                sample_n_views=sample_n_views,
                num_camera_frames=num_camera_frames,
                output_camera_frames=output_camera_frames,
            )
            if _camera_given(sample)
            else None
        )
        camera_height, camera_width, camera_fps = camera.camera_height, camera.camera_width, camera.camera_fps
        del camera

    if check_prompt is not None:
        check_prompt(prompt)
    log.info(f"[joint cam+radar] final user prompt: {prompt}")

    outputs = _generate(executor, sample, data_batch, seed=seed, negative_prompt=negative_prompt)
    radar_latents = _radar_latents(
        outputs, mode_name="camera+radar", num_sensors=len(radar_names) if surround_clips else 1
    )
    radar_latent, corner_latents = _split_radar_latents(
        radar_latents, radar_names if surround_clips else [FRONT_SENSOR_NAME]
    )
    output_video = _camera_output(
        outputs,
        given_video,
        pipeline,
        mode_name="camera+radar",
        sample_n_views=sample_n_views,
        output_camera_frames=output_camera_frames,
    )
    # A request that leaves the front out (a three-corner subset) generates no front scans.
    output_radar = None if radar_latent is None else pipeline.decode_radar(radar_latent).cpu()
    generated_a_hat = None if output_radar is None else decoded_radar_a_hat(pipeline, output_radar)

    camera_control_item = data_batch["video"][0]  # type: ignore[index]
    assert isinstance(camera_control_item, torch.Tensor)
    control_video = _trimmed_control_video(
        camera_control_item,
        sample_n_views=sample_n_views,
        num_camera_frames=num_camera_frames,
        output_camera_frames=output_camera_frames,
    )
    return JointCamRadarGenerationOutput(
        prompt=prompt,
        output_video=output_video,
        output_radar=output_radar,
        control_video=control_video,
        control_radar=radar_control.unsqueeze(0).cpu(),
        fps=camera_fps,
        radar_fps=radar_fps,
        original_hw=(camera_height, camera_width),
        sample_n_views=sample_n_views,
        num_video_frames_per_view=output_camera_frames,
        radar_frame_ids=radar_frame_ids.cpu(),
        doppler_ambiguity=None if doppler_ambiguity is None else doppler_ambiguity.cpu(),
        radar_latent=_kpi_latent(radar, radar_latent),
        surround=_surround_outputs(pipeline, surround_clips, corner_latents, radar=radar),
        radar_scan_seconds=None if front_scan_seconds is None else front_scan_seconds.cpu(),
        generated_a_hat=generated_a_hat,
    )


# --- camera + LiDAR + radar (transfer.py:3976-4158) ---------------------------------------------------------------------------------


def generate_joint_cam_lidar_radar_sample(
    sample: OmniSampleArgs,
    executor: Any,
    *,
    per_view_captions: bool,
    seed: int,
    device: Any = "cuda",
    check_prompt: Callable[[str | list[str]], None] | None = None,
    sync_preparation: Callable[[], Any] = contextlib.nullcontext,
) -> JointCamLidarRadarGenerationOutput:
    """Generate camera clips, a LiDAR rangemap, and radar BEV scans from one sequence."""
    if not sample.is_joint_cam_lidar_radar_transfer:
        raise ValueError(
            "generate_joint_cam_lidar_radar_sample requires wsm, lidar.control_path, radar.control_path, and multiview"
        )
    pipeline = _pipeline(executor)
    multiview, lidar, radar = sample.multiview, sample.lidar, sample.radar
    assert multiview is not None and lidar is not None and radar is not None
    partitioner = getattr(pipeline, "replica_partitioner", None)
    with sync_preparation():
        camera = joint.prepare_joint_camera_side(
            sample,
            pipeline,
            per_view_captions=per_view_captions,
            mode_name="camera+LiDAR+radar",
            partitioner=partitioner,
            sync_before_media=sync_preparation,
        )
        sample = camera.sample

        lidar_fps = float(joint._read(getattr(pipeline, "config", None), "lidar_fps") or joint.JOINT_DEFAULT_LIDAR_FPS)
        sweep_cap = _lidar_sweeps(camera, lidar_fps=lidar_fps)
        lidar_control_path, lidar_control, lidar_frame_ids = joint.load_joint_lidar_control(
            pipeline, lidar, max_frames=sweep_cap, **_lidar_window_kwargs(camera)
        )
        _check_lidar_window(camera, lidar_frame_ids)
        # A source-clock request keeps every sweep inside its window; a legacy request the formula's count.
        num_lidar_sweeps = (
            sweep_cap
            if sweep_cap is not None
            else int(lidar_frame_ids.numel())
            if lidar_frame_ids is not None
            else joint_lidar_num_sweeps(camera.output_camera_frames, camera_fps=camera.camera_fps, lidar_fps=lidar_fps)
        )
        if lidar_frame_ids is not None and lidar_frame_ids.shape[0] != num_lidar_sweeps:
            raise ValueError(
                f"Joint LiDAR control needs {num_lidar_sweeps} sweeps but selected {lidar_frame_ids.shape[0]} source IDs"
            )
        lidar_condition = joint.load_joint_lidar_condition(
            pipeline, lidar, num_lidar_sweeps=num_lidar_sweeps, control_frame_ids=lidar_frame_ids
        )  # [3,T_prefix,H,W] or None
        if sample.num_lidar_condition_frames:
            from cosmos_framework.inference.preprocessing import lidar_prefix

            if num_lidar_sweeps <= 1:
                raise ValueError("LiDAR prefix conditioning must leave at least one sweep to generate.")
            assert sample.lidar_condition_path is not None
            lidar_condition = lidar_prefix.prepared_lidar_condition(
                sample.lidar_condition_path, range_projection=joint.joint_lidar_range_projection(pipeline)
            )
            if lidar_condition.shape != lidar_control[:, :1].shape or not torch.isfinite(lidar_condition).all():
                raise ValueError(
                    "LiDAR prefix must be a finite sweep with the same channels and spatial shape as control."
                )
        batch_lidar_frame_ids = (
            joint_lidar_sweep_ids(num_lidar_sweeps, camera_fps=camera.camera_fps, lidar_fps=lidar_fps)
            if lidar_frame_ids is None
            else lidar_frame_ids
        )
        radar_fps = float(joint._read(getattr(pipeline, "config", None), "radar_fps") or joint.JOINT_DEFAULT_RADAR_FPS)
        radar_control_path, radar_control, radar_frame_ids, doppler_ambiguity = joint.load_joint_radar_control(
            pipeline, radar, **_radar_window_kwargs(camera)
        )
        log.info(
            f"Loaded joint controls: {len(camera.camera_controls)} camera views "
            f"{[tuple(clip.shape) for clip in camera.camera_controls]}, "
            f"LiDAR {tuple(lidar_control.shape)} from {lidar_control_path}, and "
            f"radar {tuple(radar_control.shape)} from {radar_control_path}"
        )
        prompt, negative_prompt = joint.joint_prompt(
            sample, pipeline, camera, control_emphasis=joint.JOINT_CAM_LIDAR_RADAR_CONTROL_EMPHASIS, device=device
        )
        if getattr(camera, "source_frame_ids", None) is not None:
            # Only the source clock pairs sweep and scan ids by frame; legacy requests keep reading each archive from its start.
            joint.check_joint_clip_identity(lidar.control_path, radar)
        radar_names = joint.generated_radar_sensors(radar)
        if not joint.measured_front_scan_times(sample):  # measured times place the scans: no one-frame lag limit
            _check_front_radar_window(camera, radar_frame_ids, radar_names)
        surround_clips = _surround_clips(sample, camera, radar_names)
        front_scan_seconds, first_camera_frame_id = _front_scan_seconds(sample, camera)

        data_batch = joint.build_joint_cam_lidar_radar_batch(
            camera_control=camera.camera_controls,
            camera_conditions=camera.camera_conditions,
            camera_geometry=camera.camera_geometry,
            camera_view_ids=joint.joint_camera_view_ids(sample, pipeline, mode_name="camera+LiDAR+radar"),
            lidar_control=lidar_control,
            lidar_condition=lidar_condition,
            lidar_frame_ids=batch_lidar_frame_ids,
            radar_control=radar_control,
            radar_frame_ids=radar_frame_ids,
            radar_doppler_ambiguity=doppler_ambiguity,
            radar_attends_captions=radar.attends_captions,
            surround_clips=surround_clips,
            radar_sensors=radar_names if surround_clips else None,
            front_scan_seconds=front_scan_seconds,
            first_camera_frame_id=first_camera_frame_id,
            num_camera_frames=camera.num_camera_frames,
            num_lidar_sweeps=num_lidar_sweeps,
            camera_height=camera.camera_height,
            camera_width=camera.camera_width,
            camera_fps=camera.camera_fps,
            prompt_key=pipeline.input_caption_key,
            prompt=prompt,
            negative_prompt=negative_prompt,
            condition_frame_indexes_vision=sample.condition_frame_indexes_vision,
            condition_view_indexes_vision=camera.condition_view_indexes_vision,
            control_weight=joint.wsm_control_weight(sample),
            device=device,
            optimize_raw_pixel_memory=multiview.optimize_raw_pixel_memory,
        )
        sample_n_views = len(camera.camera_controls)
        num_camera_frames, output_camera_frames = camera.num_camera_frames, camera.output_camera_frames
        # RGB-to-sensor: the given cameras, taken from the batch before sampling (optimize_raw_pixel_memory releases them
        # after the VAE encode).
        given_video = (
            _given_camera_video(
                data_batch,
                sample_n_views=sample_n_views,
                num_camera_frames=num_camera_frames,
                output_camera_frames=output_camera_frames,
            )
            if _camera_given(sample)
            else None
        )
        camera_height, camera_width, camera_fps = camera.camera_height, camera.camera_width, camera.camera_fps
        del camera

    if check_prompt is not None:
        check_prompt(prompt)
    log.info(f"[joint cam+lidar+radar] final user prompt: {prompt}")

    (plan,) = cast("list[SequencePlan]", data_batch["sequence_plan"])
    lidar_condition_frames = list(plan.condition_frame_indexes_lidar)
    outputs = _generate(executor, sample, data_batch, seed=seed, negative_prompt=negative_prompt)
    lidar_latent = _latent(outputs, "lidar", mode_name="camera+LiDAR+radar")
    radar_latents = _radar_latents(
        outputs, mode_name="camera+LiDAR+radar", num_sensors=len(radar_names) if surround_clips else 1
    )
    radar_latent, corner_latents = _split_radar_latents(
        radar_latents, radar_names if surround_clips else [FRONT_SENSOR_NAME]
    )
    output_video = _camera_output(
        outputs,
        given_video,
        pipeline,
        mode_name="camera+LiDAR+radar",
        sample_n_views=sample_n_views,
        output_camera_frames=output_camera_frames,
    )
    output_lidar = pipeline.decode_lidar(lidar_latent).cpu()
    # A request that leaves the front out (a three-corner subset) generates no front scans.
    output_radar = None if radar_latent is None else pipeline.decode_radar(radar_latent).cpu()
    generated_a_hat = None if output_radar is None else decoded_radar_a_hat(pipeline, output_radar)

    camera_control_item = data_batch["video"][0]  # type: ignore[index]
    assert isinstance(camera_control_item, torch.Tensor)
    control_video = _trimmed_control_video(
        camera_control_item,
        sample_n_views=sample_n_views,
        num_camera_frames=num_camera_frames,
        output_camera_frames=output_camera_frames,
    )
    return JointCamLidarRadarGenerationOutput(
        prompt=prompt,
        output_video=output_video,
        output_lidar=output_lidar,
        output_radar=output_radar,
        control_video=control_video,
        control_lidar=lidar_control.unsqueeze(0).cpu(),
        control_radar=radar_control.unsqueeze(0).cpu(),
        fps=camera_fps,
        lidar_fps=lidar_fps,
        radar_fps=radar_fps,
        original_hw=(camera_height, camera_width),
        sample_n_views=sample_n_views,
        num_video_frames_per_view=output_camera_frames,
        lidar_frame_ids=lidar_frame_ids,
        lidar_condition_frames=lidar_condition_frames,
        radar_frame_ids=radar_frame_ids.cpu(),
        doppler_ambiguity=None if doppler_ambiguity is None else doppler_ambiguity.cpu(),
        radar_latent=_kpi_latent(radar, radar_latent),
        surround=_surround_outputs(pipeline, surround_clips, corner_latents, radar=radar),
        radar_scan_seconds=None if front_scan_seconds is None else front_scan_seconds.cpu(),
        generated_a_hat=generated_a_hat,
    )


def generate_joint_sensor_sample(
    sample: OmniSampleArgs,
    executor: Any,
    *,
    per_view_captions: bool,
    seed: int,
    device: Any = "cuda",
    check_prompt: Callable[[str | list[str]], None] | None = None,
    sync_preparation: Callable[[], Any] = contextlib.nullcontext,
) -> JointSensorOutput:
    """Legacy's dispatch order (``inference.py:3999-4024``): tri-sensor, then camera+LiDAR, then camera+radar."""
    if sample.is_joint_cam_lidar_radar_transfer:
        return generate_joint_cam_lidar_radar_sample(
            sample,
            executor,
            per_view_captions=per_view_captions,
            seed=seed,
            device=device,
            check_prompt=check_prompt,
            sync_preparation=sync_preparation,
        )
    if sample.is_joint_cam_lidar_transfer:
        return generate_joint_cam_lidar_sample(
            sample, executor, per_view_captions=per_view_captions, seed=seed, device=device
        )
    if sample.is_joint_cam_radar_transfer:
        return generate_joint_cam_radar_sample(
            sample,
            executor,
            per_view_captions=per_view_captions,
            seed=seed,
            device=device,
            check_prompt=check_prompt,
            sync_preparation=sync_preparation,
        )
    raise ValueError("generate_joint_sensor_sample requires a joint camera + range-sensor transfer request")
