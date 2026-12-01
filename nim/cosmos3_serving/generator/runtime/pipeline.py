# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""The ``Cosmos3`` Triton model: text guardrails, diffusion, video guardrails, encoding."""

import contextlib
import copy
import json
import logging
import os
import shutil
import threading
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytriton.decorators import sample
from pytriton.model_config import ModelConfig, Tensor

from ...configs.generator import GeneratorConfig
from ..media import encode_video_frames, write_media_file
from ..multiview import (
    build_multiview_json,
    is_multiview_video_args,
    null_multiview_output,
    resolve_multiview_layout,
    staged_lidar_path,
    staged_paths_in_json,
    unlink_staged_files,
)
from .component import TritonModel
from .diffusion import Cosmos3OmniDiffusion, build_omni
from .guardrails import TextGuard, VideoGuard
from .warmup import build_warmup_models

logger = logging.getLogger(__name__)

_DIFFUSION_TIMEOUT_S = 3600 * 30
# Covers the shared and per-view captions of an eleven-camera request.
_MULTIVIEW_QWEN3GUARD_MAX_NUM_SEQS = 16


class Cosmos3(TritonModel):
    """Runs each request through the guardrails and one of the diffusion replicas.

    Triton serves several shallow copies of this pipeline (see ``bind``); they
    share the diffusion replicas and guardrail models.
    """

    def __init__(self, config: GeneratorConfig) -> None:
        self.config = config
        self.replica_idx = 0
        self._warmed_up = False
        self.diffusion_replicas: list[Cosmos3OmniDiffusion] = []
        self.text_guard: TextGuard | None = None
        self.video_guard: VideoGuard | None = None
        try:
            self._start(_visible_gpus(config))
        except BaseException:
            self.finalize()
            raise

    def _start(self, gpus: list[int]) -> None:
        config = self.config
        parallelism = config.parallelism
        gpus_per_replica = parallelism.cfg_size * parallelism.tp_size * parallelism.ulysses_size
        needed = parallelism.dp_replicas * gpus_per_replica
        if needed > len(gpus):
            raise RuntimeError(
                f"Need {needed} GPUs (dp_replicas={parallelism.dp_replicas} x cfg_size={parallelism.cfg_size} x "
                f"tp_size={parallelism.tp_size} x ulysses_size={parallelism.ulysses_size}) but only "
                f"{len(gpus)} visible: {gpus}."
            )
        try:
            for replica_idx in range(parallelism.dp_replicas):
                # Omni workers inherit the replica's devices from the environment.
                replica_gpus = gpus[replica_idx * gpus_per_replica : (replica_idx + 1) * gpus_per_replica]
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, replica_gpus))
                omni = build_omni(config, replica_idx)
                try:
                    replica = Cosmos3OmniDiffusion(
                        omni,
                        replica_idx,
                        max_sequence_length=config.acceleration.max_sequence_length,
                        transfer_attention_layout=config.acceleration.transfer_attention_layout,
                    )
                except BaseException:
                    omni.shutdown()
                    raise
                self.diffusion_replicas.append(replica)
        finally:
            if config.runtime.visible_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = config.runtime.visible_devices

        if config.guardrails.enable_text:
            self.text_guard = TextGuard(
                Path(config.guardrails.path),
                config.guardrails,
                offload=config.memory.text_guard_offload,
                max_num_seqs=_MULTIVIEW_QWEN3GUARD_MAX_NUM_SEQS if config.core.model_variant == "multiview" else 1,
            )
        if config.guardrails.enable_video:
            # In this process, the visible GPUs are numbered from zero.
            self.video_guard = VideoGuard(
                Path(config.guardrails.path),
                list(range(len(gpus))),
                backend=config.guardrails.video_backend,
                trt_engine_cache=config.guardrails.trt_engine_cache,
                enable_siglip=config.guardrails.enable_siglip,
                throughput=config.core.performance_profile == "throughput",
                offload=config.memory.video_guard_offload,
            )
        logger.info("Cosmos3 ready with %d diffusion replica(s).", len(self.diffusion_replicas))

    def bind(self, triton) -> None:
        """Serve the guard model, the diffusion replicas, and two pipeline copies per replica."""
        warmup = self.config.runtime.enable_warmup
        if self.text_guard is not None:
            self.text_guard.bind(triton, enable_warmup=warmup)
        Cosmos3OmniDiffusion.bind_instances(triton, self.diffusion_replicas)
        replicas = [self] + [copy.copy(self) for _ in range(2 * self.config.parallelism.dp_replicas - 1)]
        for replica_idx, replica in enumerate(replicas):
            replica.replica_idx = replica_idx
            replica._warmed_up = False
        self.bind_instances(
            triton,
            replicas,
            inputs=[Tensor(name="request_json", dtype=np.bytes_, shape=(1,))],
            outputs=[
                Tensor(name=name, dtype=np.bytes_, shape=(1,))
                for name in ("media", "action_json", "policy_json", "multiview_json")
            ],
            config=ModelConfig(batching=False, model_warmup=build_warmup_models(warmup, self.config)),
        )

    def finalize(self) -> None:
        for replica in self.diffusion_replicas:
            try:
                replica.omni.shutdown()
            except Exception as exc:
                logger.warning("Error shutting down replica %d: %s", replica.replica_idx, exc)

    @sample
    def __call__(self, request_json):
        is_warmup = self.config.runtime.enable_warmup and not self._warmed_up
        if is_warmup:
            logger.info("Warming pipeline replica %d.", self.replica_idx)
        result = self.run(request_json, is_warmup=is_warmup)
        self._warmed_up = True
        if is_warmup:
            logger.info("Pipeline replica %d is ready.", self.replica_idx)
        return result

    def run(self, request_json: np.ndarray, *, is_warmup: bool = False) -> dict[str, np.ndarray]:
        request_dir = ""
        try:
            data = json.loads(request_json.item())
            # Every warmup request is flagged, not only a replica's first call.
            is_warmup = is_warmup or bool(data.get("warmup"))
            tag = "Warmup" if is_warmup else "Request"
            request_dir = data["request_dir"]
            logger.info(
                "%s[pipeline_replica=%d]: mode=%s, frames=%d.",
                tag, self.replica_idx, data["model_mode"], data["num_frames"],
            )
            monitored = self.config.runtime.enable_vram_monitoring
            with _peak_vram_logged(tag, self.replica_idx) if monitored else contextlib.nullcontext():
                return self._run(data, tag, is_warmup)
        finally:
            if request_dir:
                shutil.rmtree(request_dir, ignore_errors=True)

    def _run(self, data: dict, tag: str, is_warmup: bool) -> dict[str, np.ndarray]:
        phases = dict.fromkeys(("text_safety", "generate", "normalize", "visual_safety", "encode"), 0.0)
        if self.video_guard is not None:
            self.video_guard.await_sleep()

        video_args = data["video_args"]
        is_multiview = is_multiview_video_args(video_args)
        with _timed(phases, "text_safety"):
            guardrail = None
            if self.text_guard is not None:
                # Negative prompts only steer generation and are not screened.
                texts = [data["prompt"]]
                if is_multiview:
                    texts += [view["prompt"] for view in video_args["multiview"]["views"]]
                guardrail = self.text_guard.check(texts)
        if guardrail is not None:
            self.text_guard.await_sleep()
            return _outputs(guardrail=guardrail)

        try:
            with _timed(phases, "generate"):
                frames, action, metadata = self.generate_diffusion(data)
        finally:
            # Finish the guard's sleep even when generation fails, or the next request cannot start one.
            if self.text_guard is not None:
                self.text_guard.await_sleep()

        # Staged LiDAR and camera files stay ours until the response is returned.
        staged_files = [staged_lidar_path(metadata)]
        try:
            return self._finish(data, tag, is_warmup, phases, frames, action, metadata, staged_files)
        finally:
            unlink_staged_files(staged_files)

    def _finish(
        self,
        data: dict,
        tag: str,
        is_warmup: bool,
        phases: dict[str, float],
        frames: np.ndarray | None,
        action: dict | None,
        metadata: dict,
        staged_files: list[str],
    ) -> dict[str, np.ndarray]:
        timing = metadata["timing"]
        if frames is None:
            if action is None:
                raise RuntimeError("Generator returned neither visual frames nor a predicted action.")
            logger.info("%s[pipeline_replica=%d]: action-only shape=%s", tag, self.replica_idx, action.get("shape"))
            if self.config.server.enable_perf_log:
                _log_phases(tag, self.replica_idx, phases, timing, "none")
            return _outputs(action=action)

        with _timed(phases, "normalize"):
            frames = _normalize_video_frames(frames)
        expected_frames = data["num_frames"]
        is_multiview = is_multiview_video_args(data["video_args"])
        if is_multiview:
            # Camera-major: every camera carries the public frame count.
            layout = resolve_multiview_layout(
                video_extra_args=data["video_args"],
                diffusion_metadata=metadata,
                fallback_frames_per_view=data["num_frames"],
                fallback_fps=data["fps"],
            )
            expected_frames = layout.total_frames
        if frames.shape[0] != expected_frames:
            raise RuntimeError(
                "Generator output frame count does not match the request: "
                f"requested {expected_frames}, got {frames.shape[0]}."
            )

        with _timed(phases, "visual_safety"):
            if self.video_guard is None:
                guardrail = None
            else:
                start = time.monotonic()
                frames, guardrail = self.video_guard.check(frames)
                logger.info(
                    "%s[pipeline_replica=%d]: video guardrails on %d frames in %.2fs, blocked=%s.",
                    tag, self.replica_idx, frames.shape[0], time.monotonic() - start, guardrail,
                )
        if guardrail is not None:
            return _outputs(guardrail=guardrail)

        # Guardrails ran once over all cameras; split per camera only now.
        multiview_output = null_multiview_output()
        media = b""
        is_image = data["model_mode"] == "text2image"
        with _timed(phases, "encode"):
            if is_multiview:
                multiview_output = build_multiview_json(
                    frames, layout=layout, diffusion_metadata=metadata, crf=self.config.runtime.video_crf
                )
                staged_files[:] = staged_paths_in_json(multiview_output)
            elif is_image:
                media = _encode_image(frames)
            else:
                media = encode_video_frames(
                    (np.ascontiguousarray(frame) for frame in frames),
                    width=frames.shape[2],
                    height=frames.shape[1],
                    fps=data["fps"],
                    crf=self.config.runtime.video_crf,
                    timeout=120,
                    max_encoded_bytes=frames.nbytes,
                )
        encode_label = "multiview-mp4" if is_multiview else "jpeg" if is_image else "mp4"
        if self.config.server.enable_perf_log:
            _log_phases(tag, self.replica_idx, phases, timing, encode_label)
        logger.info(
            f"Output[pipeline_replica={self.replica_idx}]: {len(media)} bytes, "
            f"{frames.shape[2]}x{frames.shape[1]} (WxH), {frames.shape[0]} frames, format={encode_label}"
        )
        # Warmup output is discarded, so do not stage it for the API.
        if is_warmup:
            return _outputs(action=action)
        outputs = _outputs(
            media=write_media_file(media).encode() if media else b"", action=action, multiview=multiview_output
        )
        staged_files.clear()  # The HTTP process owns the staged files now.
        return outputs

    def generate_diffusion(self, data: dict) -> tuple[np.ndarray | None, dict | None, dict]:
        """Run diffusion on any replica through Triton; frames come back through a file."""
        result = Cosmos3OmniDiffusion.infer_sample(
            request_json=np.array([json.dumps(data, allow_nan=False, separators=(",", ":")).encode()], dtype=np.bytes_),
            timeout_s=_DIFFUSION_TIMEOUT_S,
        )
        action = json.loads(result["action_json"].item())
        metadata = json.loads(result["metadata_json"].item())
        frames_path = result["output_frames_path"].item().decode("utf-8")
        if not frames_path:
            return None, action, metadata
        try:
            # Multiview output is several GB: map it copy-on-write instead of
            # copying it into the heap.
            mmap_mode = "c" if is_multiview_video_args(data["video_args"]) else None
            return np.load(frames_path, mmap_mode=mmap_mode, allow_pickle=False), action, metadata
        except BaseException:
            unlink_staged_files([staged_lidar_path(metadata)])
            raise
        finally:
            Path(frames_path).unlink(missing_ok=True)


def _visible_gpus(config: GeneratorConfig) -> list[int]:
    if config.runtime.visible_devices:
        return [int(index) for index in config.runtime.visible_devices.split(",") if index.strip()]
    return list(range(torch.cuda.device_count()))


def _outputs(
    *,
    media: bytes = b"",
    action: dict | None = None,
    guardrail: str | None = None,
    multiview: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    policy = None if guardrail is None else {"decision": "blocked", "guardrail": guardrail}
    return {
        "media": np.array([media], dtype=np.bytes_),
        "action_json": np.array([json.dumps(action, allow_nan=False).encode("utf-8")], dtype=np.bytes_),
        "policy_json": np.array([json.dumps(policy, separators=(",", ":")).encode("utf-8")], dtype=np.bytes_),
        "multiview_json": null_multiview_output() if multiview is None else multiview,
    }


def _normalize_video_frames(frames: np.ndarray) -> np.ndarray:
    """Convert frames to contiguous uint8 RGB in (T, H, W, 3) layout."""
    arr = np.asarray(frames)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D video array, got shape={arr.shape}")
    if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 3, 0))
    arr = arr[..., :3] if arr.shape[-1] == 4 else arr
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB channels in last dim, got shape={arr.shape}")
    if arr.dtype == np.uint8:
        pass  # Already display-ready; avoid a full-video copy.
    elif np.issubdtype(arr.dtype, np.floating):
        # Model outputs are in [-1, 1] or [0, 1].
        if arr.min() < 0.0 or arr.max() > 1.0:
            arr = np.clip(arr, -1.0, 1.0) * 0.5 + 0.5
        else:
            arr = np.clip(arr, 0.0, 1.0)
        arr = np.round(arr * 255.0).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.integer):
        arr = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
    else:
        raise ValueError(f"Unsupported frame dtype: {arr.dtype}")
    return np.ascontiguousarray(arr)


def _encode_image(frames: np.ndarray) -> bytes:
    output = BytesIO()
    Image.fromarray(np.ascontiguousarray(frames[0])).save(output, format="JPEG", quality=95)
    return output.getvalue()


@contextlib.contextmanager
def _timed(phases: dict[str, float], phase: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        phases[phase] = time.perf_counter() - start


def _log_phases(tag: str, replica_idx: int, phases: dict[str, float], diffusion: dict, encode_label: str) -> None:
    """One ``phases:`` line per request with the performance log enabled.

    ``generate`` is the round trip to diffusion; ``handoff`` is the part of it
    spent outside the diffusion replica (Triton queueing and frame transfer).
    """
    logger.info(
        f"{tag}[pipeline_replica={replica_idx}] phases: "
        f"text-safety={phases['text_safety']:.2f}s "
        f"generate={phases['generate']:.2f}s "
        f"[diffusion_replica={diffusion['diffusion_replica']} "
        f"handoff={phases['generate'] - diffusion['total']:.2f}s "
        f"video-decode={diffusion['video_decode']:.2f}s "
        f"omni={diffusion['omni']:.2f}s steps={diffusion['steps']}] "
        f"normalize={phases['normalize']:.2f}s "
        f"visual-safety={phases['visual_safety']:.2f}s "
        f"{encode_label}-encode={phases['encode']:.2f}s "
        f"total={sum(phases.values()):.2f}s"
    )


@contextlib.contextmanager
def _peak_vram_logged(tag: str, replica_idx: int):
    """Log each GPU's baseline and peak device-wide memory use, polled every 50 ms, over the block."""
    devices = range(torch.cuda.device_count())

    def used(device: int) -> int:
        free, total = torch.cuda.mem_get_info(device)
        return int(total - free)

    baselines = [used(device) for device in devices]
    peaks = list(baselines)
    stop = threading.Event()

    def poll():
        while True:
            for device in devices:
                peaks[device] = max(peaks[device], used(device))
            if stop.wait(0.05):
                return

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2.0)
        for device, (baseline, peak) in enumerate(zip(baselines, peaks)):
            logger.info(
                "%s[replica=%d] peak-vram-probe | dev%d: baseline=%.1f peak=%.1f delta=%.1f MiB",
                tag, replica_idx, device, baseline / 2**20, peak / 2**20, (peak - baseline) / 2**20,
            )
