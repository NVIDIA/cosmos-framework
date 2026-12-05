# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The ``Cosmos3OmniDiffusion`` Triton model: one vLLM-Omni engine per data-parallel replica."""

import json
import logging
import os
import tempfile
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image
from pytriton.model_config import ModelConfig, Tensor
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from ...configs.generator import GeneratorConfig
from ..media import decode_video_frames, scratch_dir, write_media_file
from ..multiview import (
    is_multiview_variant,
    is_multiview_video_args,
    staged_lidar_path,
    trim_camera_major_frames,
    unlink_staged_files,
)
from ..schemas import TEMPORAL_COMPRESSION_FACTOR, TRANSFER_HINT_KEYS, model_frame_count
from .component import TritonModel

logger = logging.getLogger(__name__)

_IMAGE_CONDITIONED_MODES = {"image2video", "forward_dynamics", "policy"}
_VIDEO_CONDITIONED_MODES = {"video2video", "inverse_dynamics"}
_PREDICTED_ACTION_MODES = {"policy", "inverse_dynamics"}
_ACTION_METADATA_FIELDS = ("raw_action_dim", "action_mode", "domain_id")


# Engine env knobs that exist only for the multiview pipeline. vLLM-Omni reads
# them from the environment at import, so they cannot be passed as engine kwargs.
MULTIVIEW_ENGINE_ENV = (
    "VLLM_OMNI_COSMOS3_MULTIVIEW_BACKEND",
    "VLLM_OMNI_COSMOS3_MULTIVIEW_OUTPUT_TRANSPORT",
    "VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD",
    "VLLM_OMNI_COSMOS3_MASKLESS_KERNEL",
    "VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS",
    "VLLM_OMNI_COSMOS3_SAGE_MIN_KEYS",
    "VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS",
    "VLLM_OMNI_COSMOS3_FUSED_INDEXED_MERGE",
)


# Internal, not a user setting: vLLM-Omni builds the offloaded layers' pinned host
# copy from unrounded pieces only where the serving stack turns it on.
_LAYERWISE_PINNED_PIECES_ENV = "VLLM_OMNI_LAYERWISE_PINNED_PIECES"


def _drop_multiview_engine_env() -> None:
    """Keep multiview-only engine knobs away from the workers of other variants."""
    ignored = sorted(name for name in MULTIVIEW_ENGINE_ENV if os.environ.pop(name, None) is not None)
    if ignored:
        logger.warning("Ignoring multiview-only settings: %s.", ", ".join(ignored))


def _apply_multiview_engine_env(config: GeneratorConfig) -> None:
    """Omni workers read these knobs from the environment, not from kwargs."""
    acceleration = config.acceleration
    kernel_env = "VLLM_OMNI_COSMOS3_MASKLESS_KERNEL"
    maskless_kernel = acceleration.multiview_maskless_kernel
    if os.environ.get(kernel_env, maskless_kernel) != maskless_kernel:
        logger.warning("Ignoring %s; the maskless kernel follows DIFFUSION_ATTENTION_BACKEND.", kernel_env)
    os.environ[kernel_env] = maskless_kernel
    # Workers parse these at import and accept only an integer and "1".
    num_splits = acceleration.multiview_fa3_num_splits
    for name, value in (
        ("VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS", None if num_splits is None else str(num_splits)),
        ("VLLM_OMNI_COSMOS3_FUSED_INDEXED_MERGE", str(int(acceleration.multiview_fused_indexed_merge))),
    ):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    for name, value in config.multiview_engine_env.items():
        os.environ.setdefault(name, value)


def log_vram_optimizations(config: GeneratorConfig) -> None:
    """Log the multiview GPU memory reductions in effect and how to turn each off."""
    if not is_multiview_variant(config.core):
        return
    # An unset head-group count means one group in the engine.
    head_groups = os.environ.get("VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS") or "1"
    reductions = [
        # Layer offload also enables VAE tiling; they are one setting.
        (config.memory.offload_mode == "layer", "DiT layer offload", "COSMOS3_MEMORY__OFFLOAD_MODE=none"),
        (
            os.environ.get("VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD") == "1",
            "VAE offload",
            "VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD=0",
        ),
        (
            head_groups != "1",
            f"maskless attention in {head_groups} KV-head groups",
            "VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS=1",
        ),
        (
            config.acceleration.cache_backend == "sea_cache"
            and os.environ.get("VLLM_OMNI_SEACACHE_HISTORY_DEVICE") == "cpu",
            "SeaCache history in host memory",
            "VLLM_OMNI_SEACACHE_HISTORY_DEVICE=cuda",
        ),
        (
            "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
            "expandable CUDA allocator segments",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False",
        ),
    ]
    lines = [f"  {name} (disable: {setting})" for active, name, setting in reductions if active]
    logger.info("VRAM optimizations:\n%s", "\n".join(lines) or "  none")


def build_omni(config: GeneratorConfig, replica_idx: int) -> AsyncOmni:
    parallelism, acceleration, memory = config.parallelism, config.acceleration, config.memory
    multiview = is_multiview_variant(config.core)
    world_size = parallelism.cfg_size * parallelism.tp_size * parallelism.ulysses_size
    logger.info("Initializing Omni replica %d with %d worker(s).", replica_idx, world_size)
    kwargs: dict[str, Any] = dict(
        model=str(config.model.model_path),
        model_class_name="Cosmos3MultiviewPipeline" if multiview else "Cosmos3OmniDiffusersPipeline",
        trust_remote_code=True,
        enforce_eager=not acceleration.enable_torch_compile,
        vae_fast_path=acceleration.vae_fast_path,
        tensor_parallel_size=parallelism.tp_size,
        ulysses_degree=parallelism.ulysses_size,
        cfg_parallel_size=parallelism.cfg_size,
        model_config={"guardrails": False},
        init_timeout=3600,
        stage_init_timeout=1800,
        cache_backend=acceleration.cache_backend or "none",
        cache_config=acceleration.cache_config,
        # Reduce video to uint8 frames on the GPU before the host copy.
        video_output_transport={"enable_device_postprocess": True},
    )
    if acceleration.attention_backend:
        # Omni workers read the backend from the environment.
        os.environ["DIFFUSION_ATTENTION_BACKEND"] = acceleration.attention_backend
    if acceleration.diffusion_attention_config is not None:
        kwargs["diffusion_attention_config"] = acceleration.diffusion_attention_config
        logger.info("Generator attention strategy=%s", acceleration.diffusion_attention_config)
    # Multiview layer offload only: other variants and offload modes keep one pinned
    # tensor per offloaded block, whatever the environment says.
    if multiview and memory.offload_mode == "layer":
        os.environ[_LAYERWISE_PINNED_PIECES_ENV] = "1"
    else:
        os.environ.pop(_LAYERWISE_PINNED_PIECES_ENV, None)
    if multiview:
        _apply_multiview_engine_env(config)
        if acceleration.enable_torch_compile:
            kwargs["diffusion_compile_granularity"] = "regional"
            kwargs["diffusion_compile_dynamic"] = False
    else:
        _drop_multiview_engine_env()
    if parallelism.dp_replicas > 1:
        kwargs["distributed_executor_backend"] = "mp"
    if acceleration.linear_backend:
        kwargs["linear_backend"] = acceleration.linear_backend
    # Spatial VAE workers belong to this replica, not to data-parallel replicas.
    if acceleration.enable_vae_parallelism and world_size > 1:
        kwargs["vae_parallel_mode"] = "spatial_shard_width"
        kwargs["vae_patch_parallel_size"] = world_size
        if acceleration.vae_spatial_temporal_chunk_size is not None:
            kwargs["vae_spatial_temporal_chunk_size"] = acceleration.vae_spatial_temporal_chunk_size
    logger.info("Generator cache backend=%s config=%s", kwargs["cache_backend"], kwargs["cache_config"])
    if memory.offload_mode == "model":
        kwargs["enable_cpu_offload"] = True
    elif memory.offload_mode == "layer":
        if multiview:
            kwargs["diffusion_offload_config"] = {"mode": "layer", "components": ["dit"]}
            kwargs["diffusion_compile_dynamic"] = False
        else:
            kwargs["enable_layerwise_offload"] = True
    if multiview and acceleration.vae_tiling:
        kwargs["vae_use_tiling"] = True
    # Avoid extra weight copies when memory is shared or models are offloaded.
    if memory.unified_memory or memory.offload_mode != "none":
        kwargs["enable_multithread_weight_load"] = False
    if memory.offload_mode != "none":
        kwargs["num_weight_load_threads"] = 1
    log_vram_optimizations(config)
    return AsyncOmni(**kwargs)


class Cosmos3OmniDiffusion(TritonModel):
    """Generates frames and/or actions for one internal request JSON."""

    def __init__(
        self,
        omni: Any,
        replica_idx: int,
        *,
        max_sequence_length: int,
        transfer_attention_layout: str | None = None,
    ) -> None:
        self.omni = omni
        self.replica_idx = replica_idx
        self.max_sequence_length = max_sequence_length
        # Attention-strategy layout transfer requests run for every step.
        self.transfer_attention_layout = transfer_attention_layout
        self._warmed_up = False

    @classmethod
    def bind_instances(cls, triton, instances):
        return super().bind_instances(
            triton,
            instances,
            inputs=[Tensor(name="request_json", dtype=np.bytes_, shape=(1,))],
            outputs=[
                Tensor(name=name, dtype=np.bytes_, shape=(1,))
                for name in ("output_frames_path", "action_json", "policy_json", "metadata_json")
            ],
            config=ModelConfig(batching=False, model_warmup=[]),
        )

    async def __call__(self, requests):
        # Coupled Triton instances admit one request at a time on this loop.
        inputs = requests[0]
        is_warmup = not self._warmed_up
        if is_warmup:
            logger.info("Warming diffusion replica %d.", self.replica_idx)
        start = time.perf_counter()
        frames, action, metadata = await self.generate_diffusion(data=json.loads(inputs["request_json"].item()))
        try:
            frames_path = _write_frames_file(frames) if frames is not None else ""
            metadata["timing"]["total"] = time.perf_counter() - start
            result = {
                "output_frames_path": np.array([frames_path.encode("utf-8")], dtype=np.bytes_),
                **{
                    name: np.array(
                        [json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")],
                        dtype=np.bytes_,
                    )
                    for name, value in (("action_json", action), ("policy_json", None), ("metadata_json", metadata))
                },
            }
        except BaseException:
            unlink_staged_files([staged_lidar_path(metadata)])
            raise
        if is_warmup:
            self._warmed_up = True
            logger.info("Diffusion replica %d is ready.", self.replica_idx)
        return [result]

    async def generate_diffusion(self, *, data: dict[str, Any]) -> tuple[np.ndarray | None, dict | None, dict]:
        """Frames, predicted action and metadata (``timing`` plus multiview cameras and LiDAR)."""
        model_mode = data["model_mode"]
        num_frames = int(data["num_frames"])
        action_args = data.get("action_args")
        video_args = data.get("video_args")
        image_path = data["input_path"] if model_mode in _IMAGE_CONDITIONED_MODES else ""
        video_path = data["input_path"] if model_mode in _VIDEO_CONDITIONED_MODES else ""
        is_t2i = num_frames == 1
        if is_t2i and (image_path or video_path or action_args is not None or video_args is not None):
            raise ValueError(
                "Cosmos3 text-to-image generation does not accept image, "
                "video, action, or transfer conditioning."
            )

        prompt: dict[str, Any] = {"prompt": data["prompt"], "negative_prompt": data["negative_prompt"] or None}
        if is_t2i:
            prompt["modalities"] = ["image"]
        multiview = is_multiview_video_args(video_args)
        if multiview:
            # The request adapter maps public negatives to per_view_negative_prompt;
            # the strict backend rejects a shared negative prompt.
            prompt.pop("negative_prompt", None)
        decode_seconds = 0.0

        def decode(path: str, max_frames: int, keep: str) -> list:
            nonlocal decode_seconds
            start = time.perf_counter()
            frames = decode_video_frames(path, max_frames=max_frames, keep=keep)
            decode_seconds += time.perf_counter() - start
            return frames

        transfer = bool(video_args and any(key in video_args for key in TRANSFER_HINT_KEYS))
        if image_path:
            with Image.open(image_path) as image:
                prompt["multi_modal_data"] = {"image": image.convert("RGB")}
        elif video_path:
            if action_args is not None or transfer:
                max_video_frames, keep = num_frames, "first"
            elif video_args:
                indexes = video_args["condition_frame_indexes_vision"]
                max_video_frames = max(indexes) * TEMPORAL_COMPRESSION_FACTOR + 1
                keep = video_args["condition_video_keep"]
            else:
                raise ValueError("V2V request is missing conditioning controls.")
            video = decode(video_path, max_video_frames, keep)
            if not video:
                raise ValueError("Conditioning video contains no decodable frames.")
            prompt["multi_modal_data"] = {"video": video}

        extra_args: dict[str, Any] = {
            "flow_shift": float(data["flow_shift"]),
            "max_sequence_length": 4096,
            "use_duration_template": False,
            # Applies to every mode. vLLM-Omni honors it for transfer too since the
            # fork backport of vllm-project/vllm-omni#10488 (it used to force the
            # transfer system prompt), so transfer runs without a system prompt.
            "use_system_prompt": False,
        }
        extra_args.update(video_args or {})
        for hint_key in TRANSFER_HINT_KEYS:
            hint = extra_args.get(hint_key)
            if not (isinstance(hint, dict) and hint.get("control_path")):
                continue
            control = decode(hint["control_path"], num_frames, "first")
            if not control:
                raise ValueError(f"Transfer {hint_key} control video contains no decodable frames.")
            if hint_key == "wsm" and len(control) == num_frames - 1:
                control.append(control[-1].copy())
            extra_args[hint_key] = {
                **{key: value for key, value in hint.items() if key != "control_path"},
                "control": control,
            }
        if action_args:
            extra_args.update(action_args)
        if transfer and self.transfer_attention_layout is not None:
            extra_args["attention_layout"] = self.transfer_attention_layout
        if model_mode in {"text2video", "image2video", "video2video"}:
            extra_args["preserve_uint8_video"] = True

        # Omni generates complete temporal groups; extra frames are trimmed below.
        omni_num_frames = model_frame_count(num_frames)
        sampling_params = OmniDiffusionSamplingParams(
            # Multiview geometry comes from its resolution and aspect_ratio.
            height=None if multiview else int(data["height"]),
            width=None if multiview else int(data["width"]),
            num_frames=omni_num_frames,
            num_inference_steps=int(data["num_inference_steps"]),
            guidance_scale=float(data["guidance_scale"]),
            seed=int(data["seed"]),
            fps=float(data["fps"]),
            max_sequence_length=self.max_sequence_length,
            extra_args=extra_args,
        )

        await self.omni.check_health()
        start = time.perf_counter()
        outputs = [
            output
            async for output in self.omni.generate(
                prompt=prompt,
                sampling_params_list=[sampling_params],
                output_modalities=prompt.get("modalities"),
            )
        ]
        omni_seconds = time.perf_counter() - start
        if not outputs:
            raise RuntimeError("Omni returned no outputs.")
        output = outputs[0]
        timing = {
            "diffusion_replica": self.replica_idx,
            "steps": sampling_params.num_inference_steps,
            "video_decode": decode_seconds,
            "omni": omni_seconds,
        }

        predicts_action = bool(action_args and action_args.get("action_mode") in _PREDICTED_ACTION_MODES)
        action, action_only = _read_action_output(output, include_action=predicts_action)
        if predicts_action and action is None:
            raise RuntimeError(
                f"{action_args['action_mode']} request produced no predicted action: "
                "Omni output contains neither 'action' nor 'actions' in "
                "custom_output or multimodal_output."
            )
        if action_only and not predicts_action:
            raise RuntimeError("Omni marked a non-policy request as action-only output.")
        metadata: dict[str, Any] = {"timing": timing}
        if action_only:
            return None, action, metadata

        frames = _extract_visual_frames(output, is_t2i=is_t2i)
        expected_frames = num_frames
        if multiview:
            visual_metadata = _extract_visual_metadata(output)
            lidar_requested = (video_args.get("lidar") or {}).get("return_output")
            if lidar_requested and not isinstance(visual_metadata.get("lidar"), dict):
                raise RuntimeError("Joint camera + LiDAR request produced no LiDAR metadata.")
            _stage_lidar_output(output, visual_metadata)
            multiview_metadata = visual_metadata.get("multiview", {})
            cameras = multiview_metadata.get("cameras") or video_args["multiview"].get("views", [])
            try:
                # Omni pads each camera to 4k+1 frames; trim per camera.
                frames = trim_camera_major_frames(
                    frames,
                    num_views=len(cameras),
                    generated_frames_per_view=int(multiview_metadata.get("frames_per_view", omni_num_frames)),
                    requested_frames_per_view=num_frames,
                )
            except BaseException:
                unlink_staged_files([staged_lidar_path(visual_metadata)])
                raise
            visual_metadata["multiview"] = {**multiview_metadata, "frames_per_view": num_frames}
            # Engine metadata must not replace this runtime's own timing.
            metadata.update({**visual_metadata, "timing": timing})
            expected_frames = len(cameras) * num_frames
        if frames.shape[0] < expected_frames:
            raise RuntimeError(
                "Omni returned fewer video frames than requested: "
                f"requested {expected_frames}, generated {frames.shape[0]} "
                f"after asking Omni for {omni_num_frames}."
            )
        return frames[:expected_frames], action, metadata


def _get(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _output_mappings(output: Any, name: str) -> list[dict[str, Any]]:
    """Mappings stored as ``name`` or ``_name`` on the output or its ``request_output``."""
    return [
        dict(value)
        for obj in (output, _get(output, "request_output"))
        if obj is not None
        for value in (_get(obj, name), _get(obj, f"_{name}"))
        if isinstance(value, Mapping)
    ]


def _with_action(mappings: list[dict[str, Any]]) -> tuple[dict[str, Any], str] | None:
    for mapping in mappings:
        for key in ("actions", "action"):
            if mapping.get(key) is not None:
                return mapping, key
    return None


def _action_only_marker(multimodal_output: Mapping[str, Any]) -> bool | None:
    if "action_only_output" in multimodal_output:
        return bool(multimodal_output["action_only_output"])
    metadata = multimodal_output.get("metadata")
    common = metadata.get("common") if isinstance(metadata, Mapping) else None
    if isinstance(common, Mapping) and "action_only_output" in common:
        return bool(common["action_only_output"])
    return None


def _read_action_output(output: Any, *, include_action: bool = True) -> tuple[dict[str, Any] | None, bool]:
    """The predicted action (if requested) and whether Omni produced no frames.

    Current Omni reports actions in ``multimodal_output`` with metadata under
    ``metadata["actions"]``; older releases used ``custom_output``.
    """
    multimodal_outputs = _output_mappings(output, "multimodal_output")
    custom_outputs = _output_mappings(output, "custom_output")

    if found := _with_action(multimodal_outputs):
        action_output, key = found
        action_only = bool(_action_only_marker(action_output))
        metadata = action_output.get("metadata")
        action_metadata = metadata.get("actions") if isinstance(metadata, Mapping) else None
        if include_action:
            if not isinstance(action_metadata, Mapping):
                raise RuntimeError("Omni multimodal action output is missing metadata['actions'].")
            missing = [field for field in _ACTION_METADATA_FIELDS if action_metadata.get(field) is None]
            if missing:
                raise RuntimeError(
                    f"Omni multimodal action metadata is missing required fields: {', '.join(missing)}."
                )
    elif found := _with_action(custom_outputs):
        action_output, key = found
        action_only = bool(action_output.get("action_only_output", False))
        action_metadata = action_output
    else:
        action_only = any(_action_only_marker(item) for item in multimodal_outputs) or any(
            item.get("action_only_output") for item in custom_outputs
        )
        return None, bool(action_only)

    if not include_action:
        return None, action_only
    action = _action_to_list(action_output[key])
    return {
        "data": action,
        "shape": [len(action), len(action[0]) if action else 0],
        "dtype": "float32",
        "raw_action_dim": int(action_metadata["raw_action_dim"]),
        "action_mode": str(action_metadata["action_mode"]),
        "domain_id": int(action_metadata["domain_id"]),
    }, action_only


def _action_to_list(value: Any) -> list[list[float]]:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    action = np.asarray(value, dtype=np.float32)
    if action.ndim == 3 and action.shape[0] == 1:
        action = action[0]
    if action.ndim == 1:
        action = action.reshape(1, -1)
    if action.ndim != 2:
        raise ValueError(
            f"expected a [T, D] (or [1, T, D] / [D]) action array, got shape {np.asarray(value).shape}."
        )
    return action.tolist()


def _extract_visual_frames(output: Any, *, is_t2i: bool) -> np.ndarray:
    images = next(
        (
            list(found)
            for obj in (output, _get(output, "request_output"))
            if obj is not None and (found := _get(obj, "images")) is not None and len(found) > 0
        ),
        None,
    )
    if images is None:
        raise RuntimeError("Omni output contains no generated images or video frames.")
    if is_t2i:
        if len(images) != 1:
            raise RuntimeError(
                f"Cosmos3 text-to-image generation must return exactly one image; Omni returned {len(images)}."
            )
        if not isinstance(images[0], Image.Image):
            raise RuntimeError(
                "Cosmos3 text-to-image generation expected a PIL image from "
                f"Omni, got {type(images[0]).__name__}."
            )
        return np.asarray(images[0].convert("RGB"), dtype=np.uint8)[None, ...]

    frames = images[0]
    if isinstance(frames, dict):
        payload = frames.get("payload") if isinstance(frames.get("payload"), dict) else frames
        frames = payload.get("video")
    if hasattr(frames, "detach"):
        frames = frames.detach().float().cpu().numpy()
    frames = np.asarray(frames)
    if frames.ndim == 5:
        if frames.shape[0] != 1:
            raise RuntimeError(f"Cosmos3 video generation expected a single output batch, got shape {frames.shape}.")
        frames = frames[0]
    if frames.ndim != 4:
        raise RuntimeError(f"Cosmos3 video generation expected a 4D frame array, got shape {frames.shape}.")
    return frames


def _first_image(output: Any) -> Any:
    for obj in (output, _get(output, "request_output")):
        images = _get(obj, "images") if obj is not None else None
        if images is not None and len(images) > 0:
            return images[0]
    return None


def _extract_visual_metadata(output: Any) -> dict[str, Any]:
    """Model-specific visual metadata, e.g. multiview cameras and LiDAR."""
    metadata: dict[str, Any] = {}
    for payload in _output_mappings(output, "multimodal_output"):
        if isinstance(payload.get("metadata"), Mapping):
            metadata.update(payload["metadata"])
    if metadata:
        return metadata
    first = _first_image(output)
    if isinstance(first, dict) and isinstance(first.get("metadata"), dict):
        return first["metadata"]
    return {}


def _stage_lidar_output(output: Any, visual_metadata: dict[str, Any]) -> None:
    """Stage generated LiDAR in a file; only its path crosses PyTriton."""
    descriptor = visual_metadata.get("lidar")
    if not isinstance(descriptor, dict):
        return
    mappings = _output_mappings(output, "multimodal_output")
    frames = next((payload["lidar"] for payload in mappings if payload.get("lidar") is not None), None)
    if frames is None:
        first = _first_image(output)
        payload = first.get("payload") if isinstance(first, dict) else None
        frames = payload.get("lidar") if isinstance(payload, dict) else None
    if frames is None:
        raise RuntimeError("Joint camera + LiDAR request produced LiDAR metadata but no LiDAR payload.")
    from vllm_omni.model_extras.cosmos3_lidar import serialize_lidar_output

    blob, details = serialize_lidar_output(frames, descriptor)
    visual_metadata["lidar"] = {**details, "path": write_media_file(blob)}


def _write_frames_file(frames: np.ndarray) -> str:
    """Hand frames to the pipeline through a file instead of Triton, preferring RAM."""
    directory = scratch_dir(frames.nbytes)
    try:
        return _save_frames(frames, directory)
    except OSError as exc:
        # Concurrent replicas can use up the space that scratch_dir measured.
        if directory == tempfile.gettempdir():
            raise
        logger.warning("Writing frames to %s failed (%s); using %s.", directory, exc, tempfile.gettempdir())
        return _save_frames(frames, tempfile.gettempdir())


def _save_frames(frames: np.ndarray, directory: str) -> str:
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".npy", dir=directory, delete=False) as file:
        try:
            np.save(file, frames, allow_pickle=False)
        except BaseException:
            os.unlink(file.name)
            raise
    return file.name
