# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Inference lifecycle owner composed with the shared model executor."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import shutil
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import pydantic
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from cosmos_framework.contracts.inference import InferenceConfigView
from cosmos_framework.data.generator.processors.data_utils import read_positive_int_metadata
from cosmos_framework.data.generator.processors.multiview import is_causal_multiview_config
from cosmos_framework.data.reasoner.processors.qwen3_vl import _SYSTEM_PROMPT_TRANSFER
from cosmos_framework.inference.batched_cfg_policy import (
    BatchedCfgMode,
    coerce_batched_cfg_mode,
    gen_tokens_per_gpu,
    resolve_batched_cfg,
)
from cosmos_framework.inference.config.document import make_inference_document
from cosmos_framework.inference.loading.catalog import resolve_public_model
from cosmos_framework.inference.loading.compile import validate_compile_switches
from cosmos_framework.inference.loading.mot import DiffusersSnapshot, MoEBackendChoice
from cosmos_framework.inference.loading.settings import published_inference_config
from cosmos_framework.inference.loading.visual import bundles_visual_tower
from cosmos_framework.inference.optimization.diffusion_cache_setup import (
    DiffusionCacheOptions,
    install_diffusion_cache_on_executor,
)
from cosmos_framework.inference.optimization.vae_compile import (
    RECONFIGURED_CODEC_MESSAGE,
    SUPPLIED_PIPELINE_MESSAGE,
    VisionCodecOptions,
)
from cosmos_framework.inference.pipelines import multiview_chunking, transfer_chunking
from cosmos_framework.inference.pipelines.reasoner_prompt_generation import generate_reasoner_text
from cosmos_framework.inference.postprocessing import (
    action_outputs,
    audio_mux,
    multiview_outputs,
    sound_outputs,
    transfer_outputs,
)
from cosmos_framework.inference.postprocessing.debug_data import legacy_sample_data, save_data
from cosmos_framework.inference.postprocessing.media import (
    _save_vision,
    decoded_vision_range,
    normalize_decoded_vision,
)
from cosmos_framework.inference.postprocessing.super_resolution import adapt_super_resolution_output
from cosmos_framework.inference.preprocessing import action as action_requests
from cosmos_framework.inference.preprocessing import (
    ar_requests,
    control_chunks,
    control_requests,
    joint_sensor_requests,
    legacy_rng,
    lidar_ar_requests,
    multiview_ar_requests,
    multiview_entries,
    multiview_requests,
)
from cosmos_framework.inference.preprocessing import sound as sound_requests
from cosmos_framework.inference.preprocessing.auto_fps import request_settings
from cosmos_framework.inference.preprocessing.batching import (
    _finalize_data_batch,
    _merge_data_batches,
    batch_geometry,
    distilled_sampling_options,
    is_video_editing,
    padding_batches,
    plan_replica_batches,
    replica_layout,
    shard_group_rule_message,
    shard_groups_respect_replicas,
    supplied_sample_media,
    validate_batch,
    validate_replica_sample_set,
    vision_token_count,
)
from cosmos_framework.inference.preprocessing.editing import (
    SYSTEM_PROMPT_VIDEO_EDITING,
    load_image_edit_source,
    load_video_editing_source,
    resolve_image_edit_system_prompt,
)
from cosmos_framework.inference.preprocessing.high_resolution_runtime import (
    validate_high_resolution_runtime,
    validate_high_resolution_tokenizer_route,
)
from cosmos_framework.inference.preprocessing.images import (
    load_conditioning_image,
    load_conditioning_media,
    load_conditioning_video,
    load_prompt_upsampling_image,
)
from cosmos_framework.inference.preprocessing.omni_requests import (
    _CHECKPOINTS,
    ACTION_MODEL_MODES,
    ConditionVisionMode,
    ModelMode,
    OmniSampleArgs,
    OmniSampleOverrides,
    OmniSetupArgs,
    OmniSetupOverrides,
    TransferHintKey,
    _get_device_memory_bytes,
    _load_modality_defaults,
)
from cosmos_framework.inference.preprocessing.prompts import get_prompt_sample_data
from cosmos_framework.inference.preprocessing.reasoner_media import load_reasoner_media
from cosmos_framework.inference.preprocessing.requests import (
    ARPostSaturationMode,
    AttentionIOLayout,
    CheckpointType,
    CompiledRegion,
    ConfigFileType,
    ConfigOverrides,
    CudaGraphScope,
    ParallelismArgs,
    ParallelismPreset,
    SampleOutput,
    SampleOutputs,
    _deep_merge,
    sample_output_dir,
    staged_downloads,
    write_sample_result,
)
from cosmos_framework.inference.preprocessing.samples import _fallback_seed, _finalize_sample_args_list
from cosmos_framework.inference.preprocessing.super_resolution import (
    add_super_resolution_items,
    is_lr_to_high_resolution_request,
    require_vae_aligned_size,
)
from cosmos_framework.inference.preprocessing.vision_batch import prepare_vision_batch
from cosmos_framework.inference.services.native_prompt_upsampling import (
    apply_native_prompt_upsampling,
    infer_native_upsample_task,
)
from cosmos_framework.runtime.launch.script_init import get_rank, get_world_size
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.flops.omni_mot_inference import (
    record_uncounted_work,
    start_generation_pass,
)
from cosmos_framework.runtime.profiling.timers import TrainingTimer

if TYPE_CHECKING:
    from cosmos_framework.contracts.inference import InferenceExecutionPort
    from cosmos_framework.inference.services.guardrails.core import GuardrailRunner


# Timer scopes that run model inference (denoising and decoding; conditioning encode when the executor does it inside
# the generate call). Input preparation, guardrails and ``save_outputs`` are outside. A caller that sets
# ``Inferencer.active_scope`` is told when one of these scopes is entered and left. The autoregressive dispatch is not
# listed: its timer scope also encloses the output writer, so ``ar_dispatch`` opens ``Inferencer._active_inference``
# around the model and decode calls only.
INFERENCE_ACTIVE_SCOPES = frozenset(
    {
        "OmniMoTModel.generate_samples_from_batch",
        "OmniMoTModel.decode_sound",
    }
)

_SUPPORTED_FIELDS = frozenset(
    "name model output_dir extra seed num_outputs defaults_file model_mode prompt prompt_path editing_instruction "
    "negative_prompt system_prompt duration_template resolution_template negative_metadata_mode "
    "inverse_duration_template inverse_resolution_template negative_prompt_keep_metadata vision_path resolution "
    "aspect_ratio fps num_frames condition_frame_indexes_vision condition_video_keep num_steps guidance "
    "guidance_interval shift sigma_max normalize_cfg video_save_quality image_save_quality save_preview preview_crf "
    "preview_preset max_pixels padding_constant max_new_tokens do_sample temperature top_k top_p repetition_penalty "
    "presence_penalty video_fps prompt_upsampling prompt_upsampler_variant prompt_upsampler_endpoint_url "
    "prompt_upsampler_max_tokens prompt_upsampler_temperature prompt_upsampler_top_p prompt_upsampler_top_k "
    "prompt_upsampler_repetition_penalty prompt_upsampler_presence_penalty prompt_upsampler_seed".split()
)
# legacy: packages/cosmos3/cosmos3/args.py:VisionDataOverrides (a51298a600c) -- the LR-to-HR request fields; the
# request build resolves them against the checkpoint's declared high-resolution capabilities.
_SUPER_RESOLUTION_FIELDS = frozenset(
    {"lr_vision_path", "lr_resolution", "resolution_adapter_policy", "resolution_adapter_output_size"}
)
_SUPPORTED_MODES = {
    ModelMode.TEXT2VIDEO,
    ModelMode.IMAGE2VIDEO,
    ModelMode.AUDIO_IMAGE2VIDEO,
    ModelMode.VIDEO2VIDEO,
    ModelMode.TEXT2IMAGE,
    ModelMode.IMAGE2IMAGE,
    ModelMode.REASONER,
    *ACTION_MODEL_MODES,
}
_ALLOWED_CONDITIONING = {
    ModelMode.IMAGE2VIDEO: [0],
    ModelMode.AUDIO_IMAGE2VIDEO: [0],
    ModelMode.VIDEO2VIDEO: [0, 1],
    ModelMode.IMAGE2IMAGE: [0],
}
# legacy: packages/cosmos3/cosmos3/args.py:format_prompt_as_json
# legacy: packages/cosmos3/cosmos3/args.py:num_lidar_condition_frames
# legacy: packages/cosmos3/cosmos3/args.py:102 control_guidance (read only on the Transfer path; RF-032-4 T1 O-T1-6)
_LEGACY_DEFAULTS = {"format_prompt_as_json": True, "num_lidar_condition_frames": 0, "control_guidance": 1.0}
_TRANSFER_HINT_NAMES = frozenset(key.value for key in TransferHintKey)


def _debug_mode(sample: OmniSampleArgs) -> str:
    if sample.vision_tokenizer_resolution is not None:
        # legacy: inference.py:get_sample_data (a51298a600c) -- an explicit-route (HR/SR) sample builds the
        # unconditioned vision batch; its supplied LR item is added by add_super_resolution_items.
        return "t2i" if sample.num_frames == 1 else "t2v"
    if sample.model_mode == ModelMode.IMAGE2IMAGE:
        return "i2i"
    if is_video_editing(sample.model_mode, sample.editing_instruction):
        return "vedit"
    if sample.model_mode == ModelMode.VIDEO2VIDEO:
        return "v2v"
    if sample.model_mode in (ModelMode.IMAGE2VIDEO, ModelMode.AUDIO_IMAGE2VIDEO):
        return "i2v"
    return "t2i" if sample.num_frames == 1 else "t2v"


def _allowed_conditioning(
    mode: ModelMode,
    editing_instruction: str | None,
    condition_vision_mode: ConditionVisionMode | None = None,
    *,
    edited_first_frame: bool = False,
) -> list[int]:
    if mode == ModelMode.POLICY:
        return [0]
    if mode.is_action:
        return action_requests.action_request_conditioning(condition_vision_mode)
    if is_video_editing(mode, editing_instruction):
        return [0] if edited_first_frame else []
    return _ALLOWED_CONDITIONING.get(mode, [])


def _is_joint_video_conditioning(request: OmniSampleOverrides | OmniSampleArgs, mode: ModelMode) -> bool:
    """A joint camera + sensor video2video request whose every camera conditions on its own RGB video at explicit clean latents.

    The joint batch reads ``max(index) + 1`` latents of each view and packs the list unchanged
    (``joint_sensor_requests.joint_camera_side`` / ``build_joint_camera_items``), as legacy ``_generate_joint_cam_lidar_batch``
    did with any list -- e.g. every latent of the clip, so that only the sensor stream is generated (RGB-to-LiDAR). The
    single-view V2V default ([0, 1]) therefore does not bind it; editing, view completion and image conditioning keep theirs.
    An RGB-to-sensor request (``multiview.camera_given``) gives every camera whole as condition views instead, with no
    condition frame indexes, as training's ``rgb_to_sensor_probability`` sample does.
    """
    multiview = request.multiview
    return (
        mode == ModelMode.VIDEO2VIDEO
        and request.is_joint_sensor_transfer
        and multiview is not None
        and not multiview.is_view_completion
        and multiview.condition_vision_mode == ConditionVisionMode.VIDEO
        and (bool(request.condition_frame_indexes_vision) or bool(getattr(multiview, "camera_given", False)))
    )


def _is_single_view_transfer(sample: OmniSampleArgs) -> bool:
    """A hint sample without a multiview block: its raw batch is ``{}`` (legacy ``inference.py:get_sample_data``), the
    Transfer dispatch never reads it (``generate_batch``, :4279) and the prepared-batch entry loads the control media."""
    return sample.multiview is None and bool(control_requests.transfer_hints(sample))


def _is_active(name: str, value: Any) -> bool:
    if name in _LEGACY_DEFAULTS:
        return value != _LEGACY_DEFAULTS[name]
    if name in _TRANSFER_HINT_NAMES:
        return True
    return value is not None and value is not False and not (isinstance(value, (str, list, dict)) and len(value) == 0)


def _validate_supported(
    overrides: OmniSampleOverrides,
    *,
    allow_autoregressive: bool = False,
    allow_joint_lidar: bool = False,
    allow_joint_sensors: tuple[bool, bool] = (False, False),
    defaults_resolved: bool = True,
) -> None:
    # ``defaults_resolved``: False for the raw request, whose hints may still come from the defaults file; checks that need
    # the final field set (shift_radar needs a radar hint) run only on the merged request.
    # row 14: ``allow_joint_sensors`` = (lidar, radar) codecs the checkpoint publishes (joint_sensor_requests.snapshot_joint_sensor_codecs)
    lidar_admitted = allow_joint_lidar or allow_joint_sensors[0]
    radar_admitted = allow_joint_sensors[1]
    mode = overrides.sample_meta.model_mode
    if mode not in _SUPPORTED_MODES:
        raise ValueError(
            "Standalone inference supports text2video, image2video, audio_image2video, video2video, text2image, image2image, "
            "reasoner, forward_dynamics, inverse_dynamics, policy and wam only."
        )
    supported = (
        _SUPPORTED_FIELDS
        | _SUPER_RESOLUTION_FIELDS
        | (action_requests.ACTION_REQUEST_FIELDS if mode.is_action else frozenset())
    )
    if is_video_editing(mode, overrides.editing_instruction):
        supported = supported | {"edited_first_frame_path"}
    if allow_autoregressive:
        # T4 block 2: a recognised causal student admits the Interactive request fields (legacy args.py:1946-2046).
        supported = supported | ar_requests.AR_REQUEST_FIELDS
    if overrides.camera_trajectory is not None and overrides.multiview is None:
        # tracked change follow-up 3b-cam: a camera-trajectory sample's own fields (legacy args.py:2298-2302, read by
        # inference.py:2421-2449 whatever the model_mode, the checkpoint and the sampler) with action_condition, which
        # only names the loop's mode (inference.py:4338) and is not read off the autoregressive loop. The multiview block
        # refuses the field itself (legacy args.py:914-915); next to a single-view Transfer hint the batch is built and
        # the Transfer path never reads it (inference.py:4252-4261).
        from cosmos_framework.inference.preprocessing import camera_trajectory as camera_requests

        supported = supported | camera_requests.CAMERA_TRAJECTORY_REQUEST_FIELDS | {"action_condition"}
    if mode in sound_requests.SOUND_MODEL_MODES:
        # legacy: args.py:1308-1325 (enable_sound on text2video / image2video / video2video; RF-032-7 D9 for the other modes)
        supported = supported | sound_requests.SOUND_REQUEST_FIELDS
        if mode == ModelMode.AUDIO_IMAGE2VIDEO:
            supported = supported | {"sound_path"}
    if overrides.multiview is not None:
        # RF-032-MV MV2b (multiview_plan.md §7 D20): a multiview block admits its own fields and the Transfer surface T1
        # defined -- wsm / control_guidance* / num_video_frames_per_chunk / num_conditional_frames are T1's lines, no duplicate.
        # legacy: args.py:764-923 validates the block with its hint at build time (one hint, per-view control_path, no
        # enable_sound / num_outputs > 1 / AR) and keeps those messages; the route's declared refusals come first so their
        # messages win over the generic one (D3). T1's single-view hooks below stay gated on `multiview is None` (D-T1-10).
        multiview_requests.validate_multiview_request(
            overrides, allow_joint_lidar=lidar_admitted, allow_joint_radar=radar_admitted
        )
        if defaults_resolved and overrides.shift_radar is not None and overrides.radar is None:
            # shift_radar re-times the radar stream only; without a radar hint (camera-only, camera + control hint,
            # camera + LiDAR) it would have no effect, so refuse it instead of silently sampling on the shared grid.
            raise ValueError(
                "shift_radar sets the radar stream's sampling shift and needs a radar hint on the request."
            )
        supported = supported | multiview_requests.MULTIVIEW_REQUEST_FIELDS | control_requests.TRANSFER_REQUEST_FIELDS
        if overrides.multiview.has_camera_pose:
            supported = supported | {
                "action_condition",
                "domain_name",
                "camera_pose_convention",
                "camera_action_normalization",
                "camera_translation_scale",
            }
        if lidar_admitted:
            # T4d: the joint camera + LiDAR arm of a causal multiview student with a LiDAR tokenizer (legacy args.py:1944-1950 fields);
            # row 14: the bidirectional joint camera + LiDAR arm of a checkpoint that publishes its LiDAR tokenizer
            supported = supported | lidar_ar_requests.JOINT_LIDAR_REQUEST_FIELDS
            if allow_autoregressive and allow_joint_lidar:
                supported = supported | {"joint_ar_use_persistent_kv"}
        if radar_admitted:
            # row 14: the bidirectional camera + radar / camera + LiDAR + radar arms (legacy args.py radar field; joint with cameras only)
            # shift_radar: radar's own sampling shift (refused above unless the request carries a radar hint)
            supported = supported | {TransferHintKey.RADAR.value, "shift_radar"}
    elif overrides.lidar is not None:
        if not lidar_admitted:
            raise ValueError("LiDAR-only inference requires a checkpoint with a LiDAR tokenizer.")
        if overrides.autoregressive:
            raise ValueError("LiDAR-only inference does not support autoregressive sampling.")
        control_requests.validate_transfer_request(overrides, mode)
        supported = supported | control_requests.TRANSFER_REQUEST_FIELDS | {"lidar", "caption"}
    elif control_requests.transfer_hints(overrides).keys() & control_requests.SINGLE_VIEW_HINTS:
        # legacy: inference.py:4039 routes a sample to single-view Transfer only with transfer_hints AND no multiview
        # block (a multiview request with a hint belongs to the multiview path, RF-032-MV; D-T1-10); :4039-4049 (RF-032-4
        # T1, U1 / U4): the declared route refusals come first so their messages win over the generic one; lidar / radar
        # are not single-view hints here and keep the generic refusal (D-T1-4).
        control_requests.validate_transfer_request(overrides, mode)
        supported = supported | control_requests.TRANSFER_REQUEST_FIELDS
    unsupported = [
        name
        for name, value in overrides.model_dump(exclude_none=True).items()
        if name not in supported and _is_active(name, value)
    ]
    if unsupported:
        raise ValueError(f"Standalone inference does not support active options: {', '.join(sorted(unsupported))}")
    if mode in (ModelMode.VIDEO2VIDEO, ModelMode.IMAGE2IMAGE) or mode.is_action:
        allowed = _allowed_conditioning(
            mode,
            overrides.editing_instruction,
            overrides.condition_vision_mode,
            edited_first_frame=overrides.edited_first_frame_path is not None,
        )
        if overrides.condition_frame_indexes_vision not in (None, [], allowed) and not _is_joint_video_conditioning(
            overrides, mode
        ):
            route = "video editing" if is_video_editing(mode, overrides.editing_instruction) else mode.value
            raise ValueError(f"{route} supports only its default conditioning ({allowed}).")
    elif overrides.condition_frame_indexes_vision not in (None, [], _ALLOWED_CONDITIONING[ModelMode.IMAGE2VIDEO]):
        raise ValueError("I2V supports only first-frame image conditioning ([0]).")
    if mode == ModelMode.REASONER:
        if overrides.condition_frame_indexes_vision:
            raise ValueError("Resolved conditioning must be empty for T2V/T2I/reasoner or [0] for I2V.")


def apply_causal_cache_setup(
    model_config: Any, *, kv_cache_inference_size: int | None, attention_sink_size: int | None
) -> None:
    """Write the public ``--kv-cache-inference-size`` / ``--attention-sink-size`` switches onto a model config.

    ``model_config`` is the request view's config mapping or a loaded pipeline's config object. A window of 0 selects
    the full history (``None``); ``None`` for either switch keeps the checkpoint's value. A config without the causal
    fields (a bidirectional checkpoint) is left alone.
    """
    if model_config is None or (kv_cache_inference_size is None and attention_sink_size is None):
        return
    values: dict[str, Any] = {}
    if kv_cache_inference_size is not None:
        values["kv_cache_inference_size"] = kv_cache_inference_size or None
    if attention_sink_size is not None:
        values["attention_sink_size"] = attention_sink_size
    for name, value in values.items():
        if isinstance(model_config, MutableMapping):
            model_config[name] = value
        elif hasattr(model_config, name):
            setattr(model_config, name, value)


def _snapshot_config_for_run(executor: Any, snapshot: Any, fallback: Any) -> Any:
    """The published root config the run's request validation and generation read (``per_view_caption_task`` for the
    Auto fps rule): the resolved snapshot's when there is one, else what a loaded executor carries, else ``fallback``."""
    for source in (snapshot, getattr(executor, "snapshot", None)):
        config = getattr(source, "config", None)
        if config is not None:
            return config
    return fallback


def _request_view(
    snapshot: DiffusersSnapshot,
    config_file: Path | None,
    *,
    experiment: str = "",
    experiment_overrides: list[str] | None = None,
) -> InferenceConfigView:
    published = published_inference_config(snapshot)
    experiment_overrides = list(experiment_overrides or [])
    if config_file is None:
        if experiment or experiment_overrides:
            raise ValueError(
                "experiment and experiment_overrides select and modify a configuration file; "
                "pass config_file (a legacy MODULE .py or an exported inference document) with them."
            )
        return published
    supplied = (
        ConfigOverrides(config_file=str(config_file), experiment=experiment, experiment_overrides=experiment_overrides)
        .build_config()
        .load_config()
    )
    reference, selected = deepcopy(published["model"]), deepcopy(supplied["model"])
    for model in (reference, selected):
        model.get("config", {}).pop("resolution", None)
        model.get("config", {}).pop("precision", None)
        model.get("config", {}).get("parallelism", {}).pop("precision", None)
    if selected != reference:
        raise ValueError(
            "The supplied model configuration differs from the selected checkpoint. "
            "Only resolution and precision may differ; custom model/component construction is not supported by this runner."
        )
    if "generation_geometry_captions" in published:
        geometry = published["generation_geometry_captions"]
        if supplied.get("generation_geometry_captions", geometry) != geometry:
            raise ValueError(
                "The supplied config generation_geometry_captions differs from the checkpoint's recorded value."
            )
        supplied["generation_geometry_captions"] = geometry
    if "per_view_captions" in published:
        recorded_layout = published["per_view_captions"]
        if "per_view_captions" in supplied and supplied["per_view_captions"] != recorded_layout:
            raise ValueError("The supplied config per_view_captions differs from the checkpoint's recorded value.")
        return {**supplied, "per_view_captions": recorded_layout}
    return supplied


def _inference_dtype(settings: Mapping[str, Any]) -> torch.dtype:
    parallelism = settings.get("parallelism")
    precision = parallelism.get("precision") if parallelism is not None else None
    legacy_precision = settings.get("precision")
    if precision is not None and legacy_precision is not None and precision != legacy_precision:
        raise ValueError(
            "Conflicting inference precision: "
            f"model.config.parallelism.precision={precision!r} and model.config.precision={legacy_precision!r}. "
            "Use model.config.parallelism.precision, or give both fields the same value."
        )
    if precision is None:
        precision = legacy_precision
    if precision not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"Unsupported inference precision: {precision!r}")
    return getattr(torch, precision)


@functools.cache
def _cuda_device_name(index: int) -> str | None:
    try:
        return torch.cuda.get_device_name(index) or None
    except (RuntimeError, AssertionError):
        return None


def _current_device_name() -> str | None:
    """The model name of the CUDA device this rank runs on, or ``None`` when unknown.

    Asks CUDA for the *current* device rather than NVML for physical GPU 0, so
    ``CUDA_VISIBLE_DEVICES`` and per-rank pinning on a mixed-GPU node resolve to
    the GPU that actually runs the model.
    """
    if not torch.cuda.is_available():
        return None
    return _cuda_device_name(torch.cuda.current_device())


def _batched_cfg_gen_tokens(batch: Sequence[OmniSampleArgs], pipeline: Any, cp_size: int) -> int | None:
    """The generated vision tokens one device carries per CFG branch for ``batch``, or ``None`` if unmeasured.

    A packed batch may mix sizes and frame counts, so every sample contributes its own count and the total is
    sharded across context-parallel ranks. Only plain single-clip generation was measured: reasoner, policy,
    multiview, editing, explicit high-resolution and autoregressive samples report ``None``, which ``auto`` treats
    as "decline".
    """
    tokenizer = getattr(pipeline, "tokenizer_vision_gen", None)
    diffusion_expert_config = getattr(getattr(pipeline, "config", None), "diffusion_expert_config", None)
    patch_spatial = getattr(diffusion_expert_config, "patch_spatial", None)
    if tokenizer is None or patch_spatial is None:
        return None
    total = 0
    for sample in batch:
        if (
            sample.model_mode in (ModelMode.REASONER, ModelMode.POLICY)
            or getattr(sample, "multiview", None) is not None
            or sample.vision_tokenizer_resolution is not None
            or is_video_editing(sample.model_mode, sample.editing_instruction)
            or sample.autoregressive
        ):
            return None
        total += vision_token_count(
            sample,
            spatial_compression_factor=int(tokenizer.spatial_compression_factor),
            temporal_compression_factor=int(tokenizer.temporal_compression_factor),
            patch_spatial=int(patch_spatial),
        )
    return gen_tokens_per_gpu(total, cp_size)


def _resolve_batch_batched_cfg(
    mode: BatchedCfgMode, batch: Sequence[OmniSampleArgs], executor: Any, *, cp_size: int, cfgp_size: int
) -> bool:
    """Resolve the ``use_batched_cfg`` mode into this batch's concrete choice.

    The executor stays authoritative for what it cannot run batched (control hints, velocity postprocess) and
    agrees the choice across the FSDP shard group; this only decides whether to ask for it.
    """
    is_auto = mode == "auto"
    guidance = distilled_sampling_options(executor).get("guidance", batch[0].guidance)
    decision = resolve_batched_cfg(
        mode,
        guidance=guidance,
        # Only ``auto`` consults the workload and the device, so skip deriving them for a forced mode.
        gen_tokens=_batched_cfg_gen_tokens(batch, getattr(executor, "pipeline", executor), cp_size)
        if is_auto
        else None,
        cfgp_enabled=cfgp_size > 1,
        device_name=_current_device_name() if is_auto else None,
    )
    log.debug(f"[batched-cfg] {'enabled' if decision.enabled else 'disabled'}: {decision.reason}")
    return decision.enabled


def _model_memory_bytes(checkpoint_path: str | Path) -> int | None:
    checkpoint = _CHECKPOINTS.get(str(checkpoint_path).removeprefix("nvidia/"))
    return None if checkpoint is None else checkpoint.model_memory_bytes


def _setup_parallelism(
    *,
    checkpoint_path: str | Path,
    parallelism_preset: ParallelismPreset,
    dp_shard_size: int,
    cp_size: int,
    cfgp_size: int,
    ep_size: int = 1,
    model_memory_bytes: int | None,
    world_size: int,
) -> ParallelismArgs:
    try:
        overrides = OmniSetupOverrides(
            checkpoint_path=str(checkpoint_path),
            parallelism_preset=parallelism_preset,
            dp_shard_size=dp_shard_size,
            cp_size=cp_size,
            cfgp_size=cfgp_size,
            ep_size=ep_size,
        )
        cuda = torch.cuda.is_available()
        overrides.model_memory_bytes = model_memory_bytes if cuda else None
        return overrides.build_parallelism(
            world_size=world_size,
            local_world_size=world_size,
            device_memory_bytes=_get_device_memory_bytes() if cuda else 1,
        )
    except pydantic.ValidationError as error:
        raise ValueError(str(error)) from error


def _resolve_parallelism(
    *,
    checkpoint_path: str | Path,
    parallelism_preset: ParallelismPreset,
    dp_shard_size: int,
    cp_size: int,
    cfgp_size: int,
    ep_size: int = 1,
    model_memory_bytes: int | None,
    world_size: int | None = None,
    setup: ParallelismArgs | None = None,
) -> tuple[int, int, int]:
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if setup is None:
        setup = _setup_parallelism(
            checkpoint_path=checkpoint_path,
            parallelism_preset=parallelism_preset,
            dp_shard_size=dp_shard_size,
            cp_size=cp_size,
            cfgp_size=cfgp_size,
            ep_size=ep_size,
            model_memory_bytes=model_memory_bytes,
            world_size=world_size,
        )
    dp_shard_size, dp_replicate_size = setup.dp_shard_size, setup.dp_replicate_size
    cp_size, cfgp_size = setup.cp_size, setup.cfgp_size
    if world_size:
        if dp_shard_size * dp_replicate_size > world_size:
            raise ValueError(
                f"dp_shard_size({dp_shard_size}) * dp_replicate_size({dp_replicate_size}) must be <= WORLD_SIZE({world_size})"
            )
        if world_size % (dp_shard_size * dp_replicate_size) != 0:
            raise ValueError(
                f"dp_shard_size({dp_shard_size}) * dp_replicate_size({dp_replicate_size}) must divide WORLD_SIZE({world_size})"
            )
        if cp_size * cfgp_size > world_size:
            raise ValueError(f"cp_size({cp_size}) * cfgp_size({cfgp_size}) must be <= WORLD_SIZE({world_size})")
        if world_size % (cp_size * cfgp_size) != 0:
            raise ValueError(f"cp_size({cp_size}) * cfgp_size({cfgp_size}) must divide WORLD_SIZE({world_size})")
    elif dp_shard_size > 1:
        log.warning(f"dp_shard ({dp_shard_size}) > world_size (1); clamping dp_shard to world_size.")
        dp_shard_size = 1
    if not shard_groups_respect_replicas(dp_shard_size, cp_size, cfgp_size):
        raise ValueError(shard_group_rule_message(dp_shard_size, cp_size, cfgp_size))
    return dp_shard_size, cp_size, cfgp_size


def _initial_parallelism(
    requested: dict[str, Any], world_size: int, *, allow_serial_cfg: bool
) -> tuple[ParallelismArgs, tuple[int, int, int], ValueError | None]:
    setup = _setup_parallelism(**requested, world_size=world_size)
    try:
        sizes = _resolve_parallelism(**requested, world_size=world_size, setup=setup)
    except ValueError as error:
        # With automatic CFG, an explicit CP can fit once radar selects serial guidance.
        if not allow_serial_cfg or requested["cfgp_size"] != 0 or setup.cfgp_size == 1:
            raise
        serial = {**requested, "cfgp_size": 1}
        candidate = _setup_parallelism(**serial, world_size=world_size)
        try:
            sizes = _resolve_parallelism(**serial, world_size=world_size, setup=candidate)
        except ValueError:
            raise error from None
        return candidate, sizes, error
    return setup, sizes, None


def _init_distributed() -> None:
    from cosmos_framework.parallelism import context

    context.init()


def _camera_trajectory_inputs(
    sample: OmniSampleArgs, settings: Any, prompt_port: Any, *, device: Any, dump: bool
) -> Any:
    """The camera-trajectory batch of a sample (``CameraSampleInputs``), None without a trajectory.

    tracked change follow-up 3b-cam: the original's dataset builds it before any dispatch (legacy inference.py:3063-3089), so a
    sample the Transfer paths take still writes ``camera_trajectory.json`` and reports the builder's errors; ``--debug``
    dumps the batch as built (:3751-3755).
    """
    if sample.camera_trajectory is None:
        return None
    from cosmos_framework.inference.preprocessing import camera_trajectory as camera_requests

    inputs = camera_requests.camera_sample_inputs(sample, settings, prompt_port, device=device)
    if dump:
        save_data(inputs.sample_data, output_dir=sample.output_dir, output_name="sample_data")
    return inputs


def _ar_admission(
    allow_autoregressive: bool,
    allow_joint_lidar: bool = False,
    allow_joint_sensors: tuple[bool, bool] = (False, False),
) -> dict[str, Any]:
    """The admission keywords, only when a causal student was recognised (or, row 14, the checkpoint publishes a range-sensor
    tokenizer): the default call shapes stay the original's."""
    keywords: dict[str, Any] = {"allow_autoregressive": True} if allow_autoregressive else {}
    if allow_joint_lidar:
        keywords["allow_joint_lidar"] = True
    if any(allow_joint_sensors):
        keywords["allow_joint_sensors"] = tuple(allow_joint_sensors)
    return keywords


def _validate_request(
    request: OmniSampleOverrides,
    settings: Any,
    *,
    allow_autoregressive: bool = False,
    allow_joint_lidar: bool = False,
    allow_joint_sensors: tuple[bool, bool] = (False, False),
) -> None:
    _validate_supported(
        request,
        **_ar_admission(allow_autoregressive, allow_joint_lidar, allow_joint_sensors),
        defaults_resolved=False,
    )
    mode = request.sample_meta.model_mode
    defaults_key = "video_editing" if is_video_editing(mode, request.editing_instruction) else mode.value
    if request.multiview is not None and not mode.is_action:  # legacy: args.py:2330-2331 (build_sample's key)
        defaults_key = "multiview"
    defaults = (
        request.load_custom_defaults() if request.defaults_file is not None else _load_modality_defaults(defaults_key)
    )
    effective = _deep_merge(defaults, request.model_dump(exclude_none=True))
    _validate_supported(
        OmniSampleOverrides.model_validate(
            {name: value for name, value in effective.items() if name in OmniSampleOverrides.model_fields}
        ),
        **_ar_admission(allow_autoregressive, allow_joint_lidar, allow_joint_sensors),
    )
    endpoint_url = effective.get("prompt_upsampler_endpoint_url") or os.environ.get("PROMPT_UPSAMPLER_ENDPOINT_URL")
    model_name = OmegaConf.select(settings, "vlm_config.model_name")
    if (
        effective.get("prompt_upsampling") is True
        and endpoint_url
        and model_name not in OmniSampleOverrides._VLM_MODEL_SIZE
    ):
        raise ValueError(
            f"Prompt upsampling is not available for this checkpoint: VLM {model_name!r} is not in the "
            "prompt upsampler size table of the original request module."
        )


def _build_sample(request: OmniSampleOverrides, settings: Any, *, allow_autoregressive: bool = False) -> OmniSampleArgs:
    sample = request.build_sample(model_config=settings)
    if (
        sample.model_mode not in _SUPPORTED_MODES
        or (sample.enable_sound and sample.model_mode not in sound_requests.SOUND_MODEL_MODES)
        or (sample.autoregressive and not allow_autoregressive)  # T4 block 2: lifted for a recognised causal student
    ):
        raise ValueError("Resolved defaults activate an unsupported modality or autoregression.")
    if is_lr_to_high_resolution_request(sample, settings):
        # legacy: args.py:_validate_lr_to_high_resolution_request (a51298a600c) already fixed the source media and
        # conditioning of the LR-to-HR route; inference.py:get_sample_data dispatches it before image editing.
        return sample
    if sample.model_mode == ModelMode.IMAGE2IMAGE and sample.condition_vision_mode != ConditionVisionMode.IMAGE:
        raise ValueError("image2image requires an image vision_path (the editing source).")
    # legacy: inference.py:4039 dispatches every hint sample without a multiview block to the Transfer path before any
    # conditioning-vs-mode check, and that path never reads condition_frame_indexes_vision (the CF cookbook recipes:
    # video2video with a hint and no vision_path); D-T1-10 gate. A multiview view-completion sample (A1) is video2video with
    # the temporal prefix cleared by legacy's own validator (args.py:759-762 = omni_requests._build_multiview_data): the known
    # cameras condition whole views, not frames (inference.py:1987-1996), so this route-side check does not apply to it either.
    # A joint camera + sensor video2video sample keeps its own clean-latent list (_is_joint_video_conditioning).
    transfer = sample.multiview is None and bool(control_requests.transfer_hints(sample))
    completion = sample.multiview is not None and sample.multiview.is_view_completion
    joint_video = _is_joint_video_conditioning(sample, sample.model_mode)
    multiview_editing = sample.multiview is not None and sample.multiview.has_editing_instructions
    # tracked change follow-up 3b-cam: the camera branch conditions on the first frame of whatever vision_path it is given and never
    # reads the resolved indexes or the mode (legacy inference.py:2421-2449, interactive.py:164; args.py:1437-1443 resolves
    # them from the medium alone), so the route-side check does not apply to it either.
    camera = sample.multiview is None and sample.camera_trajectory is not None
    conditioning = (
        []
        if multiview_editing
        else _allowed_conditioning(
            sample.model_mode,
            sample.editing_instruction,
            sample.condition_vision_mode,
            edited_first_frame=sample.edited_first_frame_path is not None,
        )
    )
    if not (transfer or completion or joint_video or camera) and sample.condition_frame_indexes_vision != conditioning:
        raise ValueError(
            "Resolved conditioning must be empty for T2V/T2I/reasoner/video editing, [0] for I2V/I2I or [0, 1] for V2V."
        )
    return sample


def _merge_sample_overrides(request: OmniSampleOverrides, overrides: OmniSampleOverrides | None) -> OmniSampleOverrides:
    if overrides is None:
        return request
    return OmniSampleOverrides.model_validate(
        _deep_merge(request.model_dump(exclude_none=True), overrides.model_dump(exclude_none=True))
    )


def _prepare_requests(
    input_paths: list[Path],
    output_dir: Path,
    view: InferenceConfigView,
    overrides: OmniSampleOverrides | None,
    *,
    skip_invalid_samples: bool = False,
    staging: Path | None = None,
    write_receipts: bool = True,
    allow_autoregressive: bool = False,
    allow_joint_lidar: bool = False,
    allow_joint_sensors: tuple[bool, bool] = (False, False),
    requests: Sequence[OmniSampleOverrides] | None = None,
    optimize_multiview_raw_pixel_memory: bool | None = None,
    snapshot_config: Any = None,
) -> list[tuple[OmniSampleOverrides, dict[str, Any]] | SampleOutputs]:
    settings = request_settings(view, metadata=snapshot_config)
    prepared = []
    loaded = OmniSampleOverrides.from_files(input_paths, overrides=overrides) if requests is None else requests
    names: set[str] = set()
    for original in loaded:
        request = original.model_copy(deep=True)
        if requests is not None:
            request = _merge_sample_overrides(request, overrides)
        if request.name is None:
            raise ValueError("In-memory requests require a name.")
        if request.name in names:
            raise ValueError(f"Duplicate name: '{request.name}'")
        names.add(request.name)
        request.output_dir = sample_output_dir(output_dir, request.name, allow_nested=True)
        requested_args = request.model_dump(mode="json")
        try:
            _validate_request(
                request,
                settings,
                **_ar_admission(allow_autoregressive, allow_joint_lidar, allow_joint_sensors),
            )
        except ValueError as error:
            prepared.append(_skip_receipt(request, requested_args, error, skip_invalid_samples, write=write_receipts))
            continue
        if staging is None:
            request.download(request.output_dir / "inputs")
        else:
            # API callers can initialize a process group without torchrun's RANK environment.
            with staged_downloads(staging, output_dir, writer=_rank_world_size()[0] == 0):
                request.download(staging / request.name / "inputs")
        prepared.append((request, requested_args))
    return prepared


def _build_samples(
    prepared: list[tuple[OmniSampleOverrides, dict[str, Any]] | SampleOutputs],
    view: InferenceConfigView,
    *,
    skip_invalid_samples: bool = False,
    write_receipts: bool = True,
    allow_autoregressive: bool = False,
    snapshot_config: Any = None,
    causal_cfgp_size: int = 1,
) -> tuple[list[OmniSampleArgs], list[SampleOutputs]]:
    settings = request_settings(view, metadata=snapshot_config)
    samples = []
    skipped = []
    for item in prepared:
        if isinstance(item, SampleOutputs):
            skipped.append(item)
            continue
        request, requested_args = item
        try:
            sample = _build_sample(request, settings, **_ar_admission(allow_autoregressive))
            if sample.radar is not None:
                multiview_ar_requests.refuse_causal_radar_cfgp(causal_cfgp_size)
            samples.append(sample)
        except ValueError as error:
            skipped.append(_skip_receipt(request, requested_args, error, skip_invalid_samples, write=write_receipts))
    return _finalize_sample_args_list(samples), skipped


@contextmanager
def _stage_inputs(output_dir: Path, rank: int) -> Iterator[Path]:
    """Use one shared, run-specific staging area. Only the writer creates or cleans up files."""
    names = [f".pending-{uuid4().hex}"]
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.broadcast_object_list(names, src=0)
    staging = output_dir / names[0]
    try:
        yield staging
    finally:
        if rank == 0 and staging.exists():
            shutil.rmtree(staging)


def _published_paths(value: Any, staging: Path, output_dir: Path) -> Any:
    """Normalize staged media paths, including nested camera and control inputs, before comparing receipts."""
    if isinstance(value, (str, Path)) and str(value).startswith(f"{staging}/"):
        destination = output_dir / Path(value).relative_to(staging)
        return destination if isinstance(value, Path) else str(destination)
    if isinstance(value, pydantic.BaseModel):
        return value.model_copy(
            update={
                name: _published_paths(getattr(value, name), staging, output_dir) for name in type(value).model_fields
            }
        )
    if isinstance(value, dict):
        return {key: _published_paths(item, staging, output_dir) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_published_paths(item, staging, output_dir) for item in value)
    return value


def _vision_artifacts(sample: OmniSampleArgs) -> Iterator[Path]:
    """Reserve the vision filenames the media writer can emit before it knows the decoded frame count."""
    if (
        sample.model_mode in {ModelMode.REASONER, ModelMode.POLICY}
        or sample.multiview is not None
        or sample.lidar is not None
    ):
        return
    assert sample.output_dir is not None
    # Single-view Transfer trims to the control length, which can differ from the requested frame count.
    # The writer uses PNG for image edits, JPEG for other stills and MP4 for multi-frame clips.
    if sample.num_frames == 1 or sample.transfer_hints:
        yield sample.output_dir / ("vision.png" if sample.model_mode == ModelMode.IMAGE2IMAGE else "vision.jpg")
    if sample.num_frames > 1 or sample.transfer_hints:
        yield sample.output_dir / "vision.mp4"


def _cached_input(path: Path) -> bool:
    """A cache hit is absent from staging. Even a lost URL sidecar can leave a receipt referencing the file."""
    if Path(f"{path}.meta").is_file():
        return True
    if path.parent.name == "inputs":
        for _, result in _successful_receipts(path.parent.parent, set()):
            source = result.args.get("vision_path")
            if source and Path(source).resolve() == path:
                return True
    return False


def _staged_input_files(staging: Path, name: str) -> Iterator[Path]:
    """Yield the downloaded files and sidecars this sample would publish."""
    for path in (staging / name / "inputs").glob("*"):
        if path.is_file():
            yield path


def _publish_inputs(staging: Path, output_dir: Path, pending: list[OmniSampleArgs]) -> None:
    # Download happens before final validation. Only pending, accepted requests own files to publish.
    targets = [
        (path, output_dir / path.relative_to(staging))
        for name in sorted({sample.name for sample in pending})
        for path in _staged_input_files(staging, name)
    ]
    # A sample named "scene/inputs" can produce the very same vision file as a URL on "scene".
    # Validate the whole plan before publishing any file, in either order and through aliases.
    inputs: set[Path] = set()
    root = output_dir.resolve()
    for _, target in targets:
        if not target.parent.resolve().is_relative_to(root):
            raise ValueError(f"Invalid inference input directory: {target.parent}")
        resolved = target.resolve()
        if resolved in inputs or target.is_dir():
            raise ValueError(f"Conflicting inference inputs at {target}. Use a fresh output directory.")
        inputs.add(resolved)
        receipt = target.parent / "sample_outputs.json"
        if receipt.is_file():
            result = SampleOutputs.model_validate_json(receipt.read_text())
            if result.status == "success" and any(
                file.resolve() == resolved for output in result.outputs for file in output.files
            ):
                raise ValueError(
                    f"Cannot replace successful output {target} with an input. Use a fresh output directory."
                )

    inputs.update(Path(s.vision_path).resolve() for s in pending if s.vision_path is not None)
    for sample in pending:
        for artifact in _vision_artifacts(sample):
            resolved = artifact.resolve()
            # Saving writes through file links, unlike the atomic replacement used for downloads.
            if artifact.is_symlink() or (artifact.is_file() and artifact.stat().st_nlink > 1):
                raise ValueError(f"Cannot write a linked inference output: {artifact}. Use a fresh output directory.")
            if resolved in inputs or _cached_input(resolved):
                raise ValueError(
                    f"Cannot replace inference input {artifact} with an output. Use a fresh output directory."
                )

    for path, target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)


def _input_files(value: Any, field: str = "") -> Iterator[Path]:
    """Walk resolved sample inputs, including nested camera and Transfer controls."""
    if isinstance(value, Mapping):
        for name, child in value.items():
            yield from _input_files(child, name)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _input_files(child, field)
    elif isinstance(value, Path) or (
        isinstance(value, str) and value and field.endswith(("_path", "_file")) and "://" not in value
    ):
        path = Path(value)
        if path.is_dir():
            yield from sorted(item for item in path.rglob("*") if item.is_file())
        elif path.is_file():
            yield path


def _input_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_files(snapshot: DiffusersSnapshot | None, checkpoint: str | Path) -> Iterator[tuple]:
    """Identify local shards without rereading hundreds of GB per rank on each invocation."""
    root = Path(getattr(snapshot, "path", None) or checkpoint).expanduser()
    if not root.exists():
        return
    paths = {root} if root.is_file() else set()
    if root.is_dir():
        # A resolved index can reference components absent from a partial snapshot.
        # Record only local files. Adding or removing a shard changes this set.
        shards = set((getattr(snapshot, "weight_map", None) or {}).values())
        paths.update(root / shard for shard in shards if (root / shard).is_file())
        for path in root.iterdir():
            if (
                path.name
                in {
                    "transformer",
                    "vision_encoder",
                    "vae",
                    "sound_tokenizer",
                    "radar_vae",
                    "lidar_vae",
                    "text_tokenizer",
                    "scheduler",
                    "image_processor",
                    "tokenizer",
                }
                and path.is_dir()
            ):
                paths.update(item for item in path.rglob("*") if item.is_file())
            elif path.is_file() and (
                path.suffix in {".safetensors", ".ckpt", ".bin", ".pt", ".pth", ".distcp", ".model"}
                or path.name.endswith(("config.json", ".index.json"))
                or path.name.startswith(("tokenizer", "model_index", "special_tokens_map", "chat_template"))
            ):
                paths.add(path)
    for path in sorted(paths):
        stat = path.stat()
        yield str(path), str(path.resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _completed_sample(sample: OmniSampleArgs, accepted_keys: Sequence[str]) -> SampleOutputs | None:
    """Reuse only a matching, successful receipt with all its artifacts still present."""
    directory = sample.output_dir
    if directory is None:
        return None
    receipt = directory / "sample_outputs.json"
    if not receipt.exists():
        return None
    try:
        result = SampleOutputs.model_validate_json(receipt.read_text())
    except ValueError as exc:
        raise ValueError(f"Invalid inference receipt {receipt}. Use a fresh output directory.") from exc
    if result.status != "success":
        return None
    if not result.resume_key or result.resume_key not in accepted_keys or result.args != sample.model_dump(mode="json"):
        raise ValueError(f"Output {directory} belongs to a different request or model. Use a fresh output directory.")
    if not result.outputs:
        return None
    for output in result.outputs:
        if not output.files and not output.content:
            return None
        for file in output.files:
            if not file.resolve().is_relative_to(directory.resolve()) or not file.is_file() or not file.stat().st_size:
                return None
    return result


def _resume_batches(batches: list[list[OmniSampleArgs]], complete: set[Path]) -> list[list[OmniSampleArgs]]:
    """Preserve the original replica and packing boundaries when resuming a partial run."""
    pending = []
    for batch in batches:
        remaining = [sample for sample in batch if sample.output_dir not in complete]
        if remaining:
            pending.append(remaining)
    return pending


def _check_resume_mask(mask: list[bool], device: str) -> None:
    """Every process must agree before skipping a model collective or returning early."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    counts = torch.tensor(mask, dtype=torch.int32, device=device)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    if ((counts != 0) & (counts != dist.get_world_size())).any():
        raise ValueError("Ranks disagree about completed outputs. Use a shared output directory.")


def _successful_receipts(directory: Path, destinations: set[Path]) -> Iterator[tuple[Path, SampleOutputs]]:
    """Find successful receipts outside the proposed layout, including noncontiguous indices."""
    if not directory.is_dir():
        return
    # The normal resume check validates each requested destination. Skips have none. Check
    # the root and every other index, even when earlier indices are missing or failed.
    indexed = (p for p in directory.iterdir() if p.name.isdigit() and p.is_dir())
    for candidate in (directory, *indexed):
        if candidate in destinations:
            continue
        path = candidate / "sample_outputs.json"
        if not path.exists():
            continue
        result = SampleOutputs.model_validate_json(path.read_text())
        if result.status == "success":
            yield path, result


def _validate_shared_inputs(directory: Path, name: str, destinations: set[Path]) -> None:
    """Protect successful receipts outside the proposed layout that still own <name>/inputs."""
    for path, result in _successful_receipts(directory, destinations):
        # A numeric subdirectory can itself be a separately named sample (e.g. "group/0").
        if path.parent == directory or result.name == name:
            raise ValueError(f"Cannot replace inputs for successful output {path}. Use a fresh output directory.")


def _skip_receipt(
    request: OmniSampleOverrides,
    requested_args: dict[str, Any],
    error: ValueError,
    skip_invalid_samples: bool,
    *,
    write: bool = True,
) -> SampleOutputs:
    if not skip_invalid_samples:
        raise error
    assert request.output_dir is not None
    message = f"Skipping sample '{request.name}': {error}"
    log.warning(message)
    receipt = SampleOutputs(args=requested_args, status="skip", message=message)
    if write:
        _validate_shared_inputs(request.output_dir, receipt.name, set())
        request.output_dir.mkdir(parents=True, exist_ok=True)
        write_sample_result(request.output_dir, receipt, None)
    return receipt


def validate_sampler(sampler: str) -> None:
    """Reject the samplers the standalone route does not run (the original setup validation)."""
    if sampler == "edm":
        raise ValueError(
            "The EDM sampler is deferred on the standalone inference route: the original --sampler edm "
            "path fails at its first solver step (a per-element sigma vector meets the model adapter's "
            "scalar assertion; broken since at least d9ad22f1475), so there is "
            "no parity oracle. Use the UniPC sampler; see "
            "projects/cosmos3/cosmos3_refactor/task_records/RF-030-edm.md at the archive tag "
            "archive/refactor-process-batch1-511394cc53c."
        )
    if sampler != "unipc":
        raise ValueError(f"Unsupported sampler {sampler!r}: the standalone inference route runs the UniPC sampler.")


def validate_pass_options(*, warmup: int, num_iterations: int, benchmark: bool) -> None:
    """The original setup validation of the benchmark pass counts (SetupOverrides._build_setup)."""
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")
    if num_iterations < 1:
        raise ValueError("num_iterations must be positive.")
    if num_iterations > 1 and not benchmark:
        raise ValueError("num_iterations > 1 requires benchmark=True")


def _reasoner_pipeline(executor: InferenceExecutionPort) -> Any:
    pipeline = getattr(executor, "pipeline", executor)
    if not callable(getattr(getattr(pipeline, "net", None), "generate_reasoner_text", None)):
        raise ValueError(
            "The loaded executor does not expose a reasoner network (pipeline.net.generate_reasoner_text)."
        )
    return pipeline


class GuardrailBlockedError(ValueError):
    """An explicit policy rejection; runtime failures must keep their original error type."""

    def __init__(
        self, stage: Literal["text_guardrail", "video_guardrail"], message: str, *, sample_name: str | None = None
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.sample_name = sample_name


@contextmanager
def sync_distributed_errors(
    device: torch.device | None = None, *, group: dist.ProcessGroup | None = None
) -> Iterator[None]:
    """Synchronize the error state across all ranks: every rank raises when any rank failed.

    Resident callers (legacy: ``cosmos3.common.inference.sync_distributed_errors()``) pass no device; the flag then
    lives on the current CUDA device as the original's did, or on the CPU without CUDA.
    """
    if not dist.is_initialized():
        yield
        return
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    error_flag = torch.zeros(1, dtype=torch.int32, device=device.type)
    local_error = None
    try:
        yield
    except Exception as e:
        error_flag += 1
        local_error = e
    dist.all_reduce(error_flag, op=dist.ReduceOp.SUM, group=group)
    if error_flag.item() > 0:
        error_code = (
            (local_error.stage, local_error.sample_name)
            if isinstance(local_error, GuardrailBlockedError)
            else (("technical_error", None) if local_error is not None else None)
        )
        error_codes = [None] * dist.get_world_size(group)
        dist.all_gather_object(error_codes, error_code, group=group)
        failures = {code for code in error_codes if code is not None}
        if len(failures) == 1 and next(iter(failures))[0] in {"text_guardrail", "video_guardrail"}:
            code, sample_name = next(iter(failures))
            stage = "text_guardrail" if code == "text_guardrail" else "video_guardrail"
            if isinstance(local_error, GuardrailBlockedError):
                raise local_error
            raise GuardrailBlockedError(
                stage, "Guardrail blocked generation on another GPU rank.", sample_name=sample_name
            )
        if isinstance(local_error, GuardrailBlockedError):
            raise RuntimeError("Generation had inconsistent failures across GPU ranks.") from local_error
        raise local_error if local_error else RuntimeError("A different GPU rank failed.")


def require_matching_inference_mesh(mesh: tuple[int, ...]) -> None:
    """Check the preflight result across ranks before the loader creates mesh collectives."""
    if dist.is_initialized() and dist.get_world_size() > 1:
        meshes: list[tuple[int, ...] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(meshes, mesh)
        if any(other != mesh for other in meshes):
            raise ValueError(f"Distributed inference preflight selected different parallelism degrees: {meshes}.")


@dataclass
class GuardrailRunners:
    """The text and video guardrail runners of a standalone run, built from the original presets."""

    text: GuardrailRunner
    video: GuardrailRunner

    @classmethod
    def create(cls, *, offload_guardrail_models: bool) -> GuardrailRunners:
        """Load the guardrail models: Blocklist + Qwen3Guard for text, RetinaFace face blur for video."""
        from cosmos_framework.inference.services.guardrails import presets

        return cls(
            text=presets.create_text_guardrail_runner(offload_model_to_cpu=offload_guardrail_models),
            video=presets.create_video_guardrail_runner(offload_model_to_cpu=offload_guardrail_models),
        )


def _run_text_guardrail(guardrails: GuardrailRunners | None, name: str, prompt: str) -> None:
    if guardrails is None:
        return
    is_safe, message = guardrails.text.run_safety_check(prompt)
    if is_safe:
        return
    log.critical(f"GUARDRAIL BLOCKED: {message}")
    raise GuardrailBlockedError("text_guardrail", f"Guardrail blocked prompt '{name}'", sample_name=name)


def _run_video_guardrail(guardrails: GuardrailRunners | None, name: str, video_cthw: torch.Tensor) -> torch.Tensor:
    if guardrails is None:
        return video_cthw
    frames_thwc = (video_cthw * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 3, 0).detach().cpu().numpy()
    is_safe, message = guardrails.video.run_safety_check(frames_thwc)
    if not is_safe:
        log.critical(f"GUARDRAIL BLOCKED: {message}")
        raise GuardrailBlockedError("video_guardrail", f"Guardrail blocked video '{name}': {message}", sample_name=name)
    # RetinaFace should not autotune convolutions per frame size. Keep the generator's setting outside postprocessing.
    previous = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = False
        frames_thwc = guardrails.video.postprocess(frames_thwc)
    finally:
        torch.backends.cudnn.benchmark = previous
    return (torch.from_numpy(frames_thwc).float().permute(3, 0, 1, 2) / 255.0).to(
        video_cthw.device, dtype=video_cthw.dtype
    )


def _rank_world_size() -> tuple[int, int]:
    if "WORLD_SIZE" in os.environ:
        return get_rank(), get_world_size()
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return get_rank(), 0


def _codec_geometry(sample_overrides: Any, model_resolution: Any) -> tuple[str | None, str | None, str]:
    """The VAE compile geometry a run records: (sample resolution, sample aspect ratio, model resolution).

    One definition for the lazy file-request load (``_run``) and the eager resident load (``load_published``), so both
    record the same tuple and the ``RECONFIGURED_CODEC_MESSAGE`` check compares like with like.
    """
    return (
        None if sample_overrides is None else sample_overrides.resolution,
        None if sample_overrides is None else sample_overrides.aspect_ratio,
        str(model_resolution),
    )


def _supplied_action_cameras(batch: list[OmniSampleArgs], data: dict[str, Any]) -> list[tuple[int, int] | None]:
    """Return the separate-camera layout for each action sample, shared by the writer and decoder."""
    flags = data.get("enable_per_camera_vae_encoding")
    if flags is None or not any(sample.model_mode.is_action for sample in batch):
        return [None] * len(batch)
    if isinstance(flags, torch.Tensor):
        flags = flags.flatten().tolist()
    if not isinstance(flags, (tuple, list)):
        flags = [flags] * len(batch)
    views = read_positive_int_metadata(data, "sample_n_views", len(batch))
    frames = read_positive_int_metadata(data, "num_video_frames_per_view", len(batch))
    if views is None or frames is None:
        if any(flags):
            raise ValueError("Separate action cameras require sample_n_views and num_video_frames_per_view.")
        return [None] * len(batch)
    return [
        (v, f) if enabled and sample.model_mode.is_action else None
        for sample, enabled, v, f in zip(batch, flags, views, frames, strict=True)
    ]


def _is_standard_inference(sample: OmniSampleArgs) -> bool:
    """Only plain image/video generation has a verified single-device timing boundary per rank."""
    return (
        sample.model_mode in (ModelMode.TEXT2IMAGE, ModelMode.TEXT2VIDEO, ModelMode.IMAGE2VIDEO)
        and not sample.autoregressive
        and sample.multiview is None
        and sample.lidar is None
        and sample.camera_trajectory is None
        and sample.edited_first_frame_path is None
        and sample.editing_instruction is None
        and sample.lr_vision_path is None
        and sample.sound_path is None
        and not sample.enable_sound
        and not sample.native_prompt_upsampling
        and sample.vision_tokenizer_resolution is None
        and not control_requests.transfer_hints(sample)
    )


class Inferencer:
    """Run standalone requests or adopt a trainer's existing executor by reference."""

    inference_context: Callable[[torch.device, bool], contextlib.AbstractContextManager[None]] | None = None
    """Optional per-device measurement scope; the bool marks qualified eager image/video inference.

    Warmup never enters this scope. Unsupported paths enter once with False around
    the full pass, so observers can report unavailable coverage instead of zero.
    The callback owns device synchronization; it must not introduce collectives.
    """

    transfer_output_video_chunk_callback: Callable[[torch.Tensor], None] | None = None
    """Optional output-rank callback for decoded Transfer chunks in ``[-1, 1]`` (legacy inference.py:3163); the batched
    streaming Transfer batches (``condition_stream_encode``) deliver their ``[B,C,T,H,W]`` chunks to it."""

    def __init__(
        self,
        checkpoint_path: str | Path = "nvidia/Cosmos3-Nano",
        *,
        revision: str | None = None,
        device: str = "cuda",
        local_files_only: bool = False,
        executor: InferenceExecutionPort | None = None,
        parallelism_preset: ParallelismPreset = "latency",
        dp_shard_size: int = 0,
        cp_size: int = 0,
        cfgp_size: int = 0,
        ep_size: int = 1,
        fsdp_separate_reasoner_mlp: bool = False,
        moe_backend: MoEBackendChoice | None = None,
        sampler: Literal["unipc", "edm"] = "unipc",
        use_torch_compile: bool = True,
        use_cuda_graphs: bool = False,
        cuda_graph_scope: CudaGraphScope = "block",
        compiled_region: CompiledRegion = "all",
        compile_dynamic: bool = True,
    ) -> None:
        validate_sampler(sampler)
        validate_compile_switches(cuda_graph_scope, compiled_region)
        self.sampler = sampler
        self.checkpoint_path = checkpoint_path
        self.revision = revision
        self.device = device
        self.local_files_only = local_files_only
        self.executor = executor
        self._executor_supplied = executor is not None
        self._cold_snapshot: DiffusersSnapshot | None = None  # the published snapshot read before the first load
        self._loaded_codec_settings = None
        self.guardrails = None
        self._guardrail_options = None
        self.parallelism_preset: ParallelismPreset = parallelism_preset
        self.dp_shard_size = dp_shard_size
        self.cp_size = cp_size
        self.cfgp_size = cfgp_size
        self.ep_size = ep_size
        self.fsdp_separate_reasoner_mlp = fsdp_separate_reasoner_mlp
        self.moe_backend: MoEBackendChoice | None = moe_backend
        self.use_torch_compile = use_torch_compile
        self.use_cuda_graphs = use_cuda_graphs
        self.cuda_graph_scope = cuda_graph_scope
        self.compiled_region = compiled_region
        self.compile_dynamic = compile_dynamic
        self._timer = None
        self._timer_context = []
        # Optional neutral hook: a factory returning a context manager for each INFERENCE_ACTIVE_SCOPES entry. The
        # framework does not know the caller; the caller owns timing, synchronization and aggregation.
        self.active_scope: Callable[[str], AbstractContextManager[Any]] | None = None
        self._benchmark_warmup = 0
        self._config_view: InferenceConfigView | None = None
        self._active_view: InferenceConfigView | None = None
        self._setup_args: OmniSetupArgs | OmniSetupOverrides | None = None
        self.ar_post_saturation_mode: ARPostSaturationMode = "default"
        self.attention_io_layout: AttentionIOLayout = "sequence_sharded"
        # the public --kv-cache-inference-size / --attention-sink-size switches (None: the checkpoint's values)
        self.kv_cache_inference_size: int | None = None
        self.attention_sink_size: int | None = None

    @classmethod
    def from_executor(
        cls, executor: InferenceExecutionPort, *, config_view: InferenceConfigView | None = None
    ) -> Inferencer:
        """Adopt an existing executor without loading weights or changing its config."""
        instance = cls(executor=executor, device=str(executor.device))
        instance._config_view = config_view
        return instance

    def _view(self) -> InferenceConfigView:
        if self._active_view is not None:
            return self._active_view
        snapshot = getattr(self.executor, "snapshot", None)
        if snapshot is None and self.executor is None:
            if self._cold_snapshot is None:
                self._cold_snapshot = DiffusersSnapshot.from_pretrained(
                    resolve_public_model(self.checkpoint_path),
                    revision=self.revision,
                    local_files_only=self.local_files_only,
                )
            snapshot = self._cold_snapshot
        if snapshot is not None:
            return self._with_causal_cache_setup(_request_view(snapshot, None))
        if self._config_view is not None:
            return self._config_view
        raise ValueError("An existing training executor uses generate/generate_batch, not standalone file requests.")

    @property
    def per_view_captions(self) -> bool:
        """Whether the checkpoint expects a separate caption for each camera."""
        return multiview_entries.uses_per_view_captions(self._view())

    @property
    def generation_geometry_captions(self) -> bool:
        """Whether RGB generation was trained with pose, sampled-rig and camera-role headers."""
        return self.per_view_captions and self._view().get("generation_geometry_captions", False)

    def _snapshot_metadata(self) -> Any:
        """The published snapshot's root config (the Auto caption task lives there, not in the projected view), from
        the loaded executor or from the snapshot read before the first load."""
        view = self._view()  # reads the cold snapshot when no executor is loaded yet
        del view
        snapshot = getattr(self.executor, "snapshot", None) or self._cold_snapshot
        return getattr(snapshot, "config", None)

    def _repository_id(self) -> str | None:
        """The Hub repository the checkpoint was named by, for the Auto identification by official repository ID."""
        source = self.checkpoint_path
        if isinstance(source, Path) or Path(str(source)).expanduser().exists():
            return None
        return str(resolve_public_model(source))

    @property
    def settings(self) -> Any:
        """Model defaults used to resolve requests; this property cannot be assigned.

        Cold (before the first load) and resident executors derive the Auto camera clock from the same snapshot
        metadata and repository ID, so ``build_sample`` admits the same requests on both paths.
        """
        return request_settings(self._view(), repository=self._repository_id(), metadata=self._snapshot_metadata())

    def build_sample(self, request: OmniSampleOverrides) -> OmniSampleArgs:
        """Validate and resolve an already-downloaded request using this model's admission rules.

        Dataset adapters own their input downloads and output directories. This entry
        preserves those paths while applying the same request and resolved-default
        checks as file-based generation, before ``generate_prepared_batch``.
        """
        view = self._view()
        # The same settings the file-based route resolves against, Auto camera clock included (auto_fps.request_settings).
        settings = self.settings
        student = self._student_for_view(view)
        request = request.model_copy(deep=True)
        _validate_request(
            request,
            settings,
            allow_autoregressive=student is not None,
            allow_joint_lidar=ar_requests.joint_lidar_admitted(student),
            allow_joint_sensors=joint_sensor_requests.snapshot_joint_sensor_codecs(view["model"]["config"]),
        )
        return _build_sample(request, settings, allow_autoregressive=student is not None)

    def _replica_layout(
        self,
        *,
        rank: int | None = None,
        world_size: int | None = None,
        cp_size: int | None = None,
        cfgp_size: int | None = None,
    ) -> tuple[int, int, bool]:
        if rank is None or world_size is None:
            rank, world_size = _rank_world_size()
        dims = getattr(getattr(self.executor, "pipeline", None), "parallel_dims", None)
        if dims is not None:
            replica_size = dims.cp_size * dims.cfgp_size
            if world_size > 1 and world_size % replica_size != 0:
                raise ValueError(
                    f"cp_size({dims.cp_size}) * cfgp_size({dims.cfgp_size}) of the supplied "
                    f"executor must divide WORLD_SIZE({world_size})"
                )
            if not shard_groups_respect_replicas(dims.dp_shard, dims.cp_size, dims.cfgp_size):
                raise ValueError(
                    shard_group_rule_message(dims.dp_shard, dims.cp_size, dims.cfgp_size, " of the supplied executor")
                )
        else:
            if cp_size is None or cfgp_size is None:
                _, cp_size, cfgp_size = _resolve_parallelism(
                    checkpoint_path=self.checkpoint_path,
                    parallelism_preset=self.parallelism_preset,
                    dp_shard_size=self.dp_shard_size,
                    cp_size=self.cp_size,
                    cfgp_size=self.cfgp_size,
                    ep_size=self.ep_size,
                    model_memory_bytes=_model_memory_bytes(self.checkpoint_path),
                    world_size=world_size,
                )
            replica_size = cp_size * cfgp_size
        return replica_layout(rank, world_size, replica_size)

    @property
    def num_replicas(self) -> int:
        """Number of inference replicas in the existing executor's mesh."""
        return self._replica_layout()[1]

    @property
    def is_writer(self) -> bool:
        """Whether this rank is the output writer of its inference replica."""
        return self._replica_layout()[2]

    def _plan_batches(
        self,
        samples: list[OmniSampleArgs],
        settings: Any,
        *,
        replica_id: int,
        num_replicas: int,
        max_model_len: int | None,
        max_num_seqs: int | None,
        batch_key: Callable[[OmniSampleArgs], object | None] | None = None,
    ) -> list[list[OmniSampleArgs]]:
        batches = plan_replica_batches(
            samples,
            replica_id=replica_id,
            num_replicas=num_replicas,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            settings=settings,
            prompt_port=SimpleNamespace(input_caption_key=settings.input_caption_key),
            **({} if batch_key is None else {"batch_key": batch_key}),
        )
        return batches

    def _pad_batches(
        self, batches: list[list[OmniSampleArgs]], samples: list[OmniSampleArgs], num_replicas: int
    ) -> None:
        # Validate every rank's plan under sync_distributed_errors before entering this collective.
        if samples and num_replicas > 1 and dist.is_initialized():
            count = torch.tensor([len(batches)], dtype=torch.int64, device=torch.device(self.device))
            dist.all_reduce(count, op=dist.ReduceOp.MAX)
            batches.extend(padding_batches(samples[0], int(count.item()) - len(batches)))

    def iter_batches(
        self,
        requests: Sequence[OmniSampleArgs],
        *,
        max_model_len: int | None = None,
        max_num_seqs: int | None = 1,
    ) -> Iterator[tuple[list[OmniSampleArgs], dict[str, Any]]]:
        """Yield replica-sharded raw batches for direct model consumers such as MoE metrics.

        Requests are already resolved with ``settings``. Every rank enters this iterator,
        including non-writers and ranks whose last batches are collective padding.
        Single-view Transfer and joint sensor batches carry no raw data (``{}``). Their generation arms load their
        own control media. Multiview chunk receivers use ``generate_requests`` rather than the raw-batch path.
        """
        settings = self.settings
        replica_id, num_replicas, writer = self._replica_layout()
        device = torch.device(self.device)
        with sync_distributed_errors(device):
            samples = _finalize_sample_args_list(requests)
            batches = self._plan_batches(
                samples,
                settings,
                replica_id=replica_id,
                num_replicas=num_replicas,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
            )
        self._pad_batches(batches, samples, num_replicas)
        executor = self.executor if self.executor is not None else SimpleNamespace(device=device)
        prompt_port = SimpleNamespace(input_caption_key=settings.input_caption_key)
        for batch in batches:
            if _is_single_view_transfer(batch[0]):
                yield batch, {}
                continue
            with sync_distributed_errors(device):
                prepared = self._prepare_batch(
                    batch,
                    executor,
                    settings,
                    prompt_port,
                    writer=writer,
                    padding=batch[0].output_dir is None,
                    collect_data=True,
                )
                data_batch = (
                    {}
                    if any(job is not None for job in prepared["joint_sensor_jobs"])
                    else _merge_data_batches(prepared["data_batches"])
                )
            yield batch, data_batch

    def sample_data(self, sample_args: OmniSampleArgs) -> dict[str, Any]:
        """Prepare one built sample's raw batch without expanding its output directory.

        Uses the same preprocessing and placeholder RNG draws as run/iter_batches;
        serving callers pair this with generate_prepared_batch.
        """
        if _is_single_view_transfer(sample_args):
            return {}
        settings = self.settings
        device = torch.device(self.device)
        executor = self.executor if self.executor is not None else SimpleNamespace(device=device)
        with sync_distributed_errors(device):
            prepared = self._prepare_batch(
                [sample_args],
                executor,
                settings,
                SimpleNamespace(input_caption_key=settings.input_caption_key),
                writer=self.is_writer,
                padding=sample_args.output_dir is None,
                collect_data=True,
            )
        return {} if any(job is not None for job in prepared["joint_sensor_jobs"]) else prepared["data_batches"][0]

    def generate(self, prompts: Sequence[str], **kwargs: Any) -> list[torch.Tensor]:
        """Sample through the existing executor, preserving its training state."""
        if self.executor is None:
            raise RuntimeError("In-memory generation requires Inferencer.from_executor(executor).")
        kwargs.update(distilled_sampling_options(self.executor))
        return self.executor.generate(prompts, **kwargs)

    def generate_batch(
        self,
        data_batch: Mapping[str, Any],
        *,
        mode: str,
        seed: Sequence[int],
        height: int,
        width: int,
        num_frames: int,
        fps: float,
        caption_key: str = "ai_caption",
        conditioning_key: str | None = None,
        **kwargs: Any,
    ) -> list[torch.Tensor]:
        """Adapt a training batch to vision sampling without mutating the batch."""
        request = prepare_vision_batch(
            data_batch,
            mode=mode,
            count=len(seed),
            height=height,
            width=width,
            num_frames=num_frames,
            caption_key=caption_key,
            conditioning_key=conditioning_key,
        )
        return self.generate(**request, seed=seed, height=height, width=width, num_frames=num_frames, fps=fps, **kwargs)

    @torch.no_grad()
    def generate_prepared_batch(
        self,
        sample_args_list: Sequence[OmniSampleArgs],
        data_batch: dict[str, Any] | None = None,
        *,
        save_outputs: bool = True,
        **run_options: Any,
    ) -> list[SampleOutputs]:
        """Generate a caller-owned batch without rebuilding samples or expanding output paths.

        When data_batch is omitted, inference prepares inputs and caption files
        through the same path as file-based requests.

        All participating ranks call this boundary together. Generation exceptions
        propagate to the resident caller, as on the legacy direct batch entry.
        """
        if not sample_args_list:
            return []
        samples = list(sample_args_list)
        assert all(sample.num_outputs == 1 for sample in samples), "num_outputs must be 1"
        options: dict[str, Any] = {}
        if self._setup_args is not None:
            for name in (
                "keep_going",
                "skip_invalid_samples",
                "guardrails",
                "offload_guardrail_models",
                "max_model_len",
                "max_num_seqs",
                "use_batched_cfg",
                "use_vae_decode_compile",
                "use_vae_encode_compile",
                "use_taehv_super_decoder",
                "use_separate_pipeline_vision_decode_gpu",
                "debug",
                "profile",
                "benchmark",
                "warmup",
                "num_iterations",
                "diffusion_cache",
                "diffusion_cache_thresh",
                "diffusion_cache_residual_order",
                "diffusion_cache_max_consecutive_cached",
            ):
                options[name] = getattr(self._setup_args, name)
        if self._setup_args is not None and getattr(self._setup_args, "sample_overrides", None) is not None:
            # The resident caller's resolved geometry: the codec settings recorded by load_published() are computed from
            # it, and _run compares them against this call's geometry.
            options.setdefault("sample_overrides", self._setup_args.sample_overrides)
        options.update(run_options)
        root = self._setup_args.output_dir if self._setup_args is not None else None
        if root is None:
            # Padding ranks still enter generation; the existing padding/writer policy suppresses their writes.
            root = next((sample.output_dir.parent for sample in samples if sample.output_dir is not None), Path("."))
        return self._run(
            [], root, _resolved_batch=(samples, data_batch), _save_prepared_outputs=save_outputs, **options
        )

    def _prepare_supplied_batch(
        self,
        batch: list[OmniSampleArgs],
        data_batch: dict[str, Any],
        executor: Any,
    ) -> dict[str, Any]:
        """Describe the existing raw batch; leave pixels, camera fields and formatted prompts with their owner."""
        pipeline = getattr(executor, "pipeline", executor)
        data = _finalize_data_batch(data_batch, batch_size=len(batch), model=pipeline)
        captions = data[pipeline.input_caption_key]
        negatives = data.get("neg_" + pipeline.input_caption_key)
        images: list[torch.Tensor | None] = []
        for index, sample in enumerate(batch):
            image = None
            # legacy: inference.py:get_sample_data (a51298a600c) -- an LR-to-HR sample's vision items are [LR, HR] and
            # its image2video source image is not part of the HR pass.
            if sample.condition_frame_indexes_vision and not is_lr_to_high_resolution_request(
                sample, getattr(pipeline, "config", None)
            ):
                media = supplied_sample_media(data[pipeline.input_video_key][index])
                if media.ndim == 5:
                    media = media[0]
                image = media[:, 0] if sample.condition_vision_mode == ConditionVisionMode.IMAGE else media
                if image.dtype == torch.uint8:
                    image = image.float() / 127.5 - 1.0
            images.append(image)
        count = len(batch)
        heights = [sample.vision_size[1] for sample in batch]
        widths = [sample.vision_size[0] for sample in batch]
        for index, sample in enumerate(batch):
            if sample.model_mode.is_action:
                # Dataset transforms own the camera canvas and reflection padding.
                # Request defaults describe standalone inputs, not this supplied batch.
                if data.get("image_size") is not None:
                    sizes = torch.as_tensor(data["image_size"][index]).reshape(-1, 4)
                    if not torch.equal(sizes, sizes[:1].expand_as(sizes)):
                        raise ValueError("Supplied action cameras must share the same image_size for decoding.")
                    heights[index], widths[index] = action_requests.content_geometry(
                        sizes[0],
                        int(self.settings.tokenizer.spatial_compression_factor),
                    )
                else:
                    media = supplied_sample_media(data[pipeline.input_video_key][index])
                    heights[index], widths[index] = media.shape[-2:]
        output_frames = [
            sample.num_frames if layout is None else layout[0] * layout[1]
            for sample, layout in zip(batch, _supplied_action_cameras(batch, data), strict=True)
        ]
        # legacy: inference.py:4335-4434 -- an autoregressive sample's supplied forward_dynamics / camera-geometry batch
        # runs the loop as the caller built it (ar_dispatch); every other supplied batch keeps the description below.
        supplied_ar = (
            ar_requests.supplied_ar_batch(batch[0], data, input_video_key=pipeline.input_video_key)
            if count == 1
            else None
        )
        return {
            "heights": heights,
            "widths": widths,
            "frames": output_frames,
            "fps_values": [sample.fps for sample in batch],
            "images": images,
            "plans": [list(sample.condition_frame_indexes_vision) for sample in batch],
            "indexes": [list(sample.condition_frame_indexes_vision) for sample in batch],
            "sources": [],
            "seeds": [sample.seed if sample.seed is not None else _fallback_seed(sample) for sample in batch],
            "caption_lists": [[captions[index]] for index in range(count)],
            "model_caption_lists": [[captions[index]] for index in range(count)],
            "negative_lists": [None if negatives is None else [negatives[index]] for index in range(count)],
            "system_prompts": [sample.system_prompt for sample in batch],
            "action_batches": [],
            "shared_positions": False,
            "action_inputs": [] if supplied_ar is None else [supplied_ar],
            "sound_inputs_list": sound_requests.sound_inputs_from_batch(batch, data),
            "control_entries": [None] * count,
            "transfer_jobs": [None] * count,
            "multiview_samples": [None] * count,
            "joint_sensor_jobs": [None] * count,
            "audio_info": sound_requests.get_audio_tokenizer_info(pipeline),
            "data_batches": [data],
            "supplied_data": data,
        }

    def _generate_supplied_batch(
        self,
        batch: list[OmniSampleArgs],
        data_batch: dict[str, Any],
        *,
        use_batched_cfg: bool,
        upsample_task: str | None,
        decode_vision: bool = True,
    ) -> Any:
        """Delegate raw tensors to the existing executor, then use the same live pipeline decoder."""
        executor = self.executor
        assert executor is not None
        pipeline: Any = getattr(executor, "pipeline", executor)
        sample = batch[0]
        options = dict(
            guidance=sample.guidance,
            guidance_interval=sample.guidance_interval,
            num_steps=sample.num_steps,
            shift=sample.shift,
            sigma_max=sample.sigma_max,
            normalize_cfg=sample.normalize_cfg,
            use_batched_cfg=use_batched_cfg,
            seed=[item.seed if item.seed is not None else _fallback_seed(item) for item in batch],
            n_sample=len(batch),
            has_negative_prompt="neg_" + pipeline.input_caption_key in data_batch,
            upsample_task=upsample_task,
            upsample_max_new_tokens=sample.prompt_upsampler_max_tokens,
            upsample_temperature=sample.prompt_upsampler_temperature,
            upsample_top_k=sample.prompt_upsampler_top_k,
            upsample_top_p=sample.prompt_upsampler_top_p,
            upsample_repetition_penalty=sample.prompt_upsampler_repetition_penalty,
            upsample_presence_penalty=sample.prompt_upsampler_presence_penalty,
            upsample_seed=sample.prompt_upsampler_seed,
        )
        options.update(distilled_sampling_options(executor))
        sampling_scope = getattr(executor, "_sampling_scope", None)
        with sampling_scope() if sampling_scope is not None else contextlib.nullcontext():
            outputs = getattr(executor, "generate_samples_from_batch")(data_batch, **options)
            if not decode_vision or sample.model_mode == ModelMode.POLICY:
                return outputs
            decoded = []
            layouts = _supplied_action_cameras(batch, data_batch)
            for latent, layout in zip(outputs["vision"], layouts, strict=True):
                if layout is None:
                    decoded.append(pipeline.decode(latent))
                    continue
                output_range = decoded_vision_range(pipeline)
                video = multiview_outputs.decode_camera_major(
                    pipeline.decode,
                    latent,
                    num_views=layout[0],
                    frames_per_view=layout[1],
                    output_range=output_range,
                )
                # decode_camera_major normalizes to [0,1]. Restore the ordinary writer's declared range.
                decoded.append(video * 2 - 1 if output_range == "[-1,1]" else video)
            return {**outputs, "vision": decoded}

    def _get_timer(self, func_name: str) -> Any:
        active_scope = self.active_scope if func_name in INFERENCE_ACTIVE_SCOPES else None
        if self._timer is None:
            return contextlib.nullcontext() if active_scope is None else active_scope(func_name)
        timer_name = f"[{'.'.join(self._timer_context)}] {func_name}" if self._timer_context else func_name
        if active_scope is None:
            return self._timer(timer_name)
        return self._timed_active_scope(func_name, timer_name, active_scope)

    def _get_benchmark_timer(self, func_name: str) -> Any:
        """The benchmark timer of ``func_name`` without the inference-active scope."""
        if self._timer is None:
            return contextlib.nullcontext()
        return self._timer(f"[{'.'.join(self._timer_context)}] {func_name}" if self._timer_context else func_name)

    def _active_inference(self, func_name: str = "OmniMoTModel.generate_samples_from_batch") -> Any:
        """The inference-active scope alone, a no-op when no caller set ``active_scope``."""
        if self.active_scope is None:
            return contextlib.nullcontext()
        return self.active_scope(func_name)

    @contextmanager
    def _timed_active_scope(
        self, func_name: str, timer_name: str, active_scope: Callable[[str], AbstractContextManager[Any]]
    ) -> Iterator[None]:
        with active_scope(func_name), self._timer(timer_name):
            yield

    def _record_timer_result(self, func_name: str, duration_s: float) -> None:
        """Record a benchmark result that cannot be expressed as one lexical context (legacy common/inference.py:274)."""
        if self._timer is not None:
            if self._timer_context:
                context = ".".join(self._timer_context)
                func_name = f"[{context}] {func_name}"
            self._timer.results.setdefault(func_name, []).append(duration_s)

    @staticmethod
    def _synchronize_interactive_timing_devices() -> None:
        """Wait for inference (and decode) at the interactive timing boundaries (legacy inference.py:3851). The route's
        writer copies every decoded chunk to the host before asking for the next frame, so the separate-VAE-GPU stream
        legacy synchronized here is already drained when the barrier runs."""
        torch.cuda.synchronize()

    def get_timer_results(self) -> dict[str, Any] | None:
        if self._timer is None:
            return None
        average = {}
        for key, values in self._timer.results.items():
            if self._benchmark_warmup == 0 and not key.startswith("[warmup]") and len(values) > 1:
                values = values[1:]
            average[key] = sum(values) / len(values)
        return {"all": self._timer.results, "average": average}

    @torch.no_grad()
    def _generate_reasoner_text(
        self,
        sample: OmniSampleArgs,
        *,
        guardrails: GuardrailRunners | None = None,
        writer: bool = True,
        media: tuple[Any, Any] = (None, None),
        prompt: str | None = None,
    ) -> SampleOutputs | None:
        executor = self.executor
        assert executor is not None
        # A standalone reasoner request runs no denoiser or VAE; its text generation has no FLOP estimator, so the total
        # is unavailable rather than an idle 0.0 (the prompt upsampler declares its text generation the same way).
        record_uncounted_work("reasoner_text", "standalone reasoner text generation has no FLOP estimator")
        pipeline = _reasoner_pipeline(executor)
        if prompt is None:
            prompt = sample.prompt
        image, video = media
        if image is not None or video is not None:
            # legacy: packages/cosmos3/cosmos3/inference.py:_generate_reasoner_batch (one medium, no system prompt)
            with self._active_inference():
                text = generate_reasoner_text(
                    pipeline,
                    [prompt],
                    max_new_tokens=sample.max_new_tokens,
                    images=None if image is None else [image],
                    videos=None if video is None else [video],
                    do_sample=sample.do_sample,
                    temperature=sample.temperature,
                    top_k=sample.top_k,
                    top_p=sample.top_p,
                    repetition_penalty=sample.repetition_penalty,
                    presence_penalty=sample.presence_penalty,
                    seed=sample.seed,
                )[0]
            return self._reasoner_outputs(sample, text, guardrails=guardrails, writer=writer)
        prompt_ids = pipeline.tokenize_caption(prompt, system_prompt=sample.system_prompt)
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=executor.device)
        eos_token_id = pipeline.special_tokens.get("eos_token_id")
        pad_token_id = getattr(pipeline.text_tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = eos_token_id
        with self._active_inference():
            generated = pipeline.net.generate_reasoner_text(
                input_ids=input_ids,
                max_new_tokens=sample.max_new_tokens,
                eos_token_id=int(eos_token_id) if eos_token_id is not None else None,
                pad_token_id=int(pad_token_id) if pad_token_id is not None else None,
                do_sample=sample.do_sample,
                temperature=sample.temperature if sample.temperature is not None else 1.0,
                top_k=sample.top_k,
                top_p=sample.top_p,
                repetition_penalty=sample.repetition_penalty,
                presence_penalty=sample.presence_penalty,
                seed=sample.seed,
                return_only_new_tokens=True,
            )
        text = pipeline.text_tokenizer.decode(generated[0].tolist(), skip_special_tokens=True).strip() or prompt
        return self._reasoner_outputs(sample, text, guardrails=guardrails, writer=writer)

    def _reasoner_outputs(
        self, sample: OmniSampleArgs, text: str, *, guardrails: GuardrailRunners | None, writer: bool
    ) -> SampleOutputs | None:
        if not writer:
            return None
        _run_text_guardrail(guardrails, str(sample.output_dir), text)
        path = sample.output_dir / "reasoner_text.txt"
        path.write_text(text)
        return SampleOutputs(
            args=sample.model_dump(mode="json"), outputs=[SampleOutput(content={"reasoner_text": text}, files=[path])]
        )

    def _prepare_batch(
        self,
        batch: list[OmniSampleArgs],
        executor: Any,
        settings: Any,
        prompt_port: Any,
        *,
        writer: bool,
        padding: bool,
        debug: bool = False,
        saving: bool = False,
        guardrail_runners: GuardrailRunners | None = None,
        collect_data: bool = False,
        supplied_data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The shared per-batch preprocessing; collect raw data only for batch consumers."""
        if supplied_data is not None and not any(
            sample.model_mode == ModelMode.REASONER
            or sample.multiview is not None
            or control_requests.transfer_hints(sample)
            for sample in batch
        ):
            return self._prepare_supplied_batch(batch, supplied_data, executor)
        reasoner = batch[0].model_mode == ModelMode.REASONER
        data_batches: list[dict[str, Any]] = []
        heights, widths, frames, fps_values, images, plans = [], [], [], [], [], []
        indexes, sources, seeds, caption_lists, model_caption_lists = [], [], [], [], []
        negative_lists, system_prompts, action_batches, shared_positions = [], [], [], False
        action_inputs: list[Any] = []  # the action arm's ActionSampleInputs per action sample (T4b hand-off)
        sound_inputs_list: list[Any] = []
        control_entries: list[dict[str, Any] | None] = []
        transfer_jobs: list[tuple[Any, Any, int] | None] = []
        joint_sensor_jobs: list[OmniSampleArgs | None] = []
        multiview_samples: list[multiview_entries.MultiviewEntries | None] = []
        reasoner_media: list[tuple[Any, Any]] = []  # the reasoner sample's (image, video) medium
        reasoner_prompts: list[str] = []
        upsampling_images: list[Any] = []  # the native I2V prompt upsampler's image per sample
        audio_info = sound_requests.get_audio_tokenizer_info(getattr(executor, "pipeline", executor))
        high_resolution_minimum_tokens = 0
        explicit_tokenizer: Any = None
        for sample in batch:
            media, sound_inputs, placeholder, control_entry, transfer_job = None, None, None, None, None
            joint_sensor_job: OmniSampleArgs | None = None
            edited_first_frame = None
            prompt_upsampling_image = None
            entries = None  # the multiview sample's entries (multiview_entries.MultiviewEntries)
            sample_fps = sample.fps
            if reasoner:
                if supplied_data is not None:
                    # legacy: packages/cosmos3/cosmos3/inference.py:_generate_reasoner_batch -- the caller's batch
                    # carries the prompt and the in-memory medium ("reasoner_videos" is optional there)
                    index = len(reasoner_media)
                    reasoner_prompt = supplied_data[prompt_port.input_caption_key][index]
                    reasoner_image = supplied_data["reasoner_images"][index]
                    reasoner_videos = supplied_data.get("reasoner_videos")
                    reasoner_video = None if reasoner_videos is None else reasoner_videos[index]
                else:
                    # legacy: packages/cosmos3/cosmos3/inference.py:_get_reasoner_sample_data
                    reasoner_prompt = sample.prompt
                    reasoner_image, reasoner_video = load_reasoner_media(sample)
                reasoner_media.append((reasoner_image, reasoner_video))
                reasoner_prompts.append(reasoner_prompt)
                reasoner_data = {
                    prompt_port.input_caption_key: [reasoner_prompt],
                    "reasoner_images": [reasoner_image],
                    "reasoner_videos": [reasoner_video],
                }
                if collect_data:
                    data_batches.append(reasoner_data)
                if debug and saving:
                    save_data(reasoner_data, output_dir=sample.output_dir, output_name="sample_data")
                if writer and not padding:
                    _run_text_guardrail(guardrail_runners, str(sample.output_dir), reasoner_prompt)
                continue
            camera_inputs = None
            # tracked change follow-up 3b-cam: legacy inference.py:2421-2449 builds the camera-trajectory batch before the
            # action arm, whatever the model_mode; it is the action arm's batch from there on, on the autoregressive
            # loop and on the one-shot sampler (:3899) alike
            camera_inputs = _camera_trajectory_inputs(
                sample, settings, prompt_port, device=executor.device, dump=debug and saving
            )
            if sample.multiview is None and control_requests.transfer_hints(sample):
                # legacy inference.py:4252-4261: the Transfer dispatch precedes both samplers and never reads the batch
                camera_inputs = None
            if sample.model_mode.is_action or camera_inputs is not None:
                inputs = camera_inputs or action_requests.action_sample_inputs(
                    sample, settings, prompt_port, device=executor.device
                )
                height, width, num_frames = inputs.height, inputs.width, inputs.num_frames
                image, editing_source, plan_indexes = None, None, []
                if camera_inputs is not None and not sample.autoregressive:
                    # legacy inference.py:999-1100: the one-shot sampler resolves the native upsampling task from the
                    # batch's plan (a conditioned first frame without an upsampling image is refused there)
                    plan_indexes = list(inputs.batch["sequence_plan"][0].condition_frame_indexes_vision)
                prompt_args, system_prompt, prompt_data = (
                    sample,
                    sample.system_prompt,
                    inputs.prompt_data,
                )
                action_batches.append(inputs.batch)
                if collect_data:
                    data_batches.append(inputs.batch)
                action_inputs.append(inputs)
                if debug and saving and camera_inputs is None:
                    action_outputs.save_action_sample_data(inputs.batch, sample.output_dir, inputs.input_video_key)
            elif joint_sensor_requests.joint_mode_name(sample) is not None and (
                not is_causal_multiview_config(settings) or sample.radar is not None
            ):
                # row 14 (retirement map item 3a): legacy inference.py:3999-4024 dispatches a bidirectional joint camera + range-sensor
                # sample before the multiview path; its sampler loads the camera and sensor media itself (transfer.py
                # generate_joint_cam_*_sample), so the batch carries only the sample's geometry and prompt here. The causal
                # camera + LiDAR sample keeps the multiview arm below (T4d J4).
                # Causal radar reuses these media/decoding owners and selects the
                # stage-1 replay sampler in joint_sensor_transfer._generate.
                joint_sensor_job = sample
                width, height = sample.vision_size
                num_frames = sample.num_frames
                prompt_args, system_prompt = sample, sample.system_prompt
                image, editing_source, plan_indexes = None, None, []
                indexes.append(plan_indexes)
            elif sample.multiview is not None:
                # legacy inference.py:4018-4037: a multiview sample (a singleton batch) takes the caption-chunk
                # path; chunk 0's items, captions and system prompt become the executor's control= and multiview=
                # entries (multiview_entries; omni_mot_model.py:5204 per-camera encode) and the entries carry the
                # chunk plan the loop below runs for every chunk (A2, section 42.2; chunk 0 only until then, D2).
                entries = multiview_entries.multiview_generation_entries(
                    sample,
                    prompt_port,
                    model_config=settings,
                    per_view_captions=self.per_view_captions,
                    sample_rig_captions=(
                        self.generation_geometry_captions
                        and sample.model_mode == ModelMode.IMAGE2VIDEO
                        and not sample.transfer_hints
                    ),
                    temporal_compression_factor=int(settings.tokenizer.temporal_compression_factor),
                    num_view_embeddings=int(
                        OmegaConf.select(settings, "diffusion_expert_config.num_view_embeddings", default=0) or 0
                    ),
                    device=executor.device,
                    causal=is_causal_multiview_config(
                        settings
                    ),  # F14: the SIM dispatch predicate (inference.py:2811-2817)
                    rolling_prompt_policy=OmegaConf.select(settings, "rolling_prompt_policy", default=None),
                )
                control_entry = entries.control
                height, width = entries.inputs.height, entries.inputs.width
                num_frames = entries.inputs.num_frames_per_view  # the executor's per-view frame count
                prompt_data, system_prompt = entries.prompt_data, entries.system_prompt
                image, editing_source, plan_indexes = None, None, []
                indexes.append(plan_indexes)
            elif sample.multiview is None and control_requests.transfer_hints(sample):
                # legacy inference.py:4039 (single-view Transfer only without a multiview block, D-T1-10; the
                # dispatch precedes every other path, so an image2image request with a hint is not an edit) ->
                # legacy transfer.py:1946-2331 (bidirectional): the media stage (T1), the chunk geometry and items
                # (control_chunks, T2), the Transfer system prompt (:894) and the prompt metadata (:2111-2120); no
                # placeholder draws (D-T2-4: get_sample_data returned {}). Chunk 0's entry carries the request's
                # control shape into the executor options; the loop (pipelines/transfer_chunking, T3) rebuilds the
                # entry and the seed per chunk (D-T3-5).
                inputs = control_requests.transfer_sample_inputs(sample)
                tcf = int(settings.tokenizer.temporal_compression_factor)
                geometry = control_chunks.chunk_geometry(
                    inputs.total_frames,
                    sample.num_video_frames_per_chunk,
                    sample.num_conditional_frames,
                    tcf,
                )
                transfer_job = (inputs, geometry, tcf)
                chunk = control_chunks.chunk_items(
                    inputs,
                    chunk_id=0,
                    geometry=geometry,
                    num_first_chunk_conditional_frames=sample.num_first_chunk_conditional_frames,
                    num_conditional_frames=sample.num_conditional_frames,
                    previous_output=None,
                )
                control_entry = control_chunks.control_request_for_chunk(
                    inputs, chunk, sample=sample, temporal_compression_factor=tcf
                )
                height, width, num_frames = inputs.height, inputs.width, geometry.chunk_frames
                prompt_args = control_chunks.transfer_prompt_args(
                    sample, chunk_frames=geometry.chunk_frames, output_fps=inputs.output_fps
                )
                system_prompt = _SYSTEM_PROMPT_TRANSFER
                image, editing_source, plan_indexes = None, None, []
                indexes.append(plan_indexes)
                sample_fps = inputs.output_fps
            elif (sample.model_mode == ModelMode.IMAGE2IMAGE and sample.lr_vision_path is None) or is_video_editing(
                sample.model_mode, sample.editing_instruction
            ):
                # legacy: inference.py:get_sample_data (a51298a600c) -- image2image with a supplied LR is SR, not an edit
                assert sample.vision_path is not None
                if sample.model_mode == ModelMode.IMAGE2IMAGE:
                    source, height, width = load_image_edit_source(
                        Path(sample.vision_path),
                        max_pixels=sample.max_pixels,
                        padding_constant=sample.padding_constant,
                        vision_size=(tuple(sample.vision_size) if sample.resolution and sample.aspect_ratio else None),
                    )
                    prompt_args = sample
                    system_prompt = resolve_image_edit_system_prompt(sample.system_prompt)
                    shared_positions = False
                else:
                    source = load_video_editing_source(
                        Path(sample.vision_path),
                        target_fps=sample.fps,
                        max_num_frames=sample.num_frames,
                        max_pixels=sample.max_pixels,
                        padding_constant=sample.padding_constant,
                    )
                    if source.shape[1] < 2:
                        raise ValueError(
                            "Video editing needs at least two aligned source frames at the requested "
                            f"fps; '{sample.vision_path}' decoded to one frame (the original aborted such "
                            "a sample only after generation, when its written-file check failed)."
                        )
                    if sample.edited_first_frame_path is not None:
                        edited_first_frame = load_conditioning_image(
                            Path(sample.edited_first_frame_path), target_h=source.shape[-2], target_w=source.shape[-1]
                        )
                    prompt_args = sample.model_copy(update={"num_frames": int(source.shape[1])})
                    system_prompt = SYSTEM_PROMPT_VIDEO_EDITING
                    shared_positions = True
                _, num_frames, height, width = source.shape
                image = None
                editing_source = source
                plan_indexes = []
                sources.append(source)
            else:
                width, height = sample.vision_size
                num_frames = sample.num_frames
                prompt_args = sample
                system_prompt = sample.system_prompt
                editing_source = None
                # legacy: inference.py:_iter_packed_batches + get_sample_data (a51298a600c) -- an explicit-route (HR/SR)
                # sample checks the runtime tokenizer route, the packed-token lower bound and the VAE-aligned HR size
                # against the loaded pipeline before any media loads.
                lr_to_high_resolution = is_lr_to_high_resolution_request(sample, settings)
                if sample.vision_tokenizer_resolution is not None:
                    if not collect_data:
                        raise ValueError(
                            "High-resolution inference requires the executor's raw batch generation entry."
                        )
                    pipeline = getattr(executor, "pipeline", executor)
                    explicit_tokenizer = validate_high_resolution_tokenizer_route(
                        pipeline, tokenizer_resolution=sample.vision_tokenizer_resolution
                    )
                    # legacy: inference.py:get_sample_data checks the HR size right after the route. Checking it here,
                    # before the token count (which needs the same divisibility), names the unaligned HR output.
                    require_vae_aligned_size(
                        (width, height), explicit_tokenizer.spatial_compression_factor, name="HR output"
                    )
                    # legacy: inference.py:_compute_num_tokens_for_sample reads the loaded model's vision tokenizer
                    # and diffusion-expert patch size, not the published settings.
                    high_resolution_minimum_tokens += validate_high_resolution_runtime(
                        pipeline,
                        tokenizer_resolution=sample.vision_tokenizer_resolution,
                        num_vision_tokens=vision_token_count(
                            sample,
                            spatial_compression_factor=int(explicit_tokenizer.spatial_compression_factor),
                            temporal_compression_factor=int(explicit_tokenizer.temporal_compression_factor),
                            patch_spatial=int(pipeline.config.diffusion_expert_config.patch_spatial),
                        ),
                    )
                    max_packed_tokens = int(pipeline.config.max_num_tokens_after_packing)
                    if 0 <= max_packed_tokens < high_resolution_minimum_tokens:
                        raise ValueError(
                            f"High-resolution batch requires at least {high_resolution_minimum_tokens} packed "
                            f"tokens, which exceeds max_num_tokens_after_packing={max_packed_tokens}."
                        )
                elif sample.lr_vision_path is not None:
                    raise ValueError("Supplied LR media requires a resolved HR tokenizer route.")
                if sample.vision_path is None or (
                    # The source image belongs to the pass that made the LR video. The HR/SR
                    # pass uses the same text prompt and the supplied LR video only.
                    lr_to_high_resolution and sample.model_mode == ModelMode.IMAGE2VIDEO
                ):
                    image = None
                elif sample.condition_vision_mode == ConditionVisionMode.VIDEO:
                    # legacy: projects/cosmos3/cosmos3/tokenizers/wan2pt2_vae_4x16x16.py:get_pixel_num_frames
                    tcf = int(settings.tokenizer.temporal_compression_factor)
                    max_frames = max(sample.condition_frame_indexes_vision) * tcf + 1
                    keep = sample.condition_video_keep or "first"
                    if sample.enable_sound and sample.model_mode == ModelMode.VIDEO2VIDEO:
                        # legacy: inference.py:2255-2262 (the soundtrack of the pixel context rides with the frames)
                        media = load_conditioning_media(Path(sample.vision_path), height, width, max_frames, keep=keep)
                        image = media.frames
                    else:
                        image = load_conditioning_video(Path(sample.vision_path), height, width, max_frames, keep=keep)
                else:
                    image = load_conditioning_image(sample.vision_path, height, width).squeeze(1)
                    prompt_upsampling_image = load_prompt_upsampling_image(Path(sample.vision_path), height, width)
                plan_indexes = (
                    list(sample.condition_frame_indexes_vision)
                    if sample.model_mode == ModelMode.VIDEO2VIDEO
                    else ([] if image is None else [0])
                )
                indexes.append(plan_indexes)
                if not (sample.model_mode.is_action or sample.model_mode.is_reasoner):
                    # legacy: vision.py:257 (conditioned samples) + inference.py:2306 -- the placeholder
                    # text-embedding draws advance the model device's default generator before the
                    # sound block (RF-032-7 S4); the --debug dump below reuses the drawn placeholder.
                    placeholder = legacy_rng.replay_sample_data_placeholder_draws(
                        sample.num_outputs, executor.device, conditioned=image is not None
                    )
            if sample.enable_sound and camera_inputs is None:
                # legacy: inference.py:2320-2381 (the sound block of get_sample_data)
                sound_inputs = sound_requests.sound_sample_inputs(
                    sample,
                    audio_info,
                    media,
                    image,
                    temporal_compression_factor=int(settings.tokenizer.temporal_compression_factor),
                    device=executor.device,
                )
            if not sample.model_mode.is_action and entries is None and camera_inputs is None:
                prompt_data = get_prompt_sample_data(
                    prompt_args, prompt_port, h=height, w=width, device=executor.device
                )
            captions = prompt_data[prompt_port.input_caption_key]
            if control_entry is not None and entries is None and sample.emphasize_control_in_prompt:
                # legacy transfer.py:2122-2134: the emphasis sentence follows the formatted prompt
                hint_keys = list(control_requests.transfer_hints(sample))
                captions = [control_requests.append_control_emphasis(c, hint_keys) for c in captions]
            if (
                (collect_data or (debug and saving))
                and not sample.model_mode.is_action
                and camera_inputs is None
                and control_entry is None
                and joint_sensor_job is None  # row 14: legacy's joint arms write no sample_data dump
            ):
                sample_data = sound_requests.sound_sample_data(
                    legacy_sample_data(
                        mode=_debug_mode(sample),
                        captions=list(captions),
                        negative_captions=prompt_data.get("neg_" + prompt_port.input_caption_key),
                        height=height,
                        width=width,
                        num_frames=num_frames,
                        fps=float(sample.fps),
                        conditioning=image,
                        condition_frame_indexes=list(sample.condition_frame_indexes_vision),
                        editing_source=editing_source,
                        edited_first_frame=edited_first_frame,
                        system_prompt=system_prompt,
                        device=executor.device,
                        t5_text_embeddings=placeholder,
                        prompt_upsampling_image=prompt_upsampling_image,
                    ),
                    sound_inputs,
                )
                if sample.vision_tokenizer_resolution is not None:
                    sample_data = add_super_resolution_items(
                        sample_data,
                        sample,
                        tokenizer=explicit_tokenizer,
                        conditioned=image is not None,
                        device=executor.device,
                    )
                if collect_data:
                    data_batches.append(sample_data)
                if debug and saving:
                    save_data(sample_data, output_dir=sample.output_dir, output_name="sample_data")
            if collect_data and control_entry is not None:
                raise ValueError(
                    "iter_batches raw data is unavailable for control/AR chunk receivers; use generate_requests."
                )
            heights.append(height)
            widths.append(width)
            frames.append(num_frames)
            sound_inputs_list.append(sound_inputs)
            fps_values.append(sample_fps)
            control_entries.append(control_entry)
            transfer_jobs.append(transfer_job)
            multiview_samples.append(entries)
            joint_sensor_jobs.append(joint_sensor_job)
            images.append(image)
            upsampling_images.append(prompt_upsampling_image)
            plans.append(plan_indexes)
            seeds.append(sample.seed if sample.seed is not None else _fallback_seed(sample))
            caption_lists.append(captions)
            model_caption_lists.append(captions)
            negative_lists.append(prompt_data.get("neg_" + prompt_port.input_caption_key))
            system_prompts.append(system_prompt)
        return {
            "heights": heights,
            "widths": widths,
            "frames": frames,
            "fps_values": fps_values,
            "images": images,
            "plans": plans,
            "indexes": indexes,
            "sources": sources,
            "seeds": seeds,
            "caption_lists": caption_lists,
            "model_caption_lists": model_caption_lists,
            "negative_lists": negative_lists,
            "system_prompts": system_prompts,
            "action_batches": action_batches,
            "shared_positions": shared_positions,
            "action_inputs": action_inputs,
            "sound_inputs_list": sound_inputs_list,
            "control_entries": control_entries,
            "transfer_jobs": transfer_jobs,
            "multiview_samples": multiview_samples,
            "joint_sensor_jobs": joint_sensor_jobs,
            "reasoner_media": reasoner_media,
            "reasoner_prompts": reasoner_prompts,
            "upsampling_images": upsampling_images,
            "audio_info": audio_info,
            "data_batches": data_batches,
        }

    def run(
        self,
        input_paths: list[Path],
        output_dir: Path,
        *,
        config_file: Path | None = None,
        sample_overrides: OmniSampleOverrides | None = None,
        optimize_multiview_raw_pixel_memory: bool | None = None,
        keep_going: bool = False,
        resume: bool = False,
        skip_invalid_samples: bool = False,
        guardrails: bool = False,
        offload_guardrail_models: bool = False,
        experiment: str = "",
        experiment_overrides: list[str] | None = None,
        max_model_len: int | None = None,
        max_num_seqs: int | None = 1,
        use_batched_cfg: BatchedCfgMode = "auto",
        use_vae_decode_compile: bool = False,
        use_vae_encode_compile: bool = False,
        use_taehv_super_decoder: bool = False,
        use_separate_pipeline_vision_decode_gpu: bool = False,
        debug: bool = False,
        profile: bool = False,
        benchmark: bool = False,
        warmup: int = 0,
        num_iterations: int = 1,
        diffusion_cache: bool = False,
        diffusion_cache_thresh: float | None = None,
        diffusion_cache_residual_order: int | None = None,
        diffusion_cache_max_consecutive_cached: int | None = None,
    ) -> list[SampleOutputs]:
        """Run file requests, regenerating by default. Set resume=True to reuse verified, complete results."""
        return self._run(
            input_paths,
            output_dir,
            config_file=config_file,
            sample_overrides=sample_overrides,
            optimize_multiview_raw_pixel_memory=optimize_multiview_raw_pixel_memory,
            keep_going=keep_going,
            resume=resume,
            skip_invalid_samples=skip_invalid_samples,
            guardrails=guardrails,
            offload_guardrail_models=offload_guardrail_models,
            experiment=experiment,
            experiment_overrides=experiment_overrides,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            use_batched_cfg=use_batched_cfg,
            use_vae_decode_compile=use_vae_decode_compile,
            use_vae_encode_compile=use_vae_encode_compile,
            use_taehv_super_decoder=use_taehv_super_decoder,
            use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu,
            debug=debug,
            profile=profile,
            benchmark=benchmark,
            warmup=warmup,
            num_iterations=num_iterations,
            diffusion_cache=diffusion_cache,
            diffusion_cache_thresh=diffusion_cache_thresh,
            diffusion_cache_residual_order=diffusion_cache_residual_order,
            diffusion_cache_max_consecutive_cached=diffusion_cache_max_consecutive_cached,
        )

    def generate_requests(
        self, requests: Sequence[OmniSampleOverrides], output_dir: Path, **run_options: Any
    ) -> list[SampleOutputs]:
        """Generate in-memory requests through the same all-rank lifecycle as :meth:`run`."""
        return self._run([], output_dir, requests=requests, **run_options)

    def _complete_setup_args(
        self,
        parallelism: ParallelismArgs,
        output_dir: Path,
        *,
        config_file: Path | None,
        experiment: str,
        experiment_overrides: list[str] | None,
        sample_overrides: OmniSampleOverrides | None,
        **run_options: Any,
    ) -> OmniSetupArgs:
        """Serialize the original setup model, retaining loader-only fields on adopted executors."""
        source = self._setup_args or OmniSetupOverrides(
            checkpoint_path=str(self.checkpoint_path),
            fsdp_separate_reasoner_mlp=self.fsdp_separate_reasoner_mlp,
            moe_backend=self.moe_backend,
        )
        values = source.model_dump()
        values.update(run_options)
        values.update(
            checkpoint_path=source.checkpoint_path,
            checkpoint_type=source.checkpoint_type or CheckpointType.HF,
            config_file=str(config_file) if config_file is not None else source.config_file,
            config_file_type=ConfigFileType.from_path(
                str(config_file) if config_file is not None else source.config_file
            ),
            experiment=experiment or source.experiment,
            experiment_overrides=list(experiment_overrides)
            if experiment_overrides is not None
            else source.experiment_overrides,
            output_dir=output_dir,
            sample_overrides=sample_overrides or source.sample_overrides,
            parallelism_preset=self.parallelism_preset,
            sampler=self.sampler,
            use_torch_compile=self.use_torch_compile,
            use_cuda_graphs=self.use_cuda_graphs,
            cuda_graph_scope=self.cuda_graph_scope,
            compiled_region=self.compiled_region,
            compile_dynamic=self.compile_dynamic,
            ar_post_saturation_mode=self.ar_post_saturation_mode,
        )
        for name in ("dp_shard_size", "dp_replicate_size", "tp_size", "cp_size", "cfgp_size", "ep_size"):
            values[name] = getattr(parallelism, name)
        return OmniSetupArgs.model_validate(values, extra="ignore")

    def _run(
        self,
        input_paths: list[Path],
        output_dir: Path,
        *,
        requests: Sequence[OmniSampleOverrides] | None = None,
        _resolved_batch: tuple[list[OmniSampleArgs], dict[str, Any] | None] | None = None,
        _save_prepared_outputs: bool = True,
        config_file: Path | None = None,
        sample_overrides: OmniSampleOverrides | None = None,
        optimize_multiview_raw_pixel_memory: bool | None = None,
        keep_going: bool = False,
        resume: bool = False,
        skip_invalid_samples: bool = False,
        guardrails: bool = False,
        offload_guardrail_models: bool = False,
        experiment: str = "",
        experiment_overrides: list[str] | None = None,
        max_model_len: int | None = None,
        max_num_seqs: int | None = 1,
        use_batched_cfg: BatchedCfgMode = "auto",
        use_vae_decode_compile: bool = False,
        use_vae_encode_compile: bool = False,
        use_taehv_super_decoder: bool = False,
        use_separate_pipeline_vision_decode_gpu: bool = False,
        debug: bool = False,
        profile: bool = False,
        benchmark: bool = False,
        warmup: int = 0,
        num_iterations: int = 1,
        diffusion_cache: bool = False,
        diffusion_cache_thresh: float | None = None,
        diffusion_cache_residual_order: int | None = None,
        diffusion_cache_max_consecutive_cached: int | None = None,
    ) -> list[SampleOutputs]:
        """Run file requests, regenerating by default. Set resume=True to reuse verified, complete results."""
        validate_pass_options(warmup=warmup, num_iterations=num_iterations, benchmark=benchmark)
        vision_codec = VisionCodecOptions(
            use_vae_decode_compile=use_vae_decode_compile,
            use_vae_encode_compile=use_vae_encode_compile,
            use_taehv_super_decoder=use_taehv_super_decoder,
            use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu,
        )
        vision_codec.validate()
        cache_options = DiffusionCacheOptions(
            enabled=diffusion_cache,
            thresh=diffusion_cache_thresh,
            residual_order=diffusion_cache_residual_order,
            max_consecutive_cached=diffusion_cache_max_consecutive_cached,
        )
        cache_options.validate()
        self._timer = TrainingTimer() if benchmark else None
        self._timer_context = []
        self._benchmark_warmup = warmup
        executor = self.executor
        snapshot_config = getattr(getattr(executor, "snapshot", None), "config", None)
        file_requests: list[OmniSampleOverrides] | None = None
        device = torch.device(self.device)
        if (max_model_len is None) == (max_num_seqs is None):
            raise ValueError(
                "Either max_model_len or max_num_seqs must be set" + (", not both" if max_model_len is not None else "")
            )
        rank, world_size = _rank_world_size()
        if world_size > 1 and not dist.is_initialized() and device.index is not None:
            raise ValueError("Under torchrun pass --device cuda; the local rank selects the GPU.")
        if dist.is_initialized():
            current = (
                torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
            )
            with sync_distributed_errors(current):
                if device.type == "cuda" and device.index is not None:
                    current_device = torch.cuda.current_device()
                    if device.index != current_device:
                        raise ValueError(
                            "With an existing process group each rank runs on its current device "
                            f"(cuda:{current_device}); --device {self.device} names another GPU. "
                            f"Pass --device cuda or cuda:{current_device}."
                        )
        requested = {
            "checkpoint_path": self.checkpoint_path,
            "parallelism_preset": self.parallelism_preset,
            "dp_shard_size": self.dp_shard_size,
            "cp_size": self.cp_size,
            "cfgp_size": self.cfgp_size,
            "ep_size": self.ep_size,
            "model_memory_bytes": _model_memory_bytes(self.checkpoint_path),
        }

        @functools.cache
        def requests_radar() -> bool:
            nonlocal file_requests
            if _resolved_batch is not None:
                return any(sample.radar is not None for sample in _resolved_batch[0])
            if requests is not None:
                return any(_merge_sample_overrides(request, sample_overrides).requests_radar() for request in requests)
            if file_requests is None:
                file_requests = OmniSampleOverrides.from_files(input_paths, overrides=sample_overrides)
            return any(request.requests_radar() for request in file_requests)

        parallel_dims = getattr(getattr(executor, "pipeline", None), "parallel_dims", None)
        if parallel_dims is not None and not self._executor_supplied:
            requested.update(cp_size=parallel_dims.cp_size, cfgp_size=parallel_dims.cfgp_size)
        setup, (dp_shard_size, cp_size, cfgp_size), provisional_error = _initial_parallelism(
            requested, world_size, allow_serial_cfg=not self._executor_supplied
        )
        if world_size > 1 and not dist.is_initialized() and executor is None:
            # A supplied executor was built inside its owner's process group (training_inferencer, resident callers).
            _init_distributed()
        with sync_distributed_errors(device):
            # A provisional serial CFG mesh is valid only for a causal radar request. Read the manifest after
            # initialization so a rank-local read failure reaches every rank before model loading.
            if provisional_error is not None and not requests_radar():
                raise provisional_error
            snapshot = (
                getattr(executor, "snapshot", None)
                if executor is not None
                else DiffusersSnapshot.from_pretrained(
                    resolve_public_model(self.checkpoint_path),
                    revision=self.revision,
                    local_files_only=self.local_files_only,
                )
            )
            # The run's metadata (the Auto caption task lives in the snapshot's root config, which the projected view
            # omits) comes from the snapshot this run resolved -- a cold run has no executor to read it from yet.
            snapshot_config = _snapshot_config_for_run(executor, snapshot, snapshot_config)
            if snapshot is None and self._config_view is None:
                raise ValueError(
                    "An existing training executor uses generate/generate_batch, not standalone file requests."
                )
            if snapshot is not None:
                view = self._with_causal_cache_setup(
                    _request_view(
                        snapshot, config_file, experiment=experiment, experiment_overrides=experiment_overrides
                    )
                )
            else:
                if config_file is not None or experiment or experiment_overrides:
                    raise ValueError("A supplied config_view already selects the executor configuration.")
                assert self._config_view is not None
                view = self._config_view
            self._active_view = view
            model_config = view["model"]["config"]
            if (
                not self._executor_supplied
                and multiview_ar_requests.is_causal_radar_config(model_config)
                and not (skip_invalid_samples and cfgp_size > 1 and requested["cfgp_size"] > 1)
                and requests_radar()
            ):
                if parallel_dims is not None and parallel_dims.cfgp_size > 1:
                    raise ValueError(
                        f"The loaded executor has cfgp_size={parallel_dims.cfgp_size}. "
                        "Create a new Inferencer for causal radar with cfgp_size=1."
                    )
                radar_cfgp_size = multiview_ar_requests.causal_radar_cfgp_size(
                    model_config, requested["cfgp_size"], use_torch_compile=self.use_torch_compile
                )
                if parallel_dims is None and radar_cfgp_size != requested["cfgp_size"] and provisional_error is None:
                    requested["cfgp_size"] = radar_cfgp_size
                    setup = _setup_parallelism(**requested, world_size=world_size)
                    dp_shard_size, cp_size, cfgp_size = _resolve_parallelism(
                        **requested, world_size=world_size, setup=setup
                    )
            elif provisional_error is not None:
                raise provisional_error
        if executor is None:
            require_matching_inference_mesh((dp_shard_size, cp_size, cfgp_size, self.ep_size))
        # Callers from before ``auto`` existed (evaluation scripts, resident owners) still pass a bool.
        use_batched_cfg = coerce_batched_cfg_mode(use_batched_cfg)
        if cfgp_size > 1 and use_batched_cfg != "off":
            # Only an explicit "on" is worth a warning: "auto" is a default, not a request.
            if use_batched_cfg == "on":
                log.warning("CFG parallelism takes precedence over batched CFG; disabling batched CFG.")
            use_batched_cfg = "off"
        log.info(
            f"Parallelism: dp_shard_size={dp_shard_size} cp_size={cp_size} cfgp_size={cfgp_size} "
            f"max_model_len={max_model_len} max_num_seqs={max_num_seqs} use_batched_cfg={use_batched_cfg}"
        )
        replica_id, num_replicas, writer = self._replica_layout(
            rank=rank, world_size=world_size, cp_size=cp_size, cfgp_size=cfgp_size
        )
        if _resolved_batch is None:
            # Match the absolute paths used for cached inputs and resolved sample arguments.
            output_dir = output_dir.expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            setup_args = self._complete_setup_args(
                setup,
                output_dir,
                config_file=config_file,
                experiment=experiment,
                experiment_overrides=experiment_overrides,
                sample_overrides=sample_overrides,
                keep_going=keep_going,
                skip_invalid_samples=skip_invalid_samples,
                guardrails=guardrails,
                offload_guardrail_models=offload_guardrail_models,
                max_model_len=max_model_len,
                max_num_seqs=max_num_seqs,
                use_batched_cfg=use_batched_cfg,
                use_vae_decode_compile=use_vae_decode_compile,
                use_vae_encode_compile=use_vae_encode_compile,
                use_taehv_super_decoder=use_taehv_super_decoder,
                use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu,
                diffusion_cache=diffusion_cache,
                diffusion_cache_thresh=diffusion_cache_thresh,
                diffusion_cache_residual_order=diffusion_cache_residual_order,
                diffusion_cache_max_consecutive_cached=diffusion_cache_max_consecutive_cached,
                debug=debug,
                profile=profile,
                benchmark=benchmark,
                warmup=warmup,
                num_iterations=num_iterations,
            )
        # legacy inference.py:3799-3852, :4387-4397: condition_stream_encode batches compatible single-view Transfer samples and
        # hands each such batch to the batched streaming receiver (streaming_transfer_dispatch); file requests only.
        stream_condition = _resolved_batch is None and setup_args.condition_stream_encode
        with sync_distributed_errors(device):
            if executor is None and dp_shard_size > 1 and snapshot is not None and snapshot.is_modelopt_fp8:
                raise ValueError("ModelOpt FP8 checkpoints are not supported for DP sharded models.")
            # T4 block 2 (admission): a causal student is recognised here, where the released route refused the six-key
            # SF-DMD Transfer student (RF-032-4 D2; without the driver the refusal stays verbatim, D-T4-10). The D8 setup
            # contract (omni_requests.py:2769-2822) pins what the loader and the cache install read below -- CUDA graphs
            # follow torch.compile, compiled region "language", diffusion cache off. The mesh pin (cp = cfgp = 1) follows
            # legacy's scope (A3, §42.3): only the SF-DMD Transfer student is pinned (args.py:2837-2839 returns for every other
            # checkpoint), the other causal students keep the mesh validated above -- the process group is already built
            # before any snapshot lookup (runner_test invariants), and the pipeline's parallel_dims drive the loop.
            student = self._student_for_view(view)
            ar_setup = None
            if student is not None:
                # condition_stream_encode: only a streaming Transfer batch may hold several samples (checked on the plan below)
                if max_num_seqs != 1 and not stream_condition:
                    raise ValueError(ar_requests.AR_SINGLE_SAMPLE_BATCHES)
                ar_cp, ar_cfgp = (
                    (parallel_dims.cp_size, parallel_dims.cfgp_size)
                    if parallel_dims is not None
                    else (cp_size, cfgp_size)
                )
                ar_setup = self._pin_student_setup(
                    student,
                    cp_size=ar_cp,
                    cfgp_size=ar_cfgp,
                    diffusion_cache_enabled=cache_options.enabled,
                    use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu,
                )
                contract_line = ar_requests.setup_contract_log_line(ar_setup)
                if contract_line is not None:
                    log.warning(contract_line)
                if (ar_setup.cp_size, ar_setup.cfgp_size) != (ar_cp, ar_cfgp):
                    # A3 (§42.3): legacy pins args.cp_size = args.cfgp_size = 1 before the mesh is derived (args.py:2871-2872),
                    # so the ranks of a pinned launch become dp replicas; the route re-derives the replica layout and loads
                    # the pipeline on the pinned mesh. A supplied executor's mesh is fixed -- refused (legacy has no such path).
                    if parallel_dims is not None:
                        raise ValueError(
                            ar_requests.ar_supplied_executor_mesh_refused(cp_size=ar_cp, cfgp_size=ar_cfgp)
                        )
                    cp_size, cfgp_size = ar_setup.cp_size, ar_setup.cfgp_size
                    replica_id, num_replicas, writer = replica_layout(rank, world_size, cp_size * cfgp_size)
                if cache_options.enabled:
                    cache_options = DiffusionCacheOptions(enabled=False)
            dtype = _inference_dtype(view["model"]["config"])
            joint_sensor_codecs = joint_sensor_requests.snapshot_joint_sensor_codecs(view["model"]["config"])
        input_stage = _stage_inputs(output_dir, rank) if _resolved_batch is None else contextlib.nullcontext(output_dir)
        with input_stage as staging:
            with sync_distributed_errors(device):
                if _resolved_batch is None:
                    prepared = _prepare_requests(
                        input_paths,
                        output_dir,
                        view,
                        sample_overrides if file_requests is None else None,
                        skip_invalid_samples=skip_invalid_samples,
                        staging=staging,
                        write_receipts=False,
                        allow_autoregressive=student is not None,
                        allow_joint_lidar=ar_requests.joint_lidar_admitted(student),
                        # row 14: a checkpoint that publishes a range-sensor tokenizer admits the bidirectional joint arms (legacy
                        # inference.py:3999-4024); the causal student's LiDAR admission (T4d) above stays as it was
                        allow_joint_sensors=joint_sensor_codecs,
                        optimize_multiview_raw_pixel_memory=optimize_multiview_raw_pixel_memory,
                        **(
                            {"requests": requests if file_requests is None else file_requests}
                            if requests is not None or file_requests is not None
                            else {}
                        ),
                        snapshot_config=snapshot_config,
                    )
            if dist.is_initialized() and _resolved_batch is None:
                dist.barrier()
            settings = request_settings(view, metadata=snapshot_config)
            prompt_port = SimpleNamespace(input_caption_key=settings.input_caption_key)
            resume_keys: dict[Path, str] = {}
            resumed: list[SampleOutputs] = []
            output_order: dict[Path, int] = {}
            complete: set[Path] = set()
            with sync_distributed_errors(device):
                if _resolved_batch is not None:
                    samples, skipped = _resolved_batch[0], []
                    if ar_setup is not None and any(sample.radar is not None for sample in samples):
                        multiview_ar_requests.refuse_causal_radar_cfgp(ar_setup.cfgp_size)
                    validate_replica_sample_set(samples, num_replicas)
                    validate_batch(samples, settings, prompt_port)
                    batches = [samples]
                else:
                    samples, skipped = _build_samples(
                        prepared,
                        view,
                        skip_invalid_samples=skip_invalid_samples,
                        write_receipts=False,
                        allow_autoregressive=student is not None,
                        snapshot_config=snapshot_config,
                        causal_cfgp_size=ar_setup.cfgp_size if ar_setup is not None else 1,
                    )

                    # Both skipped requests and expanded samples own a receipt. Check the entire batch
                    # before publishing even the first one, regardless of the order of the requests.
                    skipped_dirs = [Path(result.args["output_dir"]) for result in skipped]
                    destinations = set()
                    for directory in [*skipped_dirs, *(s.output_dir for s in samples)]:
                        assert directory is not None
                        resolved = directory.resolve()
                        if not resolved.is_relative_to(output_dir.resolve()):
                            raise ValueError(f"Invalid inference output directory: {directory}")
                        if resolved in destinations:
                            raise ValueError(f"Duplicate inference output directory: {directory}")
                        destinations.add(resolved)
                    by_name: dict[str, set[Path]] = {result.name: set() for result in skipped}
                    for sample in samples:
                        assert sample.output_dir is not None
                        by_name.setdefault(sample.name, set()).add(sample.output_dir)
                    for name, directories in by_name.items():
                        # A default rerun may change the output count. An old layout matters only if
                        # we might publish shared inputs, write a skip receipt or reuse prior results.
                        if resume or not directories or any(_staged_input_files(staging, name)):
                            _validate_shared_inputs(output_dir / name, name, directories)

                    staged_samples = samples
                    if staging.exists():
                        samples = [_published_paths(s, staging, output_dir) for s in staged_samples]
                    for index, sample in enumerate(samples):
                        assert sample.output_dir is not None
                        output_order[sample.output_dir] = index
                    # Write a key even on the first, ordinary run so a later explicit resume can use it.
                    # Timing runs must execute every scheduled pass, even when validation is requested.
                    if requests is None:
                        reuse_outputs = not (benchmark or profile or debug or warmup or num_iterations > 1)
                        # A read-only load on shared storage can advance ctime along with atime. Use the
                        # resolved paths, inode, size and mtime to identify shards across cold and warm runs.
                        files = list(_checkpoint_files(snapshot, self.checkpoint_path))
                        source = (
                            str(self.checkpoint_path),
                            self.revision,
                            getattr(snapshot, "path", None),
                            getattr(snapshot, "revision", None),
                        )
                        generation_options = (
                            self.sampler,
                            guardrails,
                            setup_args.model_dump(
                                mode="json",
                                include={
                                    "use_ema_weights",
                                    "quantization_method",
                                    "quantization_fp8_granularity",
                                    "quantization_include_regex",
                                    "quantization_exclude_regex",
                                    "mixed_precision_reasoner_policy",
                                    "use_batched_cfg",
                                    "mixed_precision_first_steps",
                                    "mixed_precision_last_steps",
                                    "mixed_precision_w8a16_cache",
                                },
                            ),
                            view,
                            use_taehv_super_decoder,
                            cache_options,
                        )
                        signatures = [[entry[:-1] for entry in files]]
                        if resume and files:
                            # Also recognize a matching receipt written with the original ctime-inclusive key.
                            signatures.append(files)
                        model_keys = []
                        for signature in signatures:
                            identity = (*source, signature, *generation_options)
                            model_keys.append(
                                hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode())
                            )
                        # Cache only for this invocation. Multiple outputs often share the same media.
                        digest = functools.cache(_input_digest)
                        for index, sample in enumerate(samples):
                            assert sample.output_dir is not None
                            keys = [key.copy() for key in model_keys]
                            # Only this dispatch changes the computation. Keep existing non-streaming keys reusable.
                            if stream_condition and _is_single_view_transfer(sample):
                                for key in keys:
                                    key.update(b"condition_stream_encode=true")
                            inputs = staged_samples[index].model_dump(mode="python", exclude={"output_dir"})
                            # Sort by the final paths. Cache misses live under a temporary staging directory.
                            media_inputs = (
                                (_published_paths(path, staging, output_dir), digest(path.resolve()))
                                for path in set(_input_files(inputs))
                            )
                            for published, checksum in sorted(media_inputs):
                                media = json.dumps((str(published), checksum)).encode()
                                for key in keys:
                                    key.update(media)
                            accepted_keys = [key.hexdigest() for key in keys]
                            resume_keys[sample.output_dir] = accepted_keys[0]
                            if not resume:
                                continue
                            cached = _completed_sample(sample, accepted_keys)
                            if reuse_outputs and cached is not None:
                                complete.add(sample.output_dir)
                                if index % num_replicas == replica_id:
                                    resumed.append(cached)
                    streaming_batch_key = None
                    if stream_condition:
                        from cosmos_framework.inference.preprocessing import streaming_transfer

                        streaming_transfer.refuse_mixed_transfer_samples(samples)

                        # Batch compatibility decodes media before the writer publishes inputs. The batch itself
                        # must retain its final paths for generation and receipts, including on cache hits.
                        def staged_batch_key(sample: OmniSampleArgs) -> object | None:
                            assert sample.output_dir is not None
                            staged = staged_samples[output_order[sample.output_dir]]
                            return streaming_transfer.streaming_transfer_batch_key(staged)

                        streaming_batch_key = staged_batch_key
                    batches = self._plan_batches(
                        samples,
                        settings,
                        replica_id=replica_id,
                        num_replicas=num_replicas,
                        max_model_len=max_model_len,
                        max_num_seqs=max_num_seqs,
                        **({} if streaming_batch_key is None else {"batch_key": streaming_batch_key}),
                    )
                    if (
                        stream_condition
                        and student is not None
                        and any(
                            len(batch) > 1
                            and not all(streaming_transfer.is_streaming_transfer_sample(s) for s in batch)
                            for batch in batches
                        )
                    ):
                        raise ValueError(ar_requests.AR_SINGLE_SAMPLE_BATCHES)
            if resume and resume_keys:
                _check_resume_mask([sample.output_dir in complete for sample in samples], device)
            if _resolved_batch is None:
                with sync_distributed_errors(device):
                    if rank == 0:
                        pending = [sample for sample in samples if sample.output_dir not in complete]
                        if pending:
                            _publish_inputs(staging, output_dir, pending)
                        setup_path = output_dir / "setup_args.json"
                        if pending or (not samples and not setup_path.exists()):
                            setup_path.write_text(setup_args.model_dump_json(indent=2))
                        for directory, result in zip(skipped_dirs, skipped, strict=True):
                            directory.mkdir(parents=True, exist_ok=True)
                            write_sample_result(directory, result, None)
        if resume and resume_keys:
            if len(complete) == len(samples):
                return [*skipped, *resumed] if writer else []
            batches = _resume_batches(batches, complete)
        if not samples:
            if skipped:
                raise ValueError(
                    f"All {len(skipped)} inference samples were skipped; "
                    f"see the sample_outputs.json receipts under '{output_dir}'."
                )
            raise ValueError("No inference samples were selected.")
        effective_dp_shard = getattr(parallel_dims, "dp_shard", dp_shard_size)
        replica_size = getattr(parallel_dims, "cp_size", cp_size) * getattr(parallel_dims, "cfgp_size", cfgp_size)
        if effective_dp_shard > replica_size and multiview_ar_requests.is_causal_radar_config(view["model"]["config"]):
            # Radar replicas can execute different numbers of denoiser forwards (for example, with different guidance).
            # A prepared batch can be replica-local, so synchronize the refusal before any rank enters sampling.
            with sync_distributed_errors(device):
                if any(sample.radar is not None for sample in samples):
                    raise ValueError(
                        "Causal radar requires FSDP shards within each replica. "
                        f"The FSDP shard group has {effective_dp_shard} ranks and each replica has {replica_size}. "
                        "Set dp_shard_size=1 or place all ranks in the FSDP shard group in one context-parallel replica."
                    )
        if _resolved_batch is None:
            self._pad_batches(batches, samples, num_replicas)
        torch.backends.cudnn.deterministic = view["cudnn_deterministic"]
        torch.backends.cudnn.benchmark = view["cudnn_benchmark"]
        with sync_distributed_errors(device):
            guardrail_runners = None
            if guardrails:
                if self.guardrails is None or self._guardrail_options != (offload_guardrail_models,):
                    self.guardrails = GuardrailRunners.create(offload_guardrail_models=offload_guardrail_models)
                    self._guardrail_options = (offload_guardrail_models,)
                guardrail_runners = self.guardrails
        loaded_here = executor is None
        codec_geometry = _codec_geometry(sample_overrides, settings.resolution)
        codec_settings = (vision_codec, codec_geometry if vision_codec.compiles else None)
        if executor is None:
            assert snapshot is not None  # This branch resolved a snapshot before request preparation.
            executor = self._load_executor(
                snapshot,
                dtype=dtype,
                dp_shard_size=dp_shard_size,
                setup_dp_shard_size=setup.dp_shard_size,
                # == setup.cp_size / setup.cfgp_size (_resolve_parallelism returns the setup's degrees) unless the AR
                # contract pinned the mesh above; legacy's _get_compile_config sees the pinned args (inference.py:2872-2873)
                cp_size=cp_size,
                cfgp_size=cfgp_size,
                vision_codec=vision_codec,
                codec_geometry=codec_geometry,
                output_dir=output_dir,
            )
        elif self._executor_supplied and vision_codec.active:
            raise ValueError(SUPPLIED_PIPELINE_MESSAGE)
        elif not self._executor_supplied and self._loaded_codec_settings != codec_settings:
            raise ValueError(RECONFIGURED_CODEC_MESSAGE)
        elif executor.dtype != dtype:
            raise ValueError("The supplied pipeline dtype does not match the selected inference precision.")
        executor.use_system_prompt = bool(settings.vlm_config.use_system_prompt)
        install_diffusion_cache_on_executor(executor, cache_options)
        with sync_distributed_errors(device):
            if rank == 0 and _resolved_batch is None:
                (output_dir / "inference_config.json").write_text(
                    json.dumps(make_inference_document(view), indent=2) + "\n"
                )
        outputs = list(skipped) if writer else []
        for batch_index, batch in enumerate(batches):
            failure = None
            results = []
            padding = batch[0].output_dir is None
            reasoner = batch[0].model_mode == ModelMode.REASONER
            policy_batch = batch[0].model_mode == ModelMode.POLICY
            batch_use_batched_cfg = _resolve_batch_batched_cfg(
                use_batched_cfg, batch, executor, cp_size=cp_size, cfgp_size=cfgp_size
            )
            edited_frame_batch = any(sample.edited_first_frame_path is not None for sample in batch)
            if edited_frame_batch and not callable(getattr(executor, "generate_samples_from_batch", None)):
                raise ValueError("Edited first-frame inference requires the executor's raw batch generation entry.")
            # legacy: inference.py:get_sample_data (a51298a600c) -- explicit-route (HR/SR) samples carry their
            # tokenizer routes and [LR, HR] items in the raw batch, which only the raw batch entry consumes.
            high_resolution_batch = any(sample.vision_tokenizer_resolution is not None for sample in batch)
            if high_resolution_batch and not callable(getattr(executor, "generate_samples_from_batch", None)):
                raise ValueError("High-resolution inference requires the executor's raw batch generation entry.")
            raw_vision_batch = (
                _resolved_batch is None
                and (requests is None or edited_frame_batch or high_resolution_batch)
                and (snapshot is not None or edited_frame_batch or high_resolution_batch)
                and callable(getattr(executor, "generate_samples_from_batch", None))
                and all(
                    not sample.model_mode.is_action
                    and not sample.model_mode.is_reasoner
                    and not sample.autoregressive
                    and not sample.enable_sound
                    and sample.multiview is None
                    and not control_requests.transfer_hints(sample)
                    and sample.camera_trajectory is None  # the action arm's batch (legacy inference.py:2421-2449)
                    for sample in batch
                )
            )

            standard_inference = not use_separate_pipeline_vision_decode_gpu and all(
                _is_standard_inference(sample) for sample in batch
            )
            eager_inference = not (
                self.use_torch_compile or self.use_cuda_graphs or use_vae_encode_compile or use_vae_decode_compile
            )

            def measurement(*, generation: bool) -> contextlib.AbstractContextManager[None]:
                if self.inference_context is None or "warmup" in self._timer_context:
                    return contextlib.nullcontext()
                # Unsupported paths get one unqualified outer scope, never a
                # mixture of a qualified subset and silently omitted work.
                if generation != standard_inference:
                    return contextlib.nullcontext()
                assert executor is not None
                return self.inference_context(torch.device(executor.device), standard_inference and eager_inference)

            def run_pass(save_outputs: bool, profiler_context: Any) -> list[SampleOutputs]:
                assert executor is not None
                # Each pass is its own FLOP-accounting interval: saving after one pass is not part of the next.
                start_generation_pass()
                results = []
                saving = writer and not padding and save_outputs and (_resolved_batch is None or _save_prepared_outputs)
                # The writers overwrite artifacts in place. Retire this batch's receipts before any
                # write so an interrupted encoder cannot leave a partial video marked successful.
                if save_outputs:
                    with sync_distributed_errors(device):
                        if saving:
                            for sample in batch:
                                assert sample.output_dir is not None
                                (sample.output_dir / "sample_outputs.json").unlink(missing_ok=True)
                with self._get_timer("OmniInference.generate_batch"), profiler_context, measurement(generation=False):
                    # legacy inference.py:4270-4273: --benchmark on a single autoregressive sample starts the interactive
                    # clock at the batch's start after one device barrier; causal multiview returned before it (never measured)
                    interactive_clock = None
                    prepare_timer = (
                        contextlib.nullcontext() if reasoner else self._get_timer("OmniInference.prepare_inputs")
                    )
                    if batch[0].multiview is None and batch[0].lidar is not None:
                        from cosmos_framework.inference.pipelines import lidar_transfer

                        if len(batch) != 1:
                            raise ValueError("LiDAR-only inference requires one sample per batch.")
                        sample = batch[0]
                        with sync_distributed_errors(device):
                            if saving:
                                sample.output_dir.mkdir(parents=True, exist_ok=True)
                                (sample.output_dir / "sample_args.json").write_text(sample.model_dump_json())
                                _run_text_guardrail(guardrail_runners, str(sample.output_dir), sample.prompt)
                            _camera_trajectory_inputs(
                                sample, settings, prompt_port, device=executor.device, dump=debug and saving
                            )
                        with self._active_inference():
                            output = lidar_transfer.generate_lidar_sample(
                                sample,
                                executor,
                                seed=sample.seed if sample.seed is not None else _fallback_seed(sample),
                            )
                        if saving:
                            result = lidar_transfer.save_lidar_sample(
                                sample, output, getattr(executor, "pipeline", executor)
                            )
                            write_sample_result(sample.output_dir, result, resume_keys.get(sample.output_dir))
                            results.append(result)
                        return results
                    with prepare_timer, sync_distributed_errors(device):
                        if saving:
                            for sample in batch:
                                sample.output_dir.mkdir(parents=True, exist_ok=True)
                                (sample.output_dir / "sample_args.json").write_text(sample.model_dump_json())
                        prepared_batch = self._prepare_batch(
                            batch,
                            executor,
                            settings,
                            prompt_port,
                            writer=writer,
                            padding=padding,
                            debug=debug,
                            saving=saving,
                            guardrail_runners=guardrail_runners,
                            supplied_data=None if _resolved_batch is None else _resolved_batch[1],
                            collect_data=raw_vision_batch or policy_batch,
                        )
                        raw_data = prepared_batch.get("supplied_data")
                        if raw_vision_batch or (policy_batch and raw_data is None):
                            # Source T's file entry and server both call generate_samples_from_batch on this raw batch.
                            raw_data = _merge_data_batches(prepared_batch["data_batches"])
                        if policy_batch:
                            if raw_data is None:
                                raise ValueError("Policy inference requires an observation batch")
                            policy_pipeline: Any = getattr(executor, "pipeline", executor)
                            action_requests.validate_policy_observations(
                                raw_data,
                                video_key=policy_pipeline.input_video_key,
                                batch_size=len(batch),
                            )
                        # legacy: inference.py:OmniInference.generate_batch (a51298a600c)
                        if any(is_lr_to_high_resolution_request(sample, settings) for sample in batch) and (
                            raw_data is None or raw_data.get("num_vision_items_per_sample") != [2] * len(batch)
                        ):
                            raise ValueError("Supplied LR media was not loaded into the SR batch.")
                        audio_info = prepared_batch["audio_info"]
                        heights = prepared_batch["heights"]
                        widths = prepared_batch["widths"]
                        frames = prepared_batch["frames"]
                        fps_values = prepared_batch["fps_values"]
                        images = prepared_batch["images"]
                        plans = prepared_batch["plans"]
                        indexes = prepared_batch["indexes"]
                        sources = prepared_batch["sources"]
                        seeds = prepared_batch["seeds"]
                        caption_lists = prepared_batch["caption_lists"]
                        model_caption_lists = prepared_batch["model_caption_lists"]
                        negative_lists = prepared_batch["negative_lists"]
                        system_prompts = prepared_batch["system_prompts"]
                        action_batches = prepared_batch["action_batches"]
                        shared_positions = prepared_batch["shared_positions"]
                        action_inputs = prepared_batch["action_inputs"]
                        sound_inputs_list = prepared_batch["sound_inputs_list"]
                        control_entries = prepared_batch["control_entries"]
                        transfer_jobs = prepared_batch["transfer_jobs"]
                        multiview_samples = prepared_batch["multiview_samples"]
                        joint_sensor_jobs = prepared_batch["joint_sensor_jobs"]
                    with sync_distributed_errors(device):
                        if reasoner:
                            # The request route packs one reasoner sample per batch; a prepared batch may carry several
                            # (legacy inference.py:_generate_reasoner_batch) and every one of them is generated.
                            with self._get_timer("OmniMoTModel.generate_reasoner_text"):
                                for sample, media, prompt in zip(
                                    batch, prepared_batch["reasoner_media"], prepared_batch["reasoner_prompts"]
                                ):
                                    result = self._generate_reasoner_text(
                                        sample, guardrails=guardrail_runners, writer=saving, media=media, prompt=prompt
                                    )
                                    if result is not None:
                                        results.append(result)
                        else:
                            pipeline = getattr(executor, "pipeline", executor)
                            has_visual_tower = hasattr(
                                getattr(getattr(pipeline, "net", None), "language_model", None), "visual"
                            )
                            with self._get_timer("OmniInference.resolve_upsample_tasks"):
                                # legacy inference.py:4047-4049: the Transfer path returns before the native upsampling (:3731)
                                tasks = [
                                    None
                                    if entry is not None or policy_batch
                                    else infer_native_upsample_task(
                                        sample,
                                        has_image=num_frames == 1,
                                        has_video=num_frames > 1,
                                        has_conditioning=bool(plan_indexes),
                                        has_upsampling_image=(
                                            image is not None
                                            and sample.condition_vision_mode == ConditionVisionMode.IMAGE
                                        ),
                                        has_visual_tower=has_visual_tower,
                                    )
                                    for sample, num_frames, image, plan_indexes, entry in zip(
                                        batch, frames, images, plans, control_entries
                                    )
                                ]
                            if _resolved_batch is not None and len(set(tasks)) > 1:
                                raise ValueError("Prepared batches require one native prompt upsampling task.")
                            for index, (sample, task) in enumerate(zip(batch, tasks)):
                                if task is not None and _resolved_batch is None and not raw_vision_batch:
                                    with self._active_inference():  # a model generation on the GPU, not preparation
                                        model_caption_lists[index] = apply_native_prompt_upsampling(
                                            _reasoner_pipeline(executor),
                                            list(caption_lists[index]),
                                            sample,
                                            task=task,
                                            height=heights[index],
                                            width=widths[index],
                                            num_frames=frames[index],
                                            image=prepared_batch["upsampling_images"][index],
                                        )
                            model_captions = [caption for captions in model_caption_lists for caption in captions]
                            extra = {}
                            has_multiview = any(entries is not None for entries in multiview_samples)
                            if any(entry is not None for entry in control_entries):
                                extra = {"control": control_entries}
                            elif sources:
                                extra = {
                                    "editing_sources": sources,
                                    "share_vision_temporal_positions": shared_positions,
                                }
                            elif (
                                any(sample.model_mode == ModelMode.VIDEO2VIDEO for sample in batch)
                                and not has_multiview
                                and not action_batches  # a camera-trajectory sample's batch, whatever its model_mode
                            ):
                                extra = {"condition_frame_indexes_vision": indexes}
                            elif action_batches:
                                extra = {"action": action_batches}
                            if has_multiview:
                                # G1: the multiview entry rides beside the control entry, or alone for a hint-less sample (its
                                # target and plan facts are in the entry); the chain above is the original's, untouched
                                extra["multiview"] = [
                                    None if entries is None else entries.multiview for entries in multiview_samples
                                ]
                            extra = sound_requests.with_sound_extra(extra, sound_inputs_list)
                            options = dict(
                                seed=seeds,
                                height=batch_geometry(heights),
                                width=batch_geometry(widths),
                                num_frames=batch_geometry(frames),
                                fps=batch_geometry(fps_values),
                                negative_prompts=(
                                    None
                                    if negative_lists[0] is None
                                    else [negative for negatives in negative_lists for negative in negatives or []]
                                ),
                                conditioning_images=images,
                                **extra,
                                num_steps=batch[0].num_steps,
                                guidance=batch[0].guidance,
                                shift=batch[0].shift,
                                guidance_interval=batch[0].guidance_interval,
                                normalize_cfg=batch[0].normalize_cfg,
                                system_prompt=system_prompts[0],
                                use_batched_cfg=batch_use_batched_cfg,
                            )
                            options.update(distilled_sampling_options(executor))
                            # RF-032-4 T3: a Transfer sample is a batch of its own (D5), generated chunk by chunk above the
                            # executor (legacy transfer.py:2158-2322). The loop runs on every rank, writer or not: chunk k's
                            # conditioning is chunk k-1's decode, and the original decodes on every rank (D-T3-2).
                            if (
                                student is not None
                                and batch[0].autoregressive
                                and not any(job is not None for job in joint_sensor_jobs)
                            ):
                                # T4 block 2 (admission): the autoregressive sample is a batch of its own (max_num_seqs=1 under
                                # the setup contract) and runs the Interactive driver (block 3) through ar_dispatch; nothing of
                                # the bidirectional generate / save path below applies to it (legacy inference.py:4039-4049
                                # dispatched the autoregressive request before any bidirectional step).
                                from cosmos_framework.inference import ar_dispatch

                                assert ar_setup is not None
                                ar_result = ar_dispatch.run_autoregressive_sample(
                                    batch[0],
                                    student=student,
                                    setup=ar_setup,
                                    settings=settings,
                                    executor=executor,
                                    control=None if transfer_jobs[0] is None else transfer_jobs[0][0],
                                    seed=seeds[0],
                                    saving=saving,
                                    timer=self._get_benchmark_timer,
                                    active=self._active_inference,
                                    debug=debug,
                                    conditioning_image=images[0],
                                    action=action_inputs[0] if action_inputs else None,
                                    multiview=multiview_samples[0],
                                    interactive_clock=interactive_clock,
                                    # plain t2v / i2v: the formatted caption + negative of get_prompt_sample_data (legacy's
                                    # generic batch, inference.py:2320); the Transfer / action / multiview arms format their own.
                                    # A camera-trajectory sample hands its batch's caption and no negative, whatever its
                                    # model_mode (legacy interactive.py:169-174).
                                    caption=None
                                    if (
                                        (batch[0].model_mode.is_action and batch[0].camera_trajectory is None)
                                        or multiview_samples[0] is not None
                                        or transfer_jobs[0] is not None
                                    )
                                    else caption_lists[0][0],
                                    negative_caption=None
                                    if (
                                        (batch[0].model_mode.is_action and batch[0].camera_trajectory is None)
                                        or multiview_samples[0] is not None
                                        or transfer_jobs[0] is not None
                                    )
                                    else (negative_lists[0][0] if negative_lists[0] else ""),
                                    text_guardrail=(
                                        None
                                        if guardrail_runners is None
                                        else functools.partial(_run_text_guardrail, guardrail_runners)
                                    ),
                                    video_guardrail=(
                                        None
                                        if guardrail_runners is None
                                        else functools.partial(
                                            _run_video_guardrail, guardrail_runners, str(batch[0].output_dir)
                                        )
                                    ),
                                )
                                results.append(ar_result)
                                if saving:
                                    write_sample_result(
                                        batch[0].output_dir, ar_result, resume_keys.get(batch[0].output_dir)
                                    )
                                return results
                            if any(job is not None for job in joint_sensor_jobs):
                                # row 14: legacy inference.py:3999-4024 -- the joint camera + range-sensor sample is a batch of its own,
                                # generated on EVERY rank (the media loads and the joint decode are replica collectives) and saved
                                # on the writing rank; nothing of the bidirectional generate / save path below applies to it.
                                from cosmos_framework.inference import joint_sensor_dispatch

                                joint_sample = joint_sensor_dispatch.joint_sensor_job(batch)
                                assert joint_sample is not None
                                try:
                                    joint_result = joint_sensor_dispatch.run_joint_sensor_sample(
                                        joint_sample,
                                        executor=executor,
                                        seed=seeds[0],
                                        saving=saving,
                                        per_view_captions=multiview_entries.uses_per_view_captions(self._view()),
                                        timer=self._get_timer,
                                        text_guardrail=(
                                            None
                                            if guardrail_runners is None
                                            else functools.partial(_run_text_guardrail, guardrail_runners)
                                        ),
                                        sync_errors=sync_distributed_errors,
                                        video_guardrail=(
                                            None
                                            if guardrail_runners is None
                                            else functools.partial(_run_video_guardrail, guardrail_runners)
                                        ),
                                        device=executor.device,
                                    )
                                except GuardrailBlockedError as error:
                                    if (
                                        joint_sample.radar is None
                                        or error.stage != "text_guardrail"
                                        or not is_causal_multiview_config(settings)
                                    ):
                                        raise
                                    # This replica voted before sampling. Let the other replicas finish their own requests.
                                    if not keep_going and not padding:
                                        raise
                                    if padding:
                                        return results
                                    message = f"Error generating sample '{joint_sample.name}': {error}"
                                    joint_result = SampleOutputs(
                                        args=joint_sample.model_dump(mode="json"),
                                        status="error",
                                        message=message,
                                        stack_trace=traceback.format_exc(),
                                        guardrail_rejection="text_guardrail",
                                    )
                                    if saving:
                                        log.error(message)
                                if joint_result is not None:
                                    results.append(joint_result)
                                    if saving:
                                        write_sample_result(
                                            batch[0].output_dir, joint_result, resume_keys.get(batch[0].output_dir)
                                        )
                                return results
                            transfer_job = transfer_jobs[0] if len(transfer_jobs) == 1 else None
                            transfer_result: transfer_chunking.TransferChunkOutput | None = None

                            def run_transfer_loop(generate: Any) -> transfer_chunking.TransferChunkOutput:
                                assert transfer_job is not None
                                transfer_inputs, transfer_geometry, transfer_tcf = transfer_job
                                return transfer_chunking.generate_transfer_chunks(
                                    generate,
                                    model_captions,
                                    options,
                                    inputs=transfer_inputs,
                                    geometry=transfer_geometry,
                                    sample=batch[0],
                                    temporal_compression_factor=transfer_tcf,
                                    seed=seeds[0],
                                )

                            # A2 (RF-032-4 section 42.2): a caption-path multiview sample (a singleton batch whose entries carry the
                            # chunk plan) is generated chunk by chunk above the executor on EVERY rank (legacy inference.py:3804-3951:
                            # chunk k's conditioning is chunk k-1's decode and the per-camera decode is a replica collective); the
                            # request-prompt arm (G1, no plan) keeps the one-shot call below.
                            caption_chunk_job = (
                                multiview_samples[0]
                                if len(batch) == 1
                                and multiview_samples[0] is not None
                                and multiview_samples[0].plan is not None
                                else None
                            )
                            chunk_output: multiview_chunking.MultiviewChunkOutput | None = None

                            def run_caption_chunk_loop() -> multiview_chunking.MultiviewChunkOutput:
                                assert caption_chunk_job is not None and executor is not None
                                return multiview_chunking.generate_caption_chunks(
                                    executor.generate_latents,
                                    functools.partial(
                                        multiview_outputs.decode_camera_major_batch,
                                        getattr(executor, "pipeline", executor),
                                    ),
                                    caption_chunk_job,
                                    options,
                                    sample=batch[0],
                                    prompt_port=prompt_port,
                                    device=executor.device,
                                )

                            if loaded_here and (padding or not writer) and _resolved_batch is None:
                                with (
                                    self._get_timer("OmniMoTModel.generate_samples_from_batch"),
                                    measurement(generation=True),
                                ):
                                    if raw_data is not None:
                                        latents, _ = action_outputs.split_generated(
                                            self._generate_supplied_batch(
                                                batch,
                                                raw_data,
                                                use_batched_cfg=batch_use_batched_cfg,
                                                upsample_task=tasks[0],
                                                decode_vision=False,
                                            )
                                        )
                                        if len(latents) != len(batch):
                                            raise ValueError(
                                                "Inference executor returned an unexpected number of latents."
                                            )
                                    elif transfer_job is not None:
                                        run_transfer_loop(executor.generate)
                                    elif caption_chunk_job is not None:
                                        run_caption_chunk_loop()
                                    else:
                                        latents, _ = action_outputs.split_generated(
                                            executor.generate_latents(model_captions, **options)
                                        )
                                        if any(entries is not None for entries in multiview_samples):
                                            # legacy inference.py:3879 (distribute_multiview_decode=True on every rank):
                                            # the per-camera decode is a replica-wide collective, so this rank joins it
                                            # (MV3-F1).
                                            multiview_outputs.decode_camera_major_batch(
                                                getattr(executor, "pipeline", executor), latents, multiview_samples
                                            )
                                        if len(latents) != len(batch):
                                            raise ValueError(
                                                "Inference executor returned an unexpected number of latents."
                                            )
                            else:
                                if raw_data is not None:
                                    with (
                                        self._get_timer("OmniMoTModel.generate_samples_from_batch"),
                                        measurement(generation=True),
                                    ):
                                        result = self._generate_supplied_batch(
                                            batch,
                                            raw_data,
                                            use_batched_cfg=batch_use_batched_cfg,
                                            upsample_task=tasks[0],
                                        )
                                        generated, actions = action_outputs.split_generated(result)
                                elif any(entries is not None for entries in multiview_samples):
                                    # legacy inference.py:3873-3880: the camera-major latent is decoded per camera and
                                    # assembled on the CPU (decode_multiview_latent_per_view); every sample of such a batch
                                    # is multiview (the singleton batches of batching.py).
                                    with (
                                        self._get_timer("OmniMoTModel.generate_samples_from_batch"),
                                        measurement(generation=True),
                                    ):
                                        if caption_chunk_job is not None:
                                            chunk_output = run_caption_chunk_loop()
                                            result = generated = [
                                                chunk_output.vision.unsqueeze(0)
                                            ]  # [1,3,V*F_total,H,W]
                                        else:
                                            latents = executor.generate_latents(model_captions, **options)
                                            result = generated = multiview_outputs.decode_camera_major_batch(
                                                getattr(executor, "pipeline", executor), latents, multiview_samples
                                            )
                                        actions = None
                                else:
                                    with (
                                        self._get_timer("OmniMoTModel.generate_samples_from_batch"),
                                        measurement(generation=True),
                                    ):
                                        if transfer_job is not None:
                                            transfer_result = run_transfer_loop(self.generate)
                                            result: Any = [transfer_result.output_video]
                                        else:
                                            result = self.generate(model_captions, **options)
                                        generated, actions = action_outputs.split_generated(result)
                                sounds: list[Any] = [None] * len(batch)
                                if sound_outputs.sound_latents(result) is not None:
                                    # legacy: inference.py:4348-4350 (decode_sound under its timer), :4367-4377 (the V2VS prefix restore)
                                    with self._get_timer("OmniMoTModel.decode_sound"):
                                        sounds = sound_outputs.decoded_sounds(
                                            getattr(executor, "pipeline", executor),
                                            result,
                                            sound_inputs_list,
                                            [sample.model_mode for sample in batch],
                                        )
                                if transfer_result is not None:
                                    (clip,) = generated
                                    # the loop's clip spans the control length; the panels widen W by whole multiples (:2317-2322)
                                    if tuple(clip.shape[:4]) != (1, 3, transfer_job[0].total_frames, heights[0]) or (
                                        clip.shape[4] % widths[0] != 0
                                    ):
                                        raise ValueError(
                                            "Transfer chunk loop returned a clip with unexpected frame geometry."
                                        )
                                elif chunk_output is not None:
                                    assert caption_chunk_job is not None
                                    (clip,) = generated
                                    # the stitched clip spans every chunk (:3905-3911): F + (K - 1) * (F - n) frames per camera
                                    if tuple(clip.shape) != (
                                        1,
                                        3,
                                        chunk_output.total_frames * caption_chunk_job.inputs.num_views,
                                        heights[0],
                                        widths[0],
                                    ):
                                        raise ValueError(
                                            "Multiview caption-chunk loop returned a clip with unexpected frame geometry."
                                        )
                                elif not policy_batch and (
                                    len(generated) != len(batch)
                                    or any(
                                        tuple(tensor.shape)
                                        != (
                                            1,
                                            3,
                                            num_frames * (1 if entries is None else entries.multiview["num_views"]),
                                            height,
                                            width,
                                        )
                                        for tensor, num_frames, height, width, entries in zip(
                                            generated, frames, heights, widths, multiview_samples
                                        )
                                    )
                                ):
                                    raise ValueError(
                                        "Inference executor returned a decoded tensor with unexpected batch/frame geometry."
                                    )
                                if saving:
                                    prompt_key = prompt_port.input_caption_key
                                    with self._get_timer("OmniInference.save_outputs"):
                                        for index, sample in enumerate(batch):
                                            label = str(sample.output_dir)
                                            if policy_batch:
                                                action = action_outputs.action_output(actions, index)
                                                if action is None:
                                                    raise ValueError("Policy inference requires predicted actions")
                                                for caption in caption_lists[index]:
                                                    texts = caption if isinstance(caption, list) else [caption]
                                                    for text in texts:
                                                        _run_text_guardrail(guardrail_runners, label, text)
                                                files = save_data(
                                                    {"action": action},
                                                    output_dir=sample.output_dir,
                                                    output_name="output",
                                                )
                                                results.append(
                                                    SampleOutputs(
                                                        args=sample.model_dump(mode="json"),
                                                        outputs=[
                                                            SampleOutput(
                                                                content=action_outputs.action_receipt_content(action),
                                                                files=files,
                                                            )
                                                        ],
                                                    )
                                                )
                                                continue
                                            entries = multiview_samples[index]
                                            if entries is not None:
                                                # legacy inference.py:3900-3960: the chunk text through the text guardrail,
                                                # one video per camera and artifact, the manifest with the caption chunk
                                                control = control_entries[index]
                                                if chunk_output is not None:
                                                    # A2: the stitched streams, every chunk's manifest entry and the joined chunk
                                                    # texts (legacy :3905-3951); the control windows were padded and trimmed per
                                                    # chunk as the generated frames were (:1885-1889)
                                                    vision_out, control_out = chunk_output.vision, chunk_output.control
                                                    frames_per_view_out = chunk_output.total_frames
                                                    caption_chunks_out: list[dict[str, Any]] | None = (
                                                        chunk_output.caption_chunks
                                                    )
                                                    guardrail_text = chunk_output.guardrail_text
                                                else:
                                                    vision_out = generated[index]
                                                    control_out = None if control is None else control["items"][0]
                                                    frames_per_view_out = entries.multiview["frames_per_view"]
                                                    caption_chunks_out = (
                                                        None if entries.manifest is None else [entries.manifest]
                                                    )
                                                    # G1 request-prompt arm: legacy :4382 guards the batch caption
                                                    guardrail_text = (
                                                        entries.prompt_data[prompt_key][0]
                                                        if entries.chunk is None
                                                        else multiview_outputs.chunk_guardrail_text(
                                                            entries.chunk,
                                                            per_view_captions=entries.captions is not None,
                                                        )
                                                    )
                                                results.append(
                                                    multiview_outputs.save_multiview_sample(
                                                        sample,
                                                        vision=vision_out,
                                                        control=control_out,
                                                        num_views=entries.multiview["num_views"],
                                                        frames_per_view=frames_per_view_out,
                                                        caption_chunks=caption_chunks_out,
                                                        guardrail_text=guardrail_text,
                                                        run_text_guardrail=lambda name, text: _run_text_guardrail(
                                                            guardrail_runners, name, text
                                                        ),
                                                        run_video_guardrail=lambda name, video: _run_video_guardrail(
                                                            guardrail_runners, name, video
                                                        ),
                                                        debug=debug,
                                                    )
                                                )
                                                continue
                                            # legacy: inference.py:_decode_vision_latent normalizes by the decoder's
                                            # declared range; the Transfer save path (:5081) is fixed to the Wan range
                                            vision = normalize_decoded_vision(
                                                generated[index].squeeze(0),
                                                "[-1,1]"
                                                if transfer_result is not None
                                                else decoded_vision_range(pipeline),
                                            )
                                            # legacy: inference.py:4674-4681 (a51298a600c) -- the planned adapter
                                            # conversion, then the supplied-LR content crop, before guardrails and saving
                                            vision = adapt_super_resolution_output(vision, sample)
                                            if control_entries[index] is None:
                                                # D-T2-5: the original ran no guardrail on the Transfer save path (inference.py:4675-4760)
                                                for caption in caption_lists[index]:
                                                    _run_text_guardrail(guardrail_runners, label, caption)
                                                vision = _run_video_guardrail(guardrail_runners, label, vision)
                                            action = action_outputs.action_output(actions, index)
                                            sound = sounds[index]
                                            content = action_outputs.action_receipt_content(action)
                                            files = []
                                            if debug:
                                                if transfer_result is None:
                                                    payload = action_outputs.output_dump_payload(vision, action)
                                                else:
                                                    # legacy inference.py:4683-4694: the panelled [-1, 1] clip and every control clip
                                                    payload = transfer_outputs.transfer_output_payload(
                                                        generated[index], transfer_result.control_videos
                                                    )
                                                files.extend(
                                                    save_data(
                                                        {
                                                            **payload,
                                                            **sound_outputs.output_payload(sound),
                                                        },
                                                        output_dir=sample.output_dir,
                                                        output_name="output",
                                                    )
                                                )
                                            vision_file = sample.output_dir / f"vision{sample.vision_extension}"
                                            if transfer_result is not None:
                                                # legacy inference.py:4705-4717: the Transfer clip through _save_transfer_rgb (vision_model + the restored
                                                # source-size clip under transfer_output_size="original"; the transfer_geometry receipt keys, T1c)
                                                model_control = next(
                                                    iter(transfer_result.control_videos.values())
                                                )  # [1,C,T,Hm,Wm]
                                                files += transfer_outputs.save_transfer_rgb(
                                                    vision,
                                                    original_hw=transfer_job[0].original_hw,
                                                    model_hw=(model_control.shape[-2], model_control.shape[-1]),
                                                    fps=fps_values[index],
                                                    sample=sample,
                                                    content=content,
                                                )
                                                # legacy inference.py:4730-4745: one control_<hint> file per hint after the clip
                                                files += transfer_outputs.save_control_videos(
                                                    transfer_result.control_videos,
                                                    output_dir=sample.output_dir,
                                                    fps=fps_values[index],
                                                    sample=sample,
                                                    vision_frames=vision.shape[1],
                                                )
                                            else:
                                                files += _save_vision(
                                                    vision, vision_file, fps=fps_values[index], sample_args=sample
                                                )
                                            if sound is not None:
                                                # legacy: inference.py:4419-4426 (the main file gets the AAC track; the preview stays silent)
                                                audio_mux.mux_audio_into_video(
                                                    vision_file, sound, audio_info.sample_rate
                                                )
                                            results.append(
                                                SampleOutputs(
                                                    args=sample.model_dump(mode="json"),
                                                    outputs=[SampleOutput(content=content, files=files)],
                                                )
                                            )
                        if saving:
                            assert len(results) == len(batch)
                            for sample, result in zip(batch, results):
                                write_sample_result(sample.output_dir, result, resume_keys.get(sample.output_dir))
                return results

            try:
                profiler = (
                    torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=True,
                        profile_memory=True,
                        with_stack=True,
                    )
                    if profile
                    else None
                )
                save_in_warmup = warmup > 0
                profile_in_warmup = profile and save_in_warmup
                self._timer_context.append("warmup")
                try:
                    for i_warmup in range(warmup):
                        is_save_pass = i_warmup == 0
                        is_profile_pass = profile_in_warmup and i_warmup == warmup - 1
                        pass_results = run_pass(is_save_pass, profiler if is_profile_pass else contextlib.nullcontext())
                        if is_save_pass:
                            results = pass_results
                finally:
                    self._timer_context.pop()
                for i_iteration in range(num_iterations):
                    save_outputs = i_iteration == 0 and not save_in_warmup
                    if num_iterations > 1:
                        log.debug(
                            f"[{batch_index + 1}] Benchmark iteration {i_iteration + 1}/{num_iterations}",
                            rank0_only=False,
                        )
                    should_profile = i_iteration == num_iterations - 1 and profile and not profile_in_warmup
                    pass_results = run_pass(save_outputs, profiler if should_profile else contextlib.nullcontext())
                    if save_outputs:
                        results = pass_results
                if profile:
                    with sync_distributed_errors(device):
                        if rank == 0 and not padding:
                            profile_file = batch[0].output_dir / "profile.json.gz"
                            profiler.export_chrome_trace(str(profile_file))
                            log.success(f"Saved profile to '{profile_file}'")
            except Exception as error:
                if _resolved_batch is not None:
                    raise
                failure = error
                stack_trace = traceback.format_exc()
                results = (
                    []
                    if padding
                    else [
                        SampleOutputs(
                            args=sample.model_dump(mode="json"),
                            status="error",
                            message=f"Error generating sample '{sample.name}': {error}",
                            stack_trace=stack_trace,
                        )
                        for sample in batch
                    ]
                )
            if self._setup_args and (self._setup_args.enable_cpu_offload or self._setup_args.enable_layerwise_offload):
                torch.cuda.empty_cache()
            if writer:
                outputs.extend(results)
            if failure is not None:
                with sync_distributed_errors(device):
                    if writer:
                        for sample, result in zip(batch, results):
                            write_sample_result(sample.output_dir, result, resume_keys.get(sample.output_dir))
                if not keep_going:
                    # legacy: packages/cosmos3/cosmos3/common/inference.py:Inference._handle_sample_exception
                    message = results[0].message if results else f"Error generating the padding batch: {failure}"
                    raise ValueError(message) from failure
                for result in results:
                    log.error(result.message)
                if padding:
                    log.error(f"Error generating the padding batch: {failure}")
        if benchmark and _resolved_batch is None:
            with sync_distributed_errors(device):
                if rank == 0:
                    benchmark_file = output_dir / "benchmark.json"
                    benchmark_file.write_text(json.dumps(self.get_timer_results(), indent=2, sort_keys=True))
                    log.success(f"Saved benchmark to '{benchmark_file}'")
        if writer and resumed:
            generated = outputs[len(skipped) :] + resumed
            generated.sort(key=lambda result: output_order[Path(result.args["output_dir"])])
            return [*skipped, *generated]
        return outputs

    def _with_causal_cache_setup(self, view: InferenceConfigView) -> InferenceConfigView:
        """The request view with the public causal-cache switches applied to the model config, so the causal student
        and every request see the window the caller asked for (public ``inference.py``: set before model construction)."""
        apply_causal_cache_setup(
            view["model"]["config"],
            kv_cache_inference_size=self.kv_cache_inference_size,
            attention_sink_size=self.attention_sink_size,
        )
        return view

    def _student_for_view(self, view: dict[str, Any]) -> Any:
        """The causal-student admission hook (T4 block 2), the one dispatch site both load paths use."""
        return ar_requests.student_for_run(view["model"]["config"], root_config=view)

    def _pin_student_setup(
        self,
        student: Any,
        *,
        cp_size: int,
        cfgp_size: int,
        diffusion_cache_enabled: bool,
        use_separate_pipeline_vision_decode_gpu: bool,
    ) -> Any:
        """Apply the causal student's setup contract (T4 block 2) and return the pinned ``ar_setup``.

        Shared by the lazy file-request load and the eager resident load: the multiview-causal replay refusal, the
        compile / CUDA-graph / compiled-region pin and the mesh pin are decided once, here.
        """
        # T4c: a multiview causal student runs the replay eagerly only (legacy omni_mot_causal_model.py:2088)
        multiview_ar_requests.refuse_multiview_setup(
            student,
            use_torch_compile=self.use_torch_compile,
            use_separate_pipeline_vision_decode_gpu=use_separate_pipeline_vision_decode_gpu,
        )
        ar_setup = ar_requests.pin_ar_setup(
            use_torch_compile=self.use_torch_compile,
            use_cuda_graphs=self.use_cuda_graphs,
            compiled_region=self.compiled_region,
            diffusion_cache=diffusion_cache_enabled,
            cp_size=cp_size,
            cfgp_size=cfgp_size,
            pin_parallelism=student.is_sf_dmd_transfer,
        )
        self.use_torch_compile = ar_setup.use_torch_compile
        self.use_cuda_graphs = ar_setup.use_cuda_graphs
        self.compiled_region = ar_setup.compiled_region
        return ar_setup

    def _load_executor(
        self,
        snapshot: Any,
        *,
        dtype: torch.dtype,
        dp_shard_size: int,
        setup_dp_shard_size: int,
        cp_size: int,
        cfgp_size: int,
        vision_codec: VisionCodecOptions,
        codec_geometry: tuple[str | None, str | None, str],
        output_dir: Path,
    ) -> Any:
        """Load the published snapshot's executor and record the load state -- the one place that owns it.

        Both the first file request (``_run``) and the resident facade (``load_published``) load through here, so the
        compile config, the codec options and ``_loaded_codec_settings`` are computed identically for both.
        """
        from cosmos_framework.inference.loading.compile import compile_config_from_switches
        from cosmos_framework.inference.loading.pipeline import load_mot_inference

        codec_options: dict[str, Any] = {}
        if vision_codec.active:
            codec_options = {
                "vision_codec": vision_codec,
                "output_dir": output_dir,
                "sample_resolution": codec_geometry[0],
                "sample_aspect_ratio": codec_geometry[1],
                "model_resolution": codec_geometry[2],
            }
        compile_config = compile_config_from_switches(
            use_torch_compile=self.use_torch_compile,
            use_cuda_graphs=self.use_cuda_graphs,
            cuda_graph_scope=self.cuda_graph_scope,
            compiled_region=self.compiled_region,
            compile_dynamic=self.compile_dynamic,
            dp_shard_size=setup_dp_shard_size,
            cp_size=cp_size,
            cfgp_size=cfgp_size,
            ep_size=self.ep_size,
            ar_post_saturation_mode=self.ar_post_saturation_mode,
            device=self.device,
        )
        setup = self._setup_args
        if setup and (setup.enable_cpu_offload or setup.enable_layerwise_offload):
            codec_options["cpu_offload"] = True
        if self.fsdp_separate_reasoner_mlp:
            codec_options["fsdp_separate_reasoner_mlp"] = True
        # legacy built the reasoner's visual tower with every Nano / Super load (include_visual: true in the registry
        # document), so the handle a caller keeps answers a later reasoner medium or native I2V upsampling
        if bundles_visual_tower(snapshot):
            codec_options["include_visual"] = True
        if self.attention_io_layout != "sequence_sharded":
            codec_options["attention_io_layout"] = self.attention_io_layout
        # A resolved Hub path loads as a local directory. Retain its revision on the resident executor.
        if getattr(snapshot, "revision", None) is not None:
            codec_options["revision"] = snapshot.revision
        if setup and setup.quantization_method is not None and snapshot.is_modelopt_fp8:
            raise ValueError("The checkpoint is already quantized with ModelOpt FP8.")
        if setup and setup.quantization_method is not None and dp_shard_size > 1:
            raise ValueError("Load-time quantization requires replicated weights (dp_shard_size=1).")
        if self.moe_backend is not None:
            codec_options["moe_backend"] = self.moe_backend
        executor = load_mot_inference(
            snapshot.path,
            device=self.device,
            dtype=dtype,
            local_files_only=True,
            dp_shard_size=dp_shard_size,
            cp_size=cp_size,
            cfgp_size=cfgp_size,
            ep_size=self.ep_size,
            **codec_options,
            compile_config=compile_config,
        )
        if setup and setup.quantization_method is not None:
            from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
            from cosmos_framework.runtime.transforms.quantization import apply_quantization_inplace

            apply_quantization_inplace(
                executor.pipeline.net,
                QuantizationConfig(
                    method=setup.quantization_method,
                    fp8_granularity=setup.quantization_fp8_granularity,
                    include_regex=list(setup.quantization_include_regex),
                    exclude_regex=list(setup.quantization_exclude_regex),
                ),
            )
        if setup and (setup.mixed_precision_first_steps or setup.mixed_precision_last_steps):
            from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
            from cosmos_framework.runtime.transforms.fp8 import install_mixed_precision_runtime

            install_mixed_precision_runtime(
                executor.pipeline.net,
                QuantizationConfig(
                    mixed_precision_first_steps=setup.mixed_precision_first_steps,
                    mixed_precision_last_steps=setup.mixed_precision_last_steps,
                    mixed_precision_reasoner_policy=setup.mixed_precision_reasoner_policy,
                    mixed_precision_w8a16_cache=setup.mixed_precision_w8a16_cache,
                ),
                activation_dtype=dtype,
            )
        if setup and (setup.enable_cpu_offload or setup.enable_layerwise_offload or setup.prefill_text_kv):
            from cosmos_framework.inference.optimization.component_offload import install_text_prefill

            install_text_prefill(executor.pipeline, setup, self.device)
        self.executor = executor
        self._executor_supplied = False
        self._loaded_codec_settings = (vision_codec, codec_geometry if vision_codec.compiles else None)
        apply_causal_cache_setup(
            getattr(getattr(executor, "pipeline", executor), "config", None),
            kv_cache_inference_size=self.kv_cache_inference_size,
            attention_sink_size=self.attention_sink_size,
        )
        return executor

    def load_published(self, setup_args: OmniSetupArgs) -> None:
        """Load the published checkpoint now, as the first file request would (the resident callers' eager load).

        Resident callers (benchmarks, viewers, serving) read ``model.parallel_dims`` and the model config right after
        construction; the route's lazy load sits inside the request run. This performs that run's load sequence --
        parallelism, config view, causal-student pin, codec options, compile config -- through the same helpers, and
        records the codec geometry from the setup's ``sample_overrides``, which :meth:`generate_prepared_batch`
        forwards to every later run so the recorded and the requested settings agree.
        """
        if self.executor is not None:
            return
        _, world_size = _rank_world_size()
        requested = {
            "checkpoint_path": self.checkpoint_path,
            "parallelism_preset": self.parallelism_preset,
            "dp_shard_size": self.dp_shard_size,
            "cp_size": self.cp_size,
            "cfgp_size": self.cfgp_size,
            "ep_size": self.ep_size,
            "model_memory_bytes": _model_memory_bytes(self.checkpoint_path),
        }
        # A resolved setup still carries the caller's original choice of automatic degrees.
        auto_cfgp = self.cfgp_size == 0 or getattr(setup_args, "_auto_cfgp", False)
        if auto_cfgp and self.cfgp_size > 1:
            requested["cfgp_size"] = 0
        setup, (dp_shard_size, cp_size, cfgp_size), provisional_error = _initial_parallelism(
            requested, world_size, allow_serial_cfg=auto_cfgp
        )
        if world_size > 1 and not dist.is_initialized():
            _init_distributed()
        with sync_distributed_errors(torch.device(self.device)):
            requests_radar = getattr(setup_args.sample_overrides, "requests_radar", None)
            radar_requested = requests_radar is not None and requests_radar()
            snapshot = DiffusersSnapshot.from_pretrained(
                resolve_public_model(self.checkpoint_path),
                revision=self.revision,
                local_files_only=self.local_files_only,
            )
            view = self._with_causal_cache_setup(_request_view(snapshot, None))
            self._active_view = view
            model_config = view["model"]["config"]
            if (radar_requested or auto_cfgp) and multiview_ar_requests.is_causal_radar_config(model_config):
                radar_cfgp_size = (
                    multiview_ar_requests.causal_radar_cfgp_size(
                        model_config, 0 if auto_cfgp else self.cfgp_size, use_torch_compile=self.use_torch_compile
                    )
                    if radar_requested
                    else 1
                )
                if radar_cfgp_size != self.cfgp_size and provisional_error is None:
                    requested["cfgp_size"] = radar_cfgp_size
                    if getattr(setup_args, "_auto_cp", False):
                        requested["cp_size"] = 0
                    setup = _setup_parallelism(**requested, world_size=world_size)
                    dp_shard_size, cp_size, cfgp_size = _resolve_parallelism(
                        **requested, world_size=world_size, setup=setup
                    )
            elif provisional_error is not None:
                raise provisional_error
            student = self._student_for_view(view)
            if student is not None:
                ar_setup = self._pin_student_setup(
                    student,
                    cp_size=cp_size,
                    cfgp_size=cfgp_size,
                    diffusion_cache_enabled=setup_args.diffusion_cache,
                    use_separate_pipeline_vision_decode_gpu=setup_args.use_separate_pipeline_vision_decode_gpu,
                )
                cp_size, cfgp_size = ar_setup.cp_size, ar_setup.cfgp_size
            vision_codec = VisionCodecOptions(
                use_vae_decode_compile=setup_args.use_vae_decode_compile,
                use_vae_encode_compile=setup_args.use_vae_encode_compile,
                use_taehv_super_decoder=setup_args.use_taehv_super_decoder,
                use_separate_pipeline_vision_decode_gpu=setup_args.use_separate_pipeline_vision_decode_gpu,
            )
            vision_codec.validate()
            codec_geometry = _codec_geometry(setup_args.sample_overrides, model_config["resolution"])
        require_matching_inference_mesh((dp_shard_size, cp_size, cfgp_size, self.ep_size))
        self._load_executor(
            snapshot,
            dtype=_inference_dtype(model_config),
            dp_shard_size=dp_shard_size,
            setup_dp_shard_size=setup.dp_shard_size,
            cp_size=cp_size,
            cfgp_size=cfgp_size,
            vision_codec=vision_codec,
            codec_geometry=codec_geometry,
            output_dir=setup_args.output_dir,
        )
