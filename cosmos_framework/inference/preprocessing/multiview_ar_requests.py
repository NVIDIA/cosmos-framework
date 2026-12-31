# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multiview causal students on the standalone route (RF-032-4 T4c, admission side; ``rf030_docs/t4_admission/t4c_admission_note.md``).

The A-arm -- the Sim-Auto multiview Transfer AR of ``multiview_ar.py:1887-2165`` -- is selected by legacy with
``is_causal_multiview_config`` (``utils/multiview.py:26-30``: ``video_temporal_causal`` and a multiview teacher-forcing KV
implementation). This module gives the recogniser (``ar_requests.recognise_causal_student``) the facet of such a student the
admission and the driver read, and the setup refusal legacy raises in the model (``omni_mot_causal_model.py:2088``: the
multiview replay runs eagerly only). The request-side checks (the restored ``_validate_multiview_options`` hunks,
``check_causal_multiview_options``) and the ``ARRequest`` view inputs follow in the next slices.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    canonical_teacher_forcing_kv_implementation,
)
from cosmos_framework.data.generator.processors.multiview import is_causal_multiview_config
from cosmos_framework.inference.preprocessing.multiview_entries import PER_VIEW_CAPTIONS_KEY
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:  # the request schema imports this module function-locally (T args.py:2362); no runtime cycle
    from cosmos_framework.inference.preprocessing.omni_requests import (
        OmniSampleArgs,
        OmniSampleOverrides,
    )

MULTIVIEW_KV_IMPLEMENTATIONS: tuple[str, ...] = ("multiview_flex_kv", "multiview_maskless_kv")
"""The two-way multiview replay selector (``_uses_multiview_replay_kv``) and its former name, which published configs carry."""

AR_MULTIVIEW_SEPARATE_DECODE_REFUSED = "Causal multiview inference does not support a separate VAE decode GPU."
"""Legacy's text (inference_simulation.py:794, the causal entry); the route's --use-separate-pipeline-vision-decode-gpu knob."""
ROLLING_KV_OPTIONS_REFUSED = (
    "Use rolling_kv_cache_chunks/rolling_kv_sink_chunks without framewise or quantized KV options."
)
ROLLING_CONTROL_VISIBILITY_REFUSED = "Rolling replay requires causal control visibility."
ROLLING_PREFIX_REFUSED = "Rolling replay currently supports zero or one initial target frame per sensor, in every view."
ROLLING_SAMPLER_REFUSED = "Rolling replay sampler_mode must match the checkpoint's fixed-step sampler configuration."
"""The config- and request-level rules of legacy's rolling validator (rolling_kv/rolling_transfer_ar.py:217-258, verbatim texts),
refused before the model for a rolling student; the loop keeps its own checks behind them."""
AR_MULTIVIEW_COMPILE_REFUSED = (
    "Multiview transfer AR requires eager attention (the original refuses a compiled model, "
    "omni_mot_causal_model.py:2088); run a multiview causal student with --no-use-torch-compile "
    "(CUDA graphs follow torch.compile)."
)


@dataclasses.dataclass(frozen=True)
class MultiviewStudent:
    """What the published ``model.config`` says about a multiview causal student beyond the single-view facts."""

    kv_implementation: str
    """``teacher_forcing_kv_implementation``: ``multiview_flex_kv``, or its former name ``multiview_maskless_kv``."""
    attention_scope: str | None
    """``teacher_forcing_replay_policy.multiview_attention_scope`` (``decomposed`` on the production rigs)."""
    num_view_embeddings: int
    """``diffusion_expert_config.num_view_embeddings``: > 0 means the rig view embedding reads MADS camera ids (12 on the auto rig)."""
    base_fps: float
    """``diffusion_expert_config.base_fps``: the sensor clock legacy defaults ``fps`` to for a causal multiview config (args.py:2369-2371)."""
    per_view_captions: bool
    """The exported caption layout, a ROOT key of config.json (``inference.py:2969``): one caption per camera, so per-view caption
    files are required (the released Nano-Sim-Auto records true)."""
    rolling: bool
    """``rolling_kv_cache_chunks`` / ``rolling_prompt_policy == "segmented"``: the rolling replay branch of the driver (the public
    Nano-Sim-Auto student rolls: chunks 2, sink 1, segmented prompts)."""
    has_lidar_tokenizer: bool
    """A LiDAR tokenizer in the config: the joint RGB/LiDAR arm (``ar_multiview_joint``, T4d)."""


def _read(config: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping (the parsed root config) or an attribute view (OmegaConf settings)."""
    if config is None:
        return default
    value = config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)
    return default if value is None else value


def multiview_student_facet(model_config: Any, root_config: Any = None) -> MultiviewStudent | None:
    """The facet when legacy's predicate selects the multiview replay; None for every single-view student.

    ``root_config`` is the published ``config.json`` document: legacy reads the exported caption layout there
    (``inference.py:2969``, ``getattr(hf_model.config, PER_VIEW_CAPTIONS_KEY, False)`` on the ROOT HF config), not in ``model.config``.
    """
    selector = SimpleNamespace(
        video_temporal_causal=_read(model_config, "video_temporal_causal", False),
        teacher_forcing_kv_implementation=_read(model_config, "teacher_forcing_kv_implementation"),
    )
    if not is_causal_multiview_config(selector):
        return None
    policy = _read(model_config, "teacher_forcing_replay_policy")
    expert = _read(model_config, "diffusion_expert_config")
    scope = _read(policy, "multiview_attention_scope")
    return MultiviewStudent(
        kv_implementation=str(selector.teacher_forcing_kv_implementation),
        attention_scope=None if scope is None else str(scope),
        num_view_embeddings=int(_read(expert, "num_view_embeddings", 0) or 0),
        base_fps=float(_read(expert, "base_fps", 30)),
        per_view_captions=bool(_read(root_config, PER_VIEW_CAPTIONS_KEY, False)),
        rolling=_read(model_config, "rolling_kv_cache_chunks") is not None
        or _read(model_config, "rolling_prompt_policy") == "segmented",
        has_lidar_tokenizer=_read(model_config, "lidar_tokenizer") is not None,
    )


AR_MULTIVIEW_VISION_ONLY = "Multiview transfer AR supports vision-only models."
"""Legacy's text (multiview_ar.py:1909): a multiview replay student with action or sound generation is refused."""
AR_MULTIVIEW_PREFIX_REFUSED = "Multiview transfer AR only supports contiguous prefix conditioning from frame 0; got condition frame indexes {indexes}."
"""Legacy's text (multiview_ar.py ``multiview_conditioned_prefix_length``), raised here before the model sees the pack."""
AR_MULTIVIEW_STUDENT_REQUIRED = (
    "Multiview transfer AR requires model.config.teacher_forcing_kv_implementation='multiview_flex_kv' "
    "(or its former name 'multiview_maskless_kv'), got {implementation!r}."
)
"""The generic path's check (legacy inference.py:4101-4111), naming the multiview replay selector the causal entry admits."""
JOINT_SINGLE_CHUNK_REQUIRED = "Joint inference supports one caption chunk; set use_first_chunk_only=True."
"""Legacy's text (inference_simulation.py:313): the joint camera + LiDAR arm of a student without segmented prompts generates one
caption chunk (a segmented one never reaches the check, :287)."""
ROLLING_SEGMENTS_REQUIRED = (
    "A segmented rolling student's sample over more than one caption chunk needs its prompt segments "
    "(multiview_rolling_entries.rolling_generation_entries)."
)
"""The route's own guard: such a sample is one rolling sample over every kept chunk and never a chunk-0-only one."""
ROLLING_KV_CHUNKS_REQUIRED = "Segmented prompting requires rolling_kv_cache_chunks."
"""Legacy's text (inference_simulation.py:461-462, ``generate_rolling_sample``)."""


@dataclasses.dataclass(frozen=True)
class MultiviewARInputs:
    """The view side of an admitted multiview autoregressive sample (names agreed with Sessions D and A, 2026-10-30)."""

    entries: Any
    """The route's chunk-0 ``multiview_entries.MultiviewEntries`` exactly as the bidirectional branch builds them: the
    camera-major target / control items, captions, prompt data, system prompt and the executor's ``control=`` / ``multiview=``
    entries (A's prep arm takes the entry pair)."""
    per_view_captions: bool
    """The snapshot's caption layout (``MultiviewStudent.per_view_captions``)."""
    condition_frame_indexes_vision: tuple[int, ...]
    """Per-view-local conditioned pixel frames: a contiguous prefix from 0 (refused otherwise), () without conditioning."""
    condition_count: int
    """The conditioned latent frames per view (``latent_frames_for_pixel_frames`` of the prefix); the driver re-derives it
    from the prefill pack's condition mask as legacy does (MV:2022-2027) and cross-checks."""
    kv_implementation: str
    lidar: Any | None = None
    """T4d: the LiDAR side of a joint camera + LiDAR sample (``lidar_ar_requests.LidarARInputs``), None for camera-only requests."""


def refuse_multiview_ar_request(
    sample: OmniSampleArgs | OmniSampleOverrides, *, student: Any, settings: Any, entries: Any
) -> None:
    """What legacy raises inside its iterator (MV:1887-2060) or never supports on the route, refused before the model."""
    facet = getattr(student, "multiview", None)
    if facet is None:
        raise ValueError(
            AR_MULTIVIEW_STUDENT_REQUIRED.format(implementation=_read(settings, "teacher_forcing_kv_implementation"))
        )
    if bool(_read(settings, "action_gen", False)) or bool(_read(settings, "sound_gen", False)):
        raise ValueError(AR_MULTIVIEW_VISION_ONLY)
    plan = getattr(entries, "plan", None)
    joint = sample.is_joint_cam_lidar_transfer
    if getattr(entries, "rolling_segments", None) is not None:
        # a segmented rolling student's prompt segments (one rolling sample over every kept chunk, inference_simulation.py:448-565)
        if _read(settings, "rolling_kv_cache_chunks") is None:
            raise ValueError(ROLLING_KV_CHUNKS_REQUIRED)
    elif plan is not None and len(plan.chunks) > 1:
        # inference_simulation.py:302-313 (a student without segmented prompts): every kept chunk is loaded first and the joint
        # arm refuses more than one with legacy's text; the camera-only arm generates them one after another
        # (``pipelines/interactive/ar_multiview_chunking``, tracked change follow-up 3c)
        if joint:
            raise ValueError(JOINT_SINGLE_CHUNK_REQUIRED)
        if not runs_caption_chunk_loop(settings):
            raise ValueError(ROLLING_SEGMENTS_REQUIRED)
    indexes = [int(i) for i in entries.inputs.condition_frame_indexes_vision]
    if indexes != list(range(len(indexes))):
        raise ValueError(AR_MULTIVIEW_PREFIX_REFUSED.format(indexes=indexes))
    if facet.rolling:
        refuse_rolling_student(student, indexes)


def runs_caption_chunk_loop(settings: Any) -> bool:
    """A camera-only sample of a student without segmented prompts takes legacy's caption-chunk loop around the causal chunk
    generator (inference_simulation.py:287, :302-386; ``pipelines/interactive/ar_multiview_chunking``); a segmented student's
    sample is one rolling sample over every kept chunk. The joint arm never reaches the question (its own entry)."""
    return _read(settings, "rolling_prompt_policy") != "segmented"


def refuse_rolling_student(student: Any, indexes: list[int]) -> None:
    """The rules of legacy's ``_validate_rolling_transfer`` that the request and the config decide (texts verbatim): no framewise
    or quantized KV options, causal control visibility, at most the first frame conditioned per sensor, the sampler mode matching the
    fixed-step configuration (true by construction of the facet students' kind)."""
    if (
        getattr(student, "kv_cache_dtype", None) is not None
        or getattr(student, "kv_cache_inference_size", None) is not None
        or getattr(student, "attention_sink_size", 0)
    ):
        raise ValueError(ROLLING_KV_OPTIONS_REFUSED)
    policy = getattr(student, "replay_policy", None) or {}
    if _read(policy, "control_visibility") != "causal":
        raise ValueError(ROLLING_CONTROL_VISIBILITY_REFUSED)
    if indexes not in ([], [0]):
        raise ValueError(ROLLING_PREFIX_REFUSED)
    if (getattr(student, "t_list", None) is not None) != (getattr(student, "sampler_mode", None) == "distilled"):
        raise ValueError(ROLLING_SAMPLER_REFUSED)


def refuse_multiview_setup(
    student: Any, *, use_torch_compile: bool, use_separate_pipeline_vision_decode_gpu: bool = False
) -> None:
    """Legacy runs the multiview replay eagerly only (``omni_mot_causal_model.py:2088``) and its causal entry refuses a separate
    VAE decode GPU (``inference_simulation.py:794``); the route refuses both knobs up front for a multiview student."""
    if getattr(student, "multiview", None) is None:
        return
    if use_torch_compile:
        raise ValueError(AR_MULTIVIEW_COMPILE_REFUSED)
    if use_separate_pipeline_vision_decode_gpu:
        raise ValueError(AR_MULTIVIEW_SEPARATE_DECODE_REFUSED)


def is_causal_radar_config(config: Any) -> bool:
    return (
        _read(config, "video_temporal_causal", False)
        and _read(config, "teacher_forcing_kv_implementation") == "multiview_flex_kv"
        and _read(config, "causal_training_strategy") == "teacher_forcing"
        and _read(config, "radar_tokenizer") is not None
    )


def causal_radar_cfgp_size(config: Any, cfgp_size: int, *, use_torch_compile: bool) -> int:
    """Resolve automatic CFG parallelism before constructing a radar-capable causal mesh."""
    if is_causal_radar_config(config):
        refuse_causal_radar_cfgp(cfgp_size)
        if use_torch_compile:
            raise ValueError("Causal radar requires eager execution. Pass --no-use-torch-compile.")
        return 1
    return cfgp_size


def refuse_causal_radar_cfgp(cfgp_size: int) -> None:
    if cfgp_size > 1:
        raise ValueError("Causal radar inference requires one CFG rank. Set cfgp_size=1.")


# --- T scripts/inference_simulation.py:88-160, verbatim (the route's log and selector bound above) ---------------------


def check_causal_multiview_options(sample: OmniSampleOverrides, config: Any) -> None:
    """Check the options consumed by the causal RGB/joint helper."""
    causal_multiview = sample.multiview is not None and is_causal_multiview_config(config)
    if not causal_multiview:
        if (
            sample.save_latents
            or sample.ar_use_text_cache
            or sample.joint_ar_use_persistent_kv
            or sample.lidar_condition_path is not None
            or sample.num_lidar_condition_frames
        ):
            raise ValueError("Latent saving and causal LiDAR/cache options require causal multiview inference.")
        return
    if not sample.autoregressive or sample.multiview.is_view_completion:
        raise ValueError("Causal multiview inference requires autoregressive=True without view completion.")
    if sample.ar_use_text_cache and sample.radar is None:
        if (
            canonical_teacher_forcing_kv_implementation(config.teacher_forcing_kv_implementation) != "multiview_flex_kv"
            or getattr(config, "rolling_prompt_policy", None) != "segmented"
            or getattr(config, "rolling_kv_cache_chunks", None) is None
        ):
            raise ValueError("--ar-use-text-cache requires segmented rolling multiview_flex_kv replay AR inference.")
        if (
            config.compile.enabled
            or config.compile.use_cuda_graphs
            or config.compile.ar_post_saturation_mode not in ("default", "static-compile")
        ):
            raise ValueError(
                "--ar-use-text-cache supports eager or post-saturation static-compile execution; "
                "disable global torch compilation and CUDA graphs."
            )
    if not (sample.is_multiview_transfer or sample.is_joint_sensor_transfer):
        raise ValueError("Causal multiview inference requires per-camera transfer controls.")
    if sample.control_guidance != 1.0:
        raise ValueError("Causal multiview inference requires control_guidance=1.0.")
    if getattr(config, "fixed_step_sampler_config", None) is not None and sample.guidance != 1.0:
        log.warning(
            f"Sample '{sample.name}': overriding guidance={sample.guidance} with guidance=1.0 "
            "for distilled causal multiview inference; guidance is already distilled into the student."
        )
        sample.guidance = 1.0
    if sample.radar is not None:
        if (
            getattr(config, "causal_training_strategy", None) != "teacher_forcing"
            or config.teacher_forcing_kv_implementation != "multiview_flex_kv"
            or getattr(config, "fixed_step_sampler_config", None) is not None
            or getattr(config, "rolling_kv_cache_chunks", None) is not None
            or getattr(config, "rolling_prompt_policy", None) == "segmented"
            or getattr(config, "kv_cache_inference_size", None) not in (None, 0)
            or getattr(config, "attention_sink_size", 0)
        ):
            raise ValueError("Radar causal inference requires non-rolling stage-1 multiview_flex_kv replay.")
        if sample.joint_ar_use_persistent_kv:
            raise ValueError("Causal radar does not support joint_ar_use_persistent_kv.")
        if sample.ar_use_text_cache:
            raise ValueError("Causal radar does not support ar_use_text_cache.")
        if sample.guidance_interval is not None:
            raise ValueError(
                "Causal radar currently applies text guidance on every denoising step; omit guidance_interval."
            )
        if sample.normalize_cfg:
            raise ValueError("Causal radar requires normalize_cfg=False.")
        if sample.save_latents:
            raise ValueError("Causal radar latent output uses radar.write_kpi_dump; omit save_latents.")
        if _read(config, "radar_tokenizer") is None:
            raise ValueError("Radar causal inference requires a radar tokenizer.")
        if _read(_read(config, "compile"), "enabled", False):
            raise ValueError("Causal radar requires eager execution. Disable compile.enabled.")
        if _read(_read(config, "teacher_forcing_replay_policy"), "control_visibility") != "causal":
            raise ValueError("Radar causal inference requires causal control visibility.")
    joint_lidar = sample.is_joint_cam_lidar_transfer or sample.is_joint_cam_lidar_radar_transfer
    if joint_lidar and sample.lidar is not None:
        if getattr(config, "lidar_tokenizer", None) is None:
            raise ValueError("Joint generation requires an experiment with a LiDAR tokenizer.")
        if sample.fps != 30:
            raise ValueError(
                "Causal joint RGB/LiDAR inference requires --fps 30 to match the MADS/Hyperion source-frame clock."
            )
        if sample.normalize_cfg:
            raise ValueError("Joint inference requires normalize_cfg=False.")
        # Option checks run before transfer defaults populate num_conditional_sweeps.
        # Causal sampling supports one initial target sweep, using either the
        # shared measured-prefix inputs or the legacy prepared-tensor options.
        if sample.lidar.condition_path is not None or sample.lidar.num_conditional_sweeps is not None:
            if sample.lidar_condition_path is not None or sample.num_lidar_condition_frames:
                raise ValueError("Use either lidar.condition_path or top-level lidar_condition_path, not both.")
            if sample.lidar.num_conditional_sweeps not in (None, 1):
                raise ValueError("Causal multiview inference supports only one initial LiDAR sweep.")
            if sample.lidar.condition_path is None:
                raise ValueError("lidar.num_conditional_sweeps requires lidar.condition_path.")
    if sample.num_lidar_condition_frames:
        if not joint_lidar or sample.lidar_condition_path is None:
            raise ValueError("LiDAR prefix conditioning requires joint inference and lidar_condition_path.")
        if sample.lidar_condition_path.suffix != ".pt" or not sample.lidar_condition_path.is_file():
            raise ValueError("lidar_condition_path must be a local prepared .pt tensor.")
    elif sample.lidar_condition_path is not None:
        raise ValueError("Set num_lidar_condition_frames=1 to consume lidar_condition_path.")
    if sample.joint_ar_use_persistent_kv:
        if not sample.is_joint_cam_lidar_transfer:
            raise ValueError("--joint-ar-use-persistent-kv requires joint RGB/LiDAR autoregressive inference.")
        if getattr(config, "rolling_kv_cache_chunks", None) is not None:
            raise ValueError("Rolling inference uses a separate cache path; disable --joint-ar-use-persistent-kv.")


def check_causal_radar_shift(sample: OmniSampleOverrides, config: Any) -> None:
    """Check the radar schedule once the request's shared shift is resolved."""
    if sample.radar is None or not is_causal_multiview_config(config):
        return
    sampling = _read(config, "rectified_flow_inference_config")
    if sample.shift_radar is not None:
        if _read(sampling, "scheduler_type", "unipc") != "unipc":
            raise ValueError("shift_radar requires the UniPC sampler.")
        if sample.shift_radar != sample.shift and _read(sampling, "plateau_schedule") is not None:
            raise ValueError(
                "plateau_schedule requires shift_radar to equal shift. Omit shift_radar to use the shared schedule."
            )
    elif (configured_shift := _read(sampling, "shift_radar")) is not None:
        log.warning(
            f"Sample '{sample.name}': causal radar uses the shared shift and ignores "
            f"rectified_flow_inference_config.shift_radar={configured_shift}. "
            f"Set shift_radar={configured_shift} on the inference request to use it."
        )
