# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Admission of causal (autoregressive) students on the standalone route: T4 block 2 (`rf030_docs/t4_admission/plan.md`).

Three things the route needed before any autoregressive sample could run:

1. a product-agnostic recogniser of the causal student from the published ``model.config`` -- the stage rule the original
   kept inside its direct-resize Transfer gate (``packages/cosmos3/cosmos3/args.py:1850-1891``, route
   ``omni_requests.py:1775-1813``), lifted out so Sim-Transfer, Sim-Bimanual and Sim-Auto students share one reading:
   ``video_temporal_causal`` + ``causal_training_strategy`` + ``fixed_step_sampler_config`` (+ ``simulation_mode``) ->
   kind TF / TF-dCM / SF-DMD -> ``sampler_mode`` rf / distilled;
2. the request-time checks the original ran on its autoregressive path and the route never reached: the PyAV decoder
   major (``transfer.py:152-162``, Transfer requests only) and the trained-horizon warning (``transfer.py:348-353``,
   ``:1596-1612``); the SF-DMD frame caps / shift (``_apply_sf_dmd_transfer_inference_contract``) and the ``autoregressive``
   default (``_build_interactive_data``) already run inside the route's ``build_sample`` and are only read back here;
3. the SF-DMD runtime ("setup") contract the original applied in ``build_setup`` (``args.py:2822-2872``, route
   ``omni_requests.py:2769-2822``) -- cp = cfgp = 1, diffusion cache off, CUDA graphs follow torch.compile, compiled region
   ``language`` -- expressed as a value the inferencer applies before it loads the executor (plan D8 / D-T4-6: for T4a every
   recognised student is pinned this way; the original pinned SF-DMD Transfer checkpoints only -- declared narrowing).

The result is one frozen ``ARRequest`` that block 3's driver (``inference/pipelines/interactive/ar_video.py``) consumes;
nothing here imports the driver or ``trainer.*``. The driver's presence is discovered with ``importlib.util.find_spec``
(D-T4-10): when it is absent the inferencer keeps its refusals verbatim.
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from cosmos_framework.inference.preprocessing import (
    control_requests,
    multiview_ar_requests,
)
from cosmos_framework.inference.preprocessing.batching import supplied_sample_media
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleArgs

if TYPE_CHECKING:
    import torch

    from cosmos_framework.inference.preprocessing.action import ActionSampleInputs


CausalStudentKind = Literal["TF", "TF_DCM", "SF_DMD"]
SamplerMode = Literal["rf", "distilled"]
ARMode = Literal["video_transfer", "text2video", "image2video", "forward_dynamics", "text2video_action_conditioned"]

AR_DRIVER_MODULE = "cosmos_framework.inference.pipelines.interactive.ar_video"
# The Interactive request fields a recognised student admits (``InteractiveDataOverrides``; legacy args.py:1946-2046).
# ``action_condition`` (T4b): legacy inference.py:4129-4130 selects the forward_dynamics loop for it.
# ``kv_cache_frustum_path``: legacy args.py:2949-2952 admits it on autoregressive image2video / forward_dynamics.
# ``sigma_diffusion_forcing``: legacy inference.py:4411-4417 puts it on the model config before the single-view loop
# (ar_dispatch); the Transfer and multiview loops never read it there either.
AR_REQUEST_FIELDS = frozenset(
    {
        "autoregressive",
        "ar_use_text_cache",
        "joint_generation",
        "save_latents",
        "action_condition",
        "kv_cache_frustum_path",
        "sigma_diffusion_forcing",
    }
)

# legacy transfer.py:348-353 -- longest autoregressive-transfer horizon seen in training, in latent frames.
_MAX_TRAINED_AR_TRANSFER_LATENT_FRAMES = 51
_MAX_TRAINED_AR_TRANSFER_LATENT_FRAMES_CHUNKWISE = 151

UNSUPPORTED_CAUSAL_STAGE = (
    "This checkpoint is causal (video_temporal_causal) but not one of the supported autoregressive stages: a Stage 1 "
    "teacher_forcing checkpoint without a fixed sampler, a Stage 2 teacher_forcing_dcm checkpoint with a fixed sampler, "
    "or a Stage 3 SF-DMD checkpoint with a fixed sampler (causal_training_strategy={strategy!r}, "
    "fixed_step_sampler_config={fixed_step}, simulation_mode={simulation_mode!r})."
)
AR_DRIVER_ABSENT = (
    "This checkpoint is an autoregressive (causal) student; the autoregressive driver "
    f"({AR_DRIVER_MODULE}) is not part of this installation."
)
AR_SINGLE_SAMPLE_BATCHES = (
    "Autoregressive students generate one sample at a time: run with max_num_seqs=1 (the default) and without "
    "max_model_len packing."
)
# legacy omni_mot_causal_model.py:2076-2077 (the loop's own text): the multiview / Transfer dispatches never read the
# geometry in legacy (inference.py:4540-4592 hands it to the single-view loop only), so they are refused here with it.
AR_FRUSTUM_SINGLE_VIEW_ONLY = "Frustum retrieval supports single-view image2video/forward_dynamics only"
AR_ACTION_CONDITION_REQUIRES_ACTION_MODE = (
    "action_condition=True selects the forward_dynamics loop (legacy inference.py:4129-4130), which needs preloaded action "
    "data on this route (omni_mot_causal_model.py:2407-2410; streamed actions are the driver's .send protocol, not a file "
    "request): use model_mode=forward_dynamics with action_path (and vision_path for frame 0)."
)


def ar_context_parallel_refused(*, mode: str, cp_size: int) -> str:
    """Context parallelism on a single-view autoregressive request (RF-032-4 §42.3, A3 narrowing N-1, F2; multiview lifted by
    retirement row 11, text2video / image2video / forward_dynamics by the tracked change follow-up).

    Legacy supports cp > 1 on the multiview causal loops (token broadcast over the cp group, ``multiview_ar.py:1474`` /
    ``:1934``; the CP4/CFGP1 reference run of ``docs/ar_video_generation.md:41-56``) and on the single-view text2video /
    image2video / forward_dynamics loops (its dispatch has no cp refusal, ``inference.py:4470-4592``), and refuses it inside
    the ``video_transfer`` branch of the single-view loop (``omni_mot_causal_model.py:2140-2142``, kept verbatim in
    ``ar_video.iter_ar_latents``). The route runs all of those under cp as legacy does. A hint-free ``model_mode=video2video``
    request is the one single-view case left: legacy hands the loop ``mode='video2video'``, which the loop rejects
    (``omni_mot_causal_model.py:2056-2069``, ``Invalid mode``), so the route's image2video-prefix reading of it has no
    same-mesh oracle and stays refused at admission."""
    return (
        f"Context parallelism (cp_size={cp_size}) is not admitted for {mode} autoregressive generation on the standalone "
        "route: legacy's single-view loop rejects this mode ('Invalid mode: video2video'), so there is no same-mesh oracle "
        "for it (RF-032-4 §42.3 F2). Resubmit with --cp-size 1."
    )


def ar_supplied_executor_mesh_refused(*, cp_size: int, cfgp_size: int) -> str:
    """The SF-DMD Transfer contract pins cp = cfgp = 1 (A3, RF-032-4 §42.3): a launch re-derives its replica layout on the
    pinned mesh (legacy pins the args before the mesh exists, args.py:2871-2872); a supplied executor's mesh cannot be."""
    return (
        "The SF-DMD Transfer runtime contract pins cp_size = cfgp_size = 1, but the supplied executor was built with "
        f"cp_size={cp_size} cfgp_size={cfgp_size}; build the executor on a cp_size=1, cfgp_size=1 mesh."
    )


def joint_lidar_admitted(student: Any) -> bool:
    """T4d: the joint camera + LiDAR arm is admitted for a multiview causal student whose checkpoint carries a LiDAR tokenizer."""
    facet = getattr(student, "multiview", None)
    return facet is not None and bool(getattr(facet, "has_lidar_tokenizer", False))


def ar_driver_available() -> bool:
    """D-T4-10: the driver is discovered, never imported from shared code."""
    return importlib.util.find_spec(AR_DRIVER_MODULE) is not None


def student_for_run(model_config: Any, *, root_config: Any = None) -> CausalStudent | None:
    """What the inferencer asks before loading: the recognised student when the driver is installed, else the released
    route's unchanged refusal of the six-key SF-DMD Transfer student (RF-032-4 D2) and None for every other checkpoint
    (a causal checkpoint without the six keys is still refused later by the bidirectional path's autoregression check).
    """
    if ar_driver_available():
        return recognise_causal_student(model_config, root_config=root_config)
    if control_requests.is_sf_dmd_transfer_config(
        model_config if isinstance(model_config, Mapping) else _plain_six_keys(model_config)
    ):
        raise ValueError(control_requests.SF_DMD_STUDENT_REFUSED)
    return None


def _plain_six_keys(model_config: Any) -> dict[str, Any]:
    policy = _value(model_config, "teacher_forcing_replay_policy")
    return {
        "fixed_step_sampler_config": _value(model_config, "fixed_step_sampler_config"),
        "video_temporal_causal": _value(model_config, "video_temporal_causal"),
        "teacher_forcing_frames_per_chunk": _value(model_config, "teacher_forcing_frames_per_chunk"),
        "teacher_forcing_replay_policy": None
        if policy is None
        else {
            key: _value(policy, key)
            for key in ("control_visibility", "controls_read_strict_past_clean_rgb", "clean_pass_causality")
        },
    }


def _value(config: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping (the parsed root config) or an attribute view (OmegaConf settings)."""
    if config is None:
        return default
    if isinstance(config, Mapping):
        value = config.get(name, default)
    else:
        value = getattr(config, name, default)
    return default if value is None else value


def fixed_step_t_list(model_config: Any) -> tuple[float, ...] | None:
    """The distilled schedule as the driver consumes it: floats, without a terminal 0.0.

    The original's sampler appends the terminal 0.0 itself (omni_mot_causal_model.py:3210-3231) and its scheduler export
    strips it (`_convert_model_to_diffusers._resolve_fixed_step_sampler_config`); None for a non-distilled checkpoint.
    """
    fixed_step = _value(model_config, "fixed_step_sampler_config")
    if fixed_step is None:
        return None
    t_list = _value(fixed_step, "t_list")
    if not t_list:
        raise ValueError("fixed_step_sampler_config is set, but t_list is missing or empty.")
    values = [float(t) for t in t_list]
    if values[-1] == 0.0:
        values = values[:-1]
    if not values:
        raise ValueError("fixed_step_sampler_config.t_list cannot contain only the terminal 0.0.")
    return tuple(values)


@dataclass(frozen=True)
class CausalStudent:
    """What the published ``model.config`` says about the autoregressive student (interface frozen with Session D)."""

    kind: CausalStudentKind
    sampler_mode: SamplerMode
    distilled_num_steps: int | None
    t_list: tuple[float, ...] | None
    frames_per_chunk: int
    """``teacher_forcing_frames_per_chunk``: latent frames generated per autoregressive step (1 for the Transfer students,
    2 for the Bimanual Stage-1 recipe)."""
    kv_cache_inference_size: int | None
    attention_sink_size: int
    kv_cache_dtype: str | None
    replay_policy: Mapping[str, Any] | None
    causal_training_strategy: str | None
    is_self_forcing: bool
    is_sf_dmd_transfer: bool
    """The six-key Transfer request-time contract (``control_requests.is_sf_dmd_transfer_config``): a distilled causal
    Transfer student with the causal replay policy (Stage 2 TF-dCM or Stage 3 SF-DMD); frame caps and shift apply."""
    multiview: multiview_ar_requests.MultiviewStudent | None = None
    """T4c: the facet of a multiview causal student (legacy ``is_causal_multiview_config``; ``multiview_ar_requests``), None for
    every single-view student."""


def recognise_causal_student(model_config: Any, *, root_config: Any = None) -> CausalStudent | None:
    """None for a bidirectional checkpoint; the student for a supported causal stage; ValueError otherwise.

    The stage rule is the original's (args.py:1850-1891): a self-forcing checkpoint (``simulation_mode == self_forcing``)
    uses its distilled sampler whatever strategy its config inherited; exported students omit ``simulation_mode`` and are
    read as Stage 1 (``teacher_forcing``, no fixed sampler), Stage 2 (``teacher_forcing_dcm`` + fixed sampler) or Stage 3
    (``none`` + fixed sampler). Nothing here requires ``teacher_forcing_frames_per_chunk == 1``: that is the direct-resize
    Transfer gate's own condition and stays there.
    """
    if not bool(_value(model_config, "video_temporal_causal", False)):
        return None
    strategy = _value(model_config, "causal_training_strategy")
    simulation_mode = _value(model_config, "simulation_mode")
    t_list = fixed_step_t_list(model_config)
    is_self_forcing = simulation_mode == "self_forcing"
    kind: CausalStudentKind | None = None
    if is_self_forcing:
        kind = "SF_DMD" if t_list is not None else None
    elif strategy == "teacher_forcing" and t_list is None:
        kind = "TF"
    elif strategy == "teacher_forcing_dcm" and t_list is not None:
        kind = "TF_DCM"
    elif strategy == "none" and t_list is not None:
        kind = "SF_DMD"
    multiview = multiview_ar_requests.multiview_student_facet(model_config, root_config)
    if multiview is not None:
        # T4c: the multiview replay path never reads the single-view stage rule; it samples distilled when a fixed-step
        # sampler is configured and rf otherwise (inference_simulation.py:248 `is_student`, multiview_ar.py:1414-1416), whatever
        # strategy the config inherited (the public Nano-Sim-Auto student: teacher_forcing + fixed sampler, no simulation_mode)
        kind = "SF_DMD" if t_list is not None else "TF"
    if kind is None:
        raise ValueError(
            UNSUPPORTED_CAUSAL_STAGE.format(
                strategy=strategy,
                fixed_step="present" if t_list is not None else "absent",
                simulation_mode=simulation_mode,
            )
        )
    replay_policy = _value(model_config, "teacher_forcing_replay_policy")
    plain_policy: Mapping[str, Any] | None
    if replay_policy is None:
        plain_policy = None
    elif isinstance(replay_policy, Mapping):
        plain_policy = dict(replay_policy)
    else:  # an OmegaConf node or an attrs value
        plain_policy = {
            key: getattr(replay_policy, key)
            for key in ("control_visibility", "controls_read_strict_past_clean_rgb", "clean_pass_causality")
            if hasattr(replay_policy, key)
        }
    sink = _value(model_config, "attention_sink_size", 0)
    kv_size = _value(model_config, "kv_cache_inference_size")
    kv_dtype = _value(model_config, "kv_cache_dtype")
    plain_config: dict[str, Any] = {
        "fixed_step_sampler_config": _value(model_config, "fixed_step_sampler_config"),
        "video_temporal_causal": True,
        "teacher_forcing_frames_per_chunk": _value(model_config, "teacher_forcing_frames_per_chunk"),
        "teacher_forcing_replay_policy": plain_policy,
    }
    return CausalStudent(
        kind=kind,
        sampler_mode="rf" if kind == "TF" else "distilled",
        distilled_num_steps=None if t_list is None else len(t_list),
        t_list=t_list,
        frames_per_chunk=int(_value(model_config, "teacher_forcing_frames_per_chunk", 1) or 1),
        kv_cache_inference_size=None if kv_size is None else int(kv_size),
        attention_sink_size=int(sink or 0),
        kv_cache_dtype=None if kv_dtype is None else str(kv_dtype),
        replay_policy=plain_policy,
        causal_training_strategy=None if strategy is None else str(strategy),
        is_self_forcing=is_self_forcing,
        is_sf_dmd_transfer=control_requests.is_sf_dmd_transfer_config(plain_config),
        multiview=multiview,
    )


# --- request-time checks the original ran on its autoregressive path ------------------------------------------------


def require_causal_transfer_pyav() -> None:
    """Require the decoder major used to establish causal Transfer parity (transfer.py:152-162, verbatim)."""
    import av

    version = str(av.__version__)
    major = version.partition(".")[0]
    if not major.isdecimal() or int(major) != 18:
        raise RuntimeError(
            "Causal Transfer inference requires PyAV >=18,<19 for bit-exact control decoding; "
            f"found PyAV {version}. Use Python >=3.11 and reinstall the project dependencies."
        )


def latent_frames_for_pixel_frames(pixel_frames: int, temporal_compression_factor: int) -> int:
    """Return the latent count ``T = 1 + ceil((F - 1) / tcf)`` produced by the VAE (transfer.py:370-372)."""
    return 1 + math.ceil((pixel_frames - 1) / temporal_compression_factor)


def trained_horizon_warning(latent_frames: int, frames_per_chunk: int) -> str | None:
    """The original's horizon notice (transfer.py:1600-1612 / :2098-2110); None inside the trained horizon."""
    max_trained_latent_frames = (
        _MAX_TRAINED_AR_TRANSFER_LATENT_FRAMES_CHUNKWISE
        if frames_per_chunk > 1
        else _MAX_TRAINED_AR_TRANSFER_LATENT_FRAMES
    )
    if latent_frames <= max_trained_latent_frames:
        return None
    return (
        f"Requested {latent_frames} latent frames but AR transfer checkpoints were trained on clips of at "
        f"most {max_trained_latent_frames} latent frames; quality may degrade past the trained horizon."
    )


# --- the runtime ("setup") contract, D8 ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ARSetupContract:
    """The pinned runtime for an autoregressive student (omni_requests.py:2769-2822 expressed as a value)."""

    use_torch_compile: bool
    use_cuda_graphs: bool
    compiled_region: str = "language"
    diffusion_cache: bool = False
    cp_size: int = 1
    cfgp_size: int = 1
    cfgp_enabled: bool = False
    transitions: tuple[str, ...] = ()
    """``field=current->required`` for every value the contract overrode (the original logs them as one warning)."""


def pin_ar_setup(
    *,
    use_torch_compile: bool,
    use_cuda_graphs: bool,
    compiled_region: str,
    diffusion_cache: bool,
    cp_size: int,
    cfgp_size: int,
    pin_parallelism: bool = True,
) -> ARSetupContract:
    """``_apply_sf_dmd_transfer_setup_contract`` on the route's run-time knobs.

    CUDA graphs follow torch.compile (compile without graphs retraces every frame; graphs without compile is a
    contradiction and raises), the compiled region is the decoder blocks, the diffusion cache is disabled.
    ``cp_size`` / ``cfgp_size`` of 0 are the route's "derive from the world size" defaults and count as 1 here.

    ``pin_parallelism`` is the scope of legacy's mesh pin (A3, RF-032-4 §42.3): ``build_setup`` (args.py:2949-2954) applies
    the contract only to the SF-DMD Transfer student (``_apply_sf_dmd_transfer_setup_contract`` returns at :2837-2839 for
    every other checkpoint), whose cp / cfgp become 1 with the warning; the TF / TF-dCM / action students keep the mesh the
    inferencer validated (``cfgp_enabled`` then feeds ``cfg_active``, the loop's ``guidance != 1.0 or cfgp_enabled``,
    omni_mot_causal_model.py:2208). The per-path refusals stay where legacy has them (cp on ``video_transfer``
    omni_mot_causal_model.py:2140-2142, cfgp on the rolling replay rolling_transfer_ar.py:227-228 and the joint loop
    multiview_ar.py:1444-1445). When the pin changes the mesh the inferencer re-derives its replica layout on the pinned
    degrees, as legacy's pinned args do before the mesh is built (args.py:2871-2872)."""
    if use_cuda_graphs and not use_torch_compile:
        raise ValueError(
            "SF-DMD Transfer CUDA graphs require torch.compile; pass --use-torch-compile together with "
            "--use-cuda-graphs (or --no-use-torch-compile for the eager runtime)."
        )
    pinned_compile = bool(use_torch_compile)
    pinned_graphs = pinned_compile
    cp_size, cfgp_size = cp_size or 1, cfgp_size or 1
    pinned_cp, pinned_cfgp = (1, 1) if pin_parallelism else (cp_size, cfgp_size)
    runtime_requirements: tuple[tuple[str, Any, Any], ...] = (
        ("use_cuda_graphs", bool(use_cuda_graphs), pinned_graphs),
        ("compiled_region", compiled_region, "language"),
        ("diffusion_cache", bool(diffusion_cache), False),
        ("cp_size", cp_size, pinned_cp),
        ("cfgp_size", cfgp_size, pinned_cfgp),
    )
    transitions = tuple(
        f"{field}={current!r}->{required!r}" for field, current, required in runtime_requirements if current != required
    )
    return ARSetupContract(
        use_torch_compile=pinned_compile,
        use_cuda_graphs=pinned_graphs,
        cp_size=pinned_cp,
        cfgp_size=pinned_cfgp,
        cfgp_enabled=pinned_cfgp > 1,
        transitions=transitions,
    )


def setup_contract_log_line(contract: ARSetupContract) -> str | None:
    """The original's warning text, or None when nothing was overridden."""
    if not contract.transitions:
        return None
    return "Applying the SF-DMD Transfer runtime contract; overriding " + ", ".join(contract.transitions) + "."


# --- the admitted request -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ARRequest:
    """One admitted autoregressive sample, as block 3's driver consumes it (shape frozen with Session D, 2026-10-29).

    ``total_frames`` is the final pixel-frame horizon: the resolved sample already carries the SF-DMD caps
    (``_apply_sf_dmd_transfer_inference_contract`` inside ``build_sample``) and, for Transfer, the media stage's chunk
    alignment; the driver applies no second cap. ``student.frames_per_chunk`` is the only chunk-size field.
    """

    student: CausalStudent
    setup: ARSetupContract
    mode: ARMode
    sample: OmniSampleArgs
    total_frames: int
    latent_frames: int
    prefix_frame_count: int
    """Conditioned latent frames yielded immediately and seeded into the caches (image2video / video2video prefixes;
    omni_mot_causal_model.py:2363-2385): ``latent_frames_for_pixel_frames(num_conditional_frames, tcf)`` when the sample
    conditions on frames, else 0."""
    num_video_frames_per_chunk: int | None
    temporal_compression_factor: int
    fps: float
    seed: int
    guidance: float
    guidance_interval: Any
    num_steps: int
    shift: float
    normalize_cfg: bool
    has_negative_prompt: bool
    """``cfg_active = guidance != 1 and has_negative_prompt`` decides whether the unconditional caches exist (CM:2208)."""
    cfg_active: bool
    condition_frame_indexes_vision: tuple[int, ...]
    share_vision_temporal_positions: bool
    ar_use_text_cache: bool
    save_latents: bool
    joint_generation: bool
    transfer_output_size: str | None
    original_hw: tuple[int, int] | None
    control: Any | None
    """The T1 media stage (``control_requests.TransferSampleInputs``) for ``video_transfer``; None otherwise."""
    action: ActionSampleInputs | SuppliedARBatch | None = None
    """T4b: the action arm's ``ActionSampleInputs`` (``preprocessing/action``: ``batch`` in legacy ``get_action_sample_data``
    shape, ``height`` / ``width`` / ``num_frames`` from the action geometry rule, ``input_video_key``, ``prompt_data``) of a
    forward_dynamics request; None otherwise. The driver's adapter hands ``[action.batch]`` to the executor's prep (agreed
    with Session D 2026-10-29). A prepared-batch call's :class:`SuppliedARBatch` rides here too; the dispatch runs it
    through the raw-batch loop instead of the prep."""
    horizon_warning: str | None = None
    # the loaded conditioning clip of the generic modes (image2video / video2video prefixes): [3,H,W] or [3,T,H,W]
    # normalized, the very tensor the bidirectional path hands generate_latents as conditioning_images[i]; None for
    # Transfer and text2video (D's adapter reads it for S2's prepare_generation_inputs; D ask 2026-10-29)
    conditioning_image: torch.Tensor | None = None
    caption: str | None = None
    """The inferencer's formatted caption for the plain modes (``get_prompt_sample_data``: the JSON prompt's resolution /
    duration / fps metadata rewritten, the resolution sentence appended to a plain caption) -- legacy's generic batch carried it
    (inference.py:2320 ``_get_prompt_sample_data``) and its AR iterator tokenized that, not the raw request prompt. None on the
    Transfer / action / multiview arms, which format their own."""
    negative_caption: str | None = None
    """The formatted negative caption (``negative_metadata_mode``); "" when legacy's ``neg_<caption>`` key would be absent."""
    multiview: multiview_ar_requests.MultiviewARInputs | None = None
    """T4c: the view side of a multiview sample (``multiview_ar_requests``): the chunk-0 entries, the caption layout, the
    per-view prefix and its latent count, the KV layout; None for every single-view sample. ``mode`` is ``video_transfer``
    and ``control`` None for it (the camera-major control rides in the entries); ``total_frames`` / ``latent_frames`` are
    per view; ``cfg_active`` follows the multiview rule ``guidance != 1 or cfgp`` (MV:2057)."""
    joint_ar_use_persistent_kv: bool = False
    frustum_geometry: dict[str, Any] | None = None
    """The loaded ``kv_cache_frustum_path`` geometry of a single-view image2video / forward_dynamics request (legacy
    inference.py:4540-4549), the loop's ``frustum_geometry`` keyword; None without the field."""


@dataclass(frozen=True)
class SuppliedARBatch:
    """The caller-owned batch of a prepared-batch call (legacy ``OmniInference.generate_batch``'s ``data_batch``) that the
    autoregressive loop runs as it is: a dataset batch (camera navigation, action evaluation) carries its own action
    tensors, domain ids and sequence plan, which the request prep has no fields for."""

    batch: dict[str, Any]
    num_frames: int
    """Pixel frames of the supplied clip: the loop generates the batch's own frames (no request cap, as in legacy)."""
    camera_geometry: dict[str, Any] | None = None
    """The batch's ``_camera_geometry`` entry (RGB-aligned ``c2w`` poses + ``fps``), the ``camera_batch`` pose source of
    ``kv_cache_frustum_path``; None when the batch carries none."""


def supplied_ar_batch(
    sample: OmniSampleArgs, data_batch: dict[str, Any], *, input_video_key: str
) -> SuppliedARBatch | None:
    """The supplied batch of an autoregressive sample that only the raw-batch loop can receive, else None.

    legacy inference.py:4335-4434 ran every supplied batch of an autoregressive sample through
    ``iter_samples_from_batch_autoregressive(data_batch, ...)``. The route's request loop already receives the supplied
    caption and conditioning clip of a text2video / image2video sample; what it cannot receive is a forward_dynamics
    batch (the action arm's batch is built from ``action_path``) and the camera poses a camera dataset attaches for
    ``kv_cache_frustum_path``. Those take the raw-batch loop, as in legacy.
    """
    if not getattr(sample, "autoregressive", False):
        return None
    camera_geometry: dict[str, Any] | None = None
    if getattr(sample, "kv_cache_frustum_path", None) is not None:
        # legacy inference.py:4385-4394 -- AR requires one sample. Keep geometry out of model packing while preserving
        # the per-sample association through dataset batching.
        camera_geometry = data_batch.pop("_camera_geometry", [None])[0]
    action_conditioned = getattr(sample, "action_condition", False) or sample.model_mode == ModelMode.FORWARD_DYNAMICS
    if not action_conditioned and camera_geometry is None:
        return None
    media = supplied_sample_media(data_batch[input_video_key][0])  # [C,T,H,W] or [1,C,T,H,W]
    return SuppliedARBatch(batch=data_batch, num_frames=int(media.shape[-3]), camera_geometry=camera_geometry)


def ar_mode_for(sample: OmniSampleArgs, *, has_control: bool) -> ARMode:
    """The original call sites' mode selection: Transfer when a hint is present (transfer.py:1410 ``video_transfer``);
    otherwise legacy inference.py:4129-4134 -- ``action_condition=True`` selects ``forward_dynamics`` whatever the
    model_mode, else the model_mode's own loop (forward_dynamics, text2video, image2video; video2video without a hint
    conditions like image2video). ``text2video_action_conditioned`` is a loop mode the original reached only from training
    callbacks (every_n_draw_ar_sample.py), never from a file request, so admission never emits it."""
    if has_control:
        return "video_transfer"
    mode = sample.model_mode
    if getattr(sample, "action_condition", False) or mode == ModelMode.FORWARD_DYNAMICS:
        return "forward_dynamics"
    if mode == ModelMode.TEXT2VIDEO:
        return "text2video"
    if mode in (ModelMode.IMAGE2VIDEO, ModelMode.VIDEO2VIDEO):
        return "image2video"
    raise ValueError(f"Autoregressive generation does not support model_mode={mode.value!r}.")


def admit_ar_request(
    sample: OmniSampleArgs,
    *,
    student: CausalStudent,
    setup: ARSetupContract,
    temporal_compression_factor: int,
    control: Any | None = None,
    action: ActionSampleInputs | SuppliedARBatch | None = None,
    seed: int | None = None,
    conditioning_image: torch.Tensor | None = None,
    multiview: Any | None = None,
    lidar: Any | None = None,
    caption: str | None = None,
    negative_caption: str | None = None,
) -> ARRequest:
    """Build the ``ARRequest`` for a resolved sample (``build_sample`` done, ``autoregressive`` resolved True).

    ``seed`` is the per-sample seed the inferencer resolved (``_fallback_seed`` when the request left it unset); without
    it the sample's own ``seed`` must be set.
    ``multiview`` is the chunk-0 ``MultiviewEntries`` of a multiview sample (T4c; the dispatch ran
    ``multiview_ar_requests.refuse_multiview_ar_request`` first), None otherwise; ``lidar`` its ``LidarARInputs`` for a joint
    camera + LiDAR sample (T4d), None otherwise.
    """
    if seed is None:
        seed = getattr(sample, "seed", None)
    if seed is None:
        raise ValueError("The sample has no resolved seed; pass the seed the inferencer resolved for it.")
    if not getattr(sample, "autoregressive", False):
        raise ValueError("The resolved sample is not autoregressive; the causal student needs autoregressive=true.")
    if temporal_compression_factor <= 0:
        raise ValueError("temporal_compression_factor must be positive.")
    has_control = control is not None
    has_multiview = multiview is not None
    if has_multiview and student.multiview is None:
        raise ValueError(multiview_ar_requests.AR_MULTIVIEW_STUDENT_REQUIRED)
    mode = ar_mode_for(sample, has_control=has_control or has_multiview)
    if setup.cp_size > 1 and mode == "image2video" and sample.model_mode == ModelMode.VIDEO2VIDEO:
        # A3: legacy refuses cp inside the SINGLE-VIEW video_transfer branch of the loop (kept verbatim in the driver, so that
        # mode passes here) and runs text2video / image2video / forward_dynamics and the multiview arms under cp; the route
        # does the same. Only the hint-free video2video prefix, which legacy's loop rejects at any cp, is refused here.
        raise ValueError(ar_context_parallel_refused(mode="video2video", cp_size=setup.cp_size))
    frustum_geometry: dict[str, Any] | None = None
    if getattr(sample, "kv_cache_frustum_path", None) is not None:
        if has_multiview or mode not in ("image2video", "forward_dynamics"):
            raise ValueError(AR_FRUSTUM_SINGLE_VIEW_ONLY)
        from cosmos_framework.inference.preprocessing.frustum_geometry import load_frustum_geometry

        # legacy inference.py:4385-4394: a camera-trajectory sample's batch or a supplied camera-navigation batch
        # supplies the camera_batch pose source (preprocessing/camera_trajectory, supplied_ar_batch); without one that
        # source reports its own missing-input error
        frustum_geometry = load_frustum_geometry(
            sample.kv_cache_frustum_path,
            getattr(sample, "action_path", None),
            getattr(action, "camera_geometry", None),
        )
    if mode == "forward_dynamics" and action is None:
        # action_condition on a non-action-mode request: legacy fails later in the loop (CM:2407-2410); on the file route
        # that is always a request error, refused here
        raise ValueError(AR_ACTION_CONDITION_REQUIRES_ACTION_MODE)
    if has_control:
        if not getattr(sample, "share_vision_temporal_positions", False):
            # legacy transfer.py:1283-1328 -- the causal Transfer batch requires shared temporal positions.
            raise ValueError("Autoregressive Transfer requires share_vision_temporal_positions=true.")
        require_causal_transfer_pyav()
        total_frames = int(control.total_frames)
        fps = float(control.output_fps)
        original_hw: tuple[int, int] | None = tuple(control.original_hw)  # type: ignore[assignment]
    elif has_multiview:
        # T4c: the camera-major multiview sample generates frames_per_view frames for every camera (MV:1941-1946);
        # the conditioned prefix is the per-view-local contiguous run of frames the dispatch admitted
        total_frames = int(multiview.inputs.num_frames_per_view)
        fps = float(sample.fps)
        original_hw = None
    else:
        # the loop runs the batch's frames: an action arm builds num_frames of them, a camera-trajectory sample
        # camera_num_frames when set (legacy inference.py:2427-2428), a supplied batch its own clip
        total_frames = int(sample.num_frames) if action is None else int(action.num_frames)
        fps = float(sample.fps)
        original_hw = None
    latent_frames = latent_frames_for_pixel_frames(total_frames, temporal_compression_factor)
    conditional_frames = (
        len(multiview.inputs.condition_frame_indexes_vision)
        if has_multiview
        else int(getattr(sample, "num_conditional_frames", 0) or 0)
    )
    if not has_control and mode == "image2video":
        # image2video / video2video prefixes: the conditioned frames of the request's vision input
        indexes = tuple(int(i) for i in (getattr(sample, "condition_frame_indexes_vision", None) or ()))
        conditional_frames = max(conditional_frames, len(indexes))
    prefix_frame_count = (
        latent_frames_for_pixel_frames(conditional_frames, temporal_compression_factor) if conditional_frames > 0 else 0
    )
    # the legacy call sites' rule, not the driver's: a distilled student samples with guidance 1.0
    # (inference.py:4085-4086, transfer.py:1406-1407); the request's guidance stays for the rf student
    guidance = 1.0 if student.sampler_mode == "distilled" else float(sample.guidance)
    negative_prompt = getattr(sample, "negative_prompt", None)
    # inference.py:4234 reads the batch's neg_<caption> key; get_sample_data writes it iff the sample's negative prompt is set
    has_negative_prompt = (
        bool(negative_caption)
        if negative_caption is not None  # the formatted negative decides, as the batch's neg_<caption> key did
        else bool(negative_prompt)
    )
    view_inputs = (
        multiview_ar_requests.MultiviewARInputs(
            entries=multiview,
            per_view_captions=multiview.captions
            is not None,  # the entries' layout (built from the root key, inference.py:2969)
            condition_frame_indexes_vision=tuple(int(i) for i in multiview.inputs.condition_frame_indexes_vision),
            condition_count=prefix_frame_count,
            kv_implementation=str(student.multiview.kv_implementation),
            lidar=lidar,
        )
        if has_multiview
        else None
    )
    return ARRequest(
        student=student,
        setup=setup,
        mode=mode,
        sample=sample,
        total_frames=total_frames,
        latent_frames=latent_frames,
        prefix_frame_count=prefix_frame_count,
        num_video_frames_per_chunk=getattr(sample, "num_video_frames_per_chunk", None),
        temporal_compression_factor=int(temporal_compression_factor),
        fps=fps,
        seed=int(seed),
        guidance=guidance,
        guidance_interval=getattr(sample, "guidance_interval", None),
        num_steps=int(sample.num_steps),
        shift=float(sample.shift),
        normalize_cfg=bool(sample.normalize_cfg),
        has_negative_prompt=has_negative_prompt,
        caption=caption,
        negative_caption=negative_caption,
        # single-view: CM:2208 `guidance != 1 and has_negative_prompt`; multiview: MV:2057 `guidance != 1.0 or cfgp_enabled`
        cfg_active=(guidance != 1.0 or setup.cfgp_enabled)
        if has_multiview
        else (guidance != 1.0 and has_negative_prompt),
        condition_frame_indexes_vision=view_inputs.condition_frame_indexes_vision
        if view_inputs is not None
        else tuple(int(i) for i in (getattr(sample, "condition_frame_indexes_vision", None) or ())),
        share_vision_temporal_positions=bool(
            multiview.inputs.share_vision_temporal_positions
            if has_multiview
            else getattr(sample, "share_vision_temporal_positions", False)
        ),
        ar_use_text_cache=bool(getattr(sample, "ar_use_text_cache", False)),
        joint_ar_use_persistent_kv=bool(getattr(sample, "joint_ar_use_persistent_kv", False)),
        save_latents=bool(getattr(sample, "save_latents", False)),
        joint_generation=bool(getattr(sample, "joint_generation", False)),
        transfer_output_size=getattr(sample, "transfer_output_size", None),
        original_hw=original_hw,
        control=control,
        action=action,
        horizon_warning=trained_horizon_warning(latent_frames, student.frames_per_chunk) if has_control else None,
        conditioning_image=conditioning_image,
        multiview=view_inputs,
        frustum_geometry=frustum_geometry,
    )
