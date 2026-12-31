# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import math
import os
import re
import warnings
from collections.abc import Mapping
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, TypeVar, cast

import pydantic
import pynvml
from typing_extensions import Self, assert_never, override
from tyro.conf import Suppress
from tyro.conf import arg as tyro_arg

from cosmos_framework.checkpoint.loading import CheckpointDirHf
from cosmos_framework.configs.core.flags import SMOKE, TRAINING
from cosmos_framework.configs.core.serialization import (
    CONFIG_DIR,
    PACKAGE_DIR,
    deserialize_config_dict,
)
from cosmos_framework.data.generator.conditioning.high_resolution_adapter import (
    ResolutionAdapterPlan,
    ResolutionAdapterPolicy,
    build_resolution_adapter_plan,
    fit_super_resolution_content_size,
)
from cosmos_framework.data.generator.processors.image_resize import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_PADDING_CONSTANT,
)
from cosmos_framework.data.generator.processors.multiview import (
    is_causal_multiview_config,
    safe_multiview_camera_name,
)
from cosmos_framework.inference.loading.mot import MoEBackendChoice
from cosmos_framework.inference.preprocessing.request_types import (
    CameraPoseConvention as PoseConvention,
)

# isort: split
from cosmos_framework.datasets.generator.multiview.caption_chunks import load_multiview_caption_chunks
from cosmos_framework.datasets.generator.multiview.caption_format import first_caption_paragraph
from cosmos_framework.datasets.generator.utils import (
    CAPABILITY_ONLY_RESOLUTIONS as _CAPABILITY_ONLY_RESOLUTIONS,
)
from cosmos_framework.datasets.generator.utils import IMAGE_ONLY_RESOLUTIONS
from cosmos_framework.inference.preprocessing.requests import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    ArgsBase,
    CfgpSize,
    CheckpointConfig,
    CheckpointType,
    ConfigFileType,
    OverridesBase,
    ResolvedDirectoryPath,
    ResolvedFilePath,
    ResolvedFilePathOrUrl,
    SampleArgs,
    SampleOverrides,
    SetupArgs,
    SetupOverrides,
    StrEnum,
    Training,
    _deep_merge,
    current_launch_dir,
    download_file,
)
from cosmos_framework.inference.preprocessing.resolution_presets import (
    IMAGE_RES_SIZE_INFO,
    VIDEO_RES_SIZE_INFO,
)
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.configs.base.defaults.high_resolution import ResolutionCapability
    from cosmos_framework.contracts.inference import InferenceModelSettings
    from cosmos_framework.inference.pipelines.omni import OmniInference


# The release omits the batched streaming Transfer receiver even when its public training support is enabled.
_TRANSFER_AVAILABLE: bool = (
    find_spec("cosmos_framework.inference.pipelines.interactive.ar_streaming_transfer") is not None
)


@cache
def _load_modality_defaults(model_mode: str) -> dict[str, Any]:
    default_file = PACKAGE_DIR / f"defaults/{model_mode}/sample_args.json"
    if not default_file.exists():
        raise FileNotFoundError(f"Missing modality defaults: {default_file}")
    data = json.loads(default_file.read_text())
    neg_file = data.pop("negative_prompt_file", None)
    if neg_file is not None:
        neg_path = PACKAGE_DIR / "defaults" / neg_file
        if not neg_path.exists():
            raise FileNotFoundError(f"Missing negative prompt file: {neg_path}")
        data["negative_prompt"] = json.dumps(json.loads(neg_path.read_text()))
    return data


def _load_transfer_negative_prompt_file(path: str | Path) -> str:
    """Load a JSON negative caption file for transfer inference.

    The file is looked up with the same candidates (``_negative_prompt_file_candidates``) as the not-found
    check that runs just before this is called, so ``defaults/`` is only tried for a bare filename. A longer
    path whose last component happens to match a ``defaults/`` file is not loaded from there.
    """
    candidates = _negative_prompt_file_candidates(str(path))
    for candidate in candidates:
        if candidate.is_file():
            return json.dumps(json.loads(candidate.read_text()))
    raise FileNotFoundError(f"Missing negative prompt file: {path} (tried {', '.join(str(c) for c in candidates)})")


def _negative_prompt_file_candidates(v: str) -> list[Path]:
    """Where a ``negative_prompt_file`` is looked for, in order.

    The launch folder (so a file next to where the run starts keeps working), the current folder (the
    spec's folder while a spec file is validated) and, for a bare filename only, ``defaults/``. The launch
    folder is read when the sample is parsed, not when this module is imported, so a process that changes
    folder after import still resolves against the folder it ran the spec from.
    """
    path = Path(v).expanduser()
    candidates = [path] if path.is_absolute() else [current_launch_dir() / path, Path.cwd() / path]
    if path.name == v:
        candidates.append(PACKAGE_DIR / "defaults" / v)
    return list(dict.fromkeys(candidates))


def _resolve_negative_prompt_file(v: str | None) -> str | None:
    """Pin a found ``negative_prompt_file`` to an absolute path while the spec's folder is known.

    A file that is not found is kept as written and is not an error here: whether it matters depends on
    whether the sample ends up reading it, which is decided when the sample is built
    (``_build_transfer_data``). There it fails only that sample, so ``--skip-invalid-samples``
    can skip it, or it is reported as a warning when another negative caption wins.
    """
    if v is None:
        return None
    defaults_path = PACKAGE_DIR / "defaults" / v
    for candidate in _negative_prompt_file_candidates(v):
        if candidate.is_file():
            # A defaults/ name stays a bare name, as the defaults loader and shipped specs expect.
            return v if candidate == defaults_path else str(candidate.absolute())
    return v


NegativePromptFile = Annotated[str, pydantic.AfterValidator(_resolve_negative_prompt_file)]

Guidance = Annotated[float, pydantic.Field(ge=0, le=7)]
GuidanceInterval = tuple[pydantic.NonNegativeFloat, pydantic.NonNegativeFloat]
PromptUpsamplerProbability = Annotated[float, pydantic.Field(ge=0, le=1)]
ControlGuidance = Annotated[float, pydantic.Field(ge=0, le=10)]
TeacherForcingKVImplementation = Literal["multiview_flex_kv", "multiview_maskless_kv", "singleview_threeway_kv"]
TeacherForcingControlVisibility = Literal["global", "causal", "current"]
TeacherForcingCleanPassCausality = Literal["frame", "chunk"]
TeacherForcingMultiviewAttentionScope = Literal["all_views", "same_view", "decomposed"]
CameraNumFrames = Annotated[int, pydantic.Field(ge=2)]
CameraActionNormalization = Literal["scale", "global_asinh"]


class SamplingArgs(ArgsBase):
    num_steps: pydantic.PositiveInt
    guidance: Guidance
    guidance_interval: GuidanceInterval | None
    control_guidance: ControlGuidance = 1.0
    control_guidance_interval: GuidanceInterval | None = None
    normalize_cfg: bool
    shift: float
    shift_radar: pydantic.PositiveFloat | None = None
    sigma_max: float


class SamplingOverrides(OverridesBase):
    """Sampling arguments for 'OmniMoTModel.generate_samples'."""

    num_steps: pydantic.PositiveInt | None = None
    """Number of steps for the diffusion model."""
    guidance: Training[Guidance | None] = None
    """Guidance scale for the diffusion model."""
    guidance_interval: Training[GuidanceInterval | None] = None
    """Guidance interval for the diffusion model."""
    control_guidance: Training[ControlGuidance | None] = None
    """Control-CFG scale for transfer inference. 1.0 (default) matches current
    single-branch behaviour; > 1.0 amplifies control adherence, < 1.0 weakens
    it. Adds one extra denoising forward per step when != 1.0."""
    control_guidance_interval: Training[GuidanceInterval | None] = None
    """Timestep interval [lo, hi] (0–1000) in which control-CFG is applied; None
    applies it on every step."""
    normalize_cfg: Training[bool | None] = None
    """If True, normalize the CFG output."""
    shift: Training[float | None] = None
    """Shift in the UniPC sampler. Ignored when sampler='edm'."""
    shift_radar: Training[pydantic.PositiveFloat | None] = None
    """Radar's own UniPC sampling shift for joint camera + radar generation (inference only; training keeps the
    shared grid). Radar steps on the same base steps warped by this shift while cameras and LiDAR keep ``shift``.
    If omitted, causal inference uses the shared shift. Bidirectional inference uses
    ``rectified_flow_inference_config.shift_radar`` when configured, or the shared shift otherwise.
    The gain was measured on the legacy radar DiT only and is empirical: training
    puts every stream on one grid, so sampling sees (camera, radar) timestep pairs it never trained on. Requires
    sampler='unipc'. Admitted on a multiview request to a checkpoint that publishes a radar tokenizer; and the
    request must carry a radar hint: a multiview request without one (camera-only, camera + control hint, camera +
    LiDAR) is refused with an error, and any other request is refused as an unsupported option."""
    sigma_max: Training[float | None] = None
    """Maximum sigma for the EDM sampler. Ignored when sampler='unipc'."""

    def _build_sampling(self, model_config: "InferenceModelSettings", sample_meta: "SampleMeta") -> None:
        if self.control_guidance is None:
            self.control_guidance = 1.0
        if sample_meta.model_mode.is_reasoner:
            # Diffusion sampling fields are unused by the reasoner but required by
            # OmniSampleArgs validation; fill in inert sentinels.
            if self.num_steps is None:
                self.num_steps = 1
            if self.guidance is None:
                self.guidance = 0.0
            if self.normalize_cfg is None:
                self.normalize_cfg = False
            if self.shift is None:
                self.shift = 0.0
            if self.sigma_max is None:
                self.sigma_max = 0.0
            return
        assert self.num_steps is not None
        if SMOKE:
            self.num_steps = min(self.num_steps, 1)


InferenceResolution = Literal[
    "256",
    "272",
    "480",
    "544",
    "720",
    "768",
    "1080",
    "1280",
    "1440",
    "2048",
    "gt_2048",
]
if TRAINING:
    Resolution = Literal[
        "256",
        "272",
        "480",
        "544",
        "704",
        "720",
        "768",
        "1080",
        "1280",
        "1440",
        "2048",
        "gt_2048",
    ]
else:
    Resolution = InferenceResolution
AspectRatio = Literal["1,1", "4,3", "3,4", "16,9", "9,16"]

# Resolutions without legacy video support. An explicit checkpoint capability can
# enable video at one of these resolutions by declaring its exact frame count and
# tokenizer route. Legacy video requests are still rejected before VAE allocation.
MIN_NUM_FRAMES = 24
MAX_NUM_FRAMES: dict[Resolution, int] = {
    "256": 400,
    "480": 300,
    "704": 200,
    "720": 200,
}


ModelSize = Literal["0.6B", "2B", "8B", "30B-A3B", "32B", "235B-A22B"]


class ModelMode(StrEnum):
    TEXT2IMAGE = "text2image"
    TEXT2VIDEO = "text2video"
    IMAGE2IMAGE = "image2image"
    IMAGE2VIDEO = "image2video"
    AUDIO_IMAGE2VIDEO = "audio_image2video"
    VIDEO2VIDEO = "video2video"

    # Action
    FORWARD_DYNAMICS = "forward_dynamics"
    INVERSE_DYNAMICS = "inverse_dynamics"
    WAM = "wam"
    POLICY = "policy"

    REASONER = "reasoner"

    @property
    def is_action(self) -> bool:
        return self in ACTION_MODEL_MODES

    @property
    def is_reasoner(self) -> bool:
        return self in REASONER_MODEL_MODES


_LR_TO_HIGH_RESOLUTION_MODES: frozenset[ModelMode] = frozenset(
    {
        ModelMode.TEXT2IMAGE,
        ModelMode.TEXT2VIDEO,
        ModelMode.IMAGE2IMAGE,
        ModelMode.IMAGE2VIDEO,
        ModelMode.VIDEO2VIDEO,
    }
)


# Image-output modes: ``num_frames`` defaults to 1 and the output is saved as a still image.
_IMAGE_OUTPUT_MODES: frozenset[ModelMode] = frozenset({ModelMode.TEXT2IMAGE, ModelMode.IMAGE2IMAGE})

# Modes that produce action tensors and require a model with ``action_gen=True``.
ACTION_MODEL_MODES: frozenset[ModelMode] = frozenset(
    {ModelMode.FORWARD_DYNAMICS, ModelMode.INVERSE_DYNAMICS, ModelMode.WAM, ModelMode.POLICY}
)

REASONER_MODEL_MODES: frozenset[ModelMode] = frozenset({ModelMode.REASONER})


class VisionMode(StrEnum):
    IMAGE = "image"
    VIDEO = "video"

    @classmethod
    def from_model_mode(cls, model_mode: ModelMode) -> Self:
        return cls.IMAGE if model_mode in _IMAGE_OUTPUT_MODES else cls.VIDEO


class ConditionVisionMode(StrEnum):
    IMAGE = "image"
    VIDEO = "video"


class NegativeMetadataMode(StrEnum):
    NONE = "none"
    SAME = "same"
    INVERSE = "inverse"


class TransferHintKey(StrEnum):
    EDGE = "edge"
    BLUR = "blur"
    DEPTH = "depth"
    SEG = "seg"
    WSM = "wsm"
    LIDAR = "lidar"
    RADAR = "radar"


class PresetEdgeThreshold(StrEnum):
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class PresetBlurStrength(StrEnum):
    NONE = "none"
    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


class TransferArgs(ArgsBase):
    """Resolved transfer inference arguments for a single control hint."""

    control_path: ResolvedFilePathOrUrl | None = None
    weight: float = 1.0
    """Strength of this control signal in the weighted multi-control attention aggregation."""


class LidarTransferArgs(TransferArgs):
    """HD-map control and optional measured target prefix for LiDAR inference."""

    condition_path: ResolvedFilePathOrUrl | None = None
    num_conditional_sweeps: pydantic.PositiveInt = 1
    reference_path: ResolvedFilePathOrUrl | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """Measured LiDAR of the generated window (a MADS ``lidar_rangemap`` .tar or a metric 3-channel .pt clip), read only
    for the KPI dump (``write_kpi_dump``)."""
    # None (omitted) is off; the opt-in is not one of the hint defaults the build fills in.
    write_kpi_dump: bool | None = pydantic.Field(default=None, exclude_if=lambda value: not value)
    """Also write ``kpi/<name>_lidar_kpi.npz``: the real, tokenizer-reconstructed and generated LiDAR in the layout of
    the training sampler's LiDAR KPI dump. Needs ``reference_path``."""


class RadarSurroundArgs(ArgsBase):
    """The inputs of the Hella corner radars (surround radar, as Auto V2 trains them); ``radar.sensors`` selects which.

    Every corner is rasterized on the fly from the clip's raw radar recording and its SD-map streams, exactly as the
    training formatter does (``datasets/generator/multiview/surround_radar.SurroundRadarSource``)."""

    raw_path: ResolvedFilePath
    """The clip's raw radar recording (every radar of the rig, the MADS ``radar`` asset tar)."""
    map_dir: ResolvedDirectoryPath
    """Directory of the clip's SD-map streams, one file per Lance stream id (``vehicle_pose``,
    ``rdshq_front_camera_timestamp``, optional ``rdshq_all_object_info`` and ``rdshq_3d_*`` geometry)."""


class RadarTransferArgs(TransferArgs):
    """HD-map control for radar inference, plus the opt-in RadarBench clip writer (legacy RadarBench format only)."""

    write_radar_bench_clip: bool = False
    attends_captions: bool | None = None
    # None (omitted) is off; the opt-in is not one of the hint defaults the build fills in.
    rig_path: ResolvedFilePath | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """The clip's MADS rig JSON: an upside-down front mount is rolled upright (control, and the KPI dump's real scans) as
    training reads it, and the corner radars read their mounts from it. Required with ``surround``."""
    surround: RadarSurroundArgs | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """Also generate the corner radars (surround radar); None keeps the front radar alone."""
    sensors: list[str] | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """The radars to generate, in packing order (``multi_radar`` names, e.g. ``radar_front_center``,
    ``radar_corner_front_left``); any corner needs ``surround``. None = the front, plus the four Hella corners with
    ``surround``. Leaving the front out reproduces Auto V2's three-corner control subsets (the front archive is still
    read for its window and scan clock, but not generated)."""
    write_kpi_dump: bool | None = pydantic.Field(default=None, exclude_if=lambda value: not value)
    """Also write ``kpi/<name>_radar_kpi.npz``: the map control, the real scans, their tokenizer reconstruction and the
    generated scans in the layout of the training sampler's radar KPI dump (the fixed-clip reads' scorer reads it
    unchanged). Needs a MADS ``radar_bev`` .tar control, which also holds the real scans."""
    """Whether the generated radar's tokens read the sample's captions (``SequencePlan.radar_attends_captions``).
    None keeps the model's rule (``multiview_attention.mask.radar_attends_captions``)."""


class EdgeTransferArgs(TransferArgs):
    preset_edge_threshold: PresetEdgeThreshold = PresetEdgeThreshold.MEDIUM


class BlurTransferArgs(TransferArgs):
    preset_blur_strength: PresetBlurStrength = PresetBlurStrength.MEDIUM


class TransferOverrides(OverridesBase):
    """Transfer inference overrides for a single control hint (all optional)."""

    control_path: ResolvedFilePathOrUrl | None = None
    """Path or URL to pre-computed control input."""

    weight: float | None = None
    """Override the control weight for multi-control weighted attention aggregation."""

    _sensor_download_stem: ClassVar[str | None] = None
    """File stem a sensor hint's control takes when another sensor's control downloads beside it (see download)."""

    def download(self, output_dir: Path, *, distinct_sensor_stem: bool = False):
        # A request with both LiDAR and radar controls downloads each under its own stem so they cannot overwrite each
        # other; every other request keeps the legacy "transfer_control" name (args.py:298).
        stem = self._sensor_download_stem if distinct_sensor_stem and self._sensor_download_stem else "transfer_control"
        if self.control_path is not None:
            self.control_path = download_file(self.control_path, output_dir, stem)


class LidarTransferOverrides(TransferOverrides):
    _sensor_download_stem: ClassVar[str | None] = "lidar_control"
    condition_path: ResolvedFilePathOrUrl | None = None
    """Measured LiDAR prefix: a metric 3-channel .pt clip or MADS lidar_rangemap .tar.
    Joint inference only. Must start at the same instant as the camera/control clips.
    """
    num_conditional_sweeps: pydantic.PositiveInt | None = None
    """Number of clean target sweeps to read from condition_path (default: 1)."""
    reference_path: ResolvedFilePathOrUrl | None = None
    """Measured LiDAR of the generated window (a MADS lidar_rangemap .tar or a metric 3-channel .pt clip), read only
    for the KPI dump (write_kpi_dump). Joint inference only."""
    write_kpi_dump: bool | None = None
    """Also write kpi/<name>_lidar_kpi.npz (real, tokenizer-reconstructed and generated LiDAR, the training sampler's
    LiDAR KPI dump layout). Needs reference_path."""

    def download(self, output_dir: Path, *, distinct_sensor_stem: bool = False) -> None:
        super().download(output_dir, distinct_sensor_stem=distinct_sensor_stem)
        if self.condition_path is not None:
            self.condition_path = download_file(self.condition_path, output_dir, "lidar_condition")
        if self.reference_path is not None:
            self.reference_path = download_file(self.reference_path, output_dir, "lidar_reference")


class RadarSurroundOverrides(OverridesBase):
    """The corner radars generated beside the front radar (surround radar); see ``RadarSurroundArgs``."""

    raw_path: ResolvedFilePath
    """The clip's raw radar recording (every radar of the rig, the MADS ``radar`` asset tar)."""
    map_dir: ResolvedDirectoryPath
    """Directory of the clip's SD-map streams, one file per Lance stream id."""


class RadarTransferOverrides(TransferOverrides):
    _sensor_download_stem: ClassVar[str | None] = "radar_control"
    write_radar_bench_clip: bool | None = None
    """Also write ``radar_bench_clip.npz`` (generated and real scans as RadarBench point clouds) beside
    ``radar.safetensors``. Off by default: the generated radar artifact is ``radar.safetensors`` and its frame IDs, and the
    paired clip is an evaluation-side product. Needs a MADS ``radar_bev`` ``.tar`` control, which this re-reads.

    Legacy RadarBench format only: the clip scores with RadarBench's legacy metrics. It does not carry the Strict F1 /
    ceiling v2 inputs (per-frame ``doppler_ambiguity_mps`` / ``ego_speed_mps``, ``radar_history_scans``,
    ``ceiling_v2_counts``) or a density-matched cutoff declaration; those come from an evaluation-side adapter in
    RadarBench (follow-up), not from this option."""
    attends_captions: bool | None = None
    """Whether the generated radar's tokens read the sample's captions, written to the request's sequence plan
    (``SequencePlan.radar_attends_captions``). None (the default) keeps the model's rule
    (``multiview_attention.mask.radar_attends_captions``); False cuts radar off from the text (the cameras keep their
    captions), as a model trained with a no-caption radar task saw it. A paired read sets the same value for baseline
    and candidate."""
    rig_path: ResolvedFilePath | None = None
    """The clip's MADS rig JSON: rolls an upside-down front radar upright as training does; the corners read their
    mounts from it (required with surround). Local path only."""
    surround: RadarSurroundOverrides | None = None
    """Also generate the four corner radars beside the front one (Auto V2's surround radar). Local paths only."""
    sensors: list[str] | None = None
    """The radars to generate, in packing order (multi_radar names); corners need surround. None = the front, plus
    the four Hella corners with surround. Leaving the front out reproduces Auto V2's three-corner control subsets."""
    write_kpi_dump: bool | None = None
    """Also write kpi/<name>_radar_kpi.npz: the map control, the real scans, their tokenizer reconstruction and the
    generated scans, in the layout of the training sampler's radar KPI dump, so the fixed-clip scorer reads it
    unchanged. Needs a MADS radar_bev .tar control (it also holds the real scans)."""


class EdgeTransferOverrides(TransferOverrides):
    preset_edge_threshold: PresetEdgeThreshold | None = None
    """Edge detection threshold preset."""


class BlurTransferOverrides(TransferOverrides):
    preset_blur_strength: PresetBlurStrength | None = None
    """Blur strength preset."""


# Supported inference counts cover every integer from 1 through 11. The nested
# sequence is 1/3/5/7/8/9/11; the other trained rigs are 2 (forward dual),
# 4 (canonical 3 plus rear tele), 6 (nuScenes-style), and 10 (no rear fisheye).
# `--num-views` keeps the selected cameras from a larger `multiview.views` list
# (typically the 11-view JSONL).
MADS_CANONICAL_INFERENCE_VIEWS: dict[int, tuple[str, ...]] = {
    # 1a: Front-wide only - AMO.
    1: ("camera_front_wide_120fov",),
    # 2a: Forward dual (Subaru like).
    2: (
        "camera_front_wide_120fov",
        "camera_front_tele_30fov",
    ),
    # Canonical 3-view: front-wide plus the cross-camera pair.
    3: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_cross_left_120fov",
    ),
    # 4b: Rectilinear mini-surround (approx.).
    4: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_tele_30fov",
        "camera_cross_left_120fov",
    ),
    # 5a: No-tele surround (Waymo Open like).
    5: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
    ),
    # 6a: nuScenes-style 6-cam (approx.).
    6: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
        "camera_rear_fisheye_200fov",
    ),
    # 7b: AML-Alt.
    7: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
    ),
    # 8b: Tesla-like.
    8: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
        "camera_front_fisheye_200fov",
    ),
    # Canonical 9-view: AML-Alt plus front and rear fisheye cameras.
    9: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
        "camera_front_fisheye_200fov",
        "camera_rear_fisheye_200fov",
    ),
    # 10b: 10-cam without the rear fisheye.
    10: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
        "camera_front_fisheye_200fov",
        "camera_left_fisheye_200fov",
        "camera_right_fisheye_200fov",
    ),
    # 11a: Full Hyperion 8.1 rig.
    11: (
        "camera_front_wide_120fov",
        "camera_cross_right_120fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
        "camera_rear_left_70fov",
        "camera_cross_left_120fov",
        "camera_front_tele_30fov",
        "camera_front_fisheye_200fov",
        "camera_left_fisheye_200fov",
        "camera_right_fisheye_200fov",
        "camera_rear_fisheye_200fov",
    ),
}
# The camera-rig table is public (Transfer-Auto views); the request models below stay internal.

_MADS_MULTIVIEW_MEDIA_RE = re.compile(r"^(?P<sample_id>.+)_c(?P<camera_index>\d+)\.[^.]+$")
_MADS_CLIP_MEDIA_RE = re.compile(r"^(?P<sample_id>.+)\.[^.]+$")
# Per-clip media directories inside an evaluation bundle, as written by copy_mads_mv_val_assets.
_MADS_BUNDLE_MEDIA_DIRS: frozenset[str] = frozenset({"controls", "rgb"})


class MultiviewCameraArgs(ArgsBase):
    """One camera entry for AV multiview inference."""

    camera_key: str
    vision_path: ResolvedFilePath | None = None
    control_path: ResolvedFilePath | None = None
    caption_path: ResolvedFilePath | None = None
    """Local caption JSON for this camera, resolved when load_caption_from_data=True."""
    camera_pose_path: ResolvedFilePath | None = None
    camera_geometry_path: ResolvedFilePath | None = None
    """Optional calibrated camera geometry JSON for this camera."""
    camera_pose_stream_id: str | None = None
    editing_instruction: str | None = None
    """Edit instruction for this camera; every editing view must supply one."""
    source_frame_indices: list[pydantic.NonNegativeInt] | None = None
    """Resolved editing-source indices, one per generated frame."""
    identity_camera: str | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """Trained AV camera identity presented to the model for this view; defaults to camera_key."""


class MultiviewCameraOverrides(OverridesBase):
    """One camera entry for AV multiview inference."""

    camera_key: str
    editing_instruction: str | None = None
    """Edit instruction for this camera; every editing view must supply one."""
    source_frame_indices: list[pydantic.NonNegativeInt] | None = None
    """Resolved by build_sample for editing; callers supply the source video, not indices."""
    vision_path: ResolvedFilePathOrUrl | None = None
    """Optional per-camera image/video condition. Mixed video presence requests view completion."""
    control_path: ResolvedFilePathOrUrl | None = None
    """Optional per-camera precomputed transfer control video. All views must either provide this or omit it."""
    caption_path: ResolvedFilePathOrUrl | None = None
    """Optional caption JSON for this camera. When load_caption_from_data=True and this is omitted,
    it is inferred from this camera's own media, or taken from multiview.caption_path if that is set."""
    camera_pose_path: ResolvedFilePathOrUrl | None = None
    """Optional per-camera Lance-format camera pose parquet. All views must either provide this or omit it."""
    camera_geometry_path: ResolvedFilePathOrUrl | None = None
    """Optional calibrated camera geometry JSON. All views must either provide this or omit it."""
    camera_pose_stream_id: str | None = None
    """Optional stream_id expected inside the camera pose sidecar. Defaults to camera_key."""
    identity_camera: str | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """Trained AV camera identity (a MADS camera key) presented to the model for this view.

    It selects the learned view embedding and the caption's camera-rig header, so a camera of a
    rig the model never saw can stand in as its nearest trained camera. Several views may share
    one identity; camera_key stays the view's unique name for files, outputs and sensor_rig.
    Defaults to camera_key."""


def _infer_multiview_caption_path(
    *,
    view: MultiviewCameraOverrides,
    caption_root: str | None,
) -> str:
    """Locate one camera's caption JSON from the media that camera reads."""
    source_path = view.vision_path or view.control_path
    if source_path is None:
        raise ValueError(
            f"Cannot infer a caption path for camera {view.camera_key!r} because it has neither vision_path "
            "nor control_path. Set its caption_path, or multiview.caption_path, explicitly."
        )

    if caption_root:
        filename = Path(source_path).name
        match = _MADS_MULTIVIEW_MEDIA_RE.match(filename)
        if match is not None:
            return f"{caption_root.rstrip('/')}/{match.group('sample_id')}_c{match.group('camera_index')}.json"
        clip_match = _MADS_CLIP_MEDIA_RE.match(filename)
        if clip_match is not None:
            # Clip-level MADS assets (hdmap/lidar rangemap tars) have no _cN suffix.
            # Front-wide captions are the lidar-transfer training text source.
            return f"{caption_root.rstrip('/')}/{clip_match.group('sample_id')}_c0.json"
        raise ValueError(
            f"Cannot infer the caption path for camera {view.camera_key!r} from "
            f"{source_path!r}; expected a MADS file name ending in '_c<index>.<ext>' "
            "or a clip-level '<sample_id>.<ext>'."
        )

    # Evaluation bundles keep captions beside the media they describe, as
    # 'samples/<clip>/{controls,rgb}/c<N>.mp4' next to 'samples/<clip>/captions/raw/c<N>.json',
    # so the caption is derivable from the view alone and needs no root.
    media_path = Path(source_path)
    if media_path.parent.name in _MADS_BUNDLE_MEDIA_DIRS:
        bundle_caption = media_path.parent.parent / "captions" / "raw" / f"{media_path.stem}.json"
        if bundle_caption.is_file():
            return str(bundle_caption)
    raise ValueError(
        f"Cannot infer the caption path for camera {view.camera_key!r} from {source_path!r}: it is not "
        "inside an evaluation bundle. Set its caption_path or multiview.caption_path, or "
        "multiview.caption_root for flat '<clip>_c<index>.json' caption directories."
    )


class _MultiviewBase:
    @property
    def camera_keys(self) -> list[str]:
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        return [view.camera_key for view in self.views]

    @property
    def identity_keys(self) -> list[str]:
        """The trained camera identity of every view: its identity_camera, else its camera_key."""
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        return [view.identity_camera or view.camera_key for view in self.views]

    @property
    def has_editing_instructions(self) -> bool:
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        return any(view.editing_instruction is not None for view in self.views)

    @property
    def has_condition_vision(self) -> bool:
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        return any(view.vision_path is not None for view in self.views)

    @property
    def has_control(self) -> bool:
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        return any(view.control_path is not None for view in self.views)

    @property
    def has_camera_pose(self) -> bool:
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        return self.camera_pose_archive_path is not None or any(
            view.camera_pose_path is not None for view in self.views
        )

    @property
    def is_view_completion(self) -> bool:
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        has_condition = [view.vision_path is not None for view in self.views]
        return any(has_condition) and not all(has_condition)

    @property
    def condition_vision_mode(self) -> ConditionVisionMode | None:
        self = cast("MultiviewArgs | MultiviewOverrides", self)
        paths = [view.vision_path for view in self.views if view.vision_path is not None]
        if not paths:
            return None
        suffixes = {Path(path).suffix.lower() for path in paths}
        if all(suffix in IMAGE_EXTENSIONS for suffix in suffixes):
            return ConditionVisionMode.IMAGE
        if all(suffix in VIDEO_EXTENSIONS for suffix in suffixes):
            if getattr(self, "condition_video_as_image", False):
                return ConditionVisionMode.IMAGE
            return ConditionVisionMode.VIDEO
        raise ValueError(
            f"Multiview condition paths must be all images or all videos, got suffixes {sorted(suffixes)}."
        )


class MultiviewArgs(ArgsBase, _MultiviewBase):
    views: list[MultiviewCameraArgs]
    """Ordered camera entries. This order is used for camera-major tensor packing and output saving."""
    add_camera_pose_info_to_caption: bool = False
    """Match training pose-availability captions; enable for checkpoints trained with this prefix."""
    sensor_rig: dict[str, Any] | None = None
    """Static CaPE calibration in the FLU rig frame (metres). Supply camera_to_rig by camera_key and
    lidar_to_rig or radar_to_rig for each participating range sensor."""
    condition_video_as_image: bool = False
    """If True, treat per-view video vision_path files as single-frame image conditions."""
    load_caption_from_data: bool = False
    """If True, read MADS caption chunks per camera and run chunkwise multiview generation."""
    caption_style: Literal["short", "medium", "long"] | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Explicit style required when reading historical style-keyed caption files."""
    source_frame_start: pydantic.NonNegativeInt | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Joint sensor inference: the first frame of the window on the clip's 30 fps source clock. Every camera, the LiDAR
    sweeps and the radar scans are read from there, the cameras every ``30 / fps`` source frames (10 fps = every 3rd),
    as training draws a window and a frame stride."""
    window_sweep_path: ResolvedFilePathOrUrl | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Joint camera + radar inference with no source_frame_start: the clip's LiDAR rangemap .tar, read only for its sweep
    frames so the window opens on one as in training (LiDAR is not generated). A request generating LiDAR uses
    lidar.control_path instead."""
    camera_given: bool = pydantic.Field(default=False, exclude_if=lambda value: not value)
    """RGB-to-sensor: every camera is given as real input for its whole clip and only the LiDAR and/or radar are generated
    (the Auto V2 ``rgb_to_sensor_probability`` task). Needs a joint camera + LiDAR and/or radar request with a real video
    ``vision_path`` for every view; the saved camera videos are those inputs, unchanged."""
    optimize_raw_pixel_memory: bool = False
    """If True, stage one multiview camera at a time from CPU and release unused pixels after VAE encoding."""
    caption_path: ResolvedFilePath | None = None
    """Local caption JSON shared by every camera, when one source drives all views."""
    caption_root: str | None = None
    """Root used to infer caption_path before downloads; retained for provenance only."""
    use_first_chunk_only: bool = True
    """If True, generate only from caption chunk zero instead of stitching all chunks."""
    first_caption_paragraph_only: bool = False
    """Trim each loaded caption before adding camera headers, matching short-window LiDAR training."""
    control_frame_start: pydantic.NonNegativeInt | None = None
    """Optional recorded-control start frame for a fixed-caption RGB rollout. Read the resolved
    rollout length from this offset instead of using the caption's source bounds."""
    output_fps: pydantic.PositiveInt | None = None
    """Playback FPS for saved camera and control videos; defaults to fps without changing model conditioning."""
    output_num_frames: pydantic.PositiveInt | None = None
    """Save this many frames per camera after decoding; omit tokenizer alignment padding."""
    camera_pose_frame_indices: list[pydantic.NonNegativeInt] | None = None
    """Optional source-frame indices used to select rows from Lance-format camera pose sidecars."""
    camera_pose_archive_path: Path | None = None
    """Source MADS pose archive expanded into canonical per-view pose sidecars."""
    camera_pose_source_fps: pydantic.PositiveFloat = 30.0


class MultiviewOverrides(OverridesBase, _MultiviewBase):
    views: list[MultiviewCameraOverrides] = pydantic.Field(min_length=1)
    """Ordered camera entries. This order is used for camera-major tensor packing and output saving."""
    add_camera_pose_info_to_caption: bool = False
    """Match training pose-availability captions; enable for checkpoints trained with this prefix."""
    sensor_rig: dict[str, Any] | None = None
    """Static CaPE calibration in the FLU rig frame (metres). Supply camera_to_rig by camera_key and
    lidar_to_rig or radar_to_rig for each participating range sensor."""
    condition_video_as_image: bool = False
    """If True, treat per-view video vision_path files as single-frame image conditions."""
    load_caption_from_data: bool = False
    """If True, read MADS caption chunks per camera and run chunkwise multiview generation."""
    caption_style: Literal["short", "medium", "long"] | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Explicit style required when reading historical style-keyed caption files."""
    source_frame_start: pydantic.NonNegativeInt | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Joint sensor inference: the first frame of the window on the clip's 30 fps source clock. Every camera, the LiDAR
    sweeps and the radar scans are read from there, the cameras every ``30 / fps`` source frames (10 fps = every 3rd),
    as training draws a window and a frame stride."""
    window_sweep_path: ResolvedFilePathOrUrl | None = pydantic.Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Joint camera + radar inference with no source_frame_start: the clip's LiDAR rangemap .tar, read only for its sweep
    frames so the window opens on one as in training (LiDAR is not generated). A request generating LiDAR uses
    lidar.control_path instead."""
    camera_given: bool = pydantic.Field(default=False, exclude_if=lambda value: not value)
    """RGB-to-sensor: every camera is given as real input for its whole clip and only the LiDAR and/or radar are generated
    (the Auto V2 ``rgb_to_sensor_probability`` task). Needs a joint camera + LiDAR and/or radar request with a real video
    ``vision_path`` for every view; the saved camera videos are those inputs, unchanged."""
    optimize_raw_pixel_memory: bool = False
    """If True, stage one multiview camera at a time from CPU and release unused pixels after VAE encoding."""
    caption_path: ResolvedFilePathOrUrl | None = None
    """Optional caption JSON shared by every camera, overriding per-camera captions. Lidar transfer
    uses this to drive all views from the front-wide text. If omitted, each camera reads its own
    caption file."""
    caption_root: str | None = None
    """Root of flat MADS ``<clip>_c<N>.json`` caption files. Only needed when the per-camera
    caption paths are omitted and the views do not sit in an evaluation bundle."""
    use_first_chunk_only: bool = True
    """If True, generate only from caption chunk zero instead of stitching all chunks."""
    first_caption_paragraph_only: bool = False
    """Trim each loaded caption before adding camera headers, matching short-window LiDAR training."""
    control_frame_start: pydantic.NonNegativeInt | None = None
    """Optional recorded-control start frame for a fixed-caption RGB rollout. Read the resolved
    rollout length from this offset instead of using the caption's source bounds."""
    output_fps: pydantic.PositiveInt | None = None
    """Playback FPS for saved camera and control videos; defaults to fps without changing model conditioning."""
    output_num_frames: pydantic.PositiveInt | None = None
    """Save this many frames per camera after decoding; omit tokenizer alignment padding."""
    camera_pose_frame_indices: list[pydantic.NonNegativeInt] | None = None
    """Optional source-frame indices used to select rows from Lance-format camera pose sidecars."""
    camera_pose_archive_path: ResolvedFilePathOrUrl | None = None
    """MADS pose archive; exclusive with explicit per-view pose sidecars."""
    camera_pose_source_fps: pydantic.PositiveFloat = 30.0

    @pydantic.model_validator(mode="after")
    def _validate_views(self) -> Self:
        if not self.views:
            raise ValueError("multiview.views must contain at least one camera.")
        if self.control_frame_start is not None and not (self.load_caption_from_data and self.use_first_chunk_only):
            raise ValueError("control_frame_start requires load_caption_from_data and use_first_chunk_only.")
        camera_keys = [view.camera_key for view in self.views]
        if len(set(camera_keys)) != len(camera_keys):
            raise ValueError(f"multiview.views camera_key values must be unique, got {camera_keys}.")
        unknown_identities = sorted(
            {view.identity_camera for view in self.views if view.identity_camera is not None}
            - set(MADS_CANONICAL_INFERENCE_VIEWS[11])
        )
        if unknown_identities:
            raise ValueError(
                f"multiview.views identity_camera must name a trained AV camera, got {unknown_identities}; "
                f"expected one of {sorted(MADS_CANONICAL_INFERENCE_VIEWS[11])}."
            )
        has_condition = [view.vision_path is not None for view in self.views]
        condition_vision_mode = self.condition_vision_mode
        if any(has_condition) and not all(has_condition) and condition_vision_mode != ConditionVisionMode.VIDEO:
            raise ValueError(
                "Multiview view completion requires mixed vision_path values to be videos; "
                "partial image conditions are not supported."
            )

        has_control = [view.control_path is not None for view in self.views]
        if any(has_control) and not all(has_control):
            raise ValueError("All multiview.views entries must provide control_path, or none of them should.")

        has_camera_pose = [view.camera_pose_path is not None for view in self.views]
        if any(has_camera_pose) and not all(has_camera_pose):
            raise ValueError("All multiview.views entries must provide camera_pose_path, or none of them should.")
        has_camera_geometry = [view.camera_geometry_path is not None for view in self.views]
        if any(has_camera_geometry) and not all(has_camera_geometry):
            raise ValueError("All multiview.views entries must provide camera_geometry_path, or none of them should.")
        if self.camera_pose_archive_path is not None and any(has_camera_pose):
            raise ValueError("Provide camera_pose_archive_path or per-view camera_pose_path, not both.")
        if any(has_control) and (any(has_camera_pose) or self.camera_pose_archive_path is not None):
            raise ValueError("multiview.views cannot mix transfer control_path and camera_pose_path.")
        has_camera_pose_options = self.camera_pose_frame_indices is not None or any(
            view.camera_pose_stream_id is not None for view in self.views
        )
        if has_camera_pose_options and not any(has_camera_pose) and self.camera_pose_archive_path is None:
            raise ValueError(
                "multiview.camera_pose_frame_indices and camera_pose_stream_id require camera_pose_path for every view."
            )
        if self.camera_pose_frame_indices is not None and len(self.camera_pose_frame_indices) < 2:
            raise ValueError("multiview.camera_pose_frame_indices must contain at least two frame indices.")

        return self

    @override
    def download(self, output_dir: Path) -> None:
        super().download(output_dir)
        if self.window_sweep_path is not None:
            self.window_sweep_path = download_file(self.window_sweep_path, output_dir, "window_sweeps")
        if self.camera_pose_archive_path is not None:
            # Arrow and the pose conversion code are needed only for pose-conditioned requests.
            from cosmos_framework.datasets.generator.multiview.camera_pose_actions import (
                camera_pose_tables_from_mads_archive,
                write_camera_pose_table,
            )
            from cosmos_framework.runtime.launch.script_init import is_rank0

            self.camera_pose_archive_path = download_file(
                self.camera_pose_archive_path, output_dir, "camera_pose_archive"
            )
            tables = None
            if is_rank0():
                tables = camera_pose_tables_from_mads_archive(
                    Path(self.camera_pose_archive_path).read_bytes(),
                    camera_keys=[view.camera_key for view in self.views],
                    stream_id_mapping={
                        view.camera_key: view.camera_pose_stream_id or view.camera_key for view in self.views
                    },
                    source_fps=self.camera_pose_source_fps,
                )
            for index, view in enumerate(self.views):
                path = output_dir / f"{safe_multiview_camera_name(view.camera_key, index)}_camera_pose.parquet"
                if tables is not None:
                    write_camera_pose_table(tables[view.camera_key], path)
                view.camera_pose_path = str(path)
                view.camera_pose_stream_id = view.camera_pose_stream_id or view.camera_key
            # Subsequent validation and repeated downloads consume the resolved sidecars.
            self.camera_pose_archive_path = None
        if self.load_caption_from_data:
            # Each camera reads its own caption file, as in training, where every kept view
            # supplies its own text. A sample-level caption_path overrides that with one shared
            # source, which is what lidar transfer wants: front-wide text drives every view.
            for view in self.views:
                if view.caption_path is None:
                    view.caption_path = self.caption_path or _infer_multiview_caption_path(
                        view=view,
                        caption_root=self.caption_root,
                    )
            if self.caption_path is not None:
                self.caption_path = download_file(self.caption_path, output_dir, "multiview_caption")
        for view_index, view in enumerate(self.views):
            safe_camera_key = safe_multiview_camera_name(view.camera_key, view_index)
            view.vision_path = download_file(view.vision_path, output_dir, f"multiview_{safe_camera_key}_vision")
            view.control_path = download_file(view.control_path, output_dir, f"multiview_{safe_camera_key}_control")
            view.caption_path = download_file(view.caption_path, output_dir, f"multiview_{safe_camera_key}_caption")
            view.camera_pose_path = download_file(
                view.camera_pose_path,
                output_dir,
                f"multiview_{safe_camera_key}_camera_pose",
            )
            view.camera_geometry_path = download_file(
                view.camera_geometry_path,
                output_dir,
                f"multiview_{safe_camera_key}_camera_geometry",
            )


def select_canonical_multiview_views(
    views: list[MultiviewCameraOverrides], num_views: int
) -> list[MultiviewCameraOverrides]:
    """Keep canonical MADS cameras from ``views``, in canonical order."""
    wanted = MADS_CANONICAL_INFERENCE_VIEWS.get(num_views)
    if wanted is None:
        allowed = ", ".join(str(count) for count in sorted(MADS_CANONICAL_INFERENCE_VIEWS))
        raise ValueError(f"--num-views must be one of {allowed}, got {num_views}")
    by_key = {view.camera_key: view for view in views}
    missing = [key for key in wanted if key not in by_key]
    if missing:
        raise ValueError(
            f"--num-views={num_views} needs cameras {missing} which are not in this sample. Available: {list(by_key)}"
        )
    return [by_key[key] for key in wanted]


def apply_canonical_num_views(sample: SampleOverrides, num_views: int) -> None:
    """Subset ``sample.multiview.views`` to the canonical MADS set of size ``num_views``."""
    multiview = getattr(sample, "multiview", None)
    if multiview is None:
        raise ValueError(f"--num-views={num_views} requires a sample with multiview.views")
    multiview.views = select_canonical_multiview_views(multiview.views, num_views)


def apply_load_caption_from_data(sample: SampleOverrides, enabled: bool) -> None:
    """Force MADS caption JSON on or off, overriding the sample JSON flag."""
    multiview = getattr(sample, "multiview", None)
    if multiview is None:
        raise ValueError("--load-caption-from-data requires a sample with multiview.views")
    multiview.load_caption_from_data = enabled
    if not enabled or multiview.caption_path is not None or multiview.caption_root:
        return
    # Neither is required inside an evaluation bundle, where each camera's caption sits beside its
    # own media, so only reject the cameras download() could not resolve a caption for either way.
    unresolvable = [
        view.camera_key
        for view in multiview.views
        if view.caption_path is None and view.vision_path is None and view.control_path is None
    ]
    if unresolvable:
        raise ValueError(
            "--load-caption-from-data requires caption_path, caption_root, or a media path to infer each camera's "
            "caption "
            f"from; cameras with none of those: {', '.join(unresolvable)}"
        )


def apply_optimize_multiview_raw_pixel_memory(sample: SampleOverrides, enabled: bool) -> None:
    """Force multiview raw-pixel memory optimization on or off, overriding the sample JSON flag."""
    multiview = getattr(sample, "multiview", None)
    if multiview is None:
        raise ValueError("--optimize-multiview-raw-pixel-memory requires a sample with multiview.views")
    multiview.optimize_raw_pixel_memory = enabled


class MultiviewDataArgs(ArgsBase):
    multiview: MultiviewArgs | None = None


def _config_value(config: Any, key: str) -> Any:
    """``config.key`` of an attrs / OmegaConf / dict model config, None when absent."""
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get(key)
    try:
        return config.get(key) if hasattr(config, "get") and not hasattr(config, key) else getattr(config, key, None)
    except Exception:  # noqa: BLE001 - an unreadable node reads as absent
        return None


class MultiviewDataOverrides(OverridesBase):
    multiview: Training[MultiviewOverrides | None] = None
    """Optional multi-view payload. When set, inference builds camera-major multi-view batches."""

    @override
    def download(self, output_dir: Path) -> None:
        super().download(output_dir)
        if self.multiview is not None:
            self.multiview.download(output_dir)

    def _build_multiview_data(
        self,
        *,
        sample_meta: "SampleMeta",
        requested_condition_frame_indexes_vision: list[int] | None,
        model_config: Any = None,
        requested_num_frames: int | None = None,
    ) -> None:
        self = cast("SampleDataOverrides", self)
        if self.multiview is None:
            return

        if self.multiview.is_view_completion and requested_condition_frame_indexes_vision is None:
            # VIDEO mode installs a legacy temporal-prefix default before this method.
            # Completion conditions whole cameras, so clear only that implicit default.
            self.condition_frame_indexes_vision = []
        if self.multiview.camera_given and requested_condition_frame_indexes_vision is None:
            # RGB-to-sensor gives every camera whole (condition_view_indexes_vision), as Auto V2 trains it, so the
            # implicit temporal-prefix default is cleared here too.
            self.condition_frame_indexes_vision = []

        self._validate_multiview_options(
            sample_meta=sample_meta,
            requested_condition_frame_indexes_vision=requested_condition_frame_indexes_vision,
            model_config=model_config,
        )
        source_clock = (
            self.multiview.source_frame_start is not None
            or self.multiview.camera_given
            or (self.radar is not None and self.radar.surround is not None)
        )
        if source_clock:
            # The vision build rounds an off-grid count up to the tokenizer grid; on the source clock that would silently
            # read a longer window than asked for (training snaps to the grid instead).
            tokenizer = _config_value(model_config, "tokenizer")
            factor = _config_value(tokenizer, "temporal_compression_factor")
            lengths = {
                "num_frames": requested_num_frames,
                "num_video_frames_per_chunk": self.num_video_frames_per_chunk,
            }
            # The kept count the camera side resolves: the caption chunk length when captions come from data, else
            # num_frames, capped by max_frames when the cap is the smaller.
            resolved = (
                self.num_video_frames_per_chunk if self.multiview.load_caption_from_data else requested_num_frames
            )
            if self.max_frames is not None and resolved is not None and self.max_frames < resolved:
                lengths["max_frames"] = self.max_frames
            for field, value in lengths.items():
                if factor and value is not None and (int(value) - 1) % int(factor):
                    raise ValueError(
                        f"Multiview inference does not support the following option(s):\n- a source-clock request with "
                        f"{field} {value}, off the tokenizer's {int(factor)}k+1 grid"
                    )

    def _validate_multiview_editing_options(self) -> None:
        """Reject unsupported editing inputs before decoding any source media (legacy args.py, 1326aefc3ec)."""
        self = cast("SampleDataOverrides", self)
        assert self.multiview is not None
        errors: list[str] = []
        for view in self.multiview.views:
            if view.editing_instruction is None or not view.editing_instruction.strip():
                errors.append(f"editing requires a nonempty instruction for camera {view.camera_key}")
            else:
                view.editing_instruction = view.editing_instruction.strip()
        if self.multiview.has_control or self.multiview.has_camera_pose:
            errors.append("editing with transfer controls or camera poses")
        if self.multiview.load_caption_from_data or self.multiview.condition_video_as_image:
            errors.append("editing with caption chunks or first-frame-only sources")
        if self.multiview.is_view_completion or not self.multiview.has_condition_vision:
            errors.append("editing requires a source video for every camera")
        if set(self.multiview.identity_keys) - set(MADS_CANONICAL_INFERENCE_VIEWS[11]):
            errors.append("editing requires AV camera identities")
        if self.multiview.output_fps is not None and self.multiview.output_fps != self.fps:
            errors.append("editing output_fps must equal fps to preserve the source timeline")
        if self.multiview.condition_vision_mode != ConditionVisionMode.VIDEO:
            errors.append("editing requires video sources for every camera")
        if errors:
            raise ValueError("Unsupported multiview editing options: " + "; ".join(errors))

    def _radar_sensor_errors(self) -> list[str]:
        """What ``radar.sensors`` / ``radar.surround`` cannot carry: unknown or repeated names, a corner without the
        surround inputs, surround without ``radar.rig_path``, an empty selection."""
        self = cast("SampleDataOverrides", self)
        assert self.radar is not None
        from cosmos_framework.data.tokenizer.radar.multi_radar import SENSORS_BY_NAME
        from cosmos_framework.datasets.generator.multiview.surround_radar import FRONT_SENSOR_NAME

        errors: list[str] = []
        names = self.radar.sensors
        if names is not None:
            if not names:
                errors.append("radar.sensors is empty")
            unknown = [name for name in names if name not in SENSORS_BY_NAME]
            if unknown:
                errors.append(f"radar.sensors names unknown radars {unknown}")
            if len(set(names)) != len(names):
                errors.append(f"radar.sensors repeats a radar: {names}")
            if any(name != FRONT_SENSOR_NAME for name in names) and self.radar.surround is None:
                errors.append(
                    "radar.sensors names a corner radar without radar.surround (its raw recording and SD map)"
                )
        if self.radar.surround is not None and self.radar.rig_path is None:
            errors.append("radar.surround without radar.rig_path (the corner mounts)")
        # Without multiview.sensor_rig the CaPE poses come from radar.rig_path (parsed as training parses it), which
        # surround already requires; joint preprocessing refuses a rig without a pose for every packed radar.
        window = self.multiview is not None and (
            self.multiview.source_frame_start is not None
            or self.multiview.camera_given
            or self.radar.surround is not None
        )
        if window and Path(str(self.radar.control_path or "")).suffix.lower() in (".pt", ".pth"):
            errors.append(
                "a source-clock request (window, camera_given or surround) needs a radar_bev .tar control with scan ids"
            )
        rig = self.multiview.sensor_rig if self.multiview is not None else None
        if rig is not None and (self.radar.rig_path is not None or self.radar.surround is not None):
            # The rasters are rolled upright for an upside-down mount (radar.rig_path, surround), so each radar's CaPE pose
            # must be the corrected one the training rig parser writes (sensor_rig.py: pose @ diag(1,-1,-1)); a raw
            # upside-down pose would read the upright raster in the original frame.
            radar_poses = [("radar_to_rig", rig.get("radar_to_rig"))] + [
                (f"radar_to_rig_by_sensor.{name}", pose)
                for name, pose in (rig.get("radar_to_rig_by_sensor") or {}).items()
            ]
            flipped = [
                field
                for field, pose in radar_poses
                if pose is not None and len(pose) > 2 and len(pose[2]) > 2 and float(pose[2][2]) < 0.0
            ]
            if flipped:
                errors.append(
                    f"multiview.sensor_rig {flipped} hold upside-down radar poses; give the mount-corrected poses the "
                    "training rig parser writes (the radar rasters are rolled upright)"
                )
        if self.radar.surround is not None and rig is not None:
            # With a calibrated rig the model reads one CaPE pose per generated radar; a missing one would silently drop the
            # whole sample to mRoPE.
            from cosmos_framework.datasets.generator.multiview.surround_radar import (
                DEFAULT_SURROUND_SENSORS,
            )

            wanted = list(names) if names else [FRONT_SENSOR_NAME, *DEFAULT_SURROUND_SENSORS]
            by_sensor = rig.get("radar_to_rig_by_sensor") or {}
            missing = [name for name in wanted if by_sensor.get(name) is None]
            if missing:
                errors.append(
                    f"multiview.sensor_rig.radar_to_rig_by_sensor has no pose for {missing} (surround radar CaPE)"
                )
        return errors

    def _camera_given_errors(self, requested_condition_frame_indexes_vision: list[int] | None) -> list[str]:
        """What an RGB-to-sensor request (``multiview.camera_given``) cannot carry.

        Auto V2 trains RGB-to-sensor as every camera clean for its whole clip and each generated LiDAR / radar from
        no clean prefix (``rgb_to_sensor_probability``), on the joint camera + LiDAR and/or radar recipes.
        """
        self = cast("SampleDataOverrides", self)
        assert self.multiview is not None
        errors: list[str] = []
        if not self.is_joint_sensor_transfer:
            errors.append(
                "camera_given without a joint sensor request; set wsm={} and lidar.control_path and/or "
                "radar.control_path"
            )
        missing = [view.camera_key for view in self.multiview.views if view.vision_path is None]
        if missing:
            errors.append(f"camera_given without a real video vision_path for camera(s) {missing}")
        elif self.multiview.condition_vision_mode != ConditionVisionMode.VIDEO:
            errors.append("camera_given with image vision_path or condition_video_as_image; give each camera's video")
        if requested_condition_frame_indexes_vision:
            errors.append(
                "condition_frame_indexes_vision with camera_given (every camera frame is given); leave it unset"
            )
        if self.condition_video_keep == "last":
            errors.append('condition_video_keep="last" with camera_given; the clip is read from its first frame')
        if self.lidar is not None and self.lidar.condition_path is not None:
            errors.append("lidar.condition_path with camera_given (the sensors are generated from no clean prefix)")
        if self.lidar_condition_path is not None or self.num_lidar_condition_frames:
            errors.append(
                "LiDAR prefix options lidar_condition_path and num_lidar_condition_frames with camera_given "
                "(the sensors are generated from no clean prefix)"
            )
        if self.autoregressive and self.radar is None:
            errors.append("autoregressive=True with camera_given")
        return errors

    def _validate_multiview_options(
        self,
        *,
        sample_meta: "SampleMeta",
        requested_condition_frame_indexes_vision: list[int] | None,
        model_config: Any = None,
    ) -> None:
        # RF-032-MV MV2b (multiview_plan.md §7 D21) restored the original's body (args.py:770-923 at T f29a23915ed) minus its
        # Interactive hunks; RF-032-4 T4c slice 2 (task record §26.2) restores the causal-multiview AR allowance
        # (is_causal_multiview_config(model_config), :801-807). The serialized multiview action AR (:808-840, :898) was removed
        # with the separate-camera multiview action conditioning layout, so multiview action model modes are refused.
        # model_config is threaded as the original does (:775, :2397). The camera-pose requirement
        # branches (:847-848, :853-864, :919-920) stay unreachable on the route, which refuses camera-pose sidecars at admission
        # (preprocessing/multiview_requests.py).
        self = cast("SampleDataOverrides", self)
        assert self.multiview is not None
        errors: list[str] = []
        has_camera_pose = self.multiview.has_camera_pose

        if self.multiview.is_view_completion:
            # Reject a caller-provided temporal prefix rather than silently dropping it.
            if requested_condition_frame_indexes_vision is not None and self.condition_frame_indexes_vision:
                errors.append("condition_frame_indexes_vision with view completion; leave it unset or pass []")
            if self.condition_video_keep == "last":
                errors.append('condition_video_keep="last" with view completion; use "first"')

        if self.multiview.camera_given:
            errors.extend(self._camera_given_errors(requested_condition_frame_indexes_vision))
        if self.lidar is not None and self.lidar.write_kpi_dump and self.lidar.reference_path is None:
            errors.append("lidar.write_kpi_dump without lidar.reference_path (the measured LiDAR it compares against)")
        if (
            self.lidar is not None
            and self.lidar.reference_path is not None
            and Path(str(self.lidar.reference_path)).suffix.lower() in (".pt", ".pth")
            and Path(str(self.lidar.control_path or "")).suffix.lower() == ".tar"
        ):
            errors.append(
                "lidar.reference_path is a tensor clip but the control is a .tar: give the measured LiDAR as a .tar"
            )
        if self.radar is not None:
            errors.extend(self._radar_sensor_errors())
        source_clock = (
            self.multiview.source_frame_start is not None
            or self.multiview.camera_given
            or (self.radar is not None and self.radar.surround is not None)
        )
        if self.multiview.source_frame_start is not None and not self.is_joint_sensor_transfer:
            errors.append(
                "multiview.source_frame_start without a joint sensor request (only joint LiDAR / radar reads it)"
            )
        if self.multiview.camera_given and self.radar is not None and self.radar.rig_path is None:
            # Training withholds radar when the front mount's orientation is unknown; an upside-down mount read as upright
            # would mirror the map raster and the KPI reference scans.
            errors.append("camera_given with radar but no radar.rig_path (the front radar's mount orientation)")
        if self.multiview.window_sweep_path is not None:
            if Path(str(self.multiview.window_sweep_path).rsplit("/", 1)[-1]).suffix.lower() != ".tar":
                errors.append("multiview.window_sweep_path must be a lidar_rangemap .tar (its sweep frame ids)")
            if self.radar is None or not source_clock:
                errors.append("multiview.window_sweep_path without a source-clock radar request")
            elif self.multiview.source_frame_start is not None:
                errors.append("multiview.window_sweep_path with source_frame_start (the window is already named)")
        if source_clock and self.condition_video_keep == "last":
            errors.append('condition_video_keep="last" with a source-clock request; the window is read by source frame')
        if self.multiview.source_frame_start is not None or (
            self.radar is not None and self.radar.surround is not None
        ):
            fps = float(self.fps or 0)
            if fps <= 0 or abs(30.0 / fps - round(30.0 / fps)) > 1e-6:
                errors.append(
                    f"fps {self.fps} with a source window or surround radar; use a divisor of the 30 fps source"
                )
        if self.radar is not None and self.radar.write_kpi_dump:
            control = str(self.radar.control_path or "")
            if Path(control.rsplit("/", 1)[-1]).suffix.lower() != ".tar":
                errors.append("radar.write_kpi_dump without a radar_bev .tar control (it holds the real scans)")

        if sample_meta.vision_mode != VisionMode.VIDEO:
            errors.append("image output modes; set num_frames > 1")
        if self.vision_path is not None:
            errors.append("top-level vision_path; use multiview.views[*].vision_path")
        if self.num_outputs not in (None, 1):
            errors.append("num_outputs > 1")
        if self.enable_sound:
            errors.append("enable_sound=True")
        if self.prompt_upsampling:
            errors.append("prompt_upsampling=True")
        supports_multiview_transfer_ar = not self.multiview.is_view_completion and (
            (self.is_multiview_transfer and not self.multiview.load_caption_from_data)
            or (
                is_causal_multiview_config(model_config)
                and (self.is_multiview_transfer or self.is_joint_sensor_transfer)
            )
        )
        if sample_meta.model_mode.is_reasoner:
            errors.append("reasoner model modes")
        elif sample_meta.model_mode.is_action:
            errors.append("action model modes")
        if self.autoregressive and not supports_multiview_transfer_ar:
            errors.append("autoregressive=True")
        if self.action_condition and not has_camera_pose:
            errors.append("action_condition=True")
        if has_camera_pose and not self.action_condition:
            errors.append("camera_pose_path requires action_condition=True")
        if self.action_path is not None:
            errors.append("action_path")
        if self.raw_action_dim is not None:
            errors.append("raw_action_dim")
        if has_camera_pose:
            if self.domain_name != "camera_pose":
                errors.append("camera_pose_path requires domain_name='camera_pose'")
            if self.multiview.condition_vision_mode != ConditionVisionMode.IMAGE:
                errors.append(
                    "camera_pose_path requires one initial image per view "
                    "(or condition_video_as_image=True for per-view videos)"
                )
            if not self.multiview.load_caption_from_data:
                errors.append("camera_pose_path requires load_caption_from_data=True with per-view captions")
        elif self.domain_name not in (None, ""):
            errors.append("domain_name")
        if self.view_point is not None:
            errors.append("view_point")
        if self.camera_trajectory is not None:
            errors.append("camera_trajectory")
        if self.multiview.load_caption_from_data:
            # Each camera reads its own caption file, so the sample-level caption_path being unset
            # says nothing: download() leaves it None whenever the paths were inferred per camera
            # or came from an evaluation bundle. What a run cannot do without is a path per camera.
            uncaptioned = [view.camera_key for view in self.multiview.views if view.caption_path is None]
            if uncaptioned:
                errors.append(
                    f"load_caption_from_data=True but camera(s) {uncaptioned} have no caption_path; call "
                    "download(), which fills each camera's caption_path from multiview.caption_path, "
                    "multiview.caption_root or the evaluation bundle beside its media, or set them"
                )
        if (
            self.multiview.is_view_completion
            and self.multiview.load_caption_from_data
            and not self.multiview.use_first_chunk_only
        ):
            errors.append("multi-chunk caption inference for view completion; set use_first_chunk_only=True")
        if self.multiview.is_view_completion:
            if not self.multiview.has_control:
                errors.append("view completion without control_path for every view")
            if len(self.transfer_hints) != 1:
                errors.append("view completion without exactly one transfer hint")

        expected_input_mode = {
            None: "text",
            ConditionVisionMode.IMAGE: "image",
            ConditionVisionMode.VIDEO: "video",
        }[self.multiview.condition_vision_mode]
        actual_input_mode = sample_meta.model_mode.value.split("2", maxsplit=1)[0]
        if actual_input_mode != expected_input_mode:
            errors.append(
                "model_mode is inconsistent with multiview conditioning: "
                f"model_mode={sample_meta.model_mode.value!r} expects {actual_input_mode!r} input, "
                f"but multiview.views imply {expected_input_mode!r} input"
            )

        if not self.is_joint_sensor_transfer:
            if not self.multiview.has_control and self.transfer_hints:
                errors.append("transfer hints without multiview.views[*].control_path")
            elif self.multiview.has_control:
                if not self.transfer_hints:
                    errors.append("per-view control_path without an explicit transfer hint such as wsm={}")
                if len(self.transfer_hints) > 1:
                    errors.append("more than one transfer hint")
                for hint_key, config in self.transfer_hints.items():
                    if config.control_path is not None:
                        errors.append(
                            "Multiview transfer inference uses per-view control_path; "
                            f"do not also set {hint_key.value}.control_path"
                        )
            if has_camera_pose and self.transfer_hints:
                errors.append("camera_pose_path with transfer hints")

        if errors:
            raise ValueError("Multiview inference does not support the following option(s):\n- " + "\n- ".join(errors))


class SampleMeta(pydantic.BaseModel):
    model_mode: ModelMode
    vision_mode: VisionMode
    condition_vision_mode: ConditionVisionMode | None


def _resolve_output_aspect_ratio(
    *,
    resolution: str,
    aspect_ratio: str | None,
    vision_mode: VisionMode,
) -> str:
    """Resolve and validate one output-resolution definition before media allocation."""
    resolution_sizes = IMAGE_RES_SIZE_INFO if vision_mode == VisionMode.IMAGE else VIDEO_RES_SIZE_INFO
    if resolution not in resolution_sizes:
        raise ValueError(f"Resolution {resolution!r} is absent from the {vision_mode.value} resolution definitions.")
    resolved_aspect_ratio = aspect_ratio or "16,9"
    if resolved_aspect_ratio not in resolution_sizes[resolution]:
        supported = sorted(resolution_sizes[resolution])
        raise ValueError(
            f"Resolution {resolution!r} does not support aspect ratio {resolved_aspect_ratio!r} for "
            f"{vision_mode.value} output; supported values are {supported}."
        )
    return resolved_aspect_ratio


def resolve_high_resolution_capability(
    model_config: "InferenceModelSettings",
    *,
    sample_meta: SampleMeta,
    resolution: str,
    aspect_ratio: str,
    num_frames: int,
    lr_resolution: str | None = None,
) -> "ResolutionCapability | None":
    """Resolve an explicitly declared LR-to-HR route without changing legacy routing."""

    high_resolution = getattr(model_config, "high_resolution", None)
    if high_resolution is None or not high_resolution.enabled:
        if resolution in _CAPABILITY_ONLY_RESOLUTIONS:
            raise ValueError(f"Resolution {resolution!r} requires an enabled high-resolution checkpoint capability.")
        return None

    resolution_capabilities = [
        capability for capability in high_resolution.capabilities if capability.hr_resolution == resolution
    ]
    if not resolution_capabilities:
        if resolution in _CAPABILITY_ONLY_RESOLUTIONS:
            raise ValueError(f"Resolution {resolution!r} is not declared by this checkpoint.")
        return None
    if not high_resolution.inference_capabilities_enabled:
        raise ValueError(f"Resolution {resolution!r} is configured for training and architecture validation only.")

    if sample_meta.vision_mode == VisionMode.IMAGE and num_frames != 1:
        raise ValueError(f"Image output requires one frame, got {num_frames}.")
    if sample_meta.vision_mode == VisionMode.VIDEO and num_frames == 1:
        raise ValueError("Video output requires more than one frame.")

    matching_capabilities = [
        capability
        for capability in resolution_capabilities
        if capability.modality == sample_meta.model_mode.value and capability.num_frames == num_frames
    ]
    if lr_resolution is not None:
        matching_capabilities = [
            capability for capability in matching_capabilities if capability.lr_resolution == lr_resolution
        ]
    elif len(matching_capabilities) > 1:
        declared_lr_resolutions = sorted(capability.lr_resolution for capability in matching_capabilities)
        raise ValueError(
            f"LR input resolution is ambiguous for {sample_meta.model_mode.value}@{resolution}: "
            f"{declared_lr_resolutions}."
        )
    capability = matching_capabilities[0] if len(matching_capabilities) == 1 else None
    if capability is None:
        supported = sorted(
            (capability.modality, capability.lr_resolution, capability.num_frames)
            for capability in resolution_capabilities
        )
        raise ValueError(
            f"Checkpoint does not declare {sample_meta.model_mode.value}@{resolution} with {num_frames} frame(s). "
            f"Declared tuples for this resolution: {supported}."
        )

    _resolve_output_aspect_ratio(
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        vision_mode=sample_meta.vision_mode,
    )
    resolution_sizes = IMAGE_RES_SIZE_INFO if sample_meta.vision_mode == VisionMode.IMAGE else VIDEO_RES_SIZE_INFO

    tokenizer = model_config.tokenizer
    encode_chunk_frames = getattr(tokenizer, "encode_chunk_frames", None)
    if not isinstance(encode_chunk_frames, Mapping) or capability.tokenizer_resolution not in encode_chunk_frames:
        raise ValueError(
            f"Tokenizer route {capability.tokenizer_resolution!r} is not configured in encode_chunk_frames."
        )
    if (
        capability.lr_resolution not in resolution_sizes
        or aspect_ratio not in resolution_sizes[capability.lr_resolution]
    ):
        raise ValueError(
            f"LR input {capability.lr_resolution!r} with aspect ratio {aspect_ratio!r} is absent from the "
            f"{sample_meta.vision_mode.value} resolution definitions."
        )
    if capability.lr_resolution not in encode_chunk_frames:
        raise ValueError(f"LR tokenizer route {capability.lr_resolution!r} is not configured in encode_chunk_frames.")
    return capability


RESOLUTION_ADAPTER = pydantic.TypeAdapter(Resolution)
ASPECT_RATIO_ADAPTER = pydantic.TypeAdapter(AspectRatio)

DEFAULT_CONDITION_FRAME_INDEXES_VISION: dict[ConditionVisionMode, list[int]] = {
    ConditionVisionMode.IMAGE: [0],
    ConditionVisionMode.VIDEO: [0, 1],
}


class EditingArgs(ArgsBase):
    """Resolved fields for instruction-guided image or video editing."""

    editing_instruction: str | None = None


class EditingOverrides(OverridesBase):
    """User overrides for instruction-guided image or video editing."""

    editing_instruction: str | None = None
    """Edit to apply to vision_path; mutually exclusive with prompt and prompt_path."""

    def _build_editing(self) -> None:
        self = cast("SampleDataOverrides", self)
        if self.multiview is not None:
            if self.multiview.has_editing_instructions:
                if self.prompt_path is not None or self.prompt:
                    raise ValueError("Per-view editing instructions are mutually exclusive with prompt and prompt_path")
                self.prompt = ""
            return
        if self.editing_instruction is None:
            return

        normalized_instruction = self.editing_instruction.strip()
        if self.prompt_path is not None or self.prompt not in {
            None,
            self.editing_instruction,
            normalized_instruction,
        }:
            raise ValueError("editing_instruction is mutually exclusive with prompt and prompt_path.")
        if not normalized_instruction:
            raise ValueError("editing_instruction must be non-empty.")
        self.editing_instruction = normalized_instruction
        self.prompt = normalized_instruction


class CaptionFileArgs(ArgsBase):
    """A downloaded caption file driving a single text prompt, such as LiDAR."""

    path: ResolvedFilePath
    style: Literal["short", "medium", "long"] | None = None
    first_paragraph_only: bool = False

    def opening_caption(self) -> tuple[str, tuple[int, int]]:
        """Load the opening caption; generation checks its coverage once the sweep count is known."""
        try:
            chunks = load_multiview_caption_chunks(self.path, caption_style=self.style, require_caption_style=True)
        except ValueError as error:
            raise ValueError(f"Caption file {self.path} has no valid caption coverage: {error}") from error
        first = chunks[0]
        if not first.prompt.strip():
            raise ValueError(f"Caption file {self.path} has no nonempty opening caption")
        if self.first_paragraph_only and first.caption_payload is not None:
            raise ValueError("first_caption_paragraph_only requires a plain-text caption")
        text = first_caption_paragraph(first.prompt) if self.first_paragraph_only else first.prompt
        return text, (first.frame_start, first.frame_end)


class TextDataArgs(ArgsBase):
    caption: CaptionFileArgs | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    prompt: str
    negative_prompt: str | None
    system_prompt: str | None
    per_view_negative_prompt: str | None = None

    duration_template: str | None
    resolution_template: str | None
    negative_metadata_mode: NegativeMetadataMode
    inverse_duration_template: str
    inverse_resolution_template: str
    negative_prompt_keep_metadata: bool


class TextDataOverrides(OverridesBase):
    caption: CaptionFileArgs | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)
    """Read a stored caption through the shared inference parser instead of a supplied prompt."""
    prompt_path: ResolvedFilePath | None = None
    """Path to a .txt file containing the prompt. Used when prompt is not set."""
    prompt: str | None = None
    """Text prompt for generation. Takes precedence over prompt_path."""

    system_prompt: str | None = None
    """Optional image-edit system prompt. None retains the generic default; an empty string disables it."""

    negative_prompt: str | None = None
    """Negative prompt - describing what you don't want in the generated video."""

    per_view_negative_prompt: str | None = None
    """Opt-in negative caption shared by every camera of a separate-view-text checkpoint.

    Formatted with the same duration/resolution metadata as each positive caption.
    None preserves the existing empty-caption CFG branch, even when negative_prompt is set.
    Overrides the input files when supplied on the CLI. Omit to preserve each sample's value.
    """

    duration_template: Training[str | None] = None
    """Template string for appending duration/fps to prompt. Use {duration} and {fps} placeholders."""
    resolution_template: Training[str | None] = None
    """Template string for appending resolution to prompt. Use {height} and {width} placeholders."""
    negative_metadata_mode: Training[NegativeMetadataMode | None] = None
    """Negative prompt metadata mode: 'none', 'same', or 'inverse'."""
    inverse_duration_template: Training[str | None] = None
    """Inverse template for duration/fps metadata in the negative prompt."""
    inverse_resolution_template: Training[str | None] = None
    """Inverse template for resolution metadata in the negative prompt."""
    negative_prompt_keep_metadata: Training[bool | None] = None
    """Compatibility flag. If True and mode is 'none', mode is promoted to 'same'."""

    def _build_text_data(self, model_config: "InferenceModelSettings", sample_meta: SampleMeta):
        if self.caption is not None:
            if self.prompt or self.prompt_path is not None:
                raise ValueError("caption cannot be combined with prompt or prompt_path")
            sample_overrides = cast("SampleDataOverrides", self)
            self.prompt, frame_range = self.caption.opening_caption()
            sample_overrides.extra = {
                **(sample_overrides.extra or {}),
                "caption_provenance": {
                    "mode": "caption_file",
                    "caption_path": str(self.caption.path),
                    "frame_range": list(frame_range),
                    "caption_style": self.caption.style,
                    "first_caption_paragraph_only": self.caption.first_paragraph_only,
                },
            }
            # The resolved prompt is replayable without reading the source file again.
            self.caption = None
        elif self.prompt is not None:
            pass
        elif self.prompt_path is not None:
            self.prompt = self.prompt_path.read_text().strip()
        else:
            self.prompt = ""

        # Also skip json fence if it exists.
        self.prompt = self.prompt.removeprefix("```json").removesuffix("```").strip()

        if sample_meta.model_mode.is_reasoner:
            # Negative-prompt / metadata-template fields are unused by the reasoner
            # but required by OmniSampleArgs validation; fill in inert sentinels.
            if self.negative_metadata_mode is None:
                self.negative_metadata_mode = NegativeMetadataMode.NONE
            if self.inverse_duration_template is None:
                self.inverse_duration_template = ""
            if self.inverse_resolution_template is None:
                self.inverse_resolution_template = ""
            if self.negative_prompt_keep_metadata is None:
                self.negative_prompt_keep_metadata = False
            return

        if self.negative_prompt_keep_metadata and self.negative_metadata_mode == NegativeMetadataMode.NONE:
            self.negative_metadata_mode = NegativeMetadataMode.SAME


Fps = Annotated[int, pydantic.Field(ge=1)]
VideoSaveQuality = Annotated[int, pydantic.Field(ge=1, le=10)]
ImageSaveQuality = Annotated[int, pydantic.Field(ge=0, le=100)]
VideoSaveCrf = Annotated[int, pydantic.Field(ge=0, le=51)]

# The full-quality video is saved as ``vision.mp4`` (legacy qscale ``video_save_quality``).
# A smaller, easy-to-download ``vision_preview.mp4`` is also emitted alongside it: same
# resolution, but H.264 CRF (constant rate factor) encoded, which is far more byte-efficient
# than qscale at a matched perceptual quality.
DEFAULT_SAVE_PREVIEW = False
DEFAULT_PREVIEW_CRF = 28
DEFAULT_PREVIEW_PRESET = "medium"


class _VisionDataBase:
    @property
    def condition_vision_mode(self) -> ConditionVisionMode | None:
        self = cast(VisionDataOverrides, self)
        if self.vision_path is not None:
            vision_ext = Path(self.vision_path).suffix.lower()
            if vision_ext in IMAGE_EXTENSIONS:
                return ConditionVisionMode.IMAGE
            elif vision_ext in VIDEO_EXTENSIONS:
                return ConditionVisionMode.VIDEO
            else:
                raise ValueError(f"Invalid vision extension: {vision_ext}")
        else:
            return None


class VisionDataArgs(ArgsBase, _VisionDataBase):
    edited_first_frame_path: ResolvedFilePath | None = None
    vision_path: ResolvedFilePath | None
    lr_vision_path: ResolvedFilePath | None = None
    condition_frame_indexes_vision: list[int]
    condition_video_keep: Literal["first", "last"]

    resolution: Resolution | None
    aspect_ratio: AspectRatio | None
    fps: pydantic.PositiveInt
    output_fps: pydantic.PositiveInt | None = None
    num_frames: pydantic.PositiveInt
    video_save_quality: VideoSaveQuality
    image_save_quality: ImageSaveQuality
    save_preview: bool
    preview_crf: VideoSaveCrf
    preview_preset: str
    max_pixels: pydantic.PositiveInt
    padding_constant: pydantic.PositiveInt
    vision_tokenizer_resolution: str | None = None
    lr_resolution: Resolution | None = None
    resolution_adapter_policy: ResolutionAdapterPolicy | None = None
    resolution_adapter_output_size: tuple[pydantic.PositiveInt, pydantic.PositiveInt] | None = None
    resolution_adapter_plan: ResolutionAdapterPlan | None = None

    @property
    def duration(self) -> float:
        return self.num_frames / self.fps

    @property
    def video_output_fps(self) -> int:
        """Playback clock only; ``fps`` and ``duration`` retain their model-clock meanings."""
        return self.output_fps if self.output_fps is not None else self.fps

    @property
    def vision_size(self) -> tuple[int, int]:
        """Vision size (width, height) in pixels.

        Per the VisionDataOverrides.aspect_ratio docstring, ``None`` means
        "default to 16:9 for all modes except editing". This property is only
        reached by generation and multiview editing code paths (single-view
        image/video editing branches off before this is consulted), so the
        documented legacy default applies here. Callers that want native aspect-ratio
        preservation (e.g. transfer inference) autodetect via
        cosmos3.vision.read_and_resize_media before reaching
        this property and never observe the fallback.
        """
        assert self.resolution
        aspect_ratio: AspectRatio = self.aspect_ratio or "16,9"
        if self.num_frames == 1:
            return IMAGE_RES_SIZE_INFO[self.resolution][aspect_ratio]
        else:
            return VIDEO_RES_SIZE_INFO[self.resolution][aspect_ratio]

    @property
    def lr_vision_size(self) -> tuple[int, int] | None:
        """Return the declared LR source size as width and height."""
        if self.lr_resolution is None:
            return None
        aspect_ratio: AspectRatio = self.aspect_ratio or "16,9"
        sizes = IMAGE_RES_SIZE_INFO if self.num_frames == 1 else VIDEO_RES_SIZE_INFO
        return sizes[self.lr_resolution][aspect_ratio]

    @property
    def requested_vision_size(self) -> tuple[int, int]:
        """Return the final requested size after explicit boundary adaptation."""
        if self.resolution_adapter_plan is not None:
            return self.resolution_adapter_plan.requested_output_size
        return self.vision_size

    @property
    def vision_extension(self) -> str:
        return ".jpg" if self.num_frames == 1 else ".mp4"


class VisionDataOverrides(OverridesBase, _VisionDataBase):
    edited_first_frame_path: ResolvedFilePathOrUrl | None = None
    """Edited target frame zero for video editing; the source video remains fully conditioned."""

    # Vision condition fields
    vision_path: ResolvedFilePathOrUrl | None = None
    """Path or URL to conditioning image/video."""
    lr_vision_path: ResolvedFilePathOrUrl | None = None
    """Path or URL to supplied LR media for image-to-image or video-to-video SR."""
    lr_resolution: Resolution | None = None
    """Declared LR input resolution for an LR-to-HR checkpoint capability."""
    resolution_adapter_policy: ResolutionAdapterPolicy | None = None
    """Explicit boundary policy for mapping unsupported dimensions to a declared SR pair."""
    resolution_adapter_output_size: tuple[pydantic.PositiveInt, pydantic.PositiveInt] | None = None
    """Final width and height requested after the selected model pair runs."""
    _resolution_adapter_plan: ResolutionAdapterPlan | None = pydantic.PrivateAttr(default=None)
    condition_frame_indexes_vision: Training[list[int] | None] = None
    """Latent frame indices to condition on. Defaults to [0] for image, [0, 1] for video."""
    condition_video_keep: Training[Literal["first", "last"] | None] = None
    """Whether to take the first or last ``max_frames`` of the conditioning
    video when it is longer than needed. Defaults to ``"first"``. No effect
    on image conditioning."""

    # Vision fields
    resolution: Resolution | None = None
    """Vision resolution.
    
    Defaults to model config resolution.
    """
    aspect_ratio: AspectRatio | None = None
    """Vision aspect ratio. When None, image/video editing preserves the input media's
    native aspect ratio; all other modes default to 16:9."""
    max_pixels: Training[pydantic.PositiveInt | None] = None
    """Maximum area for editing inputs after aspect-preserving resize."""
    padding_constant: Training[pydantic.PositiveInt | None] = None
    """Editing input dimensions are rounded down to multiples of this value."""
    fps: Fps | None = None
    """Model conditioning frames per second. Recommended range [10, 30]; quality may be degraded outside
    of this range. Released Auto camera models require 30 (also their default); use output_fps for playback."""
    output_fps: pydantic.PositiveInt | None = None
    """Saved video playback FPS for Auto RGB-only generation; defaults to fps. Does not resample frames
    or change model conditioning. Joint RGB/LiDAR currently requires output_fps == fps. Unsupported
    for other models and LiDAR-only generation."""
    num_frames: pydantic.PositiveInt | None = None
    """Number of vision frames.

    Legacy range by resolution: 256p: [24, 400], 480p: [24, 300], 720p: [24, 200].
    Explicit checkpoint capabilities declare their supported frame counts.
    """
    video_save_quality: VideoSaveQuality | None = None
    """Quality of the full-quality saved video ``vision.mp4`` (1-10, qscale)."""
    image_save_quality: Training[ImageSaveQuality | None] = None
    """Quality of the saved image (0-100)."""
    save_preview: Training[bool | None] = None
    """Whether to also emit a smaller, easy-to-download ``vision_preview.mp4`` alongside the
    full-quality video. The preview is the same resolution but H.264 CRF-encoded (see ``preview_crf``).
    No effect on image (single-frame) outputs. Defaults to True."""
    preview_crf: Training[VideoSaveCrf | None] = None
    """H.264 Constant Rate Factor for ``vision_preview.mp4`` (0-51, lower = higher quality / larger
    file). CRF is far more byte-efficient than the qscale ``video_save_quality`` path. Defaults to 28;
    raise it (e.g. 30-32) for a smaller preview, lower it for higher quality."""
    preview_preset: Training[str | None] = None
    """x264 speed/efficiency preset for ``vision_preview.mp4`` (e.g. 'fast', 'medium', 'slow').
    Slower presets give smaller files at the same CRF. Defaults to 'medium'."""

    @override
    def download(self, output_dir: Path):
        super().download(output_dir)
        self.vision_path = download_file(self.vision_path, output_dir, "vision")
        self.edited_first_frame_path = download_file(self.edited_first_frame_path, output_dir, "edited_first_frame")
        self.lr_vision_path = download_file(self.lr_vision_path, output_dir, "lr_vision")

    def _fill_save_compression_defaults(self, *, enable_preview: bool):
        """Populate the preview-video compression knobs (required on ``VisionDataArgs``).

        These have no per-modality JSON defaults, so they are filled here. The full-quality
        ``vision.mp4`` uses ``video_save_quality``; a smaller CRF-encoded ``vision_preview.mp4`` is
        also emitted (same resolution) for quick download.
        """
        if self.save_preview is None:
            self.save_preview = DEFAULT_SAVE_PREVIEW and enable_preview
        if self.preview_crf is None:
            self.preview_crf = DEFAULT_PREVIEW_CRF
        if self.preview_preset is None:
            self.preview_preset = DEFAULT_PREVIEW_PRESET

    def _build_vision_data(
        self,
        model_config: "InferenceModelSettings",
        sample_meta: SampleMeta,
    ) -> "ResolutionCapability | None":
        """Finalize and validate in-place."""
        if self.vision_path and "://" in self.vision_path:
            raise ValueError("Must call `download()` before building vision data")
        if self.lr_vision_path and "://" in self.lr_vision_path:
            raise ValueError("Must call `download()` before building LR vision data")

        if self.max_pixels is None:
            self.max_pixels = DEFAULT_MAX_PIXELS
        if self.padding_constant is None:
            self.padding_constant = DEFAULT_PADDING_CONSTANT

        # Reasoner mode treats ``vision_path`` as an image (PIL) or video (mp4) source; resolution/fps/num_frames are unused.
        if sample_meta.model_mode.is_reasoner:
            self.condition_frame_indexes_vision = self.condition_frame_indexes_vision or []
            self.condition_video_keep = self.condition_video_keep or "first"
            self.num_frames = self.num_frames or 1
            # Vision-output fields are unused by the reasoner but required by
            # OmniSampleArgs validation; fill in inert sentinels.
            if self.fps is None:
                self.fps = 1
            if self.video_save_quality is None:
                self.video_save_quality = 10
            if self.image_save_quality is None:
                self.image_save_quality = 0
            self._fill_save_compression_defaults(enable_preview=False)
            return None

        if self.condition_frame_indexes_vision is None:
            if sample_meta.model_mode == ModelMode.POLICY:
                self.condition_frame_indexes_vision = [0]
            elif sample_meta.condition_vision_mode:
                self.condition_frame_indexes_vision = DEFAULT_CONDITION_FRAME_INDEXES_VISION[
                    sample_meta.condition_vision_mode
                ]
            else:
                self.condition_frame_indexes_vision = []

        if self.condition_video_keep is None:
            self.condition_video_keep = "first"

        # Image editing defaults to its input image size. Image SR has an explicit HR output size.
        if sample_meta.model_mode != ModelMode.IMAGE2IMAGE or self.lr_vision_path is not None:
            if self.resolution is None:
                self.resolution = RESOLUTION_ADAPTER.validate_python(model_config.resolution)

        # Image-output modes always emit a single frame; infer it so callers don't
        # have to set ``num_frames=1`` in every text2image / image2image preset.
        if self.num_frames is None and sample_meta.vision_mode == VisionMode.IMAGE:
            self.num_frames = 1
        assert self.num_frames is not None
        resolved_aspect_ratio = (
            _resolve_output_aspect_ratio(
                resolution=self.resolution,
                aspect_ratio=self.aspect_ratio,
                vision_mode=sample_meta.vision_mode,
            )
            if self.resolution is not None
            else None
        )
        high_resolution = getattr(model_config, "high_resolution", None)
        capability_lr_resolution = self.lr_resolution
        if self.resolution_adapter_policy is not None:
            adapter_source_path = self.lr_vision_path
            if adapter_source_path is None:
                raise ValueError("Resolution adaptation requires a supplied lr_vision_path.")
            if self.resolution is None or resolved_aspect_ratio is None:
                raise ValueError("Resolution adaptation requires an output resolution and aspect ratio.")
            if high_resolution is None or not high_resolution.enabled:
                raise ValueError("Resolution adaptation requires an enabled high-resolution checkpoint capability.")
            resolution_sizes = (
                IMAGE_RES_SIZE_INFO if sample_meta.vision_mode == VisionMode.IMAGE else VIDEO_RES_SIZE_INFO
            )
            declared_lr_resolution = self.lr_resolution

            from cosmos_framework.inference.preprocessing.super_resolution import (
                probe_super_resolution_source_size,
            )

            assert adapter_source_path is not None
            requested_input_size = probe_super_resolution_source_size(Path(adapter_source_path))
            # By default, the source's aspect ratio fitted inside the requested HR bucket, which is the content
            # inference outputs without an adapter (1920x1080 of the 1920x1088 1080p 16:9 bucket).
            requested_output_size = self.resolution_adapter_output_size or fit_super_resolution_content_size(
                requested_input_size, resolution_sizes[self.resolution][resolved_aspect_ratio]
            )
            self._resolution_adapter_plan = build_resolution_adapter_plan(
                policy=self.resolution_adapter_policy,
                capabilities=high_resolution.capabilities,
                resolution_sizes=resolution_sizes,
                modality=sample_meta.model_mode.value,
                num_frames=self.num_frames,
                aspect_ratio=resolved_aspect_ratio,
                requested_input_size=requested_input_size,
                requested_output_size=requested_output_size,
            )
            if (
                declared_lr_resolution is not None
                and declared_lr_resolution != self._resolution_adapter_plan.capability_lr_resolution
            ):
                raise ValueError(
                    f"Declared lr_resolution {declared_lr_resolution!r} conflicts with the selected "
                    f"resolution-adapter input {self._resolution_adapter_plan.capability_lr_resolution!r}."
                )
            self.resolution = cast(
                Resolution,
                RESOLUTION_ADAPTER.validate_python(self._resolution_adapter_plan.capability_hr_resolution),
            )
            capability_lr_resolution = self._resolution_adapter_plan.capability_lr_resolution
            self.lr_resolution = cast(
                Resolution,
                RESOLUTION_ADAPTER.validate_python(capability_lr_resolution),
            )
            self.aspect_ratio = cast(
                AspectRatio,
                ASPECT_RATIO_ADAPTER.validate_python(self._resolution_adapter_plan.capability_aspect_ratio),
            )
            self.resolution_adapter_output_size = self._resolution_adapter_plan.requested_output_size
            resolved_aspect_ratio = self._resolution_adapter_plan.capability_aspect_ratio
        capability = (
            resolve_high_resolution_capability(
                model_config,
                sample_meta=sample_meta,
                resolution=self.resolution,
                aspect_ratio=resolved_aspect_ratio,
                num_frames=self.num_frames,
                lr_resolution=capability_lr_resolution,
            )
            if self.resolution is not None and resolved_aspect_ratio is not None
            else None
        )
        if self.fps is not None and (self.fps < 10 or self.fps > 30):
            log.warning(f"FPS {self.fps} is outside the recommended range [10, 30]. Quality may be degraded.")
        if self.num_frames > 1:
            assert self.resolution is not None
            if capability is None and self.resolution in IMAGE_ONLY_RESOLUTIONS:
                raise ValueError(
                    f"Resolution {self.resolution!r} only supports image generation (num_frames=1). "
                    f"For video, use one of: {sorted(MAX_NUM_FRAMES)}"
                )
            if capability is None and (
                self.num_frames < MIN_NUM_FRAMES or self.num_frames > MAX_NUM_FRAMES[self.resolution]
            ):
                log.warning(
                    f"Number of frames {self.num_frames} is outside the recommended range [{MIN_NUM_FRAMES}, {MAX_NUM_FRAMES[self.resolution]}]. Quality may be degraded."
                )
        if SMOKE and capability is None:
            self.num_frames = min(self.num_frames, 2)
        # Policy num_frames encodes the action horizon; its single observed RGB frame needs no temporal padding.
        if sample_meta.model_mode != ModelMode.POLICY:
            tokenizer = model_config.tokenizer
            temporal_compression_factor = tokenizer.temporal_compression_factor
            if (
                self.num_frames > 1
                and getattr(tokenizer, "pad_frames", 0) > 0
                and hasattr(tokenizer, "encode_chunk_frames")
            ):
                from cosmos_framework.model.tokenizer.visual.uniae.adapters import (
                    ceil_uniae_num_video_frames,
                )

                self.num_frames = ceil_uniae_num_video_frames(
                    self.num_frames,
                    tokenizer.encode_chunk_frames,
                    pad_frames=int(tokenizer.pad_frames),
                    temporal_compression_factor=temporal_compression_factor,
                    resolution=capability.tokenizer_resolution if capability is not None else self.resolution,
                )
            else:
                self.num_frames = (
                    math.ceil((self.num_frames - 1) / temporal_compression_factor) * temporal_compression_factor + 1
                )
        if capability is not None and self.num_frames != capability.num_frames:
            raise ValueError(
                f"Tokenizer frame alignment changed declared capability frame count from "
                f"{capability.num_frames} to {self.num_frames}."
            )
        if capability is not None:
            self.lr_resolution = cast(Resolution | None, capability.lr_resolution)
        # Preview only applies to multi-frame (video) outputs; it is additionally gated on
        # frame count at save time, so single-frame (image) modes never emit one.
        self._fill_save_compression_defaults(enable_preview=self.num_frames > 1)
        return capability

    def _build_video_editing_vision_data(self) -> None:
        """Finalize vision arguments for full-source, frame-aligned video editing."""
        multiview = getattr(self, "multiview", None)
        if multiview is not None:
            from cosmos_framework.inference.preprocessing.editing import (
                resolve_multiview_editing_frames,
            )

            self._validate_multiview_editing_options()
            if self.edited_first_frame_path is not None or self.condition_frame_indexes_vision:
                raise ValueError("Multiview editing does not support target prefix conditioning.")
            self.condition_frame_indexes_vision = []
            self.condition_video_keep = self.condition_video_keep or "first"
            if self.condition_video_keep != "first":
                raise ValueError("Multiview editing selects source frames from the beginning of each video.")
            assert self.num_frames is not None and self.fps is not None
            if SMOKE:
                self.num_frames = min(self.num_frames, 5)
            self.num_frames, selections = resolve_multiview_editing_frames(
                multiview.views, fps=self.fps, max_num_frames=self.num_frames
            )
            for view in multiview.views:
                view.source_frame_indices = selections[view.camera_key]
            self.max_pixels = self.max_pixels or DEFAULT_MAX_PIXELS
            self.padding_constant = self.padding_constant or DEFAULT_PADDING_CONSTANT
            self._fill_save_compression_defaults(enable_preview=True)
            return
        if self.vision_path and "://" in self.vision_path:
            raise ValueError("Must call `download()` before building vision data")
        if self.vision_path is None or self.condition_vision_mode != ConditionVisionMode.VIDEO:
            raise ValueError("Video editing requires a video 'vision_path' with model_mode='video2video'.")
        if self.condition_frame_indexes_vision and not (
            self.edited_first_frame_path is not None and self.condition_frame_indexes_vision == [0]
        ):
            raise ValueError(
                "Video editing does not support condition_frame_indexes_vision except target frame zero via edited_first_frame_path."
            )
        if self.edited_first_frame_path is not None:
            if Path(self.edited_first_frame_path).suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("edited_first_frame_path must be an image.")
            if "://" in self.edited_first_frame_path:
                raise ValueError("Must call download() before building edited first-frame data")

        self.condition_frame_indexes_vision = [0] if self.edited_first_frame_path is not None else []
        self.condition_video_keep = self.condition_video_keep or "first"
        self.max_pixels = self.max_pixels or DEFAULT_MAX_PIXELS
        self.padding_constant = self.padding_constant or DEFAULT_PADDING_CONSTANT

        assert self.num_frames is not None
        if self.fps is not None and (self.fps < 10 or self.fps > 30):
            log.warning(f"FPS {self.fps} is outside the recommended range [10, 30]. Quality may be degraded.")
        if SMOKE and self.num_frames > 1:
            # Video editing decodes to 4N+1 frames. Keep the smoke sample short while
            # preserving a multi-frame output so it is saved as vision.mp4, not vision.jpg.
            self.num_frames = 5
        self._fill_save_compression_defaults(enable_preview=True)


class SoundDataArgs(ArgsBase):
    enable_sound: bool = False
    sound_path: ResolvedFilePath | None = pydantic.Field(default=None, exclude_if=lambda value: value is None)


class SoundDataOverrides(OverridesBase):
    """Sound data overrides."""

    enable_sound: Training[bool | None] = None
    """Enable joint video+sound generation (t2vs mode). Requires a checkpoint with sound modules."""

    sound_path: ResolvedFilePathOrUrl | None = None
    """Audio clip to use as a clean condition for audio_image2video."""

    @override
    def download(self, output_dir: Path):
        super().download(output_dir)
        self.sound_path = download_file(self.sound_path, output_dir, "sound")

    def _build_sound_data(self, model_config: "InferenceModelSettings", sample_meta: SampleMeta):
        if sample_meta.model_mode == ModelMode.AUDIO_IMAGE2VIDEO:
            if self.sound_path is None:
                raise ValueError("audio_image2video requires a sound_path.")
            if sample_meta.condition_vision_mode != ConditionVisionMode.IMAGE or self.vision_path is None:
                raise ValueError("audio_image2video requires an image vision_path.")
            if self.autoregressive or self.camera_trajectory is not None or self.multiview is not None:
                raise ValueError("audio_image2video requires a single-view, non-autoregressive request.")
            self.enable_sound = True
        elif self.sound_path is not None:
            raise ValueError("sound_path requires model_mode=audio_image2video.")
        if self.enable_sound is None:
            self.enable_sound = False
        if self.enable_sound and not model_config.sound_gen:
            raise ValueError(
                "enable_sound=True requires a model with a sound tokenizer "
                "(model.config.sound_gen=True), but the loaded checkpoint has no sound tokenizer"
            )


class ActionDataArgs(ArgsBase):
    action_path: ResolvedFilePath | None = None
    kv_cache_frustum_path: ResolvedFilePath | None = None
    domain_name: str = ""
    raw_action_dim: int | None = None
    view_point: str | None = None
    format_prompt_as_json: bool = True


class ActionDataOverrides(OverridesBase):
    """Action data overrides."""

    action_path: ResolvedFilePathOrUrl | None = None
    """Path to action JSON. Accepts legacy ``[T,D]`` or a normalized-unified object with framewise domains."""
    kv_cache_frustum_path: ResolvedFilePathOrUrl | None = None
    """Camera-geometry JSON enabling eager frustum-IoU history retrieval (default 8/32/32).

    Contains c2w or pose_source=agibot_unified_v1_chunk16, fps, image_size,
    intrinsics or horizontal_fov_degrees, and finite near/far depths.
    pose_source=camera_batch instead uses the camera input's aligned poses and
    FPS, with fixed intrinsics/FOV and reference image_size from this JSON.
    Requires an unbounded physical KV archive; omission preserves ordinary inference.
    """
    domain_name: str | None = None
    """Scalar action domain for legacy arrays; structured mixed-domain action files carry their own names."""
    raw_action_dim: pydantic.PositiveInt | None = None
    """Raw action width. Structured ``normalized_unified_v1`` inputs infer and validate width 59."""
    view_point: str | None = None
    """Viewpoint description for the action prompt."""
    format_prompt_as_json: bool | None = None
    """Format the action prompt as structured JSON; disable for plain-caption training recipes."""

    @override
    def download(self, output_dir: Path):
        super().download(output_dir)
        self.action_path = download_file(self.action_path, output_dir, "action")
        self.kv_cache_frustum_path = download_file(self.kv_cache_frustum_path, output_dir, "kv_cache_frustum")

    def _build_action_data(self, model_config: "InferenceModelSettings", sample_meta: SampleMeta):
        if self.domain_name is None:
            self.domain_name = ""
        if self.format_prompt_as_json is None:
            # Preserve the historical public-inference behavior unless a sample
            # explicitly opts into the plain-caption path used during training.
            self.format_prompt_as_json = True

        mode = sample_meta.model_mode
        if not mode.is_action:
            return
        if not model_config.action_gen:
            raise ValueError(
                f"model_mode={mode.value!r} requires a model with action support "
                "(model.config.action_gen=True), but the loaded checkpoint has action_gen=False"
            )
        match mode:
            case ModelMode.FORWARD_DYNAMICS:
                if (
                    self.action_path is None
                    and self.raw_action_dim is None
                    and self.pickle_file is None
                    and self.tensors_file is None
                ):
                    raise ValueError(
                        f"'action_path', 'raw_action_dim', or a serialized input is required for "
                        f"model_mode={mode.value!r}"
                    )
            case ModelMode.INVERSE_DYNAMICS | ModelMode.WAM | ModelMode.POLICY:
                pass
            case _:
                assert_never(mode)

        if mode == ModelMode.POLICY:
            sample = cast("OmniSampleOverrides", self)
            if sample.condition_frame_indexes_vision != [0]:
                raise ValueError("Policy inference conditions on exactly the first observed frame per camera")
            if sample.num_frames is None or sample.num_frames < 2:
                raise ValueError("Policy num_frames must retain the action horizon plus its observation frame")
            if sample.autoregressive:
                raise ValueError(
                    "Policy inference predicts one action chunk; autoregressive video generation is unsupported"
                )

        if self.action_path and "://" in self.action_path:
            raise ValueError("Must call `download()` before building action data")


_ReasonerTemperature = Annotated[float, pydantic.Field(gt=0, le=100)]
_ReasonerTopP = Annotated[float, pydantic.Field(gt=0, le=1)]
_ReasonerRepetitionPenalty = Annotated[float, pydantic.Field(gt=0)]


class ReasonerDataArgs(ArgsBase):
    """Resolved reasoner (VLM) text-generation arguments. All fields are ``| None`` so
    non-reasoner samples (which never populate these) pass ``OmniSampleArgs`` validation;
    runtime values for reasoner mode come from ``defaults/reasoner/sample_args.json``."""

    max_new_tokens: pydantic.PositiveInt | None = None
    do_sample: bool | None = None
    temperature: _ReasonerTemperature | None = None
    top_k: pydantic.PositiveInt | None = None
    top_p: _ReasonerTopP | None = None
    repetition_penalty: _ReasonerRepetitionPenalty | None = None
    presence_penalty: float | None = None
    video_fps: pydantic.PositiveFloat | None = None


class ReasonerDataOverrides(OverridesBase):
    """Reasoner overrides for ``model_mode='reasoner'``. ``vision_path`` (if set) is
    used as the conditioning image; the VLM processor handles preprocessing."""

    max_new_tokens: pydantic.PositiveInt | None = None
    """Maximum number of new tokens to generate per prompt."""
    do_sample: bool | None = None
    """If True, sample from the logits; otherwise greedy decode."""
    temperature: _ReasonerTemperature | None = None
    """Sampling temperature. Ignored when ``do_sample`` is False."""
    top_k: pydantic.PositiveInt | None = None
    """Top-k logit truncation. Ignored when ``do_sample`` is False."""
    top_p: _ReasonerTopP | None = None
    """Nucleus-sampling threshold ``0 < top_p <= 1``. Ignored when ``do_sample`` is False."""
    repetition_penalty: _ReasonerRepetitionPenalty | None = None
    """CTRL/HF-style multiplicative repetition penalty (>0). ``1.0`` is identity."""
    presence_penalty: float | None = None
    """Additive presence penalty (any sign). ``0.0`` is identity."""
    video_fps: pydantic.PositiveFloat | None = None
    """Frames per second to sample from a video vision_path. None -> decoder default (2.0)."""

    def _build_reasoner_data(self, model_config: "InferenceModelSettings", sample_meta: SampleMeta):
        if not sample_meta.model_mode.is_reasoner:
            return
        self = cast("SampleDataOverrides", self)
        if not self.prompt.strip():
            raise ValueError("Reasoner inference requires a non-empty 'prompt'.")


class _TransferDataBase:
    @property
    def transfer_hints(self) -> dict[TransferHintKey, TransferOverrides | TransferArgs]:
        # Iteration order is `TransferHintKey` enum order, not JSON-key order — keep this
        # deterministic so the model sees a stable [ctrl_1, ..., ctrl_N] sequence.
        return {key: getattr(self, key.value) for key in TransferHintKey if getattr(self, key.value) is not None}

    @property
    def is_multiview_transfer(self) -> bool:
        """True for a single-hint transfer driven by per-view controls."""
        multiview = getattr(self, "multiview", None)
        return multiview is not None and multiview.has_control and len(self.transfer_hints) == 1

    @property
    def is_joint_cam_lidar_transfer(self) -> bool:
        """True when WSM, LiDAR, and camera views are present, and radar is not.

        The three joint predicates are mutually exclusive, mirroring the training
        flags: each names a different augmentor packing a different stream count.
        """
        return (
            TransferHintKey.LIDAR in self.transfer_hints
            and TransferHintKey.RADAR not in self.transfer_hints
            and TransferHintKey.WSM in self.transfer_hints
            and getattr(self, "multiview", None) is not None
        )

    @property
    def is_joint_cam_radar_transfer(self) -> bool:
        """True when WSM, radar, and camera views are present, and LiDAR is not."""
        return (
            TransferHintKey.RADAR in self.transfer_hints
            and TransferHintKey.LIDAR not in self.transfer_hints
            and TransferHintKey.WSM in self.transfer_hints
            and getattr(self, "multiview", None) is not None
        )

    @property
    def is_joint_cam_lidar_radar_transfer(self) -> bool:
        """True when WSM, LiDAR, radar, and camera views are all present."""
        return (
            TransferHintKey.LIDAR in self.transfer_hints
            and TransferHintKey.RADAR in self.transfer_hints
            and TransferHintKey.WSM in self.transfer_hints
            and getattr(self, "multiview", None) is not None
        )

    @property
    def is_joint_sensor_transfer(self) -> bool:
        """True for any joint mode that drives cameras from per-view controls.

        These modes read the camera control from ``multiview.views[*].control_path``
        and carry a bare ``wsm={}`` hint, so the single-hint multiview rules do not
        apply to them.
        """
        return (
            self.is_joint_cam_lidar_transfer
            or self.is_joint_cam_radar_transfer
            or self.is_joint_cam_lidar_radar_transfer
        )


class TransferDataArgs(ArgsBase, _TransferDataBase):
    edge: EdgeTransferArgs | None = None
    blur: BlurTransferArgs | None = None
    depth: TransferArgs | None = None
    seg: TransferArgs | None = None
    wsm: TransferArgs | None = None
    lidar: LidarTransferArgs | None = None
    radar: RadarTransferArgs | None = None
    negative_prompt_file: NegativePromptFile | None = None
    # Transfer sampling fields; caption-file multiview also uses num_video_frames_per_chunk.
    # Other fields stay None without transfer hints (consumers must guard with `transfer_hints`).
    num_video_frames_per_chunk: pydantic.PositiveInt | None = None
    num_conditional_frames: pydantic.NonNegativeInt | None = None
    max_frames: pydantic.PositiveInt | None = None
    show_control_condition: bool | None = None
    show_input: bool | None = None
    num_first_chunk_conditional_frames: pydantic.NonNegativeInt | None = None
    share_vision_temporal_positions: bool | None = None
    emphasize_control_in_prompt: bool | None = None
    transfer_resize_mode: Literal["center_crop", "direct_resize"] | None = None
    transfer_output_size: Literal["model", "original"] | None = None


# Transfer-only fields that get read even when no hint is set, contrary to the
# contract above that consumers guard on ``transfer_hints``. Listing the
# exceptions rather than the rule, because being inert without a hint is what
# these fields are supposed to be, and a list of the well-behaved ones would
# need editing every time one is added.
#
# ``share_vision_temporal_positions`` is read by ``multiview_sample_inputs``
# (``inference/preprocessing/multiview.py``; legacy ``_get_multiview_sample_data``)
# for every multiview sample, transfer or not, and copied into the
# ``SequencePlan`` where it selects the temporal mRoPE layout of a sample with
# more than one vision item (the packer shares the grid only when ``num_vis > 1``).
# That has to match what the checkpoint trained under, so a ``False`` on a
# hint-less sample is not safely inert: it would generate under the wrong layout
# as soon as the sample packs several items, instead of failing.
#
# A field added below belongs here only if some consumer reads it without
# checking ``transfer_hints`` first. Guarding that consumer is the better fix,
# and leaves this set empty.
_READ_WITHOUT_TRANSFER_HINT = frozenset({"share_vision_temporal_positions"})


class TransferDataOverrides(OverridesBase, _TransferDataBase):
    """Transfer inference overrides — activated when at least one control hint is set."""

    edge: EdgeTransferOverrides | None = None
    """Edge transfer control configuration."""
    blur: BlurTransferOverrides | None = None
    """Blur transfer control configuration."""
    depth: TransferOverrides | None = None
    """Depth transfer control configuration."""
    seg: TransferOverrides | None = None
    """Segmentation transfer control configuration."""
    wsm: TransferOverrides | None = None
    """World Scenario Map (hdmap_bbox) transfer control configuration."""
    lidar: LidarTransferOverrides | None = None
    """HD-map rangemap control (``.pt``, MADS ``.tar``, or rangeview directory).

    Lidar-only: set ``lidar.control_path``; do not set ``wsm``, ``multiview``, or
    ``vision_path``. Joint: pair with ``wsm: {}`` and one or more camera views.
    """
    radar: RadarTransferOverrides | None = None
    """HD-map BEV control on the native ARS 620 polar grid (MADS ``radar_bev`` ``.tar``,
    or a ``.pt`` holding a ``[6,T,1024,1024]`` clip).

    Joint only: pair ``radar.control_path`` with ``wsm: {}`` and one or more camera
    views. There is no radar-only mode, and radar cannot be combined with ``lidar``.
    """
    negative_prompt_file: NegativePromptFile | None = None
    """JSON negative caption file for transfer specs: absolute, relative to the launch folder or the spec (launch folder first), or a bare filename under ``defaults/``."""
    num_video_frames_per_chunk: pydantic.PositiveInt | None = None
    """Number of video frames per autoregressive chunk."""
    num_conditional_frames: pydantic.NonNegativeInt | None = None
    """Number of conditional frames from the previous chunk for autoregressive generation."""
    max_frames: pydantic.PositiveInt | None = None
    """Maximum number of input frames to read."""
    show_control_condition: bool | None = None
    """If True, concatenate control video in the output."""
    show_input: bool | None = None
    """If True, concatenate input video in the output."""
    num_first_chunk_conditional_frames: pydantic.NonNegativeInt | None = None
    """Number of frames from vision_path to condition on in the first chunk.
    0 = t2v (no conditioning), 1 = i2v, >1 = v2v."""
    share_vision_temporal_positions: bool | None = None
    """If True, all vision items in a transfer sample share one temporal mRoPE grid
    (controlnet-style: control frame k and target frame k get the same temporal id).
    Must match the regime the checkpoint was trained under — checkpoints trained with
    the temporal-id-fix require True, ablation `*_no_temporal_share_*` checkpoints
    require False. Defaults to True via `_TRANSFER_SAMPLE_DEFAULTS`."""
    emphasize_control_in_prompt: bool | None = None
    """If True (default), auto-append a one-sentence directive to the user prompt that
    names the active control modality (e.g. "Follow the edge control video precisely.
    ..."). Set False for clean baselines / ablations. The system prompt is unchanged."""
    transfer_resize_mode: Literal["center_crop", "direct_resize"] | None = None
    """Spatial preprocessing for bidirectional, Stage 1 TF, Stage 2 TF-dCM, or Stage 3 SF-DMD Transfer.
    The default center_crop preserves legacy checkpoints. direct_resize matches the teacher
    fine-tuned without spatial padding: full-frame RGB bicubic, depth bilinear,
    segmentation nearest, with at most 3% aspect distortion at 480 or 720."""
    transfer_output_size: Literal["model", "original"] | None = None
    """Save generated RGB at the model bucket size (default) or restore the original
    source dimensions. original requires direct_resize; the model-size RGB is
    retained separately for inspection; evaluation uses the selected output size.
    MP4 encoding adds one bottom/right pixel
    when the corresponding source dimension is odd; output metadata records it."""

    @pydantic.model_validator(mode="after")
    def _validate_transfer_hints(self) -> Self:
        hint_field_names = {k.value for k in TransferHintKey}
        transfer_only = [
            name
            for name in TransferDataOverrides.__annotations__
            if name in type(self).model_fields and name not in hint_field_names
        ]
        declared = []
        for name in transfer_only:
            value = getattr(self, name)
            if value is None:
                continue
            multiview = getattr(self, "multiview", None)
            if (
                multiview is not None
                and (multiview.load_caption_from_data or multiview.has_camera_pose)
                and name in {"num_video_frames_per_chunk", "num_conditional_frames", "share_vision_temporal_positions"}
            ):
                # Hint-less caption-file and camera-pose rollouts consume these chunking options too.
                continue
            # Switching off a behaviour nothing reads without a hint is not a
            # declaration of transfer intent. ``True`` still is, since asking
            # for a transfer behaviour with nothing to control is a real
            # mistake rather than a no-op.
            #
            # Identity rather than equality, because ``0 == False`` and a zero
            # on the integer knobs is a stated value.
            if value is False and name not in _READ_WITHOUT_TRANSFER_HINT:
                continue
            declared.append(name)
        if declared and not self.transfer_hints:
            raise ValueError(
                f"transfer inference requires at least one control hint ({', '.join(k.value for k in TransferHintKey)})"
            )
        return self

    @override
    def download(self, output_dir: Path):
        super().download(output_dir)
        sensor_controls = [
            config
            for config in self.transfer_hints.values()
            if isinstance(config, TransferOverrides)
            and config._sensor_download_stem
            and "://" in str(config.control_path or "")  # only controls that are actually downloaded can collide
        ]
        for config in self.transfer_hints.values():
            assert isinstance(config, TransferOverrides)
            config.download(output_dir, distinct_sensor_stem=len(sensor_controls) > 1)

    _TRANSFER_SAMPLE_DEFAULTS: ClassVar[dict[str, Any]] = {
        "num_video_frames_per_chunk": 93,
        "num_conditional_frames": 1,
        "max_frames": 5000,
        "show_control_condition": False,
        "show_input": False,
        "num_first_chunk_conditional_frames": 0,
        # Default True matches the recommended (post-fix) checkpoints. Pass False
        # explicitly to match `*_no_temporal_share_*` ablation checkpoints. See
        # projects/cosmos3/cosmos3/docs/transfer_temporal_id_fix.md.
        "share_vision_temporal_positions": True,
        "emphasize_control_in_prompt": True,
        "transfer_resize_mode": "center_crop",
        "transfer_output_size": "model",
    }
    _SF_DMD_TRANSFER_MAX_FRAMES: ClassVar[dict[str, int]] = {"480": 201, "720": 81}
    _SF_DMD_TRANSFER_RECTIFIED_FLOW_SHIFT: ClassVar[dict[str, float]] = {
        "256": 3.0,
        "480": 5.0,
        "720": 10.0,
    }
    _TRANSFER_HINT_DEFAULTS: ClassVar[dict[TransferHintKey, dict[str, Any]]] = {
        TransferHintKey.EDGE: {"preset_edge_threshold": PresetEdgeThreshold.MEDIUM},
        TransferHintKey.BLUR: {"preset_blur_strength": PresetBlurStrength.MEDIUM},
        # The final _build() dumps nested overrides with None intact, so the args
        # field default alone cannot resolve an omitted conditional-sweep count.
        TransferHintKey.LIDAR: {"num_conditional_sweeps": 1},
        # The RadarBench clip is an opt-in extra; the generated radar artifact is radar.safetensors.
        TransferHintKey.RADAR: {"write_radar_bench_clip": False},
    }
    # Applied before vision finalization when the user omitted the field, so LiDAR
    # keeps its 10 Hz / 96-sweep training recipe instead of video2video's 24 fps.
    _TRANSFER_DEFAULTS: ClassVar[dict[TransferHintKey, dict[str, Any]]] = {
        TransferHintKey.LIDAR: {
            "num_frames": 96,
            "fps": 10,
            "num_video_frames_per_chunk": 96,
            "guidance": 3.0,
            "control_guidance": 1.0,
        },
    }
    # Joint WSM + LiDAR uses the camera clock. ``num_frames`` stays
    # the camera count (multiview default 93); sweeps are ``round(num_frames * 10 / 30)``.
    # Training is 11-view 480p with 200 camera frames / 67 sweeps — set ``num_frames``
    # and ``resolution`` to match that window.
    _JOINT_CAM_LIDAR_DEFAULTS: ClassVar[dict[str, Any]] = {
        "fps": 30,
        "resolution": "480",
        "control_guidance": 1.0,
    }
    # Joint WSM + radar also runs on the camera clock. Unlike LiDAR there is no sweep
    # count to derive here: the ARS 620 cycles at 20 Hz with camera ids advancing by 1
    # or 2 alternately, so the scan count comes from whichever scans the archive placed
    # inside the camera window rather than from ``num_frames``.
    _JOINT_CAM_RADAR_DEFAULTS: ClassVar[dict[str, Any]] = {
        "fps": 30,
        "resolution": "480",
        "control_guidance": 1.0,
    }
    # Joint WSM + LiDAR + radar puts all three streams on the one camera clock, so it
    # inherits both recipes: sweeps from ``num_frames``, scans from the archive.
    _JOINT_CAM_LIDAR_RADAR_DEFAULTS: ClassVar[dict[str, Any]] = {
        "fps": 30,
        "resolution": "480",
        "control_guidance": 1.0,
    }

    def _validate_joint_camera_views(self, mode: str) -> None:
        """Check the camera side shared by every joint camera + range-sensor mode.

        ``mode`` names the caller's recipe so the message points at the JSON the user
        actually wrote rather than at whichever validator happened to run first.
        """
        self = cast("SampleDataOverrides", self)
        assert self.multiview is not None
        if not self.multiview.views:
            raise ValueError(f"{mode} requires at least one multiview view")
        has_vision_paths = [view.vision_path is not None for view in self.multiview.views]
        if any(has_vision_paths) and not all(has_vision_paths):
            raise ValueError(f"{mode} does not support partial-view conditioning")
        for view_index, view in enumerate(self.multiview.views):
            if view.control_path is None:
                raise ValueError(f"{mode} requires control_path for every view (missing at views[{view_index}])")
        if self.transfer_hints[TransferHintKey.WSM].control_path is not None:
            raise ValueError(f"{mode} uses the view control_path; do not also set wsm.control_path")

    def _validate_lidar_transfer(self) -> None:
        """Reject lidar combinations that later vision-path parsing would mis-report.

        Four exclusive modes:
        * lidar-only: ``lidar.control_path``, no ``wsm``, no ``multiview``, no ``vision_path``
        * WSM-only: handled by ``_validate_multiview_options``
        * joint: ``wsm`` + ``lidar.control_path`` + one or more camera views
        * tri-sensor: the joint form plus ``radar.control_path``, whose camera side
          ``_validate_radar_transfer`` owns so the message names all three streams
        """
        self = cast("SampleDataOverrides", self)
        hints = self.transfer_hints
        if TransferHintKey.LIDAR not in hints:
            return
        with_radar = TransferHintKey.RADAR in hints
        allowed = {TransferHintKey.LIDAR, TransferHintKey.WSM}
        if with_radar:
            allowed.add(TransferHintKey.RADAR)
        if set(hints) - allowed:
            raise ValueError("lidar transfer cannot be combined with other control hints")
        if self.vision_path is not None:
            raise ValueError("lidar transfer uses lidar.control_path; vision_path is not supported")
        if hints[TransferHintKey.LIDAR].control_path is None:
            raise ValueError("lidar transfer requires lidar.control_path")
        lidar_hint = cast("LidarTransferOverrides", hints[TransferHintKey.LIDAR])
        if (lidar_hint.write_kpi_dump or lidar_hint.reference_path is not None) and self.multiview is None:
            raise ValueError("lidar.write_kpi_dump / lidar.reference_path are joint camera + LiDAR inference only")
        if with_radar:
            return

        has_wsm = TransferHintKey.WSM in hints
        has_multiview = self.multiview is not None
        if has_wsm and has_multiview:
            self._validate_joint_camera_views("joint camera+LiDAR transfer")
            return
        if has_multiview:
            raise ValueError("lidar transfer does not support multiview; set lidar.control_path")
        if has_wsm:
            raise ValueError("lidar + wsm requires multiview with at least one camera view")

    def _validate_radar_transfer(self) -> None:
        """Reject radar combinations the joint batch builders cannot express.

        Radar is always joint with cameras: ``wsm`` + ``radar.control_path`` + one or
        more camera views, optionally with ``lidar.control_path`` for the tri-sensor
        recipe. Unlike LiDAR there is no radar-only mode, because the radar recipe was
        only ever trained jointly with cameras.
        """
        self = cast("SampleDataOverrides", self)
        hints = self.transfer_hints
        if TransferHintKey.RADAR not in hints:
            return
        with_lidar = TransferHintKey.LIDAR in hints
        allowed = {TransferHintKey.RADAR, TransferHintKey.WSM}
        if with_lidar:
            allowed.add(TransferHintKey.LIDAR)
        if set(hints) - allowed:
            raise ValueError("radar transfer cannot be combined with other control hints")
        if self.vision_path is not None:
            raise ValueError("radar transfer uses radar.control_path; vision_path is not supported")
        if hints[TransferHintKey.RADAR].control_path is None:
            raise ValueError("radar transfer requires radar.control_path")
        if TransferHintKey.WSM not in hints or self.multiview is None:
            raise ValueError("radar transfer requires wsm and multiview with at least one camera view")
        self._validate_joint_camera_views(
            "joint camera+LiDAR+radar transfer" if with_lidar else "joint camera+radar transfer"
        )

    def _apply_transfer_sampling_defaults(self, *, user_fields: frozenset[str]) -> None:
        """Overwrite modality defaults with the active hint recipe.

        Lidar-only keeps 96 sweeps @ 10 Hz. Every joint mode uses the camera clock
        (30 fps) and does not inherit the lidar-only sweep recipe.
        """
        self = cast("SampleDataOverrides", self)
        joint_defaults = None
        if self.is_joint_cam_lidar_radar_transfer:
            joint_defaults = self._JOINT_CAM_LIDAR_RADAR_DEFAULTS
        elif self.is_joint_cam_lidar_transfer:
            joint_defaults = self._JOINT_CAM_LIDAR_DEFAULTS
        elif self.is_joint_cam_radar_transfer:
            joint_defaults = self._JOINT_CAM_RADAR_DEFAULTS
        if joint_defaults is not None:
            for field, value in joint_defaults.items():
                if field not in user_fields:
                    setattr(self, field, value)
            return
        hints = self.transfer_hints
        if len(hints) != 1:
            return
        hint_key = next(iter(hints))
        for field, value in self._TRANSFER_DEFAULTS.get(hint_key, {}).items():
            if field not in user_fields:
                setattr(self, field, value)

    def _build_transfer_data(
        self,
        model_config: "InferenceModelSettings",
        sample_meta: SampleMeta,
        *,
        user_fields: frozenset[str] = frozenset(),
    ):
        self = cast("SampleDataOverrides", self)
        hints = self.transfer_hints
        if not hints:
            return

        # Found means: a resolved path, or a bare filename under defaults/ (never a defaults/ match by the
        # last component of a longer path, which would hide a typo in its folder).
        neg_file_missing = self.negative_prompt_file is not None and not any(
            c.is_file() for c in _negative_prompt_file_candidates(self.negative_prompt_file)
        )
        if neg_file_missing:
            # A sample loaded from a spec file also tried the spec's own folder when the spec was parsed (a
            # match there is stored as an absolute path). Nothing here records whether this sample came from
            # a spec file, so that folder is named as conditional rather than as always tried.
            tried = (
                ", ".join(str(c) for c in _negative_prompt_file_candidates(cast(str, self.negative_prompt_file)))
                + ", and the spec file's folder if the sample came from a spec file"
            )
            if self.negative_prompt is None:
                # The file would be read and is not there: fail this sample only. A ValueError here is
                # per-sample, so --skip-invalid-samples skips it instead of stopping the batch.
                raise ValueError(f"negative_prompt_file not found: {self.negative_prompt_file} (tried {tried})")
            log.warning(
                f"[transfer] negative_prompt_file not found: {self.negative_prompt_file} (tried {tried}). "
                "It is not used, because a negative_prompt is already set; fix or remove the path."
            )
        elif self.negative_prompt is None and self.negative_prompt_file is not None:
            self.negative_prompt = _load_transfer_negative_prompt_file(self.negative_prompt_file)
        elif (
            self.negative_prompt_file is not None
            and "negative_prompt" in user_fields
            and "negative_prompt_file" in user_fields
        ):
            log.warning(
                f"[transfer] both 'negative_prompt' and 'negative_prompt_file' are set; "
                f"'negative_prompt_file' ({self.negative_prompt_file}) is ignored."
            )

        # Caption-file multiview requests already resolved an explicit frame count into their chunk length.
        # Otherwise leave it None for inference to derive from the caption span: the generic 93-frame
        # transfer default must not truncate a longer caption. These multiview requests never reach
        # the autoregressive transfer path that requires a concrete transfer-default chunk length.
        skipped_defaults = (
            {"num_video_frames_per_chunk"}
            if self.multiview is not None and self.multiview.load_caption_from_data
            else frozenset()
        )
        for field, default in self._TRANSFER_SAMPLE_DEFAULTS.items():
            if field not in skipped_defaults and getattr(self, field) is None:
                setattr(self, field, default)

        if self.transfer_output_size == "original" and self.transfer_resize_mode != "direct_resize":
            raise ValueError("transfer_output_size='original' requires transfer_resize_mode='direct_resize'")
        if self.transfer_resize_mode == "direct_resize":
            video_temporal_causal = bool(getattr(model_config, "video_temporal_causal", False))
            if self.autoregressive or video_temporal_causal:
                strategy = getattr(model_config, "causal_training_strategy", None)
                fixed_step_sampler = getattr(model_config, "fixed_step_sampler_config", None)
                is_self_forcing = getattr(model_config, "simulation_mode", None) == "self_forcing"
                # Self-forcing checkpoints use their distilled sampler even if
                # their config retains an inherited teacher-forcing strategy.
                if is_self_forcing:
                    supported_causal_stage = fixed_step_sampler is not None
                else:
                    # Stage-3 student exports omit training-only simulation_mode;
                    # they retain strategy='none' and the distilled fixed sampler.
                    supported_causal_stage = (strategy == "teacher_forcing" and fixed_step_sampler is None) or (
                        strategy in {"teacher_forcing_dcm", "none"} and fixed_step_sampler is not None
                    )
                if not (
                    self.autoregressive
                    and video_temporal_causal
                    and supported_causal_stage
                    and getattr(model_config, "teacher_forcing_frames_per_chunk", None) == 1
                ):
                    raise ValueError(
                        "Direct Transfer resizing requires a bidirectional teacher or an autoregressive "
                        "Stage 1 teacher_forcing checkpoint without a fixed sampler or Stage 2 teacher_forcing_dcm "
                        "checkpoint with a fixed sampler or Stage 3 SF-DMD checkpoint with a fixed sampler, "
                        "with one latent frame per chunk"
                    )
                if (
                    len(hints) != 1
                    or self.num_first_chunk_conditional_frames != 0
                    or getattr(self, "control_guidance", None) != 1.0
                    or not self.share_vision_temporal_positions
                ):
                    raise ValueError(
                        "Direct causal Transfer requires exactly one control hint, "
                        "num_first_chunk_conditional_frames=0, control_guidance=1.0, "
                        "and share_vision_temporal_positions=true"
                    )
            if self.multiview is not None or any(
                key not in {TransferHintKey.EDGE, TransferHintKey.BLUR, TransferHintKey.DEPTH, TransferHintKey.SEG}
                for key in hints
            ):
                raise ValueError("Direct Transfer resizing supports single-view edge, blur, depth, and seg only")
            if self.resolution not in {"480", "720"}:
                raise ValueError("Direct Transfer resizing supports the teacher's trained 480 and 720 tiers only")

        for hint_key, config in hints.items():
            if config.weight is None:
                config.weight = 1.0
            for field, default in self._TRANSFER_HINT_DEFAULTS.get(hint_key, {}).items():
                if getattr(config, field) is None:
                    setattr(config, field, default)

            multiview_has_control = self.multiview is not None and self.multiview.has_control
            if self.vision_path is None and config.control_path is None and not multiview_has_control:
                raise ValueError(
                    f"transfer inference requires 'vision_path' or a pre-computed 'control_path' (hint: {hint_key})"
                )

    def _apply_sf_dmd_transfer_inference_contract(
        self,
        *,
        model_config: "InferenceModelSettings",
        user_fields: frozenset[str],
    ) -> None:
        """Apply the trained mixed-resolution limits to SF-DMD Transfer inference."""
        self = cast("SampleDataOverrides", self)
        if not self.transfer_hints or not self.autoregressive:
            return
        video_temporal_causal = bool(getattr(model_config, "video_temporal_causal", False))
        is_self_forcing = getattr(model_config, "simulation_mode", None) == "self_forcing"
        is_distilled = getattr(model_config, "fixed_step_sampler_config", None) is not None
        if not video_temporal_causal or not (is_self_forcing or is_distilled):
            return
        if int(getattr(model_config, "teacher_forcing_frames_per_chunk", 1) or 1) != 1:
            return
        replay_policy = getattr(model_config, "teacher_forcing_replay_policy", None)
        if (
            getattr(replay_policy, "control_visibility", None) != "causal"
            or not getattr(replay_policy, "controls_read_strict_past_clean_rgb", False)
            or getattr(replay_policy, "clean_pass_causality", None) != "frame"
        ):
            return

        resolution = self.resolution
        frame_cap = self._SF_DMD_TRANSFER_MAX_FRAMES.get(resolution)
        if frame_cap is not None and "max_frames" not in user_fields:
            self.max_frames = min(self.max_frames or frame_cap, frame_cap)

        if "shift" not in user_fields:
            resolution_shift = self._SF_DMD_TRANSFER_RECTIFIED_FLOW_SHIFT.get(resolution)
            if resolution_shift is not None:
                self.shift = resolution_shift


class InteractiveDataArgs(ArgsBase):
    """Resolved interactive (causal AR / diffusion-forcing) inference arguments.

    Houses fields that only apply to the core simulation AR pipeline:
    per-frame autoregressive generation, diffusion-forcing seed sigma, and camera
    trajectory & robot trajectory action conditioning for forward-dynamics models.
    """

    autoregressive: bool = False
    joint_generation: bool | None = None
    save_latents: bool = False
    joint_ar_use_persistent_kv: bool = False
    ar_use_text_cache: bool = False
    lidar_condition_path: Path | None = None
    num_lidar_condition_frames: Literal[0, 1] = 0
    action_condition: bool = False
    sigma_diffusion_forcing: float | None = None
    camera_trajectory: str | None = None
    camera_translation_scale: float = 1.0
    camera_action_normalization: CameraActionNormalization = "global_asinh"
    camera_num_frames: CameraNumFrames | None = None
    camera_pose_convention: PoseConvention = "backward_chunk_anchored_16f"


class InteractiveDataOverrides(OverridesBase):
    """Interactive (causal AR / diffusion-forcing) inference overrides.

    Activated for causal/AR experiments running per-frame generation, with optional
    camera-trajectory & robot trajectory action conditioning for forward-dynamics (FDM) models.
    """

    autoregressive: bool | None = None
    """If True, use autoregressive per-frame generation. Defaults to model_config.video_temporal_causal."""
    joint_generation: Training[Annotated[bool | None, tyro_arg(constructor=bool)]] = None
    """Generate joint RGB/LiDAR or RGB/radar. Omit to follow the manifest. False ignores LiDAR inputs and conflicts with radar controls."""
    save_latents: Annotated[bool | None, tyro_arg(constructor=bool)] = None
    """Save causal multiview RGB/joint latents alongside the generated videos."""
    joint_ar_use_persistent_kv: Training[Annotated[bool | None, tyro_arg(constructor=bool)]] = None
    """Use the full-history joint AR cache. Incompatible with rolling KV profiles."""
    ar_use_text_cache: Annotated[bool | None, tyro_arg(constructor=bool)] = None
    """Reuse caption computation and communication within each rolling multiview_flex_kv replay AR chunk."""
    lidar_condition_path: Training[ResolvedFilePath | None] = None
    """Local tokenizer-ready metric LiDAR tensor (.pt), including target intensity."""
    num_lidar_condition_frames: Training[Literal[0, 1] | None] = None
    """Condition causal joint generation on zero or one initial LiDAR sweep."""

    @pydantic.model_validator(mode="before")
    @classmethod
    def _select_generation_mode(cls, data: Any) -> Any:
        # Explicit RGB selection must discard unused media before path validation
        # and download, including when a defaults_file is merged later.
        if isinstance(data, dict) and data.get("joint_generation") is not None:
            joint = pydantic.TypeAdapter(bool).validate_python(data["joint_generation"])
            if not joint:
                if any(data.get(key) for key in ("lidar", "lidar_condition_path", "num_lidar_condition_frames")):
                    warnings.warn(
                        "RGB-only generation ignores LiDAR inputs (--no-joint-generation).", UserWarning, stacklevel=2
                    )
                return {**data, "lidar": None, "lidar_condition_path": None, "num_lidar_condition_frames": 0}
        return data

    action_condition: bool | None = None
    """If True, enable action-conditioned autoregressive generation. Defaults to False."""
    sigma_diffusion_forcing: float | None = None
    """Post-shift sigma used to seed clean context frames into the KV cache under
    diffusion_forcing AR inference. Overrides model.config.sigma_diffusion_forcing when set.
    Ignored when causal_training_strategy != 'diffusion_forcing'."""
    camera_trajectory: str | None = None
    """Camera trajectory string parsed by ``parse_camera_string``
    (e.g. 'w-30,right-15,w-15'). Mutually exclusive with ``action_path``;
    only valid for ``action_mode='forward_dynamics'``."""
    camera_translation_scale: float | None = None
    """Translation scale used to normalize generated camera-trajectory actions.
    Set this to the training camera dataset's ``translation_scale``; use 1.0 with ``global_asinh``."""
    camera_action_normalization: CameraActionNormalization | None = None
    """Camera action normalization matching training. Defaults to ``global_asinh``."""
    camera_num_frames: CameraNumFrames | None = None
    """Number of camera poses/actions to consume, independently of tokenizer frame-count alignment."""
    camera_pose_convention: PoseConvention | None = None
    """Relative-pose convention used to encode ``camera_trajectory``. Defaults to ``backward_chunk_anchored_16f``."""

    def _build_interactive_data(
        self, *, model_config: "InferenceModelSettings", autoregressive_configured: bool
    ) -> None:
        self = cast("SampleDataOverrides", self)
        self.save_latents = bool(self.save_latents)
        self.joint_ar_use_persistent_kv = bool(self.joint_ar_use_persistent_kv)
        self.ar_use_text_cache = bool(self.ar_use_text_cache)
        if self.num_lidar_condition_frames is None:
            self.num_lidar_condition_frames = 0
        if not autoregressive_configured and getattr(model_config, "video_temporal_causal", False):
            self.autoregressive = True
        elif self.autoregressive is None:
            self.autoregressive = False

        if self.action_condition is None:
            self.action_condition = False
        if self.camera_translation_scale is None:
            self.camera_translation_scale = 1.0
        if self.camera_action_normalization is None:
            self.camera_action_normalization = "global_asinh"
        if self.camera_pose_convention is None:
            self.camera_pose_convention = "backward_chunk_anchored_16f"


class _SampleDataBase:
    @property
    def resolved_model_mode(self) -> ModelMode:
        """Return ``model_mode`` if set, else infer the VFM modality from ``vision_path`` and ``num_frames``."""
        self = cast(SampleDataOverrides, self)
        if self.model_mode is not None:
            return self.model_mode
        condition_vision_mode = self.condition_vision_mode
        if self.multiview is not None:
            condition_vision_mode = self.multiview.condition_vision_mode
        input_mode = condition_vision_mode.value if condition_vision_mode else "text"
        output_mode = VisionMode.IMAGE.value if self.num_frames == 1 else VisionMode.VIDEO.value
        return ModelMode(f"{input_mode}2{output_mode}")

    @property
    def sample_meta(self) -> SampleMeta:
        self = cast(SampleDataOverrides, self)
        mode = self.resolved_model_mode
        has_transfer_hints = bool(getattr(self, "transfer_hints", {}))
        if self.multiview is not None:
            if self.editing_instruction is not None:
                raise ValueError("Multiview editing requires per-view editing_instruction, not a global instruction")
            if self.multiview.has_editing_instructions:
                if has_transfer_hints or mode != ModelMode.VIDEO2VIDEO:
                    raise ValueError("Per-view editing instructions require video2video without transfer hints")
        if self.editing_instruction is not None:
            if has_transfer_hints:
                raise ValueError("editing_instruction and transfer hints are mutually exclusive.")
            if mode not in {ModelMode.IMAGE2IMAGE, ModelMode.VIDEO2VIDEO}:
                raise ValueError("editing_instruction requires model_mode='image2image' or model_mode='video2video'.")
        condition_vision_mode = self.condition_vision_mode
        if self.multiview is not None:
            condition_vision_mode = self.multiview.condition_vision_mode
        return SampleMeta(
            model_mode=mode,
            vision_mode=VisionMode.from_model_mode(mode),
            condition_vision_mode=condition_vision_mode,
        )


class SampleDataArgs(
    _SampleDataBase,
    EditingArgs,
    TextDataArgs,
    VisionDataArgs,
    SoundDataArgs,
    ActionDataArgs,
    ReasonerDataArgs,
    TransferDataArgs,
    MultiviewDataArgs,
    InteractiveDataArgs,
):
    model_mode: ModelMode


class SampleDataOverrides(
    _SampleDataBase,
    EditingOverrides,
    TextDataOverrides,
    VisionDataOverrides,
    SoundDataOverrides,
    ActionDataOverrides,
    ReasonerDataOverrides,
    TransferDataOverrides,
    MultiviewDataOverrides,
    InteractiveDataOverrides,
):
    """Sample data arguments for 'OmniMoTModel.generate_samples'."""

    model_mode: ModelMode | None = None
    """Generation modality. When omitted, the VFM modality is inferred from ``vision_path`` and
    ``num_frames``; action modes must be set explicitly."""




class PromptUpsamplingArgs(ArgsBase):
    native_prompt_upsampling: bool = False
    """If True, use the native prompt upsampler."""
    prompt_upsampler_max_tokens: pydantic.PositiveInt
    """Maximum tokens generated by the prompt upsampler."""
    prompt_upsampler_temperature: pydantic.NonNegativeFloat
    """Native prompt upsampler sampling temperature."""
    prompt_upsampler_top_p: PromptUpsamplerProbability
    """Native prompt upsampler nucleus sampling probability."""
    prompt_upsampler_top_k: pydantic.NonNegativeInt
    """Native prompt upsampler top-k sampling limit."""
    prompt_upsampler_repetition_penalty: pydantic.PositiveFloat
    """Native prompt upsampler CTRL/HF-style multiplicative repetition penalty.

    Applied to logits at vocab positions already seen in each caption's
    history (prompt + everything generated so far).  ``>1.0`` discourages
    verbatim repetition, ``<1.0`` encourages it, ``1.0`` is identity and
    adds zero overhead to the reasoner AR loop.  Constrained ``> 0`` so
    the CTRL formula (``logit /= penalty`` for positive logits, ``logit *
    penalty`` for negative) stays well-defined.
    """
    prompt_upsampler_presence_penalty: float
    """Native prompt upsampler OpenAI-style additive presence penalty.

    Subtracted once from every logit at a vocab position already seen in
    each caption's history (binary presence, not frequency).  ``>0``
    discourages reuse, ``<0`` encourages it, ``0`` is identity.
    Unconstrained sign: negative values are valid for legitimate "favor
    repetition" use cases.
    """
    prompt_upsampler_seed: int | None = None
    """Optional integer seed for the native prompt upsampler's sampling RNG.

    When set (and ``prompt_upsampler_temperature > 0`` so the AR loop
    actually samples), a device-local ``torch.Generator`` is seeded once
    inside ``_impl_generate_reasoner_text`` and threaded into every
    ``torch.multinomial`` draw, making the upsampled caption a
    deterministic function of ``seed``, the prompt, and the penalty
    masks.  ``None`` (default) consumes the device's default RNG,
    preserving the pre-seed behavior.  Greedy decoding (temperature 0)
    never reads the generator, so the value has no effect in that case.
    Under multi-rank inference, callers that need cross-rank agreement
    on sampled upsampler tokens must pass the same seed on every rank.
    """


class PromptUpsamplingOverrides(OverridesBase):
    prompt_upsampling: Training[bool | None] = None
    """If True, replace the prompt with a dense JSON prompt."""
    prompt_upsampler_max_tokens: pydantic.PositiveInt | None = None
    """Maximum tokens generated by the prompt upsampler."""
    prompt_upsampler_temperature: pydantic.NonNegativeFloat | None = None
    """Native prompt upsampler sampling temperature."""
    prompt_upsampler_top_p: PromptUpsamplerProbability | None = None
    """Native prompt upsampler nucleus sampling probability."""
    prompt_upsampler_top_k: pydantic.NonNegativeInt | None = None
    """Native prompt upsampler top-k sampling limit."""
    prompt_upsampler_repetition_penalty: pydantic.PositiveFloat | None = None
    """Native prompt upsampler CTRL/HF-style multiplicative repetition penalty (>0)."""
    prompt_upsampler_presence_penalty: float | None = None
    """Native prompt upsampler OpenAI-style additive presence penalty (any sign)."""
    prompt_upsampler_seed: int | None = None
    """Optional integer seed for the native prompt upsampler's sampling RNG."""


    def _build_prompt_upsampling(self, *, model_config: "InferenceModelSettings") -> None:
        if self.prompt_upsampler_max_tokens is None:
            self.prompt_upsampler_max_tokens = 20000
        if self.prompt_upsampler_temperature is None:
            self.prompt_upsampler_temperature = 0.7
        if self.prompt_upsampler_top_p is None:
            self.prompt_upsampler_top_p = 0.8
        if self.prompt_upsampler_top_k is None:
            self.prompt_upsampler_top_k = 20
        if self.prompt_upsampler_repetition_penalty is None:
            self.prompt_upsampler_repetition_penalty = 1.0
        if self.prompt_upsampler_presence_penalty is None:
            self.prompt_upsampler_presence_penalty = 1.5
        if self.prompt_upsampler_seed is None:
            self.prompt_upsampler_seed = 3407



class OmniSampleArgs(
    SampleArgs,
    SamplingArgs,
    SampleDataArgs,
    PromptUpsamplingArgs,
): ...


def check_auto_fps_options(sample: "OmniSampleOverrides | OmniSampleArgs", config: Any) -> None:
    """Validate the Auto camera clock for CLI and API callers, including already-built samples.

    Ported from the public cosmos-framework ``args.py`` (PR #323): ``_auto_camera_fps`` is attached to the runtime
    settings by ``inference.preprocessing.auto_fps`` for identified Auto checkpoints only.
    """
    camera_fps = getattr(config, "_auto_camera_fps", None)
    if camera_fps is None or sample.multiview is None:
        if sample.output_fps is not None:
            raise ValueError("output_fps is only supported for identified Auto camera models with multiview inputs.")
        return
    if sample.fps != camera_fps:
        raise ValueError(
            f"This Auto checkpoint requires model conditioning fps={camera_fps}, got fps={sample.fps}. "
            f"For RGB-only playback at {sample.fps} FPS, omit --fps and use --output-fps {sample.fps} "
            "(JSON: output_fps). Keep the synchronized input frames unchanged."
        )
    if sample.output_fps is not None and sample.output_fps != camera_fps:
        if sample.is_joint_cam_lidar_transfer:
            raise ValueError(
                "Joint RGB/LiDAR retiming is not supported: output_fps must equal fps=30 to preserve "
                "camera/sweep synchronization. Use different output_fps only for RGB-only Auto generation."
            )
        if sample.enable_sound:
            raise ValueError("Auto output_fps retiming supports RGB-only generation without audio.")


class OmniSampleOverrides(
    SampleOverrides,
    SamplingOverrides,
    SampleDataOverrides,
    PromptUpsamplingOverrides,
):
    # Public action request spellings (``inputs/omni/action_*.json``, ``docs/inference.md`` "Action", the
    # ``--image-size`` flag in ``docs/inference_bimanual.md``): the observation window as action steps and the
    # input bucket as an integer. Both are accepted next to the canonical ``num_frames`` / ``resolution``.
    action_chunk_size: pydantic.PositiveInt | None = None
    """Public spelling of the action observation window: ``num_frames - 1`` action steps."""
    image_size: pydantic.PositiveInt | None = None
    """Public spelling of the action input bucket: ``resolution`` as an integer (``480`` == ``"480"``)."""

    @pydantic.model_validator(mode="after")
    def _public_action_field_names(self) -> Self:
        if self.action_chunk_size is not None:
            num_frames = self.action_chunk_size + 1
            if self.num_frames is not None and self.num_frames != num_frames:
                raise ValueError(
                    f"action_chunk_size={self.action_chunk_size} (num_frames={num_frames}) conflicts with "
                    f"num_frames={self.num_frames}"
                )
            self.num_frames = num_frames
        if self.image_size is not None:
            resolution = str(self.image_size)
            if self.resolution is not None and str(self.resolution) != resolution:
                raise ValueError(f"image_size={self.image_size} conflicts with resolution={self.resolution!r}")
            self.resolution = resolution
        return self

    defaults_file: ResolvedFilePath | None = None
    """Path to a JSON file of per-modality default sample fields. Overrides the built-in defaults."""

    _VLM_MODEL_SIZE: ClassVar[dict[str, ModelSize]] = {
        "Qwen/Qwen3-0.6B": "0.6B",
        "Qwen/Qwen3-VL-2B-Instruct": "2B",
        "Qwen/Qwen3-VL-8B-Instruct": "8B",
        # Nano's released Reasoner retains the Qwen3-VL-8B architecture (legacy args.py:2257-2258; the published Sim students name it).
        "nvidia/Cosmos3-Nano-Reasoner": "8B",
        "Qwen/Qwen3-VL-32B-Instruct": "32B",
        "Qwen/Qwen3-VL-30B-A3B-Instruct": "30B-A3B",
        "Qwen/Qwen3-VL-235B-A22B-Instruct": "235B-A22B",
        "nvidia/Cosmos3-Edge": "2B",
    }

    _RESOLUTION_SHIFT_DEFAULTS: ClassVar[dict[(ModelSize, Resolution), float]] = {
        ("2B", "256"): 3.0,
        ("2B", "480"): 5.0,
        ("2B", "720"): 10.0,
        ("8B", "256"): 3.0,
        ("8B", "480"): 5.0,
        ("8B", "720"): 10.0,
        ("8B", "768"): 10.0,
        ("32B", "256"): 5.0,
        ("32B", "480"): 5.0,
        ("32B", "720"): 5.0,
        ("32B", "768"): 5.0,
    }

    def _validate_video_editing_options(self) -> None:
        unsupported: list[str] = []
        if self.enable_sound:
            unsupported.append("enable_sound")
        if self.action_path is not None:
            unsupported.append("action_path")
        if self.raw_action_dim is not None:
            unsupported.append("raw_action_dim")
        if self.domain_name:
            unsupported.append("domain_name")
        if self.view_point:
            unsupported.append("view_point")
        if self.prompt_upsampling:
            unsupported.append("prompt_upsampling")
        if self.transfer_hints:
            unsupported.append("transfer hints")
        if self.autoregressive:
            unsupported.append("autoregressive")
        if self.action_condition:
            unsupported.append("action_condition")
        if self.camera_trajectory:
            unsupported.append("camera_trajectory")
        if unsupported:
            raise ValueError(f"Video editing does not support: {', '.join(unsupported)}")

    def _unsupported_high_resolution_features(self, *, model_config: "InferenceModelSettings") -> list[str]:
        """Return initial-scope features that cannot compose with HR/SR generation."""
        unsupported: list[str] = []
        if self.editing_instruction is not None:
            unsupported.append("instruction editing")
        if getattr(self, "multiview", None) is not None:
            unsupported.append("multiview")
        if getattr(self, "transfer_hints", {}):
            unsupported.append("transfer")
        if self.enable_sound:
            unsupported.append("sound")
        if self.action_path is not None or self.raw_action_dim is not None:
            unsupported.append("action")
        if getattr(self, "action_condition", False):
            unsupported.append("action conditioning")
        if getattr(self, "camera_trajectory", None) is not None:
            unsupported.append("camera trajectory")
        if getattr(self, "autoregressive", False) or getattr(model_config, "video_temporal_causal", False):
            unsupported.append("causal autoregressive generation")
        if self.tensors_file is not None or self.pickle_file is not None:
            unsupported.append("preloaded batch files")
        if self.prompt_upsampling:
            unsupported.append("prompt upsampling")
        return unsupported

    def _validate_high_resolution_conditioning(
        self,
        *,
        sample_meta: SampleMeta,
        request_name: str,
        is_output_request: bool = False,
    ) -> None:
        """Validate the source-media fields shared by HR/SR request paths."""
        output_suffix = " output" if is_output_request else ""
        if sample_meta.model_mode == ModelMode.IMAGE2VIDEO:
            if sample_meta.condition_vision_mode != ConditionVisionMode.IMAGE:
                raise ValueError(f"{request_name} image2video{output_suffix} requires one source image in vision_path.")
            if self.condition_frame_indexes_vision != [0]:
                raise ValueError(
                    f"{request_name} image2video{output_suffix} requires conditioning on latent frame 0 only."
                )
        elif sample_meta.condition_vision_mode is not None:
            raise ValueError(
                f"{request_name} {sample_meta.model_mode.value}{output_suffix} does not accept vision_path."
            )
        elif self.condition_frame_indexes_vision:
            raise ValueError(
                f"{request_name} {sample_meta.model_mode.value}{output_suffix} does not accept conditioning frame "
                "indexes."
            )

    def _bind_required_sampling_shift(
        self,
        *,
        required_shift: float,
        user_shift_configured: bool,
        shift_source: str,
    ) -> None:
        """Bind one required shift while preserving explicit-override validation."""
        if user_shift_configured:
            assert self.shift is not None
            if not math.isclose(self.shift, required_shift, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"Requested shift {self.shift} does not match {shift_source} {required_shift}.")
        self.shift = required_shift


    def _validate_lr_to_high_resolution_request(
        self,
        *,
        model_config: "InferenceModelSettings",
        sample_meta: SampleMeta,
        user_shift_configured: bool,
    ) -> None:
        """Validate an LR-to-HR request before loading either LR or HR media."""
        if sample_meta.model_mode not in _LR_TO_HIGH_RESOLUTION_MODES:
            raise ValueError(
                f"LR-to-HR generation supports {sorted(mode.value for mode in _LR_TO_HIGH_RESOLUTION_MODES)}, "
                f"not {sample_meta.model_mode.value!r}."
            )

        unsupported = self._unsupported_high_resolution_features(model_config=model_config)
        if unsupported:
            raise ValueError(f"LR-to-HR generation does not support: {', '.join(unsupported)}.")

        if self.lr_vision_path is None:
            raise ValueError(f"{sample_meta.model_mode.value} SR requires lr_vision_path.")

        self._validate_high_resolution_conditioning(sample_meta=sample_meta, request_name="LR-to-HR")

        if self.lr_vision_path is not None:
            lr_extension = Path(self.lr_vision_path).suffix.lower()
            expected_extensions = IMAGE_EXTENSIONS if sample_meta.vision_mode == VisionMode.IMAGE else VIDEO_EXTENSIONS
            if lr_extension not in expected_extensions:
                raise ValueError(
                    f"LR source for {sample_meta.model_mode.value} must be {sample_meta.vision_mode.value} media."
                )

        self._bind_required_sampling_shift(
            required_shift=model_config.rectified_flow_inference_config.shift,
            user_shift_configured=user_shift_configured,
            shift_source="model inference shift",
        )

    def load_custom_defaults(self) -> dict[str, Any]:
        if self.defaults_file is None:
            return {}
        defaults = json.loads(self.defaults_file.read_text())
        if not isinstance(defaults, dict):
            raise ValueError(f"Expected a JSON object in defaults file {self.defaults_file}")
        return defaults

    def requests_radar(self) -> bool:
        """Identify radar intent before model or media loading, including request defaults."""
        if self.radar is not None:
            return True
        try:
            return self.load_custom_defaults().get("radar") is not None
        except ValueError:
            # Request admission reports invalid defaults or skips the sample.
            return False

    @override
    def build_sample(self, *, model_config: Any) -> OmniSampleArgs:
        if self.caption is not None or (self.multiview is not None and self.multiview.load_caption_from_data):
            # Caption files resolve prompt/frame choices; keep defaults from becoming explicit inputs on a reusable request.
            return self.model_copy(deep=True)._build_sample_mutating(model_config=model_config)
        if self.resolution_adapter_policy is not None:
            # Adapter planning binds checkpoint-native resolutions, aspect ratio,
            # output size, and sampling defaults. Build on an isolated copy so a
            # reusable request retains only its caller-supplied values.
            return self.model_copy(deep=True)._build_sample_mutating(model_config=model_config)
        return self._build_sample_mutating(model_config=model_config)

    def _build_sample_mutating(self, *, model_config: Any) -> OmniSampleArgs:
        model_config = cast("InferenceModelSettings", model_config)
        # Overrides are mutable and may be rebuilt after a failed request. Never
        # carry a previously selected adapter route into the next build.
        self._resolution_adapter_plan = None
        requested_condition_frame_indexes_vision = self.condition_frame_indexes_vision
        self._validate_lidar_transfer()
        self._validate_radar_transfer()
        sample_meta = self.sample_meta
        video_editing = sample_meta.model_mode == ModelMode.VIDEO2VIDEO and self.editing_instruction is not None
        if self.multiview is not None:
            video_editing = sample_meta.model_mode == ModelMode.VIDEO2VIDEO and self.multiview.has_editing_instructions

        if self.edited_first_frame_path is not None and not video_editing:
            raise ValueError("edited_first_frame_path requires video2video with editing_instruction.")

        # Apply per-modality defaults from JSON config files. User-provided values
        # take precedence. Video editing has its own sampling recipe but retains
        # video2video as its input/output media mode.
        if self.defaults_file is not None:
            defaults = self.load_custom_defaults()
            # A defaults file is validated outside any chdir, so resolve its relative caption file here.
            neg_file = defaults.get("negative_prompt_file")
            if isinstance(neg_file, str) and not Path(neg_file).expanduser().is_absolute():
                beside = self.defaults_file.parent / neg_file
                if beside.is_file():
                    defaults["negative_prompt_file"] = str(beside.absolute())
        else:
            defaults_key = "video_editing" if video_editing else sample_meta.model_mode.value
            # Robot multiview forward dynamics keeps the action inference
            # contract (including its empty negative prompt).  The generic
            # multiview defaults are the AV recipe and carry an unrelated
            # structured negative prompt.
            if self.multiview is not None and not sample_meta.model_mode.is_action:
                defaults_key = "multiview"
            defaults = _load_modality_defaults(defaults_key)
        overrides = self.model_dump(exclude_none=True)
        if (
            self.defaults_file is None
            and "negative_prompt_file" in overrides
            and "negative_prompt" not in overrides
            and defaults.get("negative_prompt") is not None
        ):
            # The built-in presets carry their caption file already loaded as ``negative_prompt``. Left in,
            # it would stop ``_build_transfer_data`` from reading the sample's own ``negative_prompt_file``,
            # so the sample's file would be dropped without a warning. Copy: the presets are cached.
            defaults = {k: v for k, v in defaults.items() if k != "negative_prompt"}
        user_shift_configured = "shift" in overrides
        shift_configured = user_shift_configured or defaults.get("shift") is not None
        merged_data = _deep_merge(defaults, overrides)
        # Published Edge video requests default to five seconds at 24 FPS.
        # Keep explicit frame counts and the action and reasoner request contracts.
        if (
            self.defaults_file is None
            and "num_frames" not in overrides
            and sample_meta.vision_mode == VisionMode.VIDEO
            and not sample_meta.model_mode.is_action
            and not sample_meta.model_mode.is_reasoner
        ):
            vlm = model_config.vlm_config
            instance = getattr(vlm, "model_instance", None)
            target = instance.get("_target_", "") if hasattr(instance, "get") else getattr(instance, "_target_", "")
            if vlm.model_name == "nvidia/Cosmos3-Edge" or "Nemotron3DenseVLTextForCausalLM" in str(target):
                merged_data["num_frames"] = 121

        # The built-in video2video recipe has a scalar shift of 10. The new
        # directly resized Stage 1 teacher uses the resolution defaults below
        # (5 at 480, 10 at 720); explicit sample/custom-defaults choices still win.
        if (
            merged_data.get("transfer_resize_mode") == "direct_resize"
            and getattr(model_config, "causal_training_strategy", None) == "teacher_forcing"
            and self.defaults_file is None
            and "shift" not in overrides
        ):
            shift_configured = False
        # The built-in video defaults select 16:9 for generation. Direct Transfer
        # instead derives the least-distorted bucket from decoded source pixels;
        # only an explicit sample/defaults-file aspect choice should override it.
        if (
            merged_data.get("transfer_resize_mode") == "direct_resize"
            and "aspect_ratio" not in overrides
            and (self.defaults_file is None or defaults.get("aspect_ratio") is None)
        ):
            merged_data["aspect_ratio"] = None
        merged_data = {k: v for k, v in merged_data.items() if k in type(self).model_fields}
        merged = type(self).model_validate(merged_data)
        # Defaults can encode booleans as strings or integers. Check the validated value.
        if merged.joint_generation is False and merged.radar is not None and is_causal_multiview_config(model_config):
            raise ValueError("joint_generation=False conflicts with radar controls on causal checkpoints.")

        self.__dict__.update(merged.__dict__)
        self.model_mode = sample_meta.model_mode
        if self.resolution_adapter_output_size is not None and self.resolution_adapter_policy is None:
            raise ValueError("resolution_adapter_output_size requires an explicit resolution_adapter_policy.")
        if self.resolution_adapter_policy is not None and (sample_meta.model_mode.is_reasoner or video_editing):
            raise ValueError("Resolution adaptation does not support reasoner or instruction video editing requests.")
        from cosmos_framework.inference.preprocessing.multiview_ar_requests import (
            check_causal_multiview_options,
            check_causal_radar_shift,
            runs_caption_chunk_loop,
        )

        # Hint recipes (e.g. LiDAR 96@10) must land before vision rounding.
        self._apply_transfer_sampling_defaults(user_fields=frozenset(overrides))
        if self.multiview is not None and is_causal_multiview_config(model_config):
            # Match the model's sensor clock and distilled sampling settings.
            # Explicit CLI/JSON/custom-defaults choices still take precedence.
            configured = overrides.keys() | (defaults.keys() if self.defaults_file is not None else set())
            if "fps" not in configured:
                expert = getattr(model_config, "diffusion_expert_config", None)
                self.fps = int(getattr(expert, "base_fps", 30))
            if "guidance" not in configured and model_config.fixed_step_sampler_config is not None:
                self.guidance = 1.0
        # Auto's released camera clock is fixed, but the shared interface remains variable-FPS for other models.
        # Only an omitted FPS is defaulted; sample/CLI/custom-defaults values must pass validation rather than
        # being silently replaced. ``output_fps`` is the saved-video clock the multiview writers read.
        auto_fps = getattr(model_config, "_auto_camera_fps", None)
        if auto_fps is not None and self.multiview is not None:
            configured = overrides.keys() | (defaults.keys() if self.defaults_file is not None else set())
            if "fps" not in configured or self.fps is None:
                self.fps = auto_fps
            if self.output_fps is None:
                self.output_fps = self.multiview.output_fps if self.multiview.output_fps is not None else self.fps
            if self.multiview.output_fps is None:
                self.multiview.output_fps = self.output_fps
            elif self.multiview.output_fps != self.output_fps:
                raise ValueError("output_fps and multiview.output_fps disagree; set only one of them.")
        check_auto_fps_options(self, model_config)

        # Resolve an explicit caption-file window before built-in defaults erase the request's intent.
        caption_window_from_num_frames = (
            self.multiview is not None
            and self.multiview.load_caption_from_data
            and self.num_video_frames_per_chunk is None
            and overrides.get("num_frames") is not None
        )
        if caption_window_from_num_frames and not self.multiview.use_first_chunk_only:
            raise ValueError(
                "Explicit num_frames is ambiguous with multiview.use_first_chunk_only=False; "
                "set num_video_frames_per_chunk for a multi-chunk rollout."
            )

        # The length asked for (sample, defaults file or built-in defaults), before the vision build's tokenizer-grid rounding.
        requested_num_frames = self.num_frames
        self._build_sample()
        self._build_sampling(model_config=model_config, sample_meta=sample_meta)
        self._build_editing()
        self._build_text_data(model_config=model_config, sample_meta=sample_meta)
        if video_editing:
            if self.multiview is not None and self.resolution is None:
                self.resolution = RESOLUTION_ADAPTER.validate_python(model_config.resolution)
            self._build_video_editing_vision_data()
            high_resolution_capability = None
        else:
            high_resolution_capability = self._build_vision_data(
                model_config=model_config,
                sample_meta=sample_meta,
            )
        if caption_window_from_num_frames:
            # Use num_frames after vision building has aligned it to the tokenizer grid.
            self.num_video_frames_per_chunk = self.num_frames

        # Resolve AR defaults before multiview validation so causal checkpoints
        # are accepted only for supported multiview AR combinations.
        self._build_interactive_data(
            model_config=model_config,
            autoregressive_configured="autoregressive" in overrides
            or video_editing
            or sample_meta.model_mode == ModelMode.POLICY,
        )
        self._build_multiview_data(
            sample_meta=sample_meta,
            requested_condition_frame_indexes_vision=requested_condition_frame_indexes_vision,
            model_config=model_config,
            requested_num_frames=requested_num_frames,
        )
        if self.joint_generation and not self.is_joint_sensor_transfer:
            raise ValueError("Joint generation requires multiview WSM and LiDAR or radar controls.")
        check_causal_multiview_options(self, model_config)

        if high_resolution_capability is not None:
            self._validate_lr_to_high_resolution_request(
                model_config=model_config,
                sample_meta=sample_meta,
                user_shift_configured=user_shift_configured,
            )
        elif self.lr_vision_path is not None or self.lr_resolution is not None:
            raise ValueError("LR-to-HR input fields require an exact LR-to-HR checkpoint capability.")

        self._build_prompt_upsampling(model_config=model_config)
        self._build_sound_data(model_config=model_config, sample_meta=sample_meta)

        self._build_action_data(model_config=model_config, sample_meta=sample_meta)
        if self.kv_cache_frustum_path is not None and (
            not self.autoregressive or sample_meta.model_mode not in (ModelMode.IMAGE2VIDEO, ModelMode.FORWARD_DYNAMICS)
        ):
            raise ValueError("kv_cache_frustum_path requires autoregressive image2video or forward_dynamics")

        self._build_reasoner_data(model_config=model_config, sample_meta=sample_meta)

        self._build_transfer_data(model_config=model_config, sample_meta=sample_meta, user_fields=frozenset(overrides))
        self._apply_sf_dmd_transfer_inference_contract(
            model_config=model_config,
            user_fields=frozenset(overrides),
        )

        if video_editing:
            self._validate_video_editing_options()

        if high_resolution_capability is None and not shift_configured and not sample_meta.model_mode.is_reasoner:
            model_size = self._VLM_MODEL_SIZE[model_config.vlm_config.model_name]
            key = (model_size, self.resolution)
            if key in self._RESOLUTION_SHIFT_DEFAULTS:
                self.shift = self._RESOLUTION_SHIFT_DEFAULTS[key]
        check_causal_radar_shift(self, model_config)

        # Engage the in-model (V4.2-template) native upsampler exactly
        # when the user opted into upsampling AND the dense
        # (endpoint-backed) path did not successfully apply it.
        # ``prompt_upsampling_applied`` is:
        #   * ``True``  — dense path applied, native should skip.
        #   * ``False`` — dense path declined (no endpoint configured),
        #                  native should take over.
        #   * ``None``  — dense path never ran.  Two cases produce this:
        #       (a) release builds, where the dense dispatcher and the
        #           ``prompt_upsampling_applied`` field itself are both
        #           stripped, so the attribute does not exist on the
        #           instance — ``getattr(..., None)`` papers over the
        #           AttributeError;
        #       (b) ``prompt_upsampling`` was not requested, in which
        #           case the leading ``is True`` short-circuits anyway.
        # Both ``False`` and ``None`` should engage native upsampling
        # when the user opted in, so the gate is ``not applied`` rather
        # than ``applied is False`` (which would miss case (a)).
        prompt_upsampling_applied = getattr(self, "prompt_upsampling_applied", None)
        native_prompt_upsampling = self.prompt_upsampling is True and not prompt_upsampling_applied
        return self._build(
            OmniSampleArgs,
            native_prompt_upsampling=native_prompt_upsampling,
            resolution_adapter_plan=self._resolution_adapter_plan,
            vision_tokenizer_resolution=(
                high_resolution_capability.tokenizer_resolution if high_resolution_capability is not None else None
            ),
        )



_MODEL_MEMORY_FACTOR: int = int(1e9) * 2 * 2  # 1B params/tower * 2 bytes/param (bfloat16) * 2 towers
MODEL_MEMORY_BYTES_BY_SIZE: dict[ModelSize, int] = {
    "0.6B": round(0.6 * _MODEL_MEMORY_FACTOR),
    "2B": 2 * _MODEL_MEMORY_FACTOR,
    "8B": 8 * _MODEL_MEMORY_FACTOR,
    "30B-A3B": 30 * _MODEL_MEMORY_FACTOR,
    "32B": 32 * _MODEL_MEMORY_FACTOR,
    "235B-A22B": 235 * _MODEL_MEMORY_FACTOR,
}

_CHECKPOINTS: dict[str, CheckpointConfig] = {
    "Cosmos3-Nano": CheckpointConfig(
        model_memory_bytes=MODEL_MEMORY_BYTES_BY_SIZE["8B"],
        config_file=str(CONFIG_DIR / "model/Cosmos3-Nano.yaml"),
        s3_uri="s3://bucket/cosmos3_vfm/cosmos3_ga_midtraining/cosmos3_ga_16bm8b_v2_midtrain/checkpoints/iter_000006000/",
        hf=CheckpointDirHf(
            # The public release resolves the catalog name to the published repository, as the public catalog does.
            repository="nvidia/Cosmos3-Nano",
            revision="main",
        ),
    ),
    "Cosmos3-Super": CheckpointConfig(
        model_memory_bytes=MODEL_MEMORY_BYTES_BY_SIZE["32B"],
        config_file=str(CONFIG_DIR / "model/Cosmos3-Super.yaml"),
        s3_uri="s3://bucket/cosmos3_vfm/cosmos3_ga_midtraining/cosmos3_ga_64bm32b_v3_midtrain/checkpoints/iter_000001800/",
        hf=CheckpointDirHf(
            # The public release resolves the catalog name to the published repository, as the public catalog does.
            repository="nvidia/Cosmos3-Super",
            revision="main",
        ),
    ),
    "Cosmos3-Edge": CheckpointConfig(
        model_memory_bytes=MODEL_MEMORY_BYTES_BY_SIZE["2B"],
        config_file=str(CONFIG_DIR / "model/Cosmos3-Edge.yaml"),
        s3_uri="s3://bucket/cosmos3_vfm/cosmos3_ga_midtraining/cosmos3_ga_4bm2b_v1_midtrain_0630a/checkpoints/iter_000028000/",
        hf=CheckpointDirHf(
            repository="nvidia/Cosmos3-Edge",
            revision="main",
        ),
    ),
}
DEFAULT_CHECKPOINT_NAME = "Cosmos3-Nano"
DEFAULT_CHECKPOINT = _CHECKPOINTS[DEFAULT_CHECKPOINT_NAME]

# Conservative automatic latency selection; explicit CP sizes are validated against the model.
DEFAULT_AUTO_CP_SIZE = 32


def _latency_cp_size(world_size: int, cfgp_size: int) -> int:
    return max(1, min(DEFAULT_AUTO_CP_SIZE, world_size // cfgp_size))


def _native_radar_cfgp_size(
    setup: "OmniSetupArgs | OmniSetupOverrides",
    cfgp_size: int,
    *,
    use_torch_compile: bool,
    experiment_module: str | None,
) -> int:
    from cosmos_framework.inference.preprocessing.multiview_ar_requests import causal_radar_cfgp_size
    from cosmos_framework.runtime.assembly import load_config

    config = load_config(
        setup.config_file, setup.experiment, overrides=setup.experiment_overrides, experiment_module=experiment_module
    )
    return causal_radar_cfgp_size(config.model.config, cfgp_size, use_torch_compile=use_torch_compile)


_OmniSetupT = TypeVar("_OmniSetupT", bound="OmniSetupArgs | OmniSetupOverrides")


def _validate_condition_stream_encode(setup: _OmniSetupT) -> _OmniSetupT:
    """Apply the same streaming contract before and after parallelism resolution.

    Overrides may still use zero to request automatic parallelism selection.
    Resolved setup arguments must have concrete degree-one values. Register
    this validator on both models so automatic selection cannot bypass the
    runtime restriction and release support is checked consistently.
    """
    if not setup.condition_stream_encode:
        return setup
    if not (TRAINING and _TRANSFER_AVAILABLE):
        raise ValueError("condition_stream_encode requires internal Transfer support (COSMOS_TRAINING=1)")
    allowed_sizes = (0, 1) if isinstance(setup, SetupOverrides) else (1,)
    if any(size not in allowed_sizes for size in (setup.dp_shard_size, setup.cp_size, setup.cfgp_size)):
        raise ValueError("condition_stream_encode requires dp_shard_size=1, cp_size=1, and cfgp_size=1")
    return setup


def _validate_fsdp_cpu_offload(setup: _OmniSetupT) -> _OmniSetupT:
    """Reject CUDA-graph modes that cannot replay FSDP CPU transfers."""
    if not setup.fsdp_cpu_offload:
        return setup
    if setup.use_cuda_graphs or setup.ar_post_saturation_mode == "cuda-graph":
        raise ValueError("fsdp_cpu_offload is incompatible with CUDA graphs")
    if setup.quantization_method is not None:
        raise ValueError("fsdp_cpu_offload currently supports unquantized BF16 weights only")
    return setup


def _validate_lora_overlay(setup: _OmniSetupT) -> _OmniSetupT:
    """Mirror mot_checkpoint LoRA mutual-exclusion rules at setup validation time."""
    lora_overlay = setup.build_lora_overlay_config()
    if lora_overlay is None:
        return setup
    if setup.quantization_method is not None:
        raise ValueError("quantization_method is not supported with unmerged LoRA DCP overlay")
    if setup.fsdp_cpu_offload:
        raise ValueError("fsdp_cpu_offload is not supported with LoRA DCP overlay")
    if setup.checkpoint_cache_dir is not None:
        raise ValueError("checkpoint_cache_dir is not supported with LoRA DCP overlay")
    if setup.cp_size > 1 and setup.attention_io_layout == "replicated":
        raise ValueError(
            "LoRA DCP overlay is not supported with attention_io_layout='replicated' under context parallelism "
            "(cp_size > 1) because head-sharded output projection bypasses LoraInjectedLinear.forward(); "
            "use attention_io_layout='sequence_sharded' or cp_size=1."
        )
    return setup


class OmniSetupArgs(SetupArgs):
    variant: Suppress[Literal["omni"]] = "omni"
    """Discriminator."""

    # pyrefly: ignore[bad-override]
    sample_overrides: OmniSampleOverrides

    sampler: Literal["unipc", "edm"]

    _auto_cfgp: bool = pydantic.PrivateAttr(default=False)
    _auto_cp: bool = pydantic.PrivateAttr(default=False)

    condition_stream_encode: bool = pydantic.Field(
        default=False, json_schema_extra=None if TRAINING and _TRANSFER_AVAILABLE else {"const": False}
    )

    kv_cache_inference_size: pydantic.NonNegativeInt | None = None
    """Causal history window in latent frames; 0 selects full history, None preserves the checkpoint."""
    attention_sink_size: pydantic.NonNegativeInt | None = None
    """Number of initial latent frames retained by the causal cache; None preserves the checkpoint."""

    fsdp_cpu_offload: bool = False
    """Inference-only. Keep FSDP2 decoder-layer shards on CPU between layer executions.

    Requires a checkpoint that initializes every model parameter; partial checkpoint loading is unsupported.
    """

    enable_cpu_offload: bool = False
    """Keep one decoder pathway on GPU at a time (single GPU, CUDA graphs disabled)."""
    enable_layerwise_offload: bool = False
    """Stream decoder layers through two GPU slots (single GPU, CUDA graphs disabled)."""
    prefill_text_kv: bool = False
    """Prepare text K/V once before denoising. Both offload modes enable this implicitly."""

    fsdp_separate_reasoner_mlp: bool = False
    """Inference-only. Shard each decoder block's reasoner MLP as its own FSDP unit.

    A generator-only denoising step then skips the all-gather of the reasoner MLP weights.
    Incompatible with fsdp_cpu_offload.
    """

    moe_backend: MoEBackendChoice | None = None
    """Inference-only. Routed-expert backend for published (Diffusers) and training (DCP) checkpoints.

    Unset keeps the model config's backend (native PyTorch by default). ``native`` forces native PyTorch;
    ``flash_infer_hopper_mega_moe`` opts in to the Hopper kernel and fails instead of falling back.
    """

    @override
    @classmethod
    def get_sample_overrides_cls(cls) -> type[SampleOverrides]:
        return OmniSampleOverrides

    @override
    @classmethod
    def get_sample_args_cls(cls) -> type[SampleArgs]:
        return OmniSampleArgs

    @override
    @classmethod
    def get_inference_cls(cls) -> type["OmniInference"]:
        from cosmos_framework.inference.pipelines.omni import OmniInference

        return OmniInference

    @pydantic.model_validator(mode="after")
    def _validate_parallelism(self) -> Self:
        world_size = int(os.environ.get("WORLD_SIZE", "0"))

        if world_size:
            if self.dp_shard_size * self.dp_replicate_size > world_size:
                raise ValueError(
                    f"dp_shard_size({self.dp_shard_size}) * dp_replicate_size({self.dp_replicate_size}) must be <= WORLD_SIZE({world_size})"
                )
            if world_size % (self.dp_shard_size * self.dp_replicate_size) != 0:
                raise ValueError(
                    f"dp_shard_size({self.dp_shard_size}) * dp_replicate_size({self.dp_replicate_size}) must divide WORLD_SIZE({world_size})"
                )

        return self

    _validate_condition_stream_encode = pydantic.model_validator(mode="after")(_validate_condition_stream_encode)
    _validate_fsdp_cpu_offload = pydantic.model_validator(mode="after")(_validate_fsdp_cpu_offload)
    _validate_lora_overlay = pydantic.model_validator(mode="after")(_validate_lora_overlay)

    def resolve_native_radar_mesh(
        self, *, radar_requested: bool, world_size: int, experiment_module: str | None
    ) -> Self:
        """Reserve serial CFG on a causal radar checkpoint for future resident requests."""
        auto_cfgp = self._auto_cfgp and self.cfgp_size > 1
        if not self.experiment or not (
            auto_cfgp or (radar_requested and (self.cfgp_size > 1 or self.use_torch_compile))
        ):
            return self
        cfgp_size = _native_radar_cfgp_size(
            self,
            0 if auto_cfgp else self.cfgp_size,
            use_torch_compile=radar_requested and self.use_torch_compile,
            experiment_module=experiment_module,
        )
        if cfgp_size == 0 or cfgp_size == self.cfgp_size:
            return self
        cp_size = _latency_cp_size(world_size, cfgp_size) if self._auto_cp else self.cp_size
        resolved = type(self).model_validate({**dict(self), "cp_size": cp_size, "cfgp_size": cfgp_size})
        resolved._auto_cfgp, resolved._auto_cp = self._auto_cfgp, self._auto_cp
        return resolved


class OmniSetupOverrides(SetupOverrides):
    variant: Suppress[Literal["omni"]] = "omni"
    """Discriminator."""

    CHECKPOINTS: ClassVar[dict[str, CheckpointConfig]] = _CHECKPOINTS
    _SF_DMD_TRANSFER_EXPERIMENT_PREFIX: ClassVar[str] = "causal_8b_sf_dmd_transfer_"
    _INTERACTIVE_CONFIG_FILE: ClassVar[str] = (
        "cosmos_framework/configs/base/experiment/interactive/config.py"
    )
    _BASE_CONFIG_FILE: ClassVar[str] = "projects/cosmos3/cosmos3/configs/base/config.py"

    sample_overrides: OmniSampleOverrides = OmniSampleOverrides()

    model_size: Training[ModelSize | None] = None

    teacher_forcing_kv_implementation: Training[TeacherForcingKVImplementation | None] = None
    """Teacher-forcing KV implementation override for interactive DCP inference."""

    teacher_forcing_control_visibility: Training[TeacherForcingControlVisibility | None] = None
    """Control-stream visibility in the shared teacher-forcing replay policy."""

    teacher_forcing_controls_read_strict_past_clean_rgb: Training[bool | None] = None
    """Allow control queries to read strictly-past clean RGB replay."""

    teacher_forcing_clean_pass_causality: Training[TeacherForcingCleanPassCausality | None] = None
    """Temporal unit used by target self-attention in the clean replay pass."""

    teacher_forcing_multiview_attention_scope: Training[TeacherForcingMultiviewAttentionScope | None] = None
    """View/time footprint shared by multiview teacher-forcing replay edges."""

    teacher_forcing_decomposed_temporal_window_seconds: Training[pydantic.NonNegativeFloat | None] = None
    """Capture-time window used by decomposed multiview teacher-forcing replay."""

    sampler: Literal["unipc", "edm"] = "unipc"

    condition_stream_encode: bool = pydantic.Field(
        default=False, json_schema_extra=None if TRAINING and _TRANSFER_AVAILABLE else {"const": False}
    )
    """Stream internal Transfer condition frames through the causal VAE one generation chunk at a time.

    Requires internal Transfer support (COSMOS_TRAINING=1). False preserves the legacy
    full-condition encode. Streaming batches use the standard max_num_seqs and max_model_len limits.
    """

    kv_cache_inference_size: pydantic.NonNegativeInt | None = None
    """Causal history window in latent frames; 0 selects full history, None preserves the checkpoint."""
    attention_sink_size: pydantic.NonNegativeInt | None = None
    """Number of initial latent frames retained by the causal cache; None preserves the checkpoint."""

    fsdp_cpu_offload: bool = False
    """Inference-only. Keep each FSDP2 decoder-layer shard on CPU until that layer executes.

    Requires a checkpoint that initializes every model parameter; partial checkpoint loading is unsupported.
    """

    enable_cpu_offload: bool = False
    """Keep one decoder pathway on GPU at a time (single GPU, CUDA graphs disabled)."""
    enable_layerwise_offload: bool = False
    """Stream decoder layers through two GPU slots (single GPU, CUDA graphs disabled)."""
    prefill_text_kv: bool = False
    """Prepare text K/V once before denoising. Both offload modes enable this implicitly."""

    fsdp_separate_reasoner_mlp: bool = False
    """Inference-only. Shard each decoder block's reasoner MLP as its own FSDP unit.

    A generator-only denoising step then skips the all-gather of the reasoner MLP weights.
    Incompatible with fsdp_cpu_offload.
    """

    moe_backend: MoEBackendChoice | None = None
    """Inference-only. Routed-expert backend for published (Diffusers) and training (DCP) checkpoints.

    Unset keeps the model config's backend (native PyTorch by default). ``native`` forces native PyTorch;
    ``flash_infer_hopper_mega_moe`` opts in to the Hopper kernel and fails instead of falling back.
    """

    # Override defaults
    dp_replicate_size: pydantic.NonNegativeInt = 0
    dp_shard_size: pydantic.NonNegativeInt = 0
    cp_size: pydantic.NonNegativeInt = 0
    cfgp_size: CfgpSize | Literal[0] = 0


    use_cuda_graphs: bool = False

    compiled_region: Literal["all", "language"] = "all"
    # Unsupported
    tp_size: Suppress[pydantic.NonNegativeInt] = 1

    _validate_condition_stream_encode = pydantic.model_validator(mode="after")(_validate_condition_stream_encode)
    _validate_fsdp_cpu_offload = pydantic.model_validator(mode="after")(_validate_fsdp_cpu_offload)
    _validate_lora_overlay = pydantic.model_validator(mode="after")(_validate_lora_overlay)

    def _apply_sf_dmd_transfer_setup_contract(self) -> None:
        """Pin the SF-DMD Transfer runtime described by the exported student config.

        This checkpoint has two sane runtimes: the static-shape CUDA-graph AR path
        (``torch.compile`` + CUDA graphs, the default) and plain eager attention.
        ``use_torch_compile`` selects between them: with its default ``True`` the
        CUDA graphs are switched on as well (compile without graphs retraces every
        frame here), ``--no-use-torch-compile`` gives the eager runtime.  Asking for
        CUDA graphs while disabling compile is a contradiction and raises.  The
        compiled region is pinned to the decoder blocks (``"language"``): compiling
        the VFM heads as well measured no gain on this checkpoint while lengthening the
        warm-up and changing the numerics floor.  The diffusion cache and CP/CFGP
        parallelism are always disabled.  Native (DCP) Transfer experiments additionally
        select the interactive config unless a config file was given explicitly.
        """
        is_native_transfer = self.experiment.startswith(self._SF_DMD_TRANSFER_EXPERIMENT_PREFIX)
        if not is_native_transfer and not self._is_sf_dmd_transfer_hf_checkpoint():
            return
        if (
            is_native_transfer
            and self.checkpoint_type == CheckpointType.DCP
            and self.config_file in (self._BASE_CONFIG_FILE, "cosmos_framework/configs/base/config.py")
        ):
            self.config_file = self._INTERACTIVE_CONFIG_FILE
        if self.use_cuda_graphs and not self.use_torch_compile:
            raise ValueError(
                "SF-DMD Transfer CUDA graphs require torch.compile; pass --use-torch-compile together with "
                "--use-cuda-graphs (or --no-use-torch-compile for the eager runtime)."
            )
        use_torch_compile = bool(self.use_torch_compile)
        use_cuda_graphs = use_torch_compile
        runtime_requirements: tuple[tuple[str, bool | int | str, bool | int | str], ...] = (
            ("use_cuda_graphs", self.use_cuda_graphs, use_cuda_graphs),
            ("compiled_region", self.compiled_region, "language"),
            ("diffusion_cache", self.diffusion_cache, False),
            ("cp_size", self.cp_size, 1),
            ("cfgp_size", self.cfgp_size, 1),
        )
        transitions = [
            f"{field}={current!r}->{required!r}"
            for field, current, required in runtime_requirements
            if current != required
        ]
        if transitions:
            log.warning("Applying the SF-DMD Transfer runtime contract; overriding " + ", ".join(transitions) + ".")
        self.use_torch_compile = use_torch_compile
        self.use_cuda_graphs = use_cuda_graphs
        self.compiled_region = "language"
        self.diffusion_cache = False
        self.cp_size = 1
        self.cfgp_size = 1

    def _is_sf_dmd_transfer_hf_checkpoint(self) -> bool:
        """Recognize the student inference contract without a private experiment name."""
        if self.checkpoint_type != CheckpointType.HF:
            return False
        if self.config_file_type != ConfigFileType.MODULE:
            model_dict = deserialize_config_dict(Path(self.config_file))
        else:
            if self.checkpoint_hf is None:
                checkpoint_dir = Path(self.checkpoint_path)
            else:
                metadata = self.checkpoint_hf.model_copy(update={"include": ("config.json",), "exclude": ()})
                checkpoint_dir = Path(metadata.download())
            model_dict = json.loads((checkpoint_dir / "config.json").read_text())
        config = model_dict.get("model", {}).get("config", {})
        replay_policy = config.get("teacher_forcing_replay_policy")
        if not isinstance(replay_policy, dict):
            return False
        return (
            config.get("fixed_step_sampler_config") is not None
            and config.get("video_temporal_causal") is True
            and config.get("teacher_forcing_frames_per_chunk") == 1
            and replay_policy.get("control_visibility") == "causal"
            and replay_policy.get("controls_read_strict_past_clean_rgb") is True
            and replay_policy.get("clean_pass_causality") == "frame"
        )

    def _build_model_parallelism(self, world_size: int, device_memory_bytes: int):
        if not self.dp_shard_size:
            if self.model_memory_bytes:
                self.dp_shard_size = _get_dp_shard_size(
                    model_memory_bytes=self.model_memory_bytes,
                    device_memory_bytes=device_memory_bytes,
                    device_memory_utilization=self.device_memory_utilization,
                )
            else:
                self.dp_shard_size = 1
        if not self.dp_replicate_size:
            self.dp_replicate_size = max(1, world_size // self.dp_shard_size)

    def _build_context_parallelism(self, world_size: int):
        if not self.cfgp_size:
            match self.parallelism_preset:
                case "throughput":
                    self.cfgp_size = 1
                case "latency":
                    self.cfgp_size = max(1, min(2, world_size))
                case _:
                    assert_never(self.parallelism_preset)
        if not self.cp_size:
            match self.parallelism_preset:
                case "throughput":
                    self.cp_size = 1
                case "latency":
                    self.cp_size = _latency_cp_size(world_size, self.cfgp_size)
                case _:
                    assert_never(self.parallelism_preset)

    @override
    def _build_parallelism(self, world_size: int | None, local_world_size: int | None, device_memory_bytes: int | None):
        if world_size is None:
            world_size = int(os.environ.get("WORLD_SIZE", "0"))
        if local_world_size is None:
            local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
        if device_memory_bytes is None:
            device_memory_bytes = _get_device_memory_bytes()

        if self.model_memory_bytes is None and self.model_size is not None:
            self.model_memory_bytes = MODEL_MEMORY_BYTES_BY_SIZE[self.model_size]
        self._build_model_parallelism(world_size=world_size, device_memory_bytes=device_memory_bytes)
        self._build_context_parallelism(world_size=world_size)
        if self.cfgp_size > 1 and self.use_batched_cfg != "off":
            # Only an explicit "on" is worth a warning: "auto" is a default, not a request.
            if self.use_batched_cfg == "on":
                log.warning("CFG parallelism takes precedence over batched CFG; disabling batched CFG.")
            self.use_batched_cfg = "off"

    @override
    def build_setup(
        self,
        world_size: int | None = None,
        local_world_size: int | None = None,
        device_memory_bytes: int | None = None,
        *,
        resolve_native_radar_mesh: bool = False,
        experiment_module: str | None = None,
    ) -> OmniSetupArgs:
        self._build_setup()
        self._build_checkpoint(checkpoints=self.CHECKPOINTS)
        self._apply_sf_dmd_transfer_setup_contract()
        self._build_config()
        teacher_forcing_overrides: tuple[tuple[str, str | bool | float | None], ...] = (
            ("model.config.teacher_forcing_kv_implementation=", self.teacher_forcing_kv_implementation),
            (
                "model.config.teacher_forcing_replay_policy.control_visibility=",
                self.teacher_forcing_control_visibility,
            ),
            (
                "model.config.teacher_forcing_replay_policy.controls_read_strict_past_clean_rgb=",
                self.teacher_forcing_controls_read_strict_past_clean_rgb,
            ),
            (
                "model.config.teacher_forcing_replay_policy.clean_pass_causality=",
                self.teacher_forcing_clean_pass_causality,
            ),
            (
                "model.config.teacher_forcing_replay_policy.multiview_attention_scope=",
                self.teacher_forcing_multiview_attention_scope,
            ),
            (
                "model.config.teacher_forcing_replay_policy.decomposed_temporal_window_seconds=",
                self.teacher_forcing_decomposed_temporal_window_seconds,
            ),
        )
        for override_prefix, value in teacher_forcing_overrides:
            if value is None:
                continue
            self.experiment_overrides = [
                override for override in self.experiment_overrides if not override.startswith(override_prefix)
            ]
            serialized_value = str(value).lower() if isinstance(value, bool) else value
            self.experiment_overrides.append(f"{override_prefix}{serialized_value}")
        if (
            resolve_native_radar_mesh
            and self.checkpoint_type == CheckpointType.DCP
            and self.config_file_type == ConfigFileType.MODULE
            and self.experiment
            and (self.cfgp_size != 1 or self.use_torch_compile)
        ):
            self.cfgp_size = _native_radar_cfgp_size(
                self,
                self.cfgp_size,
                use_torch_compile=self.use_torch_compile,
                experiment_module=experiment_module,
            )
        auto_cfgp, auto_cp = self.cfgp_size == 0, self.cp_size == 0
        self._build_parallelism(
            world_size=world_size, local_world_size=local_world_size, device_memory_bytes=device_memory_bytes
        )
        setup = self._build(OmniSetupArgs)
        setup._auto_cfgp, setup._auto_cp = auto_cfgp, auto_cp
        return setup


def _get_dp_shard_size(
    model_memory_bytes: int, device_memory_bytes: int, device_memory_utilization: float = 0.75
) -> int:
    return math.ceil(model_memory_bytes / device_memory_bytes / device_memory_utilization)


@cache
def _get_device_memory_bytes() -> int:
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    pynvml.nvmlShutdown()
    return info.total
