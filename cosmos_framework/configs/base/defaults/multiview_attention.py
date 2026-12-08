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

"""Whether the multiview generation attention runs, on which backend, and under what mask.

Its own module rather than a section of ``model_config`` because the attention code reads these
values too, and importing ``model_config`` from there is not possible: it pulls in the reasoner
defaults, which reach the MoT attention modules, which reach this module itself. Keeping the
values here leaves one definition with nothing but ``attrs`` behind it, which either side can
import.
"""

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, get_args, overload

import attrs
from omegaconf import OmegaConf

# What an item is to its sample's captions, stated without reference to how many of them there
# are. Both backends describe their items with this, and both resolve it through
# :func:`resolve_caption_scope` below, so one rule cannot be expressed two ways -- which is what
# let the maskless folds ignore ``lidar_attends_captions`` when they derived the rule themselves.
#
# * ``"camera"``: one of the rig's cameras. It reads the caption written for its view where
#   there is one per view, and the sample's single caption otherwise. It is also the answer to
#   "which views must a per-view caption layout cover".
# * ``"all_captions"``: not one of the rig's cameras, and reads every caption of its sample -- a
#   LiDAR sweep, which fuses the whole rig rather than looking through one camera.
# * ``"no_captions"``: not one of the rig's cameras, and reads none of them -- the same sweep
#   under ``lidar_attends_captions=False``.
CaptionAccess = Literal["camera", "all_captions", "no_captions"]

# The accesses of ``CaptionAccess`` at runtime, which the annotation itself is not.
CAPTION_ACCESSES = get_args(CaptionAccess)

# Which of its sample's captions a token reads, once an access has been resolved against the
# batch's caption layout. Plain ints rather than an enum because the mask compares them against a
# tensor inside its traced ``mask_mod``, which may capture neither a Python scalar nor an object.
CAPTION_SCOPE_NONE = 0  # reads no caption at all
CAPTION_SCOPE_SAME_VIEW = 1  # reads the caption written for its own view, and no other
CAPTION_SCOPE_ALL = 2  # reads every caption of its sample


def resolve_caption_scope(access: CaptionAccess, *, per_view_captions: bool) -> int:
    """The ``CAPTION_SCOPE_*`` an item's access comes to under this batch's caption layout.

    Only a camera's answer depends on the layout, and only because the two layouts describe the
    same caption differently: with one caption per view it reads the one written for its own
    view, and with a single sample-level caption it reads that one, which describes the whole
    rig. A sweep reads every caption or none in either layout, by config.

    Shared by both backends deliberately. The mask resolves this per token into
    ``FlexMetadata.caption_scope`` and the maskless folds per same-view group into the run of
    captions that group is keyed against; going through one function is what keeps those two
    from drifting into different rules, as they had.
    """
    if access not in CAPTION_ACCESSES:
        raise ValueError(f"Unknown caption access {access!r}; expected one of {CAPTION_ACCESSES}.")
    if access == "no_captions":
        return CAPTION_SCOPE_NONE
    if access == "all_captions":
        return CAPTION_SCOPE_ALL
    return CAPTION_SCOPE_SAME_VIEW if per_view_captions else CAPTION_SCOPE_ALL


# Which RGB tokens an RGB token attends to, among those of its own sample.
#
# The noisy square is the largest quadrant of the multiview mask -- every other rule is already
# confined to a single ``(frame, view)`` cell -- so this is the choice that sets what the mask
# costs. For a sample of ``V`` views by ``F`` frames per view by ``S`` spatial tokens per cell,
# that quadrant holds ``(V*F*S)**2`` pairs, of which each scope keeps:
#
# * ``"all_views"``: all of them. Every camera sees every other one at every instant. This is
#   the default. Cost is (FVS)^2.
# * ``"same_view"``: ``1/V`` of them. Each camera only attends to its own noisy tokens. Cost
#   is V*(FS)^2.
# * ``"decomposed"``: Each camera attends to its own noisy tokens plus the same frame in
#   every other camera, which decomposes the square into a temporal half and a spatial one.
#   Cost is V*(FS)^2 + F*(VS)^2. Rejected on a joint camera + LiDAR pack unless
#   ``cross_view.temporal_window_bounds`` is set: the two streams do not share a frame
#   index, but they do share real capture time, which the window compares instead.
#
# Read by every backend, but not the same way. A ``flex_*`` backend expresses the scope as a mask.
# The ``"maskless"`` backend expresses ``"same_view"`` and ``"decomposed"`` as partitions of the
# GEN stream and refuses ``"all_views"``, which is not a partition at all -- so there the scope
# decides whether the cross-instant pass exists rather than describing one attention two ways. See
# ``BackendPreference`` and ``models.mot.multiview_maskless_attention.MASKLESS_ATTENTION_SCOPES``.
AttentionScope = Literal["all_views", "same_view", "decomposed"]

# The scopes of ``AttentionScope`` at runtime, which the annotation itself is not.
ATTENTION_SCOPES = get_args(AttentionScope)

# Applied by padded_temporal_window for Flex's pair predicate and maskless window planning.
# Capture times are float32; include pairs that round just beyond either window boundary.
DECOMPOSED_TEMPORAL_WINDOW_EPS: float = 1e-4

# Signed key-time offsets from the query, in seconds: always explicit (start, end).
TemporalWindow = tuple[float, float]


def validate_temporal_window_bounds(window: TemporalWindow | None) -> TemporalWindow | None:
    """Validate explicit (start, end) bounds, including their YAML list representation."""
    if window is None:
        return None
    if (
        not isinstance(window, Sequence)
        or len(window) != 2
        or not all(
            isinstance(bound, (int, float)) and not isinstance(bound, bool) and math.isfinite(bound) for bound in window
        )
    ):
        raise ValueError("Temporal window requires two finite bounds (start, end)")
    start, end = window
    if start > end:
        raise ValueError("Temporal window requires start <= end")
    return float(start), float(end)


@overload
def padded_temporal_window(window: TemporalWindow) -> TemporalWindow: ...


@overload
def padded_temporal_window(window: None) -> None: ...


def padded_temporal_window(window: TemporalWindow | None) -> TemporalWindow | None:
    """Expand validated bounds for comparisons without changing the stored config."""
    if window is None:
        return None
    start, end = window
    return start - DECOMPOSED_TEMPORAL_WINDOW_EPS, end + DECOMPOSED_TEMPORAL_WINDOW_EPS


# Which attention the multiview generation stream runs as.
#
# * ``"maskless"``: disjoint same-view, cross-view, and gen->und partitions,
#   merged by log-sum-exp, with no mask anywhere. See
#   ``models.mot.multiview_maskless_attention.multiview_maskless_gen_attention``.
# * ``"flex_flash"``: the masked FlexAttention call on FlashAttention-4 (CuTeDSL) kernels.
# * ``"flex_triton"``: the same masked call on FlexAttention's Triton kernels. Available by
#   construction, so it is what everything else falls back to.
# * ``"auto"``: ``"maskless"`` when the config supports it, then ``"flex_flash"`` where
#   FA4 is available, else ``"flex_triton"``.
#
# Maskless cross-view segments always exclude same-view keys, so every allowed key
# is counted once. Without a temporal window it retains midpoint-quantised instant
# assignment; with a window it uses Flex's directed capture-time rule. Mixed-rate
# streams therefore need an explicit window for the two backends to share their geometry.
#
# Availability here is a property of the *config* rather than of the batch. A batch the
# selected folds cannot express raises instead of quietly taking a mask. See
# ``models.mot.multiview_maskless_attention.maskless_unavailable_reason``, which owns
# that verdict because every condition in it is a fact about what the folds express, and
# ``models.mot.multiview_attention.resolve_multiview_backend``, which acts on it.
# ``"flex_cudnn"`` uses the same visibility predicate as the Flex backends, encoded
# as intervals for cuDNN's experimental FlexAttention API. It is explicitly opt-in.
BackendPreference = Literal["auto", "maskless", "flex_triton", "flex_flash", "flex_cudnn"]

# The preferences of ``BackendPreference`` at runtime, which the annotation itself is not.
BACKEND_PREFERENCES = get_args(BackendPreference)

# The backends ``BackendPreference`` resolves to, i.e. everything but ``"auto"``.
ResolvedBackend = Literal["maskless", "flex_triton", "flex_flash", "flex_cudnn"]

# The subset of ``BackendPreference`` that names a *mask geometry*. ``"maskless"`` is absent
# because it builds no mask and imposes no Flex padding alignment. Callers that only ever build a mask -- the benchmark's
# flex rows, and ``flex_attention.resolve_flex_backend`` -- take this rather than the full
# preference, so ``"maskless"`` is rejected by the type instead of at the call.
FlexGeometryPreference = Literal["auto", "flex_triton", "flex_flash", "flex_cudnn"]

# The preferences of ``FlexGeometryPreference`` at runtime, which the annotation itself is not.
FLEX_GEOMETRY_PREFERENCES = get_args(FlexGeometryPreference)


@attrs.define(slots=False)
class CrossViewAttentionMaskConfig:
    """What a query may read from the other views of its sample.

    Every rule here is read only under ``attention_scope="decomposed"`` and shares one time rule: the
    ``temporal_window_bounds`` interval of key capture times, or the shared instant without one. A view's
    own tokens, actions included, stay under the same-view rules.
    """

    # Only read under attention_scope="decomposed". Replaces that scope's temporal half --
    # "the query's own frame index" -- with an inclusive (start, end) interval of key capture
    # times relative to the query: start <= key_timestamp - query_timestamp <= end.
    # Configs spell out both bounds: (-0.4, 0.0) is past-only,
    # (-0.2, 0.2) is symmetric with 0.4 s total width, (-0.4, 0.2) is asymmetric.
    # None (the default) keeps the frame-index form, which only agrees across sensors that share one
    # clock; a joint camera + LiDAR pack needs a window instead; see
    # flex_mask.build_multiview_flex_metadata and ._multiview_pair_predicate.
    #
    # Maskless groups queries by capture time and excludes own-view keys from the
    # window pass, counting each key once after merging with the same-view pass.
    # None preserves midpoint-quantised instant groups.
    temporal_window_bounds: TemporalWindow | None = attrs.field(default=None, converter=validate_temporal_window_bounds)

    # Also let every cross-view sensor query read its sample's first frame (capture time 0, the given
    # frame under I2V) on the other views' sensor streams, whatever the window says, and an action query
    # too under ``action_attends_sensor``. Action rows are never first-frame keys: they are timed from
    # video frame 1, and an action item that would sit at frame 0 is refused. It widens the window's key
    # times rather than adding a pass, so a first frame that
    # already sits inside the window is still counted once and own-view keys stay out.
    # Supported by both maskless and masked backends, only with a window: without a
    # window the folds group by instant rather than comparing capture times.
    attends_first_frame: bool = False

    # Let every sensor query's cross-view pass also reach the other views' camera-pose action
    # tokens, beside their sensor tokens, under the same time rule. "Sensor" is every
    # non-control stream: the cameras, and a joint pack's LiDAR or radar sweep too. Action tokens
    # are keys only here -- this queries nothing from them. A sensor query reaches its own view's
    # actions through the same-view control rule whatever this says. Requires
    # ``attention_scope="decomposed"``; the maskless backend additionally needs baseline geometry.
    # False preserves existing recipes.
    sensor_attends_action: bool = False

    # Let camera-pose action tokens query the cross-view pass too, reaching the other views' action
    # tokens under the same time rule. Independent of ``sensor_attends_action``, with the same
    # requirements. False preserves existing recipes.
    action_attends_action: bool = False

    # Let camera-pose action tokens query the cross-view pass for the other views' non-control sensor
    # tokens, under the same time rule, and also their first frame when ``attends_first_frame`` is set.
    # Independent of ``action_attends_action``; the two together give an action query both key sets.
    # Same requirements as ``sensor_attends_action``. False preserves existing recipes.
    action_attends_sensor: bool = False


# The ``CrossViewAttentionMaskConfig`` rules that put camera-pose action tokens in the cross-view pass.
CROSS_VIEW_ACTION_RULES: tuple[str, ...] = ("sensor_attends_action", "action_attends_action", "action_attends_sensor")


def _load_cross_view(
    value: CrossViewAttentionMaskConfig | Mapping[str, Any],
) -> CrossViewAttentionMaskConfig:
    """Construct the nested config from serialized mappings when needed."""
    return value if isinstance(value, CrossViewAttentionMaskConfig) else CrossViewAttentionMaskConfig(**value)


# The attention config ships without the radar tokenizer. Keep this order aligned with
# multi_radar.SENSORS embedding slots, preserving Ultra's original config key for slot zero.
FRONT_RADAR: str = "front_radar_ars620"
RADARS: tuple[str, ...] = (
    FRONT_RADAR,
    "radar_rear_left",
    "radar_rear_right",
    "radar_corner_front_left",
    "radar_corner_front_right",
    "radar_corner_rear_left",
    "radar_corner_rear_right",
)

# The MADS cameras whose view overlaps the front ARS 620 radar's field of view: the conservative
# "any overlap" set. Its raster spans +-60 deg of azimuth around the vehicle's forward axis
# (``AZIMUTH_MAX_DEG`` in ``grid.py``). Each camera's horizontal field of view comes from its
# f-theta lens model along the principal row, at its nominal yaw in the rig
# (``packages/cosmos-benchmarks/benchmarks/omnidreams/multiview/tests/data/mads_rig.json``, where
# ``radar:front:center`` sits at yaw 0); overlap is the shared azimuth:
#
#   camera                        yaw     horizontal FoV   overlap   % of radar   % of camera
#   camera_front_wide_120fov       0.1         118             118        98          100
#   camera_front_tele_30fov       -1.0          30              30        25          100
#   camera_front_fisheye_200fov    0.1         195             120       100           62
#   camera_cross_left_120fov      67.1         120              53        44           44
#   camera_cross_right_120fov    -67.0         120              53        44           44
#   camera_left_fisheye_200fov    89.5         198              69        57           35
#   camera_right_fisheye_200fov  -89.4         197              70        58           36
#
# The rear cameras share no azimuth with the radar: rear_left/rear_right_70fov face +-153 deg,
# rear_tele_30fov and rear_fisheye_200fov 180 deg, and the rear fisheye's view begins at
# +-82.6 deg. The side fisheyes overlap only at the edge of their 200 deg lens, pitched down
# 20-23 deg, so they are the first to drop for a stricter list. The comparison is in azimuth
# only: it leaves out the ~1.8 m between the radar on the bumper and the cameras behind it, which
# matters for the nearest objects alone. The list is left/right symmetric, so mirroring the radar's
# azimuth for an upside-down mount does not change which cameras it sees.
FRONT_RADAR_VISIBLE_CAMERAS: tuple[str, ...] = (
    "camera_front_wide_120fov",
    "camera_front_tele_30fov",
    "camera_front_fisheye_200fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_left_fisheye_200fov",
    "camera_right_fisheye_200fov",
)

# Ultra's front-radar overlap list, shared by recipes using the ARS 620.
RADAR_VISIBLE_CAMERAS: dict[str, tuple[str, ...]] = {FRONT_RADAR: FRONT_RADAR_VISIBLE_CAMERAS}


def _load_radar_visible_cameras(value: Mapping[str, Sequence[str]] | None) -> dict[str, list[str]] | None:
    """Copy the mapping into the lists OmegaConf can hold as dict values (it refuses tuples there)."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(
            f"radar_visible_cameras maps each radar to the cameras it may see, as {{radar: [camera, ...]}} "
            f"with radars from {RADARS!r}; got {type(value).__name__} {value!r}."
        )
    return {str(radar): [str(name) for name in cameras] for radar, cameras in value.items()}


def _validate_radar_visible_cameras(_instance: Any, _attribute: Any, value: dict[str, list[str]] | None) -> None:
    """Reject a radar the stream does not carry and, per radar, an empty list or a repeated camera.

    The camera names resolve to canonical ids where the rig's ids are known: the network does it
    once at construction (``build_radar_camera_visibility`` in ``data/generator/conditioning/rig_view_embedding.py``),
    so a name the canonical rig does not cover still fails before the first step.
    """
    if value is None:
        return
    if not value:
        raise ValueError(
            "radar_visible_cameras must name at least one radar; None leaves radar's cross-view reach unrestricted."
        )
    unknown_radars = [radar for radar in value if radar not in RADARS]
    if unknown_radars:
        raise ValueError(f"radar_visible_cameras names radars {unknown_radars!r}; the radar stream carries {RADARS!r}.")
    for radar, cameras in value.items():
        if not cameras:
            raise ValueError(f"radar_visible_cameras[{radar!r}] must name at least one camera.")
        if len(set(cameras)) != len(cameras):
            raise ValueError(f"radar_visible_cameras[{radar!r}] repeats a camera: {cameras!r}")


@attrs.define(slots=False)
class MultiviewAttentionMaskConfig:
    """What the multiview attention mask lets the generated tokens see.

    Read by both multiview backends. Ordinary dense attention has no notion of a
    view; the ``"maskless"`` backend expresses these rules as dense rectangles
    rather than materializing a token-level mask.
    """

    # Which RGB tokens of its sample an RGB token attends to, independent of whether the
    # query or key is conditioning. Cross-view attention is what lets the rig agree with
    # itself, so the full square is the default; the narrower scopes buy attention that grows
    # with the rig rather than with its square, per the comment above. Never widens a WSM
    # (World Scenario Map) control token's reach, which is always its own view -- see
    # flex_mask.build_multiview_flex_metadata's ``is_control_per_item``, which the
    # network derives per generation stream, and which a batch without a control stream
    # leaves empty.
    attention_scope: AttentionScope = attrs.field(
        default="all_views",
        validator=attrs.validators.in_(ATTENTION_SCOPES),
    )

    # What a query may read from the other views: the time rule and the action rules.
    cross_view: CrossViewAttentionMaskConfig = attrs.field(
        factory=CrossViewAttentionMaskConfig, converter=_load_cross_view
    )

    # Whether the LiDAR stream of a joint camera + LiDAR pack reads its sample's captions.
    # True (the default) is the existing behaviour: a sweep is not one of the rig's cameras, so
    # under per-view captions it reads every camera's caption, and under the single sample-level
    # caption it reads that one. False drops the gen->und edges for LiDAR tokens entirely, so a
    # sweep is conditioned on the camera stream and its own control stream alone, with no text --
    # the ablation for whether the captions, which describe what the cameras see, help or
    # mislead the range prediction. Camera tokens keep their captions either way, and a pack
    # with no LiDAR stream is unaffected. See flex_mask.SensorMaskItem.attends_captions and
    # ._multiview_pair_predicate.
    lidar_attends_captions: bool = True

    # The same switch for the radar stream of a joint camera + radar pack, read the same way.
    # Radar has a stronger prior claim to needing it than LiDAR does: the captions describe what
    # the cameras see, and a BEV occupancy grid shares even less of that vocabulary than a range
    # image does. Independent of ``lidar_attends_captions`` so a three-sensor pack can drop text
    # for one stream and keep it for the other.
    radar_attends_captions: bool = True

    # The cameras each radar pairs with in the cross-view pass: a radar from ``RADARS`` to
    # canonical camera names (``datasets.generator.multiview.camera_attributes.CAMERA_VIEW_MAPPING``).
    # ``RADAR_VISIBLE_CAMERAS`` above supplies the Ultra front-radar list. The rule works both ways -- radar tokens reach none of another camera's
    # tokens, and that camera's tokens reach no radar token -- and applies per sample to whichever
    # cameras the sample's rig drew, so with the front radar's list a 7-camera rig keeps four of
    # the seven listed and the full 11-camera rig all seven. A sample whose rig holds none of them
    # keeps radar to its own view, LiDAR and its captions. Captions, same-view and control rules,
    # and LiDAR pairs are unaffected, as are samples without radar. Camera ids reach the model as
    # ``view_indices_selection``, which a rig writes with the canonical ids. Expressed by the
    # Flex backends only; ``maskless`` refuses it. None (the default) leaves radar's reach
    # unrestricted, as before, and so does leaving a radar out.
    radar_visible_cameras: dict[str, list[str]] | None = attrs.field(
        default=None, converter=_load_radar_visible_cameras, validator=_validate_radar_visible_cameras
    )


def normalize_multiview_temporal_windows(mask_config: Any) -> None:
    """Normalize temporal windows in saved DictConfig masks; attrs configs are already validated."""
    if isinstance(mask_config, MultiviewAttentionMaskConfig):
        return

    # Exported checkpoint configs can arrive as plain DictConfig objects, bypassing
    # the attrs converter. Normalize durations before building attention.
    cross_view = mask_config.cross_view
    cross_view.temporal_window_bounds = validate_temporal_window_bounds(cross_view.temporal_window_bounds)


@attrs.define(slots=False)
class MultiviewAttentionConfig:
    """How the multiview GEN attention is computed, for a run that asked for it.

    Whether it runs at all is ``ModelConfig.joint_attn_implementation == "multiview"``. This
    config is read only then, so none of its fields mean anything on their own -- which is why
    there is no ``enabled`` here to disagree with the pathway.
    """

    # Which attention the multiview GEN pass runs as; see ``BackendPreference`` for what each
    # name means. Read only under ``joint_attn_implementation="multiview"``, which is what
    # selects multiview attention at all -- this config describes *how* it runs, never whether.
    #
    # "auto" makes the choice a property of the host as much as of the config: the same
    # experiment can get different kernels, a different padded sequence length and different
    # rounding depending on the image it runs in, so a run that has to stay bit-comparable with
    # an earlier one pins its backend. "auto" prefers supported maskless attention,
    # then Flex Flash and Flex Triton. Explicit "flex_flash" and "maskless" both fail
    # the run where they are unavailable rather than falling back.
    backend: BackendPreference = attrs.field(
        default="auto",
        validator=attrs.validators.in_(BACKEND_PREFERENCES),
    )

    # CaPE adds sensor-to-rig translation/rotation to post-mRoPE Q/K on all
    # decomposed passes; ordinary mRoPE remains the baseline encoding.
    geometry_position_encoding: Literal["baseline", "rotary_cape"] = attrs.field(
        default="baseline",
        validator=attrs.validators.in_(("baseline", "rotary_cape")),
    )

    # What the multiview backend lets the noisy tokens attend to.
    mask: MultiviewAttentionMaskConfig = attrs.field(factory=MultiviewAttentionMaskConfig)


# Unused fields carried by older baseline/CaPE checkpoint configs. The retired
# encodings themselves cannot be upgraded without changing checkpoint behavior.
_SAVED_RETIRED_GEOMETRY_FIELDS = (
    "prope_intrinsics",
    "rigrope_moment_scale_m",
    "rigrope_moment_normalization",
    "rigrope_moment_scale_floor_m",
    "rigrope_canonical_frame",
    "rigrope_pose_world_frame",
    "rigrope_include_time",
    "rigrope_time_scale_s",
    "rigrope_missing_geometry",
    "rigrope_head_fraction",
    "rigrope_channels",
    "rigrope_min_freq_exponent",
    "rigrope_max_freq_exponent",
)


# Removed same-view temporal window settings: the frame-count windows of masks saved before the
# temporal-window configs, and the bounds (in seconds) of the later ``same_view_temporal_window``
# block. A saved mask that leaves them unset loads unchanged; one that sets them is refused.
_SAVED_SAME_VIEW_FRAME_WINDOWS = (
    "sensor_to_sensor_window",
    "sensor_to_control_window",
    "control_to_control_window",
    "control_to_sensor_window",
)
_SAVED_SAME_VIEW_BOUNDS = (
    "sensor_to_sensor_bounds",
    "sensor_to_control_bounds",
    "control_to_control_bounds",
    "control_to_sensor_bounds",
)

# Cross-view action flags as saved before ``mask.cross_view``, by their names there: first at the top level of
# the attention config, then on the mask.
_SAVED_CROSS_VIEW_ACTION_FLAGS: dict[str, str] = {
    "maskless_cross_view_attends_action": "sensor_attends_action",
    "maskless_cross_view_action_attends_action": "action_attends_action",
}
_SAVED_MASK_CROSS_VIEW_ACTION_FLAGS: dict[str, str] = {
    "sensor_attends_cross_view_action": "sensor_attends_action",
    "action_attends_cross_view_action": "action_attends_action",
}

# Removed maskless cross-view band settings. A radius or frame-zero expansion counted instants,
# which cannot become ``mask.cross_view.temporal_window_bounds`` seconds without the clip's frame rate;
# the band keys only applied to an expansion.
_SAVED_CROSS_VIEW_BAND_EXPANSION = ("maskless_cross_view_band_radius", "maskless_cross_view_include_frame_zero")
_SAVED_CROSS_VIEW_BAND_SETTINGS = (*_SAVED_CROSS_VIEW_BAND_EXPANSION, "maskless_cross_view_band_keys")


def _drop(config: Any, name: str) -> None:
    """Remove a saved key if present."""
    if hasattr(config, name):
        delattr(config, name)


def _restore_missing_fields(config: Any, default: Any) -> None:
    """Add the fields a config saved before they existed lacks, as plain values."""
    for field in attrs.fields(type(default)):
        if not hasattr(config, field.name):
            value = getattr(default, field.name)
            setattr(config, field.name, attrs.asdict(value) if attrs.has(type(value)) else value)


def _saved_cross_view(config: Any, mask: Any) -> dict[str, Any]:
    """The ``mask.cross_view`` block equivalent to a mask saved before it.

    The window comes from ``mask.cross_view_temporal_window`` (``bounds``, ``includes_first_frame``), or from
    the earlier ``decomposed_temporal_window_*`` mask keys. The action rules come from the mask's
    ``*_attends_cross_view_action`` flags, or from the earlier top-level ``maskless_cross_view_*`` flags.
    """
    window_node = getattr(mask, "cross_view_temporal_window", None)
    if window_node is not None:
        window: Any = getattr(window_node, "bounds", None)
        first_frame = bool(getattr(window_node, "includes_first_frame", False))
    else:
        window = getattr(mask, "decomposed_temporal_window_seconds", None)
        first_frame = bool(getattr(mask, "decomposed_temporal_window_includes_first_frame", False))
    if isinstance(window, (int, float)) and not isinstance(window, bool):
        # The old scalar N admitted keys at or before the query within N seconds.
        if not math.isfinite(window) or window < 0:
            raise ValueError("Saved decomposed_temporal_window_seconds must be finite and non-negative")
        window = (-float(window), 0.0)
    cross_view = attrs.asdict(CrossViewAttentionMaskConfig()) | {
        "temporal_window_bounds": validate_temporal_window_bounds(window),
        "attends_first_frame": first_frame,
    }
    found: set[str] = set()
    for saved_flags, node in ((_SAVED_MASK_CROSS_VIEW_ACTION_FLAGS, mask), (_SAVED_CROSS_VIEW_ACTION_FLAGS, config)):
        for saved_name, name in saved_flags.items():
            if name not in found and hasattr(node, saved_name):
                cross_view[name] = bool(getattr(node, saved_name))
                found.add(name)
    return cross_view


def upgrade_saved_multiview_attention(config: Any) -> None:
    """Bring a saved ``multiview_attention`` config to the current schema, in place.

    Exported checkpoint configs arrive as plain DictConfig objects, bypassing the attrs
    converters, and can predate fields or use the earlier temporal-window keys, the
    ``cross_view_temporal_window`` block and mask-level or top-level cross-view action flags that
    ``mask.cross_view`` replaced, or maskless band settings. They can also carry the removed
    same-view temporal windows, which are dropped when unset and refused when set, and the removed
    ``mask.control_attends_sensor`` switch, which is dropped whatever its value: a control query now
    always attends every non-control sensor key of its own view.
    Unused retired geometry fields are dropped for baseline/CaPE checkpoints; a checkpoint
    selecting a retired encoding is refused rather than changing its behavior.
    attrs configs are already current.
    A config that cannot be upgraded is left unchanged.
    """
    if config is None or isinstance(config, MultiviewAttentionConfig):
        return
    geometry_mode = getattr(config, "geometry_position_encoding", "baseline")
    if geometry_mode not in ("baseline", "rotary_cape"):
        raise ValueError(
            f"Saved multiview geometry encoding {geometry_mode!r} is no longer supported. "
            "This checkpoint requires its original implementation; it cannot be reinterpreted as baseline or CaPE."
        )
    mask = getattr(config, "mask", None)
    saved_mask = mask is not None and not isinstance(mask, MultiviewAttentionMaskConfig)
    # Convert and check before changing anything, so a failed upgrade keeps the saved values.
    cross_view = None
    if saved_mask and not hasattr(mask, "cross_view"):
        cross_view = _saved_cross_view(config, mask)
    if saved_mask:
        # Without the same-view window, every frame of a view attends to every other frame of it, which is
        # what an unset window meant. A set window narrowed that attention, so the weights trained with it
        # cannot run without it.
        configured = [name for name in _SAVED_SAME_VIEW_FRAME_WINDOWS if getattr(mask, name, None) is not None]
        same_view = getattr(mask, "same_view_temporal_window", None)
        if same_view is not None:
            configured += [
                f"same_view_temporal_window.{name}"
                for name in _SAVED_SAME_VIEW_BOUNDS
                if getattr(same_view, name, None) is not None
            ]
        if configured:
            raise ValueError(
                f"Saved multiview mask sets same-view temporal windows {sorted(configured)}, which are no "
                "longer supported: same-view attention always covers every frame of the view."
            )
    band = sorted(name for name in _SAVED_CROSS_VIEW_BAND_EXPANSION if getattr(config, name, None))
    if band:
        raise ValueError(
            f"Saved multiview attention expands the removed cross-view band with {band}. Set the equivalent "
            "model.config.multiview_attention.mask.cross_view (temporal_window_bounds in seconds, "
            "attends_first_frame) instead."
        )

    for name in _SAVED_RETIRED_GEOMETRY_FIELDS:
        _drop(config, name)
    # Maskless cross-view segments now always exclude same-view keys, so nothing reads this.
    _drop(config, "deduplicate_cross_view")
    for name in _SAVED_CROSS_VIEW_BAND_SETTINGS:
        _drop(config, name)
    _restore_missing_fields(config, MultiviewAttentionConfig())
    if not saved_mask:
        return
    for name in (
        "decomposed_temporal_window_seconds",
        "decomposed_temporal_window_includes_first_frame",
        "cross_view_temporal_window",
        *_SAVED_MASK_CROSS_VIEW_ACTION_FLAGS,
    ):
        _drop(mask, name)
    for name in (*_SAVED_SAME_VIEW_FRAME_WINDOWS, "same_view_temporal_window"):
        _drop(mask, name)
    # A control query always attends every non-control sensor key of its own view now, so the switch
    # that turned that edge on is gone. A config saved with it off loads with the edge on.
    _drop(mask, "control_attends_sensor")
    if cross_view is not None:
        mask.cross_view = cross_view
    elif not isinstance(mask.cross_view, CrossViewAttentionMaskConfig):
        # A block saved before one of its fields existed takes that field's default.
        _restore_missing_fields(mask.cross_view, CrossViewAttentionMaskConfig())
    # The action flags were added after the mask, so a config saved with them always has a mask.
    for saved_name in _SAVED_CROSS_VIEW_ACTION_FLAGS:
        _drop(config, saved_name)
    _restore_missing_fields(mask, MultiviewAttentionMaskConfig())


def upgrade_saved_model_multiview_attention(model: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a saved ``model`` mapping with ``config.multiview_attention`` at the current schema.

    For plain-data documents (a saved ``config.yaml``) whose identities are rewritten before any ``_type`` is
    resolved: a node the schema removed, such as ``mask.same_view_temporal_window``, has no owner to translate to,
    so it is dropped here first -- or refused, when it is set -- by :func:`upgrade_saved_multiview_attention`.
    The input is left unchanged; a mapping without a multiview attention block comes back as an unchanged copy.
    """
    upgraded = copy.deepcopy(dict(model))
    config = upgraded.get("config")
    if not isinstance(config, dict) or not isinstance(config.get("multiview_attention"), dict):
        return upgraded
    attention = OmegaConf.create(config["multiview_attention"])
    upgrade_saved_multiview_attention(attention)
    config["multiview_attention"] = OmegaConf.to_container(attention, resolve=True)
    return upgraded
