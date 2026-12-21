# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
Unified data and condition interface where we save the tokenized states and/or
noised latent states for diffusion/flow-matching training.
Used for the VFM generation model.
"""

from dataclasses import dataclass
from typing import Any

import torch

from cosmos_framework.contracts.representation import SampleCameraPoses
from cosmos_framework.data.generator.conditioning.pose_availability import CapePoseObservation

INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY = "_inference_raw_vision_retained_items"
SPATIAL_PRESENCE_KEY: str = "vision_spatial_presence"


@dataclass(slots=True)
class GenerationDataClean:
    """
    Container for tokenized states and conditioning info (clean states)
    for the multi-modal (vision, lidar, radar, sound, action) MoT training.
    Used for the VFM generation model.
    """

    batch_size: int
    # Vision (list of per-sample tensors)
    is_image_batch: bool
    raw_state_vision: list[torch.Tensor] | None = None  # raw state in pixel space
    x0_tokens_vision: list[torch.Tensor] | None = None  # tokenized latent state
    vision_spatial_components: list[torch.Tensor | None] | None = None  # [G,T,H,W] per vision item
    fps_vision: torch.Tensor | None = None
    temporal_positions_vision: list[torch.Tensor] | None = None  # one [T] tensor per vision latent item

    # Image editing: number of vision items per sample.
    # When set, x0_tokens_vision is a flat list of individually-encoded image latents
    # (e.g. [src1, tgt1, src2, tgt2, ...]) and this field records how many items belong
    # to each sample (e.g. [2, 2, ...]).  None for standard T2I/T2V (one item per sample).
    num_vision_items_per_sample: list[int] | None = None

    # Multiview (per-camera VAE encoding): number of camera views packed into each
    # flattened vision item, parallel to x0_tokens_vision. Each item concatenates its
    # camera clips along the latent temporal axis (camera-major), so latent_t is
    # num_views * frames_per_view. None when per-camera VAE encoding is disabled.
    num_views_per_vision_item: list[int] | None = None
    # Physical camera IDs: one [V] integer tensor per flattened x0_tokens_vision item,
    # in the same camera-major order as its latents. IDs come from view_indices_selection
    # and are repeated for each control and target without renumbering selected cameras:
    # camera 8 with one control and one target gives [tensor([8]), tensor([8])].
    # None when neither rig embeddings nor radar visibility needs RGB IDs. LiDAR uses the final
    # embedding row separately and never appears in these tensors.
    vision_view_ids: list[torch.Tensor] | None = None

    # Static sensor-to-rig poses: sampled cameras followed by LiDAR, one tensor per sample.
    rotary_cape_poses_per_sample: list[torch.Tensor] | None = None  # each [V + has_lidar,4,4]

    # Python metadata rotates with the encoded samples; never inferred from identity poses.
    cape_pose_observations: list[CapePoseObservation] | None = None

    # Per sample, the mount view of each action stream of its action item (data/generator/conditioning/
    # action_stream_views.py); None for a batch whose actions are not typed streams.
    action_stream_views: list[tuple[int, ...]] | None = None
    # Per sample, its camera start poses for pose CaPE (data/generator/conditioning/camera_pose_sets.py), or None for
    # plain mRoPE; None for the whole batch when pose CaPE is off or no sample has a pose set.
    camera_pose_sets: list[SampleCameraPoses | None] | None = None

    # LiDAR (list of per-item range-view latents, flattened over samples the way
    # x0_tokens_vision is). A range clip is its own modality with its own VAE and its own
    # sweep rate, so it never appears among the vision items.
    raw_state_lidar: list[torch.Tensor] | None = None
    x0_tokens_lidar: list[torch.Tensor] | None = None
    fps_lidar: torch.Tensor | None = None
    num_lidar_items_per_sample: list[int] | None = None

    # Radar (per-item BEV latents, flattened over samples exactly as the LiDAR items are).
    # Radar is a third sensor stream with its own VAE and its own ~20 Hz cycle rate, so like
    # LiDAR it never appears among the vision items.
    raw_state_radar: list[torch.Tensor] | None = None
    x0_tokens_radar: list[torch.Tensor] | None = None
    fps_radar: torch.Tensor | None = None
    num_radar_items_per_sample: list[int] | None = None
    # Optional per-item scan times ``[T]`` in seconds from the sample's first camera frame,
    # parallel to x0_tokens_radar. When set, each scan is placed on the shared time axis (mRoPE
    # and the cross-view capture-time window) at its own time rather than at index / fps_radar. A None
    # entry is an item without measured times, placed at index / fps_radar like an untimed batch.
    # Surround radar fills it for its corner items and leaves None for the front (on the radar_fps grid).
    temporal_seconds_radar: list[torch.Tensor | None] | None = None

    # Audio (Sound)
    raw_state_sound: torch.Tensor | None = None
    x0_tokens_sound: torch.Tensor | None = None
    fps_sound: torch.Tensor | None = None

    # Action (dense list of per-sample tensors, only action-having samples)
    raw_state_action: list[torch.Tensor] | None = None
    x0_tokens_action: list[torch.Tensor] | None = None
    fps_action: torch.Tensor | None = None
    action_domain_id: list[torch.Tensor] | None = None  # per-sample domain IDs, None when no action samples
    action_family: list[str] | None = None  # dataset names aligned with the dense action rows
    raw_action_dim: list[torch.Tensor] | None = None  # raw action dimension, used adding masks to loss calculation
    action_valid_mask: list[torch.Tensor] | None = None  # per-slot semantic validity for action loss/noise
    # Multiview action controls: number of camera views packed camera-major into
    # each action item. None when each action item is a standard single-view stream.
    num_views_per_action_item: list[int] | None = None

    # Multi-control transfer: per-sample list of per-control weights.
    # Shape: [num_samples], each element is a list of floats (one per control stream).
    # None for non-transfer or single-control samples.
    control_weights: list[list[float]] | None = None

    # Explicit image identity per logical sample. None preserves the legacy
    # homogeneous flag and its scheduling/RNG behavior. Multiple vision items
    # belonging to a sample inherit its identity, including image-editing controls.
    sample_is_image: list[bool] | None = None
    # Whether each sample brings sensor layout of its own (see sample_sensor_layout_flags); None when every
    # sample does. Read by multiview attention to describe the other samples as two-way attention would.
    sample_has_sensor_layout: list[bool] | None = None
    # Sparse action/audio rows retain their owning logical sample for inference
    # slicing and batched CFG. None keeps the existing homogeneous layout.
    action_sample_ids: list[int] | None = None
    sound_sample_ids: list[int] | None = None

    def vision_image_flags(self) -> list[bool] | None:
        """Expand sample identities to the flattened vision-item order."""
        if self.sample_is_image is None:
            return None
        counts = self.num_vision_items_per_sample or [1] * self.batch_size
        if len(counts) != self.batch_size or len(self.sample_is_image) != self.batch_size:
            raise ValueError("Vision ownership and image identity must match the logical batch size.")
        return [flag for flag, count in zip(self.sample_is_image, counts, strict=True) for _ in range(count)]


def sample_sensor_layout_flags(
    camera_flags: Any,
    *,
    batch_size: int,
    num_views_per_vision_item: list[int] | None,
    num_lidar_items_per_sample: list[int] | None,
    num_radar_items_per_sample: list[int] | None,
) -> list[bool] | None:
    """Whether each sample of a batch brings sensor layout of its own, or ``None`` when every sample does.

    A sample brings layout when its dataset encodes its cameras one by one (``enable_per_camera_vae_encoding``, the
    source of the batch's per-camera view counts) or when it owns LiDAR or radar items. The view counts are
    batch-wide -- once any sample writes them every vision item gets one -- so in a mixed batch the per-sample
    ``camera_flags`` are what say whose cameras they describe. A batch-wide flag, or view counts without one,
    describes every sample's cameras.
    """
    if num_views_per_vision_item is None:
        cameras = [False] * batch_size
    elif isinstance(camera_flags, (list, tuple)):
        if len(camera_flags) != batch_size:
            raise ValueError(
                f"enable_per_camera_vae_encoding holds {len(camera_flags)} flags for a batch of {batch_size} samples."
            )
        cameras = [bool(flag) for flag in camera_flags]
    else:
        cameras = [True] * batch_size
    lidar_counts = num_lidar_items_per_sample or [0] * batch_size
    radar_counts = num_radar_items_per_sample or [0] * batch_size
    flags = [
        camera or lidar_count > 0 or radar_count > 0
        for camera, lidar_count, radar_count in zip(cameras, lidar_counts, radar_counts, strict=True)
    ]
    return None if all(flags) else flags


@dataclass(slots=True)
class GenerationDataNoised:
    """Container for states after noise addition, along with other
    helper attributes for the flow-matching (gt velocity and noise)
    for the multi-modal (vision, lidar, radar, sound, action) MoT training.
    Used for the VFM generation model.
    """

    batch_size: int
    # Vision
    epsilon_vision: torch.Tensor  # unit gaussian noise tensor
    xt_tokens_vision: torch.Tensor  # tokens added with noise level t per flow-matching formulation
    vt_target_vision: torch.Tensor  # gt rectified flow field
    vision_spatial_components: list[torch.Tensor | None] | None = None  # [G,T,H,W] per vision item
    sigmas_vision: torch.Tensor | None = None  # SNR to add to the vision tokens

    # LiDAR
    epsilon_lidar: torch.Tensor | None = None
    xt_tokens_lidar: torch.Tensor | None = None
    vt_target_lidar: torch.Tensor | None = None
    sigmas_lidar: torch.Tensor | None = None

    # Radar
    epsilon_radar: torch.Tensor | None = None
    xt_tokens_radar: torch.Tensor | None = None
    vt_target_radar: torch.Tensor | None = None
    sigmas_radar: torch.Tensor | None = None

    # Audio (Sound)
    epsilon_sound: torch.Tensor | None = None
    xt_tokens_sound: torch.Tensor | None = None
    vt_target_sound: torch.Tensor | None = None
    sigmas_sound: torch.Tensor | None = None

    # Action
    epsilon_action: torch.Tensor | None = None
    xt_tokens_action: torch.Tensor | None = None
    vt_target_action: torch.Tensor | None = None
    sigmas_action: torch.Tensor | None = None
    raw_action_dim: list[torch.Tensor] | None = None  # raw action dimension, used adding masks to loss calculation
    action_valid_mask: list[torch.Tensor] | None = None  # per-slot semantic validity for action states


def unwrap_and_densify(raw: list | torch.Tensor | None, to_kwargs: dict) -> list[torch.Tensor] | None:
    """Unwrap nested single-element lists and filter ``None`` entries.

    The joint dataloader can produce data as nested single-element lists
    (e.g. ``[[t1], [None], [t2]]``).  This helper flattens the nesting,
    drops ``None`` entries, and moves the remaining tensors to the target
    device/dtype.

    Args:
        raw: The raw value from ``data_batch``.  May be ``None``, a bare
            tensor, or a (possibly nested) list of tensors / ``None`` s.
            Each tensor in the list has shape ``(...)``.
        to_kwargs: Keyword arguments forwarded to ``torch.Tensor.to``
            (e.g. ``{"device": "cuda"}`` or ``{"device": "cuda", "dtype": torch.bfloat16}``).

    Returns:
        A dense list of device tensors each with shape ``(...)``, or ``None``
        if the input is ``None`` or every entry is ``None``.

    Examples:
        >>> unwrap_and_densify([[t1], [None], [t2]], {"device": "cuda"})
        [t1.cuda(), t2.cuda()]
        >>> unwrap_and_densify(None, {"device": "cuda"})
        None
    """
    if raw is None:
        return None
    if not isinstance(raw, list):
        return [raw.to(**to_kwargs)]  # list of 1 tensor: [(...)]
    # Unwrap single-element inner lists: [[t], [None]] -> [t, None]
    if len(raw) > 0 and isinstance(raw[0], list):
        raw = [item[0] if isinstance(item, list) else item for item in raw]
    # Filter None entries and move to device
    dense = [x.to(**to_kwargs) for x in raw if x is not None]  # list of B tensors: [(...), ...]
    return dense if dense else None


def _expand_per_sample_to_per_vision_item(
    tensor: torch.Tensor,  # [B,...]
    num_vision_items_per_sample: list[int] | None,
) -> torch.Tensor:  # [N_vision_items,...]
    """Expand a per-sample tensor to a per-vision-item tensor.

    For image editing, each sample may contribute multiple vision items
    (e.g. source + target).  This helper repeats each sample's value for
    all of its vision items so that downstream indexing by vision-item
    position works correctly.

    Args:
        tensor: Per-sample tensor of shape ``(N, ...)``.
        num_vision_items_per_sample: Number of vision items per sample,
            e.g. ``[2, 2, ...]``.  If ``None``, the tensor is returned as-is
            (standard single-item-per-sample case).

    Returns:
        Tensor of shape ``(sum(num_vision_items_per_sample), ...)``, or the
        original tensor when ``num_vision_items_per_sample`` is ``None``.
    """
    if num_vision_items_per_sample is None:
        return tensor  # [B,...]
    expanded = []
    for sample_idx, num_items in enumerate(num_vision_items_per_sample):
        for _ in range(
            num_items
        ):  # torch.stack(tensor[idx].repeat(num_vision_items_per_sample[idx]) for idx in range(len(num_vision_items_per_sample)))
            expanded.append(tensor[sample_idx])  # [...]
    if not expanded:
        # No sample owns a vision item, as in the LiDAR-only recipe. Slicing rather than
        # stacking keeps the trailing dims, which torch.stack cannot infer from nothing.
        return tensor[:0]  # [0,...]
    return torch.stack(expanded)  # [N_vision_items,...]


def build_dense_sound_schedule(
    sequence_plans: list,
    x0_tokens_sound: list[torch.Tensor] | None,
    timesteps: torch.Tensor,  # [B,...]
    sigmas: torch.Tensor,  # [B,...]
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Reindex per-sample schedules to match the dense sound tensor list.

    Sound tensors are dense over samples with ``has_sound=True``, while input
    timesteps/sigmas are indexed by original batch position. This helper maps
    dense sound entry ``i`` back to its source sample's schedule row.
    """
    sound_sample_indices = [i for i, plan in enumerate(sequence_plans) if getattr(plan, "has_sound", False)]
    num_sound_tensors = 0 if x0_tokens_sound is None else len(x0_tokens_sound)
    assert len(sound_sample_indices) == num_sound_tensors, (
        "Sound tensor count must match sequence plans with has_sound=True. "
        f"Got {num_sound_tensors} sound tensor(s) for {len(sound_sample_indices)} sound plan(s)."
    )

    if not sound_sample_indices:
        return None, None

    idx_sound = torch.tensor(sound_sample_indices, dtype=torch.long, device=timesteps.device)  # [n_sound]
    return timesteps[idx_sound], sigmas[idx_sound]  # [n_sound,...], [n_sound,...]


def select_target_image_sizes(
    image_sizes: list[torch.Tensor],
    num_vision_items_per_sample: list[int] | None,
    batch_size: int,
) -> list[torch.Tensor]:
    """Pick one ``image_size`` per sample, the size of the generated (last) vision item.

    Single-item batches carry one ``image_size`` per sample. Multi-item samples (transfer, SR) carry
    one entry per vision item, flattened by the joint dataloader in item order. Resolution-dependent
    settings such as the rectified-flow shift must follow the target item, not the conditioning
    item, so this selects the last item of each sample.

    Args:
        image_sizes: flattened list of ``[4]`` or ``[1,4]`` tensors ``[target_h, target_w, orig_h, orig_w]``.
        num_vision_items_per_sample: items per sample, or None for one item per sample.
        batch_size: number of samples.

    Returns:
        list of ``batch_size`` tensors.
    """
    if num_vision_items_per_sample is None or len(image_sizes) == batch_size:
        return list(image_sizes[:batch_size])
    if len(num_vision_items_per_sample) != batch_size:
        raise ValueError(
            f"num_vision_items_per_sample has {len(num_vision_items_per_sample)} entries for batch_size {batch_size}"
        )
    if sum(num_vision_items_per_sample) != len(image_sizes):
        raise ValueError(
            f"image_size has {len(image_sizes)} entries but samples declare {sum(num_vision_items_per_sample)} items"
        )
    selected: list[torch.Tensor] = []
    offset = 0
    for num_items in num_vision_items_per_sample:
        offset += num_items
        selected.append(image_sizes[offset - 1])
    return selected
