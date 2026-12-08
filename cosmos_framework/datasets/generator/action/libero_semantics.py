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

"""LIBERO training semantics shared across storage-specific datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch

from cosmos_framework.datasets.generator.action.utils.action_processing import (
    ActionNormalizationMethod,
    ActionNormalizer,
    load_action_normalizer,
)
from cosmos_framework.datasets.generator.action.utils.action_spec import (
    Gripper,
    Pos,
    Rot,
    build_action_spec,
)
from cosmos_framework.datasets.generator.action.utils.pose_utils import (
    compute_idle_frames,
    convert_rotation,
)
from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
    UnifiedActionMapping,
    single_arm_pose_mapping,
)
from cosmos_framework.runtime.logging import log

_NORMALIZERS_DIR = Path(__file__).parent / "normalizers"
# OSC means Operational Space Control: LIBERO's normalized end-effector
# commands are scaled to translation in meters and axis-angle rotation in
# radians before constructing physical target poses. These controller scales
# are separate from the statistical action normalization used by the model.
LIBERO_OSC_TRANSLATION_SCALE_M: float = 0.05
LIBERO_OSC_ROTATION_SCALE_RAD: float = 0.5
LIBERO_FULLY_OPEN_GRIPPER_WIDTH_M: float = 0.08
# ``relative`` is deprecated and preserves the historical unscaled anchored representation.
# Both anchored modes express target poses in the first observation's frame;
# only ``backward_anchored`` applies the physical OSC scales above.
# ``backward_framewise`` keeps each raw per-step OSC command (with rotation
# representation conversion), without constructing a chunk-level anchor.
# ``frame_wise_relative`` remains a compatibility alias for ``backward_framewise``.
LiberoActionSpace = Literal["backward_anchored", "backward_framewise", "relative", "frame_wise_relative"]
LiberoRotationConvention = Literal["axisangle", "rot6d", "rot9d"]
_LIBERO_ACTION_DIMS: dict[LiberoRotationConvention, int] = {"axisangle": 7, "rot6d": 10, "rot9d": 13}


def libero_unified_action_mapping() -> UnifiedActionMapping:
    """Map LIBERO's 10D right-wrist rot6d pose and openness into ``unified_v1``."""
    return single_arm_pose_mapping(
        native_dim=_LIBERO_ACTION_DIMS["rot6d"],
        side="right",
        openness_index=9,
        closed_value=0.0,
        open_value=1.0,
    )


def libero_action_dim(rotation_space: LiberoRotationConvention) -> int:
    """Return the unpadded LIBERO action width."""
    action_dim = _LIBERO_ACTION_DIMS.get(rotation_space)
    if action_dim is None:
        raise ValueError(f"Unsupported rotation_space={rotation_space!r}. Use axisangle/rot6d/rot9d.")
    return action_dim


def libero_rotation_space_from_action_dim(action_dim: int) -> LiberoRotationConvention:
    """Infer the LIBERO rotation representation from its unpadded action width."""
    for rotation_space, expected_action_dim in _LIBERO_ACTION_DIMS.items():
        if expected_action_dim == action_dim:
            return rotation_space
    raise ValueError(f"Unable to infer rotation_space from action_dim={action_dim}.")


def _compute_anchored_actions(
    state: torch.Tensor,  # [T+1,8]
    raw_action: torch.Tensor,  # [T+1,7]
    *,
    scale_osc_commands: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # [T,3], [T,3,3], [T,1]
    """Compute anchored relative actions.

    Each returned action represents the target pose after applying ``raw_action[t]``
    to ``state[t]``, expressed in state 0's local coordinate frame. Under the
    LIBERO convention, positions add in the world frame and rotation deltas
    left-multiply the current rotation:

    1. ``p_target[t] = p_state[t] + delta_p[t]``
    2. ``R_target[t] = R_delta[t] @ R_state[t]``
    3. ``anchored_p[t] = R_0.T @ (p_target[t] - p_0)``
    4. ``anchored_R[t] = R_0.T @ R_target[t]``
    """
    state_positions = state[:, :3]  # [T+1,3]
    state_rotvecs = state[:, 3:6]  # [T+1,3]
    translation_scale = LIBERO_OSC_TRANSLATION_SCALE_M if scale_osc_commands else 1.0
    rotation_scale = LIBERO_OSC_ROTATION_SCALE_RAD if scale_osc_commands else 1.0
    translation_deltas = raw_action[:-1, :3] * translation_scale  # [T,3]
    rotation_deltas = raw_action[:-1, 3:6] * rotation_scale  # [T,3]
    gripper = raw_action[:-1, 6:7]  # [T,1]

    state_rotations = convert_rotation(
        state_rotvecs,
        input_format="axisangle",
        output_format="matrix",
    )  # [T+1,3,3]
    delta_rotations = convert_rotation(
        rotation_deltas,
        input_format="axisangle",
        output_format="matrix",
    )  # [T,3,3]

    initial_position = state_positions[0]  # [3]
    initial_rotation_inverse = state_rotations[0].T  # [3,3]
    target_positions = state_positions[:-1] + translation_deltas  # [T,3]
    target_rotations = torch.bmm(delta_rotations, state_rotations[:-1])  # [T,3,3]

    anchored_translation = (initial_rotation_inverse @ (target_positions - initial_position).T).T  # [T,3]
    expanded_initial_rotation_inverse = initial_rotation_inverse.unsqueeze(0).expand(
        target_rotations.shape[0], -1, -1
    )  # [T,3,3]
    anchored_rotation = torch.bmm(expanded_initial_rotation_inverse, target_rotations)  # [T,3,3]
    return anchored_translation, anchored_rotation, gripper


def build_libero_action(
    state: torch.Tensor,  # [T+1,8]
    raw_action: torch.Tensor,  # [T+1,7]
    *,
    action_space: LiberoActionSpace,
    rotation_space: LiberoRotationConvention,
) -> torch.Tensor:  # [T,D]
    """Convert raw LIBERO state/action rows into the configured training representation."""
    if action_space == "backward_anchored":
        # LIBERO stores normalized OSC commands. Convert them to the
        # controller's physical limits before composing metric target poses.
        translation, rotation_matrix, gripper = _compute_anchored_actions(
            state,
            raw_action,
            scale_osc_commands=True,
        )
    elif action_space == "relative":
        # Preserve the pre-existing representation for old configs/checkpoints.
        translation, rotation_matrix, gripper = _compute_anchored_actions(
            state,
            raw_action,
            scale_osc_commands=False,
        )
    elif action_space in ("backward_framewise", "frame_wise_relative"):
        # The input contains T+1 sampled frames; each training action connects
        # one adjacent pair, so the final raw action is outside this window.
        action = raw_action[:-1].clone()  # [T,7]
        translation = action[:, :3]  # [T,3]
        rotation_rotvec = action[:, 3:6]  # [T,3]
        gripper = action[:, 6:]  # [T,1]
        rotation_matrix = convert_rotation(
            rotation_rotvec,
            input_format="axisangle",
            output_format="matrix",
        )  # [T,3,3]
    else:
        raise ValueError(f"Unsupported action space: {action_space}")

    rotation = convert_rotation(
        rotation_matrix,
        input_format="matrix",
        output_format=rotation_space,
    )  # [T,R]
    return torch.cat([translation, rotation, gripper], dim=-1)  # [T,D]


def compute_libero_idle_frames(
    action: torch.Tensor,  # [T,D]
    *,
    action_space: LiberoActionSpace,
    rotation_space: LiberoRotationConvention,
) -> torch.Tensor | None:  # []
    """Count idle frames when the action representation has per-frame motion semantics."""
    if action_space not in ("backward_framewise", "frame_wise_relative"):
        return None
    try:
        action_spec = build_action_spec(Pos(), Rot(rotation_space), Gripper())
        idle_frame_count = compute_idle_frames(action, action_spec)
        return torch.tensor(idle_frame_count, dtype=torch.long)  # []
    except (TypeError, ValueError):
        return None


def _normalizer_filename(
    embodiment_type: str,
    action_space: str,
    rotation_space: str,
) -> str:
    """Return the bundled normalizer filename for a LIBERO action representation."""
    if rotation_space not in _LIBERO_ACTION_DIMS:
        raise ValueError(f"Unsupported rotation_space={rotation_space!r}. Use axisangle/rot6d/rot9d.")
    # Preserve the historical axis-angle normalizer filename; the representation
    # itself follows pose_utils' canonical ``axisangle`` convention.
    rotation_suffix = "3d" if rotation_space == "axisangle" else rotation_space
    # Reuse the exact historical artifact for both names; renaming must not
    # change normalization for existing checkpoints.
    if action_space == "backward_framewise":
        action_space = "frame_wise_relative"
    if embodiment_type == "libero" and action_space == "backward_anchored":
        # Bundled defaults match the 10 FPS, 16-action Lance recipe.
        return f"libero_all_backward_anchored_{rotation_suffix}_10fps_c16.json"
    return f"{embodiment_type}_{action_space.replace('-', '_')}_{rotation_suffix}.json"


def _resolve_action_stats_path(
    action_stats_path: str | None,
    *,
    embodiment_type: str,
    action_space: str,
    rotation_space: LiberoRotationConvention,
) -> Path:
    """Resolve explicit or bundled LIBERO action statistics."""
    if action_stats_path is None:
        stats_path = _NORMALIZERS_DIR / _normalizer_filename(embodiment_type, action_space, rotation_space)
        if stats_path.exists():
            return stats_path
        raise FileNotFoundError(
            f"Could not find bundled LIBERO action stats at {stats_path}. "
            "Pass action_stats_path explicitly or regenerate stats with compute_action_stats.py."
        )

    stats_path = Path(action_stats_path)
    if stats_path.is_absolute():
        if stats_path.exists():
            return stats_path
        raise FileNotFoundError(f"Could not find action_stats_path={action_stats_path!r}.")

    module_dir = Path(__file__).resolve().parent
    candidates = [parent / stats_path for parent in module_dir.parents]
    candidates.extend([_NORMALIZERS_DIR / stats_path.name, module_dir / stats_path.name])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not resolve action_stats_path={action_stats_path!r}; tried: {[str(path) for path in candidates]}"
    )


def load_libero_action_normalizer(
    action_normalization: ActionNormalizationMethod | None,
    *,
    embodiment_type: str,
    action_space: str,
    rotation_space: LiberoRotationConvention,
    apply_forward_clamp: bool,
    action_stats_path: str | None,
) -> ActionNormalizer | None:
    """Load the configured LIBERO action normalizer, if requested."""
    if action_normalization is None:
        return None

    stats_path = _resolve_action_stats_path(
        action_stats_path,
        embodiment_type=embodiment_type,
        action_space=action_space,
        rotation_space=rotation_space,
    )
    normalizer = load_action_normalizer(
        action_normalization,
        stats_path=stats_path,
        apply_forward_clamp=apply_forward_clamp,
        stats_key="global_raw" if action_normalization == "quantile_rot" else "global",
    )
    log.info(f"Loaded LIBERO action stats from {stats_path} with action_normalization={action_normalization}")
    return normalizer
