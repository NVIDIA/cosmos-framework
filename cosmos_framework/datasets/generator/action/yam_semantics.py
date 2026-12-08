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

"""Storage-neutral i2rt YAM training semantics and MuJoCo kinematics.

ABC-130k, XDOF, and MolmoAct2 are the same robot (i2rt YAM) logged into
different containers.  Everything in this module depends only on the two raw
per-frame arrays -- ``state`` (joints) and ``action`` (grippers) -- so the
LeRobot and Lance paths can build byte-identical training actions from their
own storage layers.

Per-dataset variation is carried entirely by the slice pairs:

    * ``arm_joint_slices``  -- (left, right) 6-DoF joint slices in ``state``
    * ``gripper_slices``    -- (left, right) gripper slices in ``action``

ABC/MolmoAct2 store a 14D bimanual layout ``[Lj(6), Lg(1), Rj(6), Rg(1)]``;
XDOF stores 46D ``[L_pose(16), R_pose(16), Lg(1), Rg(1), Lj(6), Rj(6)]``.
Both resolve to the same 20D dual-arm action through these slices.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T

from cosmos_framework.datasets.generator.action.robot_assets import get_action_robot_asset_path
from cosmos_framework.datasets.generator.action.utils.action_spec import (
    ActionSpec,
    Gripper,
    Joint,
    Pos,
    Rot,
    build_action_spec,
)
from cosmos_framework.datasets.generator.action.utils.mujoco_kinematics import IKResult as IKResult
from cosmos_framework.datasets.generator.action.utils.mujoco_kinematics import MujocoArmKinematics
from cosmos_framework.datasets.generator.action.utils.mujoco_kinematics import (
    _rotation_log as _rotation_log,
)
from cosmos_framework.datasets.generator.action.utils.pose_utils import (
    PoseConvention,
    pose_abs_to_abs9d,
    pose_abs_to_rel,
)
from cosmos_framework.datasets.generator.action.yam_dataset_config import YAM_TO_OPENCV

YAM_ARM_JOINT_COUNT: int = 6
YAM_ACTION_DIM_EE_POSE: int = 20
YAM_ACTION_DIM_JOINT_POSE: int = 14
_YAM_MJCF: str = "i2rt_yam.xml"
# The last arm link, matching every other embodiment's end-effector convention. The
# asset also defines ``grasp_site`` (the gripper centre) at +0.1347 m along local z with
# the same orientation; YAM used it until the unification, and XDOF's *logged* EEF is
# still that point. Both sites hang off ``link_6``, so this is a pure translation: the
# rotation is identical and only the position changes. Whichever site is chosen here
# must also be set as ``ee_frame`` in the viewer's ``urdf_loader``, which a contract
# test enforces -- a mismatch renders the arm 13.5 cm off.
_YAM_EE_SITE: str = "tcp_site"
_YAM_ARM_JOINT_NAMES: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

# One arm's FK trajectory: [T,6] joint angles -> [T,4,4] end-effector site poses.
EeSitePoseFn = Callable[[torch.Tensor], np.ndarray]

YAM_IMAGE_CROP_RATIO: float = 0.95


def build_yam_image_augmentor(image_height: int, image_width: int) -> T.Compose:
    """Build the YAM augmentation recipe: the DROID one without hue.

    Hue is dropped deliberately. It forces an RGB->HSV->RGB round trip that
    measured 874 ms of the 967 ms total for one sample (3 views x 17 frames at
    640x480, one worker thread) -- 76% of the whole augmentor, and the reason
    augmentation was switched off for YAM at all. Without it the recipe is ~4x
    cheaper; brightness/contrast/saturation still cover exposure and colour
    intensity, so only robustness to white-balance cast is given up.

    Deliberately NOT pre-downscaling before the crop: measured at 1.07x, because
    YAM's native 640x480 per view already tiles to about the 480-tier target
    (640x640). It would only pay on a source far above the training resolution.

    Kept here rather than as a flag on ``build_droid_image_augmentor`` so DROID
    and LIBERO keep sole ownership of their own recipe.
    """
    return T.Compose(
        [
            T.RandomCrop((int(image_height * YAM_IMAGE_CROP_RATIO), int(image_width * YAM_IMAGE_CROP_RATIO))),
            T.Resize((image_height, image_width), antialias=True),
            T.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5),
        ]
    )


class YAMKinematics(MujocoArmKinematics):
    """i2rt YAM MuJoCo kinematics, both directions: joints <-> ``tcp_site`` pose.

    Both arms share one single-arm model: each arm's joints are solved in that
    arm's own base frame, which is exactly the frame the 20D action is expressed
    in. MuJoCo model/data handles are process-bound, so callers that fork or
    spawn workers must build this lazily in the process that runs it rather than
    inheriting an instance.

    ``ee_site_poses`` is the forward direction, and it is what DEFINES the 20D
    ``ee_pose`` action -- training uses nothing else. ``solve``/``solve_trajectory``
    are its inverse, needed only when serving an ``ee_pose`` checkpoint to a robot
    that takes joint targets, which in practice is every one of them (the ManiSkill
    YAM exposes only ``pd_joint_pos``). They live in one class deliberately: an
    inverse taken against a different model or site returns joints whose FK is not
    the pose that was asked for, so keeping the pair together makes "FK and IK
    agree" a statement about one model rather than two. Same reasoning puts
    ``pose_abs_to_rel`` and ``pose_rel_to_abs`` in one module.

    WHY A HAND-ROLLED SOLVER. MuJoCo ships no kinematics IK. ``mj_inverse`` is
    inverse *dynamics*; ``mujoco.minimize.least_squares`` is a general nonlinear
    least-squares optimizer, and driving it still means supplying the pose residual
    and the site Jacobian -- most of the work here -- after which, measured on this
    model, it was ~10x slower per solve and did not reach tolerance on any of 60
    targets that damped least squares solved. The canonical ready-made option,
    ``dm_control.utils.inverse_kinematics.qpos_from_site_pose``, would pull in
    dm_control for one function and is not installed. What is here instead is ~40
    lines of damped least squares on ``mj_jacSite``, and in the regime it actually
    runs in -- warm-started from the previous solution, targets ~0.02 rad apart --
    it converges on 200/200 sampled targets in 2.8 iterations mean.
    """

    def __init__(self, ee_site: str = _YAM_EE_SITE) -> None:
        """The EE site is a property of the dataset the checkpoint trained on."""
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(get_action_robot_asset_path(_YAM_MJCF)))
        super().__init__(model, ee_site=ee_site, joint_names=_YAM_ARM_JOINT_NAMES, base_body="arm")


def build_yam_action_spec(action_space: str) -> ActionSpec:
    """Declare the YAM action layout so both storage paths score idle frames alike."""
    if action_space == "joint_pose":
        return build_action_spec(
            Joint(n=YAM_ARM_JOINT_COUNT, prefix="left"),
            Gripper(prefix="left"),
            Joint(n=YAM_ARM_JOINT_COUNT, prefix="right"),
            Gripper(prefix="right"),
        )
    return build_action_spec(
        Pos(prefix="left"),
        Rot("rot6d", prefix="left"),
        Gripper(prefix="left"),
        Pos(prefix="right"),
        Rot("rot6d", prefix="right"),
        Gripper(prefix="right"),
    )


def yam_normalizer_filename(action_space: str, pose_convention: str) -> str:
    """Return the shared normalizer filename used by all YAM loaders.

    ABC / MolmoAct2 / XDOF are the same robot and share one set of stats, so the bundled
    names are not per embodiment -- unlike the ``<embodiment_type>_...`` default in
    :meth:`BaseActionLeRobotDataset._normalizer_filename`, which the three YAM classes
    cannot use because they must keep distinct ``_embodiment_type`` values for domain
    routing. Lives here so the LeRobot and Lance paths normalize with the same file.
    """
    if action_space == "joint_pose":
        return f"yam_joint_pose_{pose_convention}.json"
    return f"yam_ee_{pose_convention}_rot6d.json"


def _as_tensor(values: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Accept either storage layer's per-frame array as a float tensor."""
    if isinstance(values, torch.Tensor):
        return values
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


def build_yam_action(
    state: torch.Tensor | np.ndarray,  # [T+1,S]
    raw_action: torch.Tensor | np.ndarray,  # [T,S] or [T+1,S]
    *,
    arm_joint_slices: tuple[slice, slice],
    gripper_slices: tuple[slice, slice],
    chunk_length: int,
    action_space: str,
    pose_convention: str,
    ee_site_poses: EeSitePoseFn,
    to_opencv: np.ndarray = YAM_TO_OPENCV,
    use_state: bool = False,
    dataset_name: str = "YAM",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build the shared i2rt YAM dual-arm action contract.

    Arm joints always come from ``state``; grippers always come from ``raw_action``.
    Both are tail-sliced to ``chunk_length`` so callers may pass either ``T`` or
    ``T+1`` gripper rows.

    Returns:
        ``(action, extras)``. For ``action_space="ee_pose"`` the action is
        ``[T,20]`` (or ``[T+1,20]`` with ``use_state``, whose extra leading row is the
        frame-0 absolute pose) and ``extras`` carries
        ``initial_pose_left``/``initial_pose_right`` for the viewer. For
        ``action_space="joint_pose"`` the action is ``[T,14]`` (or ``[T+1,14]`` with
        ``use_state``) and ``extras`` is empty.
    """
    if action_space not in ("ee_pose", "joint_pose"):
        raise ValueError(f"Unsupported action_space={action_space!r}")
    if action_space == "joint_pose" and pose_convention != "absolute":
        raise ValueError(f"joint_pose currently supports only pose_convention='absolute', got {pose_convention!r}")
    # ee_pose + use_state is allowed under every convention. The conditioning row is the
    # frame-0 ABSOLUTE pose even when the action rows are relative: under a relative
    # convention frame 0 is the anchor, so a row in the action space would be the identity
    # and carry no proprio at all. Mixing the two spaces in one tensor is deliberate --
    # "where the arm is" plus "how it should move" -- see the note at the prepend.

    state_t = _as_tensor(state)
    action_t = _as_tensor(raw_action)
    left_slice, right_slice = arm_joint_slices
    left_grip_slice, right_grip_slice = gripper_slices
    # Slice stops differ per dataset (XDOF joints end at 46, grippers at 34), so
    # derive each minimum width separately.
    min_state = max(left_slice.stop, right_slice.stop)
    min_action = max(left_grip_slice.stop, right_grip_slice.stop)
    if state_t.shape[-1] < min_state or action_t.shape[-1] < min_action:
        raise ValueError(
            f"{dataset_name} needs state >= {min_state} and action >= {min_action} dims, "
            f"got state={state_t.shape[-1]} and action={action_t.shape[-1]}."
        )
    left_gripper = action_t[:, left_grip_slice].numpy().astype(np.float32)  # [T,1]
    right_gripper = action_t[:, right_grip_slice].numpy().astype(np.float32)  # [T,1]

    if action_space == "joint_pose":
        # Absolute 14D joints [Lj(6), Lg(1), Rj(6), Rg(1)] straight from the
        # state (drop frame 0, like ee_pose) -- no FK.
        left_joints = state_t[:, left_slice].numpy().astype(np.float32)[-chunk_length:]  # [T,6]
        right_joints = state_t[:, right_slice].numpy().astype(np.float32)[-chunk_length:]  # [T,6]
        action = np.concatenate(  # [T,14]
            [left_joints, left_gripper[-chunk_length:], right_joints, right_gripper[-chunk_length:]],
            axis=-1,
        ).astype(np.float32)
        if use_state:
            # Prepend the frame-0 proprio as a conditioning row (grippers from the
            # *state* column), so the sequence planner marks row 0 as a given/condition
            # token. This makes the action [T+1,14] while the action *steps* stay T;
            # it says nothing about the video length, which the caller sets separately
            # via video_subsample_factor (the shipped recipe pairs 33 action rows with
            # 17 video frames).
            initial_state = np.concatenate(  # [1,14]
                [
                    state_t[0, left_slice].numpy(),
                    state_t[0, left_grip_slice].numpy(),
                    state_t[0, right_slice].numpy(),
                    state_t[0, right_grip_slice].numpy(),
                ],
                axis=-1,
            ).astype(np.float32)[None]
            action = np.concatenate([initial_state, action], axis=0)  # [T+1,14]
        return torch.from_numpy(action).float(), {}  # [T(+1),14]

    # -- ee_pose: MuJoCo FK to the end-effector site + OpenCV correction --
    left_abs = ee_site_poses(state_t[:, left_slice])  # [T+1,4,4]
    right_abs = ee_site_poses(state_t[:, right_slice])  # [T+1,4,4]
    # OpenCV-correct the rotation on the full [T+1] trajectory before the rel/abs
    # conversion AND before ``initial_pose_*`` is captured, so the action and the
    # viewer's initial pose share one frame (mirrors DROID). Position unchanged.
    rot_to_opencv = to_opencv.astype(left_abs.dtype)  # [3,3]
    left_abs[:, :3, :3] = left_abs[:, :3, :3] @ rot_to_opencv  # [T+1,3,3]
    right_abs[:, :3, :3] = right_abs[:, :3, :3] @ rot_to_opencv  # [T+1,3,3]

    if pose_convention == "absolute":
        left_pose = pose_abs_to_abs9d(left_abs)[-chunk_length:]  # [T,9]
        right_pose = pose_abs_to_abs9d(right_abs)[-chunk_length:]  # [T,9]
    else:  # backward_anchored / backward_framewise
        relative_convention = cast(PoseConvention, pose_convention)
        left_pose = pose_abs_to_rel(left_abs, rotation_format="rot6d", pose_convention=relative_convention)[
            -chunk_length:
        ]  # [T,9]
        right_pose = pose_abs_to_rel(right_abs, rotation_format="rot6d", pose_convention=relative_convention)[
            -chunk_length:
        ]  # [T,9]

    action = np.concatenate(  # [T,20]
        [left_pose, left_gripper[-chunk_length:], right_pose, right_gripper[-chunk_length:]],
        axis=-1,
    ).astype(np.float32)
    if use_state:
        # Frame 0 prepended as a conditioning row, mirroring the joint_pose branch, so the
        # sequence planner marks row 0 a given token: action becomes [T+1,20] while the
        # action *steps* stay T. Grippers come from the *state* column, as for joint_pose.
        #
        # The row is ABSOLUTE regardless of pose_convention. Under backward_anchored /
        # backward_framewise the action rows are relative to frame 0, so an in-space row
        # would be the identity for every sample; absolute is the only encoding that says
        # where the arm actually starts.
        #
        # Consequence to know: one normalizer is applied to the whole tensor downstream, so
        # under a relative convention row 0 is scaled by delta statistics. asinh is
        # monotonic, so the row stays informative rather than saturating flat, but it is
        # compressed relative to the action rows. Separate stats for row 0 would need the
        # normalizer to become row-aware, which it is not today.
        #
        # pose_abs_to_abs9d drops its leading frame to stay step-aligned with the relative
        # conversion, so frame 0 is fed twice to get frame 0 back out.
        initial_pose = np.concatenate(  # [1,20]
            [
                pose_abs_to_abs9d(left_abs[[0, 0]])[0],  # [9]
                state_t[0, left_grip_slice].numpy(),  # [1]
                pose_abs_to_abs9d(right_abs[[0, 0]])[0],  # [9]
                state_t[0, right_grip_slice].numpy(),  # [1]
            ],
            axis=-1,
        ).astype(np.float32)[None]
        action = np.concatenate([initial_pose, action], axis=0)  # [T+1,20]
    extras = {
        "initial_pose_left": torch.from_numpy(left_abs[0].copy()).float(),  # [4,4]
        "initial_pose_right": torch.from_numpy(right_abs[0].copy()).float(),  # [4,4]
    }
    return torch.from_numpy(action).float(), extras  # [T,20] or [T+1,20] with use_state


def compose_yam_concat_view(
    top: torch.Tensor,  # [T,C,H,W]
    left: torch.Tensor,  # [T,C,H,W]
    right: torch.Tensor,  # [T,C,H,W]
) -> torch.Tensor:  # [T,C,3H/2,W]
    """Tile the three YAM cameras into the shared ``concat_view`` layout.

    Layout (per frame)::

        ┌──────────────┐
        │    top       │   (H, W)
        ├───────┬──────┤
        │ left  │ right│   (H/2, W/2) each
        └───────┴──────┘

    Left and right exterior cameras are downscaled by 2x so that they tile to
    the same width as the top view. The output height is 3H/2.
    """
    _, _, h_top, w_top = top.shape
    half_h, half_w = h_top // 2, w_top // 2
    left = F.interpolate(left, size=(half_h, half_w), mode="bilinear", align_corners=False)
    right = F.interpolate(right, size=(half_h, half_w), mode="bilinear", align_corners=False)
    bottom = torch.cat([left, right], dim=-1)
    return torch.cat([top, bottom], dim=-2)
