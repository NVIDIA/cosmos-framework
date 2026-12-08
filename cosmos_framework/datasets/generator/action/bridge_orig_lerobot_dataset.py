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

# * https://github.com/2toinf/X-VLA/blob/30090f81cf91b15da73af234ce2b098fe20590f8/datasets/domain_handler/simulations.py#L70-L93
# * https://github.com/2toinf/X-VLA/issues/11
# * https://github.com/2toinf/X-VLA/issues/33
# * https://github.com/2toinf/X-VLA/issues/67
#

# uses identity stats (q01=-1, q99=1) on the 6D rotation dims 3..8, while
# ``"quantile_rot"`` uses the raw stats and normalizes those columns too.

from typing import Any

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

from cosmos_framework.datasets.generator.action.bridge_orig_semantics import (
    build_bridge_action,
)
from cosmos_framework.datasets.generator.action.cosmos3_action_lerobot import (
    ActionNormalization,
    ActionSpec,
    BaseActionLeRobotDataset,
    Gripper,
    Pos,
    Rot,
    build_action_spec,
)
from cosmos_framework.datasets.generator.action.training_view_keys import BRIDGE_IMAGE_VIEW
from cosmos_framework.datasets.generator.action.utils.pose_utils import (
    PoseConvention,
)
from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
    single_arm_pose_mapping,
)
from cosmos_framework.datasets.generator.action.utils.viewpoint_utils import Viewpoint
from cosmos_framework.runtime.logging import log


class BridgeOrigLeRobotDataset(BaseActionLeRobotDataset):
    """ """

    def __init__(
        self,
        root: str,
        fps: float = 5.0,
        chunk_length: int = 16,
        split_seed: int = 42,
        split_val_ratio: float = 0.05,
        split: str = "train",
        mode: str = "wam",
        pose_convention: PoseConvention = "backward_framewise",
        action_normalization: ActionNormalization | None = None,
        apply_forward_clamp: bool = False,
        viewpoint: Viewpoint = "ego_view",
        enable_fast_init: bool = False,
    ) -> None:
        """ """
        super().__init__(
            fps=fps,
            chunk_length=chunk_length,
            split_seed=split_seed,
            split_val_ratio=split_val_ratio,
            split=split,
            mode=mode,
            embodiment_type="bridge_orig_lerobot",
            viewpoint=viewpoint,
            pose_convention=pose_convention,
            rotation_format="rot6d",
            action_normalization=action_normalization,
            apply_forward_clamp=apply_forward_clamp,
            tolerance_s=1e-4,
            enable_fast_init=enable_fast_init,
        )
        self._all_shard_roots = [root]

        self._delta_timestamps = {
            BRIDGE_IMAGE_VIEW: [i * self._dt for i in range(0, self._chunk_length + 1)],
            "observation.state": [i * self._dt for i in range(0, self._chunk_length + 1)],
            "action": [i * self._dt for i in range(0, self._chunk_length)],
        }

    # ------------------------------------------------------------------
    # Action computation
    # ------------------------------------------------------------------

    def _compute_absolute_action(self, sample: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Absolute action from state + gripper from action.

        EEF xyz+rotation come from observation.state[1:]; gripper from action[:, 6].

        Returns:
            (action_tensor, initial_pose) — initial_pose is the first-frame
            absolute EE pose (4×4, in the corrected OpenCV frame).
        """
        return build_bridge_action(
            sample["observation.state"],  # [T+1,S]
            sample["action"][:, [6]],  # [T,1]
            pose_convention="absolute",
        )  # [T,10], [4,4]

    def _compute_relative_pose_action(self, sample: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Relative pose action using the configured backward convention.

        ``backward_framewise`` uses ``T_curr^{-1} @ T_next``;
        ``backward_anchored`` uses ``T_0^{-1} @ T_next``.

        Returns:
            (action_tensor, initial_pose) — initial_pose is the first-frame
            absolute EE pose (4×4, in the corrected OpenCV frame).
        """
        return build_bridge_action(
            sample["observation.state"],  # [T+1,S]
            sample["action"][:, [6]],  # [T,1]
            pose_convention=self._pose_convention,
        )  # [T,10], [4,4]

    # ------------------------------------------------------------------
    # Normalization is handled by BaseActionLeRobotDataset.
    # Stats are loaded from:
    #   cosmos_framework/datasets/generator/action/normalizers/
    #       bridge_orig_lerobot_<pose_convention>_<rotation_format>.json
    # Regenerate via ``compute_action_stats.py`` + ``debug/stats_all.sh``.
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Episode filtering
    # ------------------------------------------------------------------
    def _filter_valid_episodes(self, meta: LeRobotDatasetMetadata, episode_ids: list[int]) -> list[int]:
        """Drop episodes whose ``tasks`` metadata is empty/whitespace.

        Narrower than the offline
        ``cosmos_framework/datasets/generator/action/utils/filter_bridge_dataset.py``
        (which also flags gibberish/question/non-English/patterns via
        ``classify_task``).
        """
        kept: list[int] = []
        dropped = 0
        for ep_id in episode_ids:
            ep = meta.episodes[ep_id]
            tasks = ep.get("tasks", [])
            if isinstance(tasks, str):
                tasks = [tasks]
            has_prompt = any(t and str(t).strip() for t in (tasks or []))
            if has_prompt:
                kept.append(ep_id)
            else:
                dropped += 1
        if dropped:
            log.info(f"BridgeOrigLeRobotDataset: dropped {dropped} / {len(episode_ids)} episodes with empty prompt")
        return kept

    # ------------------------------------------------------------------
    # __getitem__
    # ------------------------------------------------------------------

    def _build_action_spec(self) -> ActionSpec:
        """Bridge: 10D = ``[Pos, Rot6d, Gripper]``."""
        return build_action_spec(Pos(), Rot("rot6d"), Gripper())

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """ """
        mode, _, _, sample = self._fetch_sample(idx)

        ai_caption = sample["task"]

        video = sample[BRIDGE_IMAGE_VIEW]  # [T,C,H,W]
        if self._pose_convention == "absolute":
            action, initial_pose = self._compute_absolute_action(sample)
        elif self._pose_convention in {
            "backward_framewise",
            "backward_anchored",
            "backward_chunk_anchored_8f",
            "backward_chunk_anchored_16f",
        }:
            action, initial_pose = self._compute_relative_pose_action(sample)
        else:
            raise ValueError(f"Unknown pose_convention: {self._pose_convention}")

        return self._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, initial_pose=initial_pose
        )

    def get_unified_action_mapping(self):
        """Declare native 10D single-right-arm semantics for ``unified_v1``."""
        return single_arm_pose_mapping()

    @property
    def action_dim(self) -> int:
        """Action dimensionality: position(3) + 6D rotation(6) + gripper(1) = 10."""
        return 10
