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


import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean


def expand_like(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # x: [...], target: [...], returns [...,1]
    """Expands the input tensor `x` to have the same
    number of dimensions as the `target` tensor.

    Pads `x` with singleton dimensions on the end.

    # Example

    ```
    x = torch.ones(5)
    target = torch.ones(5, 10, 30, 1, 10)

    x = expand_like(x, target)
    print(x.shape) # <- [5, 1, 1, 1, 1]
    ```

    Args:
        x (torch.Tensor): The input tensor to expand.
        target (torch.Tensor): The target tensor whose shape length
            will be matched.

    Returns:
        torch.Tensor: The expanded tensor `x` with trailing singleton
            dimensions.
    """
    x = torch.atleast_1d(x)  # [N,...]
    while len(x.shape) < len(target.shape):
        x = x[..., None]  # [N,...,1]
    return x


class ARActionBatchOps:
    """Source-only action metadata operations used by causal rollout packing."""

    @staticmethod
    def _first_action_domain_id(gen_data_clean: GenerationDataClean) -> torch.Tensor | None:
        """Return the first sample's scalar or framewise action-domain IDs."""
        action_domain_id = getattr(gen_data_clean, "action_domain_id", None)
        if action_domain_id is None or len(action_domain_id) == 0:
            return None
        return action_domain_id[0]  # [T_action], [1], or []

    @staticmethod
    def _slice_action_domain_id(
        action_domain_id: torch.Tensor | None,
        start: int,
        end: int,
    ) -> torch.Tensor | None:
        """Return scalar metadata unchanged or slice framewise IDs for one AR unit."""
        if action_domain_id is None:
            return None
        flat_domain_id = torch.as_tensor(action_domain_id, dtype=torch.long).reshape(-1)
        if flat_domain_id.numel() == 0:
            return None
        if flat_domain_id.numel() == 1:
            return flat_domain_id
        if not 0 <= start < end <= flat_domain_id.numel():
            raise ValueError(
                "Framewise action-domain IDs do not cover the requested AR action-token range: "
                f"range=[{start},{end}), available={flat_domain_id.numel()}."
            )
        return flat_domain_id[start:end]

    @staticmethod
    def _null_action_domain_id(action_domain_id: torch.Tensor | None) -> torch.Tensor | None:
        """Use the first real action's domain for the initial null-action supertoken."""
        if action_domain_id is None:
            return None
        flat_domain_id = torch.as_tensor(action_domain_id, dtype=torch.long).reshape(-1)
        return flat_domain_id[:1] if flat_domain_id.numel() > 0 else None

    @staticmethod
    def _first_raw_action_dim(gen_data_clean: GenerationDataClean) -> torch.Tensor | None:
        """Return the first raw action width for batch-size-one AR packing."""
        raw_action_dims = getattr(gen_data_clean, "raw_action_dim", None)
        if raw_action_dims is None or len(raw_action_dims) == 0:
            return None
        raw_action_dim = raw_action_dims[0]
        return raw_action_dim if raw_action_dim is not None else None  # [] or None
