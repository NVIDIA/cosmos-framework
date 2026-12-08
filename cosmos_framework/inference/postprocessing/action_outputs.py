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

"""Output side of the standalone action modes: receipt content and the two ``--debug`` dump payloads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

# legacy: packages/cosmos3/cosmos3/action.py:get_action_sample_data
_ACTION_SAMPLE_DATA_KEYS = (
    "action",
    "raw_action_dim",
    "action_processing_record",
    "mode",
    "ai_caption",
    "prompt",
    "conditioning_fps",
    "image_size",
    "domain_id",
    "sequence_plan",
)


def action_content(action: torch.Tensor) -> list[list[float]]:
    """``content["action"]`` of the sample receipt for an externalized ``[T, D_raw]`` action."""
    return action.detach().cpu().tolist()


def action_output_payload(action: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """The ``action`` entry of the ``--debug`` ``output.*`` dump; empty when the output carried no action."""
    return {} if action is None else {"action": action}


def action_receipt_content(action: torch.Tensor | None) -> dict[str, Any]:
    """The receipt ``content``: ``{"action": ...}`` when the output carried an action, ``{}`` otherwise."""
    return {} if action is None else {"action": action_content(action)}


def split_generated(
    generated: list[torch.Tensor] | dict[str, list[torch.Tensor]],
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """The executor's result as ``(vision, action)`` lists; ``action`` is ``None`` unless the dict carries one."""
    if isinstance(generated, dict):
        return list(generated["vision"]), (list(generated["action"]) if "action" in generated else None)
    return list(generated), None


def action_output(actions: list[torch.Tensor] | None, index: int) -> torch.Tensor | None:
    """Remove only a batch axis from ``[1,T,D]``; preserve the time axis of an externalized ``[T,D]`` action."""
    if actions is None:
        return None
    action = actions[index]  # [T,D] or [1,T,D]
    return action.squeeze(0) if action.ndim == 3 else action  # [T,D]


def save_action_sample_data(batch: dict[str, Any], output_dir: Path, input_video_key: str = "video") -> list[Path]:
    """Write the ``--debug`` ``sample_data.*`` dump of an action sample."""
    from cosmos_framework.inference.postprocessing.debug_data import save_data

    return save_data(
        action_sample_data(batch, input_video_key=input_video_key), output_dir=output_dir, output_name="sample_data"
    )


def action_sample_data(batch: dict[str, Any], *, input_video_key: str = "video") -> dict[str, Any]:
    """The ``get_action_sample_data`` batch in the legacy key order, required to carry exactly the legacy keys."""
    expected = (input_video_key, *_ACTION_SAMPLE_DATA_KEYS)
    missing = [key for key in expected if key not in batch]
    extra = [key for key in batch if key not in expected]
    if missing or extra:
        raise ValueError(
            f"action sample_data must carry exactly the legacy batch keys {list(expected)}; "
            f"missing {missing}, unexpected {extra}"
        )
    return {key: batch[key] for key in expected}


def output_dump_payload(vision: torch.Tensor, action: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """The ``--debug`` ``output`` dump of one sample: the guardrailed ``vision`` plus the action when present."""
    return {"vision": vision, **action_output_payload(action)}
