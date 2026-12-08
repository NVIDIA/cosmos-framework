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

"""Standalone action request-to-batch conversion (forward_dynamics / inverse_dynamics / wam).

The request->batch units of ``datasets/action/utils`` (domain table, action padding / processing record, the JSON prompt
formatter, geometry padding and the mode->plan builder) are the retained implementations (Area A, tracked change note 78380552:
``datasets/action/**`` stays, inference reuses it, no second owner). They are imported function-locally by their retained
spelling (SPEC I-4d entries in ``checks/refactor_rules.toml``): the installed-wheel probe imports this module without the
legacy trees, and until the assembly rewrite to ``cosmos_framework.datasets.generator.*`` the action path needs the repository root on
``sys.path`` (a wheel-installed route cannot run action inference before cutover; declared cost of the reuse).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.preprocessing.images import read_media_frames
from cosmos_framework.inference.preprocessing.omni_requests import (
    DEFAULT_CONDITION_FRAME_INDEXES_VISION,
    ConditionVisionMode,
    ModelMode,
    OmniSampleArgs,
)

# format_prompt_as_json: legacy reads it only on the action arm (T action.py:247-275 _format_prompt); RF-032-3 D5 revised
# 2026-10-30 (F7): the Bimanual recipe runs the plain caption.
ACTION_REQUEST_FIELDS = frozenset(
    {
        "action_path",
        "domain_name",
        "raw_action_dim",
        "view_point",
        "format_prompt_as_json",
        # Public spellings of num_frames / resolution on action requests (OmniSampleOverrides maps them).
        "action_chunk_size",
        "image_size",
    }
)


def action_request_conditioning(condition_vision_mode: ConditionVisionMode | None) -> list[int]:
    """The default ``condition_frame_indexes_vision`` an action request admits for its ``vision_path`` kind."""
    if condition_vision_mode is None:
        return []
    return list(DEFAULT_CONDITION_FRAME_INDEXES_VISION[condition_vision_mode])


@dataclasses.dataclass(frozen=True)
class LoadedActionCondition:
    """Model-ready action values and their scalar or framewise domain routing (T ``cosmos3/action.py:39-45``)."""

    action: torch.Tensor  # [T,D_model]
    raw_action_dim: int
    domain_id: torch.Tensor  # [] or [T]


@dataclasses.dataclass(frozen=True)
class ActionSampleInputs:
    batch: dict[str, Any]
    input_video_key: str
    height: int
    width: int
    num_frames: int
    prompt_data: dict[str, Any]


def action_sample_inputs(sample: OmniSampleArgs, settings: Any, prompt_port: Any, *, device: Any) -> ActionSampleInputs:
    """The action batch of one sample with the generation geometry and the caption handed to the model."""
    if sample.vision_path is None:
        raise ValueError(f"'vision_path' is required for model_mode={sample.model_mode.value!r}.")
    max_action_dim = settings.get("max_action_dim")
    if max_action_dim is None:
        raise ValueError("The model settings must declare max_action_dim for action-conditioned inference.")
    input_video_key = settings.get("input_video_key") or "video"
    resolution, action_chunk_size = _get_action_resolution_and_chunk_size(sample)
    batch = get_action_sample_data(
        model_config=SimpleNamespace(input_video_key=input_video_key),
        batch_size=1,
        prompt=sample.prompt,
        vision_path=Path(sample.vision_path),
        model_mode=sample.model_mode,
        action_path=Path(sample.action_path) if sample.action_path is not None else None,
        domain_name=sample.domain_name,
        raw_action_dim=sample.raw_action_dim,
        view_point=sample.view_point,
        format_prompt_as_json=bool(sample.format_prompt_as_json),
        resolution=resolution,
        action_chunk_size=action_chunk_size,
        max_action_dim=int(max_action_dim),
        fps=sample.fps,
        device=device,
    )
    height, width = content_geometry(batch["image_size"], int(settings.tokenizer.spatial_compression_factor))
    return ActionSampleInputs(
        batch=batch,
        input_video_key=input_video_key,
        height=height,
        width=width,
        num_frames=1 if sample.model_mode == ModelMode.POLICY else action_chunk_size + 1,
        prompt_data={prompt_port.input_caption_key: [batch["ai_caption"][0]]},
    )


def content_geometry(image_size: torch.Tensor, spatial: int) -> tuple[int, int]:
    """Pixel height / width of the generated content: the original latent crop ``max(orig // spatial, 1)`` in pixels."""
    sizes = image_size.reshape(-1)
    orig_h, orig_w = int(sizes[2].item()), int(sizes[3].item())
    return max(orig_h // spatial, 1) * spatial, max(orig_w // spatial, 1) * spatial


def _get_action_resolution_and_chunk_size(sample_args: OmniSampleArgs) -> tuple[str, int]:
    if sample_args.resolution is None:
        raise ValueError("'resolution' is required for action-conditioned inference.")
    if sample_args.num_frames < 2:
        raise ValueError("'num_frames' must be >= 2 for action-conditioned inference.")
    return sample_args.resolution, sample_args.num_frames - 1


def _resolve_raw_action_dim(domain_name: str, raw_action_dim: int | None) -> int:
    from cosmos_framework.datasets.generator.action.utils.domain_utils import (
        EMBODIMENT_TO_DOMAIN_ID,
        EMBODIMENT_TO_RAW_ACTION_DIM,
    )

    if domain_name not in EMBODIMENT_TO_DOMAIN_ID:
        raise ValueError(f"invalid domain_name {domain_name!r}; expected one of {sorted(EMBODIMENT_TO_DOMAIN_ID)}")
    domain_raw_action_dim = EMBODIMENT_TO_RAW_ACTION_DIM.get(domain_name)
    if domain_raw_action_dim is None:
        if raw_action_dim is None:
            raise ValueError(
                f"raw_action_dim is required for variable-width domain_name={domain_name!r}; "
                f"fixed-width domains: {sorted(EMBODIMENT_TO_RAW_ACTION_DIM)}"
            )
        return raw_action_dim

    if raw_action_dim is not None and raw_action_dim != domain_raw_action_dim:
        raise ValueError(
            f"raw_action_dim ({raw_action_dim}) does not match domain_name={domain_name!r} "
            f"dimension ({domain_raw_action_dim})"
        )
    return domain_raw_action_dim


def _load_actions(
    action_path: Path | str | None,
    model_mode: ModelMode,
    action_chunk_size: int,
    max_action_dim: int,
    raw_action_dim: int | None,
    domain_name: str,
) -> LoadedActionCondition:
    """Load a legacy single-domain or normalized unified mixed-domain action condition (T ``cosmos3/action.py:67-180``).

    Legacy JSON is a bare ``[T,D_native]`` array and uses the sample's scalar ``domain_name``.  Mixed-domain JSON is an
    object with this schema::

        {
          "action_space": "normalized_unified_v1",
          "action": [[... 59 values ...], ...],
          "domain_names": ["agibotworld", ..., "camera_pose", ...]
        }

    ``normalized_unified_v1`` means the caller has applied the same canonical normalization and per-row validity masking
    as training.  This inference adapter only validates, pads, and preserves scalar or framewise routing metadata; the
    existing model performs domain-specific projection token by token.  Producers of mixed pose actions must encode the
    *complete final absolute trajectory* before masking per-domain slots (a camera-domain row hides the robot channels
    but its robot pose must still exist internally when computing chunk-anchored relative actions; never splice
    independently encoded relative-pose blocks merely because a domain transition is present).
    """
    from cosmos_framework.datasets.generator.action.utils.action_processing import (
        pad_action_to_max_dim,
    )
    from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
    from cosmos_framework.datasets.generator.action.utils.unified_action_schema import (
        UNIFIED_ACTION_DIM,
    )

    match model_mode:
        case ModelMode.FORWARD_DYNAMICS:
            assert action_path is not None, "action_path is required for forward_dynamics mode"
            p = Path(str(action_path))
            payload = json.loads(p.read_text())
            structured_payload = isinstance(payload, dict)
            if structured_payload:
                action_space = payload.get("action_space")
                if action_space != "normalized_unified_v1":
                    raise ValueError(
                        f"Structured action payload at {p} requires "
                        f"action_space='normalized_unified_v1', got {action_space!r}"
                    )
                if "action" not in payload or "domain_names" not in payload:
                    raise ValueError(f"Structured action payload at {p} requires 'action' and 'domain_names'.")
                raw = torch.tensor(payload["action"], dtype=torch.float32)  # [T,59]
                if raw.ndim != 2 or raw.shape[-1] != UNIFIED_ACTION_DIM:
                    raise ValueError(
                        f"normalized_unified_v1 action at {p} must have shape [T,{UNIFIED_ACTION_DIM}], "
                        f"got {tuple(raw.shape)}"
                    )
                if raw_action_dim is not None and raw_action_dim != UNIFIED_ACTION_DIM:
                    raise ValueError(
                        f"raw_action_dim ({raw_action_dim}) does not match normalized_unified_v1 width "
                        f"({UNIFIED_ACTION_DIM})"
                    )
                domain_names = payload["domain_names"]
                if isinstance(domain_names, str):
                    # The public contract allows one scalar name for every row.
                    domain_names = [domain_names]
                if not isinstance(domain_names, list) or len(domain_names) not in (1, raw.shape[0]):
                    length = len(domain_names) if isinstance(domain_names, list) else None
                    raise ValueError(
                        f"domain_names at {p} must contain one scalar name or one name per action row; "
                        f"got {length} names for {raw.shape[0]} rows"
                    )
                if not all(isinstance(name, str) for name in domain_names):
                    raise ValueError(f"domain_names at {p} must contain only strings.")
                resolved_domain_ids = torch.tensor(
                    [get_domain_id(name.lower().strip()) for name in domain_names], dtype=torch.long
                )
                domain_id = resolved_domain_ids[0] if resolved_domain_ids.numel() == 1 else resolved_domain_ids
                camera_rows = domain_id.reshape(-1).eq(get_domain_id("camera_pose"))
                if camera_rows.numel() == 1:
                    camera_rows = camera_rows.expand(raw.shape[0])
                if bool(camera_rows.any()) and bool(torch.count_nonzero(raw[camera_rows, 9:])):
                    raise ValueError(
                        f"normalized_unified_v1 camera rows at {p} must have zeroed non-camera slots [9:59]."
                    )
                resolved_raw_action_dim = UNIFIED_ACTION_DIM
            else:
                resolved_raw_action_dim = _resolve_raw_action_dim(domain_name, raw_action_dim)
                raw = torch.tensor(payload, dtype=torch.float32)  # [T,D_raw]
                domain_id = torch.tensor(get_domain_id(domain_name), dtype=torch.long)  # []
            if raw.ndim != 2:
                raise ValueError(f"Action payload at {p} must have shape [T,D], got {tuple(raw.shape)}")
            raw_dim = int(raw.shape[-1])
            if raw_dim != resolved_raw_action_dim:
                raise ValueError(
                    f"Raw action dimension from file ({raw_dim}) does not match expected dimension "
                    f"({resolved_raw_action_dim})"
                )
            if structured_payload and raw.shape[0] != action_chunk_size:
                raise ValueError(
                    f"Action payload at {p} has {raw.shape[0]} rows, but num_frames requires "
                    f"{action_chunk_size} action rows."
                )
            if not bool(torch.isfinite(raw).all()):
                raise ValueError(f"Action payload at {p} contains NaN or Inf.")
            return LoadedActionCondition(
                action=pad_action_to_max_dim(raw, max_action_dim),  # [T,D_model]
                raw_action_dim=resolved_raw_action_dim,
                domain_id=domain_id,
            )
        case ModelMode.WAM | ModelMode.INVERSE_DYNAMICS | ModelMode.POLICY:
            resolved_raw_action_dim = _resolve_raw_action_dim(domain_name, raw_action_dim)
            return LoadedActionCondition(
                action=torch.zeros(action_chunk_size, max_action_dim, dtype=torch.float32),  # [T,D_model]
                raw_action_dim=resolved_raw_action_dim,
                domain_id=torch.tensor(get_domain_id(domain_name), dtype=torch.long),  # []
            )
        case _:
            raise ValueError(f"Unsupported action model_mode: {model_mode}")


def _format_prompt(
    prompt: str,
    view_point: str,
    video: torch.Tensor,  # [C,T,H,W]
    action: torch.Tensor,  # [T,D_model]
    fps: torch.Tensor,  # []
    image_size: torch.Tensor,  # [2]
    *,
    format_prompt_as_json: bool,
) -> str:
    """Match either the structured or plain-caption training prompt path (T action.py:247-275)."""
    if not format_prompt_as_json:
        return prompt

    from cosmos_framework.datasets.generator.action.utils.json_formatter import (
        ActionPromptJsonFormatter,
    )

    data_dict = {
        "viewpoint": view_point,
        "ai_caption": prompt.strip(),
        "video": video,
        "action": action,
        "conditioning_fps": fps,
        "image_size": image_size,
    }
    prompt_json_formatter = ActionPromptJsonFormatter()
    ai_caption = prompt_json_formatter(data_dict)[prompt_json_formatter.caption_key]
    # The formatter yields the structured caption as a dict; training tokenizes its JSON string
    # (datasets/augmentors/text_tokenizer.py: ``json.dumps(caption)``), and the reasoner chat
    # templates render a dict user turn empty, so the string has to be built here.
    if isinstance(ai_caption, dict):
        ai_caption = json.dumps(ai_caption)
    return ai_caption


def build_action_batch(
    *,
    video: torch.Tensor,  # [C,T,H,W]
    action: torch.Tensor,  # [T,D_model]
    raw_action_dim: int,
    prompt: str,
    view_point: str,
    domain_name: str,
    domain_id: torch.Tensor | None = None,
    model_mode: ModelMode,
    action_chunk_size: int,
    fps: int,
    resolution: str | None = None,
    format_prompt_as_json: bool = True,
    input_video_key: str,
    batch_size: int = 1,
    device: Any = "cuda",
) -> dict:
    """Build an Action data batch from pre-loaded video and action tensors."""
    from cosmos_framework.data.generator.processors.data_utils import get_vision_data_resolution
    from cosmos_framework.datasets.generator.action.utils.action_processing import (
        ActionProcessingRecord,
        make_batched_action_processing_fields,
    )
    from cosmos_framework.datasets.generator.action.utils.domain_utils import get_domain_id
    from cosmos_framework.datasets.generator.action.utils.transforms import (
        build_sequence_plan_from_mode,
        find_closest_target_size,
        reflection_pad_to_target,
    )

    target_frames = action_chunk_size + 1
    _, num_frames, h, w = video.shape

    if num_frames < target_frames:
        pad = video[:, -1:].repeat(1, target_frames - num_frames, 1, 1)  # [C,T_pad,H,W]
        video = torch.cat([video, pad], dim=1)  # [C,target_frames,H,W]
    elif num_frames > target_frames:
        video = video[:, :target_frames]  # [C,target_frames,H,W]

    if resolution is None:
        resolution = get_vision_data_resolution((h, w))

    target_w, target_h = find_closest_target_size(h, w, resolution)
    pad_dict: dict[str, Any] = {"video": video}
    reflection_pad_to_target(pad_dict, ["video"], keep_aspect_ratio=True, target_w=target_w, target_h=target_h)
    video_padded = pad_dict["video"]  # [C,target_frames,H_pad,W_pad]
    padded_image_size = pad_dict["image_size"]  # [2]

    retained_plan = build_sequence_plan_from_mode(
        mode=model_mode.value,
        video_length=1 if model_mode == ModelMode.POLICY else target_frames,
        action_length=action_chunk_size,
        has_text=True,
    )
    # Same fields, the route's plan class (see trainer/pipelines/mot/action_generation.py::action_plan).
    sequence_plan = SequencePlan(**dataclasses.asdict(retained_plan))

    ai_caption = _format_prompt(
        prompt=prompt,
        view_point=view_point,
        video=video_padded,
        action=action,
        fps=torch.tensor(fps, dtype=torch.long),  # []
        image_size=padded_image_size,
        format_prompt_as_json=format_prompt_as_json,
    )

    if model_mode == ModelMode.POLICY:
        # Caption metadata describes the action horizon; RGB contains observations only.
        video_padded = video_padded[:, :1].contiguous()

    action_processing_record = ActionProcessingRecord(
        raw_action_dim=raw_action_dim,
        action_normalizer=None,
    )

    if domain_id is None:
        domain_id = torch.tensor(get_domain_id(domain_name), dtype=torch.long)  # []
    else:
        domain_id = torch.as_tensor(domain_id, dtype=torch.long)
        if domain_id.ndim not in (0, 1):
            raise ValueError(f"domain_id must be scalar or framewise [T], got shape {tuple(domain_id.shape)}")
        if domain_id.ndim == 1 and domain_id.shape[0] != action.shape[0]:
            raise ValueError(
                f"Framewise domain_id must contain one ID per action row; "
                f"got {domain_id.shape[0]} IDs for {action.shape[0]} rows."
            )

    return {
        input_video_key: [[video_padded]] * batch_size,
        "action": [[action]] * batch_size,
        **make_batched_action_processing_fields(action_processing_record, batch_size),
        "mode": [model_mode.value] * batch_size,
        "ai_caption": [ai_caption] * batch_size,
        "prompt": [prompt] * batch_size,
        "conditioning_fps": [torch.tensor(fps, dtype=torch.long)] * batch_size,  # []
        "image_size": padded_image_size.unsqueeze(0).to(device=device),  # [1,2]
        "domain_id": [domain_id] * batch_size,  # each [] or [T]
        "sequence_plan": [sequence_plan] * batch_size,
    }


def get_action_sample_data(
    model_config: Any,
    *,
    batch_size: int,
    prompt: str,
    vision_path: Path,
    model_mode: ModelMode,
    action_path: Path | None,
    domain_name: str,
    raw_action_dim: int | None = None,
    view_point: str = "ego_view",
    format_prompt_as_json: bool = True,
    resolution: str,
    action_chunk_size: int,
    max_action_dim: int,
    fps: int,
    device: Any,
) -> dict:
    """Load observation image/video + optional actions and build an Action inference batch."""
    domain_name = domain_name.lower().strip()
    max_frames = 1 if model_mode == ModelMode.POLICY else action_chunk_size + 1
    frames, _ = read_media_frames(Path(vision_path), max_frames=max_frames)  # [C,T,H,W]
    condition = _load_actions(
        action_path,
        model_mode,
        action_chunk_size,
        max_action_dim,
        raw_action_dim,
        domain_name,
    )

    return build_action_batch(
        video=frames,
        action=condition.action,
        raw_action_dim=condition.raw_action_dim,
        prompt=prompt,
        view_point=view_point,
        domain_name=domain_name,
        domain_id=condition.domain_id,
        model_mode=model_mode,
        action_chunk_size=action_chunk_size,
        fps=fps,
        resolution=resolution,
        format_prompt_as_json=format_prompt_as_json,
        input_video_key=model_config.input_video_key,
        batch_size=batch_size,
        device=device,
    )


def validate_policy_observations(data_batch: dict[str, Any], *, video_key: str, batch_size: int) -> None:
    """Reject future RGB in a Policy batch while preserving its independent action stream."""
    from cosmos_framework.data.generator.processors.data_utils import read_positive_int_metadata

    views = read_positive_int_metadata(data_batch, "sample_n_views", batch_size) or [1] * batch_size
    counts = read_positive_int_metadata(data_batch, "num_video_frames_per_view", batch_size)
    if counts is not None and any(count != 1 for count in counts):
        raise ValueError("Policy inference requires one observed RGB frame per camera")
    videos, plans = data_batch.get(video_key), data_batch.get("sequence_plan")
    if videos is None or plans is None or len(videos) != batch_size or len(plans) != batch_size:
        raise ValueError("Policy inference requires one observation and sequence plan per sample")
    for video, plan, num_views in zip(videos, plans, views, strict=True):
        while isinstance(video, (list, tuple)) and len(video) == 1:
            video = video[0]
        if isinstance(video, torch.Tensor) and video.ndim == 5 and video.shape[0] == 1:
            video = video[0]
        if not isinstance(video, torch.Tensor) or video.ndim != 4 or video.shape[1] != num_views:
            raise ValueError("Policy inference requires one observed RGB frame per camera")
        if not plan.has_action or not plan.has_vision or plan.condition_frame_indexes_vision != [0]:
            raise ValueError("Policy inference requires an observed-image action prediction sequence plan")
