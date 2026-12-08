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

"""Autoregressive sampling callback for causal training visualization.

Runs causal AR/KV-cache inference at visualization steps to match the
causal generation path. Subclasses EveryNDrawSample and overrides only
the sample() method.
"""

import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.callbacks.every_n_draw_sample import (
    EveryNDrawSample,
    _to_display_uint8,
    distributed,
    pad_images_and_cat,
)
from cosmos_framework.data.generator.causal.data_batch import (
    first_sequence_plan,
    sequence_plan_has_action,
    sequence_plan_has_vision_conditioning,
)
from cosmos_framework.data.generator.processors.data_utils import (
    read_positive_int_metadata,
    slice_data_batch,
)
from cosmos_framework.inference.pipelines.interactive.ar_video import iter_ar_latents_from_batch
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log

_VALID_AR_MODES = (
    "text2image",
    "text2video",
    "image2video",
    "forward_dynamics",
    "text2video_action_conditioned",
    "video_transfer",
)
_AR_MODE_METADATA_DEFAULTS = {
    "text2image": ("text2video", "none"),
    "text2video": ("text2video", "none"),
    "image2video": ("image2video", "none"),
    "forward_dynamics": ("image2video", "action_conditioned"),
    "text2video_action_conditioned": ("text2video", "action_conditioned"),
    "video_transfer": ("image2video", "none"),
}
DEFAULT_REFERENCE_PROMPTS = [
    "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. She wears a black leather jacket, a long red dress, and black boots, and carries a black purse. She wears sunglasses and red lipstick. She walks confidently and casually. The street is damp and reflective, creating a mirror effect of the colorful lights. Many pedestrians walk about.",
    "A dramatic and dynamic scene in the style of a disaster movie, depicting a powerful tsunami rushing through a narrow alley in Bulgaria. The water is turbulent and chaotic, with waves crashing violently against the walls and buildings on either side. The alley is lined with old, weathered houses, their facades partially submerged and splintered. The camera angle is low, capturing the full force of the tsunami as it surges forward, creating a sense of urgency and danger. People can be seen running frantically, adding to the chaos. The background features a distant horizon, hinting at the larger scale of the tsunami. A dynamic, sweeping shot from a low-angle perspective, emphasizing the movement and intensity of the event.",
    "Animated scene features a close-up of a short fluffy monster kneeling beside a melting red candle. The art style is 3D and realistic, with a focus on lighting and texture. The mood of the painting is one of wonder and curiosity, as the monster gazes at the flame with wide eyes and open mouth. Its pose and expression convey a sense of innocence and playfulness, as if it is exploring the world around it for the first time. The use of warm colors and dramatic lighting further enhances the cozy atmosphere of the image.",
    "The camera follows behind a white vintage SUV with a black roof rack as it speeds up a steep dirt road surrounded by pine trees on a steep mountain slope, dust kicks up from it’s tires, the sunlight shines on the SUV as it speeds along the dirt road, casting a warm glow over the scene. The dirt road curves gently into the distance, with no other cars or vehicles in sight. The trees on either side of the road are redwoods, with patches of greenery scattered throughout. The car is seen from the rear following the curve with ease, making it seem as if it is on a rugged drive through the rugged terrain. The dirt road itself is surrounded by steep hills and mountains, with a clear blue sky above with wispy clouds.",
    "A close up view of a glass sphere that has a zen garden within it. There is a small dwarf in the sphere who is raking the zen garden and creating patterns in the sand.",
    "The camera rotates around a large stack of vintage televisions all showing different programs — 1950s sci-fi movies, horror movies, news, static, a 1970s sitcom, etc, set inside a large New York museum gallery.",
    "A playful raccoon is seen playing an electronic guitar, strumming the strings with its front paws. The raccoon has distinctive black facial markings and a bushy tail. It sits comfortably on a small stool, its body slightly tilted as it focuses intently on the instrument. The setting is a cozy, dimly lit room with vintage posters on the walls, adding a retro vibe. The raccoon's expressive eyes convey a sense of joy and concentration. Medium close-up shot, focusing on the raccoon's face and hands interacting with the guitar.",
]


def _batch_has_actions(data_batch: dict, model: Any) -> bool:
    if data_batch.get("action") is not None:
        return True
    sequence_plan = first_sequence_plan(data_batch)
    action_gen = getattr(getattr(model, "config", None), "action_gen", False)
    return bool(action_gen is True and sequence_plan_has_action(sequence_plan))


def _caption_at(captions: Any, index: int) -> Any:
    if isinstance(captions, (list, tuple)):
        return captions[index] if index < len(captions) else None
    return captions


def _batch_size_from_batch(data_batch: dict, captions: Any) -> int:
    if isinstance(captions, (list, tuple)):
        return len(captions)
    for value in data_batch.values():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            return int(value.shape[0])
        if isinstance(value, (list, tuple)):
            return len(value)
    return 1


def _caption_key(model: Any, data_batch: dict) -> str:
    key = getattr(model, "input_caption_key", "caption")
    if key in data_batch:
        return key
    return "caption"


def _decode_prompt_entry(entry: Any) -> str:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        prompt = entry.get("prompt", entry.get("caption", entry.get("text")))
        if prompt is None:
            raise ValueError(f"Reference prompt entry must contain prompt/caption/text, got keys {list(entry)}")
        return str(prompt)
    return str(entry)


def _as_batched_video(video: torch.Tensor) -> torch.Tensor:
    if video.ndim == 4:
        return video.unsqueeze(0)  # [1,C,T,H,W]
    if video.ndim != 5:
        raise ValueError(f"Expected a video tensor with 4 or 5 dimensions, got shape {tuple(video.shape)}")
    return video  # [B,C,T,H,W]


def _pad_video_batch_to_shape(video: torch.Tensor, max_w: int, max_h: int, t_crop: int) -> torch.Tensor:
    video = _as_batched_video(video)  # [B,C,T,H,W]
    video = video[:, :, :t_crop, :, :]  # [B,C,T,H,W]
    pad_h = max_h - video.shape[-2]
    pad_w = max_w - video.shape[-1]
    if pad_h < 0 or pad_w < 0:
        raise ValueError(
            f"Cannot pad video shape {tuple(video.shape)} to smaller target spatial shape {(max_h, max_w)}"
        )
    padding_h = pad_h // 2
    padding_w = pad_w // 2
    return torch.nn.functional.pad(
        video,
        (padding_w, pad_w - padding_w, padding_h, pad_h - padding_h),
    )  # [B,C,T,max_h,max_w]


def _raw_vision_items(raw_data: Any, batch_size: int) -> list[torch.Tensor]:
    if isinstance(raw_data, torch.Tensor):
        raw_video = _as_batched_video(raw_data)  # [B,C,T,H,W]
        return [raw_video[i : i + 1] for i in range(min(batch_size, raw_video.shape[0]))]
    if isinstance(raw_data, (list, tuple)):
        return [_as_batched_video(item) for item in raw_data[:batch_size] if isinstance(item, torch.Tensor)]
    return []


def _first_positive_int(value: Any) -> int | None:
    """Read the first positive integer from callback batch metadata."""
    while isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        flat_value = value.detach().flatten()  # [N]
        value = int(flat_value[0].item())
    if not isinstance(value, int) or value < 1:
        return None
    return value


def _assemble_camera_major_latent_frames(frames: list[torch.Tensor], num_views: int) -> torch.Tensor:
    """Assemble logical multiview frames into camera-major latent order."""  # returns [B,C,V*T,H,W]
    if not frames:
        raise ValueError("Cannot assemble an empty multiview frame sequence.")
    if num_views < 1:
        raise ValueError(f"num_views must be positive, got {num_views}.")
    expected_shape = frames[0].shape
    if len(expected_shape) != 5:
        raise ValueError(f"Expected rank-5 multiview frames [B,C,V,H,W], got shape {tuple(expected_shape)}.")
    if expected_shape[2] != num_views:
        raise ValueError(
            f"Multiview frame view dimension must equal num_views={num_views}, got shape {tuple(expected_shape)}."
        )
    for frame_idx, frame in enumerate(frames[1:], start=1):
        if frame.ndim != 5:
            raise ValueError(
                f"Expected rank-5 multiview frame {frame_idx} [B,C,V,H,W], got shape {tuple(frame.shape)}."
            )
        if frame.shape != expected_shape:
            raise ValueError(
                "All multiview logical frames must have the same shape; "
                f"frame 0 has {tuple(expected_shape)} but frame {frame_idx} has {tuple(frame.shape)}."
            )
    frames_by_view_and_time = torch.stack(frames, dim=3)  # [B,C,V,T,H,W]
    return frames_by_view_and_time.flatten(2, 3)  # [B,C,V*T,H,W]


def _split_camera_major_video_for_display(video: torch.Tensor, num_views: int) -> torch.Tensor:
    """Split camera-major pixels and quantize each view before copying it to the host."""
    video = _as_batched_video(video)  # [1,C,V*T,H,W]
    if video.shape[0] != 1 or video.shape[2] % num_views != 0:
        raise ValueError(f"Cannot split camera-major video shape {tuple(video.shape)} across {num_views} views.")
    frames_per_view = video.shape[2] // num_views
    display_views: list[torch.Tensor] = []
    for view_idx in range(num_views):
        view = video[0, :, view_idx * frames_per_view : (view_idx + 1) * frames_per_view]  # [C,T,H,W]
        display_views.append(_to_display_uint8(view).cpu())  # [C,T,H,W]
    return torch.stack(display_views, dim=0)  # [V,C,T,H,W]


def _decode_camera_major_latent(model: Any, latent: torch.Tensor, num_views: int) -> torch.Tensor:
    """Decode each camera and copy display-level uint8 pixels to the host per view."""
    latent = _as_batched_video(latent)  # [1,C,V*T_latent,H,W]
    if latent.shape[0] != 1 or latent.shape[2] % num_views != 0:
        raise ValueError(f"Cannot split camera-major latent shape {tuple(latent.shape)} across {num_views} views.")
    latent_frames_per_view = latent.shape[2] // num_views
    decoded_views: list[torch.Tensor] = []
    for view_idx in range(num_views):
        view_latent = latent[
            0, :, view_idx * latent_frames_per_view : (view_idx + 1) * latent_frames_per_view
        ]  # [C,T_latent,H,W]
        decoded_view = model.decode(view_latent)  # [C,F,H,W] or [1,C,F,H,W]
        decoded_view = _as_batched_video(decoded_view)[0]  # [C,F,H,W]
        decoded_views.append(_to_display_uint8(decoded_view).cpu())  # [C,F,H,W]
    return torch.stack(decoded_views, dim=0)  # [V,C,F,H,W]


class EveryNDrawARSample(EveryNDrawSample):
    """Visualization callback that runs autoregressive inference.

    Args:
        ar_mode: Legacy direct AR mode passed to iter_samples_from_batch_autoregressive.
            Use ``"auto"`` to resolve from ``visual_mode`` and ``action_mode``.
        visual_mode: ``"auto"``, ``"text2video"``, or ``"image2video"``.
        action_mode: ``"auto"``, ``"none"``, or ``"action_conditioned"``.
        sampler_mode: ``"auto"``, ``"rf"``, or ``"distilled"``.
        distilled_num_steps: Optional debug truncation for distilled schedules.
        sample_current_batch: Draw AR samples from the current training batch.
        sample_reference_prompts: Draw longitudinal reference-prompt AR samples.
        reference_prompts: Fixed prompts used for reference sampling.
        reference_prompts_file: Optional text/json/jsonl file with fixed reference prompts.
        reference_source_sample_index: Current-batch sample used as shape/action/source context.
        reference_seed: Stable base seed for reference-prompt samples.
        sync_ar_modes_across_ranks: Keep all distributed ranks on the same AR mode.
        sync_num_frames_across_ranks: Ask the model to truncate AR to the distributed
            minimum latent frame count.
        ar_prefix_frame_count: Prefix frames used by callback image2video sampling.
        All other args are forwarded to EveryNDrawSample.
    """

    def __init__(
        self,
        *args,
        ar_mode: str = "auto",
        visual_mode: str = "auto",
        action_mode: str = "auto",
        sampler_mode: str = "auto",
        distilled_num_steps: int | None = None,
        sample_current_batch: bool = True,
        sample_reference_prompts: bool = False,
        reference_prompts: list[str] | None = None,
        reference_prompts_file: str | None = None,
        reference_source_sample_index: int = 0,
        reference_seed: int = 0,
        sync_ar_modes_across_ranks: bool = True,
        sync_num_frames_across_ranks: bool = True,
        ar_prefix_frame_count: int | None = 1,
        guidance: list[float] = [0.0, 1.0, 2.0, 3.0],
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ar_mode = ar_mode
        self.visual_mode = visual_mode
        self.action_mode = action_mode
        self.sampler_mode = sampler_mode
        self.distilled_num_steps = distilled_num_steps
        self.sample_current_batch = sample_current_batch
        self.sample_reference_prompts = sample_reference_prompts
        self.reference_prompts = reference_prompts
        self.reference_prompts_file = reference_prompts_file
        self.reference_source_sample_index = reference_source_sample_index
        self.reference_seed = reference_seed
        self.sync_ar_modes_across_ranks = sync_ar_modes_across_ranks
        self.sync_num_frames_across_ranks = sync_num_frames_across_ranks
        self.ar_prefix_frame_count = ar_prefix_frame_count
        self.guidance = guidance
        self._reference_prompts_cache: list[str] | None = None
        self._has_run_at_start = False

    def _resolve_visual_mode(self, data_batch: dict) -> str:
        if self.visual_mode != "auto":
            if self.visual_mode not in ("text2video", "image2video"):
                raise ValueError(
                    f"visual_mode must be 'auto', 'text2video', or 'image2video', got {self.visual_mode!r}"
                )
            return self.visual_mode
        sequence_plan = first_sequence_plan(data_batch)
        return "image2video" if sequence_plan_has_vision_conditioning(sequence_plan) else "text2video"

    def _resolve_action_mode(self, data_batch: dict, model: Any) -> str:
        if self.action_mode != "auto":
            if self.action_mode not in ("none", "action_conditioned"):
                raise ValueError(
                    f"action_mode must be 'auto', 'none', or 'action_conditioned', got {self.action_mode!r}"
                )
            return self.action_mode
        return "action_conditioned" if _batch_has_actions(data_batch, model) else "none"

    def _resolve_ar_mode(self, data_batch: dict, model: Any) -> tuple[str, str, str]:
        visual_mode = self._resolve_visual_mode(data_batch)
        action_mode = self._resolve_action_mode(data_batch, model)
        if self.ar_mode != "auto":
            if self.ar_mode not in _VALID_AR_MODES:
                raise ValueError(f"ar_mode must be 'auto' or one of {_VALID_AR_MODES}, got {self.ar_mode!r}")
            default_visual_mode, default_action_mode = _AR_MODE_METADATA_DEFAULTS[self.ar_mode]
            if self.visual_mode == "auto":
                visual_mode = default_visual_mode
            if self.action_mode == "auto":
                action_mode = default_action_mode
            return self.ar_mode, visual_mode, action_mode

        if action_mode == "none":
            return visual_mode, visual_mode, action_mode
        if visual_mode == "image2video":
            return "forward_dynamics", visual_mode, action_mode
        return "text2video_action_conditioned", visual_mode, action_mode

    @staticmethod
    def _sync_group_for_model(model: Any) -> Any:
        parallel_dims = getattr(model, "parallel_dims", None)
        dp_shard_mesh = getattr(parallel_dims, "dp_shard_mesh", None)
        get_group = getattr(dp_shard_mesh, "get_group", None)
        if callable(get_group):
            group = get_group()
            process_group_type = getattr(dist, "ProcessGroup", None)
            if isinstance(process_group_type, type) and isinstance(group, process_group_type):
                return group
        return None

    def _sample_rank(self) -> int:
        return int(getattr(self, "data_parallel_id", getattr(self, "rank", 0)))

    @staticmethod
    def _sample_world_size() -> int:
        if not dist.is_available() or not dist.is_initialized():
            return 1
        return int(dist.get_world_size())

    def _sync_count_across_ranks(self, count: int, model: Any) -> int:
        if not dist.is_available() or not dist.is_initialized():
            return count
        group = self._sync_group_for_model(model)
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        count_tensor = torch.tensor([count], dtype=torch.long, device=device)  # [1]
        dist.all_reduce(count_tensor, op=dist.ReduceOp.MIN, group=group)
        return int(count_tensor.item())

    def _sync_ar_modes_across_ranks(
        self,
        model: Any,
        ar_mode: str,
        visual_mode: str,
        action_mode: str,
        local_has_action: bool,
    ) -> tuple[str, str, str]:
        if not self.sync_ar_modes_across_ranks or not dist.is_available() or not dist.is_initialized():
            return ar_mode, visual_mode, action_mode

        local_mode = {
            "ar_mode": ar_mode,
            "visual_mode": visual_mode,
            "action_mode": action_mode,
            "has_action": bool(local_has_action),
        }
        group = self._sync_group_for_model(model)
        gathered_modes: list[dict[str, Any] | None] = [None for _ in range(dist.get_world_size(group=group))]
        dist.all_gather_object(gathered_modes, local_mode, group=group)

        if all(mode is not None and mode.get("ar_mode") == "video_transfer" for mode in gathered_modes):
            return "video_transfer", visual_mode, "none"

        # Every FSDP shard rank must execute the same forward-call pattern. Use
        # image2video only when every rank has a prefix; otherwise use text2video
        # so T2V+action samples are not silently evaluated as forward dynamics.
        # Only keep action conditioning when every rank has action data available
        # for the callback batch.
        synced_visual_mode = (
            "image2video"
            if all(mode is not None and mode["visual_mode"] == "image2video" for mode in gathered_modes)
            else "text2video"
        )
        synced_action_mode = (
            "action_conditioned"
            if all(
                mode is not None and mode["action_mode"] == "action_conditioned" and mode["has_action"]
                for mode in gathered_modes
            )
            else "none"
        )

        if synced_action_mode == "none":
            synced_ar_mode = synced_visual_mode
        elif synced_visual_mode == "image2video":
            synced_ar_mode = "forward_dynamics"
        else:
            synced_ar_mode = "text2video_action_conditioned"

        if (synced_ar_mode, synced_visual_mode, synced_action_mode) != (ar_mode, visual_mode, action_mode):
            log.info(
                "AR callback synchronized modes across ranks: "
                f"local=({visual_mode}, {action_mode}, {ar_mode}) -> "
                f"synced=({synced_visual_mode}, {synced_action_mode}, {synced_ar_mode})"
            )
        return synced_ar_mode, synced_visual_mode, synced_action_mode

    def _resolve_sampler_mode(self, model: Any) -> str:
        if self.sampler_mode != "auto":
            if self.sampler_mode not in ("rf", "distilled"):
                raise ValueError(f"sampler_mode must be 'auto', 'rf', or 'distilled', got {self.sampler_mode!r}")
            return self.sampler_mode

        config = getattr(model, "config", None)
        strategy = getattr(config, "causal_training_strategy", None)
        simulation_mode = getattr(config, "simulation_mode", None)
        if strategy == "teacher_forcing_dcm" or simulation_mode == "self_forcing":
            return "distilled"
        return "rf"

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.every_n == 0:
            return

        trainer = self.trainer
        global_step = iteration // self.step_size
        should_run_at_start = self.run_at_start and not self._has_run_at_start
        should_run = should_run_at_start or (global_step % self.every_n == 0)
        if not should_run:
            return

        log.debug(f"Callback {self.__class__.__name__} fired on train_batch_end step {global_step}")
        self.every_n_impl(trainer, model, data_batch, output_batch, loss, iteration)
        if should_run_at_start:
            self._has_run_at_start = True
        log.debug(f"Callback {self.__class__.__name__} finished on train_batch_end step {global_step}")
        if self.barrier_after_run:
            distributed.barrier()

    def _save_ar_metadata(self, metadata: list[dict[str, Any]], base_fp_wo_ext: str, iteration: int) -> None:
        payload = {
            "iteration": iteration,
            "callback": self.name,
            "is_ema": self.is_ema,
            "data_parallel_id": self.data_parallel_id,
            "samples": metadata,
        }
        if self._should_save_to_s3():
            easy_io.dump(payload, f"s3://rundir/{self.name}/{base_fp_wo_ext}_ar_metadata.json")
        if self._should_save_local():
            metadata_path = f"{self.local_dir}/{base_fp_wo_ext}_ar_metadata.json"
            os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True)

    def _load_reference_prompts(self) -> list[str]:
        if self._reference_prompts_cache is not None:
            return self._reference_prompts_cache

        prompts = list(
            DEFAULT_REFERENCE_PROMPTS
            if self.reference_prompts is None and self.reference_prompts_file is None
            else self.reference_prompts or []
        )
        if self.reference_prompts_file is not None:
            if self.reference_prompts_file.startswith("s3://"):
                text = easy_io.get(self.reference_prompts_file).decode("utf-8")
            else:
                text = Path(self.reference_prompts_file).read_text(encoding="utf-8")
            stripped = text.strip()
            if stripped.startswith("["):
                prompts.extend(_decode_prompt_entry(entry) for entry in json.loads(stripped))
            else:
                for line in stripped.splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    prompts.append(_decode_prompt_entry(json.loads(line) if line.startswith("{") else line))

        self._reference_prompts_cache = prompts
        return prompts

    def _make_reference_batch(self, data_batch: dict, model: Any, prompt: str, source_index: int) -> dict:
        source_batch = slice_data_batch(data_batch, start=source_index, limit=source_index + 1)
        caption_key = _caption_key(model, source_batch)
        source_batch[caption_key] = [prompt]
        if caption_key != "caption" and "caption" in source_batch:
            source_batch["caption"] = [prompt]
        return source_batch

    def _append_current_batch_gt_row(
        self,
        to_show: list[torch.Tensor],
        model: Any,
        data_batch: dict,
        batch_size: int,
    ) -> list[torch.Tensor]:
        if not to_show:
            return to_show
        get_data_and_condition = getattr(model, "get_data_and_condition", None)
        if not callable(get_data_and_condition):
            return to_show

        gt_batch = slice_data_batch(data_batch, start=0, limit=batch_size)
        data_clean = get_data_and_condition(gt_batch)
        if self.ar_mode == "video_transfer":
            num_items_per_sample = getattr(data_clean, "num_vision_items_per_sample", None)
            num_views_per_item = getattr(data_clean, "num_views_per_vision_item", None)
            raw_state = getattr(data_clean, "raw_state_vision", None)
            if num_items_per_sample is None or num_views_per_item is None or raw_state is None:
                log.warning("Video-transfer AR callback could not recover multiview rows; skipping input/GT rows.")
                return to_show
            if len(num_views_per_item) != len(raw_state):
                raise ValueError(
                    "Video-transfer AR visualization view metadata must align with flattened vision items: "
                    f"got {len(num_views_per_item)} view counts for {len(raw_state)} items."
                )
            if sum(num_items_per_sample) != len(raw_state):
                raise ValueError(
                    "Video-transfer AR visualization num_vision_items_per_sample must sum to the number of flattened "
                    f"vision items: got counts={num_items_per_sample} and {len(raw_state)} items."
                )
            control_columns: list[torch.Tensor] = []
            target_columns: list[torch.Tensor] = []
            item_offset = 0
            for num_items in num_items_per_sample:
                if num_items < 2:
                    raise ValueError(
                        f"Video-transfer AR visualization requires at least two vision items, got {num_items}."
                    )
                target_offset = item_offset + num_items - 1
                control_columns.append(
                    _split_camera_major_video_for_display(raw_state[item_offset], num_views_per_item[item_offset])
                )
                target_columns.append(
                    _split_camera_major_video_for_display(raw_state[target_offset], num_views_per_item[target_offset])
                )
                item_offset += num_items
            gt_columns = control_columns + target_columns
            max_w = max([row.shape[-1] for row in to_show] + [column.shape[-1] for column in gt_columns])
            max_h = max([row.shape[-2] for row in to_show] + [column.shape[-2] for column in gt_columns])
            t_crop = min([row.shape[-3] for row in to_show] + [column.shape[-3] for column in gt_columns])
            generated_rows = [
                _to_display_uint8(_pad_video_batch_to_shape(row, max_w, max_h, t_crop)).cpu() for row in to_show
            ]  # list[[B*V,C,F,H,W]]
            control_row = torch.cat(
                [_pad_video_batch_to_shape(column, max_w, max_h, t_crop) for column in control_columns], dim=0
            )  # [B*V,C,F,H,W]
            target_row = torch.cat(
                [_pad_video_batch_to_shape(column, max_w, max_h, t_crop) for column in target_columns], dim=0
            )  # [B*V,C,F,H,W]
            return [control_row] + generated_rows + [target_row]

        raw_items = _raw_vision_items(getattr(data_clean, "raw_state_vision", None), batch_size)
        if not raw_items:
            log.warning("AR callback could not find raw_state_vision; skipping GT row.")
            return to_show

        max_w = max([row.shape[-1] for row in to_show] + [item.shape[-1] for item in raw_items])
        max_h = max([row.shape[-2] for row in to_show] + [item.shape[-2] for item in raw_items])
        t_crop = min([row.shape[-3] for row in to_show] + [item.shape[-3] for item in raw_items])
        repadded_rows = [
            _pad_video_batch_to_shape(row, max_w, max_h, t_crop).float().cpu() for row in to_show
        ]  # list[[B,C,T,H,W]]
        gt_row = pad_images_and_cat(raw_items, max_w, max_h, t_crop).float().cpu()  # [B,C,T,H,W]
        return repadded_rows + [gt_row]

    @staticmethod
    def _combine_reference_rows(prompt_rows: list[list[torch.Tensor]]) -> list[torch.Tensor]:
        if not prompt_rows:
            return []
        num_rows = len(prompt_rows[0])
        combined_rows = []
        for row_idx in range(num_rows):
            row_items = [rows[row_idx] for rows in prompt_rows]
            max_w = max(item.shape[-1] for item in row_items)
            max_h = max(item.shape[-2] for item in row_items)
            t_crop = min(item.shape[-3] for item in row_items)
            padded_items = [
                _pad_video_batch_to_shape(item, max_w, max_h, t_crop).float().cpu() for item in row_items
            ]  # list[[B,C,T,H,W]]
            combined_rows.append(torch.cat(padded_items, dim=0).float().cpu())  # [N,C,T,H,W]
        return combined_rows

    def _reference_tmp_path(self, iteration: int, sample_rank: int) -> str:
        return f"{self.local_dir}/_tmp_ar_reference_dp{sample_rank}_iter{iteration}.pt"

    def _sample_reference_prompts_rcm_style(
        self,
        model: Any,
        executor: Any,
        data_batch: dict,
        sampler_mode: str,
        input_batch_size: int,
        iteration: int,
        tag: str,
    ) -> str | None:
        prompts = self._load_reference_prompts()
        if not prompts:
            log.warning("EveryNDrawARSample sample_reference_prompts=True but no reference prompts were provided.")
            return None

        sample_rank = self._sample_rank()
        sample_world_size = self._sample_world_size()
        source_index = min(max(self.reference_source_sample_index, 0), input_batch_size - 1)
        num_iters = math.ceil(len(prompts) / sample_world_size)
        local_entries = []

        for iter_idx in range(num_iters):
            prompt_idx = sample_rank + iter_idx * sample_world_size
            is_valid = prompt_idx < len(prompts)
            prompt = prompts[prompt_idx] if is_valid else prompts[0]
            request = {
                "data_batch": self._make_reference_batch(data_batch, model, prompt, source_index),
                "sample_index": prompt_idx,
                "caption": prompt,
                "seed": self.reference_seed + prompt_idx,
                "metadata": {
                    "is_reference": True,
                    "prompt_index": prompt_idx,
                    "source_sample_index": source_index,
                },
            }
            to_show, metadata = self._sample_single_batches(model, executor, [request], sampler_mode)
            if is_valid:
                local_entries.append({"prompt_index": prompt_idx, "rows": to_show, "metadata": metadata})

        base = f"{tag}_ARReference_ReplicateID0000_Sample_Iter{iteration:09d}"
        base_fp_wo_ext = f"Iter{iteration:09d}/{base}"
        if not dist.is_available() or not dist.is_initialized():
            prompt_rows = [entry["rows"] for entry in local_entries]
            metadata = [sample for entry in local_entries for sample in entry["metadata"]]
            to_show = self._combine_reference_rows(prompt_rows)
            if not to_show:
                return None
            local_path = self.run_save(to_show, len(prompt_rows), base_fp_wo_ext)
            self._save_ar_metadata(metadata, base_fp_wo_ext, iteration)
            return local_path

        tmp_path = self._reference_tmp_path(iteration, sample_rank)
        os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
        torch.save(local_entries, tmp_path)
        dist.barrier()

        if sample_rank != 0:
            return None

        ordered_rows: list[list[torch.Tensor] | None] = [None] * len(prompts)
        ordered_metadata: list[list[dict[str, Any]] | None] = [None] * len(prompts)
        for rank in range(sample_world_size):
            rank_tmp_path = self._reference_tmp_path(iteration, rank)
            if not os.path.exists(rank_tmp_path):
                continue
            rank_entries = torch.load(rank_tmp_path, weights_only=False)
            os.remove(rank_tmp_path)
            for entry in rank_entries:
                prompt_idx = entry["prompt_index"]
                ordered_rows[prompt_idx] = entry["rows"]
                ordered_metadata[prompt_idx] = entry["metadata"]

        prompt_rows = [rows for rows in ordered_rows if rows is not None]
        metadata = [sample for samples in ordered_metadata if samples is not None for sample in samples]
        to_show = self._combine_reference_rows(prompt_rows)
        if not to_show:
            return None
        local_path = self.run_save(to_show, len(prompt_rows), base_fp_wo_ext)
        self._save_ar_metadata(metadata, base_fp_wo_ext, iteration)
        return local_path

    def _sample_single_batches(
        self,
        model: Any,
        executor: Any,
        requests: list[dict[str, Any]],
        sampler_mode: str,
    ) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
        to_show = []
        metadata = []
        for guidance in self.guidance:
            samples_decoded = []
            for request in requests:
                single_batch = request["data_batch"]
                ar_mode, visual_mode, action_mode = self._resolve_ar_mode(single_batch, model)
                if self.sync_ar_modes_across_ranks:
                    ar_mode, visual_mode, action_mode = self._sync_ar_modes_across_ranks(
                        model,
                        ar_mode,
                        visual_mode,
                        action_mode,
                        local_has_action=_batch_has_actions(single_batch, model),
                    )
                seed = request["seed"]
                caption_key = _caption_key(model, single_batch)
                has_negative_prompt = f"neg_{caption_key}" in single_batch
                frames = [
                    ar_output["vision"]  # [B,C,1,H,W] or [B,C,V,H,W]
                    for ar_output in iter_ar_latents_from_batch(
                        executor,
                        data_batch=single_batch,
                        mode=ar_mode,
                        guidance=guidance,
                        num_steps=self.num_sampling_step,
                        seed=seed,
                        sampler_mode=sampler_mode,
                        distilled_num_steps=self.distilled_num_steps,
                        sync_num_frames_across_ranks=self.sync_num_frames_across_ranks,
                        sync_process_group=self._sync_group_for_model(model),
                        prefix_frame_count=self.ar_prefix_frame_count,
                        has_negative_prompt=has_negative_prompt,
                    )
                ]
                metadata_i = {
                    "sample_index": request["sample_index"],
                    "caption": request["caption"],
                    "visual_mode": visual_mode,
                    "action_mode": action_mode,
                    "ar_mode": ar_mode,
                    "sampler_mode": sampler_mode,
                    "guidance": float(guidance),
                    "num_sampling_step": self.num_sampling_step,
                    "distilled_num_steps": self.distilled_num_steps,
                    "seed": seed,
                }
                metadata_i.update(request.get("metadata", {}))
                metadata.append(metadata_i)
                log.info(
                    "AR sample resolved modes: "
                    f"visual={visual_mode}, action={action_mode}, ar={ar_mode}, sampler={sampler_mode}"
                )
                if ar_mode == "video_transfer":
                    num_views = _first_positive_int(single_batch.get("sample_n_views"))
                    if num_views is None:
                        raise ValueError("video_transfer visualization requires sample_n_views metadata.")
                    vision = _assemble_camera_major_latent_frames(frames, num_views)  # [B,C,V*T,H,W]
                    decoded = _decode_camera_major_latent(model, vision, num_views)  # [V,C,F,H,W]
                    metadata_i["num_views"] = num_views
                else:
                    vision = torch.cat(frames, dim=2)  # [B,C,T,H,W]
                    decoded = model.decode(vision[0]) if hasattr(model, "decode") else vision[0]
                samples_decoded.append(decoded)
            max_w = max(s.shape[-1] for s in samples_decoded)
            max_h = max(s.shape[-2] for s in samples_decoded)
            t_crop = min(s.shape[-3] for s in samples_decoded)
            sample_row = pad_images_and_cat(samples_decoded, max_w, max_h, t_crop)  # [B,C,T,H,W]
            if sample_row.dtype != torch.uint8:
                sample_row = sample_row.float()  # [B,C,T,H,W]
            to_show.append(sample_row.cpu())  # [B,C,T,H,W]
        return to_show, metadata

    @torch.compiler.disable()
    def sample(self, trainer, model, data_batch, output_batch, loss, iteration):
        tag = "ema" if self.is_ema else "reg"
        sampler_mode = self._resolve_sampler_mode(model)

        local_paths = []
        captions = data_batch.get(_caption_key(model, data_batch), data_batch.get("caption", [None]))
        input_batch_size = _batch_size_from_batch(data_batch, captions)

        if self.sample_current_batch:
            batch_size = self._sync_count_across_ranks(min(self.n_viz_sample, input_batch_size), model)
            current_requests = [
                {
                    "data_batch": slice_data_batch(data_batch, start=i, limit=i + 1),
                    "sample_index": i,
                    "caption": _caption_at(captions, i),
                    "seed": iteration + i,
                }
                for i in range(batch_size)
            ]
            to_show, metadata = self._sample_single_batches(model, trainer.executor, current_requests, sampler_mode)
            to_show = self._append_current_batch_gt_row(to_show, model, data_batch, batch_size)
            base = f"{tag}_AR_ReplicateID{self.data_parallel_id:04d}_Sample_Iter{iteration:09d}"
            base_fp_wo_ext = f"Iter{iteration:09d}/{base}"
            display_batch_size = batch_size
            if self.ar_mode == "video_transfer":
                visualized_batch = slice_data_batch(data_batch, start=0, limit=batch_size)
                num_views_per_sample = read_positive_int_metadata(
                    visualized_batch,
                    "sample_n_views",
                    expected_count=batch_size,
                )
                if num_views_per_sample is None:
                    raise ValueError("video_transfer visualization requires sample_n_views metadata.")
                display_batch_size = sum(num_views_per_sample)
            max_columns = display_batch_size if self.ar_mode == "video_transfer" else None
            local_path = self.run_save(
                to_show,
                display_batch_size,
                base_fp_wo_ext,
                max_columns=max_columns,
                wandb_clip_preview="frames" if self.ar_mode == "video_transfer" else "grid",
            )
            self._save_ar_metadata(metadata, base_fp_wo_ext, iteration)
            if local_path is not None:
                local_paths.append(local_path)
        else:
            log.info("EveryNDrawARSample sample_current_batch=False; skipping current-batch AR samples.")

        if self.sample_reference_prompts:
            local_path = self._sample_reference_prompts_rcm_style(
                model=model,
                executor=trainer.executor,
                data_batch=data_batch,
                sampler_mode=sampler_mode,
                input_batch_size=input_batch_size,
                iteration=iteration,
                tag=tag,
            )
            if local_path is not None:
                local_paths.append(local_path)

        if not local_paths:
            return None
        return local_paths[0]
