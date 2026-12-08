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

import copy
import math
import os
import random
from contextlib import nullcontext
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torchvision
import torchvision.transforms.functional as torchvision_F
import wandb
from einops import rearrange

from cosmos_framework.callbacks.every_n_draw_sample import (
    EveryNDrawSample,
    _replica_identity,
    _sampling_observation_scope,
    _synchronize_context_parallel_sampling_batch,
    convert_to_primitive,
    is_primitive,
    pad_images_and_cat,
    prepare_training_sampling_batch,
)
from cosmos_framework.callbacks.interactive.prompts import (
    i2v_val_prompts_path as DEFAULT_I2V_VAL_PROMPTS_PATH,
)
from cosmos_framework.callbacks.interactive.prompts import t2i_text_prompts, t2v_text_prompts
from cosmos_framework.data.generator.causal.data_batch import slice_batch_item
from cosmos_framework.data.generator.processors.data_utils import (
    IMAGE_RES_SIZE_INFO,
    VIDEO_RES_SIZE_INFO,
)
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.inference.postprocessing.media import save_img_or_video
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.timers import timer

_T2V_VAL_FALLBACK_RESOLUTION = "480"
_T2V_VAL_ASPECT_RATIO = "4,3"
_T2I_VAL_ASPECT_RATIO = "1,1"
_I2V_VAL_RESOLUTION = "480"
_I2V_VAL_ASPECT_RATIO = "4,3"
_I2V_VAL_PROMPT_INDICES = [0, 2, 3, 8, 9]
_VAL_PROMPT_MODES = {"t2v", "t2i", "i2v"}
_FIXED_PROMPT_SINGLE_VISION_METADATA_KEYS = (
    "num_vision_items_per_sample",
    "control_weights",
    "enable_per_camera_vae_encoding",
    "sample_n_views",
    "num_video_frames_per_view",
)


def _t2v_val_size_hw(model: Any) -> tuple[int, int]:
    """Fixed-shape T2V val canvas as ``(H, W)``, matching the training resolution.

    Reads ``model.config.resolution`` and looks it up in ``VIDEO_RES_SIZE_INFO`` at the
    ``4,3`` aspect. Falls back to 480 if the resolution is unset/unknown.
    """
    resolution = getattr(getattr(model, "config", None), "resolution", None)
    res_table = VIDEO_RES_SIZE_INFO.get(str(resolution)) if resolution is not None else None
    if res_table is None or _T2V_VAL_ASPECT_RATIO not in res_table:
        log.warning(
            f"[T2V val] resolution {resolution!r} not found in "
            f"VIDEO_RES_SIZE_INFO[...][{_T2V_VAL_ASPECT_RATIO!r}]; falling back to "
            f"{_T2V_VAL_FALLBACK_RESOLUTION}p val canvas — check model.config.resolution."
        )
        res_table = VIDEO_RES_SIZE_INFO[_T2V_VAL_FALLBACK_RESOLUTION]
    width, height = res_table[_T2V_VAL_ASPECT_RATIO]  # VIDEO_RES_SIZE_INFO stores (W, H)
    return (height, width)


def _i2v_val_size_hw(aspect_ratio: str) -> tuple[int, int]:
    res_table = VIDEO_RES_SIZE_INFO[_I2V_VAL_RESOLUTION]
    if aspect_ratio not in res_table:
        raise ValueError(
            f"I2V val aspect_ratio={aspect_ratio!r} is not defined for VIDEO_RES_SIZE_INFO[{_I2V_VAL_RESOLUTION!r}]."
        )
    width, height = res_table[aspect_ratio]  # VIDEO_RES_SIZE_INFO stores (W, H)
    return (height, width)


def _t2i_val_size_hw(model: Any, aspect_ratio: str) -> tuple[int, int]:
    resolution = getattr(getattr(model, "config", None), "resolution", None)
    res_table = IMAGE_RES_SIZE_INFO.get(str(resolution)) if resolution is not None else None
    if res_table is None or aspect_ratio not in res_table:
        log.warning(
            f"[T2I val] resolution {resolution!r} not found in "
            f"IMAGE_RES_SIZE_INFO[...][{aspect_ratio!r}]; falling back to "
            f"{_T2V_VAL_FALLBACK_RESOLUTION}p val canvas - check model.config.resolution."
        )
        res_table = IMAGE_RES_SIZE_INFO[_T2V_VAL_FALLBACK_RESOLUTION]
    width, height = res_table[aspect_ratio]  # IMAGE_RES_SIZE_INFO stores (W, H)
    return (height, width)


def _resize_and_center_crop_chw(image: torch.Tensor, size_hw: tuple[int, int]) -> torch.Tensor:
    """image: [C,H,W], returns [C,target_h,target_w]."""
    target_h, target_w = size_hw
    _, orig_h, orig_w = image.shape
    scaling_ratio = max(target_h / orig_h, target_w / orig_w)
    resize_h = int(math.ceil(scaling_ratio * orig_h))
    resize_w = int(math.ceil(scaling_ratio * orig_w))
    image = torchvision_F.resize(image, [resize_h, resize_w])  # [C,resize_h,resize_w]
    return torchvision_F.center_crop(image, [target_h, target_w])  # [C,target_h,target_w]


def _load_i2v_condition_frame(vision_path: str, size_hw: tuple[int, int]) -> torch.Tensor:
    """Load raw uint8 condition pixels, returns [3,target_h,target_w]."""
    image = easy_io.load(vision_path, fmt="pil").convert("RGB")
    image_tensor = torchvision_F.pil_to_tensor(image)  # [3,H,W]
    image_tensor = _resize_and_center_crop_chw(image_tensor, size_hw)  # [3,target_h,target_w]
    return image_tensor.to(torch.uint8)  # [3,target_h,target_w]


def _load_i2v_prompt_records(
    prompts_path: str,
    num_prompts: int,
    prompt_indices: list[int] | None = None,
) -> list[dict[str, str]]:
    if not prompts_path:
        raise ValueError(
            "I2V validation sampling needs a JSONL prompts file: set i2v_val_prompts_path on the callback "
            "(records with 'prompt' and 'vision_path')."
        )
    records = easy_io.load(prompts_path, file_format="jsonl")
    if not isinstance(records, list):
        raise ValueError(f"I2V val prompts must be a JSONL list, got {type(records).__name__}: {prompts_path}")

    def _make_prompt_record(record: Any, idx: int) -> dict[str, str]:
        if not isinstance(record, dict):
            raise ValueError(f"I2V val prompt record {idx} must be a JSON object: {prompts_path}")
        prompt = record.get("prompt")
        vision_path = record.get("vision_path")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"I2V val prompt record {idx} is missing a non-empty prompt: {prompts_path}")
        if not isinstance(vision_path, str) or not vision_path.strip():
            raise ValueError(f"I2V val prompt record {idx} is missing a non-empty vision_path: {prompts_path}")
        prompt_record = {
            "prompt": prompt,
            "vision_path": vision_path,
        }
        negative_prompt = record.get("negative_prompt")
        if isinstance(negative_prompt, str) and negative_prompt.strip():
            prompt_record["negative_prompt"] = negative_prompt
        return prompt_record

    if prompt_indices is not None:
        if not prompt_indices:
            raise ValueError(f"I2V val prompt indices must be non-empty when provided: {prompts_path}")
        prompt_records = []
        for idx in prompt_indices:
            if not isinstance(idx, int) or idx < 0:
                raise ValueError(f"I2V val prompt index must be a non-negative integer, got {idx!r}: {prompts_path}")
            if idx >= len(records):
                raise ValueError(
                    f"I2V val prompt index {idx} is out of range for {len(records)} records: {prompts_path}"
                )
            prompt_records.append(_make_prompt_record(records[idx], idx))
        return prompt_records

    prompt_records: list[dict[str, str]] = []
    for idx, record in enumerate(records):
        prompt_records.append(_make_prompt_record(record, idx))
        if len(prompt_records) >= num_prompts:
            break

    if not prompt_records:
        raise ValueError(f"I2V val prompts file has no usable records: {prompts_path}")
    return prompt_records


def resize_image(image: torch.Tensor, size: int = 1024) -> torch.Tensor:
    _, h, w = image.shape
    ratio = size / max(h, w)
    new_h, new_w = int(ratio * h), int(ratio * w)
    return torchvision_F.resize(image, [new_h, new_w])


def _sampling_seeds(iteration: int, batch_size: int) -> list[int]:
    return list(range(iteration, iteration + batch_size))


def _maybe_set_num_conditional_frames(model: Any, data_batch: dict) -> None:
    conditional_frames_probs = getattr(model.config, "conditional_frames_probs", None)
    if conditional_frames_probs is None:
        return
    frames_options = list(conditional_frames_probs.keys())
    weights = list(conditional_frames_probs.values())
    data_batch["num_conditional_frames"] = random.choices(frames_options, weights=weights, k=1)[0]


def _clone_batch_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()  # [...]
    if isinstance(value, list):
        return [_clone_batch_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_batch_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _clone_batch_value(item) for key, item in value.items()}
    return copy.deepcopy(value)


def _repeat_single_item_batch_value(value: Any, batch_size: int) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.clone()  # []
        return torch.cat([value.clone() for _ in range(batch_size)], dim=0)  # [B,...]
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return []
        return [_clone_batch_value(value[0]) for _ in range(batch_size)]
    return copy.deepcopy(value)


def _make_zero_vision_value(value: Any, size_hw: tuple[int, int]) -> Any:
    if isinstance(value, torch.Tensor):
        target_shape = (*value.shape[:-2], *size_hw)
        return torch.zeros(target_shape, dtype=value.dtype, device=value.device)  # [...,target_h,target_w]
    if isinstance(value, list):
        return [_make_zero_vision_value(item, size_hw) for item in value]
    if isinstance(value, tuple):
        return tuple(_make_zero_vision_value(item, size_hw) for item in value)
    return value


def _make_pure_vision_sequence_plans(batch_size: int) -> list[SequencePlan]:
    return [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[],
        )
        for _ in range(batch_size)
    ]


def _make_i2v_sequence_plans(batch_size: int) -> list[SequencePlan]:
    return [
        SequencePlan(
            has_text=True,
            has_vision=True,
            condition_frame_indexes_vision=[0],
        )
        for _ in range(batch_size)
    ]


def _find_first_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _find_first_tensor(item)
            if found is not None:
                return found
    if isinstance(value, dict):
        for item in value.values():
            found = _find_first_tensor(item)
            if found is not None:
                return found
    return None


def _make_i2v_condition_video(condition_frame: torch.Tensor, num_frames: int) -> torch.Tensor:
    """condition_frame: [3,H,W], returns [3,T,H,W]."""
    condition_video = condition_frame.unsqueeze(1).repeat(1, num_frames, 1, 1)  # [3,T,H,W]
    return condition_video  # [3,T,H,W]


def _drop_fixed_prompt_multi_vision_metadata(prompt_batch: dict[str, Any]) -> None:
    for key in _FIXED_PROMPT_SINGLE_VISION_METADATA_KEYS:
        prompt_batch.pop(key, None)


def _make_prompt_source_batch(
    data_batch: dict[str, Any],
    model: Any,
    prompt: str,
    batch_size: int,
    source_index: int = 0,
    target_video_size_hw: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Reuse source metadata but force fixed-shape zero video for fixed-prompt T2V sampling.

    ``target_video_size_hw`` defaults to the training resolution (via ``_t2v_val_size_hw``);
    pass an explicit ``(H, W)`` to override.
    """
    if target_video_size_hw is None:
        target_video_size_hw = _t2v_val_size_hw(model)
    source_batch = {key: slice_batch_item(value, source_index) for key, value in data_batch.items()}
    prompt_batch = {key: _repeat_single_item_batch_value(value, batch_size) for key, value in source_batch.items()}
    video_key = getattr(model, "input_video_key", "video")
    if video_key in prompt_batch:
        prompt_batch[video_key] = _make_zero_vision_value(prompt_batch[video_key], target_video_size_hw)
        prompt_batch.pop("image_size", None)
    _drop_fixed_prompt_multi_vision_metadata(prompt_batch)
    caption_key = getattr(model, "input_caption_key", "caption")
    prompt_batch[caption_key] = [prompt] * batch_size
    if caption_key != "caption" and "caption" in prompt_batch:
        prompt_batch["caption"] = [prompt] * batch_size
    prompt_batch["sequence_plan"] = _make_pure_vision_sequence_plans(batch_size)
    return prompt_batch


def _make_t2i_prompt_source_batch(
    data_batch: dict[str, Any],
    model: Any,
    prompt: str,
    batch_size: int,
    source_index: int = 0,
    target_image_size_hw: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Reuse source metadata but force fixed-shape zero image for fixed-prompt T2I sampling."""
    if target_image_size_hw is None:
        target_image_size_hw = _t2i_val_size_hw(model, _T2I_VAL_ASPECT_RATIO)
    source_batch = {key: slice_batch_item(value, source_index) for key, value in data_batch.items()}
    prompt_batch = {key: _repeat_single_item_batch_value(value, batch_size) for key, value in source_batch.items()}
    image_key = getattr(model, "input_image_key", "images")
    source_image = _find_first_tensor(prompt_batch.get(image_key))
    if source_image is None:
        raise ValueError(f"T2I val prompt sampling requires a source image batch key {image_key!r}.")

    target_h, target_w = target_image_size_hw
    zero_image = torch.zeros(
        (3, target_h, target_w),
        dtype=torch.uint8,
        device=source_image.device,
    )  # [3,H,W]
    prompt_batch[image_key] = [[zero_image.clone()] for _ in range(batch_size)]  # list[list[[3,H,W]]]
    prompt_batch["is_preprocessed"] = False
    prompt_batch.pop("image_size", None)
    _drop_fixed_prompt_multi_vision_metadata(prompt_batch)

    caption_key = getattr(model, "input_caption_key", "caption")
    prompt_batch[caption_key] = [prompt] * batch_size
    if caption_key != "caption" and "caption" in prompt_batch:
        prompt_batch["caption"] = [prompt] * batch_size
    prompt_batch["sequence_plan"] = _make_pure_vision_sequence_plans(batch_size)
    return prompt_batch


def _make_i2v_prompt_source_batch(
    data_batch: dict[str, Any],
    model: Any,
    prompt: str,
    condition_frame: torch.Tensor,
    batch_size: int,
    source_index: int = 0,
    negative_prompt: str | None = None,
) -> dict[str, Any]:
    """Reuse source metadata but replace the video with a fixed I2V conditioning frame.

    ``condition_frame`` is raw uint8 pixels, shaped ``[3,H,W]``. The returned
    batch intentionally sets ``is_preprocessed=False`` so model inference
    normalizes the synthetic I2V video through the standard raw-video path.
    """
    source_batch = {key: slice_batch_item(value, source_index) for key, value in data_batch.items()}
    prompt_batch = {key: _repeat_single_item_batch_value(value, batch_size) for key, value in source_batch.items()}
    video_key = getattr(model, "input_video_key", "video")
    image_key = getattr(model, "input_image_key", "images")
    source_video = _find_first_tensor(prompt_batch.get(video_key))
    if source_video is None and image_key != video_key:
        source_video = _find_first_tensor(prompt_batch.get(image_key))
    if source_video is None:
        raise ValueError(f"I2V val prompt sampling requires a source vision batch key {video_key!r} or {image_key!r}.")
    if source_video.ndim < 4:
        raise ValueError(f"I2V val source video must have at least 4 dims, got shape {tuple(source_video.shape)}.")

    num_frames = int(source_video.shape[-3])
    condition_video = _make_i2v_condition_video(condition_frame, num_frames)  # [3,T,H,W]
    prompt_batch[video_key] = [condition_video.clone() for _ in range(batch_size)]  # list[[3,T,H,W]]
    if image_key != video_key:
        prompt_batch.pop(image_key, None)
    prompt_batch["is_preprocessed"] = False
    prompt_batch.pop("image_size", None)
    _drop_fixed_prompt_multi_vision_metadata(prompt_batch)

    caption_key = getattr(model, "input_caption_key", "caption")
    prompt_batch[caption_key] = [prompt] * batch_size
    if caption_key != "caption" and "caption" in prompt_batch:
        prompt_batch["caption"] = [prompt] * batch_size
    if negative_prompt is not None:
        prompt_batch[f"neg_{caption_key}"] = [negative_prompt] * batch_size
    prompt_batch["sequence_plan"] = _make_i2v_sequence_plans(batch_size)
    return prompt_batch


def is_tp_cp_pp_rank0(model: Any) -> bool:
    """Identify the canonical CP/CFGP replica owner for diagnostic artifacts."""
    return _replica_identity(model, distributed.get_rank())[1]


class EveryNDrawSampleDistilledCosmos3(EveryNDrawSample):
    # Callback groups bind the root training config before on_train_start.
    config: Any
    trainer: Any
    data_parallel_id: int

    def __init__(
        self,
        every_n: int,
        step_size: int = 1,
        n_sample_to_save: int = 128,
        num_sampling_step: int = 4,  # student
        num_sampling_step_teacher: int = 35,  # teacher
        is_sample: bool = True,
        save_s3: bool = False,
        is_ema: bool = False,
        use_negative_prompt: bool = False,
        is_image: bool = False,
        num_samples_per_prompt: int = 2,
        num_prompts: int = 7,
        do_sample_val_prompts: bool = True,
        run_at_start: bool = True,
        n_viz_sample: int = 2,
        val_prompt_mode: str = "t2v",
        t2i_val_aspect_ratio: str = _T2I_VAL_ASPECT_RATIO,
        i2v_val_prompts_path: str = DEFAULT_I2V_VAL_PROMPTS_PATH,
        i2v_val_aspect_ratio: str = _I2V_VAL_ASPECT_RATIO,
        i2v_val_prompt_indices: list[int] | None = None,
    ) -> None:
        super().__init__(
            every_n=every_n,
            step_size=step_size,
            n_viz_sample=n_viz_sample,
            save_s3=save_s3,
            is_ema=is_ema,
            run_at_start=run_at_start,
        )
        self.n_sample_to_save = n_sample_to_save
        self.is_sample = is_sample
        self.use_negative_prompt = use_negative_prompt
        self.num_sampling_step = num_sampling_step
        self.num_sampling_step_teacher = num_sampling_step_teacher
        assert not use_negative_prompt
        self.is_image = is_image
        self.num_samples_per_prompt = num_samples_per_prompt
        self.num_prompts = num_prompts
        self.do_sample_val_prompts = do_sample_val_prompts
        if val_prompt_mode not in _VAL_PROMPT_MODES:
            raise ValueError(f"val_prompt_mode must be one of {sorted(_VAL_PROMPT_MODES)}, got {val_prompt_mode!r}.")
        self.val_prompt_mode = val_prompt_mode
        self.t2i_val_aspect_ratio = t2i_val_aspect_ratio
        self.i2v_val_prompts_path = i2v_val_prompts_path
        self.i2v_val_aspect_ratio = i2v_val_aspect_ratio
        self.i2v_val_prompt_indices = (
            list(i2v_val_prompt_indices) if i2v_val_prompt_indices is not None else list(_I2V_VAL_PROMPT_INDICES)
        )
        self.val_prompts: list[str] = []
        self.val_i2v_records: list[dict[str, str]] = []
        self._i2v_condition_cache: dict[tuple[str, tuple[int, int]], torch.Tensor] = {}

        log.info("Fixed val prompts will be sampled through the model's inference caption path.")

    def _rundir_s3_backend_key(self) -> str | None:
        """Register a dedicated ``s3://rundir/`` backend for sample artifacts."""
        config = getattr(self, "config", None)
        checkpoint = getattr(config, "checkpoint", None)
        object_store = getattr(checkpoint, "save_to_object_store", None)
        if object_store is None or not getattr(object_store, "enabled", False):
            return None

        key = f"interactive_distill_rundir:{object_store.bucket}:{self.config.job.path}"
        if key not in easy_io.backend_instances:
            easy_io.set_s3_backend(
                key=key,
                backend_args={
                    "backend": "s3",
                    "path_mapping": {
                        "s3://rundir/": f"s3://{object_store.bucket}/{self.config.job.path}/",
                    },
                    "s3_credential_path": object_store.credentials,
                },
            )
        return key

    def on_train_start(self, model: Any, iteration: int = 0) -> None:
        config_job = self.config.job
        self.local_dir = f"{config_job.path_local}/{self.name}"
        if distributed.get_rank() == 0:
            os.makedirs(self.local_dir, exist_ok=True)
            log.info(f"Callback: local_dir: {self.local_dir}")

        self.data_parallel_id, _ = _replica_identity(model, self.rank)

        if self.do_sample_val_prompts:
            if self.val_prompt_mode == "t2v":
                self.val_prompts = t2v_text_prompts[: self.num_prompts]
            elif self.val_prompt_mode == "t2i":
                self.val_prompts = t2i_text_prompts[: self.num_prompts]
            elif self.val_prompt_mode == "i2v":
                self.val_i2v_records = _load_i2v_prompt_records(
                    self.i2v_val_prompts_path,
                    self.num_prompts,
                    self.i2v_val_prompt_indices,
                )
                self.val_prompts = [record["prompt"] for record in self.val_i2v_records]
            for prompt in self.val_prompts:
                log.info(f"Registering fixed {self.val_prompt_mode} val prompt: {prompt}")

    @torch.no_grad()
    def every_n_impl(
        self, trainer: Any, model: Any, data_batch: Any, output_batch: Any, loss: Any, iteration: Any
    ) -> None:
        if self.is_ema:
            if not model.config.ema.enabled:
                return
            context = partial(model.ema_scope, "every_n_sampling")
        else:
            context = nullcontext

        if self.is_sample:
            parallel_dims = getattr(model, "parallel_dims", None)
            if parallel_dims is not None and parallel_dims.cp_enabled:
                # The executor has advanced the raw-data window. Synchronize the
                # completed step's owner before encoding; keep the full source batch.
                batch_size = len(data_batch[getattr(model, "input_caption_key", "caption")])
                data_batch = _synchronize_context_parallel_sampling_batch(
                    model, data_batch, batch_size, cp_window_slot_source=trainer.executor
                )
            data_batch = prepare_training_sampling_batch(model, data_batch)
        tag = "ema" if self.is_ema else "reg"
        sample_counter = getattr(trainer, "sample_counter", iteration)
        batch_info = {
            "data": {
                k: convert_to_primitive(v)
                for k, v in data_batch.items()
                if is_primitive(v) or isinstance(v, (list, dict))
            },
            "sample_counter": sample_counter,
            "iteration": iteration,
        }
        if is_tp_cp_pp_rank0(model):
            if self.save_s3 and self.data_parallel_id < self.n_sample_to_save:
                easy_io.dump(
                    batch_info,
                    f"s3://rundir/{self.name}/BatchInfo_ReplicateID{self.data_parallel_id:04d}_Iter{iteration:09d}.json",
                    backend_key=self._rundir_s3_backend_key(),
                )

        log.debug("entering, every_n_impl", rank0_only=False)
        with _sampling_observation_scope(model), context():
            log.debug("entering, ema", rank0_only=False)
            # we only use rank0 and rank to generate images and save
            # other rank run forward pass to make sure it works for FSDP
            log.debug("entering, fsdp", rank0_only=False)
            sample_img_fp = None
            val_sample_img_fp = None
            MSE = None
            if self.is_sample:
                log.debug("entering, sample", rank0_only=False)
                sample_img_fp, MSE = self.sample(
                    trainer,
                    model,
                    data_batch,
                    output_batch,
                    loss,
                    iteration,
                )
                if self.do_sample_val_prompts:
                    val_sample_img_fp = self.sample_val_prompts(
                        trainer,
                        model,
                        data_batch,
                        output_batch,
                        loss,
                        iteration,
                    )
                log.debug("done, sample", rank0_only=False)

            log.debug("waiting for all ranks to finish", rank0_only=False)
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
        if wandb.run and self.rank == 0:
            sample_counter = getattr(trainer, "sample_counter", iteration)
            data_type = "image" if model.is_image_batch(data_batch) else "video"
            tag += f"_{data_type}"
            info = {
                "trainer/global_step": iteration,
                "sample_counter": sample_counter,
            }

            caption = f"{sample_counter}, top=student@{self.num_sampling_step},middle=teacher@{[self.num_sampling_step, self.num_sampling_step_teacher]},bottom=raw"
            if self.is_sample and sample_img_fp is not None:
                info[f"{self.name}/{tag}_sample"] = wandb.Image(sample_img_fp, caption=caption)
                if MSE is not None:
                    info[f"{self.name}/{tag}_MSE"] = MSE
                if self.do_sample_val_prompts and val_sample_img_fp is not None:
                    val_caption = (
                        f"{sample_counter}, fixed val prompts, student@{self.num_sampling_step}, "
                        f"{len(self.val_prompts)} prompts x {self.num_samples_per_prompt} samples"
                    )
                    info[f"{self.name}/{tag}_val_prompts_sample"] = wandb.Image(val_sample_img_fp, caption=val_caption)
            wandb.log(
                info,
                step=iteration,
            )
        torch.cuda.empty_cache()

    @staticmethod
    def _decode_vision_items(model: Any, latents: list[torch.Tensor]) -> list[torch.Tensor]:
        """Decode per-sample vision latents while preserving variable shapes."""
        return [model.decode(lat) for lat in latents]  # list[[1,C,T,H,W]]

    @staticmethod
    def _padding_shape(rows: list[list[torch.Tensor]]) -> tuple[int, int, int]:
        decoded_items = [item for row in rows for item in row]
        max_w = max(item.shape[-1] for item in decoded_items)
        max_h = max(item.shape[-2] for item in decoded_items)
        t_crop = min(item.shape[-3] for item in decoded_items)
        return max_w, max_h, t_crop

    @staticmethod
    def _pad_vision_row(items: list[torch.Tensor], max_w: int, max_h: int, t_crop: int) -> torch.Tensor:
        return pad_images_and_cat(items, max_w, max_h, t_crop)  # [B,C,T,max_h,max_w]

    @staticmethod
    def _vision_item_rows_by_sample(
        items: list[torch.Tensor],
        num_vision_items_per_sample: list[int] | None,
    ) -> list[list[torch.Tensor]]:
        if num_vision_items_per_sample is None:
            return [items]  # list[list[[1,C,T,H,W]]]
        if not num_vision_items_per_sample:
            return [items]  # list[list[[1,C,T,H,W]]]
        if sum(num_vision_items_per_sample) != len(items):
            raise ValueError(
                "num_vision_items_per_sample must sum to the number of decoded vision items, "
                f"got counts={num_vision_items_per_sample} and {len(items)} items."
            )

        items_by_sample: list[list[torch.Tensor]] = []
        item_offset = 0
        for num_items in num_vision_items_per_sample:
            sample_items = items[item_offset : item_offset + num_items]  # list[[1,C,T,H,W]]
            items_by_sample.append(sample_items)
            item_offset += num_items

        if len(set(num_vision_items_per_sample)) != 1:
            log.warning(
                "Decoded vision items have ragged per-sample counts; visualizing only the final item per sample."
            )
            return [[sample_items[-1] for sample_items in items_by_sample]]  # list[list[[1,C,T,H,W]]]

        num_items_per_sample = num_vision_items_per_sample[0]
        return [
            [sample_items[item_idx] for sample_items in items_by_sample] for item_idx in range(num_items_per_sample)
        ]  # list[list[[1,C,T,H,W]]]

    def _get_i2v_condition_frame(self, vision_path: str, size_hw: tuple[int, int]) -> torch.Tensor:
        cache_key = (vision_path, size_hw)
        if cache_key not in self._i2v_condition_cache:
            self._i2v_condition_cache[cache_key] = _load_i2v_condition_frame(vision_path, size_hw)  # [3,H,W]
        return self._i2v_condition_cache[cache_key]  # [3,H,W]

    @timer("EveryNDrawSample: perform sampling from current training data batch.")
    def sample(
        self, trainer: Any, model: Any, data_batch: Any, output_batch: Any, loss: Any, iteration: Any
    ) -> tuple[str | None, float | None]:
        """
        Perform sampling from the current *training data batch*.
        Args:
            skip_save: to make sure FSDP can work, we run forward pass on all ranks even though we only save on rank 0 and 1
        """

        tag = "ema" if self.is_ema else "reg"
        _maybe_set_num_conditional_frames(model, data_batch)
        gen_data_clean = model.get_data_and_condition(data_batch)
        batch_size = gen_data_clean.batch_size

        to_show = []
        seeds = _sampling_seeds(iteration, batch_size)
        result_student = trainer.executor.generate_samples_from_batch(
            data_batch,
            net=model.net,
            sampler=model.fixed_step_sampler,
            n_sample=batch_size,
            num_steps=self.num_sampling_step,
            seed=seeds,
        )
        sample_student_items = self._decode_vision_items(model, result_student["vision"])

        teacher_rows = []
        for sample_steps in [self.num_sampling_step, self.num_sampling_step_teacher]:
            result_teacher = trainer.executor.generate_samples_from_batch(
                data_batch,
                net=model.net_teacher,
                n_sample=batch_size,
                num_steps=sample_steps,
                seed=seeds,
            )
            teacher_rows.append(self._decode_vision_items(model, result_teacher["vision"]))

        sample_teacher_items = teacher_rows[-1]
        mse_terms = [
            torch.mean((sample_student.float() - sample_teacher.float()) ** 2)
            for sample_student, sample_teacher in zip(sample_student_items, sample_teacher_items, strict=True)
        ]
        MSE = torch.stack(mse_terms).mean()  # scalar
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(MSE, op=dist.ReduceOp.AVG)

        raw_data_items = self._decode_vision_items(model, gen_data_clean.x0_tokens_vision)
        raw_data_rows = self._vision_item_rows_by_sample(
            raw_data_items,
            getattr(gen_data_clean, "num_vision_items_per_sample", None),
        )
        max_w, max_h, t_crop = self._padding_shape([sample_student_items, *teacher_rows, *raw_data_rows])
        to_show.append(self._pad_vision_row(sample_student_items, max_w, max_h, t_crop).float().cpu())
        for teacher_items in teacher_rows:
            to_show.append(self._pad_vision_row(teacher_items, max_w, max_h, t_crop).float().cpu())
        for raw_data_row in raw_data_rows:
            to_show.append(self._pad_vision_row(raw_data_row, max_w, max_h, t_crop).float().cpu())
        # visualize input video
        if "hint_key" in data_batch:
            hint = data_batch[data_batch["hint_key"]]
            for idx in range(0, hint.size(1), 3):
                x_rgb = hint[:, idx : idx + 3]  # [B,3,T,H,W]
                x_rgb_items = [x_rgb[i : i + 1] for i in range(x_rgb.shape[0])]  # list[[1,3,T,H,W]]
                to_show.append(self._pad_vision_row(x_rgb_items, max_w, max_h, t_crop).float().cpu())

        base_fp_wo_ext = f"{tag}_ReplicateID{self.data_parallel_id:04d}_Sample_Iter{iteration:09d}"

        if is_tp_cp_pp_rank0(model):
            local_path = self.run_save(to_show, batch_size, base_fp_wo_ext)
            return local_path, MSE.cpu().item()
        return None, None

    @timer("EveryNDrawSample: perform sampling from fixed val prompts.")
    def sample_val_prompts(
        self, trainer: Any, model: Any, data_batch: Any, output_batch: Any, loss: Any, iteration: Any
    ) -> str | None:
        """
        Perform sampling from the fixed pre-defined val prompts.
        Args:
            skip_save: to make sure FSDP can work, we run forward pass on all ranks even though we only save on rank 0 and 1
        """

        tag = "ema" if self.is_ema else "reg"

        to_show = []
        if not self.val_prompts:
            log.warning("Skipping fixed val prompt sampling because no prompts are registered.")
            return None

        for prompt_idx, prompt in enumerate(self.val_prompts):
            has_negative_prompt = False
            if self.val_prompt_mode == "i2v":
                record = self.val_i2v_records[prompt_idx]
                target_video_size_hw = _i2v_val_size_hw(self.i2v_val_aspect_ratio)
                condition_frame = self._get_i2v_condition_frame(
                    record["vision_path"],
                    target_video_size_hw,
                )  # [3,H,W]
                negative_prompt = record.get("negative_prompt")
                prompt_batch = _make_i2v_prompt_source_batch(
                    data_batch=data_batch,
                    model=model,
                    prompt=prompt,
                    condition_frame=condition_frame,
                    batch_size=self.num_samples_per_prompt,
                    negative_prompt=negative_prompt,
                )
                has_negative_prompt = negative_prompt is not None
                log.info(f"Generating with I2V prompt and condition frame {record['vision_path']}: {prompt}")
            elif self.val_prompt_mode == "t2i":
                prompt_batch = _make_t2i_prompt_source_batch(
                    data_batch=data_batch,
                    model=model,
                    prompt=prompt,
                    batch_size=self.num_samples_per_prompt,
                    target_image_size_hw=_t2i_val_size_hw(model, self.t2i_val_aspect_ratio),
                )
                log.info(f"Generating with T2I prompt: {prompt}")
            else:
                prompt_batch = _make_prompt_source_batch(
                    data_batch=data_batch,
                    model=model,
                    prompt=prompt,
                    batch_size=self.num_samples_per_prompt,
                )
                log.info(f"Generating with prompt: {prompt}")

            # generate samples (we are already inside a @torch.no_grad() scope from every_n_impl)
            result = trainer.executor.generate_samples_from_batch(
                prompt_batch,
                net=model.net,
                sampler=model.fixed_step_sampler,
                seed=_sampling_seeds(1 + prompt_idx * self.num_samples_per_prompt, self.num_samples_per_prompt),
                num_steps=self.num_sampling_step,
                has_negative_prompt=has_negative_prompt,
            )
            video_items = self._decode_vision_items(model, result["vision"])
            max_w, max_h, t_crop = self._padding_shape([video_items])
            video = self._pad_vision_row(video_items, max_w, max_h, t_crop)  # [B,C,T,H,W]

            # move final video to CPU and detach to break GPU refs
            video_cpu = video.detach().float().cpu()
            to_show.append(video_cpu)

            # delete large GPU objects and free cache immediately
            del result
            del video
            torch.cuda.synchronize()  # optional but helpful to ensure kernels finished
            torch.cuda.empty_cache()

        base_fp_wo_ext = f"0_{tag}_Sample_Iter{iteration:09d}"

        if is_tp_cp_pp_rank0(model) and self.data_parallel_id == 0:
            return self.run_save(to_show, self.num_samples_per_prompt, base_fp_wo_ext)
        return None

    def run_save(self, to_show: list[torch.Tensor], batch_size: int, base_fp_wo_ext: str) -> str | None:
        samples = (1.0 + torch.stack(to_show, dim=0).clamp(-1, 1)) / 2.0  # [N_rows,B,C,T,H,W]
        is_single_frame = samples.shape[3] == 1
        n_viz_sample = min(batch_size, self.n_viz_sample)
        samples = samples[:, :n_viz_sample]  # [N_rows,B',C,T,H,W]

        # ! we only save first n_sample_to_save video!
        video_grid = rearrange(samples, "n b c t h w -> c t (n h) (b w)")  # [C,T,N_rows*H,B'*W]
        if self.save_s3 and self.data_parallel_id < self.n_sample_to_save:
            save_img_or_video(
                video_grid,
                f"s3://rundir/{self.name}/{base_fp_wo_ext}",
                fps=self.fps,
                backend_key=self._rundir_s3_backend_key(),
            )

        file_base_fp = f"{base_fp_wo_ext}_resize.jpg"
        local_path = f"{self.local_dir}/{file_base_fp}"

        if self.rank == 0 and wandb.run:
            if is_single_frame:
                samples = rearrange(samples, "n b c t h w -> t c (n h) (b w)")  # [1,C,N_rows*H,B'*W]
                image_grid = torchvision.utils.make_grid(samples, nrow=1, padding=0, normalize=False)
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                torchvision.utils.save_image(resize_image(image_grid, 1024), local_path, nrow=1, scale_each=True)
            else:
                num_frames = samples.shape[3]
                preview_frame_indices = [0, num_frames // 2, num_frames - 1]
                samples = samples[:, :, :, preview_frame_indices]  # [N_rows,B',C,3,H,W]
                samples = rearrange(samples, "n b c t h w -> 1 c (n h) (b t w)")  # [1,C,N_rows*H,B'*3*W]
                image_grid = torchvision.utils.make_grid(samples, nrow=1, padding=0, normalize=False)
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                torchvision.utils.save_image(resize_image(image_grid, 1024), local_path, nrow=1, scale_each=True)
            return local_path
        return None
