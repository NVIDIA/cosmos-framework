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
"""Opt-in training callback sampling through the trainer's existing executor."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist

from cosmos_framework.callbacks.every_n import EveryN
from cosmos_framework.inference.inferencer import Inferencer
from cosmos_framework.inference.postprocessing.media import save_img_or_video
from cosmos_framework.inference.preprocessing.vision_batch import prepare_vision_batch

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase
    from cosmos_framework.trainer.trainer import Trainer


class VisionSamplingCallback(EveryN):
    """Periodically run T2I/T2V/I2V without constructing another model.

    Register explicitly in ``config.trainer.callbacks``. Every rank participates:
    rank zero's selected captions/first frames are broadcast so replicated, FSDP,
    and model-parallel ranks execute the same sampling request. Only rank zero
    writes artifacts. The network's existing parallel layout is never changed.
    The shared executor selects raw/EMA weights and restores training state.

    Recoverable generation errors are coordinated before any artifacts are
    written, provided every rank can leave generation and the process group
    remains usable. Failures inside model collectives or a lost worker still
    require the distributed runtime's failure handling.

    This callback uses the existing UniPC vision generation path. It does not
    implement distilled sampling, multi-view, audio, action or autoregression.
    """

    every_n: int
    output_dir: Path
    mode: str
    max_samples: int
    seed: int
    use_ema: bool
    options: dict[str, Any]
    inferencer: Inferencer | None
    last_output_paths: list[Path]

    def __init__(
        self,
        *,
        every_n: int,
        output_dir: str,
        mode: str,
        height: int,
        width: int,
        num_frames: int,
        fps: int = 24,
        max_samples: int = 1,
        seed: int = 1,
        num_steps: int = 35,
        guidance: float = 1.5,
        shift: float = 5.0,
        guidance_interval: tuple[float, float] | None = None,
        normalize_cfg: bool = False,
        system_prompt: str | None = None,
        use_ema: bool = False,
    ) -> None:
        if every_n < 1 or max_samples < 1:
            raise ValueError("every_n and max_samples must be positive.")
        if mode not in {"text2image", "text2video", "image2video"}:
            raise ValueError("Vision sampling supports text2image, text2video and image2video only.")
        if min(height, width, num_frames, fps, num_steps) < 1 or shift <= 0:
            raise ValueError("Output dimensions, fps, num_steps and shift must be positive.")
        if (mode == "text2image") != (num_frames == 1):
            raise ValueError("T2I requires one frame; T2V/I2V require more than one frame.")
        super().__init__(every_n=every_n, barrier_after_run=True)
        self.output_dir = Path(output_dir)
        self.mode = mode
        self.max_samples = max_samples
        self.seed = seed
        self.use_ema = use_ema
        self.options = {
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "fps": fps,
            "num_steps": num_steps,
            "guidance": guidance,
            "shift": shift,
            "guidance_interval": guidance_interval,
            "normalize_cfg": normalize_cfg,
            "system_prompt": system_prompt,
            "use_ema": use_ema,
        }
        self.inferencer = None
        self.last_output_paths = []

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        executor = self.trainer.executor
        if executor.pipeline is not model:
            raise ValueError("Sampling callback must use the trainer's existing pipeline and executor.")
        if not callable(getattr(executor, "generate", None)):
            raise TypeError("Sampling callback requires a generation-capable executor.")
        config = getattr(model, "config", None)
        if self.use_ema and not getattr(getattr(config, "ema", None), "enabled", False):
            raise ValueError("EMA sampling requires an EMA-enabled training pipeline.")
        if getattr(config, "video_temporal_causal", False):
            raise ValueError("VisionSamplingCallback requires a noncausal transformer; autoregression is unsupported.")
        self.inferencer = Inferencer.from_executor(executor)

    def _prepare_request(self, model: PipelineBase, data_batch: dict[str, Any]) -> dict[str, Any]:
        captions = data_batch.get(model.input_caption_key)
        count = 1 if isinstance(captions, str) else min(len(captions), self.max_samples)
        conditioning_key = model.input_image_key if model.input_image_key in data_batch else model.input_video_key
        request = prepare_vision_batch(
            data_batch,
            mode=self.mode,
            count=count,
            height=self.options["height"],
            width=self.options["width"],
            num_frames=self.options["num_frames"],
            caption_key=model.input_caption_key,
            conditioning_key=conditioning_key,
        )
        # Only selected first frames cross ranks, never the training batch or
        # model parameters. CPU tensors keep the object collective portable.
        request["conditioning_images"] = [
            None if image is None else image.cpu() for image in request["conditioning_images"]
        ]
        return {**request, "seed": [self.seed + index for index in range(count)], **self.options}

    @staticmethod
    def _broadcast(value: Any, device: torch.device, *, src: int = 0) -> Any:
        if dist.is_available() and dist.is_initialized():
            objects = [value]
            dist.broadcast_object_list(objects, src=src, device=device)
            return objects[0]
        return value

    def _save(self, generated: list[torch.Tensor], request: dict[str, Any], iteration: int) -> None:
        expected = (1, 3, self.options["num_frames"], self.options["height"], self.options["width"])
        if len(generated) != len(request["prompts"]) or any(tuple(value.shape) != expected for value in generated):
            raise ValueError("Sampling returned an unexpected batch/frame geometry.")
        directory = self.output_dir / f"iteration_{iteration:08d}"
        directory.mkdir(parents=True, exist_ok=True)
        extension = ".jpg" if self.options["num_frames"] == 1 else ".mp4"
        self.last_output_paths = []
        for index, pixels in enumerate(generated):
            path = directory / f"{self.mode}-{index:03d}"
            save_img_or_video(((pixels[0].float() + 1) / 2).clamp(0, 1), str(path), fps=self.options["fps"])
            self.last_output_paths.append(path.with_suffix(extension))
        metadata = {key: value for key, value in request.items() if key != "conditioning_images"}
        metadata.update(mode=self.mode, iteration=iteration)
        (directory / f"{self.mode}-requests.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def every_n_impl(
        self,
        trainer: Trainer,
        model: PipelineBase,
        data_batch: dict[str, Any],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int,
    ) -> None:
        if self.inferencer is None:
            self.on_train_start(model, iteration)
        assert self.inferencer is not None
        executor = trainer.executor
        if self.inferencer.executor is not executor or executor.pipeline is not model:
            raise ValueError("The training pipeline/executor changed after callback initialization.")
        distributed = dist.is_available() and dist.is_initialized()
        rank = dist.get_rank() if distributed else 0
        world_size = dist.get_world_size() if distributed else 1
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        devices = [executor.device] if executor.device.type == "cuda" else []
        try:
            # Include request adaptation and media writers: first-time imports
            # in those paths must not advance a training job's RNG streams.
            with torch.random.fork_rng(devices=devices):
                payload: dict[str, Any] | None = None
                if rank == 0:
                    try:
                        payload = {"request": self._prepare_request(model, data_batch), "error": None}
                    except Exception as error:
                        payload = {"request": None, "error": f"{type(error).__name__}: {error}"}
                payload = self._broadcast(payload, executor.device)
                assert payload is not None
                if payload["error"] is not None:
                    raise ValueError(f"Sampling request failed on rank zero: {payload['error']}")
                request = payload["request"]
                # Reserve the status scalar before generation so reporting a
                # caught OOM does not need another device allocation for it.
                failure_rank = (
                    torch.full((), world_size, dtype=torch.int64, device=executor.device) if world_size > 1 else None
                )
                generated: list[torch.Tensor] = []
                generation_error = None
                try:
                    generated = self.inferencer.generate(**request)
                except Exception as error:
                    if failure_rank is None:
                        raise
                    generation_error = f"{type(error).__name__}: {error}"
                    failure_rank.fill_(rank)
                if failure_rank is not None:
                    # Every rank must finish this vote before rank zero saves.
                    # Report one deterministic failure if several ranks fail.
                    dist.all_reduce(failure_rank, op=dist.ReduceOp.MIN)
                    first_failure_rank = int(failure_rank.item())
                    if first_failure_rank < world_size:
                        # Successful ranks no longer need decoded tensors;
                        # release them before broadcasting the error details.
                        generated = []
                        generation_error = self._broadcast(generation_error, executor.device, src=first_failure_rank)
                        raise RuntimeError(
                            f"Sampling generation failed on rank {first_failure_rank}: {generation_error}"
                        )
                save_error = None
                if rank == 0:
                    try:
                        self._save(generated, request, iteration)
                    except Exception as error:
                        save_error = f"{type(error).__name__}: {error}"
                save_error = self._broadcast(save_error, executor.device)
                if save_error is not None:
                    raise RuntimeError(f"Sampling artifact write failed on rank zero: {save_error}")
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
