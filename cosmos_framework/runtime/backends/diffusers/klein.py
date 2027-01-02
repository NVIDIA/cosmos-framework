# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Task-specific validation and dispatch for the upstream FLUX.2 Klein Base 4B pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from PIL import Image

if TYPE_CHECKING:
    import torch

    from cosmos_framework.runtime.backends.diffusers.backend import DiffusersSpec


@dataclass(frozen=True)
class KleinProcessor:
    """Keep the original tokenizer and task metadata. Diffusers performs encoding exactly once."""

    tokenizer: Any
    task: str
    mode: str


def _check_profile(file: Path, expected: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {file}")
    for key, value in expected.items():
        if data.get(key) != value or type(data.get(key)) is not type(value):
            raise ValueError(f"Klein Base 4B requires {key}={value!r} in {file}, got {data.get(key)!r}")
    return data


def _check_options(options: dict[str, Any]) -> None:
    for key in ("width", "height", "num_inference_steps", "num_images_per_prompt"):
        if key in options:
            value = options[key]
            if type(value) is not int or value <= 0 or (key in ("width", "height") and value % 16):
                raise ValueError(f"Invalid {key}={value!r}. Counts must be positive and dimensions divisible by 16.")
    scale = options.get("guidance_scale", 4.0)
    if type(scale) not in (float, int) or not math.isfinite(scale) or scale < 0:
        raise ValueError("Expected a finite, nonnegative guidance_scale")
    if options.get("output_type", "pil") != "pil" or options.get("return_dict", True) is not True:
        raise ValueError("Klein inference returns PIL images and requires the upstream structured output")


@dataclass(frozen=True)
class KleinAdapter:
    """Translate CF samples into Klein calls without registering any model parameters."""

    upstream_parity: bool = False

    tasks: ClassVar[tuple[str, ...]] = ("text-to-image", "image-to-image")
    supports_inference: ClassVar[bool] = True
    supports_training: ClassVar[bool] = True
    training_tasks: ClassVar[tuple[str, ...]] = ("text-to-image",)
    training_stages: ClassVar[tuple[str, ...]] = ("full", "lora")

    def validate_snapshot(self, path: Path) -> None:
        """Reject distilled or incompatible families before loading weights."""
        tokenizer = _check_profile(path / "tokenizer/tokenizer_config.json", {})
        template = path / "tokenizer/chat_template.jinja"
        inline = tokenizer.get("chat_template")
        if not (isinstance(inline, str) and inline.strip()) and not (
            template.is_file() and template.read_text(encoding="utf-8").strip()
        ):
            raise ValueError("Klein Base 4B requires the Qwen chat template")
        index = _check_profile(
            path / "model_index.json",
            {
                "_class_name": "Flux2KleinPipeline",
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                "text_encoder": ["transformers", "Qwen3ForCausalLM"],
                "tokenizer": ["transformers", "Qwen2TokenizerFast"],
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            },
        )
        if index.get("is_distilled", False) is not False:
            raise ValueError("Klein Base 4B does not support a distilled pipeline")
        # The official sampler and the supervised path both divide timesteps by 1000.
        _check_profile(
            path / "scheduler/scheduler_config.json",
            {"_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000},
        )
        transformer = _check_profile(
            path / "transformer/config.json",
            {
                "_class_name": "Flux2Transformer2DModel",
                "in_channels": 128,
                "num_layers": 5,
                "num_single_layers": 20,
                "num_attention_heads": 24,
                "attention_head_dim": 128,
                "joint_attention_dim": 7680,
                "axes_dims_rope": [32, 32, 32, 32],
                "guidance_embeds": False,
                "patch_size": 1,
            },
        )
        if transformer.get("out_channels") not in (None, 128):
            raise ValueError("Klein Base 4B requires 128 output channels")
        _check_profile(
            path / "text_encoder/config.json",
            {"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36},
        )
        _check_profile(
            path / "vae/config.json",
            {"_class_name": "AutoencoderKLFlux2", "latent_channels": 32, "patch_size": [2, 2]},
        )

    def build_model(self, spec: DiffusersSpec) -> Any:
        import torch

        if spec.mode == "train":
            spec.training_recipe = "klein-upstream" if self.upstream_parity else "klein"
        if spec.mode == "train" and spec.dtype == torch.float16:
            raise ValueError("Klein training supports bfloat16 or float32")
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline

        return spec.load(Flux2KleinPipeline)

    def primary_module(self, model: Any) -> torch.nn.Module:
        return model.transformer

    def build_processor(self, spec: DiffusersSpec, model: Any) -> KleinProcessor:
        return KleinProcessor(tokenizer=model.tokenizer, task=spec.task, mode=spec.mode)

    def prepare_inputs(self, samples: Mapping[str, Any], processor: KleinProcessor, *, config: Any) -> dict[str, Any]:
        batch = dict(samples)
        if processor.mode == "train":
            return batch
        prompt = batch.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a non-empty prompt")
        image = batch.get("image")
        if processor.task == "image-to-image":
            images = image if isinstance(image, list) else [image]
            if not images or not all(isinstance(item, Image.Image) for item in images):
                raise ValueError("image-to-image requires an image or an ordered list of PIL images")
            batch["image"] = list(images)
        elif image is not None:
            raise ValueError("Reference images require task='image-to-image'")
        return batch

    def predict(self, model: Any, batch: dict[str, Any], options: dict[str, Any]) -> Any:
        if "prompt" in options or "image" in options or batch.keys() & options.keys():
            raise ValueError("Pass prompt and image in the sample and supply each generation option once")
        request = {**batch, **options}
        _check_options(request)
        if "seed" in request:
            seed = request.pop("seed")
            if type(seed) is not int or request.get("generator") is not None:
                raise ValueError("Supply an integer seed or a generator, never both")
            import torch

            request["generator"] = torch.Generator(device=model.device).manual_seed(seed)
        # The official pipeline resets its scheduler at each call and handles image order and CFG.
        return model(**request)

    def postprocess(self, raw: Any) -> list[Image.Image]:
        return raw.images

    def configure_training(self, model: Any, stage: str | None) -> None:
        from cosmos_framework.trainer.pipelines.diffusers.klein import configure_training

        configure_training(model, stage, upstream_parity=self.upstream_parity)

    def forward_train(self, model: Any, batch: dict[str, Any]) -> Any:
        from cosmos_framework.trainer.pipelines.diffusers.klein import forward_train

        return forward_train(model, batch, upstream_parity=self.upstream_parity)

    def compute_loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
        from cosmos_framework.trainer.pipelines.diffusers.klein import compute_loss

        return compute_loss(output, batch)
