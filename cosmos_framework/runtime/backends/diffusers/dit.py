# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""An explicit class-to-image adapter for the upstream DiT pipeline."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import torch
    from PIL import Image

    from cosmos_framework.runtime.backends.diffusers.backend import DiffusersSpec


class DiTAdapter:
    """Use integer class labels with Diffusers' ImageNet DiT models."""

    tasks: ClassVar[tuple[str, ...]] = ("class-to-image",)
    supports_inference: ClassVar[bool] = True
    supports_training: ClassVar[bool] = False
    training_stages: ClassVar[tuple[str, ...]] = ()

    def validate_snapshot(self, path: Path) -> None:
        index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
        if (
            index.get("_class_name") != "DiTPipeline"
            or index.get("transformer") != ["diffusers", "DiTTransformer2DModel"]
            or index.get("vae") != ["diffusers", "AutoencoderKL"]
            or index.get("scheduler")
            not in (
                ["diffusers", "DDIMScheduler"],
                ["diffusers", "DPMSolverMultistepScheduler"],
            )
        ):
            raise ValueError("Expected a DiTPipeline with a DiT Transformer, KL VAE and DDIM or DPM solver")

        # Upstream DiTPipeline uses 1000 as the unconditional label during guidance.
        config = json.loads((path / "transformer/config.json").read_text(encoding="utf-8"))
        classes = config.get("num_embeds_ada_norm")
        if type(classes) is not int or classes != 1000:
            raise ValueError("DiT requires the 1000-class ImageNet label set")

    def build_model(self, spec: DiffusersSpec) -> Any:
        from diffusers.pipelines.dit.pipeline_dit import DiTPipeline

        return spec.load(DiTPipeline)

    def primary_module(self, model: Any) -> torch.nn.Module:
        return model.transformer

    def build_processor(self, spec: DiffusersSpec, model: Any) -> int:
        return model.transformer.config.num_embeds_ada_norm

    def prepare_inputs(self, samples: Mapping[str, Any], processor: int, *, config: Any) -> dict[str, Any]:
        labels = samples.get("class_labels")
        if (
            not isinstance(labels, list)
            or not labels
            or any(type(x) is not int or not 0 <= x < processor for x in labels)
        ):
            raise ValueError(f"Expected a list of class_labels in [0, {processor})")
        return {**samples, "class_labels": list(labels)}

    def predict(self, model: Any, batch: dict[str, Any], options: dict[str, Any]) -> Any:
        if "class_labels" in options or batch.keys() & options.keys():
            raise ValueError("Pass class_labels in the sample and supply each generation option once")
        request = {**batch, **options}
        if request.get("output_type", "pil") != "pil" or request.get("return_dict", True) is not True:
            raise ValueError("DiT inference requires structured PIL output")
        if "seed" in request:
            import torch

            seed = request.pop("seed")
            if type(seed) is not int or request.get("generator") is not None:
                raise ValueError("Supply an integer seed or a generator")
            request["generator"] = torch.Generator(device=model.device).manual_seed(seed)
        return model(**request)

    def postprocess(self, raw: Any) -> list[Image.Image]:
        return raw.images

    def configure_training(self, model: Any, stage: str | None) -> None:
        raise NotImplementedError("DiT supports inference only")

    def forward_train(self, model: Any, batch: dict[str, Any]) -> Any:
        raise NotImplementedError("DiT supports inference only")

    def compute_loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError("DiT supports inference only")
