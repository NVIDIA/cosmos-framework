# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Offline parity with a second upstream pipeline, including class conditioning."""

import json
from pathlib import Path

import pytest
import torch

from cosmos_framework.runtime.backends.diffusers.backend import build_diffusers
from cosmos_framework.runtime.backends.diffusers.dit import DiTAdapter

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("scheduler", ["DDIMScheduler", "DPMSolverMultistepScheduler"])
def test_dit_offline_prediction_matches_upstream(tmp_path: Path, scheduler: str) -> None:
    diffusers = pytest.importorskip("diffusers")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        reference = diffusers.DiTPipeline(
            transformer=diffusers.DiTTransformer2DModel(
                sample_size=8,
                patch_size=2,
                in_channels=4,
                out_channels=8,
                num_layers=1,
                num_attention_heads=2,
                attention_head_dim=16,
                num_embeds_ada_norm=1000,
                norm_type="ada_norm_zero",
            ).eval(),
            vae=diffusers.AutoencoderKL(
                down_block_types=("DownEncoderBlock2D",),
                up_block_types=("UpDecoderBlock2D",),
                block_out_channels=(16,),
                norm_num_groups=4,
                sample_size=8,
                latent_channels=4,
            ).eval(),
            scheduler=getattr(diffusers, scheduler)(num_train_timesteps=10),
        )
    reference.save_pretrained(str(tmp_path), safe_serialization=True)
    runtime = build_diffusers(
        pretrained_model_name_or_path=tmp_path,
        task="class-to-image",
        adapter=DiTAdapter(),
        local_files_only=True,
        device="cpu",
    )
    labels = [999, 1]
    options = {"num_inference_steps": 2, "guidance_scale": 2.0}
    expected = reference(class_labels=labels, generator=torch.Generator().manual_seed(42), **options).images
    batch = runtime.prepare_inputs({"class_labels": labels})
    actual = runtime.predict(batch, seed=42, **options)
    assert len(actual) == len(expected) == 2
    for image, target in zip(actual, expected, strict=True):
        assert image.mode == target.mode == "RGB" and image.size == target.size == (8, 8)
        assert image.tobytes() == target.tobytes()
    assert "generator" not in batch
    with pytest.raises(ValueError, match="class_labels"):
        runtime.prepare_inputs({"class_labels": [1000]})
    with pytest.raises(ValueError, match="Unsupported request"):
        build_diffusers(
            pretrained_model_name_or_path=tmp_path, task="class-to-image", adapter=DiTAdapter(), mode="train"
        )


@pytest.mark.parametrize("classes", [999, 1000.0, None])
def test_invalid_dit_classes_rejected_before_loading(tmp_path: Path, classes: int | float | None) -> None:
    index = {
        "_class_name": "DiTPipeline",
        "transformer": ["diffusers", "DiTTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "DDIMScheduler"],
    }
    (tmp_path / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    for name in ("transformer", "vae", "scheduler"):
        directory = tmp_path / name
        directory.mkdir()
        if name == "scheduler":
            (directory / "scheduler_config.json").write_text("{}", encoding="utf-8")
        else:
            config = {"num_embeds_ada_norm": classes} if name == "transformer" else {}
            (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (directory / "diffusion_pytorch_model.safetensors").write_bytes(b"must not load")
    with pytest.raises(ValueError, match="1000-class"):
        build_diffusers(
            pretrained_model_name_or_path=tmp_path,
            task="class-to-image",
            adapter=DiTAdapter(),
            local_files_only=True,
        )
