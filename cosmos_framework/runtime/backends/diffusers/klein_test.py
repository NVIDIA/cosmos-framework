# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Klein Base 4B profile validation and request lifecycle, with no model downloads."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from cosmos_framework.runtime.backends.diffusers.klein import KleinAdapter, KleinProcessor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    metadata = {
        "tokenizer/tokenizer_config.json": {"chat_template": "test"},
        "model_index.json": {
            "_class_name": "Flux2KleinPipeline",
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "Qwen3ForCausalLM"],
            "tokenizer": ["transformers", "Qwen2TokenizerFast"],
            "transformer": ["diffusers", "Flux2Transformer2DModel"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        },
        "scheduler/scheduler_config.json": {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "num_train_timesteps": 1000,
        },
        "transformer/config.json": {
            "_class_name": "Flux2Transformer2DModel",
            "num_layers": 5,
            "num_single_layers": 20,
            "num_attention_heads": 24,
            "attention_head_dim": 128,
            "in_channels": 128,
            "joint_attention_dim": 7680,
            "axes_dims_rope": [32, 32, 32, 32],
            "guidance_embeds": False,
            "patch_size": 1,
        },
        "text_encoder/config.json": {"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36},
        "vae/config.json": {"_class_name": "AutoencoderKLFlux2", "latent_channels": 32, "patch_size": [2, 2]},
    }
    for name, value in metadata.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(value))
    return tmp_path


@pytest.mark.parametrize(
    ("file", "key", "invalid"),
    [
        ("tokenizer/tokenizer_config.json", "chat_template", " "),
        ("model_index.json", "is_distilled", True),
        ("model_index.json", "tokenizer", ["custom", "UnknownTokenizer"]),
        ("scheduler/scheduler_config.json", "num_train_timesteps", 250),
        ("scheduler/scheduler_config.json", "num_train_timesteps", 1000.0),
        ("scheduler/scheduler_config.json", "_class_name", "DDIMScheduler"),
        ("transformer/config.json", "num_layers", 8),
        ("transformer/config.json", "joint_attention_dim", 12_288),
        ("transformer/config.json", "out_channels", 64),
        ("text_encoder/config.json", "hidden_size", 4096),
        ("vae/config.json", "latent_channels", 16),
    ],
)
def test_snapshot_profile(snapshot: Path, file: str, key: str, invalid: Any) -> None:
    adapter = KleinAdapter()
    adapter.validate_snapshot(snapshot)
    path = snapshot / file
    data = json.loads(path.read_text())
    data[key] = invalid
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Klein Base 4B"):
        adapter.validate_snapshot(snapshot)


def test_training_samples_survive_input_preparation() -> None:
    processor = KleinProcessor(object(), "text-to-image", "train")
    samples = {"prompt": ["caption"], "pixel_values": object(), "timestep_index": 500, "noise_seed": 20261223}
    batch = KleinAdapter().prepare_inputs(samples, processor, config=None)
    assert batch == samples and batch is not samples
    assert batch["pixel_values"] is samples["pixel_values"]


@pytest.mark.parametrize(
    ("task", "samples"),
    [
        ("text-to-image", {"prompt": " "}),
        ("text-to-image", {"prompt": "boat", "image": Image.new("RGB", (32, 32))}),
        ("image-to-image", {"prompt": "boat"}),
        ("image-to-image", {"prompt": "boat", "image": []}),
        ("image-to-image", {"prompt": "boat", "image": ["bad.png"]}),
    ],
)
def test_request_validation(task: str, samples: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        KleinAdapter().prepare_inputs(samples, KleinProcessor(object(), task, "inference"), config=None)


@pytest.mark.parametrize(
    "options",
    [
        {"width": 510},
        {"height": 0},
        {"num_inference_steps": -1},
        {"guidance_scale": float("nan")},
        {"seed": True},
        {"seed": 1, "generator": object()},
        {"prompt": "override"},
        {"output_type": "latent"},
    ],
)
def test_invalid_generation_never_reaches_model(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        KleinAdapter().predict(None, {"prompt": "boat"}, options)


def test_ordered_images_and_rectangular_canvas() -> None:
    adapter = KleinAdapter()
    processor = KleinProcessor(object(), "image-to-image", "inference")
    references = [Image.new("RGB", (32, 32), color) for color in ("red", "blue")]
    for ordered in (references, references[::-1]):
        batch = adapter.prepare_inputs({"prompt": "boat", "image": ordered}, processor, config=None)
        raw = adapter.predict(SimpleNamespace, batch, {"width": 640, "height": 384})
        assert raw.width == 640 and raw.height == 384
        assert raw.image[0] is ordered[0] and raw.image[1] is ordered[1]
        assert raw.image is not ordered


def test_seeded_replay_uses_request_local_generator() -> None:
    import torch

    class RecordingPipeline:
        device: str = "cpu"

        def __call__(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                images=[
                    Image.frombytes(
                        "L", (2, 2), bytes(torch.randint(256, (4,), generator=kwargs["generator"]).tolist())
                    )
                ]
            )

    adapter = KleinAdapter()
    options = {"seed": 20261222}
    model = RecordingPipeline()
    batch = {"prompt": "boat"}
    state = torch.random.get_rng_state()
    first = adapter.postprocess(adapter.predict(model, batch, options))
    second = adapter.postprocess(adapter.predict(model, batch, options))
    assert options == {"seed": 20261222} and batch == {"prompt": "boat"}
    assert first[0].tobytes() == second[0].tobytes()
    assert torch.equal(torch.random.get_rng_state(), state)
