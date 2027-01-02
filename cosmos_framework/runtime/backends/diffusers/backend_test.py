# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU contract tests for model construction and the task runtime."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from PIL import Image
from torch import nn

from cosmos_framework.runtime.backends.diffusers.backend import DiffusersSpec, build_diffusers
from cosmos_framework.runtime.backends.task import TaskRuntime

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Pipeline:
    calls: ClassVar[list[tuple[str, dict[str, Any]]]] = []

    def __init__(self) -> None:
        self.transformer: nn.Module = nn.Linear(2, 1)
        self.config: dict[str, int] = {"width": 2}
        self.moves: list[torch.device] = []

    @classmethod
    def from_pretrained(cls, path: str, **kwargs: Any) -> _Pipeline:
        cls.calls.append((path, kwargs))
        return cls()

    def to(self, device: torch.device) -> _Pipeline:
        self.moves.append(device)
        return self


class _Adapter:
    tasks: ClassVar[tuple[str, ...]] = ("text-to-image", "image-to-image")
    training_tasks: ClassVar[tuple[str, ...]] = ("text-to-image",)
    training_stages: ClassVar[tuple[str, ...]] = ("full", "lora")
    supports_training: ClassVar[bool] = True
    supports_inference: ClassVar[bool] = True

    def validate_snapshot(self, path: Path) -> None:
        if json.loads((path / "model_index.json").read_text())["_class_name"] != "ToyPipeline":
            raise ValueError("Wrong model profile")

    def build_model(self, spec: DiffusersSpec) -> _Pipeline:
        return spec.load(_Pipeline)

    def primary_module(self, model: Any) -> torch.nn.Module:
        return model.transformer

    def build_processor(self, spec: DiffusersSpec, model: _Pipeline) -> str:
        return spec.task

    def prepare_inputs(self, samples: Mapping[str, Any], processor: Any, *, config: Any) -> Mapping[str, Any]:
        assert config == {"width": 2} and processor in self.tasks
        return dict(samples)

    def predict(self, model: _Pipeline, batch: dict[str, Any], options: dict[str, Any]) -> Any:
        assert torch.is_inference_mode_enabled() and not model.transformer.training
        return batch["image"], options["seed"]

    def postprocess(self, raw: Any) -> Any:
        return {"images": raw[0], "seed": raw[1]}

    def configure_training(self, model: _Pipeline, stage: str | None) -> None:
        model.transformer.requires_grad_(stage == "full").train()
        if stage == "lora":
            model.transformer.register_parameter("lora", nn.Parameter(torch.zeros(())))

    def forward_train(self, model: _Pipeline, batch: dict[str, Any]) -> Any:
        return model.transformer(batch["features"])

    def compute_loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
        return output.square().mean()


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    _Pipeline.calls.clear()
    config = {"_class_name": "ToyPipeline", "transformer": ["diffusers", "ToyTransformer"]}
    (tmp_path / "model_index.json").write_text(json.dumps(config))
    component = tmp_path / "transformer"
    component.mkdir()
    (component / "config.json").write_text("{}")
    (component / "diffusion_pytorch_model.safetensors").write_bytes(b"fixture")
    return tmp_path


def test_single_load_and_repeat_prediction(snapshot: Path) -> None:
    backend = build_diffusers(
        pretrained_model_name_or_path=snapshot, task="image-to-image", adapter=_Adapter(), dtype="bfloat16"
    )
    runtime: TaskRuntime = backend
    assert backend.trainable_module is backend.model.transformer
    assert backend.model.moves == [torch.device("cpu")]
    images = [Image.new("RGB", (4, 4), color) for color in ("red", "blue")]
    for references in (images, images[::-1]):
        batch = runtime.prepare_inputs({"image": references})
        result = runtime.predict(batch, seed=17)
        assert result["seed"] == 17
        assert all(a is b for a, b in zip(result["images"], references, strict=True))
    with pytest.raises(RuntimeError, match="already loaded"):
        backend.spec.load(_Pipeline)
    with pytest.raises(RuntimeError, match="mode='train'"):
        runtime.forward_train({})
    assert _Pipeline.calls == [
        (str(snapshot), {"torch_dtype": torch.bfloat16, "local_files_only": True, "use_safetensors": True})
    ]


def test_supervised_forward_preserves_graph(snapshot: Path) -> None:
    backend = build_diffusers(pretrained_model_name_or_path=snapshot, adapter=_Adapter(), mode="train", stage="full")
    batch = backend.prepare_inputs({"features": torch.ones(2, 2)})
    result = backend.forward_train(batch)
    assert result.loss.ndim == 0 and result.loss.requires_grad
    result.loss.backward()
    assert all(p.grad is not None for p in backend.trainable_module.parameters())
    with pytest.raises(RuntimeError, match="eval mode"):
        backend.predict({})
    backend.trainable_module.eval()
    with pytest.raises(RuntimeError, match="mode='inference'"):
        backend.predict({})
    with torch.no_grad():
        assert not backend.forward_train(batch).loss.requires_grad
    assert len(_Pipeline.calls) == 1


def test_stage_configured_before_registration(snapshot: Path) -> None:
    backend = build_diffusers(pretrained_model_name_or_path=snapshot, adapter=_Adapter(), mode="train", stage="lora")
    owner = nn.Module()
    owner.add_module("transformer", backend.trainable_module)
    assert [key for key, p in owner.named_parameters() if p.requires_grad] == ["transformer.lora"]
    assert len(_Pipeline.calls) == 1


@pytest.mark.parametrize("invalid", ["detached", "vector"])
def test_training_rejects_invalid_loss(snapshot: Path, invalid: str) -> None:
    class _BadLoss(_Adapter):
        def compute_loss(self, output: Any, batch: dict[str, Any]) -> torch.Tensor:
            return output if invalid == "vector" else output.mean().detach()

    backend = build_diffusers(pretrained_model_name_or_path=snapshot, adapter=_BadLoss(), mode="train", stage="full")
    with pytest.raises(ValueError, match="scalar|gradient graph"):
        backend.forward_train({"features": torch.ones(2, 2)})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "transformers"},
        {"task": "text-generation"},
        {"stage": "full"},
        {"mode": "train"},
        {"mode": "train", "stage": "missing"},
        {"mode": "train", "stage": "full", "task": "image-to-image"},
        {"mode": "invalid"},
        {"device": "meta"},
        {"dtype": "not-a-dtype"},
        {"adapter": "unknown"},
    ],
)
def test_bad_requests_fail_before_loading(snapshot: Path, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build_diffusers(pretrained_model_name_or_path=snapshot, **{"adapter": _Adapter(), **kwargs})
    assert not _Pipeline.calls


def test_mismatched_profile_precedes_loading(snapshot: Path) -> None:
    index = snapshot / "model_index.json"
    index.write_text(index.read_text().replace("ToyPipeline", "IncorrectPipeline"))
    with pytest.raises(ValueError, match="Wrong model profile"):
        build_diffusers(pretrained_model_name_or_path=snapshot, adapter=_Adapter())
    assert not _Pipeline.calls


def test_training_identity_includes_frozen_assets(snapshot: Path) -> None:
    index = snapshot / "model_index.json"
    config = json.loads(index.read_text())
    config["tokenizer"] = ["transformers", "Qwen2TokenizerFast"]
    index.write_text(json.dumps(config))
    (snapshot / "tokenizer").mkdir()
    (snapshot / "tokenizer/tokenizer_config.json").write_text("{}")
    asset = snapshot / "tokenizer/tokenizer.json"
    asset.write_text('{"version":"one"}')

    def identity() -> str | None:
        return build_diffusers(
            pretrained_model_name_or_path=snapshot, adapter=_Adapter(), mode="train", stage="full"
        ).spec.snapshot_digest

    original = identity()
    assert original and original == identity()
    asset.write_text('{"version":"two"}')
    assert original != identity()
    (snapshot / ".export-incomplete").touch()
    with pytest.raises(ValueError, match="Incomplete"):
        identity()


def test_inference_uses_adapter_selected_unet(snapshot: Path) -> None:
    class _UNetPipeline(_Pipeline):
        def __init__(self) -> None:
            super().__init__()
            self.unet = self.transformer
            del self.transformer

    class _UNetAdapter(_Adapter):
        supports_training: ClassVar[bool] = False

        def build_model(self, spec: DiffusersSpec) -> _UNetPipeline:
            return spec.load(_UNetPipeline)

        def primary_module(self, model: Any) -> nn.Module:
            return model.unet

        def predict(self, model: Any, batch: dict[str, Any], options: dict[str, Any]) -> Any:
            return model.unet(batch["sample"]), options["seed"]

    (snapshot / "transformer").rename(snapshot / "unet")
    index = snapshot / "model_index.json"
    index.write_text(index.read_text().replace("transformer", "unet").replace("ToyTransformer", "ToyUNet"))
    runtime = build_diffusers(pretrained_model_name_or_path=snapshot, adapter=_UNetAdapter())
    assert runtime.trainable_module is runtime.model.unet and not runtime.model.unet.training
    batch = runtime.prepare_inputs({"sample": torch.ones(1, 2)})
    torch.testing.assert_close(runtime.predict(batch, seed=42)["images"], runtime.model.unet(batch["sample"]))
    runtime.model.unet.train()
    with pytest.raises(RuntimeError, match="eval mode"):
        runtime.predict(batch, seed=42)
    assert len(_Pipeline.calls) == 1
