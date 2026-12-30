# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise conditional SFT dependencies while blocking every frozen Cosmos root."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from cosmos_framework.posttrain.tests.helpers.frozen_imports import FrozenImportGuard


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("source", ["example/sft-model", "hf://example/sft-model"])
def test_hub_resolution_loads_real_weights_without_frozen_imports(tmp_path: Path, source: str) -> None:
    from cosmos_framework.posttrain.model.specs import LoadPlan
    from cosmos_framework.posttrain.model.weight_loader import load_weights

    original = torch.nn.Linear(4, 3)
    expected = {name: value.detach().clone() for name, value in original.state_dict().items()}
    save_file(expected, str(tmp_path / "model.safetensors"))
    target = torch.nn.Linear(4, 3)
    # Replace only the network boundary; execute the canonical resolver and real safetensors reader.
    with FrozenImportGuard(), patch("huggingface_hub.snapshot_download", return_value=str(tmp_path)) as download:
        loaded = load_weights(target, source, LoadPlan(), pdims=None)
    assert set(loaded) == set(expected)
    assert download.call_args.kwargs["repo_id"] == "example/sft-model"
    assert download.call_args.kwargs["allow_patterns"] == ["*.safetensors", "*.safetensors.index.json"]
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_qwen_media_helpers_keep_image_limits_and_video_clock_without_frozen_imports() -> None:
    from cosmos_framework.posttrain.data.packer.qwen3_vl import Qwen3VLDataPacker

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "image.png", "max_pixels": 4096, "min_pixels": 256},
                {
                    "type": "video",
                    "video": ["frame0.png", "frame1.png"],
                    "fps": 30.0,
                    "total_num_frames": 90,
                    "frames_indices": [10, 40],
                },
            ],
        }
    ]
    with FrozenImportGuard():
        result = Qwen3VLDataPacker._processor_kwargs(messages)
    assert result == {
        "images_kwargs": {"max_pixels": 4096, "min_pixels": 256},
        "videos_kwargs": {
            "do_sample_frames": False,
            "video_metadata": {"fps": 30.0, "total_num_frames": 90, "frames_indices": [10, 40]},
        },
    }


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.parametrize("name", ["i4_fusedadam", "muon"])
def test_optional_sft_optimizer_steps_and_restores_without_frozen_imports(name: str) -> None:
    from cosmos_framework.posttrain.config.build import build_optimizer
    from cosmos_framework.posttrain.config.rl import OptimizerConfig

    torch.manual_seed(81)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4)).cuda()
    config = OptimizerConfig(name=name, lr=1e-3)
    before = [param.detach().clone() for param in model.parameters()]
    inputs = torch.randn(2, 8, device="cuda")
    with FrozenImportGuard():
        optimizer = build_optimizer(model, config)
        assert type(optimizer).__module__.startswith("cosmos_framework.trainer.optimization.")
        model(inputs).float().square().mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        assert all(torch.isfinite(param).all() for param in model.parameters())
        assert any(not torch.equal(param, prior) for param, prior in zip(model.parameters(), before, strict=True))
        saved = optimizer.state_dict()
        restored = build_optimizer(model, config)
        restored.load_state_dict(saved)
        model(inputs).float().square().mean().backward()
        restored.step()
    assert all(torch.isfinite(param).all() for param in model.parameters())


@pytest.mark.L0
@pytest.mark.GPU
def test_muon_cold_dcp_template_does_not_step_or_mutate_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.trainer.optimization.optimizer_factory import OptimizersContainer
    from cosmos_framework.posttrain.config.build import build_optimizer
    from cosmos_framework.posttrain.config.rl import OptimizerConfig

    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4)).cuda()
    before = [param.detach().clone() for param in model.parameters()]
    with FrozenImportGuard():
        optimizer = build_optimizer(model, OptimizerConfig(name="muon"))
        assert not optimizer.state

        def refuse_synthetic_step(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("DCP template construction must not call optimizer.step")

        monkeypatch.setattr(optimizer, "step", refuse_synthetic_step)
        container = OptimizersContainer.from_optimizers(model, [optimizer])
        template = container.state_dict()
        assert template and optimizer.state
        assert all(param.grad is None for param in model.parameters())
        for param, prior in zip(model.parameters(), before, strict=True):
            torch.testing.assert_close(param, prior, rtol=0, atol=0)
        for state in optimizer.state.values():
            assert all(torch.count_nonzero(value) == 0 for value in state.values())
        assert all(int(group.get("step", 0)) == 0 for group in optimizer.param_groups)
