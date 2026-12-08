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

"""Tests for DeTok-style UniAE latent-denoising training."""

import math
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.L0]


def test_callback_derives_concise_psnr_and_full_field_tail_drop() -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    task_prefix = "val_recon/tokenbench_480p"
    aggregated = {
        f"{task_prefix}/psnr": 30.0,
        f"{task_prefix}/ssim": 0.9,
        f"{task_prefix}/lpips": 0.1,
        f"{task_prefix}/__latent_denoising_noise0p05_global_mse": 0.04,
        f"{task_prefix}/__latent_denoising_noise0p2_global_mse": 0.16,
        f"{task_prefix}/__latent_denoising_clean_field_fullfield_mse": 0.01,
        f"{task_prefix}/__latent_denoising_clean_field_fullfield_blocktail1pct_mse": 0.04,
        f"{task_prefix}/__latent_denoising_clean_field_fullfield_blockmax_mse": 0.08,
        f"{task_prefix}/__latent_denoising_clean_field_fullfield_spatialtail1pct_mse": 0.05,
        f"{task_prefix}/__latent_denoising_noise0p2_field_fullfield_mse": 0.09,
        f"{task_prefix}/__latent_denoising_noise0p2_field_fullfield_blocktail1pct_mse": 0.16,
        f"{task_prefix}/__latent_denoising_noise0p2_field_fullfield_blockmax_mse": 0.32,
        f"{task_prefix}/__latent_denoising_noise0p2_field_fullfield_spatialtail1pct_mse": 0.10,
        f"{task_prefix}/__latent_denoising_noise0p2_sensitivity_field_fullfield_mse": 0.02,
        f"{task_prefix}/__latent_denoising_noise0p2_sensitivity_field_fullfield_blocktail1pct_mse": 0.04,
        f"{task_prefix}/__latent_denoising_noise0p2_sensitivity_field_fullfield_blockmax_mse": 0.12,
        f"{task_prefix}/__latent_denoising_noise0p2_sensitivity_field_fullfield_spatialtail1pct_mse": 0.05,
        f"{task_prefix}/__latent_denoising_latent_fullfield_signal_lowtail_to_median_ratio": 0.8,
    }

    ValidationMetricsCallback._derive_latent_denoising_metrics(aggregated)

    assert aggregated[f"{task_prefix}/psnr"] == 30.0
    assert aggregated[f"{task_prefix}/ssim"] == 0.9
    assert aggregated[f"{task_prefix}/lpips"] == 0.1
    assert f"{task_prefix}/noise0p05_psnr" not in aggregated
    assert f"{task_prefix}/noise0p2_psnr" not in aggregated
    assert aggregated[f"{task_prefix}/clean_fullfield_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.01))
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.09))
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_drop_db"] == pytest.approx(10.0 * math.log10(9.0))
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_robustness_score"] == pytest.approx(100.0 / 9.0)
    assert aggregated[f"{task_prefix}/clean_fullfield_blockmax_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.08))
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_blockmax_drop_db"] == pytest.approx(10.0 * math.log10(4.0))
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_blockmax_robustness_score"] == pytest.approx(25.0)
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_blockmax_sensitivity_robustness_score"] == pytest.approx(40.0)
    assert aggregated[f"{task_prefix}/noise0p2_sensitivity_fullfield_psnr"] == pytest.approx(
        10.0 * math.log10(4.0 / 0.02)
    )
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_tail_robustness_score"] == pytest.approx(25.0)
    assert aggregated[f"{task_prefix}/noise0p2_fullfield_tail_sensitivity_robustness_score"] == pytest.approx(50.0)
    assert aggregated[f"{task_prefix}/latent_fullfield_signal_lowtail_to_median_ratio"] == pytest.approx(0.8)
    assert not any("__latent_denoising_" in key for key in aggregated)


def test_validation_callback_keeps_the_worst_block_across_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    task_type = "tokenbench_480p"
    callback = ValidationMetricsCallback(log_to_wandb=False, write_local_summary=True)
    callback._metrics_accum = {
        task_type: {
            "__latent_denoising_clean_field_fullfield_blockmax_mse": [
                {"max": 0.04},
                {"max": 0.16},
            ],
            "__latent_denoising_noise0p2_field_fullfield_blockmax_mse": [
                {"max": 0.09},
                {"max": 0.25},
            ],
        }
    }
    monkeypatch.setattr(callback, "_run_activitynet_online_probe", lambda _model: ({}, {}))
    monkeypatch.setattr(callback, "_run_vlmeval_online_probe", lambda _model, _iteration: {})
    captured: dict[str, float] = {}

    def capture_summary(*, aggregated: dict[str, float], iteration: int) -> None:
        assert iteration == 20
        captured.update(aggregated)

    monkeypatch.setattr(callback, "_write_local_validation_summary", capture_summary)

    callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)

    prefix = f"val_recon/{task_type}"
    assert captured[f"{prefix}/clean_fullfield_blockmax_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.16))
    assert captured[f"{prefix}/noise0p2_fullfield_blockmax_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.25))
    assert captured[f"{prefix}/noise0p2_fullfield_blockmax_drop_db"] == pytest.approx(10.0 * math.log10(0.25 / 0.16))


def test_validation_callback_rejects_nonfinite_maximum(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    callback = ValidationMetricsCallback(log_to_wandb=False, write_local_summary=True)
    callback._metrics_accum = {
        "tokenbench_480p": {
            "__latent_denoising_clean_field_fullfield_blockmax_mse": [{"max": 0.04}, {"max": math.nan}],
        }
    }
    monkeypatch.setattr(callback, "_run_activitynet_online_probe", lambda _model: ({}, {}))
    monkeypatch.setattr(callback, "_run_vlmeval_online_probe", lambda _model, _iteration: {})
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="contains invalid values"):
        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)


def test_validation_callback_synchronizes_remote_nonfinite_maximum(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.callbacks.tokenizer.uniae import validation as validation_module
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    task_type = "tokenbench_480p"
    metric_name = "__latent_denoising_clean_field_fullfield_blockmax_mse"
    callback = ValidationMetricsCallback(log_to_wandb=False, write_local_summary=True)
    callback._metrics_accum = {task_type: {metric_name: [{"max": 0.04}]}}
    monkeypatch.setattr(callback, "_run_activitynet_online_probe", lambda _model: ({}, {}))
    monkeypatch.setattr(callback, "_run_vlmeval_online_probe", lambda _model, _iteration: {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(validation_module.distributed, "is_rank0", lambda: True)
    gather_calls = 0

    def fake_all_gather_object(gathered: list[object | None], local_value: object) -> None:
        nonlocal gather_calls
        gather_calls += 1
        gathered[0] = local_value
        gathered[1] = {} if gather_calls == 1 else {(task_type, metric_name, "max")}

    def fake_all_reduce(value: torch.Tensor, op: object) -> None:  # value: [1]
        assert op == torch.distributed.ReduceOp.MAX
        value.fill_(math.inf)  # [1]

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

    with pytest.raises(RuntimeError, match="Non-finite distributed validation maxima"):
        callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)


def test_validation_callback_keeps_the_worst_block_across_ranks(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.callbacks.tokenizer.uniae import validation as validation_module
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    task_type = "tokenbench_480p"
    clean_metric = "__latent_denoising_clean_field_fullfield_blockmax_mse"
    noise_metric = "__latent_denoising_noise0p2_field_fullfield_blockmax_mse"
    callback = ValidationMetricsCallback(log_to_wandb=False, write_local_summary=True)
    callback._metrics_accum = {task_type: {clean_metric: [{"max": 0.16}]}}
    monkeypatch.setattr(callback, "_run_activitynet_online_probe", lambda _model: ({}, {}))
    monkeypatch.setattr(callback, "_run_vlmeval_online_probe", lambda _model, _iteration: {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(validation_module.distributed, "is_rank0", lambda: True)

    gather_calls = 0

    def fake_all_gather_object(gathered: list[object | None], local_value: object) -> None:
        nonlocal gather_calls
        gather_calls += 1
        gathered[0] = local_value
        if gather_calls == 1:
            gathered[1] = {}
        else:
            gathered[1] = {
                (task_type, clean_metric, "max"),
                (task_type, noise_metric, "max"),
            }

    def fake_all_reduce(value: torch.Tensor, op: object) -> None:  # value: [2]
        assert op == torch.distributed.ReduceOp.MAX
        remote_max = value.new_tensor([0.25, 0.49])  # [2]
        value.copy_(torch.maximum(value, remote_max))  # [2]

    monkeypatch.setattr(torch.distributed, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    captured: dict[str, float] = {}
    monkeypatch.setattr(
        callback,
        "_write_local_validation_summary",
        lambda *, aggregated, iteration: captured.update(aggregated),
    )

    callback.on_validation_end(SimpleNamespace(fid_metric=None, fid_metric_discrete=None), iteration=20)

    prefix = f"val_recon/{task_type}"
    assert captured[f"{prefix}/clean_fullfield_blockmax_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.25))
    assert captured[f"{prefix}/noise0p2_fullfield_blockmax_psnr"] == pytest.approx(10.0 * math.log10(4.0 / 0.49))


def test_validation_callback_marks_only_fixed_canary_samples() -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    task_type = "tokenbench_480p"
    tokenbench_dataloader = SimpleNamespace(
        tokenbench_robustness_sample_keys=("a.mp4", "b.mp4"),
        tokenbench_robustness_visualization_sample_key="a.mp4",
    )
    dataloader_val = SimpleNamespace(dataloaders={task_type: tokenbench_dataloader})
    callback = ValidationMetricsCallback(log_to_wandb=False, write_local_summary=False)
    callback.on_validation_start(model=None, dataloader_val=dataloader_val, iteration=0)

    visualization_batch = {"task_type": task_type, "__key__": ["a.mp4"]}
    callback.on_validation_step_start(model=None, data=visualization_batch, iteration=0)
    assert visualization_batch["tokenbench_robustness_enabled"] is True
    assert visualization_batch["tokenbench_robustness_visualization"] is True

    metric_only_batch = {"task_type": task_type, "__key__": ["b.mp4"]}
    callback.on_validation_step_start(model=None, data=metric_only_batch, iteration=0)
    assert metric_only_batch["tokenbench_robustness_enabled"] is True
    assert metric_only_batch["tokenbench_robustness_visualization"] is False

    clean_only_batch = {"task_type": "imagenet_image_rec", "__key__": ["image.jpg"]}
    callback.on_validation_step_start(model=None, data=clean_only_batch, iteration=0)
    assert "tokenbench_robustness_enabled" not in clean_only_batch
    assert "tokenbench_robustness_visualization" not in clean_only_batch


def test_validation_callback_requires_every_canary_sample_exactly_once() -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    task_type = "tokenbench_480p"
    dataloader_val = SimpleNamespace(
        dataloaders={
            task_type: SimpleNamespace(
                tokenbench_robustness_sample_keys=("a.mp4", "b.mp4"),
                tokenbench_robustness_visualization_sample_key="a.mp4",
            )
        }
    )
    callback = ValidationMetricsCallback(log_to_wandb=False, write_local_summary=False)
    callback.on_validation_start(model=None, dataloader_val=dataloader_val, iteration=0)
    callback._record_tokenbench_robustness_observation(
        {"tokenbench_robustness_enabled": True, "__key__": ["a.mp4"]},
        task_type,
    )
    with pytest.raises(RuntimeError, match=r"missing=\['b.mp4'\]"):
        callback._validate_tokenbench_robustness_coverage()

    callback._record_tokenbench_robustness_observation(
        {"tokenbench_robustness_enabled": True, "__key__": ["b.mp4"]},
        task_type,
    )
    assert callback._validate_tokenbench_robustness_coverage() == {task_type: 2}

    callback._record_tokenbench_robustness_observation(
        {"tokenbench_robustness_enabled": True, "__key__": ["b.mp4"]},
        task_type,
    )
    with pytest.raises(RuntimeError, match=r"duplicates=\{'b.mp4': 2\}"):
        callback._validate_tokenbench_robustness_coverage()


def test_validation_callback_aggregates_canary_coverage_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.callbacks.tokenizer.uniae.validation as validation_module

    task_type = "tokenbench_480p"
    callback = validation_module.ValidationMetricsCallback(log_to_wandb=False, write_local_summary=False)
    callback._tokenbench_robustness_sample_keys = {task_type: {"a.mp4", "b.mp4"}}
    callback._tokenbench_robustness_observed_counts = {task_type: {"a.mp4": 1}}
    monkeypatch.setattr(validation_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(validation_module.dist, "get_world_size", lambda: 2)

    def fake_all_gather_object(
        output: list[dict[str, dict[str, int]] | None],
        local_counts: dict[str, dict[str, int]],
    ) -> None:
        output[0] = local_counts
        output[1] = {task_type: {"b.mp4": 1}}

    monkeypatch.setattr(validation_module.dist, "all_gather_object", fake_all_gather_object)

    assert callback._validate_tokenbench_robustness_coverage() == {task_type: 2}


def test_validation_callback_derives_full_field_tail_recurrence() -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import ValidationMetricsCallback

    task_type = "tokenbench_480p"
    callback = ValidationMetricsCallback(log_to_wandb=False, write_local_summary=False)
    callback._tokenbench_robustness_sample_keys = {task_type: {"a.mp4", "b.mp4"}}
    callback._tokenbench_robustness_tail_positions = {task_type: {}}

    def _record(sample_key: str, positions: dict[str, list[int]]) -> None:
        callback._record_tokenbench_robustness_tail_positions(
            {"tokenbench_robustness_enabled": True, "__key__": [sample_key]},
            {
                "latent_denoising_field_tail_positions": {
                    "position_count": 8,
                    "positions": positions,
                }
            },
            task_type,
        )

    _record(
        "a.mp4",
        {
            "clean": [0],
            "noise0p2": [1],
            "noise0p2_sensitivity": [2],
            "latent_low_signal": [3],
        },
    )
    _record(
        "b.mp4",
        {
            "clean": [0],
            "noise0p2": [4],
            "noise0p2_sensitivity": [2],
            "latent_low_signal": [3],
        },
    )

    metrics = callback._derive_tokenbench_robustness_recurrence()

    prefix = f"val_recon/{task_type}"
    assert metrics[f"{prefix}/clean_fullfield_error_tail_max_recurrence_fraction"] == 1.0
    assert metrics[f"{prefix}/noise0p2_fullfield_error_tail_max_recurrence_fraction"] == 0.5
    assert metrics[f"{prefix}/noise0p2_fullfield_sensitivity_tail_max_recurrence_fraction"] == 1.0
    assert metrics[f"{prefix}/latent_fullfield_low_signal_tail_max_recurrence_fraction"] == 1.0


def test_validation_callback_aggregates_full_field_recurrence_across_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.callbacks.tokenizer.uniae.validation as validation_module

    task_type = "tokenbench_480p"
    callback = validation_module.ValidationMetricsCallback(log_to_wandb=False, write_local_summary=False)
    callback._tokenbench_robustness_sample_keys = {task_type: {"a.mp4", "b.mp4"}}
    local_records = {
        task_type: {
            "a.mp4": {
                "position_count": 4,
                "positions": {"noise0p2_sensitivity": [2], "latent_low_signal": [1]},
            }
        }
    }
    callback._tokenbench_robustness_tail_positions = local_records
    monkeypatch.setattr(validation_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(validation_module.dist, "get_world_size", lambda: 2)

    def fake_all_gather_object(
        output: list[dict[str, dict[str, dict[str, object]]] | None],
        local_payload: dict[str, dict[str, dict[str, object]]],
    ) -> None:
        output[0] = local_payload
        output[1] = {
            task_type: {
                "b.mp4": {
                    "position_count": 4,
                    "positions": {"noise0p2_sensitivity": [2], "latent_low_signal": [3]},
                }
            }
        }

    monkeypatch.setattr(validation_module.dist, "all_gather_object", fake_all_gather_object)

    metrics = callback._derive_tokenbench_robustness_recurrence()

    prefix = f"val_recon/{task_type}"
    assert metrics[f"{prefix}/noise0p2_fullfield_sensitivity_tail_max_recurrence_fraction"] == 1.0
    assert metrics[f"{prefix}/latent_fullfield_low_signal_tail_max_recurrence_fraction"] == 0.5


def test_build_latent_denoising_comparison_video_uses_all_configured_levels() -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import (
        _build_latent_denoising_comparison_video,
    )

    panels = {
        "Ground truth": torch.full((2, 3, 8, 16), -1.0),  # [T,3,H,W]
        "Clean": torch.full((2, 3, 8, 16), -0.5),  # [T,3,H,W]
        "tau=0.1": torch.full((2, 3, 8, 16), 0.5),  # [T,3,H,W]
        "tau=0.2": torch.full((2, 3, 8, 16), 1.0),  # [T,3,H,W]
        "tau=0.3": torch.full((2, 3, 8, 16), 0.75),  # [T,3,H,W]
        "tau=0.4": torch.full((2, 3, 8, 16), 0.875),  # [T,3,H,W]
    }

    comparison = _build_latent_denoising_comparison_video(panels)  # [T,3,H_grid,W_grid]

    assert comparison.dtype == torch.uint8
    assert tuple(comparison.shape) == (2, 3, 120, 32)
    assert torch.all(comparison[:, :, 32:40, :16] == 0)
    assert torch.all(comparison[:, :, 72:80, 16:] == 255)
    assert torch.all(comparison[:, :, 112:120, :16] == 223)
    assert torch.all(comparison[:, :, 112:120, 16:] == 239)


def test_build_latent_denoising_comparison_video_pads_an_odd_panel_count() -> None:
    from cosmos_framework.callbacks.tokenizer.uniae.validation import (
        _build_latent_denoising_comparison_video,
    )

    panels = {
        "Ground truth": torch.zeros(1, 3, 4, 8),  # [T,3,H,W]
        "Clean": torch.zeros(1, 3, 4, 8),  # [T,3,H,W]
        "tau=0.1": torch.ones(1, 3, 4, 8),  # [T,3,H,W]
    }

    comparison = _build_latent_denoising_comparison_video(panels)  # [T,3,H_grid,W_grid]

    assert tuple(comparison.shape) == (1, 3, 72, 16)
    assert torch.all(comparison[:, :, 68:72, :8] == 255)
    assert torch.all(comparison[:, :, 36:, 8:] == 0)


def test_validation_callback_logs_one_robustness_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cosmos_framework.callbacks.tokenizer.uniae.validation as validation_module

    class FakeWandb:
        run = object()

        def __init__(self) -> None:
            self.logged: list[tuple[dict[str, object], int]] = []

        @staticmethod
        def Video(video: object, *, fps: int, format: str) -> tuple[object, int, str]:
            return video, fps, format

        def log(self, payload: dict[str, object], *, step: int) -> None:
            self.logged.append((payload, step))

    fake_wandb = FakeWandb()
    monkeypatch.setattr(validation_module, "HAS_WANDB", True)
    monkeypatch.setattr(validation_module, "wandb", fake_wandb)
    monkeypatch.setattr(validation_module.distributed, "is_rank0", lambda: True)
    callback = validation_module.ValidationMetricsCallback(log_to_wandb=True, write_local_summary=False)
    panels = {
        "Ground truth": torch.zeros(2, 3, 8, 16),  # [T,3,H,W]
        "Clean": torch.zeros(2, 3, 8, 16),  # [T,3,H,W]
        "tau=0.05": torch.zeros(2, 3, 8, 16),  # [T,3,H,W]
        "tau=0.2": torch.zeros(2, 3, 8, 16),  # [T,3,H,W]
    }
    output_batch = {
        "task_type": "tokenbench_480p",
        "metrics": {},
        "latent_denoising_visualization": panels,
    }

    callback.on_validation_step_end(
        model=None,
        data_batch={"__key__": ["a.mp4"]},
        output_batch=output_batch,
        loss=torch.tensor(0.0),  # []
        iteration=1_000,
    )
    callback.on_validation_step_end(
        model=None,
        data_batch={"__key__": ["a.mp4"]},
        output_batch=output_batch,
        loss=torch.tensor(0.0),  # []
        iteration=1_000,
    )

    assert len(fake_wandb.logged) == 1
    assert list(fake_wandb.logged[0][0]) == ["vis/vae_video_rec_robustness"]
    assert fake_wandb.logged[0][1] == 1_000

    callback_without_wandb = validation_module.ValidationMetricsCallback(
        log_to_wandb=False,
        write_local_summary=False,
    )
    callback_without_wandb.on_validation_step_end(
        model=None,
        data_batch={"__key__": ["a.mp4"]},
        output_batch=output_batch,
        loss=torch.tensor(0.0),  # []
        iteration=1_000,
    )
    assert len(fake_wandb.logged) == 1
