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

"""Tests for tokenizer training callbacks."""

from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.callbacks.tokenizer.uniae.callbacks_test import (
    clear_object_identity_snapshot_environment,  # noqa: F401
)

pytestmark = [pytest.mark.CPU]


@pytest.mark.L1
class TestValidationMetricsCallback:
    """Tests for validation metric aggregation."""

    def test_logs_activitynet_online_probe_metrics_and_traces(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Rank 0 should log the fixed ActivityNet online probe and restore runtime settings."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.offline as evaluate_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakePlot:
            @staticmethod
            def line_series(
                xs: list[list[int]],
                ys: list[list[float]],
                keys: list[str],
                title: str,
                xname: str,
            ) -> dict[str, object]:
                return {"xs": xs, "ys": ys, "keys": keys, "title": title, "xname": xname}

        class _FakeRun:
            def __init__(self) -> None:
                self.summary: dict[str, object] = {}

        class _FakeWandb:
            def __init__(self) -> None:
                self.run = _FakeRun()
                self.logged: list[tuple[dict[str, object], int]] = []
                self.plot = _FakePlot()

            def log(self, data: dict[str, object], step: int) -> None:
                self.logged.append((data, step))

        class _FakeNetwork(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

        fake_wandb = _FakeWandb()
        monkeypatch.setattr(callbacks_module, "HAS_WANDB", True)
        monkeypatch.setattr(callbacks_module, "wandb", fake_wandb)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.dist, "get_rank", lambda: 0)
        monkeypatch.setattr(callbacks_module.dist, "get_world_size", lambda: 4)
        monkeypatch.setattr(callbacks_module.dist, "all_reduce", lambda tensor, op=None: None)
        monkeypatch.setattr(callbacks_module.dist, "barrier", lambda: None)

        def fake_all_gather_object(output_list: list[object], input_obj: object) -> None:
            for index in range(len(output_list)):
                output_list[index] = input_obj

        monkeypatch.setattr(callbacks_module.dist, "all_gather_object", fake_all_gather_object)

        applied_runtime_settings: list[dict[str, int]] = []
        monkeypatch.setattr(
            evaluate_module,
            "capture_tokenbench_runtime_settings",
            lambda model: {
                "encoder_batch_frames": 16,
                "decoder_window_frames": 16,
                "decoder_stride_frames": 16,
                "decoder_cache_frames": 0,
            },
        )
        monkeypatch.setattr(
            evaluate_module,
            "get_tokenbench_runtime_settings",
            lambda preset: pytest.fail(f"ActivityNet online should use direct runtime settings, got preset {preset!r}"),
        )
        monkeypatch.setattr(
            evaluate_module,
            "apply_tokenbench_runtime_settings",
            lambda model, settings: applied_runtime_settings.append(dict(settings)),
        )

        activitynet_eval_calls: list[dict[str, object]] = []

        def fake_evaluate_activitynet_framewise_psnr(**kwargs: object) -> dict[str, object]:
            activitynet_eval_calls.append(dict(kwargs))
            assert kwargs["num_videos"] == 1
            assert kwargs["start_frame"] == 100
            assert kwargs["process_frames"] == 1000
            assert kwargs["pad_frames"] == 1
            assert kwargs["encode_chunk_size_before_padding"] == 14
            assert kwargs["pixel_trim"] is True
            assert kwargs["compute_lpips_traces"] is True
            assert kwargs["rank"] == 0
            assert kwargs["world_size"] == 1
            assert kwargs["manifest_key"] == "activitynet_online_400f_v1/manifest.json"
            assert kwargs["local_cache_dir"] == "/tmp/activitynet_online_400f_cache"
            assert kwargs["preprocessed_input"] is True
            call_index = len(activitynet_eval_calls)
            psnr_curve = [30.0 + call_index, 30.5 + call_index, 29.5 + call_index]
            lpips_curve = [0.03 + call_index * 0.01, 0.04 + call_index * 0.01, 0.05 + call_index * 0.01]
            return {
                "activitynet_framewise_psnr_boundary_delta": 0.4,
                "activitynet_framewise_psnr_boundary_mean": 28.5,
                "activitynet_framewise_psnr_boundary_context_mean": 28.9,
                "activitynet_framewise_psnr_boundary_num_videos": 1,
                "activitynet_framewise_psnr_boundary_num_windows": 4,
                "activitynet_framewise_psnr_boundary_interval_frames": 128,
                "activitynet_framewise_lpips_boundary_delta": 0.01 * call_index,
                "activitynet_framewise_lpips_boundary_mean": 0.04 * call_index,
                "activitynet_framewise_lpips_boundary_context_mean": 0.03 * call_index,
                "activitynet_framewise_lpips_boundary_num_videos": 1,
                "activitynet_framewise_lpips_num_videos": 1,
                "activitynet_framewise_psnr_mean_curve": psnr_curve,
                "activitynet_framewise_lpips_mean_curve": lpips_curve,
                "activitynet_framewise_psnr_per_video": [
                    {
                        "key": "long_activitynet/video_0001.mp4",
                        "curve": psnr_curve,
                        "lpips_curve": lpips_curve,
                    }
                ],
            }

        monkeypatch.setattr(
            evaluate_module,
            "evaluate_activitynet_framewise_psnr",
            fake_evaluate_activitynet_framewise_psnr,
        )

        model = SimpleNamespace(
            network=_FakeNetwork(),
            fid_metric=None,
            fid_metric_discrete=None,
            config=SimpleNamespace(precision="bfloat16"),
        )
        callback = ValidationMetricsCallback(
            log_to_wandb=True,
            write_local_summary=False,
            validation_activitynet_online_num_videos=1,
            validation_activitynet_online_start_frame=100,
            validation_activitynet_online_process_frames=1000,
            validation_activitynet_online_runtime_preset="e160_d160_s160_c0",
            validation_activitynet_online_runtime_settings={
                "encoder_batch_frames": 160,
                "decoder_window_frames": 160,
                "decoder_stride_frames": 160,
                "decoder_cache_frames": 0,
            },
            validation_activitynet_online_extra_runtime_settings={
                "e160_d160_s128_c0": {
                    "encoder_batch_frames": 160,
                    "decoder_window_frames": 160,
                    "decoder_stride_frames": 128,
                    "decoder_cache_frames": 0,
                },
            },
            validation_activitynet_online_compute_lpips=True,
            validation_activitynet_online_pad_frames=1,
            validation_activitynet_online_encode_chunk_size_before_padding=14,
            validation_activitynet_online_pixel_trim=True,
            validation_activitynet_online_manifest_key="activitynet_online_400f_v1/manifest.json",
            validation_activitynet_online_local_cache_dir="/tmp/activitynet_online_400f_cache",
            validation_activitynet_online_preprocessed_input=True,
        )

        callback.on_validation_start(model=model, dataloader_val=SimpleNamespace(), iteration=20)
        callback.on_validation_end(model, iteration=20)

        logged_keys = {key for payload, step in fake_wandb.logged if step == 20 for key in payload.keys()}
        display_name = "activitynet_e160_d160_s160_c0_mean"
        extra_display_name = "activitynet_e160_d160_s128_c0_mean"
        assert "val_recon/activitynet_online/psnr_boundary_delta" not in logged_keys
        assert "val_recon/activitynet_online/lpips_boundary_delta" in logged_keys
        assert "val_recon/activitynet_online/lpips_boundary_mean" in logged_keys
        assert "val_recon/activitynet_online/lpips_boundary_context_mean" in logged_keys
        assert "val_recon/activitynet_online/lpips_boundary_num_videos" in logged_keys
        assert "val_recon/activitynet_online/lpips_num_videos" in logged_keys
        assert "val_recon/activitynet_online_e160_d160_s128_c0/lpips_boundary_delta" in logged_keys
        assert f"val_trace/{display_name}/per_frame_psnr" in logged_keys
        assert f"val_trace/{display_name}/per_frame_lpips" in logged_keys
        assert f"val_trace/{extra_display_name}/per_frame_psnr" in logged_keys
        assert f"val_trace/{extra_display_name}/per_frame_lpips" in logged_keys
        assert callback._per_frame_psnr_trace_history[display_name][20]["sample_key"] == "activitynet_mean"
        assert callback._per_frame_psnr_trace_history[display_name][20]["lpips_values"] == pytest.approx(
            [0.04, 0.05, 0.06]
        )
        assert callback._per_frame_psnr_trace_history[extra_display_name][20]["sample_key"] == "activitynet_mean"
        assert callback._per_frame_psnr_trace_history[extra_display_name][20]["lpips_values"] == pytest.approx(
            [0.05, 0.06, 0.07]
        )
        assert "activitynet_e160_d160_s160_c0_00_video_0001" not in callback._per_frame_psnr_trace_history

        scalar_payload = next(
            payload
            for payload, step in fake_wandb.logged
            if step == 20 and "val_recon/activitynet_online/lpips_boundary_delta" in payload
        )
        assert scalar_payload["val_recon/activitynet_online/lpips_boundary_delta"] == pytest.approx(0.01)
        assert scalar_payload["val_recon/activitynet_online_e160_d160_s128_c0/lpips_boundary_delta"] == (
            pytest.approx(0.02)
        )
        assert len(activitynet_eval_calls) == 2
        assert applied_runtime_settings[0]["encoder_batch_frames"] == 160
        assert applied_runtime_settings[0]["decoder_stride_frames"] == 160
        assert applied_runtime_settings[1]["encoder_batch_frames"] == 16
        assert applied_runtime_settings[2]["encoder_batch_frames"] == 160
        assert applied_runtime_settings[2]["decoder_stride_frames"] == 128
        assert applied_runtime_settings[-1]["encoder_batch_frames"] == 16

    def test_activitynet_online_probe_skips_nonzero_distributed_rank(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only rank 0 should run the ActivityNet online probe."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.offline as evaluate_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        class _FakeNetwork(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

        monkeypatch.setattr(callbacks_module.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: False)
        monkeypatch.setattr(
            evaluate_module,
            "evaluate_activitynet_framewise_psnr",
            lambda **kwargs: pytest.fail("nonzero ranks should skip ActivityNet online evaluation"),
        )

        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_activitynet_online_num_videos=1,
        )
        model = SimpleNamespace(network=_FakeNetwork(), config=SimpleNamespace(precision="bfloat16"))

        assert callback._run_activitynet_online_probe(model) == ({}, {})

    def test_activitynet_online_probe_skips_runtime_override_when_capture_unavailable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ActivityNet online probe should not apply a runtime override it cannot restore."""
        import cosmos_framework.callbacks.tokenizer.uniae as callbacks_module
        import cosmos_framework.evaluation.tokenizer.visual.offline as evaluate_module
        from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback

        monkeypatch.setattr(callbacks_module.distributed, "is_rank0", lambda: True)

        applied_runtime_settings: list[dict[str, int]] = []
        monkeypatch.setattr(
            evaluate_module,
            "capture_tokenbench_runtime_settings",
            lambda model: None,
        )
        monkeypatch.setattr(
            evaluate_module,
            "get_tokenbench_runtime_settings",
            lambda preset: {
                "encoder_batch_frames": 192,
                "decoder_window_frames": 192,
                "decoder_stride_frames": 192,
                "decoder_cache_frames": 0,
            },
        )
        monkeypatch.setattr(
            evaluate_module,
            "apply_tokenbench_runtime_settings",
            lambda model, settings: applied_runtime_settings.append(dict(settings)),
        )
        activitynet_eval_calls: list[dict[str, object]] = []

        def fake_evaluate_activitynet_framewise_psnr(**kwargs: object) -> dict[str, object]:
            activitynet_eval_calls.append(dict(kwargs))
            return {
                "activitynet_framewise_psnr_boundary_delta": 0.4,
                "activitynet_framewise_psnr_per_video": [],
            }

        monkeypatch.setattr(
            evaluate_module,
            "evaluate_activitynet_framewise_psnr",
            fake_evaluate_activitynet_framewise_psnr,
        )

        class _FakeNetwork(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dummy = torch.nn.Parameter(torch.tensor(0.0))

        model = SimpleNamespace(
            network=_FakeNetwork(),
            fid_metric=None,
            fid_metric_discrete=None,
            config=SimpleNamespace(precision="bfloat16"),
        )
        callback = ValidationMetricsCallback(
            log_to_wandb=False,
            write_local_summary=False,
            validation_activitynet_online_num_videos=1,
            validation_activitynet_online_start_frame=100,
            validation_activitynet_online_process_frames=1000,
            validation_activitynet_online_runtime_preset="e192_d192",
            validation_activitynet_online_extra_runtime_settings={
                "e160_d160_s160_c0": {
                    "encoder_batch_frames": 160,
                    "decoder_window_frames": 160,
                    "decoder_stride_frames": 160,
                    "decoder_cache_frames": 0,
                },
            },
            validation_activitynet_online_compute_lpips=False,
        )

        callback.on_validation_start(model=model, dataloader_val=SimpleNamespace(), iteration=20)
        callback.on_validation_end(model, iteration=20)

        assert applied_runtime_settings == []
        assert len(activitynet_eval_calls) == 1
