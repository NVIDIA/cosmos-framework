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

from __future__ import annotations  # noqa: I001 - preserve source import order

import pytest
import torch

from cosmos_framework.tools.tokenizer.visual.eval_temporal_psnr import (
    ClipMetadata,
    ExperimentReport,
    ExperimentSpecParseError,
    ModuloBucketSummary,
    TemporalPsnrReport,
    compute_per_frame_psnr,
    get_default_inference_temporal_settings,
    override_decoder_temporal_settings,
    parse_experiment_specs,
    select_video_clip,
    summarize_modulo,
    validate_modulos,
    write_plots,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_parse_experiment_specs_defaults_to_model_settings() -> None:
    experiments = parse_experiment_specs(
        None,
        default_window_frames=12,
        default_stride_frames=12,
        default_cache_frames=4,
    )

    assert len(experiments) == 1
    assert experiments[0].label == "default"
    assert experiments[0].decoder_window_frames == 12
    assert experiments[0].decoder_stride_frames == 12
    assert experiments[0].decoder_cache_frames == 4


def test_parse_experiment_specs_parses_multiple_entries() -> None:
    experiments = parse_experiment_specs(
        ["baseline:12:4", "aligned:16:8"],
        default_window_frames=12,
        default_stride_frames=12,
        default_cache_frames=4,
    )

    assert [experiment.label for experiment in experiments] == ["baseline", "aligned"]
    assert [experiment.decoder_window_frames for experiment in experiments] == [12, 16]
    assert [experiment.decoder_stride_frames for experiment in experiments] == [12, 16]
    assert [experiment.decoder_cache_frames for experiment in experiments] == [4, 8]


def test_parse_experiment_specs_supports_explicit_window() -> None:
    experiments = parse_experiment_specs(
        ["overlap:24:16:0"],
        default_window_frames=16,
        default_stride_frames=16,
        default_cache_frames=0,
    )

    assert len(experiments) == 1
    assert experiments[0].label == "overlap"
    assert experiments[0].decoder_window_frames == 24
    assert experiments[0].decoder_stride_frames == 16
    assert experiments[0].decoder_cache_frames == 0


@pytest.mark.parametrize(
    "specs",
    [
        ["badformat"],
        ["dup:12:4", "dup:16:8"],
        ["negative:12:-1"],
        ["zero:0:4"],
        [":12:4"],
    ],
)
def test_parse_experiment_specs_rejects_invalid_input(specs: list[str]) -> None:
    with pytest.raises(ExperimentSpecParseError):
        parse_experiment_specs(specs, default_window_frames=12, default_stride_frames=12, default_cache_frames=4)


def test_validate_modulos_deduplicates_and_preserves_order() -> None:
    assert validate_modulos([12, 16, 12, 48]) == [12, 16, 48]


@pytest.mark.parametrize("bad_modulos", [[], [0], [-1, 12]])
def test_validate_modulos_rejects_invalid_values(bad_modulos: list[int]) -> None:
    with pytest.raises(ValueError):
        validate_modulos(bad_modulos)


def test_select_video_clip_returns_expected_window() -> None:
    video = torch.arange(10 * 2 * 3 * 1, dtype=torch.uint8).reshape(10, 2, 3, 1)

    clip = select_video_clip(video, start_frame=2, num_frames=4)

    assert tuple(clip.shape) == (4, 2, 3, 1)
    assert torch.equal(clip, video[2:6])


@pytest.mark.parametrize(
    ("start_frame", "num_frames"),
    [(-1, 4), (0, 0), (10, 1), (8, 4)],
)
def test_select_video_clip_rejects_invalid_ranges(start_frame: int, num_frames: int) -> None:
    video = torch.zeros((10, 4, 4, 3), dtype=torch.uint8)

    with pytest.raises(ValueError):
        select_video_clip(video, start_frame=start_frame, num_frames=num_frames)


def test_compute_per_frame_psnr_returns_one_value_per_frame() -> None:
    original = torch.ones((3, 3, 4, 4), dtype=torch.float32)
    reconstructed = original.clone()
    reconstructed[1] = 0.0

    values = compute_per_frame_psnr(original, reconstructed)

    assert len(values) == 3
    assert values[0] == pytest.approx(100.0)
    assert values[2] == pytest.approx(100.0)
    assert values[1] < values[0]


def test_get_default_inference_temporal_settings_prefers_inference_fields() -> None:
    network = torch.nn.Module()
    network.num_sample_frames_batch_size = 12
    network.num_sample_frames_stride = 12
    network.kv_cache_size = 4
    network.inference_num_sample_frames_batch_size = 24
    network.inference_num_sample_frames_stride = 16
    network.inference_kv_cache_size = 0

    assert get_default_inference_temporal_settings(network) == (24, 16, 0)


def test_override_decoder_temporal_settings_updates_inference_fields() -> None:
    network = torch.nn.Module()
    network.num_sample_frames_batch_size = 16
    network.num_sample_frames_stride = 12
    network.kv_cache_size = 4
    network.inference_num_sample_frames_batch_size = 16
    network.inference_num_sample_frames_stride = 16
    network.inference_kv_cache_size = 0

    with override_decoder_temporal_settings(
        network,
        decoder_window_frames=24,
        encoder_batch_frames=20,
        decoder_stride_frames=24,
        decoder_cache_frames=8,
    ):
        assert network.num_sample_frames_batch_size == 20
        assert network.num_sample_frames_stride == 24
        assert network.kv_cache_size == 8
        assert network.inference_num_sample_frames_batch_size == 24
        assert network.inference_num_sample_frames_stride == 24
        assert network.inference_kv_cache_size == 8

    assert network.num_sample_frames_batch_size == 16
    assert network.num_sample_frames_stride == 12
    assert network.kv_cache_size == 4
    assert network.inference_num_sample_frames_batch_size == 16
    assert network.inference_num_sample_frames_stride == 16
    assert network.inference_kv_cache_size == 0


def test_summarize_modulo_groups_expected_buckets() -> None:
    summary = summarize_modulo([10.0, 20.0, 30.0, 40.0, 50.0], modulo=2)

    assert len(summary) == 2
    assert summary[0].bucket_index == 0
    assert summary[0].count == 3
    assert summary[0].mean_psnr == pytest.approx((10.0 + 30.0 + 50.0) / 3.0)
    assert summary[1].bucket_index == 1
    assert summary[1].count == 2
    assert summary[1].mean_psnr == pytest.approx((20.0 + 40.0) / 2.0)


def test_write_plots_creates_expected_pngs(tmp_path: pytest.TempPathFactory) -> None:
    pytest.importorskip("matplotlib")

    report = TemporalPsnrReport(
        config_path="config.py",
        checkpoint_path="checkpoint.pt",
        default_decoder_window_frames=12,
        default_decoder_stride_frames=12,
        default_decoder_cache_frames=4,
        clip=ClipMetadata(
            video_path="video.mp4",
            resampled_total_frames=8,
            clip_start_frame=0,
            clip_num_frames=8,
            short_size=480,
            fps=16,
            discrete=False,
            use_ema=False,
        ),
        experiments=[
            ExperimentReport(
                label="baseline",
                decoder_window_frames=12,
                decoder_stride_frames=12,
                decoder_cache_frames=4,
                per_frame_psnr=[30.0, 31.0, 32.0, 33.0],
                mean_psnr=31.5,
                min_psnr=30.0,
                max_psnr=33.0,
                std_psnr=1.118,
                modulo_summaries={
                    "12": [
                        ModuloBucketSummary(bucket_index=0, count=1, mean_psnr=30.0),
                        ModuloBucketSummary(bucket_index=1, count=1, mean_psnr=31.0),
                    ],
                    "16": [
                        ModuloBucketSummary(bucket_index=0, count=1, mean_psnr=30.0),
                        ModuloBucketSummary(bucket_index=1, count=1, mean_psnr=31.0),
                    ],
                },
            )
        ],
    )

    write_plots(str(tmp_path), report)

    assert (tmp_path / "per_frame_psnr.png").is_file()
    assert (tmp_path / "modulo_12.png").is_file()
    assert (tmp_path / "modulo_16.png").is_file()
