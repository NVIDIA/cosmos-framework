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

from pathlib import Path

import pytest

from cosmos_framework.tools.tokenizer.visual.eval_temporal_psnr import (
    ExperimentReport,
    ModuloBucketSummary,
)
from cosmos_framework.tools.tokenizer.visual.sweep_temporal_psnr import (
    SkippedVideo,
    VideoSweepSummary,
    build_aggregate_report,
    build_default_baseline_label,
    build_experiment_grid,
    collect_video_paths,
    count_encoder_batch_variants,
    resolve_baseline_label,
    resolve_encoder_batch_frames,
    validate_positive_values,
    write_aggregate_plots,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def make_experiment_report(label: str, mean_psnr: float, modulo_base: float) -> ExperimentReport:
    """Build a small experiment report for aggregate tests."""
    return ExperimentReport(
        label=label,
        decoder_window_frames=12,
        decoder_stride_frames=12,
        decoder_cache_frames=4,
        per_frame_psnr=[mean_psnr - 1.0, mean_psnr, mean_psnr + 1.0],
        mean_psnr=mean_psnr,
        min_psnr=mean_psnr - 1.0,
        max_psnr=mean_psnr + 1.0,
        std_psnr=0.5,
        modulo_summaries={
            "12": [
                ModuloBucketSummary(bucket_index=0, count=1, mean_psnr=modulo_base),
                ModuloBucketSummary(bucket_index=1, count=1, mean_psnr=modulo_base + 2.0),
            ],
            "16": [
                ModuloBucketSummary(bucket_index=0, count=1, mean_psnr=modulo_base),
                ModuloBucketSummary(bucket_index=1, count=1, mean_psnr=modulo_base + 1.0),
            ],
        },
    )


def test_validate_positive_values_preserves_order_and_uniqueness() -> None:
    assert validate_positive_values([12, 16, 12, 24], [1], allow_zero=False) == [12, 16, 24]
    assert validate_positive_values([0, 4, 0, 8], [1], allow_zero=True) == [0, 4, 8]


@pytest.mark.parametrize("values,allow_zero", [([], False), ([0], False), ([-1], True)])
def test_validate_positive_values_rejects_invalid_entries(values: list[int], allow_zero: bool) -> None:
    with pytest.raises(ValueError):
        validate_positive_values(values, [], allow_zero=allow_zero)


def test_build_experiment_grid_creates_cartesian_product() -> None:
    experiments = build_experiment_grid([None], [12, 16], [12, 16], [0, 4])

    assert [experiment.label for experiment in experiments] == [
        "w12_s12_c0",
        "w12_s12_c4",
        "w16_s12_c0",
        "w16_s12_c4",
        "w16_s16_c0",
        "w16_s16_c4",
    ]
    assert [experiment.decoder_window_frames for experiment in experiments] == [12, 12, 16, 16, 16, 16]
    assert [experiment.decoder_stride_frames for experiment in experiments] == [12, 12, 12, 12, 16, 16]
    assert [experiment.decoder_cache_frames for experiment in experiments] == [0, 4, 0, 4, 0, 4]
    assert [experiment.encoder_batch_frames for experiment in experiments] == [None] * 6


def test_build_experiment_grid_includes_encoder_batch_labels() -> None:
    experiments = build_experiment_grid([16, 24], [24], [16], [0])

    assert [experiment.label for experiment in experiments] == ["e16_w24_s16_c0", "e24_w24_s16_c0"]
    assert [experiment.encoder_batch_frames for experiment in experiments] == [16, 24]


def test_collect_video_paths_supports_explicit_names_and_max_videos(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"a")
    (tmp_path / "b.mp4").write_bytes(b"b")
    (tmp_path / "c.txt").write_bytes(b"c")

    assert [path.name for path in collect_video_paths(str(tmp_path), None, 1)] == ["a.mp4"]
    assert [path.name for path in collect_video_paths(str(tmp_path), ["b.mp4"], None)] == ["b.mp4"]


def test_resolve_baseline_label_prefers_model_default() -> None:
    experiments = build_experiment_grid([None], [12, 16], [12], [4])

    assert (
        resolve_baseline_label(
            experiments,
            default_encoder_batch_frames=16,
            default_window_frames=12,
            default_stride_frames=12,
            default_cache_frames=4,
            requested_baseline_label=None,
        )
        == "w12_s12_c4"
    )


def test_resolve_baseline_label_uses_explicit_override() -> None:
    experiments = build_experiment_grid([16, 24], [24], [16], [0])

    assert (
        resolve_baseline_label(
            experiments,
            default_encoder_batch_frames=16,
            default_window_frames=24,
            default_stride_frames=12,
            default_cache_frames=4,
            requested_baseline_label="e24_w24_s16_c0",
        )
        == "e24_w24_s16_c0"
    )


def test_resolve_encoder_batch_frames_defaults_to_model_setting() -> None:
    assert resolve_encoder_batch_frames(None, 16) == [16]


def test_build_default_baseline_label_uses_encoder_when_swept() -> None:
    assert (
        build_default_baseline_label(
            default_encoder_batch_frames=24,
            default_window_frames=24,
            default_stride_frames=16,
            default_cache_frames=0,
            uses_encoder_sweep=True,
        )
        == "e24_w24_s16_c0"
    )
    assert (
        build_default_baseline_label(
            default_encoder_batch_frames=24,
            default_window_frames=24,
            default_stride_frames=16,
            default_cache_frames=0,
            uses_encoder_sweep=False,
        )
        == "w24_s16_c0"
    )


def test_encoder_variant_counter_tracks_encoder_dimension() -> None:
    experiments = build_experiment_grid([16, 24], [16, 24], [16, 20], [0])

    assert count_encoder_batch_variants(experiments) == 2


def test_build_aggregate_report_summarizes_video_results() -> None:
    per_video = [
        VideoSweepSummary(
            video_name="a.mp4",
            best_label="w16_s16_c4",
            best_mean_psnr=31.0,
            baseline_mean_psnr=30.0,
            delta_best_vs_baseline=1.0,
            experiment_means={"w12_s12_c4": 30.0, "w16_s16_c4": 31.0},
        ),
        VideoSweepSummary(
            video_name="b.mp4",
            best_label="w16_s16_c4",
            best_mean_psnr=33.0,
            baseline_mean_psnr=32.0,
            delta_best_vs_baseline=1.0,
            experiment_means={"w12_s12_c4": 32.0, "w16_s16_c4": 33.0},
        ),
    ]
    experiment_reports_by_video = {
        "a.mp4": [
            make_experiment_report("w12_s12_c4", 30.0, 20.0),
            make_experiment_report("w16_s16_c4", 31.0, 21.0),
        ],
        "b.mp4": [
            make_experiment_report("w12_s12_c4", 32.0, 22.0),
            make_experiment_report("w16_s16_c4", 33.0, 23.0),
        ],
    }

    report = build_aggregate_report(
        config_path="config.py",
        checkpoint_path="checkpoint.pt",
        fps=16,
        short_size=480,
        num_frames=240,
        start_frame=0,
        downsample_strategy="multi_stage",
        baseline_label="w12_s12_c4",
        video_names_requested=["a.mp4", "b.mp4"],
        per_video=per_video,
        skipped=[SkippedVideo(video_name="c.mp4", error="decode error")],
        experiment_reports_by_video=experiment_reports_by_video,
        modulos=[12, 16],
    )

    assert report.videos_completed == ["a.mp4", "b.mp4"]
    assert report.videos_skipped == [SkippedVideo(video_name="c.mp4", error="decode error")]
    assert report.experiment_summary["w12_s12_c4"].wins == 0
    assert report.experiment_summary["w16_s16_c4"].wins == 2
    assert report.experiment_summary["w16_s16_c4"].mean_delta_vs_baseline == pytest.approx(1.0)
    assert report.experiment_summary["w12_s12_c4"].mean_modulo_spread["12"] == pytest.approx(2.0)


def test_write_aggregate_plots_creates_pngs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")

    report = build_aggregate_report(
        config_path="config.py",
        checkpoint_path="checkpoint.pt",
        fps=16,
        short_size=480,
        num_frames=240,
        start_frame=0,
        downsample_strategy="multi_stage",
        baseline_label="w12_s12_c4",
        video_names_requested=["a.mp4"],
        per_video=[
            VideoSweepSummary(
                video_name="a.mp4",
                best_label="w16_s16_c4",
                best_mean_psnr=31.0,
                baseline_mean_psnr=30.0,
                delta_best_vs_baseline=1.0,
                experiment_means={"w12_s12_c4": 30.0, "w16_s16_c4": 31.0},
            )
        ],
        skipped=[],
        experiment_reports_by_video={
            "a.mp4": [
                make_experiment_report("w12_s12_c4", 30.0, 20.0),
                make_experiment_report("w16_s16_c4", 31.0, 21.0),
            ]
        },
        modulos=[12, 16],
    )

    write_aggregate_plots(str(tmp_path), report)

    assert (tmp_path / "aggregate_mean_psnr.png").is_file()
    assert (tmp_path / "aggregate_delta_vs_baseline.png").is_file()
