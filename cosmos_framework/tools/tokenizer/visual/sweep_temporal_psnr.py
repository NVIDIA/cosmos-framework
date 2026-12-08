#!/usr/bin/env python3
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

"""Batch temporal-PSNR sweep over multiple videos and decoder schedules.

This script extends the single-video temporal PSNR diagnostic with:

1. A decoder stride/cache sweep.
2. Multi-video execution with one shared model load.
3. Per-video JSON/PNG outputs.
4. Aggregate JSON/PNG summaries across the completed videos.
"""

from __future__ import annotations  # noqa: I001 - preserve source import order

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, pstdev
from types import SimpleNamespace

import torch
from loguru import logger as logging

from cosmos_framework.tools.tokenizer.visual.eval_temporal_psnr import (
    ExperimentReport,
    TemporalExperiment,
    TemporalPsnrReport,
    _prepare_matplotlib_env,
    build_clip_metadata,
    get_default_inference_temporal_settings,
    run_experiment,
    select_video_clip,
    validate_modulos,
    write_plots,
    write_report,
)


@dataclass(frozen=True)
class VideoSweepSummary:
    """Aggregate summary for one completed video."""

    video_name: str
    best_label: str
    best_mean_psnr: float
    baseline_mean_psnr: float
    delta_best_vs_baseline: float
    experiment_means: dict[str, float]


@dataclass(frozen=True)
class SkippedVideo:
    """A skipped video and the associated error."""

    video_name: str
    error: str


@dataclass(frozen=True)
class AggregateExperimentSummary:
    """Aggregate metrics for one decoder schedule across videos."""

    mean_mean_psnr: float
    std_mean_psnr: float
    num_videos: int
    wins: int
    mean_delta_vs_baseline: float
    mean_modulo_spread: dict[str, float]


@dataclass(frozen=True)
class TemporalPsnrSweepReport:
    """Top-level JSON payload for a multi-video temporal-PSNR sweep."""

    config_path: str
    checkpoint_path: str
    fps: int
    short_size: int
    num_frames: int
    start_frame: int
    downsample_strategy: str
    baseline_label: str
    video_names_requested: list[str]
    videos_completed: list[str]
    videos_skipped: list[SkippedVideo]
    per_video: list[VideoSweepSummary]
    experiment_summary: dict[str, AggregateExperimentSummary]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the temporal PSNR sweep."""
    parser = argparse.ArgumentParser(description="Batch temporal PSNR sweep for tokenizer video reconstruction")
    parser.add_argument("--config", type=str, required=True, help="Experiment config path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (local or s3://)")
    parser.add_argument("--video_dir", type=str, required=True, help="Directory containing local MP4 files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for per-video and aggregate outputs")
    parser.add_argument(
        "--video_name",
        action="append",
        default=None,
        help="Specific MP4 filename inside --video_dir. May be repeated. Defaults to all MP4 files in the directory.",
    )
    parser.add_argument("--max_videos", type=int, default=None, help="Limit the number of selected videos")
    parser.add_argument("--num_frames", type=int, default=240, help="Number of resampled frames to analyze")
    parser.add_argument("--start_frame", type=int, default=0, help="Start frame in the resampled clip")
    parser.add_argument("--fps", type=int, default=16, help="Target FPS before reconstruction")
    parser.add_argument("--short_size", type=int, default=480, help="Short side resize before sparse preprocessing")
    parser.add_argument(
        "--downsample_strategy",
        type=str,
        default=None,
        choices=["single_pass", "multi_stage"],
        help="Spatial downsampling strategy. Defaults to the video_rec config value when unset.",
    )
    parser.add_argument("--precision", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--use_ema", action="store_true", help="Load EMA weights from the checkpoint")
    parser.add_argument("--discrete", action="store_true", help="Use the discrete decoder path when available")
    parser.add_argument("--user", type=str, default="haotzhang")
    parser.add_argument("--s3_credential", type=str, default=None)
    parser.add_argument(
        "--modulo",
        type=int,
        action="append",
        default=None,
        help="Modulo periods to summarize. Defaults to 12, 16, and 48.",
    )
    parser.add_argument(
        "--window",
        type=int,
        action="append",
        default=None,
        help="Decoder window values in raw frames. May be repeated. Defaults to the model default only.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        action="append",
        default=None,
        help="Decoder stride values in raw frames. May be repeated. Defaults to 12, 16, 20, and 24.",
    )
    parser.add_argument(
        "--encoder_batch_frames",
        type=int,
        action="append",
        default=None,
        help="Encoder batch sizes in raw frames. May be repeated. Defaults to the model default only.",
    )
    parser.add_argument(
        "--cache",
        type=int,
        action="append",
        default=None,
        help="Decoder cache values in raw frames. May be repeated. Defaults to 0, 4, and 8.",
    )
    parser.add_argument(
        "--baseline_label",
        type=str,
        default=None,
        help="Optional baseline label for aggregate delta reporting. Defaults to the model default schedule when present.",
    )
    parser.add_argument(
        "--skip_errors",
        action="store_true",
        help="Skip videos that fail decoding or are shorter than the requested clip length.",
    )
    return parser.parse_args()


def validate_positive_values(values: list[int] | None, default_values: list[int], *, allow_zero: bool) -> list[int]:
    """Normalize repeated integer CLI values with ordering and deduplication preserved."""
    normalized = values if values is not None else default_values
    if not normalized:
        raise ValueError("Expected at least one sweep value")
    unique_values: list[int] = []
    seen: set[int] = set()
    for value in normalized:
        if value < 0 or (value == 0 and not allow_zero):
            raise ValueError(f"Invalid sweep value {value}")
        if value not in seen:
            unique_values.append(value)
            seen.add(value)
    return unique_values


def build_experiment_grid(
    encoder_batch_frames: list[int | None],
    window_frames: list[int],
    stride_frames: list[int],
    cache_frames: list[int],
) -> list[TemporalExperiment]:
    """Build a cartesian product of encoder/decoder temporal schedules."""
    experiments: list[TemporalExperiment] = []
    for encoder_batch in encoder_batch_frames:
        for window in window_frames:
            for stride in stride_frames:
                if window < stride:
                    continue
                for cache in cache_frames:
                    if encoder_batch is None:
                        label = f"w{window}_s{stride}_c{cache}"
                    else:
                        label = f"e{encoder_batch}_w{window}_s{stride}_c{cache}"
                    experiments.append(
                        TemporalExperiment(
                            label=label,
                            decoder_window_frames=window,
                            decoder_stride_frames=stride,
                            decoder_cache_frames=cache,
                            encoder_batch_frames=encoder_batch,
                        )
                    )
    return experiments


def resolve_encoder_batch_frames(
    requested_encoder_batch_frames: list[int] | None,
    default_encoder_batch_frames: int,
) -> list[int | None]:
    """Resolve the encoder batch sweep values."""
    if requested_encoder_batch_frames is None:
        return [default_encoder_batch_frames]
    return validate_positive_values(requested_encoder_batch_frames, [default_encoder_batch_frames], allow_zero=False)


def build_default_baseline_label(
    *,
    default_encoder_batch_frames: int,
    default_window_frames: int,
    default_stride_frames: int,
    default_cache_frames: int,
    uses_encoder_sweep: bool,
) -> str:
    """Build the default baseline label for the current sweep grid."""
    if uses_encoder_sweep:
        return (
            f"e{default_encoder_batch_frames}_w{default_window_frames}_s{default_stride_frames}_c{default_cache_frames}"
        )
    return f"w{default_window_frames}_s{default_stride_frames}_c{default_cache_frames}"


def count_encoder_batch_variants(experiments: list[TemporalExperiment]) -> int:
    """Count the distinct encoder batch sizes present in the sweep."""
    return len({experiment.encoder_batch_frames for experiment in experiments})


def resolve_baseline_label(
    experiments: list[TemporalExperiment],
    *,
    default_encoder_batch_frames: int,
    default_window_frames: int,
    default_stride_frames: int,
    default_cache_frames: int,
    requested_baseline_label: str | None,
) -> str:
    """Choose the aggregate baseline label."""
    if requested_baseline_label is not None:
        labels = {experiment.label for experiment in experiments}
        if requested_baseline_label not in labels:
            raise ValueError(f"Unknown baseline label {requested_baseline_label!r}. Available: {sorted(labels)}")
        return requested_baseline_label

    uses_encoder_sweep = count_encoder_batch_variants(experiments) > 1
    default_label = build_default_baseline_label(
        default_encoder_batch_frames=default_encoder_batch_frames,
        default_window_frames=default_window_frames,
        default_stride_frames=default_stride_frames,
        default_cache_frames=default_cache_frames,
        uses_encoder_sweep=uses_encoder_sweep,
    )
    labels = {experiment.label for experiment in experiments}
    if default_label in labels:
        return default_label
    return experiments[0].label


def collect_video_paths(video_dir: str, video_names: list[str] | None, max_videos: int | None) -> list[Path]:
    """Collect local MP4 paths for the sweep."""
    root = Path(video_dir)
    if video_names:
        paths = [root / video_name for video_name in video_names]
    else:
        paths = sorted(root.glob("*.mp4"))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing video files: {missing}")
    if max_videos is not None:
        paths = paths[:max_videos]
    return paths


def compute_modulo_spread(experiment_report: ExperimentReport, modulo: int) -> float:
    """Compute max-minus-min spread for one grouped modulo curve."""
    buckets = experiment_report.modulo_summaries[str(modulo)]
    bucket_values = [bucket.mean_psnr for bucket in buckets]
    return float(max(bucket_values) - min(bucket_values))


def build_aggregate_report(
    *,
    config_path: str,
    checkpoint_path: str,
    fps: int,
    short_size: int,
    num_frames: int,
    start_frame: int,
    downsample_strategy: str,
    baseline_label: str,
    video_names_requested: list[str],
    per_video: list[VideoSweepSummary],
    skipped: list[SkippedVideo],
    experiment_reports_by_video: dict[str, list[ExperimentReport]],
    modulos: list[int],
) -> TemporalPsnrSweepReport:
    """Build aggregate summaries across completed videos."""
    labels = [experiment.label for experiment in next(iter(experiment_reports_by_video.values()))]
    baseline_values = [item.experiment_means[baseline_label] for item in per_video]
    experiment_summary: dict[str, AggregateExperimentSummary] = {}
    for label in labels:
        mean_values = [item.experiment_means[label] for item in per_video]
        wins = sum(1 for item in per_video if item.best_label == label)
        mean_modulo_spread = {}
        for modulo in modulos:
            spreads = [
                compute_modulo_spread(report, modulo)
                for reports in experiment_reports_by_video.values()
                for report in reports
                if report.label == label
            ]
            mean_modulo_spread[str(modulo)] = float(mean(spreads))
        deltas = [mean_values[idx] - baseline_values[idx] for idx in range(len(mean_values))]
        experiment_summary[label] = AggregateExperimentSummary(
            mean_mean_psnr=float(mean(mean_values)),
            std_mean_psnr=float(pstdev(mean_values)) if len(mean_values) > 1 else 0.0,
            num_videos=len(mean_values),
            wins=wins,
            mean_delta_vs_baseline=float(mean(deltas)),
            mean_modulo_spread=mean_modulo_spread,
        )

    return TemporalPsnrSweepReport(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        fps=fps,
        short_size=short_size,
        num_frames=num_frames,
        start_frame=start_frame,
        downsample_strategy=downsample_strategy,
        baseline_label=baseline_label,
        video_names_requested=video_names_requested,
        videos_completed=[item.video_name for item in per_video],
        videos_skipped=skipped,
        per_video=per_video,
        experiment_summary=experiment_summary,
    )


def write_aggregate_report(output_dir: str, report: TemporalPsnrSweepReport) -> Path:
    """Write the aggregate sweep JSON."""
    path = Path(output_dir) / "aggregate_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2))
    logging.info("Saved temporal PSNR sweep summary to {}", path)
    return path


def write_aggregate_plots(output_dir: str, report: TemporalPsnrSweepReport) -> None:
    """Write aggregate sweep plots."""
    _prepare_matplotlib_env()
    import matplotlib.pyplot as plt

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    labels = list(report.experiment_summary)
    means = [report.experiment_summary[label].mean_mean_psnr for label in labels]
    stds = [report.experiment_summary[label].std_mean_psnr for label in labels]
    bar_fig, bar_ax = plt.subplots(figsize=(8, 4))
    bar_ax.bar(labels, means, yerr=stds, capsize=4)
    bar_ax.set_ylabel("Mean PSNR (dB)")
    bar_ax.set_title("Average PSNR across videos")
    bar_fig.tight_layout()
    bar_fig.savefig(output_path / "aggregate_mean_psnr.png", dpi=200)
    plt.close(bar_fig)

    completed_names = report.videos_completed
    delta_fig, delta_ax = plt.subplots(figsize=(max(10, len(completed_names)), 5))
    for label in labels:
        if label == report.baseline_label:
            continue
        deltas = [
            item.experiment_means[label] - item.experiment_means[report.baseline_label] for item in report.per_video
        ]
        delta_ax.plot(completed_names, deltas, marker="o", label=label)
    delta_ax.axhline(0.0, color="black", linewidth=1)
    delta_ax.set_xticks(range(len(completed_names)))
    delta_ax.set_xticklabels(completed_names, rotation=45, ha="right")
    delta_ax.set_ylabel("Delta vs baseline (dB)")
    delta_ax.set_title("Per-video PSNR delta vs baseline")
    delta_ax.legend()
    delta_fig.tight_layout()
    delta_fig.savefig(output_path / "aggregate_delta_vs_baseline.png", dpi=200)
    plt.close(delta_fig)

    logging.info("Saved temporal PSNR sweep plots to {}", output_path)


def main() -> None:
    """Run the temporal PSNR sweep."""
    args = parse_args()

    from cosmos_framework.evaluation.tokenizer.model_runners import load_uniae_model
    from cosmos_framework.tools.tokenizer.visual.visualize_video_recon import (
        load_video_as_tensor,
        resolve_video_downsample_strategy,
        setup_environment,
    )

    stride_frames = validate_positive_values(args.stride, [12, 16, 20, 24], allow_zero=False)
    cache_frames = validate_positive_values(args.cache, [0, 4, 8], allow_zero=True)
    modulos = validate_modulos(args.modulo)
    video_paths = collect_video_paths(args.video_dir, args.video_name, args.max_videos)

    setup_environment(args.user)
    device = torch.device("cuda")
    model, config = load_uniae_model(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        use_ema=args.use_ema,
        precision=args.precision,
        device=device,
        s3_credential=args.s3_credential,
    )
    downsample_strategy = args.downsample_strategy
    if downsample_strategy is None:
        downsample_strategy = resolve_video_downsample_strategy(config)

    default_window_frames, default_stride_frames, default_cache_frames = get_default_inference_temporal_settings(
        model.network
    )
    window_frames = validate_positive_values(args.window, [default_window_frames], allow_zero=False)
    default_encoder_batch_frames = int(getattr(model.network, "num_sample_frames_batch_size"))
    encoder_batch_frames = resolve_encoder_batch_frames(args.encoder_batch_frames, default_encoder_batch_frames)
    experiments = build_experiment_grid(encoder_batch_frames, window_frames, stride_frames, cache_frames)
    baseline_label = resolve_baseline_label(
        experiments,
        default_encoder_batch_frames=default_encoder_batch_frames,
        default_window_frames=default_window_frames,
        default_stride_frames=default_stride_frames,
        default_cache_frames=default_cache_frames,
        requested_baseline_label=args.baseline_label,
    )
    logging.info(
        "Running temporal PSNR sweep on {} videos with baseline {}",
        len(video_paths),
        baseline_label,
    )

    reconstruct_args = SimpleNamespace(
        precision=args.precision,
        short_size=args.short_size,
        downsample_strategy=downsample_strategy,
        discrete=args.discrete,
    )

    per_video: list[VideoSweepSummary] = []
    skipped: list[SkippedVideo] = []
    experiment_reports_by_video: dict[str, list[ExperimentReport]] = {}

    for video_path in video_paths:
        logging.info("Processing {}", video_path.name)
        try:
            video_tensor = load_video_as_tensor(str(video_path), args.fps)
            video_clip = select_video_clip(video_tensor, start_frame=args.start_frame, num_frames=args.num_frames)
            reports = [
                run_experiment(model, video_clip, reconstruct_args, experiment, modulos) for experiment in experiments
            ]
        except Exception as exc:  # noqa: BLE001
            if not args.skip_errors:
                raise
            skipped.append(SkippedVideo(video_name=video_path.name, error=repr(exc)))
            logging.warning("Skipping {} due to error: {}", video_path.name, exc)
            continue

        per_video_report = TemporalPsnrReport(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            default_decoder_window_frames=default_window_frames,
            default_decoder_stride_frames=default_stride_frames,
            default_decoder_cache_frames=default_cache_frames,
            clip=build_clip_metadata(
                video_path=str(video_path),
                resampled_total_frames=int(video_tensor.shape[0]),
                start_frame=args.start_frame,
                num_frames=args.num_frames,
                short_size=args.short_size,
                fps=args.fps,
                discrete=args.discrete,
                use_ema=args.use_ema,
            ),
            experiments=reports,
        )
        video_output_dir = Path(args.output_dir) / video_path.stem
        write_report(str(video_output_dir / "temporal_psnr_report.json"), per_video_report)
        write_plots(str(video_output_dir), per_video_report)

        experiment_reports_by_video[video_path.name] = reports
        experiment_means = {report.label: report.mean_psnr for report in reports}
        best_report = max(reports, key=lambda report: report.mean_psnr)
        baseline_mean = experiment_means[baseline_label]
        per_video.append(
            VideoSweepSummary(
                video_name=video_path.name,
                best_label=best_report.label,
                best_mean_psnr=best_report.mean_psnr,
                baseline_mean_psnr=baseline_mean,
                delta_best_vs_baseline=best_report.mean_psnr - baseline_mean,
                experiment_means=experiment_means,
            )
        )

    if not per_video:
        raise RuntimeError("No videos completed successfully. Nothing to summarize.")

    aggregate_report = build_aggregate_report(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        fps=args.fps,
        short_size=args.short_size,
        num_frames=args.num_frames,
        start_frame=args.start_frame,
        downsample_strategy=downsample_strategy,
        baseline_label=baseline_label,
        video_names_requested=[path.name for path in video_paths],
        per_video=per_video,
        skipped=skipped,
        experiment_reports_by_video=experiment_reports_by_video,
        modulos=modulos,
    )
    write_aggregate_report(args.output_dir, aggregate_report)
    write_aggregate_plots(args.output_dir, aggregate_report)


if __name__ == "__main__":
    main()
