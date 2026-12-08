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

"""Temporal PSNR diagnostic for tokenizer chunk-boundary analysis.

This script runs one real video clip through the tokenizer reconstruction path
under one or more decoder temporal schedules and records per-frame PSNR. The
primary goal is to test whether periodic reconstruction dips align with decoder
step boundaries, encoder chunk boundaries, or their compound period.

Outputs are written as JSON so plotting can happen outside the repo.
"""

from __future__ import annotations  # noqa: I001 - preserve source import order

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import torch
from loguru import logger as logging

from cosmos_framework.evaluation.tokenizer.visual.metric import compute_psnr


@dataclass(frozen=True)
class TemporalExperiment:
    """Single decoder temporal schedule to evaluate."""

    label: str
    decoder_window_frames: int
    decoder_stride_frames: int
    decoder_cache_frames: int
    encoder_batch_frames: int | None = None


@dataclass(frozen=True)
class ModuloBucketSummary:
    """Mean PSNR for one modulo bucket."""

    bucket_index: int
    count: int
    mean_psnr: float


@dataclass(frozen=True)
class ExperimentReport:
    """Serialized results for one temporal schedule."""

    label: str
    decoder_window_frames: int
    decoder_stride_frames: int
    decoder_cache_frames: int
    per_frame_psnr: list[float]
    mean_psnr: float
    min_psnr: float
    max_psnr: float
    std_psnr: float
    modulo_summaries: dict[str, list[ModuloBucketSummary]]
    encoder_batch_frames: int | None = None


@dataclass(frozen=True)
class ClipMetadata:
    """Input clip metadata stored with the experiment output."""

    video_path: str
    resampled_total_frames: int
    clip_start_frame: int
    clip_num_frames: int
    short_size: int
    fps: int
    discrete: bool
    use_ema: bool


@dataclass(frozen=True)
class TemporalPsnrReport:
    """Top-level JSON payload for the temporal PSNR experiment."""

    config_path: str
    checkpoint_path: str
    default_decoder_window_frames: int
    default_decoder_stride_frames: int
    default_decoder_cache_frames: int
    clip: ClipMetadata
    experiments: list[ExperimentReport]


class ExperimentSpecParseError(ValueError):
    """Raised when ``--experiment`` has an invalid format."""


@contextmanager
def override_decoder_temporal_settings(
    network: torch.nn.Module,
    *,
    decoder_window_frames: int,
    decoder_stride_frames: int,
    decoder_cache_frames: int,
    encoder_batch_frames: int | None = None,
) -> Iterable[None]:
    """Temporarily override temporal inference settings on the network."""
    original_encoder_batch = getattr(network, "num_sample_frames_batch_size")
    original_stride = getattr(network, "num_sample_frames_stride")
    original_cache = getattr(network, "kv_cache_size")
    original_inference_window = getattr(network, "inference_num_sample_frames_batch_size", original_encoder_batch)
    original_inference_stride = getattr(network, "inference_num_sample_frames_stride", original_stride)
    original_inference_cache = getattr(network, "inference_kv_cache_size", original_cache)
    if encoder_batch_frames is not None:
        network.num_sample_frames_batch_size = encoder_batch_frames
    network.num_sample_frames_stride = decoder_stride_frames
    network.kv_cache_size = decoder_cache_frames
    if hasattr(network, "inference_num_sample_frames_batch_size"):
        network.inference_num_sample_frames_batch_size = decoder_window_frames
    if hasattr(network, "inference_num_sample_frames_stride"):
        network.inference_num_sample_frames_stride = decoder_stride_frames
    if hasattr(network, "inference_kv_cache_size"):
        network.inference_kv_cache_size = decoder_cache_frames
    try:
        yield
    finally:
        network.num_sample_frames_batch_size = original_encoder_batch
        network.num_sample_frames_stride = original_stride
        network.kv_cache_size = original_cache
        if hasattr(network, "inference_num_sample_frames_batch_size"):
            network.inference_num_sample_frames_batch_size = original_inference_window
        if hasattr(network, "inference_num_sample_frames_stride"):
            network.inference_num_sample_frames_stride = original_inference_stride
        if hasattr(network, "inference_kv_cache_size"):
            network.inference_kv_cache_size = original_inference_cache


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the temporal PSNR experiment."""
    parser = argparse.ArgumentParser(description="Temporal PSNR diagnostic for tokenizer video reconstruction")
    parser.add_argument("--config", type=str, required=True, help="Experiment config path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (local or s3://)")
    parser.add_argument("--video_path", type=str, required=True, help="Input video path (local mp4)")
    parser.add_argument("--output_json", type=str, required=True, help="Destination JSON report path")
    parser.add_argument(
        "--plot_dir",
        type=str,
        default=None,
        help="Optional directory for PNG plots. When unset, plots are not generated.",
    )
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
        "--experiment",
        action="append",
        default=None,
        help=(
            "Experiment in the form label:decoder_stride_frames:decoder_cache_frames "
            "or label:decoder_window_frames:decoder_stride_frames:decoder_cache_frames. May be repeated."
        ),
    )
    return parser.parse_args()


def parse_experiment_specs(
    specs: list[str] | None,
    *,
    default_window_frames: int,
    default_stride_frames: int,
    default_cache_frames: int,
) -> list[TemporalExperiment]:
    """Parse repeated ``--experiment`` specifications.

    When no experiments are provided, returns a single ``default`` run using the
    network's current stride and cache settings.
    """
    if not specs:
        return [
            TemporalExperiment(
                label="default",
                decoder_window_frames=default_window_frames,
                decoder_stride_frames=default_stride_frames,
                decoder_cache_frames=default_cache_frames,
                encoder_batch_frames=None,
            )
        ]

    experiments: list[TemporalExperiment] = []
    seen_labels: set[str] = set()
    for spec in specs:
        parts = spec.split(":")
        if len(parts) not in (3, 4):
            raise ExperimentSpecParseError(
                f"Invalid experiment specification {spec!r}. Expected "
                "label:stride_frames:cache_frames or label:window_frames:stride_frames:cache_frames."
            )
        if len(parts) == 3:
            label, stride_text, cache_text = parts
            window_text = stride_text
        else:
            label, window_text, stride_text, cache_text = parts
        if not label:
            raise ExperimentSpecParseError("Experiment label must be non-empty.")
        if label in seen_labels:
            raise ExperimentSpecParseError(f"Duplicate experiment label {label!r}.")
        try:
            window_frames = int(window_text)
            stride_frames = int(stride_text)
            cache_frames = int(cache_text)
        except ValueError as exc:
            raise ExperimentSpecParseError(
                f"Invalid experiment specification {spec!r}. Window, stride, and cache must be integers."
            ) from exc
        if window_frames <= 0:
            raise ExperimentSpecParseError("Decoder window must be positive.")
        if stride_frames <= 0:
            raise ExperimentSpecParseError("Decoder stride must be positive.")
        if window_frames < stride_frames:
            raise ExperimentSpecParseError("Decoder window must be at least as large as decoder stride.")
        if cache_frames < 0:
            raise ExperimentSpecParseError("Decoder cache must be non-negative.")
        experiments.append(
            TemporalExperiment(
                label=label,
                decoder_window_frames=window_frames,
                decoder_stride_frames=stride_frames,
                decoder_cache_frames=cache_frames,
                encoder_batch_frames=None,
            )
        )
        seen_labels.add(label)
    return experiments


def get_default_inference_temporal_settings(network: torch.nn.Module) -> tuple[int, int, int]:
    """Return the active non-causal inference window/stride/cache settings in raw frames."""
    default_window_frames = int(
        getattr(network, "inference_num_sample_frames_batch_size", network.num_sample_frames_batch_size)
    )
    default_stride_frames = int(
        getattr(network, "inference_num_sample_frames_stride", network.num_sample_frames_stride)
    )
    default_cache_frames = int(getattr(network, "inference_kv_cache_size", network.kv_cache_size))
    return default_window_frames, default_stride_frames, default_cache_frames


def validate_modulos(modulos: list[int] | None) -> list[int]:
    """Normalize modulo periods for grouped PSNR summaries."""
    normalized = modulos if modulos is not None else [12, 16, 48]
    if not normalized:
        raise ValueError("At least one modulo period must be provided.")
    unique_modulos: list[int] = []
    seen: set[int] = set()
    for modulo in normalized:
        if modulo <= 0:
            raise ValueError(f"Modulo periods must be positive. Got {modulo}.")
        if modulo not in seen:
            unique_modulos.append(modulo)
            seen.add(modulo)
    return unique_modulos


def select_video_clip(video_tensor: torch.Tensor, start_frame: int, num_frames: int) -> torch.Tensor:
    """Slice a resampled video tensor to a fixed temporal window."""
    if video_tensor.ndim != 4:
        raise ValueError(f"Expected video tensor with shape (T, H, W, C), got {tuple(video_tensor.shape)}")
    total_frames = int(video_tensor.shape[0])
    if start_frame < 0:
        raise ValueError(f"start_frame must be non-negative, got {start_frame}")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if start_frame >= total_frames:
        raise ValueError(f"start_frame {start_frame} is outside the resampled clip with {total_frames} frames")
    end_frame = start_frame + num_frames
    if end_frame > total_frames:
        raise ValueError(
            f"Requested frames [{start_frame}, {end_frame}) exceed the resampled clip length {total_frames}"
        )
    return video_tensor[start_frame:end_frame].clone()


def compute_per_frame_psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> list[float]:
    """Compute one PSNR value per frame for `(T, C, H, W)` videos in `[0, 1]`."""
    if original.shape != reconstructed.shape:
        raise ValueError(f"Expected matching shapes, got {tuple(original.shape)} and {tuple(reconstructed.shape)}")
    if original.ndim != 4:
        raise ValueError(f"Expected (T, C, H, W) tensors, got ndim={original.ndim}")
    return [compute_psnr(original[idx], reconstructed[idx], max_value=1.0) for idx in range(original.shape[0])]


def summarize_modulo(psnr_values: list[float], modulo: int) -> list[ModuloBucketSummary]:
    """Aggregate per-frame PSNR by ``frame_idx % modulo``."""
    if modulo <= 0:
        raise ValueError(f"modulo must be positive, got {modulo}")
    if not psnr_values:
        raise ValueError("psnr_values must be non-empty")

    buckets: dict[int, list[float]] = defaultdict(list)
    for frame_idx, value in enumerate(psnr_values):
        buckets[frame_idx % modulo].append(value)

    return [
        ModuloBucketSummary(
            bucket_index=bucket_idx,
            count=len(values),
            mean_psnr=float(mean(values)),
        )
        for bucket_idx, values in sorted(buckets.items())
    ]


def summarize_experiment(
    experiment: TemporalExperiment,
    per_frame_psnr: list[float],
    modulos: list[int],
) -> ExperimentReport:
    """Build a serializable summary for one experiment."""
    modulo_summaries = {str(modulo): summarize_modulo(per_frame_psnr, modulo) for modulo in modulos}
    std_psnr = float(pstdev(per_frame_psnr)) if len(per_frame_psnr) > 1 else 0.0
    return ExperimentReport(
        label=experiment.label,
        decoder_window_frames=experiment.decoder_window_frames,
        decoder_stride_frames=experiment.decoder_stride_frames,
        decoder_cache_frames=experiment.decoder_cache_frames,
        per_frame_psnr=per_frame_psnr,
        mean_psnr=float(mean(per_frame_psnr)),
        min_psnr=float(min(per_frame_psnr)),
        max_psnr=float(max(per_frame_psnr)),
        std_psnr=std_psnr,
        modulo_summaries=modulo_summaries,
        encoder_batch_frames=experiment.encoder_batch_frames,
    )


def run_experiment(
    model: Any,
    video_clip: torch.Tensor,
    args: argparse.Namespace,
    experiment: TemporalExperiment,
    modulos: list[int],
) -> ExperimentReport:
    """Run one decoder temporal schedule on the same input clip."""
    from cosmos_framework.tools.tokenizer.visual.visualize_video_recon import reconstruct_video

    logging.info(
        "Running experiment {} with encoder_batch_frames={} decoder_window_frames={} decoder_stride_frames={} "
        "decoder_cache_frames={}",
        experiment.label,
        experiment.encoder_batch_frames,
        experiment.decoder_window_frames,
        experiment.decoder_stride_frames,
        experiment.decoder_cache_frames,
    )
    with override_decoder_temporal_settings(
        model.network,
        decoder_window_frames=experiment.decoder_window_frames,
        decoder_stride_frames=experiment.decoder_stride_frames,
        decoder_cache_frames=experiment.decoder_cache_frames,
        encoder_batch_frames=experiment.encoder_batch_frames,
    ):
        original, reconstructed = reconstruct_video(model, video_clip, args)
    per_frame_psnr = compute_per_frame_psnr(original, reconstructed)
    return summarize_experiment(experiment, per_frame_psnr, modulos)


def build_clip_metadata(
    *,
    video_path: str,
    resampled_total_frames: int,
    start_frame: int,
    num_frames: int,
    short_size: int,
    fps: int,
    discrete: bool,
    use_ema: bool,
) -> ClipMetadata:
    """Create the clip metadata section for the JSON report."""
    return ClipMetadata(
        video_path=video_path,
        resampled_total_frames=resampled_total_frames,
        clip_start_frame=start_frame,
        clip_num_frames=num_frames,
        short_size=short_size,
        fps=fps,
        discrete=discrete,
        use_ema=use_ema,
    )


def write_report(output_path: str, report: TemporalPsnrReport) -> None:
    """Serialize the temporal PSNR report to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2))
    logging.info("Saved temporal PSNR report to {}", path)


def _prepare_matplotlib_env() -> None:
    """Configure a writable Matplotlib cache directory for batch jobs."""
    if "MPLCONFIGDIR" not in os.environ:
        mpl_dir = Path("/tmp/matplotlib-codex")
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)


def write_plots(output_dir: str, report: TemporalPsnrReport) -> None:
    """Write PNG plots for per-frame PSNR and modulo summaries."""
    _prepare_matplotlib_env()
    import matplotlib.pyplot as plt

    plot_dir = Path(output_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    frame_fig, frame_ax = plt.subplots(figsize=(14, 5))
    for experiment in report.experiments:
        frame_indices = list(range(len(experiment.per_frame_psnr)))
        label = (
            f"{experiment.label} "
            f"(enc={experiment.encoder_batch_frames}, "
            f"window={experiment.decoder_window_frames}, "
            f"stride={experiment.decoder_stride_frames}, cache={experiment.decoder_cache_frames})"
        )
        frame_ax.plot(frame_indices, experiment.per_frame_psnr, label=label, linewidth=1.5)
    frame_ax.set_xlabel("Frame index")
    frame_ax.set_ylabel("PSNR (dB)")
    frame_ax.set_title("Per-frame PSNR")
    frame_ax.grid(True, alpha=0.3)
    frame_ax.legend()
    frame_fig.tight_layout()
    frame_fig.savefig(plot_dir / "per_frame_psnr.png", dpi=200)
    plt.close(frame_fig)

    modulo_keys = sorted(report.experiments[0].modulo_summaries.keys(), key=int) if report.experiments else []
    for modulo_key in modulo_keys:
        modulo_fig, modulo_ax = plt.subplots(figsize=(10, 4))
        for experiment in report.experiments:
            buckets = experiment.modulo_summaries[modulo_key]
            x_values = [bucket.bucket_index for bucket in buckets]
            y_values = [bucket.mean_psnr for bucket in buckets]
            label = (
                f"{experiment.label} "
                f"(enc={experiment.encoder_batch_frames}, "
                f"window={experiment.decoder_window_frames}, "
                f"stride={experiment.decoder_stride_frames}, cache={experiment.decoder_cache_frames})"
            )
            modulo_ax.plot(x_values, y_values, marker="o", label=label, linewidth=1.5)
        modulo_ax.set_xlabel(f"frame_idx % {modulo_key}")
        modulo_ax.set_ylabel("Mean PSNR (dB)")
        modulo_ax.set_title(f"Mean PSNR grouped by frame_idx % {modulo_key}")
        modulo_ax.grid(True, alpha=0.3)
        modulo_ax.legend()
        modulo_fig.tight_layout()
        modulo_fig.savefig(plot_dir / f"modulo_{modulo_key}.png", dpi=200)
        plt.close(modulo_fig)

    logging.info("Saved temporal PSNR plots to {}", plot_dir)


def main() -> None:
    """Run the temporal PSNR diagnostic experiment."""
    args = parse_args()

    from cosmos_framework.evaluation.tokenizer.model_runners import load_uniae_model
    from cosmos_framework.tools.tokenizer.visual.visualize_video_recon import (
        load_video_as_tensor,
        resolve_video_downsample_strategy,
        setup_environment,
    )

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
    if args.downsample_strategy is None:
        args.downsample_strategy = resolve_video_downsample_strategy(config)

    video_tensor = load_video_as_tensor(args.video_path, args.fps)
    video_clip = select_video_clip(video_tensor, start_frame=args.start_frame, num_frames=args.num_frames)
    modulos = validate_modulos(args.modulo)

    default_window_frames, default_stride_frames, default_cache_frames = get_default_inference_temporal_settings(
        model.network
    )
    experiments = parse_experiment_specs(
        args.experiment,
        default_window_frames=default_window_frames,
        default_stride_frames=default_stride_frames,
        default_cache_frames=default_cache_frames,
    )

    reports = [run_experiment(model, video_clip, args, experiment, modulos) for experiment in experiments]
    report = TemporalPsnrReport(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        default_decoder_window_frames=default_window_frames,
        default_decoder_stride_frames=default_stride_frames,
        default_decoder_cache_frames=default_cache_frames,
        clip=build_clip_metadata(
            video_path=args.video_path,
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
    write_report(args.output_json, report)
    if args.plot_dir is not None:
        write_plots(args.plot_dir, report)


if __name__ == "__main__":
    main()
