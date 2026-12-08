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

"""Plot frame-wise PSNR curves from ActivityNet evaluation results.

Reads result JSON files produced by `cosmos_framework.evaluation.tokenizer.visual.offline`
(task: activitynet_framewise_psnr) and renders comparison plots.

Usage:
    python -m cosmos_framework.tools.tokenizer.visual.activitynet_framewise_psnr \\
        --result_json /path/wan2pt2_results.json /path/uniae_results.json \\
        --output_dir /path/to/logs
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path("/tmp") / f"matplotlib-{os.getuid()}")
if "XDG_CACHE_HOME" not in os.environ:
    xdg_cache_home = Path("/tmp") / f"xdg-cache-{os.getuid()}"
    xdg_cache_home.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache_home)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def _mean(values: list[float]) -> float:
    """Compute arithmetic mean for a non-empty list."""
    if not values:
        raise ValueError("Cannot compute mean of an empty list.")
    return sum(values) / len(values)


def _std_error(values: list[float]) -> float:
    """Compute standard error for a list."""
    if len(values) <= 1:
        return 0.0
    mean_value = _mean(values)
    variance = sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance) / math.sqrt(len(values))


def _boundary_centers(trace_len: int, interval_frames: int, radius: int) -> list[int]:
    """Return boundary frame indices that can support a full centered window."""
    if interval_frames <= 0:
        return []
    centers: list[int] = []
    for boundary_idx in range(interval_frames, trace_len, interval_frames):
        if boundary_idx - radius >= 0 and boundary_idx + radius < trace_len:
            centers.append(boundary_idx)
    return centers


def _boundary_dip_depths(
    trace: list[float],
    interval_frames: int,
    radius: int,
    reference_inner_radius: int,
    dip_radius: int,
) -> list[float]:
    """Measure local boundary dip depths around every boundary."""
    if dip_radius > reference_inner_radius:
        raise ValueError(f"Dip radius must be <= reference inner radius, got {dip_radius} > {reference_inner_radius}.")

    offsets = list(range(-radius, radius + 1))
    centers = _boundary_centers(len(trace), interval_frames, radius)
    reference_offsets = [offset for offset in offsets if abs(offset) >= reference_inner_radius]
    dip_offsets = [offset for offset in offsets if abs(offset) <= dip_radius]
    dip_depths: list[float] = []
    for center in centers:
        reference_mean = _mean([trace[center + offset] for offset in reference_offsets])
        boundary_mean = _mean([trace[center + offset] for offset in dip_offsets])
        dip_depths.append(reference_mean - boundary_mean)
    return dip_depths


def plot_framewise_psnr(
    curves: dict[str, list[float]],
    output_path: Path,
    title: str = "Frame-wise PSNR — ActivityNet (≥1000 frames, first 1000 frames)",
    boundary_interval_frames: int | None = None,
) -> None:
    """Plot one mean PSNR curve per model.

    Args:
        curves: mapping of label → list of per-frame mean PSNR values
        output_path: save path (.png or .pdf)
        title: plot title
        boundary_interval_frames: optional periodic runtime-boundary spacing
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    styles = [
        ("#111111", "--", 2.2),
        ("#1f77b4", "-", 1.7),
        ("#ff7f0e", "-", 1.7),
        ("#2ca02c", "-.", 1.7),
        ("#d62728", ":", 2.0),
        ("#9467bd", "-", 1.7),
        ("#8c564b", "-.", 1.7),
        ("#17becf", ":", 2.0),
    ]
    for index, (label, trace) in enumerate(curves.items()):
        color, linestyle, linewidth = styles[index % len(styles)]
        frames = list(range(len(trace)))
        ax.plot(frames, trace, label=label, color=color, linestyle=linestyle, linewidth=linewidth)

    if boundary_interval_frames is not None and boundary_interval_frames > 0:
        max_frames = max((len(trace) for trace in curves.values()), default=0)
        for boundary_idx in range(boundary_interval_frames, max_frames, boundary_interval_frames):
            ax.axvline(boundary_idx, color="#7f7f7f", linestyle="--", linewidth=1.0, alpha=0.35)

    ax.set_xlabel("Frame index", fontsize=12)
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logging.info(f"Saved plot to {output_path}")


def plot_framewise_psnr_rows(
    curves: dict[str, list[float]],
    output_path: Path,
    title: str = "Frame-wise PSNR — ActivityNet (≥1000 frames, first 1000 frames)",
    boundary_interval_frames: int | None = None,
    boundary_interval_by_label: dict[str, int] | None = None,
) -> None:
    """Plot one mean PSNR curve per row.

    Args:
        curves: mapping of label → list of per-frame mean PSNR values
        output_path: save path (.png or .pdf)
        title: plot title
        boundary_interval_frames: optional periodic runtime-boundary spacing
    """
    num_rows = len(curves)
    fig, axes = plt.subplots(num_rows, 1, figsize=(12, 2.7 * num_rows), sharex=True)
    if num_rows == 1:
        axes = [axes]

    styles = [
        ("#111111", "--", 2.2),
        ("#1f77b4", "-", 1.8),
        ("#ff7f0e", "-", 1.8),
        ("#2ca02c", "-", 1.8),
    ]
    for index, ((label, trace), ax) in enumerate(zip(curves.items(), axes, strict=True)):
        color, linestyle, linewidth = styles[index % len(styles)]
        frames = list(range(len(trace)))
        ax.plot(frames, trace, color=color, linestyle=linestyle, linewidth=linewidth)
        interval_frames = boundary_interval_by_label.get(label) if boundary_interval_by_label is not None else None
        if interval_frames is None:
            interval_frames = boundary_interval_frames
        if interval_frames is not None and interval_frames > 0:
            for boundary_idx in range(interval_frames, len(trace), interval_frames):
                ax.axvline(boundary_idx, color="#7f7f7f", linestyle="--", linewidth=0.9, alpha=0.32)
        ax.set_title(label, fontsize=11)
        ax.set_ylabel("PSNR (dB)", fontsize=10)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Frame index", fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logging.info(f"Saved plot to {output_path}")


def plot_boundary_dip_bars(
    curves: dict[str, list[float]],
    output_path: Path,
    title: str,
    boundary_interval_by_label: dict[str, int],
    radius: int = 20,
    reference_inner_radius: int = 12,
    dip_radius: int = 2,
) -> None:
    """Plot mean boundary dip depth as bars."""
    labels: list[str] = []
    mean_dips: list[float] = []
    error_bars: list[float] = []
    colors = ["#111111", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf"]
    for label, trace in curves.items():
        interval_frames = boundary_interval_by_label.get(label)
        if interval_frames is None:
            continue
        dip_depths = _boundary_dip_depths(trace, interval_frames, radius, reference_inner_radius, dip_radius)
        if not dip_depths:
            continue
        labels.append(label)
        mean_dips.append(_mean(dip_depths))
        error_bars.append(_std_error(dip_depths))

    if not labels:
        logging.error("No boundary dip bars could be computed.")
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x_positions = list(range(len(labels)))
    ax.bar(x_positions, mean_dips, yerr=error_bars, color=colors[: len(labels)], alpha=0.82, capsize=4)
    ax.axhline(0.0, color="#7f7f7f", linewidth=0.9)
    for x_position, mean_dip in zip(x_positions, mean_dips, strict=True):
        ax.text(x_position, mean_dip, f"{mean_dip:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Dip depth (dB)")
    ax.set_title(
        f"{title}\nreference |offset| >= {reference_inner_radius}, boundary |offset| <= {dip_radius}",
        fontsize=12,
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logging.info(f"Saved plot to {output_path}")


def plot_from_json(
    result_jsons: list[str],
    output_dir: Path,
    labels: list[str] | None = None,
    output_name: str = "activitynet_framewise_psnr_comparison.png",
    title: str = "Frame-wise PSNR — ActivityNet (≥1000 frames, first 1000 frames)",
    separate_rows: bool = False,
    boundary_bar: bool = False,
    boundary_radius: int = 20,
    boundary_reference_inner_radius: int = 12,
    boundary_dip_radius: int = 2,
    default_boundary_interval: int | None = None,
    fixed_boundary_interval: int | None = None,
) -> None:
    """Load saved result JSONs and plot frame-wise PSNR curves."""
    curves: dict[str, list[float]] = {}
    boundary_interval_frames: int | None = None
    boundary_interval_by_label: dict[str, int] = {}
    for index, path in enumerate(result_jsons):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if labels is not None:
            label = labels[index]
        else:
            base_label = Path(path).stem
            pad_frames = data.get("video_pad_frames")
            if isinstance(pad_frames, int) and pad_frames > 0:
                label = f"{base_label} (chunk_pad={pad_frames})"
            else:
                label = base_label
        for key, value in data.items():
            if key.endswith("framewise_psnr_mean_curve") and isinstance(value, list):
                curves[label] = value
                break
        interval_value = data.get("activitynet_framewise_psnr_boundary_interval_frames")
        if isinstance(interval_value, int) and interval_value > 0:
            boundary_interval_by_label[label] = interval_value
            if boundary_interval_frames is None:
                boundary_interval_frames = interval_value
    if default_boundary_interval is not None and default_boundary_interval > 0:
        for label in curves:
            boundary_interval_by_label.setdefault(label, default_boundary_interval)
    if fixed_boundary_interval is not None and fixed_boundary_interval > 0:
        boundary_interval_by_label = {label: fixed_boundary_interval for label in curves}
    if not curves:
        logging.error("No framewise_psnr_mean_curve found in provided JSON files.")
        return
    out_path = output_dir / output_name
    if boundary_bar:
        plot_boundary_dip_bars(
            curves,
            out_path,
            title=title,
            boundary_interval_by_label=boundary_interval_by_label,
            radius=boundary_radius,
            reference_inner_radius=boundary_reference_inner_radius,
            dip_radius=boundary_dip_radius,
        )
    elif separate_rows:
        plot_framewise_psnr_rows(
            curves,
            out_path,
            title=title,
            boundary_interval_frames=boundary_interval_frames,
            boundary_interval_by_label=boundary_interval_by_label,
        )
    else:
        plot_framewise_psnr(curves, out_path, title=title, boundary_interval_frames=boundary_interval_frames)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--result_json",
        nargs="+",
        required=True,
        help="Paths to result JSON files from offline evaluation activitynet_framewise_psnr task",
    )
    parser.add_argument(
        "--label",
        nargs="+",
        default=None,
        help="Optional plot labels. Must have the same count/order as --result_json.",
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--output_name",
        type=str,
        default="activitynet_framewise_psnr_comparison.png",
        help="Output PNG filename under --output_dir.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Frame-wise PSNR — ActivityNet (≥1000 frames, first 1000 frames)",
        help="Plot title.",
    )
    parser.add_argument(
        "--separate_rows",
        action="store_true",
        help="Plot each result as a separate Nx1 row instead of overlaying curves.",
    )
    parser.add_argument(
        "--boundary_bar",
        action="store_true",
        help="Plot boundary dip depth as a bar chart.",
    )
    parser.add_argument(
        "--boundary_radius",
        type=int,
        default=20,
        help="Frame radius around each boundary for --boundary_bar.",
    )
    parser.add_argument(
        "--boundary_reference_inner_radius",
        type=int,
        default=12,
        help="Inner radius for local reference frames in boundary plots.",
    )
    parser.add_argument(
        "--boundary_dip_radius",
        type=int,
        default=2,
        help="Frame radius around the boundary center for --boundary_bar dip measurement.",
    )
    parser.add_argument(
        "--default_boundary_interval",
        type=int,
        default=None,
        help="Fallback boundary interval for result JSONs that do not record one.",
    )
    parser.add_argument(
        "--fixed_boundary_interval",
        type=int,
        default=None,
        help="Override all recorded boundary intervals with one shared comparison interval.",
    )
    args = parser.parse_args()

    if args.label is not None and len(args.label) != len(args.result_json):
        parser.error("--label must have the same number of entries as --result_json.")

    plot_from_json(
        args.result_json,
        Path(args.output_dir),
        labels=args.label,
        output_name=args.output_name,
        title=args.title,
        separate_rows=args.separate_rows,
        boundary_bar=args.boundary_bar,
        boundary_radius=args.boundary_radius,
        boundary_reference_inner_radius=args.boundary_reference_inner_radius,
        boundary_dip_radius=args.boundary_dip_radius,
        default_boundary_interval=args.default_boundary_interval,
        fixed_boundary_interval=args.fixed_boundary_interval,
    )


if __name__ == "__main__":
    main()
