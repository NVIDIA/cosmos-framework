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

"""Plot MoViRec runtime-vs-reconstruction-error results.

The built-in public baselines are copied from the madebyollin/movirec dataset
card table for the 2025-12-11 run. Local points are read from offline evaluation
JSON files produced by ``cosmos_framework.evaluation.tokenizer.visual.offline``.

Example:
    python -m cosmos_framework.tools.tokenizer.visual.plot_movirec_results \
        --local-result logs/movirec_wan2pt2_full_4gpu_pbss_v1/eval_results_Wan2.2_VAE_wan2pt2.json \
        --local-label "Wan 2.2 reproduced" \
        --local-runtime-seconds 2.2 \
        --local-result logs/movirec_uniae_dense_batched_full_rerun/eval_results_iter_000050000_uniae.json \
        --local-label "UniAE S3 dense_batched rerun" \
        --output logs/movirec_uniae_dense_batched_full_rerun/movirec_runtime_mse_with_uniae.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MoviRecPoint:
    """One point in the MoViRec runtime/quality plot."""

    name: str
    runtime_seconds_per_video: float
    jedi_vjepa_probe_mse: float
    family: str


PUBLIC_TINY_FAMILY = "Public tiny VAE"
PUBLIC_FULL_SIZE_FAMILY = "Public full-size VAE"
LOCAL_FAMILY = "Local eval JSON"


PUBLIC_BASELINES: tuple[MoviRecPoint, ...] = (
    MoviRecPoint("Hunyuan Video", 6.2, 0.0032, PUBLIC_FULL_SIZE_FAMILY),
    MoviRecPoint("TAEHV", 0.2, 0.0120, PUBLIC_TINY_FAMILY),
    MoviRecPoint("TAEHV1.5", 0.0, 0.0125, PUBLIC_TINY_FAMILY),
    MoviRecPoint("TAEOS1.3", 0.2, 0.0107, PUBLIC_TINY_FAMILY),
    MoviRecPoint("TAEW2.1", 0.2, 0.0070, PUBLIC_TINY_FAMILY),
    MoviRecPoint("TAEW2.2", 0.0, 0.0110, PUBLIC_TINY_FAMILY),
    MoviRecPoint("Wan 2.1", 2.1, 0.0030, PUBLIC_FULL_SIZE_FAMILY),
    MoviRecPoint("Wan 2.2", 2.2, 0.0022, PUBLIC_FULL_SIZE_FAMILY),
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-result",
        action="append",
        type=Path,
        default=[],
        help="Offline MoViRec eval JSON to overlay. Can be passed multiple times.",
    )
    parser.add_argument(
        "--local-label",
        action="append",
        type=str,
        default=[],
        help="Label for the corresponding --local-result. Defaults to JSON metadata.",
    )
    parser.add_argument(
        "--local-runtime-seconds",
        action="append",
        type=float,
        default=[],
        help=(
            "Optional seconds/video override for the corresponding --local-result. "
            "Use when matching an external timer scope such as the MoViRec notebook runtime."
        ),
    )
    parser.add_argument(
        "--runtime-scope",
        choices=("vae", "eval"),
        default="vae",
        help=(
            "Runtime field for local JSON points: vae=1/movirec_vae_videos_per_second, "
            "eval=1/movirec_videos_per_second (default: vae)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/movirec_runtime_mse.png"),
        help="Output PNG path.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="MoViRec Runtime vs Reconstruction Error",
        help="Plot title.",
    )
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object from disk."""
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(payload)!r}.")
    return payload


def _default_local_label(result: dict[str, Any], path: Path) -> str:
    """Build a compact label for one local MoViRec result."""
    recon_model = str(result.get("recon_model", path.stem))
    inference_backend = result.get("inference_backend")
    if inference_backend:
        return f"{recon_model} {inference_backend}"
    return recon_model


def _local_runtime_seconds_per_video(result: dict[str, Any], runtime_scope: str) -> float:
    """Compute seconds/video from a local MoViRec result payload."""
    if runtime_scope == "vae":
        throughput_key = "movirec_vae_videos_per_second"
    elif runtime_scope == "eval":
        throughput_key = "movirec_videos_per_second"
    else:
        raise ValueError(f"Unsupported runtime scope: {runtime_scope}")

    videos_per_second = float(result[throughput_key])
    if videos_per_second <= 0:
        raise ValueError(f"{throughput_key} must be positive, got {videos_per_second}.")
    return 1.0 / videos_per_second


def load_local_point(
    path: Path,
    label: str | None,
    runtime_scope: str,
    runtime_seconds_override: float | None,
) -> MoviRecPoint:
    """Load one local result JSON as a plot point."""
    result = _read_json(path)
    if runtime_seconds_override is not None and runtime_seconds_override <= 0:
        raise ValueError(f"--local-runtime-seconds must be positive, got {runtime_seconds_override}.")
    return MoviRecPoint(
        name=label or _default_local_label(result, path),
        runtime_seconds_per_video=runtime_seconds_override
        if runtime_seconds_override is not None
        else _local_runtime_seconds_per_video(result, runtime_scope),
        jedi_vjepa_probe_mse=float(result["movirec_jedi_vjepa_probe_mse"]),
        family=LOCAL_FAMILY,
    )


def build_points(args: argparse.Namespace) -> list[MoviRecPoint]:
    """Build the complete point list."""
    if len(args.local_label) > len(args.local_result):
        raise ValueError("--local-label cannot be provided more times than --local-result.")
    if len(args.local_runtime_seconds) > len(args.local_result):
        raise ValueError("--local-runtime-seconds cannot be provided more times than --local-result.")

    points = list(PUBLIC_BASELINES)
    for index, result_path in enumerate(args.local_result):
        label = args.local_label[index] if index < len(args.local_label) else None
        runtime_seconds_override = (
            args.local_runtime_seconds[index] if index < len(args.local_runtime_seconds) else None
        )
        points.append(load_local_point(result_path, label, args.runtime_scope, runtime_seconds_override))
    return points


def plot_points(points: list[MoviRecPoint], *, title: str, output_path: Path, runtime_scope: str) -> None:
    """Render a MoViRec runtime-vs-MSE scatter plot."""
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    style_by_family = {
        PUBLIC_TINY_FAMILY: {"color": "#8a8f98", "marker": "o", "size": 74, "zorder": 2},
        PUBLIC_FULL_SIZE_FAMILY: {"color": "#2f6fbb", "marker": "s", "size": 82, "zorder": 3},
        LOCAL_FAMILY: {"color": "#d62728", "marker": "*", "size": 210, "zorder": 5},
    }

    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    for family, style in style_by_family.items():
        family_points = [point for point in points if point.family == family]
        if not family_points:
            continue
        ax.scatter(
            [point.runtime_seconds_per_video for point in family_points],
            [point.jedi_vjepa_probe_mse for point in family_points],
            s=style["size"],
            c=style["color"],
            marker=style["marker"],
            edgecolors="white",
            linewidths=0.9,
            label=family,
            zorder=style["zorder"],
        )

    for point in points:
        x_offset = 8 if point.runtime_seconds_per_video < 1.0 else -8
        horizontal_alignment = "left" if point.runtime_seconds_per_video < 1.0 else "right"
        y_offset = 8 if point.family == LOCAL_FAMILY else 5
        vertical_alignment = "bottom"
        if point.name == "Wan 2.2 reproduced":
            x_offset = 10
            y_offset = -14
            horizontal_alignment = "left"
            vertical_alignment = "top"
        ax.annotate(
            point.name,
            (point.runtime_seconds_per_video, point.jedi_vjepa_probe_mse),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha=horizontal_alignment,
            va=vertical_alignment,
            fontsize=8.5,
        )

    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_xlim(-0.01, 7.4)
    ax.set_ylim(0.0015, 0.0134)
    ax.grid(True, which="major", color="#d9dde3", linewidth=0.8)
    ax.grid(True, which="minor", color="#eceff3", linewidth=0.5, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel("Runtime (seconds per 75x256x256 video, log scale)")
    ax.set_ylabel("JEDi V-JEPA Probe MSE (lower is better)")
    scope_label = "VAE-only" if runtime_scope == "vae" else "whole-task"
    ax.text(
        0.01,
        0.02,
        "Public points: MoViRec dataset card 2025-12-11. "
        f"Local points: {scope_label} timer from eval JSON unless overridden.",
        transform=ax.transAxes,
        fontsize=8,
        color="#555b64",
    )
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    points = build_points(args)
    plot_points(points, title=args.title, output_path=args.output, runtime_scope=args.runtime_scope)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
