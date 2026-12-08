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

"""Compare sparse and dense tokenizer runtimes on real TokenBench videos.

This script is intended as a handoff tool for validating the dense frozen
runtime on real content. It:

1. Loads a tokenizer checkpoint.
2. Pulls a small set of TokenBench videos from the local cache.
3. Runs sparse, dense-varlen, and dense-compiled-batched paths on the exact same
   preprocessed input video tensor.
4. Reports fidelity metrics and end-to-end timing.

The dense-varlen path is expected to match the sparse path exactly and acts as
the orchestration correctness check. The compiled dense-batched path is the
speed-oriented path.
"""

from __future__ import annotations  # noqa: I001

import argparse
import json
import os
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import torch

from cosmos_framework.data.tokenizer.visual.dataset_provider import SparseDatasetConfig
from cosmos_framework.data.tokenizer.visual.tokenbench import (
    DEFAULT_CACHE_DIR,
    _is_local_tokenbench_cache_complete,
    _list_cached_videos,
    download_tokenbench_dataset,
    tokenbench_video_process_fn,
)
from cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics import calculate_psnr
from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
    get_tokenbench_lpips_model,
    summarize_tokenbench_batch_metrics,
)
from cosmos_framework.inference.optimization.tokenizer.dense_runtime import DenseAutoencoderRuntime
from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
    DiagonalGaussianDistribution,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import sparse_to_batched_tensor
from cosmos_framework.tools.tokenizer.visual.benchmark_decode_sparse import (
    TimingSummary,
    build_attention_backend_metadata,
    build_attention_environment_metadata,
    load_benchmark_network,
    parse_torch_dtype,
    sparse_tensor_to_dense_grid,
    summarize_timings,
)


def default_temporal_window_for_dataset(dataset_name: str) -> int:
    """Return the recommended TokenBench temporal window for a dataset name."""
    if "fps-16-240p" in dataset_name:
        return 160
    if "fps-16-480p" in dataset_name:
        return 160
    if "fps-16-720p" in dataset_name:
        return 48
    return 48


def ensure_local_tokenbench_cache(
    dataset_name: str,
    cache_dir: str | None,
    credentials: str | None,
) -> list[str]:
    """Ensure the requested TokenBench dataset exists in the local cache."""
    local_dir = cache_dir or os.path.join(DEFAULT_CACHE_DIR, dataset_name)
    existing_videos = _list_cached_videos(local_dir)

    if not _is_local_tokenbench_cache_complete(local_dir, dataset_name):
        download_tokenbench_dataset(
            dataset_name=dataset_name,
            local_dir=local_dir,
            credentials=credentials,
            num_workers=16,
        )
        existing_videos = _list_cached_videos(local_dir)

    if not _is_local_tokenbench_cache_complete(local_dir, dataset_name):
        raise RuntimeError(
            f"TokenBench cache at {local_dir} is incomplete for dataset {dataset_name}; "
            "refusing to compare against a partial local cache."
        )
    return existing_videos


def select_video_paths(
    video_paths: list[str],
    video_names: list[str] | None,
    limit: int | None,
) -> list[str]:
    """Select explicit video names or the first `limit` videos from a sorted list."""
    if video_names:
        lookup = {Path(path).name: path for path in video_paths}
        missing = [name for name in video_names if name not in lookup]
        if missing:
            raise ValueError(f"Requested videos are not present in the local cache: {missing}")
        return [lookup[name] for name in video_names]

    selected = list(video_paths)
    if limit is not None:
        selected = selected[:limit]
    return selected


def build_sparse_input_from_video(
    video_path: str,
    process_fn: Any,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[SparseTensor, torch.Tensor]:
    """Load one cached TokenBench video and preprocess it into a SparseTensor."""
    with open(video_path, "rb") as f:
        processed = process_fn({"mp4": f.read()})

    coords = canonicalize_tokenbench_coords(processed["coords"])  # [N,5]
    video_shape = torch.as_tensor(processed["video_shape"], dtype=torch.int64).reshape(3)  # [3]

    sparse_input = SparseTensor(
        feats=processed["feats"].to(device=device, dtype=dtype),  # [N,C]
        coords=coords.to(device=device).int(),  # [N,5]
    )
    return sparse_input, video_shape


def canonicalize_tokenbench_coords(coords: torch.Tensor) -> torch.Tensor:
    """Convert single-sample TokenBench coords into batch-first SparseTensor coords."""
    if coords.ndim != 2:
        raise ValueError(f"Expected 2D coords from TokenBench preprocessing, got shape {tuple(coords.shape)}")
    if coords.shape[1] == 4:
        batch_column = torch.zeros((coords.shape[0], 1), dtype=coords.dtype, device=coords.device)
        return torch.cat([batch_column, coords], dim=1)
    if coords.shape[1] == 5:
        return coords
    raise ValueError(f"Expected 4D or 5D sparse coords, got shape {tuple(coords.shape)}")


def sparse_input_to_dense_video(sparse_input: SparseTensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    """Convert a preprocessed sparse input into dense `[B, T, H, W, C]` video."""
    dense_batched = sparse_to_batched_tensor(
        sparse_input,
        patch_size=patch_size,
        task_type="video_rec",
        channels=3,
    )
    if dense_batched is None:
        raise ValueError("Expected TokenBench preprocessing to yield a uniform sparse video tensor.")
    return dense_batched.permute(0, 1, 3, 4, 2).contiguous()


def restore_dense_video_shape(video: torch.Tensor, original_shape: torch.Tensor) -> torch.Tensor:
    """Slice one padded dense video back to its original ``[B,T,H,W,C]`` shape."""
    if video.ndim == 4:
        video = video.unsqueeze(0)  # [B,T,H,W,C]
    if video.ndim != 5:
        raise ValueError(f"Expected dense video with 4 or 5 dims, got shape {tuple(video.shape)}")

    shape = torch.as_tensor(original_shape, dtype=torch.int64, device=video.device).reshape(3)  # [3]
    original_frames = int(shape[0].item())
    original_height = int(shape[1].item())
    original_width = int(shape[2].item())
    return video[:, :original_frames, :original_height, :original_width, :].contiguous()  # [B,T0,H0,W0,C]


def dense_video_batch_to_tokenbench_list(video: torch.Tensor) -> list[torch.Tensor]:
    """Convert dense `[B,T,H,W,C]` or `[T,H,W,C]` videos into TokenBench `[T,C,H,W]` clips."""
    if video.ndim == 4:
        video = video.unsqueeze(0)  # [B,T,H,W,C]
    if video.ndim != 5:
        raise ValueError(f"Expected dense video with 4 or 5 dims, got shape {tuple(video.shape)}")
    return [sample.permute(0, 3, 1, 2).contiguous() for sample in video]  # [[T,C,H,W], ...]


def tokenbench_payload_to_scalars(payload: dict[str, dict[str, float | int]]) -> dict[str, float]:
    """Convert TokenBench `{sum,count}` payloads into scalar means."""
    scalars: dict[str, float] = {}
    for metric_name, metric_payload in payload.items():
        metric_count = max(int(metric_payload["count"]), 1)
        scalars[metric_name] = float(metric_payload["sum"]) / float(metric_count)
    return scalars


def compare_tensors(a: torch.Tensor, b: torch.Tensor) -> dict[str, object]:
    """Return a small numeric summary for two tensors."""
    a32 = a.detach().to(torch.float32)
    b32 = b.detach().to(torch.float32)
    diff = (a32 - b32).abs()
    mse = torch.mean((a32 - b32) ** 2)
    return {
        "shape": list(a.shape),
        "exact_equal": bool(torch.equal(a, b)),
        "allclose_atol_1e-5_rtol_1e-5": bool(torch.allclose(a32, b32, atol=1e-5, rtol=1e-5)),
        "allclose_atol_1e-4_rtol_1e-4": bool(torch.allclose(a32, b32, atol=1e-4, rtol=1e-4)),
        "allclose_atol_1e-3_rtol_1e-3": bool(torch.allclose(a32, b32, atol=1e-3, rtol=1e-3)),
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "rmse": float(torch.sqrt(mse).item()),
    }


def to_btchw01(video: torch.Tensor) -> torch.Tensor:
    """Convert channels-last `[-1, 1]` video into channels-first `[0, 1]`."""
    return ((video.detach().to(torch.float32) + 1.0) / 2.0).clamp(0.0, 1.0).permute(0, 1, 4, 2, 3).contiguous()


def benchmark_cuda_callable(
    *,
    device: torch.device,
    warmup_runs: int,
    runs: int,
    fn: Any,
) -> TimingSummary:
    """Benchmark one CUDA callable using event timings."""
    for _ in range(warmup_runs):
        output = fn()
        del output
    torch.cuda.synchronize(device)

    event_times_ms: list[float] = []
    for _ in range(runs):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize(device)
        start_event.record()
        output = fn()
        end_event.record()
        torch.cuda.synchronize(device)

        del output
        event_times_ms.append(float(start_event.elapsed_time(end_event)))

    return summarize_timings(event_times_ms, warmup_runs)


def aggregate_values(values: list[float]) -> dict[str, float]:
    """Aggregate a list of floats into mean/std/min/max."""
    if not values:
        raise ValueError("Expected at least one value to aggregate.")
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def aggregate_video_results(video_results: list[dict[str, object]]) -> dict[str, object]:
    """Compute a compact aggregate summary across compared videos."""
    sparse_psnr = [float(item["quality"]["reconstruction_psnr_sparse"]) for item in video_results]
    compiled_psnr = [float(item["quality"]["reconstruction_psnr_compiled"]) for item in video_results]
    psnr_delta = [float(item["quality"]["reconstruction_psnr_delta_compiled_minus_sparse"]) for item in video_results]
    same_latent_psnr = [float(item["quality"]["decode_same_latent_psnr_sparse_vs_compiled"]) for item in video_results]
    end_to_end_match_psnr = [float(item["quality"]["end_to_end_psnr_sparse_vs_compiled"]) for item in video_results]
    sparse_e2e_ms = [float(item["timing_ms"]["sparse_e2e"]["mean_ms"]) for item in video_results]
    dense_varlen_e2e_ms = [float(item["timing_ms"]["dense_varlen_e2e"]["mean_ms"]) for item in video_results]
    dense_compiled_e2e_ms = [float(item["timing_ms"]["dense_compiled_e2e"]["mean_ms"]) for item in video_results]
    dense_varlen_speedup = [float(item["timing_ms"]["speedup_dense_varlen_vs_sparse"]) for item in video_results]
    dense_compiled_speedup = [float(item["timing_ms"]["speedup_dense_compiled_vs_sparse"]) for item in video_results]

    aggregate: dict[str, object] = {
        "num_videos": len(video_results),
        "reconstruction_psnr_sparse": aggregate_values(sparse_psnr),
        "reconstruction_psnr_compiled": aggregate_values(compiled_psnr),
        "reconstruction_psnr_delta_compiled_minus_sparse": aggregate_values(psnr_delta),
        "decode_same_latent_psnr_sparse_vs_compiled": aggregate_values(same_latent_psnr),
        "end_to_end_psnr_sparse_vs_compiled": aggregate_values(end_to_end_match_psnr),
        "sparse_e2e_ms": aggregate_values(sparse_e2e_ms),
        "dense_varlen_e2e_ms": aggregate_values(dense_varlen_e2e_ms),
        "dense_compiled_e2e_ms": aggregate_values(dense_compiled_e2e_ms),
        "dense_varlen_speedup_vs_sparse": aggregate_values(dense_varlen_speedup),
        "dense_compiled_speedup_vs_sparse": aggregate_values(dense_compiled_speedup),
        "all_videos_varlen_encode_exact": all(
            bool(item["encode"]["sparse_vs_dense_varlen"]["exact_equal"]) for item in video_results
        ),
        "all_videos_varlen_decode_exact": all(
            bool(item["decode_same_latent"]["sparse_vs_dense_varlen"]["exact_equal"]) for item in video_results
        ),
        "all_videos_varlen_end_to_end_exact": all(
            bool(item["end_to_end"]["sparse_vs_dense_varlen"]["exact_equal"]) for item in video_results
        ),
    }
    if video_results and "tokenbench_metrics" in video_results[0]:
        for metric_name in ("psnr", "ssim", "lpips"):
            sparse_metric_values = [float(item["tokenbench_metrics"]["sparse"][metric_name]) for item in video_results]
            varlen_metric_values = [float(item["tokenbench_metrics"]["varlen"][metric_name]) for item in video_results]
            compiled_metric_values = [
                float(item["tokenbench_metrics"]["compiled"][metric_name]) for item in video_results
            ]
            aggregate[f"tokenbench_{metric_name}_sparse"] = aggregate_values(sparse_metric_values)
            aggregate[f"tokenbench_{metric_name}_varlen"] = aggregate_values(varlen_metric_values)
            aggregate[f"tokenbench_{metric_name}_compiled"] = aggregate_values(compiled_metric_values)

        compiled_psnr_delta = [
            float(item["tokenbench_metrics"]["compiled"]["psnr"] - item["tokenbench_metrics"]["sparse"]["psnr"])
            for item in video_results
        ]
        compiled_ssim_delta = [
            float(item["tokenbench_metrics"]["compiled"]["ssim"] - item["tokenbench_metrics"]["sparse"]["ssim"])
            for item in video_results
        ]
        compiled_lpips_delta = [
            float(item["tokenbench_metrics"]["compiled"]["lpips"] - item["tokenbench_metrics"]["sparse"]["lpips"])
            for item in video_results
        ]
        aggregate["tokenbench_psnr_delta_compiled_minus_sparse"] = aggregate_values(compiled_psnr_delta)
        aggregate["tokenbench_ssim_delta_compiled_minus_sparse"] = aggregate_values(compiled_ssim_delta)
        aggregate["tokenbench_lpips_delta_compiled_minus_sparse"] = aggregate_values(compiled_lpips_delta)

    return aggregate


def render_markdown_report(summary: dict[str, object]) -> str:
    """Render a concise markdown report for one fidelity run."""
    aggregate = summary["aggregate"]
    video_results = summary["videos"]

    lines = [
        "# Dense Runtime TokenBench Check",
        "",
        "## Setup",
        f"- Config: `{summary['config_path']}`",
        f"- Checkpoint: `{summary['checkpoint_path']}`",
        f"- Dataset: `{summary['dataset_name']}`",
        f"- Temporal window: `{summary['temporal_window']}` frames",
        f"- Precision: `{summary['precision']}`",
        (
            "- Temporal overrides: "
            f"encoder_batch_frames={summary['temporal_overrides']['encoder_batch_frames']}, "
            f"decoder_window_frames={summary['temporal_overrides']['decoder_window_frames']}, "
            f"decoder_stride_frames={summary['temporal_overrides']['decoder_stride_frames']}, "
            f"decoder_cache_frames={summary['temporal_overrides']['decoder_cache_frames']}"
        ),
        (
            "- Inferred i4 attention backends: "
            f"encoder(varlen={summary['attention_runtime']['encoder']['inferred_varlen_backend']}, "
            f"batched={summary['attention_runtime']['encoder']['inferred_dense_backend']}), "
            f"decoder(varlen={summary['attention_runtime']['decoder']['inferred_varlen_backend']}, "
            f"batched={summary['attention_runtime']['decoder']['inferred_dense_backend']})"
        ),
        f"- Compared videos: `{aggregate['num_videos']}`",
        "",
        "## Aggregate",
        f"- Varlen exact match across all videos: encode={aggregate['all_videos_varlen_encode_exact']}, "
        f"decode={aggregate['all_videos_varlen_decode_exact']}, "
        f"end_to_end={aggregate['all_videos_varlen_end_to_end_exact']}",
        f"- Sparse reconstruction PSNR: mean={aggregate['reconstruction_psnr_sparse']['mean']:.6f} dB, "
        f"std={aggregate['reconstruction_psnr_sparse']['std']:.6f}",
        f"- Compiled reconstruction PSNR: mean={aggregate['reconstruction_psnr_compiled']['mean']:.6f} dB, "
        f"std={aggregate['reconstruction_psnr_compiled']['std']:.6f}",
        f"- Compiled minus sparse PSNR delta: mean={aggregate['reconstruction_psnr_delta_compiled_minus_sparse']['mean']:.6f} dB, "
        f"std={aggregate['reconstruction_psnr_delta_compiled_minus_sparse']['std']:.6f}",
        f"- Sparse vs compiled decode PSNR on the same latent: "
        f"mean={aggregate['decode_same_latent_psnr_sparse_vs_compiled']['mean']:.6f} dB",
        f"- Sparse vs compiled end-to-end output PSNR: "
        f"mean={aggregate['end_to_end_psnr_sparse_vs_compiled']['mean']:.6f} dB",
        f"- Sparse e2e mean runtime: {aggregate['sparse_e2e_ms']['mean']:.3f} ms",
        f"- Dense varlen e2e mean runtime: {aggregate['dense_varlen_e2e_ms']['mean']:.3f} ms "
        f"({aggregate['dense_varlen_speedup_vs_sparse']['mean']:.3f}x)",
        f"- Dense compiled e2e mean runtime: {aggregate['dense_compiled_e2e_ms']['mean']:.3f} ms "
        f"({aggregate['dense_compiled_speedup_vs_sparse']['mean']:.3f}x)",
    ]

    if "tokenbench_psnr_sparse" in aggregate:
        lines.extend(
            [
                "",
                "## Restored-Shape TokenBench Metrics",
                f"- Sparse TokenBench PSNR / SSIM / LPIPS: "
                f"{aggregate['tokenbench_psnr_sparse']['mean']:.6f} dB / "
                f"{aggregate['tokenbench_ssim_sparse']['mean']:.6f} / "
                f"{aggregate['tokenbench_lpips_sparse']['mean']:.6f}",
                f"- Varlen TokenBench PSNR / SSIM / LPIPS: "
                f"{aggregate['tokenbench_psnr_varlen']['mean']:.6f} dB / "
                f"{aggregate['tokenbench_ssim_varlen']['mean']:.6f} / "
                f"{aggregate['tokenbench_lpips_varlen']['mean']:.6f}",
                f"- Compiled TokenBench PSNR / SSIM / LPIPS: "
                f"{aggregate['tokenbench_psnr_compiled']['mean']:.6f} dB / "
                f"{aggregate['tokenbench_ssim_compiled']['mean']:.6f} / "
                f"{aggregate['tokenbench_lpips_compiled']['mean']:.6f}",
                f"- Compiled minus sparse TokenBench deltas: "
                f"PSNR={aggregate['tokenbench_psnr_delta_compiled_minus_sparse']['mean']:.6f} dB, "
                f"SSIM={aggregate['tokenbench_ssim_delta_compiled_minus_sparse']['mean']:.6f}, "
                f"LPIPS={aggregate['tokenbench_lpips_delta_compiled_minus_sparse']['mean']:.6f}",
            ]
        )

    lines.extend(
        [
            "",
            "## Per Video",
            "| Video | Sparse PSNR | Compiled PSNR | Delta | Same-Latent PSNR | End-to-End PSNR | Sparse ms | Compiled ms | Speedup |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for item in video_results:
        quality = item["quality"]
        timing_ms = item["timing_ms"]
        lines.append(
            "| "
            f"{item['video_name']} | "
            f"{quality['reconstruction_psnr_sparse']:.6f} | "
            f"{quality['reconstruction_psnr_compiled']:.6f} | "
            f"{quality['reconstruction_psnr_delta_compiled_minus_sparse']:.6f} | "
            f"{quality['decode_same_latent_psnr_sparse_vs_compiled']:.6f} | "
            f"{quality['end_to_end_psnr_sparse_vs_compiled']:.6f} | "
            f"{timing_ms['sparse_e2e']['mean_ms']:.3f} | "
            f"{timing_ms['dense_compiled_e2e']['mean_ms']:.3f} | "
            f"{timing_ms['speedup_dense_compiled_vs_sparse']:.3f}x |"
        )

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description="Compare sparse and dense tokenizer runtimes on TokenBench videos")
    parser.add_argument("--config", required=True, help="Tokenizer experiment config path")
    parser.add_argument("--checkpoint", required=True, help="Tokenizer checkpoint path")
    parser.add_argument("--dataset-name", default="tokenbench-v1-fps-16-480p", help="TokenBench dataset variant")
    parser.add_argument("--temporal-window", type=int, default=None, help="Override the default TokenBench clip length")
    parser.add_argument("--limit", type=int, default=5, help="Maximum number of videos to compare")
    parser.add_argument(
        "--video-name",
        action="append",
        default=None,
        help="Optional explicit cached video filename to compare (repeatable)",
    )
    parser.add_argument("--precision", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", default=None, help="Local TokenBench cache dir")
    parser.add_argument("--credentials", default=None, help="Optional S3/GCS credential JSON path")
    parser.add_argument(
        "--checkpoint-cache-dir",
        default=None,
        help="Optional local cache directory for remote checkpoint downloads",
    )
    parser.add_argument(
        "--checkpoint-credential",
        default=None,
        help="Optional credential JSON path for remote checkpoint downloads",
    )
    parser.add_argument("--warmup-runs", type=int, default=1, help="Warmup iterations per timed path")
    parser.add_argument("--runs", type=int, default=3, help="Timed iterations per path")
    parser.add_argument(
        "--encoder-batch-frames",
        type=int,
        default=None,
        help="Override tokenizer encode chunk size in raw frames",
    )
    parser.add_argument(
        "--decoder-window-frames",
        type=int,
        default=None,
        help="Override tokenizer decode window size in raw frames",
    )
    parser.add_argument(
        "--decoder-stride-frames",
        type=int,
        default=None,
        help="Override tokenizer decode stride in raw frames",
    )
    parser.add_argument(
        "--decoder-cache-frames",
        type=int,
        default=None,
        help="Override tokenizer decode KV cache size in raw frames",
    )
    parser.add_argument("--compile-fullgraph", action="store_true", help="Request fullgraph torch.compile")
    parser.add_argument("--output-json", type=Path, required=True, help="Where to write the JSON summary")
    parser.add_argument("--output-markdown", type=Path, default=None, help="Optional markdown summary output path")
    return parser


def main() -> None:
    """Run the real-video sparse-vs-dense comparison."""
    parser = build_parser()
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This comparison currently requires a CUDA device.")
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is required for the compiled dense runtime comparison.")

    dtype = parse_torch_dtype(args.precision)
    temporal_window = args.temporal_window or default_temporal_window_for_dataset(args.dataset_name)

    network, temporal_overrides = load_benchmark_network(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        precision=args.precision,
        device=device,
        checkpoint_cache_dir=args.checkpoint_cache_dir,
        checkpoint_credential=args.checkpoint_credential,
        encoder_batch_frames=args.encoder_batch_frames,
        decoder_window_frames=args.decoder_window_frames,
        decoder_stride_frames=args.decoder_stride_frames,
        decoder_cache_frames=args.decoder_cache_frames,
    )
    encoder_chunk_size = int(network.num_sample_frames_batch_size)
    runtime_varlen = DenseAutoencoderRuntime.from_autoencoder(
        network,
        backend="varlen",
        chunk_size=encoder_chunk_size,
        video_temporal_mode="native",
    ).eval()
    runtime_batched = DenseAutoencoderRuntime.from_autoencoder(
        network,
        backend="batched",
        chunk_size=encoder_chunk_size,
        video_temporal_mode="native",
    ).eval()
    compiled_encode = torch.compile(runtime_batched.encode_moments, fullgraph=args.compile_fullgraph)
    compiled_decode = torch.compile(runtime_batched.decode, fullgraph=args.compile_fullgraph)
    get_tokenbench_lpips_model(device)

    dataset_config = SparseDatasetConfig(
        patch_size=tuple(network.patch_size),
        size_factor=16,
    )
    process_fn = tokenbench_video_process_fn(
        patch_size=dataset_config.patch_size,
        size_factor=dataset_config.size_factor,
        temporal_window=temporal_window,
    )

    cached_videos = ensure_local_tokenbench_cache(
        dataset_name=args.dataset_name,
        cache_dir=args.cache_dir,
        credentials=args.credentials,
    )
    selected_videos = select_video_paths(cached_videos, args.video_name, args.limit)
    if not selected_videos:
        raise ValueError("No TokenBench videos selected for comparison.")

    video_results: list[dict[str, object]] = []
    attention_runtime: dict[str, Any] | None = None
    for video_path in selected_videos:
        sparse_input, video_shape = build_sparse_input_from_video(video_path, process_fn, device=device, dtype=dtype)
        dense_video = sparse_input_to_dense_video(sparse_input, tuple(network.patch_size))  # [B,T_pad,H_pad,W_pad,C]
        dense_video_restored = restore_dense_video_shape(dense_video, video_shape)  # [B,T0,H0,W0,C]

        with torch.inference_mode():
            sparse_moments, _, _ = network.encode(sparse_input, normalize=False, compute_image_feat=False)
            sparse_moments_dense = sparse_tensor_to_dense_grid(sparse_moments)  # [B,Tp,Hp,Wp,C]
            varlen_moments = runtime_varlen.encode_moments(dense_video)  # [B,Tp,Hp,Wp,C]
            compiled_moments = compiled_encode(dense_video)  # [B,Tp,Hp,Wp,C]

            sparse_mode = sparse_moments.replace(DiagonalGaussianDistribution(sparse_moments).mode())
            sparse_mode_dense = sparse_tensor_to_dense_grid(sparse_mode)  # [B,Tp,Hp,Wp,C]

            if attention_runtime is None:
                encoder_seq_len = (
                    int(dense_video.shape[1] // network.patch_size[0])
                    * int(dense_video.shape[2] // network.patch_size[1])
                    * int(dense_video.shape[3] // network.patch_size[2])
                )
                decoder_seq_len = int(
                    sparse_mode_dense.shape[1] * sparse_mode_dense.shape[2] * sparse_mode_dense.shape[3]
                )
                attention_runtime = {
                    "environment": build_attention_environment_metadata(),
                    "encoder": build_attention_backend_metadata(
                        attention=network.encoder.blocks[0].attn,
                        batch_size=int(dense_video.shape[0]),
                        seq_len=encoder_seq_len,
                        dtype=next(network.encoder.blocks.parameters()).dtype,
                        device=device,
                    ),
                    "decoder": build_attention_backend_metadata(
                        attention=network.decoder.blocks[0].attn,
                        batch_size=int(sparse_mode_dense.shape[0]),
                        seq_len=decoder_seq_len,
                        dtype=next(network.decoder.blocks.parameters()).dtype,
                        device=device,
                    ),
                }

            sparse_decode_same_latent = network.decode(
                sparse_mode,
                return_batched_tensor=True,
                training=False,
                discrete_decoder=False,
            ).sample  # [B,T_pad,H_pad,W_pad,C]
            varlen_decode_same_latent = runtime_varlen.decode(
                sparse_mode_dense,
                is_image=False,
            )  # [B,T_pad,H_pad,W_pad,C]
            compiled_decode_same_latent = compiled_decode(
                sparse_mode_dense,
                is_image=False,
            )  # [B,T_pad,H_pad,W_pad,C]

            sparse_end_to_end = sparse_decode_same_latent  # [B,T_pad,H_pad,W_pad,C]
            varlen_end_to_end = runtime_varlen.decode(
                varlen_moments[..., : network.latent_channels],
                is_image=False,
            )  # [B,T_pad,H_pad,W_pad,C]
            compiled_end_to_end = compiled_decode(
                compiled_moments[..., : network.latent_channels],
                is_image=False,
            )  # [B,T_pad,H_pad,W_pad,C]

            sparse_end_to_end_restored = restore_dense_video_shape(sparse_end_to_end, video_shape)  # [B,T0,H0,W0,C]
            varlen_end_to_end_restored = restore_dense_video_shape(varlen_end_to_end, video_shape)  # [B,T0,H0,W0,C]
            compiled_end_to_end_restored = restore_dense_video_shape(compiled_end_to_end, video_shape)  # [B,T0,H0,W0,C]

            original_btchw01 = to_btchw01(dense_video)  # [B,T_pad,C,H_pad,W_pad]
            sparse_btchw01 = to_btchw01(sparse_end_to_end)  # [B,T_pad,C,H_pad,W_pad]
            compiled_btchw01 = to_btchw01(compiled_end_to_end)  # [B,T_pad,C,H_pad,W_pad]
            compiled_same_latent_btchw01 = to_btchw01(compiled_decode_same_latent)  # [B,T_pad,C,H_pad,W_pad]

            sparse_reconstruction_psnr = float(calculate_psnr(original_btchw01, sparse_btchw01).item())
            compiled_reconstruction_psnr = float(calculate_psnr(original_btchw01, compiled_btchw01).item())
            decode_same_latent_match_psnr = float(calculate_psnr(sparse_btchw01, compiled_same_latent_btchw01).item())
            end_to_end_match_psnr = float(calculate_psnr(sparse_btchw01, compiled_btchw01).item())

            original_tokenbench_videos = dense_video_batch_to_tokenbench_list(dense_video_restored)
            sparse_tokenbench_metrics = tokenbench_payload_to_scalars(
                summarize_tokenbench_batch_metrics(
                    original_videos=original_tokenbench_videos,
                    reconstructed_videos=dense_video_batch_to_tokenbench_list(sparse_end_to_end_restored),
                    device=device,
                )
            )
            varlen_tokenbench_metrics = tokenbench_payload_to_scalars(
                summarize_tokenbench_batch_metrics(
                    original_videos=original_tokenbench_videos,
                    reconstructed_videos=dense_video_batch_to_tokenbench_list(varlen_end_to_end_restored),
                    device=device,
                )
            )
            compiled_tokenbench_metrics = tokenbench_payload_to_scalars(
                summarize_tokenbench_batch_metrics(
                    original_videos=original_tokenbench_videos,
                    reconstructed_videos=dense_video_batch_to_tokenbench_list(compiled_end_to_end_restored),
                    device=device,
                )
            )

        def sparse_end_to_end_once(sparse_input: SparseTensor = sparse_input) -> torch.Tensor:
            with torch.inference_mode():
                latent, _, _ = network.encode(sparse_input, normalize=False, compute_image_feat=False)  # [N,C]
                latent_mode = latent.replace(DiagonalGaussianDistribution(latent).mode())  # [N,C]
                return network.decode(
                    latent_mode,
                    return_batched_tensor=True,
                    training=False,
                    discrete_decoder=False,
                ).sample  # [B,T,H,W,C]

        def dense_varlen_end_to_end_once(dense_video: torch.Tensor = dense_video) -> torch.Tensor:  # [B,T,H,W,C]
            with torch.inference_mode():
                moments = runtime_varlen.encode_moments(dense_video)  # [B,Tp,Hp,Wp,C]
                return runtime_varlen.decode(
                    moments[..., : network.latent_channels],
                    is_image=False,
                )  # [B,T,H,W,C]

        def dense_compiled_end_to_end_once(dense_video: torch.Tensor = dense_video) -> torch.Tensor:  # [B,T,H,W,C]
            with torch.inference_mode():
                moments = compiled_encode(dense_video)  # [B,Tp,Hp,Wp,C]
                return compiled_decode(
                    moments[..., : network.latent_channels],
                    is_image=False,
                )  # [B,T,H,W,C]

        sparse_timing = benchmark_cuda_callable(
            device=device,
            warmup_runs=args.warmup_runs,
            runs=args.runs,
            fn=sparse_end_to_end_once,
        )
        dense_varlen_timing = benchmark_cuda_callable(
            device=device,
            warmup_runs=args.warmup_runs,
            runs=args.runs,
            fn=dense_varlen_end_to_end_once,
        )
        dense_compiled_timing = benchmark_cuda_callable(
            device=device,
            warmup_runs=args.warmup_runs,
            runs=args.runs,
            fn=dense_compiled_end_to_end_once,
        )

        video_results.append(
            {
                "video_name": Path(video_path).name,
                "original_video_shape": [int(value) for value in video_shape.tolist()],
                "dense_video_shape": list(dense_video.shape),
                "restored_dense_video_shape": list(dense_video_restored.shape),
                "input_token_count": int(sparse_input.feats.shape[0]),
                "encode": {
                    "sparse_vs_dense_varlen": compare_tensors(sparse_moments_dense, varlen_moments),
                    "sparse_vs_dense_compiled": compare_tensors(sparse_moments_dense, compiled_moments),
                },
                "decode_same_latent": {
                    "sparse_vs_dense_varlen": compare_tensors(sparse_decode_same_latent, varlen_decode_same_latent),
                    "sparse_vs_dense_compiled": compare_tensors(sparse_decode_same_latent, compiled_decode_same_latent),
                },
                "end_to_end": {
                    "sparse_vs_dense_varlen": compare_tensors(sparse_end_to_end, varlen_end_to_end),
                    "sparse_vs_dense_compiled": compare_tensors(sparse_end_to_end, compiled_end_to_end),
                },
                "quality": {
                    "reconstruction_psnr_sparse": sparse_reconstruction_psnr,
                    "reconstruction_psnr_compiled": compiled_reconstruction_psnr,
                    "reconstruction_psnr_delta_compiled_minus_sparse": (
                        compiled_reconstruction_psnr - sparse_reconstruction_psnr
                    ),
                    "decode_same_latent_psnr_sparse_vs_compiled": decode_same_latent_match_psnr,
                    "end_to_end_psnr_sparse_vs_compiled": end_to_end_match_psnr,
                },
                "tokenbench_metrics": {
                    "sparse": sparse_tokenbench_metrics,
                    "varlen": varlen_tokenbench_metrics,
                    "compiled": compiled_tokenbench_metrics,
                },
                "timing_ms": {
                    "sparse_e2e": sparse_timing.to_json_dict(),
                    "dense_varlen_e2e": dense_varlen_timing.to_json_dict(),
                    "dense_compiled_e2e": dense_compiled_timing.to_json_dict(),
                    "speedup_dense_varlen_vs_sparse": sparse_timing.mean_ms / dense_varlen_timing.mean_ms,
                    "speedup_dense_compiled_vs_sparse": sparse_timing.mean_ms / dense_compiled_timing.mean_ms,
                },
            }
        )

    summary = {
        "config_path": args.config,
        "checkpoint_path": args.checkpoint,
        "dataset_name": args.dataset_name,
        "temporal_window": temporal_window,
        "precision": args.precision,
        "temporal_overrides": temporal_overrides,
        "attention_runtime": attention_runtime or {},
        "selected_videos": [Path(path).name for path in selected_videos],
        "videos": video_results,
        "aggregate": aggregate_video_results(video_results),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(render_markdown_report(summary))


if __name__ == "__main__":
    main()
