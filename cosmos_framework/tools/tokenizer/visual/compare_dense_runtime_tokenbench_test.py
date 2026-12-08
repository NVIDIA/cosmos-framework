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

"""Tests for the real-video dense runtime TokenBench comparison script."""

from __future__ import annotations  # noqa: I001

import pytest
import torch

from cosmos_framework.tools.tokenizer.visual.compare_dense_runtime_tokenbench import (
    aggregate_values,
    aggregate_video_results,
    build_parser,
    canonicalize_tokenbench_coords,
    compare_tensors,
    default_temporal_window_for_dataset,
    dense_video_batch_to_tokenbench_list,
    render_markdown_report,
    restore_dense_video_shape,
    select_video_paths,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_default_temporal_window_for_dataset_uses_bounded_diagnostic_windows() -> None:
    """The comparison utility should retain its explicit bounded diagnostic windows."""
    assert default_temporal_window_for_dataset("tokenbench-v1-fps-16-240p") == 160
    assert default_temporal_window_for_dataset("tokenbench-v1-fps-16-480p") == 160
    assert default_temporal_window_for_dataset("tokenbench-v1-fps-16-720p") == 48
    assert default_temporal_window_for_dataset("tokenbench-v1-fps-30-1080p") == 48


def test_select_video_paths_supports_explicit_names_and_limit() -> None:
    """Video selection should preserve order for both name lists and limit-based picks."""
    video_paths = ["/tmp/a.mp4", "/tmp/b.mp4", "/tmp/c.mp4"]

    assert select_video_paths(video_paths, None, 2) == ["/tmp/a.mp4", "/tmp/b.mp4"]
    assert select_video_paths(video_paths, ["c.mp4", "a.mp4"], None) == ["/tmp/c.mp4", "/tmp/a.mp4"]


def test_canonicalize_tokenbench_coords_adds_batch_column_for_single_sample() -> None:
    """Single-sample TokenBench coords should gain a leading batch column."""
    coords = torch.tensor([[0, 1, 2, 0], [3, 4, 5, 0]], dtype=torch.int32)

    canonical = canonicalize_tokenbench_coords(coords)

    assert canonical.shape == (2, 5)
    assert torch.equal(canonical[:, 0], torch.zeros(2, dtype=torch.int32))
    assert torch.equal(canonical[:, 1:], coords)


def test_restore_dense_video_shape_unpads_channels_last_video() -> None:
    """Dense-video restoration should slice padded `[B,T,H,W,C]` tensors back to the source shape."""
    padded_video = torch.arange(1 * 4 * 16 * 16 * 3, dtype=torch.float32).reshape(1, 4, 16, 16, 3)

    restored = restore_dense_video_shape(padded_video, torch.tensor([2, 8, 12], dtype=torch.int64))

    assert tuple(restored.shape) == (1, 2, 8, 12, 3)
    assert torch.equal(restored, padded_video[:, :2, :8, :12, :])


def test_dense_video_batch_to_tokenbench_list_converts_layout() -> None:
    """Dense-video batches should convert to TokenBench `[T,C,H,W]` clips."""
    dense_video = torch.arange(1 * 2 * 4 * 5 * 3, dtype=torch.float32).reshape(1, 2, 4, 5, 3)

    tokenbench_videos = dense_video_batch_to_tokenbench_list(dense_video)

    assert len(tokenbench_videos) == 1
    assert tuple(tokenbench_videos[0].shape) == (2, 3, 4, 5)
    assert torch.equal(tokenbench_videos[0], dense_video[0].permute(0, 3, 1, 2))


def test_compare_tensors_reports_exact_match() -> None:
    """Exact tensor matches should report zero error and exact equality."""
    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)

    summary = compare_tensors(tensor, tensor.clone())

    assert summary["exact_equal"] is True
    assert summary["max_abs"] == 0.0
    assert summary["rmse"] == 0.0


def test_compare_tensors_reports_nonzero_error() -> None:
    """Different tensors should produce non-zero error summaries."""
    a = torch.zeros(2, 2, dtype=torch.float32)
    b = torch.ones(2, 2, dtype=torch.float32)

    summary = compare_tensors(a, b)

    assert summary["exact_equal"] is False
    assert summary["max_abs"] == 1.0
    assert summary["rmse"] == 1.0


def test_aggregate_values_reports_mean_and_std() -> None:
    """Aggregated scalar values should retain stable summary statistics."""
    summary = aggregate_values([1.0, 3.0, 5.0])

    assert summary["mean"] == pytest.approx(3.0)
    assert summary["min"] == pytest.approx(1.0)
    assert summary["max"] == pytest.approx(5.0)
    assert summary["std"] > 0.0


def test_aggregate_video_results_preserves_exact_varlen_flags() -> None:
    """Aggregate summaries should surface the exact-match varlen status."""
    video_result = {
        "quality": {
            "reconstruction_psnr_sparse": 9.5,
            "reconstruction_psnr_compiled": 9.502,
            "reconstruction_psnr_delta_compiled_minus_sparse": 0.002,
            "decode_same_latent_psnr_sparse_vs_compiled": 48.0,
            "end_to_end_psnr_sparse_vs_compiled": 41.0,
        },
        "timing_ms": {
            "sparse_e2e": {"mean_ms": 100.0},
            "dense_varlen_e2e": {"mean_ms": 60.0},
            "dense_compiled_e2e": {"mean_ms": 40.0},
            "speedup_dense_varlen_vs_sparse": 100.0 / 60.0,
            "speedup_dense_compiled_vs_sparse": 2.5,
        },
        "encode": {"sparse_vs_dense_varlen": {"exact_equal": True}},
        "decode_same_latent": {"sparse_vs_dense_varlen": {"exact_equal": True}},
        "end_to_end": {"sparse_vs_dense_varlen": {"exact_equal": True}},
    }

    aggregate = aggregate_video_results([video_result, video_result])

    assert aggregate["num_videos"] == 2
    assert aggregate["all_videos_varlen_encode_exact"] is True
    assert aggregate["all_videos_varlen_decode_exact"] is True
    assert aggregate["all_videos_varlen_end_to_end_exact"] is True
    assert aggregate["dense_compiled_speedup_vs_sparse"]["mean"] == pytest.approx(2.5)


def test_aggregate_video_results_includes_tokenbench_metrics_when_present() -> None:
    """Aggregate summaries should include restored-shape TokenBench metrics when available."""
    video_result = {
        "quality": {
            "reconstruction_psnr_sparse": 9.5,
            "reconstruction_psnr_compiled": 9.6,
            "reconstruction_psnr_delta_compiled_minus_sparse": 0.1,
            "decode_same_latent_psnr_sparse_vs_compiled": 48.0,
            "end_to_end_psnr_sparse_vs_compiled": 41.0,
        },
        "timing_ms": {
            "sparse_e2e": {"mean_ms": 100.0},
            "dense_varlen_e2e": {"mean_ms": 60.0},
            "dense_compiled_e2e": {"mean_ms": 40.0},
            "speedup_dense_varlen_vs_sparse": 100.0 / 60.0,
            "speedup_dense_compiled_vs_sparse": 2.5,
        },
        "encode": {"sparse_vs_dense_varlen": {"exact_equal": True}},
        "decode_same_latent": {"sparse_vs_dense_varlen": {"exact_equal": True}},
        "end_to_end": {"sparse_vs_dense_varlen": {"exact_equal": True}},
        "tokenbench_metrics": {
            "sparse": {"psnr": 30.0, "ssim": 0.80, "lpips": 0.20},
            "varlen": {"psnr": 30.0, "ssim": 0.80, "lpips": 0.20},
            "compiled": {"psnr": 31.0, "ssim": 0.81, "lpips": 0.18},
        },
    }

    aggregate = aggregate_video_results([video_result, video_result])

    assert aggregate["tokenbench_psnr_sparse"]["mean"] == pytest.approx(30.0)
    assert aggregate["tokenbench_psnr_compiled"]["mean"] == pytest.approx(31.0)
    assert aggregate["tokenbench_psnr_delta_compiled_minus_sparse"]["mean"] == pytest.approx(1.0)
    assert aggregate["tokenbench_ssim_delta_compiled_minus_sparse"]["mean"] == pytest.approx(0.01)
    assert aggregate["tokenbench_lpips_delta_compiled_minus_sparse"]["mean"] == pytest.approx(-0.02)


def test_render_markdown_report_includes_key_sections() -> None:
    """Markdown output should contain the expected headings and metrics."""
    summary = {
        "config_path": "cfg.py",
        "checkpoint_path": "ckpt.pt",
        "dataset_name": "tokenbench-v1-fps-16-480p",
        "temporal_window": 160,
        "precision": "bfloat16",
        "temporal_overrides": {
            "encoder_batch_frames": 64,
            "decoder_window_frames": 64,
            "decoder_stride_frames": 64,
            "decoder_cache_frames": 0,
        },
        "attention_runtime": {
            "encoder": {
                "inferred_varlen_backend": "flash2",
                "inferred_dense_backend": "flash2",
            },
            "decoder": {
                "inferred_varlen_backend": "flash2",
                "inferred_dense_backend": "flash2",
            },
        },
        "videos": [
            {
                "video_name": "a.mp4",
                "quality": {
                    "reconstruction_psnr_sparse": 9.5,
                    "reconstruction_psnr_compiled": 9.502,
                    "reconstruction_psnr_delta_compiled_minus_sparse": 0.002,
                    "decode_same_latent_psnr_sparse_vs_compiled": 48.0,
                    "end_to_end_psnr_sparse_vs_compiled": 41.0,
                },
                "timing_ms": {
                    "sparse_e2e": {"mean_ms": 100.0},
                    "dense_compiled_e2e": {"mean_ms": 40.0},
                    "speedup_dense_compiled_vs_sparse": 2.5,
                },
            }
        ],
        "aggregate": {
            "num_videos": 1,
            "all_videos_varlen_encode_exact": True,
            "all_videos_varlen_decode_exact": True,
            "all_videos_varlen_end_to_end_exact": True,
            "reconstruction_psnr_sparse": {"mean": 9.5, "std": 0.0},
            "reconstruction_psnr_compiled": {"mean": 9.502, "std": 0.0},
            "reconstruction_psnr_delta_compiled_minus_sparse": {"mean": 0.002, "std": 0.0},
            "decode_same_latent_psnr_sparse_vs_compiled": {"mean": 48.0},
            "end_to_end_psnr_sparse_vs_compiled": {"mean": 41.0},
            "sparse_e2e_ms": {"mean": 100.0},
            "dense_varlen_e2e_ms": {"mean": 60.0},
            "dense_compiled_e2e_ms": {"mean": 40.0},
            "dense_varlen_speedup_vs_sparse": {"mean": 100.0 / 60.0},
            "dense_compiled_speedup_vs_sparse": {"mean": 2.5},
        },
    }

    markdown = render_markdown_report(summary)

    assert "# Dense Runtime TokenBench Check" in markdown
    assert "Temporal overrides" in markdown
    assert "Varlen exact match across all videos" in markdown
    assert "| a.mp4 |" in markdown


def test_render_markdown_report_includes_restored_tokenbench_section() -> None:
    """Markdown should render restored-shape TokenBench metrics when present in the summary."""
    summary = {
        "config_path": "cfg.py",
        "checkpoint_path": "ckpt.pt",
        "dataset_name": "tokenbench-v1-fps-16-480p",
        "temporal_window": 160,
        "precision": "bfloat16",
        "temporal_overrides": {
            "encoder_batch_frames": 64,
            "decoder_window_frames": 64,
            "decoder_stride_frames": 64,
            "decoder_cache_frames": 0,
        },
        "attention_runtime": {
            "encoder": {
                "inferred_varlen_backend": "flash2",
                "inferred_dense_backend": "flash2",
            },
            "decoder": {
                "inferred_varlen_backend": "flash2",
                "inferred_dense_backend": "flash2",
            },
        },
        "videos": [],
        "aggregate": {
            "num_videos": 0,
            "all_videos_varlen_encode_exact": True,
            "all_videos_varlen_decode_exact": True,
            "all_videos_varlen_end_to_end_exact": True,
            "reconstruction_psnr_sparse": {"mean": 9.5, "std": 0.0},
            "reconstruction_psnr_compiled": {"mean": 9.6, "std": 0.0},
            "reconstruction_psnr_delta_compiled_minus_sparse": {"mean": 0.1, "std": 0.0},
            "decode_same_latent_psnr_sparse_vs_compiled": {"mean": 48.0},
            "end_to_end_psnr_sparse_vs_compiled": {"mean": 41.0},
            "sparse_e2e_ms": {"mean": 100.0},
            "dense_varlen_e2e_ms": {"mean": 60.0},
            "dense_compiled_e2e_ms": {"mean": 40.0},
            "dense_varlen_speedup_vs_sparse": {"mean": 1.5},
            "dense_compiled_speedup_vs_sparse": {"mean": 2.5},
            "tokenbench_psnr_sparse": {"mean": 30.0},
            "tokenbench_ssim_sparse": {"mean": 0.80},
            "tokenbench_lpips_sparse": {"mean": 0.20},
            "tokenbench_psnr_varlen": {"mean": 30.0},
            "tokenbench_ssim_varlen": {"mean": 0.80},
            "tokenbench_lpips_varlen": {"mean": 0.20},
            "tokenbench_psnr_compiled": {"mean": 31.0},
            "tokenbench_ssim_compiled": {"mean": 0.81},
            "tokenbench_lpips_compiled": {"mean": 0.18},
            "tokenbench_psnr_delta_compiled_minus_sparse": {"mean": 1.0},
            "tokenbench_ssim_delta_compiled_minus_sparse": {"mean": 0.01},
            "tokenbench_lpips_delta_compiled_minus_sparse": {"mean": -0.02},
        },
    }

    markdown = render_markdown_report(summary)

    assert "## Restored-Shape TokenBench Metrics" in markdown
    assert "Compiled minus sparse TokenBench deltas" in markdown


def test_build_parser_accepts_expected_args() -> None:
    """CLI should parse the standard handoff arguments."""
    parser = build_parser()
    args = parser.parse_args(
        [
            "--config",
            "cfg.py",
            "--checkpoint",
            "ckpt.pt",
            "--dataset-name",
            "tokenbench-v1-fps-16-720p",
            "--limit",
            "3",
            "--checkpoint-credential",
            "credentials/gcp_training.secret",
            "--encoder-batch-frames",
            "160",
            "--output-json",
            "/tmp/report.json",
        ]
    )

    assert args.dataset_name == "tokenbench-v1-fps-16-720p"
    assert args.limit == 3
    assert args.checkpoint_credential == "credentials/gcp_training.secret"
    assert args.encoder_batch_frames == 160
    assert str(args.output_json) == "/tmp/report.json"
