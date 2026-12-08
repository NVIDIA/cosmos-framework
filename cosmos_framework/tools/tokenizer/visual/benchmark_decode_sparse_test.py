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

"""Tests for the deterministic decode benchmark harness."""

from __future__ import annotations  # noqa: I001

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import cosmos_framework.tools.tokenizer.visual.benchmark_decode_sparse as benchmark_decode_sparse_script
from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
from cosmos_framework.tools.tokenizer.visual.benchmark_decode_sparse import (
    SparseTensorPayload,
    apply_runtime_temporal_overrides,
    build_attention_backend_metadata,
    build_parser,
    build_synthetic_video,
    load_sparse_tensor_payload,
    save_sparse_tensor_payload,
    sparse_tensor_to_dense_grid,
    sparse_tensor_to_payload,
    summarize_timings,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_sparse_tensor_payload_round_trip_preserves_metadata() -> None:
    """Sparse payload helpers should preserve coords, feats, and metadata."""
    sparse = SparseTensor(
        feats=torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
        coords=torch.tensor(
            [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]],
            dtype=torch.int32,
        ),
        shape=torch.Size([1, 2]),
        layout=[slice(0, 2)],
        has_special_tokens=False,
        scale=(1, 2, 3, 4),
    )

    payload = sparse_tensor_to_payload(sparse)
    restored = load_sparse_tensor_payload_from_payload(payload)

    assert torch.equal(restored.feats, sparse.feats)
    assert torch.equal(restored.coords, sparse.coords)
    assert tuple(restored.shape) == tuple(sparse.shape)
    assert [(item.start, item.stop) for item in restored.layout] == [(0, 2)]
    assert restored.has_special_tokens() is False
    assert tuple(restored._scale) == (1, 2, 3, 4)


def test_save_and_load_sparse_tensor_payload(tmp_path: Path) -> None:
    """Payloads saved to disk should load back into the same sparse tensor."""
    sparse = SparseTensor(
        feats=torch.tensor([[5.0], [7.0]], dtype=torch.float32),
        coords=torch.tensor(
            [[0, 0, 0, 0, 0], [0, 1, 0, 0, 0]],
            dtype=torch.int32,
        ),
        shape=torch.Size([1, 1]),
        layout=[slice(0, 2)],
        has_special_tokens=False,
    )
    payload_path = tmp_path / "latent.pt"

    save_sparse_tensor_payload(sparse, payload_path)
    restored = load_sparse_tensor_payload(payload_path, device=torch.device("cpu"), feat_dtype=torch.float32)

    assert torch.equal(restored.feats, sparse.feats)
    assert torch.equal(restored.coords, sparse.coords)
    assert restored.has_special_tokens() is False


def test_sparse_tensor_to_dense_grid_preserves_uniform_layout() -> None:
    """Uniform sparse latents should convert to dense channels-last grids."""
    sparse = SparseTensor(
        feats=torch.tensor(
            [
                [1.0, 10.0],
                [2.0, 20.0],
                [3.0, 30.0],
                [4.0, 40.0],
            ],
            dtype=torch.float32,
        ),
        coords=torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0],
                [0, 1, 0, 0, 0],
                [0, 1, 0, 1, 0],
            ],
            dtype=torch.int32,
        ),
        shape=torch.Size([1, 2]),
        layout=[slice(0, 4)],
        has_special_tokens=False,
    )

    dense = sparse_tensor_to_dense_grid(sparse)

    assert dense.shape == (1, 2, 1, 2, 2)
    torch.testing.assert_close(dense[0, 0, 0, 0], torch.tensor([1.0, 10.0]))
    torch.testing.assert_close(dense[0, 0, 0, 1], torch.tensor([2.0, 20.0]))
    torch.testing.assert_close(dense[0, 1, 0, 0], torch.tensor([3.0, 30.0]))
    torch.testing.assert_close(dense[0, 1, 0, 1], torch.tensor([4.0, 40.0]))


def test_sparse_tensor_to_dense_grid_zero_fills_missing_coordinates() -> None:
    """Sparse-to-dense conversion should zero-fill gaps in the dense grid."""
    sparse = SparseTensor(
        feats=torch.tensor(
            [
                [1.0, 10.0],
                [4.0, 40.0],
            ],
            dtype=torch.float32,
        ),
        coords=torch.tensor(
            [
                [0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0],
            ],
            dtype=torch.int32,
        ),
        shape=torch.Size([1, 2]),
        layout=[slice(0, 2)],
        has_special_tokens=False,
    )

    dense = sparse_tensor_to_dense_grid(sparse)

    assert dense.shape == (1, 2, 1, 2, 2)
    torch.testing.assert_close(dense[0, 0, 0, 0], torch.tensor([1.0, 10.0]))
    torch.testing.assert_close(dense[0, 1, 0, 1], torch.tensor([4.0, 40.0]))
    torch.testing.assert_close(dense[0, 0, 0, 1], torch.zeros(2, dtype=torch.float32))
    torch.testing.assert_close(dense[0, 1, 0, 0], torch.zeros(2, dtype=torch.float32))


def test_sparse_tensor_payload_serializable_round_trip() -> None:
    """Serializable payload dicts should restore the original payload."""
    payload = SparseTensorPayload(
        feats=torch.tensor([[1.0]], dtype=torch.float32),
        coords=torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.int32),
        shape=(1, 1),
        layout=((0, 1),),
        has_special_tokens=False,
        scale=(1, 1, 1, 1),
    )

    restored = SparseTensorPayload.from_serializable_dict(payload.to_serializable_dict())

    assert torch.equal(restored.feats, payload.feats)
    assert torch.equal(restored.coords, payload.coords)
    assert restored.shape == payload.shape
    assert restored.layout == payload.layout
    assert restored.has_special_tokens is payload.has_special_tokens
    assert restored.scale == payload.scale


def test_summarize_timings_reports_sorted_percentiles() -> None:
    """Timing summaries should sort inputs and compute stable percentiles."""
    summary = summarize_timings([5.0, 1.0, 3.0, 7.0, 9.0], warmup_runs=2)

    assert summary.runs == 5
    assert summary.warmup_runs == 2
    assert summary.raw_ms == (1.0, 3.0, 5.0, 7.0, 9.0)
    assert summary.min_ms == 1.0
    assert summary.max_ms == 9.0
    assert summary.p50_ms == 5.0
    assert summary.p95_ms == 7.0


def test_build_synthetic_video_is_deterministic() -> None:
    """Synthetic benchmark inputs should be reproducible for a fixed seed."""
    video_a = build_synthetic_video(
        num_frames=2,
        height=4,
        width=4,
        seed=7,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    video_b = build_synthetic_video(
        num_frames=2,
        height=4,
        width=4,
        seed=7,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    assert torch.equal(video_a, video_b)
    assert float(video_a.min()) >= -1.0
    assert float(video_a.max()) <= 1.0


def test_build_attention_backend_metadata_uses_expected_dense_and_varlen_shapes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attention backend probing should query both dense and varlen layouts."""
    recorded_calls: list[dict[str, object]] = []

    def _fake_choose_backend(**kwargs: object) -> str:
        recorded_calls.append(kwargs)
        return "mock-varlen" if bool(kwargs["is_varlen"]) else "mock-dense"

    monkeypatch.setattr(
        "cosmos_framework.model.attention.backends.choose_backend", _fake_choose_backend
    )

    attention = SimpleNamespace(
        num_heads=8,
        to_qkv=SimpleNamespace(out_features=8 * 16 * 3),
    )

    metadata = build_attention_backend_metadata(
        attention=attention,
        batch_size=2,
        seq_len=10,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )

    assert metadata["num_heads"] == 8
    assert metadata["head_dim"] == 16
    assert metadata["inferred_dense_backend"] == "mock-dense"
    assert metadata["inferred_varlen_backend"] == "mock-varlen"
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["query_shape"] == torch.Size([2, 10, 8, 16])
    assert recorded_calls[0]["is_varlen"] is False
    assert recorded_calls[1]["query_shape"] == torch.Size([1, 20, 8, 16])
    assert recorded_calls[1]["is_varlen"] is True


def test_build_parser_accepts_encode_commands() -> None:
    """CLI should expose encoder benchmark and profiler entry points."""
    parser = build_parser()

    bench_args = parser.parse_args(
        [
            "benchmark-encode",
            "--config",
            "cfg.py",
            "--checkpoint",
            "ckpt.pt",
            "--runtime",
            "dense",
            "--dense-backend",
            "batched",
            "--compile-runtime",
            "--checkpoint-credential",
            "credentials/gcp_training.secret",
            "--encoder-batch-frames",
            "160",
        ]
    )
    profile_args = parser.parse_args(
        [
            "profile-encode",
            "--config",
            "cfg.py",
            "--checkpoint",
            "ckpt.pt",
            "--output-dir",
            "/tmp/profile",
        ]
    )

    assert bench_args.command == "benchmark-encode"
    assert bench_args.runtime == "dense"
    assert bench_args.dense_backend == "batched"
    assert bench_args.compile_runtime is True
    assert bench_args.checkpoint_credential == "credentials/gcp_training.secret"
    assert bench_args.encoder_batch_frames == 160
    assert bench_args.compute_image_feat is False
    assert profile_args.command == "profile-encode"
    assert profile_args.normalize is False


def test_apply_runtime_temporal_overrides_updates_existing_network_fields() -> None:
    """Benchmark-time temporal overrides should map directly onto tokenizer fields."""

    class _DummyNetwork:
        patch_size = (4, 16, 16)
        num_sample_frames_batch_size = 16
        inference_num_sample_frames_batch_size = 16
        inference_num_sample_frames_stride = 16
        inference_kv_cache_size = 0
        decoder_temporal_mode = "bidirectional"

    network = _DummyNetwork()

    overrides = apply_runtime_temporal_overrides(
        network,
        encoder_batch_frames=64,
        decoder_window_frames=160,
        decoder_stride_frames=64,
        decoder_cache_frames=0,
    )

    assert overrides["encoder_batch_frames"] == 64
    assert overrides["decoder_window_frames"] == 160
    assert overrides["decoder_stride_frames"] == 64
    assert overrides["decoder_cache_frames"] == 0
    assert network.num_sample_frames_batch_size == 64
    assert network.inference_num_sample_frames_batch_size == 160
    assert network.inference_num_sample_frames_stride == 64


def test_main_forwards_full_temporal_overrides_to_encode_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI dispatch should pass the full override set through encode benchmarks."""
    captured_kwargs: dict[str, int | str | torch.device | bool | None] = {}

    def _fake_benchmark_encode_dense(**kwargs: int | str | torch.device | bool | None) -> dict[str, object]:
        captured_kwargs.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(benchmark_decode_sparse_script, "benchmark_encode_dense", _fake_benchmark_encode_dense)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_decode_sparse.py",
            "benchmark-encode",
            "--config",
            "cfg.py",
            "--checkpoint",
            "ckpt.pt",
            "--runtime",
            "dense",
            "--dense-backend",
            "batched",
            "--encoder-batch-frames",
            "160",
            "--decoder-window-frames",
            "160",
            "--decoder-stride-frames",
            "64",
            "--decoder-cache-frames",
            "0",
            "--device",
            "cuda",
        ],
    )

    benchmark_decode_sparse_script.main()

    assert captured_kwargs["encoder_batch_frames"] == 160
    assert captured_kwargs["decoder_window_frames"] == 160
    assert captured_kwargs["decoder_stride_frames"] == 64
    assert captured_kwargs["decoder_cache_frames"] == 0


def test_main_forwards_full_temporal_overrides_to_decode_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI dispatch should pass the full override set through decode benchmarks."""
    captured_kwargs: dict[str, int | str | torch.device | bool | Path | None] = {}

    def _fake_benchmark_decode_dense(**kwargs: int | str | torch.device | bool | Path | None) -> dict[str, object]:
        captured_kwargs.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(benchmark_decode_sparse_script, "benchmark_decode_dense", _fake_benchmark_decode_dense)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_decode_sparse.py",
            "benchmark-decode",
            "--config",
            "cfg.py",
            "--checkpoint",
            "ckpt.pt",
            "--latent-path",
            "/tmp/latent.pt",
            "--runtime",
            "dense",
            "--dense-backend",
            "batched",
            "--encoder-batch-frames",
            "160",
            "--decoder-window-frames",
            "160",
            "--decoder-stride-frames",
            "64",
            "--decoder-cache-frames",
            "0",
            "--device",
            "cuda",
        ],
    )

    benchmark_decode_sparse_script.main()

    assert captured_kwargs["encoder_batch_frames"] == 160
    assert captured_kwargs["decoder_window_frames"] == 160
    assert captured_kwargs["decoder_stride_frames"] == 64
    assert captured_kwargs["decoder_cache_frames"] == 0


def load_sparse_tensor_payload_from_payload(payload: SparseTensorPayload) -> SparseTensor:
    """Construct a SparseTensor from an in-memory payload for tests."""
    from cosmos_framework.tools.tokenizer.visual.benchmark_decode_sparse import (
        payload_to_sparse_tensor,
    )

    return payload_to_sparse_tensor(payload, device=torch.device("cpu"), feat_dtype=torch.float32)
