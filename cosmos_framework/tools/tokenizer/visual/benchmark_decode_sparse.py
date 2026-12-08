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

"""Deterministic sparse benchmark harness for the cosmos3 tokenizer.

This script supports benchmarking and profiling both sparse and dense runtime
paths for the cosmos3 tokenizer.

1. Prepare a fixed latent from a seeded synthetic video and save it to disk.
2. Benchmark sparse encode on a seeded synthetic video payload.
3. Benchmark sparse decode on a fixed latent payload.
4. Capture profiler traces for either path.
"""

from __future__ import annotations  # noqa: I001
import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import torch
from cosmos_framework.checkpoint.uniae.checkpoint_io import load_torch_checkpoint


@dataclass(frozen=True)
class SparseTensorPayload:
    """Serializable representation of a SparseTensor."""

    feats: torch.Tensor
    coords: torch.Tensor
    shape: tuple[int, ...]
    layout: tuple[tuple[int, int], ...]
    has_special_tokens: bool | None
    scale: tuple[int, int, int, int]

    def to_serializable_dict(self) -> dict[str, Any]:
        """Convert the payload to a torch.save-friendly dict."""
        return {
            "feats": self.feats,
            "coords": self.coords,
            "shape": list(self.shape),
            "layout": [list(item) for item in self.layout],
            "has_special_tokens": self.has_special_tokens,
            "scale": list(self.scale),
        }

    @classmethod
    def from_serializable_dict(cls, payload: dict[str, Any]) -> "SparseTensorPayload":
        """Construct a payload from a deserialized dict."""
        return cls(
            feats=payload["feats"],
            coords=payload["coords"],
            shape=tuple(int(dim) for dim in payload["shape"]),
            layout=tuple((int(start), int(stop)) for start, stop in payload["layout"]),
            has_special_tokens=payload.get("has_special_tokens"),
            scale=tuple(int(dim) for dim in payload.get("scale", [1, 1, 1, 1])),
        )


@dataclass(frozen=True)
class TimingSummary:
    """Summary statistics for one benchmark timing stream."""

    runs: int
    warmup_runs: int
    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    raw_ms: tuple[float, ...]

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        data = asdict(self)
        data["raw_ms"] = [round(value, 6) for value in self.raw_ms]
        return data


def _serialize_layout(layout: list[slice]) -> tuple[tuple[int, int], ...]:
    """Serialize sparse layout slices into primitive tuples."""
    return tuple((int(item.start), int(item.stop)) for item in layout)


def _deserialize_layout(layout: tuple[tuple[int, int], ...]) -> list[slice]:
    """Restore layout slices from serialized tuples."""
    return [slice(start, stop) for start, stop in layout]


def sparse_tensor_to_payload(sparse_tensor: Any) -> SparseTensorPayload:
    """Convert a SparseTensor into a serializable payload."""
    return SparseTensorPayload(
        feats=sparse_tensor.feats.detach().cpu(),
        coords=sparse_tensor.coords.detach().cpu(),
        shape=tuple(int(dim) for dim in sparse_tensor.shape),
        layout=_serialize_layout(sparse_tensor.layout),
        has_special_tokens=sparse_tensor.has_special_tokens(),
        scale=tuple(int(dim) for dim in sparse_tensor._scale),
    )


def payload_to_sparse_tensor(
    payload: SparseTensorPayload,
    device: torch.device,
    feat_dtype: torch.dtype | None = None,
) -> Any:
    """Reconstruct a SparseTensor from a payload."""
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

    feats = payload.feats.to(device=device)
    if feat_dtype is not None and feats.dtype != feat_dtype:
        feats = feats.to(dtype=feat_dtype)
    coords = payload.coords.to(device=device)
    return SparseTensor(
        feats=feats,
        coords=coords,
        shape=torch.Size(payload.shape),
        layout=_deserialize_layout(payload.layout),
        has_special_tokens=payload.has_special_tokens,
        scale=payload.scale,
    )


def save_sparse_tensor_payload(sparse_tensor: Any, output_path: Path) -> None:
    """Save a SparseTensor payload to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sparse_tensor_to_payload(sparse_tensor).to_serializable_dict(), output_path)


def load_sparse_tensor_payload(
    payload_path: Path,
    device: torch.device,
    feat_dtype: torch.dtype | None = None,
) -> Any:
    """Load a SparseTensor payload from disk."""
    payload_dict = load_torch_checkpoint(payload_path, map_location="cpu")
    payload = SparseTensorPayload.from_serializable_dict(payload_dict)
    return payload_to_sparse_tensor(payload, device=device, feat_dtype=feat_dtype)


def sparse_tensor_to_dense_grid(sparse_tensor: Any) -> torch.Tensor:
    """Convert a uniform sparse tensor into a dense channels-last `[B, T, H, W, C]` grid."""
    coords = sparse_tensor.coords.long()
    batch_size = int(sparse_tensor.shape[0])
    if coords.shape[0] == 0:
        raise ValueError("Dense benchmark requires a non-empty sparse tensor payload.")

    temporal_patches = int(coords[:, 1].max().item()) + 1
    height_patches = int(coords[:, 2].max().item()) + 1
    width_patches = int(coords[:, 3].max().item()) + 1
    channels = int(sparse_tensor.feats.shape[-1])
    dense = sparse_tensor.feats.new_zeros((batch_size, temporal_patches, height_patches, width_patches, channels))
    dense[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]] = sparse_tensor.feats
    return dense


def set_seed(seed: int) -> None:
    """Set random seeds for deterministic synthetic input generation."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def parse_torch_dtype(name: str) -> torch.dtype:
    """Parse a torch dtype name."""
    supported = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in supported:
        raise ValueError(f"Unsupported dtype: {name}. Expected one of {sorted(supported)}")
    return supported[name]


def build_attention_environment_metadata() -> dict[str, str | None]:
    """Return the active imaginaire-attention environment filters."""
    env_keys = (
        "COSMOS_ATTN_BACKENDS",
        "COSMOS_ATTN_BACKENDS_MULTIDIM",
        "COSMOS_ATTN_BACKENDS_MERGE",
    )
    return {env_key: os.environ.get(env_key) for env_key in env_keys}


def _resolve_attention_head_shape(attention: Any) -> tuple[int, int]:
    """Infer `(num_heads, head_dim)` from one tokenizer attention module."""
    if not hasattr(attention, "to_qkv") or not hasattr(attention, "num_heads"):
        raise ValueError("Attention metadata requires `to_qkv` and `num_heads` attributes.")

    num_heads = int(attention.num_heads)
    hidden_size = int(attention.to_qkv.out_features // 3)
    if hidden_size % num_heads != 0:
        raise ValueError(
            "Attention projection size must divide evenly across heads, "
            f"got hidden_size={hidden_size}, num_heads={num_heads}."
        )
    return num_heads, hidden_size // num_heads


def build_attention_backend_metadata(
    *,
    attention: Any,
    batch_size: int,
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Infer the imaginaire attention backend for one representative attention shape."""
    from cosmos_framework.model.attention.backends import choose_backend

    num_heads, head_dim = _resolve_attention_head_shape(attention)
    dense_shape = torch.Size([batch_size, seq_len, num_heads, head_dim])
    varlen_shape = torch.Size([1, batch_size * seq_len, num_heads, head_dim])

    return {
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "num_heads": num_heads,
        "head_dim": head_dim,
        "dtype": str(dtype),
        "device": str(device),
        "inferred_dense_backend": choose_backend(
            query_shape=dense_shape,
            key_shape=dense_shape,
            value_shape=dense_shape,
            dtype=dtype,
            device=device,
            requires_grad=False,
            is_causal=False,
            causal_type=None,
            is_varlen=False,
            raise_error=False,
        ),
        "inferred_varlen_backend": choose_backend(
            query_shape=varlen_shape,
            key_shape=varlen_shape,
            value_shape=varlen_shape,
            dtype=dtype,
            device=device,
            requires_grad=False,
            is_causal=False,
            causal_type=None,
            is_varlen=True,
            raise_error=False,
        ),
    }


def apply_runtime_temporal_overrides(
    network: Any,
    *,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Apply optional encode/decode temporal overrides to one tokenizer network."""
    patch_time = int(network.patch_size[0])

    def _validate_frame_count(name: str, value: int | None, *, allow_zero: bool) -> None:
        if value is None:
            return
        if allow_zero:
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        elif value <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")
        if value % patch_time != 0:
            raise ValueError(f"{name} must be divisible by patch_size[0]={patch_time}, got {value}.")

    _validate_frame_count("encoder_batch_frames", encoder_batch_frames, allow_zero=False)
    _validate_frame_count("decoder_window_frames", decoder_window_frames, allow_zero=False)
    _validate_frame_count("decoder_stride_frames", decoder_stride_frames, allow_zero=False)
    _validate_frame_count("decoder_cache_frames", decoder_cache_frames, allow_zero=True)

    if encoder_batch_frames is not None:
        network.num_sample_frames_batch_size = int(encoder_batch_frames)
    if decoder_window_frames is not None:
        network.inference_num_sample_frames_batch_size = int(decoder_window_frames)
    if decoder_stride_frames is not None:
        network.inference_num_sample_frames_stride = int(decoder_stride_frames)
    if decoder_cache_frames is not None:
        network.inference_kv_cache_size = int(decoder_cache_frames)

    return {
        "patch_time": patch_time,
        "encoder_batch_frames": int(network.num_sample_frames_batch_size),
        "decoder_window_frames": int(network.inference_num_sample_frames_batch_size),
        "decoder_stride_frames": int(network.inference_num_sample_frames_stride),
        "decoder_cache_frames": int(network.inference_kv_cache_size),
        "decoder_temporal_mode": str(getattr(network, "decoder_temporal_mode", "unknown")),
    }


def load_benchmark_network(
    *,
    config_path: str,
    checkpoint_path: str,
    precision: str,
    device: torch.device,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load one tokenizer network and apply optional benchmark-time temporal overrides."""
    from cosmos_framework.evaluation.tokenizer.visual.offline import load_uniae_model

    model, _ = load_uniae_model(
        config_path,
        checkpoint_path,
        precision=precision,
        device=device,
        cache_dir=checkpoint_cache_dir,
        s3_credential=checkpoint_credential,
    )
    network = model.network.eval()
    temporal_overrides = apply_runtime_temporal_overrides(
        network,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    return network, temporal_overrides


def summarize_timings(times_ms: list[float], warmup_runs: int) -> TimingSummary:
    """Summarize a list of timings."""
    if not times_ms:
        raise ValueError("times_ms must not be empty")

    sorted_times = sorted(float(value) for value in times_ms)
    p50_index = int(0.50 * (len(sorted_times) - 1))
    p95_index = int(0.95 * (len(sorted_times) - 1))
    std_ms = statistics.pstdev(sorted_times) if len(sorted_times) > 1 else 0.0
    return TimingSummary(
        runs=len(sorted_times),
        warmup_runs=warmup_runs,
        mean_ms=statistics.mean(sorted_times),
        std_ms=std_ms,
        min_ms=sorted_times[0],
        max_ms=sorted_times[-1],
        p50_ms=sorted_times[p50_index],
        p95_ms=sorted_times[p95_index],
        raw_ms=tuple(sorted_times),
    )


def build_synthetic_video(
    *,
    num_frames: int,
    height: int,
    width: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a deterministic synthetic video payload on the target device."""
    set_seed(seed)
    return torch.rand(1, num_frames, height, width, 3, device=device, dtype=dtype) * 2 - 1


def _benchmark_cuda_callable(
    *,
    device: torch.device,
    warmup_runs: int,
    runs: int,
    fn: Callable[[], Any],
    touch_output: Callable[[Any], None],
) -> tuple[TimingSummary, TimingSummary, Any]:
    """Benchmark one CUDA callable with wall-clock and CUDA-event timings."""
    output: Any = None
    for _ in range(warmup_runs):
        output = fn()
        touch_output(output)
    torch.cuda.synchronize(device)

    wall_times_ms: list[float] = []
    event_times_ms: list[float] = []
    for _ in range(runs):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        torch.cuda.synchronize(device)
        start_event.record()
        wall_start = time.perf_counter()
        output = fn()
        touch_output(output)
        end_event.record()
        torch.cuda.synchronize(device)

        wall_times_ms.append((time.perf_counter() - wall_start) * 1000.0)
        event_times_ms.append(float(start_event.elapsed_time(end_event)))

    return (
        summarize_timings(wall_times_ms, warmup_runs),
        summarize_timings(event_times_ms, warmup_runs),
        output,
    )


def _profile_cuda_callable(
    *,
    output_dir: Path,
    wait_steps: int,
    warmup_steps: int,
    active_steps: int,
    fn: Callable[[], Any],
    touch_output: Callable[[Any], None],
) -> None:
    """Capture a torch profiler trace for one CUDA callable."""
    output_dir.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    schedule = torch.profiler.schedule(wait=wait_steps, warmup=warmup_steps, active=active_steps, repeat=1)

    with torch.profiler.profile(
        activities=activities,
        schedule=schedule,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(output_dir)),
        record_shapes=True,
        with_stack=False,
    ) as profiler:
        total_steps = wait_steps + warmup_steps + active_steps
        for _ in range(total_steps):
            output = fn()
            touch_output(output)
            profiler.step()


def prepare_fixed_latent(
    *,
    config_path: str,
    checkpoint_path: str,
    output_path: Path,
    num_frames: int,
    height: int,
    width: int,
    seed: int,
    precision: str,
    device: torch.device,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Generate and save a deterministic latent payload."""
    from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
        DiagonalGaussianDistribution,
    )

    dtype = parse_torch_dtype(precision)
    set_seed(seed)

    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )

    video = build_synthetic_video(
        num_frames=num_frames,
        height=height,
        width=width,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    with torch.inference_mode():
        latent, _, _ = network.encode(video, normalize=True, compute_image_feat=False)
        posterior = DiagonalGaussianDistribution(latent)
        latent_mode = latent.replace(posterior.mode())

    save_sparse_tensor_payload(latent_mode, output_path)

    return {
        "latent_path": str(output_path),
        "num_tokens": int(latent_mode.feats.shape[0]),
        "shape": list(latent_mode.shape),
        "seed": seed,
        "num_frames": num_frames,
        "height": height,
        "width": width,
        "precision": precision,
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
    }


def _prepare_dense_runtime(
    *,
    network: Any,
    dense_backend: str,
    compile_runtime: bool,
    compile_fullgraph: bool,
) -> tuple[Any, Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor], str]:
    """Build the dense runtime and callable encode/decode entry points."""
    from cosmos_framework.model.tokenizer.visual.uniae.models.dense_backends import (  # noqa: I001
        resolve_dense_backend,
    )
    from cosmos_framework.inference.optimization.tokenizer.dense_runtime import DenseAutoencoderRuntime

    resolved_backend = resolve_dense_backend(dense_backend, use_compile=compile_runtime)
    encoder_chunk_size = int(network.num_sample_frames_batch_size)
    runtime = DenseAutoencoderRuntime.from_autoencoder(
        network,
        backend=resolved_backend,
        chunk_size=encoder_chunk_size,
        video_temporal_mode="native",
    ).eval()

    encode_fn: Callable[[torch.Tensor], torch.Tensor] = runtime.encode_moments

    def decode_video(dense_latent: torch.Tensor) -> torch.Tensor:  # dense_latent: [B,Tp,Hp,Wp,C], returns [B,T,H,W,C]
        return runtime.decode(dense_latent, is_image=False)  # [B,T,H,W,C]

    decode_fn: Callable[[torch.Tensor], torch.Tensor] = decode_video
    if compile_runtime:
        encode_fn = torch.compile(encode_fn, fullgraph=compile_fullgraph)
        decode_fn = torch.compile(decode_fn, fullgraph=compile_fullgraph)
    return runtime, encode_fn, decode_fn, resolved_backend


def benchmark_encode_sparse(
    *,
    config_path: str,
    checkpoint_path: str,
    num_frames: int,
    height: int,
    width: int,
    seed: int,
    warmup_runs: int,
    runs: int,
    precision: str,
    device: torch.device,
    normalize: bool,
    compute_image_feat: bool,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Benchmark sparse encode on a fixed synthetic video payload."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    video = build_synthetic_video(
        num_frames=num_frames,
        height=height,
        width=width,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    def _encode_once() -> tuple[Any, Any, Any]:
        with torch.inference_mode():
            return network.encode(video, normalize=normalize, compute_image_feat=compute_image_feat)

    def _touch_encode_output(output: tuple[Any, Any, Any]) -> None:
        latent, image_feat, enc_full = output
        _ = latent.feats
        _ = enc_full.feats
        if image_feat is not None:
            _ = image_feat

    wall_summary, event_summary, output = _benchmark_cuda_callable(
        device=device,
        warmup_runs=warmup_runs,
        runs=runs,
        fn=_encode_once,
        touch_output=_touch_encode_output,
    )

    latent, image_feat, enc_full = output
    encoder_seq_len = (
        (num_frames // int(network.patch_size[0]))
        * (height // int(network.patch_size[1]))
        * (width // int(network.patch_size[2]))
    )
    return {
        "runtime": "sparse",
        "num_frames": num_frames,
        "height": height,
        "width": width,
        "seed": seed,
        "precision": precision,
        "normalize": normalize,
        "compute_image_feat": compute_image_feat,
        "num_tokens": int(latent.feats.shape[0]),
        "encoded_shape": list(enc_full.shape),
        "image_feat_shape": list(image_feat.shape) if image_feat is not None else None,
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "encoder_attention": build_attention_backend_metadata(
            attention=network.encoder.blocks[0].attn,
            batch_size=int(video.shape[0]),
            seq_len=encoder_seq_len,
            dtype=next(network.encoder.blocks.parameters()).dtype,
            device=device,
        ),
        "wall_clock_ms": wall_summary.to_json_dict(),
        "cuda_event_ms": event_summary.to_json_dict(),
    }


def benchmark_encode_dense(
    *,
    config_path: str,
    checkpoint_path: str,
    num_frames: int,
    height: int,
    width: int,
    seed: int,
    warmup_runs: int,
    runs: int,
    precision: str,
    device: torch.device,
    dense_backend: str,
    compile_runtime: bool,
    compile_fullgraph: bool,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Benchmark dense encode on a fixed synthetic video payload."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    _, encode_fn, _, resolved_backend = _prepare_dense_runtime(
        network=network,
        dense_backend=dense_backend,
        compile_runtime=compile_runtime,
        compile_fullgraph=compile_fullgraph,
    )
    video = build_synthetic_video(
        num_frames=num_frames,
        height=height,
        width=width,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    def _encode_once() -> torch.Tensor:
        with torch.inference_mode():
            return encode_fn(video)

    wall_summary, event_summary, output = _benchmark_cuda_callable(
        device=device,
        warmup_runs=warmup_runs,
        runs=runs,
        fn=_encode_once,
        touch_output=lambda tensor: tensor,
    )
    encoder_seq_len = (
        (num_frames // int(network.patch_size[0]))
        * (height // int(network.patch_size[1]))
        * (width // int(network.patch_size[2]))
    )

    return {
        "runtime": "dense",
        "dense_backend": resolved_backend,
        "compiled": compile_runtime,
        "compile_fullgraph": compile_fullgraph,
        "num_frames": num_frames,
        "height": height,
        "width": width,
        "seed": seed,
        "precision": precision,
        "num_tokens": int(output.shape[0] * output.shape[1] * output.shape[2] * output.shape[3]),
        "latent_shape": list(output.shape),
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "encoder_attention": build_attention_backend_metadata(
            attention=network.encoder.blocks[0].attn,
            batch_size=int(video.shape[0]),
            seq_len=encoder_seq_len,
            dtype=next(network.encoder.blocks.parameters()).dtype,
            device=device,
        ),
        "wall_clock_ms": wall_summary.to_json_dict(),
        "cuda_event_ms": event_summary.to_json_dict(),
    }


def benchmark_decode_sparse(
    *,
    config_path: str,
    checkpoint_path: str,
    latent_path: Path,
    warmup_runs: int,
    runs: int,
    precision: str,
    device: torch.device,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Benchmark sparse decode on a fixed latent payload."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )

    latent = load_sparse_tensor_payload(latent_path, device=device, feat_dtype=dtype)

    def _decode_once() -> Any:
        with torch.inference_mode():
            return network.decode(latent, training=False, discrete_decoder=False).sample

    wall_summary, event_summary, _ = _benchmark_cuda_callable(
        device=device,
        warmup_runs=warmup_runs,
        runs=runs,
        fn=_decode_once,
        touch_output=lambda output: output.feats,
    )

    return {
        "runtime": "sparse",
        "latent_path": str(latent_path),
        "num_tokens": int(latent.feats.shape[0]),
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "decoder_attention": build_attention_backend_metadata(
            attention=network.decoder.blocks[0].attn,
            batch_size=int(latent.shape[0]),
            seq_len=int(latent.feats.shape[0] // latent.shape[0]),
            dtype=next(network.decoder.blocks.parameters()).dtype,
            device=device,
        ),
        "wall_clock_ms": wall_summary.to_json_dict(),
        "cuda_event_ms": event_summary.to_json_dict(),
    }


def benchmark_decode_dense(
    *,
    config_path: str,
    checkpoint_path: str,
    latent_path: Path,
    warmup_runs: int,
    runs: int,
    precision: str,
    device: torch.device,
    dense_backend: str,
    compile_runtime: bool,
    compile_fullgraph: bool,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Benchmark dense decode on a fixed latent payload."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    _, _, decode_fn, resolved_backend = _prepare_dense_runtime(
        network=network,
        dense_backend=dense_backend,
        compile_runtime=compile_runtime,
        compile_fullgraph=compile_fullgraph,
    )

    latent_sparse = load_sparse_tensor_payload(latent_path, device=device, feat_dtype=dtype)
    latent_dense = sparse_tensor_to_dense_grid(latent_sparse)

    def _decode_once() -> torch.Tensor:
        with torch.inference_mode():
            return decode_fn(latent_dense)

    wall_summary, event_summary, output = _benchmark_cuda_callable(
        device=device,
        warmup_runs=warmup_runs,
        runs=runs,
        fn=_decode_once,
        touch_output=lambda tensor: tensor,
    )

    return {
        "runtime": "dense",
        "dense_backend": resolved_backend,
        "compiled": compile_runtime,
        "compile_fullgraph": compile_fullgraph,
        "latent_path": str(latent_path),
        "num_tokens": int(
            latent_dense.shape[0] * latent_dense.shape[1] * latent_dense.shape[2] * latent_dense.shape[3]
        ),
        "decoded_shape": list(output.shape),
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "decoder_attention": build_attention_backend_metadata(
            attention=network.decoder.blocks[0].attn,
            batch_size=int(latent_dense.shape[0]),
            seq_len=int(latent_dense.shape[1] * latent_dense.shape[2] * latent_dense.shape[3]),
            dtype=next(network.decoder.blocks.parameters()).dtype,
            device=device,
        ),
        "wall_clock_ms": wall_summary.to_json_dict(),
        "cuda_event_ms": event_summary.to_json_dict(),
    }


def profile_encode_sparse(
    *,
    config_path: str,
    checkpoint_path: str,
    num_frames: int,
    height: int,
    width: int,
    seed: int,
    precision: str,
    device: torch.device,
    output_dir: Path,
    wait_steps: int,
    warmup_steps: int,
    active_steps: int,
    normalize: bool,
    compute_image_feat: bool,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Capture a torch profiler trace for sparse encode on a fixed video."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    video = build_synthetic_video(
        num_frames=num_frames,
        height=height,
        width=width,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    def _encode_once() -> tuple[Any, Any, Any]:
        with torch.inference_mode():
            return network.encode(video, normalize=normalize, compute_image_feat=compute_image_feat)

    def _touch_encode_output(output: tuple[Any, Any, Any]) -> None:
        latent, image_feat, enc_full = output
        _ = latent.feats
        _ = enc_full.feats
        if image_feat is not None:
            _ = image_feat

    _profile_cuda_callable(
        output_dir=output_dir,
        wait_steps=wait_steps,
        warmup_steps=warmup_steps,
        active_steps=active_steps,
        fn=_encode_once,
        touch_output=_touch_encode_output,
    )

    return {
        "runtime": "sparse",
        "profile_dir": str(output_dir),
        "num_frames": num_frames,
        "height": height,
        "width": width,
        "seed": seed,
        "normalize": normalize,
        "compute_image_feat": compute_image_feat,
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "wait_steps": wait_steps,
        "warmup_steps": warmup_steps,
        "active_steps": active_steps,
    }


def profile_encode_dense(
    *,
    config_path: str,
    checkpoint_path: str,
    num_frames: int,
    height: int,
    width: int,
    seed: int,
    precision: str,
    device: torch.device,
    output_dir: Path,
    wait_steps: int,
    warmup_steps: int,
    active_steps: int,
    dense_backend: str,
    compile_runtime: bool,
    compile_fullgraph: bool,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Capture a torch profiler trace for dense encode on a fixed video."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    _, encode_fn, _, resolved_backend = _prepare_dense_runtime(
        network=network,
        dense_backend=dense_backend,
        compile_runtime=compile_runtime,
        compile_fullgraph=compile_fullgraph,
    )
    video = build_synthetic_video(
        num_frames=num_frames,
        height=height,
        width=width,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    def _encode_once() -> torch.Tensor:
        with torch.inference_mode():
            return encode_fn(video)

    _profile_cuda_callable(
        output_dir=output_dir,
        wait_steps=wait_steps,
        warmup_steps=warmup_steps,
        active_steps=active_steps,
        fn=_encode_once,
        touch_output=lambda tensor: tensor,
    )

    return {
        "runtime": "dense",
        "dense_backend": resolved_backend,
        "compiled": compile_runtime,
        "compile_fullgraph": compile_fullgraph,
        "profile_dir": str(output_dir),
        "num_frames": num_frames,
        "height": height,
        "width": width,
        "seed": seed,
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "wait_steps": wait_steps,
        "warmup_steps": warmup_steps,
        "active_steps": active_steps,
    }


def profile_decode_sparse(
    *,
    config_path: str,
    checkpoint_path: str,
    latent_path: Path,
    precision: str,
    device: torch.device,
    output_dir: Path,
    wait_steps: int,
    warmup_steps: int,
    active_steps: int,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Capture a torch profiler trace for sparse decode on a fixed latent."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    latent = load_sparse_tensor_payload(latent_path, device=device, feat_dtype=dtype)

    def _decode_once() -> Any:
        with torch.inference_mode():
            return network.decode(latent, training=False, discrete_decoder=False).sample

    _profile_cuda_callable(
        output_dir=output_dir,
        wait_steps=wait_steps,
        warmup_steps=warmup_steps,
        active_steps=active_steps,
        fn=_decode_once,
        touch_output=lambda output: output.feats,
    )

    return {
        "runtime": "sparse",
        "profile_dir": str(output_dir),
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "wait_steps": wait_steps,
        "warmup_steps": warmup_steps,
        "active_steps": active_steps,
    }


def profile_decode_dense(
    *,
    config_path: str,
    checkpoint_path: str,
    latent_path: Path,
    precision: str,
    device: torch.device,
    output_dir: Path,
    wait_steps: int,
    warmup_steps: int,
    active_steps: int,
    dense_backend: str,
    compile_runtime: bool,
    compile_fullgraph: bool,
    checkpoint_cache_dir: str | None = None,
    checkpoint_credential: str | None = None,
    encoder_batch_frames: int | None = None,
    decoder_window_frames: int | None = None,
    decoder_stride_frames: int | None = None,
    decoder_cache_frames: int | None = None,
) -> dict[str, Any]:
    """Capture a torch profiler trace for dense decode on a fixed latent."""
    dtype = parse_torch_dtype(precision)
    network, temporal_overrides = load_benchmark_network(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        precision=precision,
        device=device,
        checkpoint_cache_dir=checkpoint_cache_dir,
        checkpoint_credential=checkpoint_credential,
        encoder_batch_frames=encoder_batch_frames,
        decoder_window_frames=decoder_window_frames,
        decoder_stride_frames=decoder_stride_frames,
        decoder_cache_frames=decoder_cache_frames,
    )
    _, _, decode_fn, resolved_backend = _prepare_dense_runtime(
        network=network,
        dense_backend=dense_backend,
        compile_runtime=compile_runtime,
        compile_fullgraph=compile_fullgraph,
    )
    latent_sparse = load_sparse_tensor_payload(latent_path, device=device, feat_dtype=dtype)
    latent_dense = sparse_tensor_to_dense_grid(latent_sparse)

    def _decode_once() -> torch.Tensor:
        with torch.inference_mode():
            return decode_fn(latent_dense)

    _profile_cuda_callable(
        output_dir=output_dir,
        wait_steps=wait_steps,
        warmup_steps=warmup_steps,
        active_steps=active_steps,
        fn=_decode_once,
        touch_output=lambda tensor: tensor,
    )

    return {
        "runtime": "dense",
        "dense_backend": resolved_backend,
        "compiled": compile_runtime,
        "compile_fullgraph": compile_fullgraph,
        "profile_dir": str(output_dir),
        "temporal_overrides": temporal_overrides,
        "attention_environment": build_attention_environment_metadata(),
        "wait_steps": wait_steps,
        "warmup_steps": warmup_steps,
        "active_steps": active_steps,
    }


def _write_json_if_requested(data: dict[str, Any], output_path: Path | None) -> None:
    """Write JSON output if requested."""
    if output_path is None:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _add_checkpoint_loading_args(parser: argparse.ArgumentParser) -> None:
    """Add remote-checkpoint loading arguments to one subparser."""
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


def _add_dense_runtime_args(parser: argparse.ArgumentParser) -> None:
    """Add dense-runtime selection arguments to one subparser."""
    parser.add_argument("--runtime", choices=["sparse", "dense"], default="sparse")
    parser.add_argument("--dense-backend", choices=["auto", "varlen", "batched"], default="auto")
    parser.add_argument("--compile-runtime", action="store_true", help="Compile the dense runtime callable")
    parser.add_argument("--compile-fullgraph", action="store_true", help="Request fullgraph torch.compile")


def _add_temporal_override_args(parser: argparse.ArgumentParser) -> None:
    """Add optional encode/decode temporal override arguments to one subparser."""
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


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description="Deterministic sparse benchmark for cosmos3 tokenizer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare-latent", help="Generate and save a fixed latent payload")
    prepare.add_argument("--config", required=True, help="Tokenizer experiment config path")
    prepare.add_argument("--checkpoint", required=True, help="Tokenizer checkpoint path")
    prepare.add_argument("--output", required=True, type=Path, help="Output .pt path for the latent payload")
    prepare.add_argument("--num-frames", type=int, default=1000)
    prepare.add_argument("--height", type=int, default=256)
    prepare.add_argument("--width", type=int, default=256)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--precision", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    prepare.add_argument("--device", default="cuda")
    _add_checkpoint_loading_args(prepare)
    _add_temporal_override_args(prepare)
    prepare.add_argument("--json-output", type=Path, default=None)

    encode_bench = subparsers.add_parser("benchmark-encode", help="Benchmark sparse encode on a fixed video payload")
    encode_bench.add_argument("--config", required=True, help="Tokenizer experiment config path")
    encode_bench.add_argument("--checkpoint", required=True, help="Tokenizer checkpoint path")
    encode_bench.add_argument("--num-frames", type=int, default=1000)
    encode_bench.add_argument("--height", type=int, default=256)
    encode_bench.add_argument("--width", type=int, default=256)
    encode_bench.add_argument("--seed", type=int, default=42)
    encode_bench.add_argument("--warmup-runs", type=int, default=10)
    encode_bench.add_argument("--runs", type=int, default=30)
    encode_bench.add_argument("--precision", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    encode_bench.add_argument("--device", default="cuda")
    encode_bench.add_argument("--normalize", action="store_true", help="Normalize image features when computed")
    encode_bench.add_argument(
        "--compute-image-feat",
        action="store_true",
        help="Include encoder head image features in the benchmarked encode path",
    )
    _add_checkpoint_loading_args(encode_bench)
    _add_dense_runtime_args(encode_bench)
    _add_temporal_override_args(encode_bench)
    encode_bench.add_argument("--json-output", type=Path, default=None)

    bench = subparsers.add_parser("benchmark-decode", help="Benchmark sparse decode on a fixed latent payload")
    bench.add_argument("--config", required=True, help="Tokenizer experiment config path")
    bench.add_argument("--checkpoint", required=True, help="Tokenizer checkpoint path")
    bench.add_argument("--latent-path", required=True, type=Path, help="Saved latent payload path")
    bench.add_argument("--warmup-runs", type=int, default=10)
    bench.add_argument("--runs", type=int, default=30)
    bench.add_argument("--precision", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    bench.add_argument("--device", default="cuda")
    _add_checkpoint_loading_args(bench)
    _add_dense_runtime_args(bench)
    _add_temporal_override_args(bench)
    bench.add_argument("--json-output", type=Path, default=None)

    profile = subparsers.add_parser("profile-decode", help="Capture a profiler trace for sparse decode")
    profile.add_argument("--config", required=True, help="Tokenizer experiment config path")
    profile.add_argument("--checkpoint", required=True, help="Tokenizer checkpoint path")
    profile.add_argument("--latent-path", required=True, type=Path, help="Saved latent payload path")
    profile.add_argument("--output-dir", required=True, type=Path, help="Profiler trace output directory")
    profile.add_argument("--precision", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    profile.add_argument("--device", default="cuda")
    profile.add_argument("--wait-steps", type=int, default=3)
    profile.add_argument("--warmup-steps", type=int, default=2)
    profile.add_argument("--active-steps", type=int, default=5)
    _add_checkpoint_loading_args(profile)
    _add_dense_runtime_args(profile)
    _add_temporal_override_args(profile)
    profile.add_argument("--json-output", type=Path, default=None)

    encode_profile = subparsers.add_parser("profile-encode", help="Capture a profiler trace for sparse encode")
    encode_profile.add_argument("--config", required=True, help="Tokenizer experiment config path")
    encode_profile.add_argument("--checkpoint", required=True, help="Tokenizer checkpoint path")
    encode_profile.add_argument("--num-frames", type=int, default=1000)
    encode_profile.add_argument("--height", type=int, default=256)
    encode_profile.add_argument("--width", type=int, default=256)
    encode_profile.add_argument("--seed", type=int, default=42)
    encode_profile.add_argument("--output-dir", required=True, type=Path, help="Profiler trace output directory")
    encode_profile.add_argument("--precision", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    encode_profile.add_argument("--device", default="cuda")
    encode_profile.add_argument("--wait-steps", type=int, default=3)
    encode_profile.add_argument("--warmup-steps", type=int, default=2)
    encode_profile.add_argument("--active-steps", type=int, default=5)
    encode_profile.add_argument("--normalize", action="store_true", help="Normalize image features when computed")
    encode_profile.add_argument(
        "--compute-image-feat",
        action="store_true",
        help="Include encoder head image features in the profiled encode path",
    )
    _add_checkpoint_loading_args(encode_profile)
    _add_dense_runtime_args(encode_profile)
    _add_temporal_override_args(encode_profile)
    encode_profile.add_argument("--json-output", type=Path, default=None)

    return parser


def main() -> None:
    """Run the CLI."""
    parser = build_parser()
    args = parser.parse_args()
    device = torch.device(args.device)

    if device.type != "cuda":
        raise ValueError("This benchmark harness currently requires a CUDA device.")

    if getattr(args, "runtime", "sparse") == "sparse" and getattr(args, "compile_runtime", False):
        raise ValueError("Runtime compilation is only supported for --runtime dense.")
    if getattr(args, "runtime", "sparse") == "dense" and getattr(args, "compute_image_feat", False):
        raise ValueError("Dense runtime benchmarks currently do not support --compute-image-feat.")
    if getattr(args, "runtime", "sparse") == "dense" and getattr(args, "normalize", False):
        raise ValueError("Dense runtime benchmarks currently do not support --normalize.")

    if args.command == "prepare-latent":
        result = prepare_fixed_latent(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            output_path=args.output,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            seed=args.seed,
            precision=args.precision,
            device=device,
            checkpoint_cache_dir=args.checkpoint_cache_dir,
            checkpoint_credential=args.checkpoint_credential,
            encoder_batch_frames=args.encoder_batch_frames,
            decoder_window_frames=args.decoder_window_frames,
            decoder_stride_frames=args.decoder_stride_frames,
            decoder_cache_frames=args.decoder_cache_frames,
        )
    elif args.command == "benchmark-encode":
        if args.runtime == "sparse":
            result = benchmark_encode_sparse(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                seed=args.seed,
                warmup_runs=args.warmup_runs,
                runs=args.runs,
                precision=args.precision,
                device=device,
                normalize=args.normalize,
                compute_image_feat=args.compute_image_feat,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
        else:
            result = benchmark_encode_dense(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                seed=args.seed,
                warmup_runs=args.warmup_runs,
                runs=args.runs,
                precision=args.precision,
                device=device,
                dense_backend=args.dense_backend,
                compile_runtime=args.compile_runtime,
                compile_fullgraph=args.compile_fullgraph,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
    elif args.command == "benchmark-decode":
        if args.runtime == "sparse":
            result = benchmark_decode_sparse(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                latent_path=args.latent_path,
                warmup_runs=args.warmup_runs,
                runs=args.runs,
                precision=args.precision,
                device=device,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
        else:
            result = benchmark_decode_dense(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                latent_path=args.latent_path,
                warmup_runs=args.warmup_runs,
                runs=args.runs,
                precision=args.precision,
                device=device,
                dense_backend=args.dense_backend,
                compile_runtime=args.compile_runtime,
                compile_fullgraph=args.compile_fullgraph,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
    elif args.command == "profile-encode":
        if args.runtime == "sparse":
            result = profile_encode_sparse(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                seed=args.seed,
                precision=args.precision,
                device=device,
                output_dir=args.output_dir,
                wait_steps=args.wait_steps,
                warmup_steps=args.warmup_steps,
                active_steps=args.active_steps,
                normalize=args.normalize,
                compute_image_feat=args.compute_image_feat,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
        else:
            result = profile_encode_dense(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                seed=args.seed,
                precision=args.precision,
                device=device,
                output_dir=args.output_dir,
                wait_steps=args.wait_steps,
                warmup_steps=args.warmup_steps,
                active_steps=args.active_steps,
                dense_backend=args.dense_backend,
                compile_runtime=args.compile_runtime,
                compile_fullgraph=args.compile_fullgraph,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
    elif args.command == "profile-decode":
        if args.runtime == "sparse":
            result = profile_decode_sparse(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                latent_path=args.latent_path,
                precision=args.precision,
                device=device,
                output_dir=args.output_dir,
                wait_steps=args.wait_steps,
                warmup_steps=args.warmup_steps,
                active_steps=args.active_steps,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
        else:
            result = profile_decode_dense(
                config_path=args.config,
                checkpoint_path=args.checkpoint,
                latent_path=args.latent_path,
                precision=args.precision,
                device=device,
                output_dir=args.output_dir,
                wait_steps=args.wait_steps,
                warmup_steps=args.warmup_steps,
                active_steps=args.active_steps,
                dense_backend=args.dense_backend,
                compile_runtime=args.compile_runtime,
                compile_fullgraph=args.compile_fullgraph,
                checkpoint_cache_dir=args.checkpoint_cache_dir,
                checkpoint_credential=args.checkpoint_credential,
                encoder_batch_frames=args.encoder_batch_frames,
                decoder_window_frames=args.decoder_window_frames,
                decoder_stride_frames=args.decoder_stride_frames,
                decoder_cache_frames=args.decoder_cache_frames,
            )
    else:
        raise AssertionError(f"Unhandled command: {args.command}")

    print(json.dumps(result, indent=2, sort_keys=True))
    _write_json_if_requested(result, args.json_output)


if __name__ == "__main__":
    main()
