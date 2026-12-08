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

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from torchvision import utils as tv_utils

from cosmos_framework.data.tokenizer.visual.task_types import TaskFamily, task_type_is
from cosmos_framework.evaluation.tokenizer.latent_metrics import compute_video_correlation_decay_slope
from cosmos_framework.evaluation.tokenizer.model_runners import (
    DCAE4x32x32EvalRunner,
    DenseEvalRunner,
    KVAEEvalRunner,
    MiniMaxH3EvalRunner,
    Wan2pt2EvalRunner,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    _DTYPE_MAP,
    DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
    DEFAULT_VIDEO_PIXEL_TRIM,
    Any,
    build_model_phase_speed_results,
    dist,
    get_deterministic_eval_latent,
    logging,
    math,
    os,
    time,
    torch,
    tqdm,
)
from cosmos_framework.evaluation.tokenizer.visual.protocol import TOKENBENCH_RFVD_MAX_FRAMES
from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import (
    cat_with_bounded_inputs,
    stack_with_bounded_inputs,
)

_DENSE_EVAL_COMPILE_KWARGS = {
    "backend": "inductor",
    "mode": None,
    "dynamic": True,
}
_TOKENBENCH_SPEED_WARMUP_BATCHES = 1
_DENSE_LARGE_MEMORY_THRESHOLD_BYTES = 160 * 1024**3
_DENSE_DEFAULT_CHUNK_BATCH_SIZE = 4
_DENSE_LARGE_MEMORY_CHUNK_BATCH_SIZE = 16
_UNIAE_CDS_DMAX = 8


def _compute_cds_batch(model: DenseEvalRunner, encoded: Any) -> tuple[torch.Tensor | None, int]:
    """Compute CDS for a runner-provided latent and return its frame count."""
    latent = model.get_cds_latent(encoded)  # [B,C,T,H,W] | None
    if latent is None:
        return None, 0
    dmax = model.cds_dmax
    if isinstance(dmax, bool) or not isinstance(dmax, int) or dmax <= 0:
        raise ValueError(f"CDS dmax must be a positive integer when a latent is exposed, got {dmax!r}.")
    scores = compute_video_correlation_decay_slope(latent, dmax=dmax)  # [B]
    return scores, int(latent.shape[0] * latent.shape[2])


def _compute_dense_tokenbench_frame_cds(
    model: DenseEvalRunner,
    videos: list[torch.Tensor],  # [[T,C,H,W], ...]
    frame_batch_size: int = _DENSE_DEFAULT_CHUNK_BATCH_SIZE,
) -> tuple[float, int, int]:
    """Compute TokenBench CDS by encoding every source frame independently."""
    if frame_batch_size <= 0:
        raise ValueError(f"frame_batch_size must be positive, got {frame_batch_size}.")

    cds_sum = 0.0
    source_frame_count = 0
    latent_frame_count = 0
    for video in videos:
        if video.ndim != 4:
            raise ValueError(f"Expected TokenBench video with shape [T,C,H,W], got {tuple(video.shape)}.")
        for start_frame in range(0, int(video.shape[0]), frame_batch_size):
            frame_media = video[start_frame : start_frame + frame_batch_size].unsqueeze(2).contiguous()  # [F,C,1,H,W]
            encoded = model.encode(frame_media)
            scores, batch_latent_frames = _compute_cds_batch(model, encoded)  # [F] | None, scalar
            if scores is None:
                continue
            cds_sum += float(scores.sum().item())
            source_frame_count += int(scores.shape[0])
            latent_frame_count += batch_latent_frames
    return cds_sum, source_frame_count, latent_frame_count


def _channels_last_latent_to_cds_grid(latent: torch.Tensor) -> torch.Tensor:
    """Convert a dense UniAE latent to the channels-first CDS layout."""
    if latent.ndim != 5:
        raise ValueError(f"Expected dense UniAE latent with shape [B,T,H,W,C], got {tuple(latent.shape)}.")
    return latent.permute(0, 4, 1, 2, 3).contiguous()  # [B,C,T,H,W]


def _sparse_latent_to_cds_grid(latent: Any) -> torch.Tensor:
    """Densify one uniform sparse UniAE latent into the channels-first CDS layout."""
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
        sparse_to_batched_tensor,
    )

    latent_channels = int(latent.feats.shape[-1])
    dense_latent = sparse_to_batched_tensor(  # [B,T,C,H,W] | None
        latent,
        patch_size=(1, 1, 1),
        task_type="video_rec",
        channels=latent_channels,
    )
    if dense_latent is None:
        raise ValueError("CDS requires a uniform UniAE latent grid that can be densified.")
    return dense_latent.permute(0, 2, 1, 3, 4).contiguous()  # [B,C,T,H,W]


class _UniAECDSBatchAccumulator:
    """Accumulate chunked UniAE CDS into one latent-frame-weighted score per video."""

    _weighted_score_sums: dict[int, torch.Tensor]
    _latent_frame_counts: dict[int, int]

    def __init__(self) -> None:
        self._weighted_score_sums = {}
        self._latent_frame_counts = {}

    def observe(self, latent: torch.Tensor, sample_indices: list[int] | None = None) -> None:  # latent: [B,C,T,H,W]
        """Add one full-batch or chunk-batch latent grid."""
        if latent.ndim != 5:
            raise ValueError(f"Expected UniAE CDS latent with shape [B,C,T,H,W], got {tuple(latent.shape)}.")
        latent_batch_size = int(latent.shape[0])
        resolved_indices = list(range(latent_batch_size)) if sample_indices is None else sample_indices
        if len(resolved_indices) != latent_batch_size:
            raise ValueError(
                f"UniAE CDS received {len(resolved_indices)} sample indices for latent batch size {latent_batch_size}."
            )
        latent_frame_count = int(latent.shape[2])
        scores = compute_video_correlation_decay_slope(latent, dmax=_UNIAE_CDS_DMAX)  # [B]
        for latent_index, sample_index in enumerate(resolved_indices):
            weighted_score = scores[latent_index] * latent_frame_count  # []
            if sample_index in self._weighted_score_sums:
                self._weighted_score_sums[sample_index] = self._weighted_score_sums[sample_index] + weighted_score  # []
            else:
                self._weighted_score_sums[sample_index] = weighted_score
            self._latent_frame_counts[sample_index] = (
                self._latent_frame_counts.get(sample_index, 0) + latent_frame_count
            )

    def finalize(self, batch_size: int) -> tuple[torch.Tensor, int]:
        """Return one CDS score per original sample and the observed latent-frame count."""
        missing_indices = [
            sample_index for sample_index in range(batch_size) if sample_index not in self._weighted_score_sums
        ]
        if missing_indices:
            raise RuntimeError(f"UniAE CDS did not observe latents for batch sample indices {missing_indices}.")
        scores = torch.stack(  # [B]
            [
                self._weighted_score_sums[sample_index] / self._latent_frame_counts[sample_index]
                for sample_index in range(batch_size)
            ]
        )
        return scores, sum(self._latent_frame_counts.values())


def get_tokenbench_total_batches(max_batches: int | None, speed_only: bool) -> int | None:
    """Convert the requested measured batch count into the total batches to process."""
    if max_batches is None:
        return None
    if speed_only:
        return max_batches + _TOKENBENCH_SPEED_WARMUP_BATCHES
    return max_batches


def _resolve_dense_runtime_backend(inference_backend: str) -> str:
    """Map one CLI backend choice to the dense runtime backend name."""
    if inference_backend == "dense_varlen":
        return "varlen"
    if inference_backend == "dense_batched":
        return "batched"
    raise ValueError(f"Dense runtime is not available for backend={inference_backend!r}.")


def resolve_uniae_inference_backend(model: Any, inference_backend: str) -> str:
    """Resolve the automatic UniAE backend without changing its inference contract."""
    if inference_backend != "auto":
        return inference_backend

    from cosmos_framework.inference.optimization.tokenizer.dense_runtime import DenseAutoencoderRuntime

    incompatibility = DenseAutoencoderRuntime.get_autoencoder_incompatibility(getattr(model, "network", None))
    if incompatibility is not None:
        logging.warning(f"Falling back to sparse UniAE inference: {incompatibility}")
        return "sparse"
    return "dense_batched"


def _build_dense_eval_runtime(
    model: Any,
    inference_backend: str,
    compile_runtime: bool = False,
    compile_fullgraph: bool = False,
    compile_target: str = "all",
) -> Any | None:
    """Build the dense runtime wrapper for offline evaluation when requested."""
    inference_backend = resolve_uniae_inference_backend(model, inference_backend)
    if inference_backend == "sparse":
        return None

    from cosmos_framework.inference.optimization.tokenizer.dense_runtime import DenseAutoencoderRuntime

    dense_backend = _resolve_dense_runtime_backend(inference_backend)
    encoder_chunk_size = int(getattr(model.network, "num_sample_frames_batch_size", 16))
    try:
        dense_runtime = DenseAutoencoderRuntime.from_autoencoder(
            model.network,
            backend=dense_backend,
            chunk_size=encoder_chunk_size,
            video_temporal_mode="native",
        ).eval()
    except Exception as exc:
        raise ValueError(
            f"Failed to initialize offline dense evaluation with backend={inference_backend!r}: {exc}"
        ) from exc

    if compile_runtime:
        if dense_backend != "batched":
            raise ValueError("--compile_dense_runtime is only supported with --inference_backend=dense_batched.")
        if not hasattr(torch, "compile"):
            raise ValueError("torch.compile is required for --compile_dense_runtime.")
        dense_runtime = _CompiledDenseEvalRuntime(
            dense_runtime,
            fullgraph=compile_fullgraph,
            compile_target=compile_target,
        )

    return dense_runtime


def _should_compute_tokenbench_rfvd(
    fvd_metric: Any | None,
    *,
    local_video_count: int,
    device: torch.device,
    world_size: int,
) -> bool:
    """Return whether every rank can safely enter TokenBench rFVD compute."""
    if fvd_metric is None:
        return False

    ensure_initialized = getattr(fvd_metric, "ensure_initialized", None)
    metric_available = bool(ensure_initialized()) if callable(ensure_initialized) else True
    fvd_status = torch.tensor(
        [1 if metric_available else 0, int(local_video_count)], device=device, dtype=torch.int64
    )  # [2]
    if world_size > 1:
        dist.all_reduce(fvd_status, op=dist.ReduceOp.SUM)

    available_rank_count = int(fvd_status[0].item())
    global_video_count = int(fvd_status[1].item())
    if available_rank_count != world_size:
        if available_rank_count > 0:
            logging.warning(
                "Skipping TokenBench rFVD because the FVD metric was not available on every rank "
                f"({available_rank_count}/{world_size} ranks available)."
            )
        return False
    if global_video_count < 2:
        logging.warning(
            f"Skipping TokenBench rFVD because at least two videos are required globally, got {global_video_count}."
        )
        return False
    return True


class _CompiledDenseEvalRuntime:
    """Delegate wrapper that compiles the dense runtime hot calls used by offline eval."""

    _dense_runtime: Any
    encode_moments: Any
    decode: Any
    _decode_latent_chunk: Any
    compile_fullgraph: bool
    compile_target: str

    def __init__(self, dense_runtime: Any, fullgraph: bool, compile_target: str) -> None:
        if compile_target not in {"all", "encoder", "decoder"}:
            raise ValueError(f"Unsupported dense runtime compile target: {compile_target!r}.")
        self._dense_runtime = dense_runtime
        self.encode_moments = (
            torch.compile(dense_runtime.encode_moments, fullgraph=fullgraph, **_DENSE_EVAL_COMPILE_KWARGS)
            if compile_target in {"all", "encoder"}
            else dense_runtime.encode_moments
        )
        self.decode = (
            torch.compile(dense_runtime.decode, fullgraph=fullgraph, **_DENSE_EVAL_COMPILE_KWARGS)
            if compile_target in {"all", "decoder"}
            else dense_runtime.decode
        )
        self._decode_latent_chunk = (
            torch.compile(dense_runtime._decode_latent_chunk, fullgraph=fullgraph, **_DENSE_EVAL_COMPILE_KWARGS)
            if compile_target in {"all", "decoder"}
            else dense_runtime._decode_latent_chunk
        )
        self.compile_fullgraph = fullgraph
        self.compile_target = compile_target

    def __getattr__(self, name: str) -> Any:
        """Forward non-compiled attributes/properties to the wrapped dense runtime."""
        if name == "_dense_runtime":
            raise AttributeError(name)
        return getattr(self._dense_runtime, name)

    def eval(self) -> "_CompiledDenseEvalRuntime":
        """Preserve the DenseAutoencoderRuntime eval-style API."""
        self._dense_runtime.eval()
        return self


def _get_dense_boundary_chunk_batch_size(device: torch.device) -> int:
    """Return the maximum same-shape boundary chunks to reconstruct together."""
    raw_value = os.environ.get("TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE")
    if raw_value is None:
        if device.type == "cuda":
            total_memory = torch.cuda.get_device_properties(device).total_memory
            if total_memory >= _DENSE_LARGE_MEMORY_THRESHOLD_BYTES:
                return _DENSE_LARGE_MEMORY_CHUNK_BATCH_SIZE
        return _DENSE_DEFAULT_CHUNK_BATCH_SIZE

    try:
        chunk_batch_size = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE must be a positive integer, got {raw_value!r}."
        ) from exc
    if chunk_batch_size <= 0:
        raise ValueError(f"TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE must be a positive integer, got {chunk_batch_size}.")
    return chunk_batch_size


def _new_model_timing_stats() -> dict[str, float]:
    """Create model-only encode/decode timing accumulators."""
    return {
        "model_encode_seconds": 0.0,
        "model_decode_seconds": 0.0,
        "model_total_seconds": 0.0,
    }


def _synchronize_timing_device(device: torch.device) -> None:
    """Synchronize asynchronous device work before sampling wall time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_model_call(
    model_timing: dict[str, float] | None,
    phase: str,
    device: torch.device,
    fn: Any,
) -> Any:
    """Run one model call and accumulate synchronized phase time."""
    if model_timing is None:
        return fn()

    _synchronize_timing_device(device)
    start_time = time.perf_counter()
    result = fn()
    _synchronize_timing_device(device)
    elapsed_seconds = time.perf_counter() - start_time
    if phase == "encode":
        model_timing["model_encode_seconds"] += elapsed_seconds
    elif phase == "decode":
        model_timing["model_decode_seconds"] += elapsed_seconds
    else:
        raise ValueError(f"Unsupported model timing phase: {phase!r}")
    model_timing["model_total_seconds"] += elapsed_seconds
    return result


def _reduce_model_timing_stats(
    model_timing: dict[str, float],
    device: torch.device,
    world_size: int,
) -> dict[str, float]:
    """Reduce per-rank model timings to distributed critical-path timings."""
    if world_size <= 1:
        return dict(model_timing)

    timing_tensor = torch.tensor(
        [
            float(model_timing["model_encode_seconds"]),
            float(model_timing["model_decode_seconds"]),
            float(model_timing["model_total_seconds"]),
        ],
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(timing_tensor, op=dist.ReduceOp.MAX)
    encode_seconds, decode_seconds, total_seconds = timing_tensor.tolist()
    return {
        "model_encode_seconds": float(encode_seconds),
        "model_decode_seconds": float(decode_seconds),
        "model_total_seconds": float(total_seconds),
    }


def _reduce_video_sample_counts(
    *,
    video_count: int,
    frame_count: int,
    device: torch.device,
    world_size: int,
) -> tuple[int, int]:
    """Sum measured video and frame counts across distributed ranks."""
    if world_size <= 1:
        return video_count, frame_count

    count_tensor = torch.tensor([video_count, frame_count], device=device, dtype=torch.int64)
    dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
    reduced_video_count, reduced_frame_count = count_tensor.tolist()
    return int(reduced_video_count), int(reduced_frame_count)


def _count_video_frames(videos: list[torch.Tensor]) -> int:
    """Count frames in a list of videos shaped ``[T,C,H,W]``."""
    return sum(int(video.shape[0]) for video in videos)


def _sparse_input_to_dense_media(
    sparse_input: Any,
    patch_size: tuple[int, int, int],
    task_type: str,
) -> torch.Tensor:
    """Convert a uniform sparse eval batch into dense `[B,T,H,W,C]` media."""
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
        sparse_to_batched_tensor,
    )

    dense_task_type = "video_rec" if task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION) else task_type
    dense_batched = sparse_to_batched_tensor(  # [B,T,C,H,W] | None
        sparse_input,
        patch_size=patch_size,
        task_type=dense_task_type,
        channels=3,
    )
    if dense_batched is None:
        raise ValueError(
            "Offline dense evaluation requires a uniform sparse batch that can be converted to a dense tensor."
        )
    return dense_batched.permute(0, 1, 3, 4, 2).contiguous()  # [B,T,H,W,C]


def _dense_media_to_eval_list(media: torch.Tensor, task_type: str) -> list[torch.Tensor]:
    """Convert dense `[B,T,H,W,C]` media into eval lists used by current metrics."""
    media_channels_first = media.permute(0, 1, 4, 2, 3).contiguous()  # [B,T,C,H,W]
    if task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION):
        return [sample[0].contiguous() for sample in media_channels_first]  # [[C,H,W], ...]
    return [sample.contiguous() for sample in media_channels_first]  # [[T,C,H,W], ...]


def _get_deterministic_dense_eval_latent(dense_moments: torch.Tensor) -> torch.Tensor:
    """Return the dense posterior mode from `[mean, logvar]` channels-last moments."""
    mean, _ = torch.chunk(dense_moments, 2, dim=-1)  # [B,Tp,Hp,Wp,C], [B,Tp,Hp,Wp,C]
    return mean.contiguous()  # [B,Tp,Hp,Wp,C]


def _apply_dense_eval_quantizer(
    model: Any,
    dense_latent: torch.Tensor,
    model_timing: dict[str, float] | None = None,
) -> torch.Tensor:
    """Apply the tokenizer quantizer to one dense latent grid."""
    quantizer = model.network.quantizer
    quantizer_dim = int(getattr(model.network, "quantizer_feature_dim", dense_latent.shape[-1]))
    dense_quantizer_input = dense_latent[..., :quantizer_dim].contiguous()  # [B,Tp,Hp,Wp,Cq]
    dense_quantizer_input_flat = dense_quantizer_input.reshape(-1, dense_quantizer_input.shape[-1])  # [N,Cq]
    quantized_flat, _, _ = _timed_model_call(
        model_timing,
        "encode",
        dense_quantizer_input_flat.device,
        lambda: quantizer(dense_quantizer_input_flat),
    )  # [N,Cz]
    quantized_latent = quantized_flat.reshape(
        *dense_quantizer_input.shape[:-1], quantized_flat.shape[-1]
    )  # [B,Tp,Hp,Wp,Cz]
    return quantized_latent.contiguous()  # [B,Tp,Hp,Wp,Cz]


def _decode_known_channels_last_dense_latent(
    dense_runtime: Any,
    dense_latent: torch.Tensor,
    model_timing: dict[str, float] | None = None,
) -> torch.Tensor:
    """Decode one channels-last dense latent grid without layout inference."""
    if dense_latent.ndim != 5:
        raise ValueError(
            "Offline dense evaluation expects channels-last dense latents with shape [B,Tp,Hp,Wp,C], "
            f"got {tuple(dense_latent.shape)}."
        )

    if int(dense_runtime.decoder_cache_spec.patch_frames) != 0:
        raise NotImplementedError("Offline dense evaluation does not support decoder KV cache.")

    chunk_patch_frames = int(dense_runtime.decoder_window_spec.patch_frames)
    if chunk_patch_frames <= 0:
        raise ValueError(f"decoder_window_spec.patch_frames must be positive, got {chunk_patch_frames}.")

    temporal_patches = int(dense_latent.shape[1])
    decoded_chunks: list[torch.Tensor] = []
    for start_patch in range(0, temporal_patches, chunk_patch_frames):
        end_patch = min(start_patch + chunk_patch_frames, temporal_patches)
        latent_chunk = dense_latent[:, start_patch:end_patch].contiguous()  # [B,Tp_chunk,Hp,Wp,C]
        decoded_chunk = _timed_model_call(
            model_timing,
            "decode",
            latent_chunk.device,
            lambda: dense_runtime._decode_latent_chunk(latent_chunk),
        )  # [B,T_chunk,H,W,C]
        decoded_chunks.append(decoded_chunk)
    return cat_with_bounded_inputs(decoded_chunks, dim=1).contiguous()  # [B,T,H,W,C]


def _reconstruct_uniae_dense_media(
    model: Any,
    dense_runtime: Any | None,
    dense_input: torch.Tensor,
    model_timing: dict[str, float] | None = None,
    cds_observer: Callable[[torch.Tensor, list[int] | None], None] | None = None,
) -> torch.Tensor:
    """Run UniAE reconstruction for dense media and return dense ``[B,T,H,W,C]`` output."""
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
        batch_tensor_to_sparse,
        sparse_to_batched_tensor,
    )

    if dense_runtime is None:
        x = batch_tensor_to_sparse(dense_input, tuple(model.network.patch_size))  # SparseTensor
        z, _, _ = _timed_model_call(
            model_timing,
            "encode",
            dense_input.device,
            lambda: model.network.encode(x, normalize=True),
        )
        latent = get_deterministic_eval_latent(z)

        if getattr(model.network, "use_quantizer", False):
            quantizer = model.network.quantizer
            quantizer_dim = int(getattr(model.network, "quantizer_feature_dim", 32))
            quantizer_input = z.feats[:, :quantizer_dim]  # [N,Cq]
            quantized, _, _ = _timed_model_call(
                model_timing,
                "encode",
                quantizer_input.device,
                lambda: quantizer(quantizer_input),
            )  # [N,Cq]
            latent = latent.replace(quantized)

        if cds_observer is not None:
            cds_observer(_sparse_latent_to_cds_grid(latent), None)

        reconstruction = _timed_model_call(
            model_timing,
            "decode",
            dense_input.device,
            lambda: model.network.decode(latent, training=False),
        ).sample  # SparseTensor
        reconstruction_batched = sparse_to_batched_tensor(
            reconstruction,
            tuple(model.network.patch_size),
            task_type="video_rec",
            channels=3,
        )
        if reconstruction_batched is None:
            raise ValueError("Failed to densify UniAE reconstruction for boundary-padded evaluation.")
        return reconstruction_batched.permute(0, 1, 3, 4, 2).contiguous()  # [B,T,H,W,C]

    dense_moments = _timed_model_call(
        model_timing,
        "encode",
        dense_input.device,
        lambda: dense_runtime.encode_moments(dense_input),
    )  # [B,Tp,Hp,Wp,2C]
    dense_latent = _get_deterministic_dense_eval_latent(dense_moments)  # [B,Tp,Hp,Wp,C]

    if getattr(model.network, "use_quantizer", False):
        dense_latent = _apply_dense_eval_quantizer(model, dense_latent, model_timing)  # [B,Tp,Hp,Wp,Cq]

    if cds_observer is not None:
        cds_observer(_channels_last_latent_to_cds_grid(dense_latent), None)

    expected_latent_channels = int(model.network.latent_channels)
    if dense_latent.shape[-1] != expected_latent_channels:
        raise ValueError(
            "Offline dense evaluation requires the dense latent channel count to match "
            f"latent_channels={expected_latent_channels}, got {dense_latent.shape[-1]}."
        )

    return _decode_known_channels_last_dense_latent(dense_runtime, dense_latent, model_timing)  # [B,T,H,W,C]


def _get_video_content_chunk_size(
    model: Any,
    dense_runtime: Any | None,
    encode_chunk_size_before_padding: int,
    pad_frames: int,
) -> int:
    """Resolve the content chunk size used before adding repeated boundary frames."""
    if encode_chunk_size_before_padding > 0:
        return int(encode_chunk_size_before_padding)
    if dense_runtime is not None:
        encoder_chunk_spec = getattr(dense_runtime, "encoder_chunk_spec", None)
        raw_frames = getattr(encoder_chunk_spec, "raw_frames", None)
        if raw_frames is not None:
            return int(raw_frames) - 2 * pad_frames
    network_raw_frames = getattr(model.network, "num_sample_frames_batch_size", None)
    if network_raw_frames is not None:
        return int(network_raw_frames) - 2 * pad_frames
    return 160 - 2 * pad_frames


def _decode_sparse_eval_latent_to_dense_media(
    model: Any,
    latent: Any,
    model_timing: dict[str, float] | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Decode one sparse latent and return dense media in ``[B,T,H,W,C]`` layout."""
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import (
        sparse_to_batched_tensor,
    )

    timing_device = device if device is not None else latent.feats.device
    reconstruction = _timed_model_call(
        model_timing,
        "decode",
        timing_device,
        lambda: model.network.decode(latent, training=False),
    ).sample  # SparseTensor
    reconstruction_batched = sparse_to_batched_tensor(
        reconstruction,
        tuple(model.network.patch_size),
        task_type="video_rec",
        channels=3,
    )
    if reconstruction_batched is None:
        raise ValueError("Failed to densify UniAE reconstruction for boundary-padded video evaluation.")
    return reconstruction_batched.permute(0, 1, 3, 4, 2).contiguous()  # [B,T,H,W,C]


def _encode_sparse_eval_latent_from_dense_media(
    model: Any,
    dense_input: torch.Tensor,
    model_timing: dict[str, float] | None = None,
) -> Any:
    """Encode dense media through the sparse UniAE path and return deterministic eval latents."""
    _moments, latent = _encode_sparse_eval_moments_and_latent_from_dense_media(
        model,
        dense_input,
        model_timing,
    )
    return latent


def _encode_sparse_eval_moments_and_latent_from_dense_media(
    model: Any,
    dense_input: torch.Tensor,
    model_timing: dict[str, float] | None = None,
) -> tuple[Any, Any]:
    """Encode dense media and retain both posterior moments and deterministic latents."""
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import batch_tensor_to_sparse

    x = batch_tensor_to_sparse(dense_input, tuple(model.network.patch_size))  # SparseTensor
    moments, _, _ = _timed_model_call(
        model_timing,
        "encode",
        dense_input.device,
        lambda: model.network.encode(x, normalize=True),
    )
    latent = get_deterministic_eval_latent(moments)

    if getattr(model.network, "use_quantizer", False):
        quantizer = model.network.quantizer
        quantizer_dim = int(getattr(model.network, "quantizer_feature_dim", 32))
        quantizer_input = moments.feats[:, :quantizer_dim]  # [N,Cq]
        quantized, _, _ = _timed_model_call(
            model_timing,
            "encode",
            quantizer_input.device,
            lambda: quantizer(quantizer_input),
        )  # [N,Cq]
        latent = latent.replace(quantized)

    return moments, latent


def _encode_dense_eval_latent_from_dense_media(
    model: Any,
    dense_runtime: Any,
    dense_input: torch.Tensor,
    chunk_raw_frames: int | None,
    model_timing: dict[str, float] | None = None,
) -> torch.Tensor:
    """Encode dense media through the dense UniAE runtime and return deterministic eval latents."""
    dense_moments = _timed_model_call(
        model_timing,
        "encode",
        dense_input.device,
        lambda: dense_runtime.encode_moments(dense_input, chunk_raw_frames=chunk_raw_frames),
    )  # [B,Tp,Hp,Wp,2C]
    dense_latent = _get_deterministic_dense_eval_latent(dense_moments)  # [B,Tp,Hp,Wp,C]

    if getattr(model.network, "use_quantizer", False):
        dense_latent = _apply_dense_eval_quantizer(model, dense_latent, model_timing)  # [B,Tp,Hp,Wp,Cq]

    return dense_latent


def _compute_uniae_tokenbench_frame_cds(
    model: Any,
    dense_runtime: Any | None,
    videos: list[torch.Tensor],  # [[T,C,H,W], ...]
    frame_batch_size: int = _DENSE_DEFAULT_CHUNK_BATCH_SIZE,
) -> tuple[float, int, int]:
    """Compute UniAE TokenBench CDS from independently encoded source frames."""
    if frame_batch_size <= 0:
        raise ValueError(f"frame_batch_size must be positive, got {frame_batch_size}.")

    cds_sum = 0.0
    source_frame_count = 0
    latent_frame_count = 0
    for video in videos:
        if video.ndim != 4:
            raise ValueError(f"Expected TokenBench video with shape [T,C,H,W], got {tuple(video.shape)}.")
        for start_frame in range(0, int(video.shape[0]), frame_batch_size):
            frame_batch = video[start_frame : start_frame + frame_batch_size]  # [F,C,H,W]
            dense_input = frame_batch.permute(0, 2, 3, 1).unsqueeze(1).contiguous()  # [F,1,H,W,C]
            if dense_runtime is None:
                latent = _encode_sparse_eval_latent_from_dense_media(model, dense_input)
                latent_grid = _sparse_latent_to_cds_grid(latent)  # [F,Cz,Tz,Hz,Wz]
            else:
                dense_latent = _encode_dense_eval_latent_from_dense_media(
                    model,
                    dense_runtime,
                    dense_input,
                    chunk_raw_frames=None,
                )  # [F,Tz,Hz,Wz,Cz]
                latent_grid = _channels_last_latent_to_cds_grid(dense_latent)  # [F,Cz,Tz,Hz,Wz]
            scores = compute_video_correlation_decay_slope(latent_grid, dmax=_UNIAE_CDS_DMAX)  # [F]
            cds_sum += float(scores.sum().item())
            source_frame_count += int(scores.shape[0])
            latent_frame_count += int(latent_grid.shape[0] * latent_grid.shape[2])
    return cds_sum, source_frame_count, latent_frame_count


def _reconstruct_one_video_with_boundary_padding(
    *,
    model: Any,
    dense_runtime: Any | None,
    video: torch.Tensor,
    pad_frames: int,
    content_chunk_size: int,
    pixel_trim: bool,
    sample_index: int,
    model_timing: dict[str, float] | None = None,
    cds_observer: Callable[[torch.Tensor, list[int] | None], None] | None = None,
) -> torch.Tensor:
    """Reconstruct one ``[T,H,W,C]`` video using chunked repeated-frame boundary padding."""
    temporal_patch_size = int(model.network.patch_size[0])
    latents_per_boundary = pad_frames // temporal_patch_size
    reconstructed_chunks: list[torch.Tensor] = []

    for chunk_start in range(0, int(video.shape[0]), content_chunk_size):
        chunk_end = min(chunk_start + content_chunk_size, int(video.shape[0]))
        chunk = video[chunk_start:chunk_end]  # [t,H,W,C]
        t_chunk = int(chunk.shape[0])

        padded_chunk = _build_boundary_padded_video_chunk(
            chunk=chunk,
            pad_frames=pad_frames,
            temporal_patch_size=temporal_patch_size,
        )  # [T_pad,H,W,C]
        dense_chunk = padded_chunk.unsqueeze(0).contiguous()  # [1,T_pad,H,W,C]

        if dense_runtime is not None:
            dense_latent = _encode_dense_eval_latent_from_dense_media(
                model,
                dense_runtime,
                dense_chunk,
                chunk_raw_frames=int(padded_chunk.shape[0]),
                model_timing=model_timing,
            )  # [1,Tp,Hp,Wp,C]
            if pixel_trim:
                if cds_observer is not None:
                    cds_observer(_channels_last_latent_to_cds_grid(dense_latent), [sample_index])
                rec_padded = _decode_known_channels_last_dense_latent(
                    dense_runtime,
                    dense_latent,
                    model_timing,
                )  # [1,T_pad,H,W,C]
                rec_chunk = rec_padded[0, pad_frames : pad_frames + t_chunk]  # [t,H,W,C]
            else:
                latent_content = dense_latent[
                    :, latents_per_boundary : int(dense_latent.shape[1]) - latents_per_boundary
                ].contiguous()  # [1,Tp-2Pp,Hp,Wp,C]
                if cds_observer is not None:
                    cds_observer(_channels_last_latent_to_cds_grid(latent_content), [sample_index])
                rec_dense = _decode_known_channels_last_dense_latent(
                    dense_runtime,
                    latent_content,
                    model_timing,
                )  # [1,t,H,W,C]
                rec_chunk = rec_dense[0, :t_chunk]  # [t,H,W,C]
        elif pixel_trim:

            def observe_single_sample(
                latent_grid: torch.Tensor,  # [1,C,T,H,W]
                _sample_indices: list[int] | None,
            ) -> None:
                if cds_observer is not None:
                    cds_observer(latent_grid, [sample_index])

            rec_padded = _reconstruct_uniae_dense_media(
                model,
                None,
                dense_chunk,
                model_timing,
                observe_single_sample if cds_observer is not None else None,
            )  # [1,T_pad,H,W,C]
            rec_chunk = rec_padded[0, pad_frames : pad_frames + t_chunk]  # [t,H,W,C]
        else:
            latent = _encode_sparse_eval_latent_from_dense_media(model, dense_chunk, model_timing)
            t_padded_latents = int(padded_chunk.shape[0]) // temporal_patch_size
            t_col = latent.coords[:, 1]  # [N]
            keep = (t_col >= latents_per_boundary) & (t_col < t_padded_latents - latents_per_boundary)  # [N]
            trimmed_feats = latent.feats[keep]  # [N,C]
            trimmed_coords = latent.coords[keep].clone()  # [N,D]
            trimmed_coords[:, 1] = trimmed_coords[:, 1] - latents_per_boundary  # [N,D]
            trimmed_latent = latent.replace(trimmed_feats, coords=trimmed_coords)
            if cds_observer is not None:
                cds_observer(_sparse_latent_to_cds_grid(trimmed_latent), [sample_index])
            rec_dense = _decode_sparse_eval_latent_to_dense_media(
                model,
                trimmed_latent,
                model_timing,
                dense_chunk.device,
            )  # [1,t,H,W,C]
            rec_chunk = rec_dense[0, :t_chunk]  # [t,H,W,C]

        reconstructed_chunks.append(rec_chunk.contiguous())  # [t,H,W,C]

    return cat_with_bounded_inputs(reconstructed_chunks, dim=0).contiguous()  # [T,H,W,C]


def _build_boundary_padded_video_chunk(
    *,
    chunk: torch.Tensor,
    pad_frames: int,
    temporal_patch_size: int,
) -> torch.Tensor:
    """Pad one ``[t,H,W,C]`` chunk with repeated boundaries and patch-align the tail."""
    if int(chunk.shape[0]) <= 0:
        raise ValueError("Cannot boundary-pad an empty video chunk.")

    pre = chunk[0:1].expand(pad_frames, -1, -1, -1)  # [P,H,W,C]
    post = chunk[-1:].expand(pad_frames, -1, -1, -1)  # [P,H,W,C]
    padded_chunk = torch.cat([pre, chunk, post], dim=0).contiguous()  # [t+2P,H,W,C]
    extra_frames = (-int(padded_chunk.shape[0])) % temporal_patch_size
    if extra_frames > 0:
        tail = chunk[-1:].expand(extra_frames, -1, -1, -1)  # [E,H,W,C]
        padded_chunk = torch.cat([padded_chunk, tail], dim=0).contiguous()  # [T_pad,H,W,C]
    return padded_chunk


def _reconstruct_dense_video_with_boundary_padding(
    *,
    model: Any,
    dense_runtime: Any,
    dense_input: torch.Tensor,
    pad_frames: int,
    content_chunk_size: int,
    pixel_trim: bool,
    model_timing: dict[str, float] | None = None,
    cds_observer: Callable[[torch.Tensor, list[int] | None], None] | None = None,
) -> torch.Tensor:
    """Reconstruct dense ``[B,T,H,W,C]`` videos by batching same-shaped padded chunks."""
    temporal_patch_size = int(model.network.patch_size[0])
    latents_per_boundary = pad_frames // temporal_patch_size
    chunk_records: list[tuple[int, int, int, torch.Tensor]] = []
    grouped_record_indices: dict[tuple[int, ...], list[int]] = {}
    reconstructed_chunks_by_sample: list[list[torch.Tensor | None]] = [[] for _ in range(int(dense_input.shape[0]))]
    max_chunk_batch_size = _get_dense_boundary_chunk_batch_size(dense_input.device)

    for sample_idx in range(int(dense_input.shape[0])):
        video = dense_input[sample_idx]  # [T,H,W,C]
        for chunk_start in range(0, int(video.shape[0]), content_chunk_size):
            chunk_end = min(chunk_start + content_chunk_size, int(video.shape[0]))
            chunk = video[chunk_start:chunk_end]  # [t,H,W,C]
            t_chunk = int(chunk.shape[0])

            padded_chunk = _build_boundary_padded_video_chunk(
                chunk=chunk,
                pad_frames=pad_frames,
                temporal_patch_size=temporal_patch_size,
            )  # [T_pad,H,W,C]

            chunk_slot = len(reconstructed_chunks_by_sample[sample_idx])
            reconstructed_chunks_by_sample[sample_idx].append(None)
            record_index = len(chunk_records)
            chunk_records.append((sample_idx, chunk_slot, t_chunk, padded_chunk))
            group_key = tuple(int(dim) for dim in padded_chunk.shape)
            grouped_record_indices.setdefault(group_key, []).append(record_index)

    for shape_record_indices in grouped_record_indices.values():
        for group_start in range(0, len(shape_record_indices), max_chunk_batch_size):
            record_indices = shape_record_indices[group_start : group_start + max_chunk_batch_size]
            dense_chunk_batch = stack_with_bounded_inputs(
                [chunk_records[record_index][3] for record_index in record_indices],
                dim=0,
            ).contiguous()  # [G,T_pad,H,W,C]
            dense_latent = _encode_dense_eval_latent_from_dense_media(
                model,
                dense_runtime,
                dense_chunk_batch,
                chunk_raw_frames=int(dense_chunk_batch.shape[1]),
                model_timing=model_timing,
            )  # [G,Tp,Hp,Wp,C]
            sample_indices = [chunk_records[record_index][0] for record_index in record_indices]

            if pixel_trim:
                if cds_observer is not None:
                    cds_observer(_channels_last_latent_to_cds_grid(dense_latent), sample_indices)
                rec_padded = _decode_known_channels_last_dense_latent(
                    dense_runtime,
                    dense_latent,
                    model_timing,
                )  # [G,T_pad,H,W,C]
                for group_pos, record_index in enumerate(record_indices):
                    sample_idx, chunk_slot, t_record, _ = chunk_records[record_index]
                    reconstructed_chunks_by_sample[sample_idx][chunk_slot] = rec_padded[
                        group_pos,
                        pad_frames : pad_frames + t_record,
                    ].contiguous()  # [t,H,W,C]
            else:
                latent_content = dense_latent[
                    :, latents_per_boundary : int(dense_latent.shape[1]) - latents_per_boundary
                ].contiguous()  # [G,Tp_trim,Hp,Wp,C]
                if cds_observer is not None:
                    cds_observer(_channels_last_latent_to_cds_grid(latent_content), sample_indices)
                rec_dense = _decode_known_channels_last_dense_latent(
                    dense_runtime,
                    latent_content,
                    model_timing,
                )  # [G,t,H,W,C]
                for group_pos, record_index in enumerate(record_indices):
                    sample_idx, chunk_slot, t_record, _ = chunk_records[record_index]
                    reconstructed_chunks_by_sample[sample_idx][chunk_slot] = rec_dense[
                        group_pos,
                        :t_record,
                    ].contiguous()  # [t,H,W,C]

    rec_samples: list[torch.Tensor] = []
    for reconstructed_chunks in reconstructed_chunks_by_sample:
        sample_chunks: list[torch.Tensor] = []
        for chunk in reconstructed_chunks:
            if chunk is None:
                raise RuntimeError("Internal error: missing dense boundary-padded reconstruction chunk.")
            sample_chunks.append(chunk)  # [t,H,W,C]
        rec_sample = cat_with_bounded_inputs(sample_chunks, dim=0).contiguous()  # [T,H,W,C]
        rec_samples.append(rec_sample)  # [T,H,W,C]

    return stack_with_bounded_inputs(rec_samples, dim=0).contiguous()  # [B,T,H,W,C]


def _reconstruct_video_with_boundary_padding(
    *,
    model: Any,
    dense_runtime: Any | None,
    dense_input: torch.Tensor,
    pad_frames: int,
    encode_chunk_size_before_padding: int,
    pixel_trim: bool,
    model_timing: dict[str, float] | None = None,
    cds_observer: Callable[[torch.Tensor, list[int] | None], None] | None = None,
) -> torch.Tensor:
    """Reconstruct ``[B,T,H,W,C]`` video media with chunked repeated-frame boundary padding."""
    temporal_patch_size = int(model.network.patch_size[0])
    if pad_frames < 0:
        raise ValueError("pad_frames must be non-negative.")
    if pad_frames > 0 and not pixel_trim and pad_frames % temporal_patch_size != 0:
        raise ValueError(f"pad_frames must be divisible by {temporal_patch_size} when pixel_trim=False.")

    if pad_frames == 0:
        return _reconstruct_uniae_dense_media(
            model,
            dense_runtime,
            dense_input,
            model_timing,
            cds_observer,
        )  # [B,T,H,W,C]

    content_chunk_size = _get_video_content_chunk_size(
        model,
        dense_runtime,
        encode_chunk_size_before_padding,
        pad_frames,
    )
    if content_chunk_size <= 0:
        raise ValueError(f"content_chunk_size must be positive, got {content_chunk_size}.")
    if (content_chunk_size + 2 * pad_frames) % temporal_patch_size != 0:
        raise ValueError(
            f"content_chunk_size + 2 * pad_frames must be divisible by {temporal_patch_size}; "
            f"got {content_chunk_size} + 2 * {pad_frames}."
        )

    if dense_runtime is not None:
        return _reconstruct_dense_video_with_boundary_padding(
            model=model,
            dense_runtime=dense_runtime,
            dense_input=dense_input,
            pad_frames=pad_frames,
            content_chunk_size=content_chunk_size,
            pixel_trim=pixel_trim,
            model_timing=model_timing,
            cds_observer=cds_observer,
        )  # [B,T,H,W,C]

    rec_samples = [
        _reconstruct_one_video_with_boundary_padding(
            model=model,
            dense_runtime=dense_runtime,
            video=dense_input[sample_idx],
            pad_frames=pad_frames,
            content_chunk_size=content_chunk_size,
            pixel_trim=pixel_trim,
            sample_index=sample_idx,
            model_timing=model_timing,
            cds_observer=cds_observer,
        )
        for sample_idx in range(int(dense_input.shape[0]))
    ]
    return stack_with_bounded_inputs(rec_samples, dim=0).contiguous()  # [B,T,H,W,C]


def _reconstruct_video_with_boundary_padding_and_latent_variants(
    *,
    model: Any,
    dense_input: torch.Tensor,  # [1,T,H,W,C]
    pad_frames: int,
    encode_chunk_size_before_padding: int,
    pixel_trim: bool,
    latent_variant_builder: Callable[[Any, int], dict[str, Any]],
    latent_moments_observer: Callable[[Any, int], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Reconstruct one video and selected latent variants while sharing each encoder call."""
    if dense_input.ndim != 5 or int(dense_input.shape[0]) != 1:
        raise ValueError(
            "Latent-variant boundary reconstruction requires one video with shape [1,T,H,W,C], "
            f"got {tuple(dense_input.shape)}."
        )
    if pad_frames <= 0 or not pixel_trim:
        raise ValueError("Latent-variant boundary reconstruction requires positive pixel-trim boundary padding.")

    temporal_patch_size = int(model.network.patch_size[0])
    content_chunk_size = _get_video_content_chunk_size(
        model,
        None,
        encode_chunk_size_before_padding,
        pad_frames,
    )
    if content_chunk_size <= 0:
        raise ValueError(f"content_chunk_size must be positive, got {content_chunk_size}.")

    video = dense_input[0]  # [T,H,W,C]
    chunk_starts = list(range(0, int(video.shape[0]), content_chunk_size))
    selected_chunk_start = chunk_starts[len(chunk_starts) // 2]
    reconstructed_chunks: list[torch.Tensor] = []
    selected_target: torch.Tensor | None = None  # [1,t,H,W,C] | None
    selected_clean: torch.Tensor | None = None  # [1,t,H,W,C] | None
    selected_variants: dict[str, torch.Tensor] = {}

    for chunk_start in chunk_starts:
        chunk_end = min(chunk_start + content_chunk_size, int(video.shape[0]))
        chunk = video[chunk_start:chunk_end]  # [t,H,W,C]
        t_chunk = int(chunk.shape[0])
        padded_chunk = _build_boundary_padded_video_chunk(
            chunk=chunk,
            pad_frames=pad_frames,
            temporal_patch_size=temporal_patch_size,
        )  # [T_pad,H,W,C]
        dense_chunk = padded_chunk.unsqueeze(0).contiguous()  # [1,T_pad,H,W,C]
        moments, latent = _encode_sparse_eval_moments_and_latent_from_dense_media(
            model,
            dense_chunk,
        )  # [1,*S,2C], [1,*S,C]
        clean_padded = _decode_sparse_eval_latent_to_dense_media(
            model,
            latent,
            device=dense_chunk.device,
        )  # [1,T_pad,H,W,C]
        clean_chunk = clean_padded[:, pad_frames : pad_frames + t_chunk].contiguous()  # [1,t,H,W,C]
        reconstructed_chunks.append(clean_chunk[0])  # [t,H,W,C]

        if chunk_start != selected_chunk_start:
            continue
        if latent_moments_observer is not None:
            latent_moments_observer(moments, chunk_start)
        selected_target = chunk.unsqueeze(0).contiguous()  # [1,t,H,W,C]
        selected_clean = clean_chunk  # [1,t,H,W,C]
        latent_variants = latent_variant_builder(latent, chunk_start)
        for point_label, latent_variant in latent_variants.items():
            variant_padded = _decode_sparse_eval_latent_to_dense_media(
                model,
                latent_variant,
                device=dense_chunk.device,
            )  # [1,T_pad,H,W,C]
            selected_variants[point_label] = variant_padded[
                :, pad_frames : pad_frames + t_chunk
            ].contiguous()  # [1,t,H,W,C]

    if selected_target is None or selected_clean is None:
        raise RuntimeError("Failed to select a TokenBench robustness chunk.")
    reconstruction = cat_with_bounded_inputs(reconstructed_chunks, dim=0).unsqueeze(0).contiguous()  # [1,T,H,W,C]
    return reconstruction, selected_target, selected_clean, selected_variants


def _run_dense_eval_reconstruction(
    *,
    model: Any,
    dense_runtime: Any,
    feats: torch.Tensor,
    coords: torch.Tensor,
    task_type: str,
    model_timing: dict[str, float] | None = None,
    cds_observer: Callable[[torch.Tensor, list[int] | None], None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor] | None]:
    """Run offline reconstruction through the dense runtime and return eval lists."""
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor

    x_input = SparseTensor(feats=feats.clone(), coords=coords.clone())  # [N,C], [N,D]
    dense_input = _sparse_input_to_dense_media(x_input, tuple(model.network.patch_size), task_type)  # [B,T,H,W,C]
    dense_reconstruction = _reconstruct_uniae_dense_media(
        model,
        dense_runtime,
        dense_input,
        model_timing,
        cds_observer,
    )  # [B,T,H,W,C]
    original_list = _dense_media_to_eval_list(dense_input, task_type)  # [[C,H,W]|[T,C,H,W], ...]
    reconstructed_list = _dense_media_to_eval_list(dense_reconstruction, task_type)  # [[C,H,W]|[T,C,H,W], ...]
    return original_list, reconstructed_list, None


def _batched_dense_media_to_eval_list(media: torch.Tensor, task_type: str) -> list[torch.Tensor]:
    """Convert batched dense ``[B,C,T,H,W]`` media into eval lists."""
    if media.ndim != 5:
        raise ValueError(f"Expected dense media with shape [B,C,T,H,W], got {tuple(media.shape)}.")
    if task_type_is(task_type, TaskFamily.IMAGE_RECONSTRUCTION):
        return [sample[:, 0].contiguous() for sample in media]  # [[C,H,W], ...]
    return [sample.permute(1, 0, 2, 3).contiguous() for sample in media]  # [[T,C,H,W], ...]


@torch.no_grad()
def evaluate_reconstruction_wan2pt2(
    model: Wan2pt2EvalRunner | DCAE4x32x32EvalRunner | MiniMaxH3EvalRunner | KVAEEvalRunner,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    resize_target_length: int | tuple[int, int] | None = 256,
    precision: str = "bfloat16",
    output_dir: str | None = None,
    artifact_task: str | None = None,
    artifact_image_limit: int = 2,
) -> dict[str, float]:
    """Evaluate dense tokenizer reconstruction quality with the standard image-rec metrics.

    When ``output_dir`` and ``artifact_task`` are set, rank zero also saves a
    bounded set of original/reconstruction PNG pairs from the tensors scored by
    the metrics.
    """
    from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer  # noqa: I001
    from cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics import (
        LPIPSMetric,
        PSNRMetric,
        SSIMMetric,
    )
    from cosmos_framework.data.tokenizer.visual.model_batch import resize_and_crop

    psnr_metric = PSNRMetric()
    ssim_metric = SSIMMetric()
    lpips_metric = LPIPSMetric().to(device)
    fid_metric = FIDComputer(device=str(device), normalize=True)

    psnr_sum, psnr_count = 0.0, 0
    ssim_sum, ssim_count = 0.0, 0
    lpips_sum, lpips_count = 0.0, 0
    cds_sum, cds_count = 0.0, 0
    cds_latent_frame_count = 0
    model_timing = _new_model_timing_stats()
    artifact_image_limit = max(0, int(artifact_image_limit))
    artifact_images_saved = 0

    batch_idx = 0
    dataloader_iter = iter(dataloader)

    if rank == 0:
        pbar = tqdm(desc="Reconstruction")

    while True:
        if max_batches is not None and batch_idx >= max_batches:
            break

        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break

        if rank == 0:
            pbar.update(1)

        media = batch["media"].to(device=device, dtype=_DTYPE_MAP[precision])  # [B,C,T,H,W]
        encoded = _timed_model_call(model_timing, "encode", device, lambda: model.encode(media))
        cds_scores, batch_cds_latent_frames = _compute_cds_batch(model, encoded)  # [B] | None, scalar
        if cds_scores is not None:
            cds_sum += float(cds_scores.sum().item())
            cds_count += int(cds_scores.shape[0])
            cds_latent_frame_count += batch_cds_latent_frames
        reconstruction = _timed_model_call(model_timing, "decode", device, lambda: model.decode(encoded))  # [B,C,T,H,W]
        img_list = _batched_dense_media_to_eval_list(media, task_type="image_rec")  # [[C,H,W], ...]
        vae_rec_list = _batched_dense_media_to_eval_list(reconstruction, task_type="image_rec")  # [[C,H,W], ...]

        if resize_target_length is None:
            img_resized = img_list
            vae_resized = vae_rec_list
        else:
            img_resized = resize_and_crop(img_list, target_length=resize_target_length, crop="center")
            vae_resized = resize_and_crop(vae_rec_list, target_length=resize_target_length, crop="center")

        img_stacked = stack_with_bounded_inputs(img_resized, dim=0)  # [B,C,H,W]
        vae_stacked = stack_with_bounded_inputs(vae_resized, dim=0)  # [B,C,H,W]
        img_norm = (img_stacked.clamp(-1.0, 1.0).float() + 1.0) / 2.0  # [B,C,H,W]
        vae_norm = (vae_stacked.clamp(-1.0, 1.0).float() + 1.0) / 2.0  # [B,C,H,W]

        if (
            rank == 0
            and output_dir is not None
            and artifact_task is not None
            and artifact_images_saved < artifact_image_limit
        ):
            artifact_dir = Path(output_dir) / "reconstruction_images" / artifact_task
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_batch_size = min(len(img_norm), artifact_image_limit - artifact_images_saved)
            for sample_idx in range(max(0, artifact_batch_size)):
                original_artifact = img_norm[sample_idx]  # [C,H,W] or [T,C,H,W]
                reconstructed_artifact = vae_norm[sample_idx]  # [C,H,W] or [T,C,H,W]
                if original_artifact.ndim == 4:
                    original_artifact = original_artifact[0]  # [C,H,W]
                    reconstructed_artifact = reconstructed_artifact[0]  # [C,H,W]
                artifact_stem = f"rank0_{artifact_images_saved:04d}"
                tv_utils.save_image(original_artifact, artifact_dir / f"{artifact_stem}_orig.png")
                tv_utils.save_image(reconstructed_artifact, artifact_dir / f"{artifact_stem}_rec.png")
                artifact_images_saved += 1

        result = psnr_metric(img_norm, vae_norm)
        psnr_sum += result["sum"]
        psnr_count += result["count"]

        result = ssim_metric(img_norm, vae_norm)
        ssim_sum += result["sum"]
        ssim_count += result["count"]

        img_lpips = img_stacked.clamp(-1.0, 1.0).float()  # [B,C,H,W]
        vae_lpips = vae_stacked.clamp(-1.0, 1.0).float()  # [B,C,H,W]
        result = lpips_metric(img_lpips, vae_lpips)
        lpips_sum += result["sum"]
        lpips_count += result["count"]

        if img_norm.ndim == 5:
            img_fid = img_norm.reshape(-1, *img_norm.shape[-3:])  # [B*,C,H,W]
            vae_fid = vae_norm.reshape(-1, *vae_norm.shape[-3:])  # [B*,C,H,W]
        else:
            img_fid = img_norm
            vae_fid = vae_norm

        fid_metric.update(img_fid, real=True)
        fid_metric.update(vae_fid, real=False)
        batch_idx += 1

    if rank == 0:
        pbar.close()
        logging.info(f"Processed {batch_idx} batches")
        logging.info("Synchronizing reconstruction metrics across ranks...")

    results: dict[str, float] = {}
    if world_size > 1:
        dist.barrier()
        stats = torch.tensor(
            [
                psnr_sum,
                psnr_count,
                ssim_sum,
                ssim_count,
                lpips_sum,
                lpips_count,
                cds_sum,
                cds_count,
                cds_latent_frame_count,
            ],
            device=device,
            dtype=torch.float64,
        )  # [9]
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        (
            psnr_sum,
            psnr_count,
            ssim_sum,
            ssim_count,
            lpips_sum,
            lpips_count,
            cds_sum,
            cds_count,
            cds_latent_frame_count,
        ) = stats.tolist()

    results["psnr_vae"] = psnr_sum / max(psnr_count, 1)
    results["ssim_vae"] = ssim_sum / max(ssim_count, 1)
    results["lpips_vae"] = lpips_sum / max(lpips_count, 1)
    if cds_count > 0:
        results["cds_vae"] = cds_sum / cds_count
        results["cds_dmax"] = int(model.cds_dmax)
        results["cds_latent_frames"] = int(cds_latent_frame_count)
    model_timing = _reduce_model_timing_stats(model_timing, device, world_size)

    try:
        if rank == 0:
            logging.info("Computing VAE FID...")
        fid_value = fid_metric.compute()
        if math.isfinite(fid_value):
            results["fid_vae"] = fid_value
            if rank == 0:
                logging.info(f"VAE FID computed on {int(psnr_count)} samples")
    except Exception as exc:
        logging.warning(f"VAE FID computation failed: {exc}")

    results["reconstruction_samples"] = int(psnr_count)
    results.update(
        build_model_phase_speed_results(
            result_prefix="",
            sample_count=psnr_count,
            sample_unit="images",
            model_timing=model_timing,
        )
    )
    return results


@torch.no_grad()
def evaluate_tokenbench_wan2pt2(
    model: Wan2pt2EvalRunner | DCAE4x32x32EvalRunner | MiniMaxH3EvalRunner | KVAEEvalRunner,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    precision: str = "bfloat16",
    speed_only: bool = False,
) -> dict[str, float]:
    """Evaluate a native dense tokenizer on the standard TokenBench video metrics."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        get_tokenbench_lpips_model,
        quantize_tokenbench_video,
        restore_tokenbench_batch_shapes,
        summarize_tokenbench_batch_metrics,
    )

    fvd_metric = None  # FVD features are not part of the public release()

    psnr_sum, psnr_count = 0.0, 0
    ssim_sum, ssim_count = 0.0, 0
    lpips_sum, lpips_count = 0.0, 0
    cds_sum, cds_count = 0.0, 0
    cds_latent_frame_count = 0
    fvd_video_count = 0
    measured_video_count = 0
    measured_frame_count = 0
    model_timing = _new_model_timing_stats()

    if not speed_only:
        get_tokenbench_lpips_model(device)

    batch_idx = 0
    dataloader_iter = iter(dataloader)
    total_batches = get_tokenbench_total_batches(max_batches, speed_only)

    if rank == 0:
        pbar = tqdm(desc="TokenBench")

    while True:
        if total_batches is not None and batch_idx >= total_batches:
            break

        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break

        if rank == 0:
            pbar.update(1)

        is_warmup_batch = speed_only and batch_idx < _TOKENBENCH_SPEED_WARMUP_BATCHES
        batch_model_timing = None if is_warmup_batch else model_timing
        media = batch["media"].to(device=device, dtype=_DTYPE_MAP[precision])  # [B,C,T,H,W]
        video_shapes = batch.get("video_shape")  # [B,3] | None
        encoded = _timed_model_call(batch_model_timing, "encode", device, lambda: model.encode(media))
        reconstruction = _timed_model_call(
            batch_model_timing, "decode", device, lambda: model.decode(encoded)
        )  # [B,C,T,H,W]

        orig_list = _batched_dense_media_to_eval_list(media, task_type="video_rec")  # [[T,C,H,W], ...]
        rec_list = _batched_dense_media_to_eval_list(reconstruction, task_type="video_rec")  # [[T,C,H,W], ...]
        rec_list = restore_tokenbench_batch_shapes(rec_list, video_shapes)
        orig_list = restore_tokenbench_batch_shapes(orig_list, video_shapes)

        if not is_warmup_batch:
            measured_video_count += len(rec_list)
            measured_frame_count += _count_video_frames(rec_list)

        if speed_only:
            batch_idx += 1
            continue

        batch_cds_sum, batch_cds_count, batch_cds_latent_frames = _compute_dense_tokenbench_frame_cds(
            model,
            orig_list,
        )
        cds_sum += batch_cds_sum
        cds_count += batch_cds_count
        cds_latent_frame_count += batch_cds_latent_frames

        batch_metrics = summarize_tokenbench_batch_metrics(
            original_videos=orig_list,
            reconstructed_videos=rec_list,
            device=device,
        )
        psnr_sum += float(batch_metrics["psnr"]["sum"])
        psnr_count += int(batch_metrics["psnr"]["count"])
        ssim_sum += float(batch_metrics["ssim"]["sum"])
        ssim_count += int(batch_metrics["ssim"]["count"])
        lpips_sum += float(batch_metrics["lpips"]["sum"])
        lpips_count += int(batch_metrics["lpips"]["count"])

        if fvd_metric is not None:
            for orig_video, recon_video in zip(orig_list, rec_list):
                orig_uint8 = quantize_tokenbench_video(orig_video)[:TOKENBENCH_RFVD_MAX_FRAMES]  # [T,C,H,W]
                recon_uint8 = quantize_tokenbench_video(recon_video)[:TOKENBENCH_RFVD_MAX_FRAMES]  # [T,C,H,W]
                orig_fvd = (orig_uint8.to(torch.float32) / 255.0).unsqueeze(0)  # [1,T,C,H,W]
                recon_fvd = (recon_uint8.to(torch.float32) / 255.0).unsqueeze(0)  # [1,T,C,H,W]
                fvd_metric.update(orig_fvd, real=True)
                fvd_metric.update(recon_fvd, real=False)
                fvd_video_count += 1

        batch_idx += 1

    if rank == 0:
        pbar.close()

    results: dict[str, float] = {}
    if world_size > 1:
        dist.barrier()
        stats = torch.tensor(
            [
                psnr_sum,
                psnr_count,
                ssim_sum,
                ssim_count,
                lpips_sum,
                lpips_count,
                cds_sum,
                cds_count,
                cds_latent_frame_count,
            ],
            device=device,
            dtype=torch.float64,
        )  # [9]
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        (
            psnr_sum,
            psnr_count,
            ssim_sum,
            ssim_count,
            lpips_sum,
            lpips_count,
            cds_sum,
            cds_count,
            cds_latent_frame_count,
        ) = stats.tolist()

    if not speed_only:
        results["tokenbench_psnr"] = psnr_sum / max(psnr_count, 1)
        results["tokenbench_ssim"] = ssim_sum / max(ssim_count, 1)
        results["tokenbench_lpips"] = lpips_sum / max(lpips_count, 1)
        if cds_count > 0:
            results["tokenbench_cds"] = cds_sum / cds_count
            results["tokenbench_cds_dmax"] = int(model.cds_dmax)
            results["tokenbench_cds_latent_frames"] = int(cds_latent_frame_count)
    measured_video_count, measured_frame_count = _reduce_video_sample_counts(
        video_count=measured_video_count,
        frame_count=measured_frame_count,
        device=device,
        world_size=world_size,
    )
    reconstruction_samples = measured_video_count if speed_only else int(psnr_count)
    results["tokenbench_reconstruction_samples"] = reconstruction_samples
    results["tokenbench_reconstruction_frames"] = measured_frame_count
    results["tokenbench_rfvd_max_frames"] = TOKENBENCH_RFVD_MAX_FRAMES
    model_timing = _reduce_model_timing_stats(model_timing, device, world_size)
    results.update(
        build_model_phase_speed_results(
            result_prefix="tokenbench_",
            sample_count=measured_video_count,
            sample_unit="videos",
            model_timing=model_timing,
            frame_count=measured_frame_count,
        )
    )

    if _should_compute_tokenbench_rfvd(
        fvd_metric,
        local_video_count=fvd_video_count,
        device=device,
        world_size=world_size,
    ):
        try:
            fvd_value = fvd_metric.compute()
            results["tokenbench_rfvd"] = fvd_value.item()
        except Exception as exc:
            logging.warning(f"rFVD computation failed: {exc}")

    return results


@torch.no_grad()
def evaluate_reconstruction_dc_ae(
    model: DCAE4x32x32EvalRunner,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    resize_target_length: int | tuple[int, int] | None = 256,
    precision: str = "bfloat16",
) -> dict[str, float]:
    """Evaluate dense DC-AE reconstruction quality with the standard image-rec metrics."""
    return evaluate_reconstruction_wan2pt2(
        model=model,
        dataloader=dataloader,
        device=device,
        max_batches=max_batches,
        rank=rank,
        world_size=world_size,
        resize_target_length=resize_target_length,
        precision=precision,
    )


@torch.no_grad()
def evaluate_tokenbench_dc_ae(
    model: DCAE4x32x32EvalRunner,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    precision: str = "bfloat16",
    speed_only: bool = False,
) -> dict[str, float]:
    """Evaluate dense DC-AE TokenBench reconstruction with the standard video metrics."""
    return evaluate_tokenbench_wan2pt2(
        model=model,
        dataloader=dataloader,
        device=device,
        max_batches=max_batches,
        rank=rank,
        world_size=world_size,
        precision=precision,
        speed_only=speed_only,
    )


@torch.inference_mode()
def evaluate_reconstruction(
    model: Any,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    resize_target_length: int | tuple[int, int] | None = 256,
    inference_backend: str = "sparse",
    compile_dense_runtime: bool = False,
    dense_runtime_compile_fullgraph: bool = False,
    dense_runtime_compile_target: str = "all",
    precision: str = "bfloat16",
    output_dir: str | None = None,
    artifact_task: str | None = None,
    artifact_image_limit: int = 2,
) -> dict[str, float]:
    """Evaluate reconstruction quality with PSNR, SSIM, LPIPS, and FID.

    Computes metrics for both VAE (continuous) and discrete paths if available.

    **Distributed behavior:**
    - PSNR, SSIM, LPIPS: Computed on all ranks, aggregated via all_reduce (full dataset)
    - FID: Computed on all ranks and synchronized on compute
      - Requires the torch-fidelity Inception weights to be cached locally or
        provided via TOKENIZER_FID_WEIGHTS_PATH on each node

    **Distributed iteration:**
    Each rank iterates over its shard subset independently and metrics are
    synchronized only at the end of evaluation. This avoids collective-order
    mismatches when ranks exhaust uneven shard counts.

    Args:
        model: The tokenizer model
        dataloader: Image reconstruction dataloader
        device: Device for evaluation
        max_batches: Maximum number of batches (None for full dataset)
        rank: Current process rank
        world_size: Total number of processes
        resize_target_length: Optional resize/crop target applied before metrics.
            ``256`` preserves the historical ImageNet reconstruction path.
            ``None`` preserves the loader resolution for metric computation.
        inference_backend: Reconstruction execution backend for offline eval.
        output_dir: Optional root directory for reconstruction preview artifacts.
        artifact_task: Task name used to identify the preview artifact source.
        artifact_image_limit: Maximum number of preview pairs saved by rank zero.

    Returns:
        Dictionary with reconstruction metrics:
        - psnr_vae, ssim_vae, lpips_vae: VAE path metrics (always computed)
        - fid_vae: VAE FID
        - psnr_discrete, ssim_discrete, lpips_discrete: Discrete path (if dual latent)
        - fid_discrete: Discrete FID (if dual latent)
        - reconstruction_samples: Total samples evaluated
    """
    from cosmos_framework.evaluation.tokenizer.visual.metric import FIDComputer  # noqa: I001
    from cosmos_framework.evaluation.tokenizer.visual.reconstruction_metrics import (
        LPIPSMetric,
        PSNRMetric,
        SSIMMetric,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
    from cosmos_framework.data.tokenizer.visual.model_batch import (
        crop_tensors_to_match,
        resize_and_crop,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import sparse_to_img_list

    # Initialize metrics
    psnr_metric = PSNRMetric()
    ssim_metric = SSIMMetric()
    lpips_metric = LPIPSMetric().to(device)

    dtype = _DTYPE_MAP[precision]
    use_dual_latent = getattr(model.network, "use_dual_latent", False)

    fid_metric = FIDComputer(device=str(device), normalize=True)
    fid_metric_discrete = FIDComputer(device=str(device), normalize=True) if use_dual_latent else None
    dense_runtime = _build_dense_eval_runtime(
        model,
        inference_backend,
        compile_runtime=compile_dense_runtime,
        compile_fullgraph=dense_runtime_compile_fullgraph,
        compile_target=dense_runtime_compile_target,
    )

    # Accumulators for VAE path
    psnr_sum, psnr_count = 0.0, 0
    ssim_sum, ssim_count = 0.0, 0
    lpips_sum, lpips_count = 0.0, 0
    cds_sum, cds_count = 0.0, 0
    cds_latent_frame_count = 0

    # Accumulators for discrete path
    psnr_discrete_sum, psnr_discrete_count = 0.0, 0
    ssim_discrete_sum, ssim_discrete_count = 0.0, 0
    lpips_discrete_sum, lpips_discrete_count = 0.0, 0

    # WebDataset shard counts can differ slightly across ranks, so each rank
    # iterates to local exhaustion and metrics are reduced after the loop.
    model_timing = _new_model_timing_stats()
    artifact_image_limit = max(0, int(artifact_image_limit))
    artifact_images_saved = 0
    batch_idx = 0
    dataloader_iter = iter(dataloader)

    if rank == 0:
        pbar = tqdm(desc="Reconstruction")

    while True:
        # Check if max_batches limit reached
        if max_batches is not None and batch_idx >= max_batches:
            break

        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break

        if rank == 0:
            pbar.update(1)

        # Process this batch (all ranks guaranteed to have data here)
        feats = batch["feats"].to(device, dtype=dtype)
        coords = batch["coords"].to(device).int()
        task_type = batch.get("task_type", "image_rec")
        cds_accumulator = _UniAECDSBatchAccumulator()

        if dense_runtime is None:
            x = SparseTensor(feats=feats, coords=coords)
            x_input = SparseTensor(feats=feats.clone(), coords=coords.clone())  # [N,C], [N,D]
            z, _, _ = _timed_model_call(
                model_timing,
                "encode",
                device,
                lambda: model.network.encode(x, normalize=True),
            )

            if x.has_cls_token():
                _, x = x.extract_first_token()

            latent = get_deterministic_eval_latent(z)

            quantized = None
            if getattr(model.network, "use_quantizer", False):
                quantizer = model.network.quantizer
                quantizer_dim = getattr(model.network, "quantizer_feature_dim", 32)
                quantizer_input = z.feats[:, :quantizer_dim]  # [N,Cq]
                quantized, _, _ = _timed_model_call(
                    model_timing,
                    "encode",
                    quantizer_input.device,
                    lambda: quantizer(quantizer_input),
                )  # [N,Cq]

            if use_dual_latent and quantized is not None:
                vae_rec = _timed_model_call(
                    model_timing,
                    "decode",
                    device,
                    lambda: model.network.decode(latent, training=False),
                ).sample
                discrete_latent = z.replace(quantized)
                discrete_rec = _timed_model_call(
                    model_timing,
                    "decode",
                    device,
                    lambda: model.network.decode(discrete_latent, training=False, discrete_decoder=True),
                ).sample
            elif quantized is not None:
                latent = latent.replace(quantized)
                vae_rec = _timed_model_call(
                    model_timing,
                    "decode",
                    device,
                    lambda: model.network.decode(latent, training=False),
                ).sample
                discrete_rec = None
            else:
                vae_rec = _timed_model_call(
                    model_timing,
                    "decode",
                    device,
                    lambda: model.network.decode(latent, training=False),
                ).sample
                discrete_rec = None

            cds_accumulator.observe(_sparse_latent_to_cds_grid(latent))
            patch_size = model.network.patch_size
            img_list = sparse_to_img_list(x_input, patch_size, task_type=task_type)
            vae_rec_list = sparse_to_img_list(vae_rec, patch_size, task_type=task_type)
            vae_rec_list = crop_tensors_to_match(vae_rec_list, img_list)

            if discrete_rec is not None:
                discrete_rec_list = sparse_to_img_list(discrete_rec, patch_size, task_type=task_type)
                discrete_rec_list = crop_tensors_to_match(discrete_rec_list, img_list)
            else:
                discrete_rec_list = None
        else:
            img_list, vae_rec_list, discrete_rec_list = _run_dense_eval_reconstruction(
                model=model,
                dense_runtime=dense_runtime,
                feats=feats,
                coords=coords,
                task_type=task_type,
                model_timing=model_timing,
                cds_observer=cds_accumulator.observe,
            )
            vae_rec_list = crop_tensors_to_match(vae_rec_list, img_list)

        cds_scores, batch_cds_latent_frames = cds_accumulator.finalize(len(img_list))  # [B], scalar
        cds_sum += float(cds_scores.sum().item())
        cds_count += int(cds_scores.shape[0])
        cds_latent_frame_count += batch_cds_latent_frames

        # Resize and crop for consistent evaluation when requested.
        if resize_target_length is None:
            img_resized = img_list
            vae_resized = vae_rec_list
        else:
            img_resized = resize_and_crop(img_list, target_length=resize_target_length, crop="center")
            vae_resized = resize_and_crop(vae_rec_list, target_length=resize_target_length, crop="center")

        img_stacked = stack_with_bounded_inputs(img_resized, dim=0)  # [B,C,H,W] or [B,T,C,H,W]
        vae_stacked = stack_with_bounded_inputs(vae_resized, dim=0)  # [B,C,H,W] or [B,T,C,H,W]

        if discrete_rec_list is not None:
            if resize_target_length is None:
                discrete_resized = discrete_rec_list
            else:
                discrete_resized = resize_and_crop(
                    discrete_rec_list,
                    target_length=resize_target_length,
                    crop="center",
                )
            discrete_stacked = stack_with_bounded_inputs(discrete_resized, dim=0)  # [B,C,H,W] or [B,T,C,H,W]
        else:
            discrete_stacked = None

        # Normalize to [0, 1] for PSNR/SSIM/FID
        img_norm = (img_stacked.clamp(-1.0, 1.0).float() + 1.0) / 2.0  # [B,C,H,W] or [B,T,C,H,W]
        vae_norm = (vae_stacked.clamp(-1.0, 1.0).float() + 1.0) / 2.0  # [B,C,H,W] or [B,T,C,H,W]

        if (
            rank == 0
            and output_dir is not None
            and artifact_task is not None
            and artifact_images_saved < artifact_image_limit
        ):
            artifact_dir = Path(output_dir) / "reconstruction_images" / artifact_task
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_batch_size = min(len(img_norm), artifact_image_limit - artifact_images_saved)
            for sample_idx in range(max(0, artifact_batch_size)):
                original_artifact = img_norm[sample_idx]  # [C,H,W] or [T,C,H,W]
                reconstructed_artifact = vae_norm[sample_idx]  # [C,H,W] or [T,C,H,W]
                if original_artifact.ndim == 4:
                    original_artifact = original_artifact[0]  # [C,H,W]
                    reconstructed_artifact = reconstructed_artifact[0]  # [C,H,W]
                artifact_stem = f"rank0_{artifact_images_saved:04d}"
                tv_utils.save_image(original_artifact, artifact_dir / f"{artifact_stem}_orig.png")
                tv_utils.save_image(reconstructed_artifact, artifact_dir / f"{artifact_stem}_rec.png")
                artifact_images_saved += 1

        if discrete_stacked is not None:
            discrete_norm = (discrete_stacked.clamp(-1.0, 1.0).float() + 1.0) / 2.0
        else:
            discrete_norm = None

        # ==================== VAE metrics ====================
        # PSNR
        result = psnr_metric(img_norm, vae_norm)
        psnr_sum += result["sum"]
        psnr_count += result["count"]

        # SSIM
        result = ssim_metric(img_norm, vae_norm)
        ssim_sum += result["sum"]
        ssim_count += result["count"]

        # LPIPS (needs [-1, 1] range)
        img_lpips = img_stacked.clamp(-1.0, 1.0).float()
        vae_lpips = vae_stacked.clamp(-1.0, 1.0).float()
        result = lpips_metric(img_lpips, vae_lpips)
        lpips_sum += result["sum"]
        lpips_count += result["count"]

        # FID
        if fid_metric is not None:
            if img_norm.ndim == 5:
                img_fid = img_norm.reshape(-1, *img_norm.shape[-3:])
                vae_fid = vae_norm.reshape(-1, *vae_norm.shape[-3:])
            else:
                img_fid = img_norm
                vae_fid = vae_norm

            fid_metric.update(img_fid, real=True)
            fid_metric.update(vae_fid, real=False)

        # ==================== Discrete metrics ====================
        if discrete_norm is not None:
            # PSNR
            result = psnr_metric(img_norm, discrete_norm)
            psnr_discrete_sum += result["sum"]
            psnr_discrete_count += result["count"]

            # SSIM
            result = ssim_metric(img_norm, discrete_norm)
            ssim_discrete_sum += result["sum"]
            ssim_discrete_count += result["count"]

            # LPIPS
            discrete_lpips = discrete_stacked.clamp(-1.0, 1.0).float()
            result = lpips_metric(img_lpips, discrete_lpips)
            lpips_discrete_sum += result["sum"]
            lpips_discrete_count += result["count"]

            # FID
            if fid_metric_discrete is not None:
                # Compute img_fid and discrete_fid for FID
                if img_norm.ndim == 5:
                    img_fid_disc = img_norm.reshape(-1, *img_norm.shape[-3:])
                else:
                    img_fid_disc = img_norm
                if discrete_norm.ndim == 5:
                    discrete_fid = discrete_norm.reshape(-1, *discrete_norm.shape[-3:])
                else:
                    discrete_fid = discrete_norm
                fid_metric_discrete.update(img_fid_disc, real=True)
                fid_metric_discrete.update(discrete_fid, real=False)

        # Increment batch counter
        batch_idx += 1

    # Close progress bar
    if rank == 0:
        pbar.close()
        logging.info(f"Processed {batch_idx} batches")
        logging.info("Synchronizing reconstruction metrics across ranks...")

    # ==================== Gather and compute final results ====================
    results = {}

    if world_size > 1:
        dist.barrier()
    model_timing = _reduce_model_timing_stats(model_timing, device, world_size)

    # VAE metrics
    if world_size > 1:
        stats = torch.tensor(
            [
                psnr_sum,
                psnr_count,
                ssim_sum,
                ssim_count,
                lpips_sum,
                lpips_count,
                cds_sum,
                cds_count,
                cds_latent_frame_count,
            ],
            device=device,
            dtype=torch.float64,
        )  # [9]
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        (
            psnr_sum,
            psnr_count,
            ssim_sum,
            ssim_count,
            lpips_sum,
            lpips_count,
            cds_sum,
            cds_count,
            cds_latent_frame_count,
        ) = stats.tolist()

    results["psnr_vae"] = psnr_sum / max(psnr_count, 1)
    results["ssim_vae"] = ssim_sum / max(ssim_count, 1)
    results["lpips_vae"] = lpips_sum / max(lpips_count, 1)
    results["cds_vae"] = cds_sum / max(cds_count, 1)
    results["cds_dmax"] = _UNIAE_CDS_DMAX
    results["cds_latent_frames"] = int(cds_latent_frame_count)

    # VAE FID
    if fid_metric is not None:
        try:
            if rank == 0:
                logging.info("Computing VAE FID...")
            fid_value = fid_metric.compute()
            if math.isfinite(fid_value):
                results["fid_vae"] = fid_value
                if rank == 0:
                    logging.info(f"VAE FID computed on {int(psnr_count)} samples")
        except Exception as e:
            logging.warning(f"VAE FID computation failed: {e}")

    # Discrete metrics (if available)
    # First, sync across ranks to determine if ANY rank has discrete data
    has_discrete_local = torch.tensor([1 if psnr_discrete_count > 0 else 0], device=device, dtype=torch.int64)
    if world_size > 1:
        dist.all_reduce(has_discrete_local, op=dist.ReduceOp.SUM)
    has_discrete_any = has_discrete_local.item() > 0

    if has_discrete_any:
        if world_size > 1:
            stats = torch.tensor(
                [
                    psnr_discrete_sum,
                    psnr_discrete_count,
                    ssim_discrete_sum,
                    ssim_discrete_count,
                    lpips_discrete_sum,
                    lpips_discrete_count,
                ],
                device=device,
                dtype=torch.float64,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            (
                psnr_discrete_sum,
                psnr_discrete_count,
                ssim_discrete_sum,
                ssim_discrete_count,
                lpips_discrete_sum,
                lpips_discrete_count,
            ) = stats.tolist()

        if psnr_discrete_count > 0:
            results["psnr_discrete"] = psnr_discrete_sum / psnr_discrete_count
            results["ssim_discrete"] = ssim_discrete_sum / ssim_discrete_count
            results["lpips_discrete"] = lpips_discrete_sum / lpips_discrete_count

        # Discrete FID
        if fid_metric_discrete is not None:
            try:
                if rank == 0:
                    logging.info("Computing discrete FID...")
                fid_value_discrete = fid_metric_discrete.compute()
                if math.isfinite(fid_value_discrete):
                    results["fid_discrete"] = fid_value_discrete
                    if rank == 0:
                        logging.info(f"Discrete FID computed on {int(psnr_discrete_count)} samples")
            except Exception as e:
                logging.warning(f"Discrete FID computation failed: {e}")

    results["reconstruction_samples"] = int(psnr_count)
    results.update(
        build_model_phase_speed_results(
            result_prefix="",
            sample_count=psnr_count,
            sample_unit="images",
            model_timing=model_timing,
        )
    )

    return results


@torch.inference_mode()
def evaluate_tokenbench(
    model: Any,
    dataloader: Any,
    device: torch.device,
    max_batches: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    inference_backend: str = "sparse",
    pad_frames: int = 0,
    encode_chunk_size_before_padding: int = DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING,
    pixel_trim: bool = DEFAULT_VIDEO_PIXEL_TRIM,
    compile_dense_runtime: bool = False,
    dense_runtime_compile_fullgraph: bool = False,
    dense_runtime_compile_target: str = "all",
    precision: str = "bfloat16",
    speed_only: bool = False,
) -> dict[str, float]:
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        get_tokenbench_lpips_model,
        quantize_tokenbench_video,
        restore_tokenbench_batch_shapes,
        summarize_tokenbench_batch_metrics,
    )
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import sparse_to_img_list

    fvd_metric = None  # FVD features are not part of the public release()
    dense_runtime = _build_dense_eval_runtime(
        model,
        inference_backend,
        compile_runtime=compile_dense_runtime,
        compile_fullgraph=dense_runtime_compile_fullgraph,
        compile_target=dense_runtime_compile_target,
    )

    psnr_sum, psnr_count = 0.0, 0
    ssim_sum, ssim_count = 0.0, 0
    lpips_sum, lpips_count = 0.0, 0
    cds_sum, cds_count = 0.0, 0
    cds_latent_frame_count = 0
    fvd_video_count = 0
    measured_video_count = 0
    measured_frame_count = 0
    model_timing = _new_model_timing_stats()

    dtype = _DTYPE_MAP[precision]

    if not speed_only:
        get_tokenbench_lpips_model(device)

    batch_idx = 0
    dataloader_iter = iter(dataloader)
    total_batches = get_tokenbench_total_batches(max_batches, speed_only)

    if rank == 0:
        pbar = tqdm(desc="TokenBench")

    while True:
        if total_batches is not None and batch_idx >= total_batches:
            break

        try:
            batch = next(dataloader_iter)
        except StopIteration:
            break

        if rank == 0:
            pbar.update(1)

        is_warmup_batch = speed_only and batch_idx < _TOKENBENCH_SPEED_WARMUP_BATCHES
        batch_model_timing = None if is_warmup_batch else model_timing
        feats = batch["feats"].to(device, dtype=dtype)  # [N,C]
        coords = batch["coords"].to(device).int()  # [N,D]
        video_shapes = batch.get("video_shape")  # [B,3] | None

        if pad_frames > 0:
            x_input = SparseTensor(feats=feats.clone(), coords=coords.clone())  # [N,C], [N,D]
            dense_input = _sparse_input_to_dense_media(
                x_input, tuple(model.network.patch_size), "video_rec"
            )  # [B,T,H,W,C]
            dense_reconstruction = _reconstruct_video_with_boundary_padding(
                model=model,
                dense_runtime=dense_runtime,
                dense_input=dense_input,
                pad_frames=pad_frames,
                encode_chunk_size_before_padding=encode_chunk_size_before_padding,
                pixel_trim=pixel_trim,
                model_timing=batch_model_timing,
            )  # [B,T,H,W,C]
            orig_list = _dense_media_to_eval_list(dense_input, task_type="video_rec")
            rec_list = _dense_media_to_eval_list(dense_reconstruction, task_type="video_rec")
        elif dense_runtime is None:
            x = SparseTensor(feats=feats, coords=coords)
            x_input = SparseTensor(feats=feats.clone(), coords=coords.clone())  # [N,C], [N,D]
            z, _, _ = _timed_model_call(
                batch_model_timing,
                "encode",
                device,
                lambda: model.network.encode(x, normalize=True),
            )

            if x.has_cls_token():
                _, x = x.extract_first_token()

            latent = get_deterministic_eval_latent(z)

            quantized = None
            if getattr(model.network, "use_quantizer", False):
                quantizer = model.network.quantizer
                quantizer_dim = getattr(model.network, "quantizer_feature_dim", 32)
                quantizer_input = z.feats[:, :quantizer_dim]  # [N,Cq]
                quantized, _, _ = _timed_model_call(
                    batch_model_timing,
                    "encode",
                    quantizer_input.device,
                    lambda: quantizer(quantizer_input),
                )  # [N,Cq]
                latent = latent.replace(quantized)

            rec = _timed_model_call(
                batch_model_timing,
                "decode",
                device,
                lambda: model.network.decode(latent, training=False),
            ).sample

            patch_size = model.network.patch_size
            rec_list = sparse_to_img_list(rec, patch_size, task_type="video_rec")
            orig_list = sparse_to_img_list(x_input, patch_size, task_type="video_rec")
        else:
            orig_list, rec_list, _ = _run_dense_eval_reconstruction(
                model=model,
                dense_runtime=dense_runtime,
                feats=feats,
                coords=coords,
                task_type="video_rec",
                model_timing=batch_model_timing,
            )

        rec_list = restore_tokenbench_batch_shapes(rec_list, video_shapes)
        orig_list = restore_tokenbench_batch_shapes(orig_list, video_shapes)

        if not is_warmup_batch:
            measured_video_count += len(rec_list)
            measured_frame_count += _count_video_frames(rec_list)

        if speed_only:
            batch_idx += 1
            continue

        batch_cds_sum, batch_cds_count, batch_cds_latent_frames = _compute_uniae_tokenbench_frame_cds(
            model,
            dense_runtime,
            orig_list,
        )
        cds_sum += batch_cds_sum
        cds_count += batch_cds_count
        cds_latent_frame_count += batch_cds_latent_frames

        batch_metrics = summarize_tokenbench_batch_metrics(
            original_videos=orig_list,
            reconstructed_videos=rec_list,
            device=device,
        )
        psnr_sum += float(batch_metrics["psnr"]["sum"])
        psnr_count += int(batch_metrics["psnr"]["count"])
        ssim_sum += float(batch_metrics["ssim"]["sum"])
        ssim_count += int(batch_metrics["ssim"]["count"])
        lpips_sum += float(batch_metrics["lpips"]["sum"])
        lpips_count += int(batch_metrics["lpips"]["count"])

        if fvd_metric is not None:
            for orig_video, recon_video in zip(orig_list, rec_list):
                orig_uint8 = quantize_tokenbench_video(orig_video)[:TOKENBENCH_RFVD_MAX_FRAMES]  # [T,C,H,W]
                recon_uint8 = quantize_tokenbench_video(recon_video)[:TOKENBENCH_RFVD_MAX_FRAMES]  # [T,C,H,W]
                orig_fvd = (orig_uint8.to(torch.float32) / 255.0).unsqueeze(0)  # [1,T,C,H,W]
                recon_fvd = (recon_uint8.to(torch.float32) / 255.0).unsqueeze(0)  # [1,T,C,H,W]
                fvd_metric.update(orig_fvd, real=True)
                fvd_metric.update(recon_fvd, real=False)
                fvd_video_count += 1

        batch_idx += 1

    if rank == 0:
        pbar.close()

    results = {}

    if world_size > 1:
        dist.barrier()
    model_timing = _reduce_model_timing_stats(model_timing, device, world_size)
    if world_size > 1:
        stats = torch.tensor(
            [
                psnr_sum,
                psnr_count,
                ssim_sum,
                ssim_count,
                lpips_sum,
                lpips_count,
                cds_sum,
                cds_count,
                cds_latent_frame_count,
            ],
            device=device,
            dtype=torch.float64,
        )  # [9]
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        (
            psnr_sum,
            psnr_count,
            ssim_sum,
            ssim_count,
            lpips_sum,
            lpips_count,
            cds_sum,
            cds_count,
            cds_latent_frame_count,
        ) = stats.tolist()

    if not speed_only:
        results["tokenbench_psnr"] = psnr_sum / max(psnr_count, 1)
        results["tokenbench_ssim"] = ssim_sum / max(ssim_count, 1)
        results["tokenbench_lpips"] = lpips_sum / max(lpips_count, 1)
        results["tokenbench_cds"] = cds_sum / max(cds_count, 1)
        results["tokenbench_cds_dmax"] = _UNIAE_CDS_DMAX
        results["tokenbench_cds_latent_frames"] = int(cds_latent_frame_count)
    measured_video_count, measured_frame_count = _reduce_video_sample_counts(
        video_count=measured_video_count,
        frame_count=measured_frame_count,
        device=device,
        world_size=world_size,
    )
    reconstruction_samples = measured_video_count if speed_only else int(psnr_count)
    results["tokenbench_reconstruction_samples"] = reconstruction_samples
    results["tokenbench_reconstruction_frames"] = measured_frame_count
    results["tokenbench_rfvd_max_frames"] = TOKENBENCH_RFVD_MAX_FRAMES
    results.update(
        build_model_phase_speed_results(
            result_prefix="tokenbench_",
            sample_count=measured_video_count,
            sample_unit="videos",
            model_timing=model_timing,
            frame_count=measured_frame_count,
        )
    )

    if _should_compute_tokenbench_rfvd(
        fvd_metric,
        local_video_count=fvd_video_count,
        device=device,
        world_size=world_size,
    ):
        try:
            fvd_value = fvd_metric.compute()
            results["tokenbench_rfvd"] = fvd_value.item()
        except Exception as e:
            logging.warning(f"rFVD computation failed: {e}")

    return results


__all__ = [
    "evaluate_reconstruction",
    "evaluate_reconstruction_dc_ae",
    "evaluate_reconstruction_wan2pt2",
    "evaluate_tokenbench",
    "evaluate_tokenbench_dc_ae",
    "evaluate_tokenbench_wan2pt2",
    "get_tokenbench_total_batches",
    "resolve_uniae_inference_backend",
]
