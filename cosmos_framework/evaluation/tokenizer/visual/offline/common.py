# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# ruff: noqa: F401

"""Offline evaluation script for cosmos3 tokenizers.

This script loads a trained tokenizer checkpoint and evaluates it on explicit,
task-specific benchmarks selected through `--tasks`.

Available tasks:
- `rec_imagenet_256`: ImageNet reconstruction at 256x256 metric resolution (PSNR, SSIM, LPIPS, FID)
- `rec_davis_720x1280`: DAVIS image reconstruction at 720x1280 metric resolution (PSNR, SSIM, LPIPS, FID)
- `rec_davis_480x864`: DAVIS image reconstruction at 480x864 metric resolution (PSNR, SSIM, LPIPS, FID)
- `rec_movirec_fps15_256p`: MoViRec 15-FPS 256p video reconstruction (JEDi V-JEPA Probe MSE)
- `rec_tokenbench_fps16_240p`: TokenBench 240p reconstruction (PSNR, SSIM, LPIPS, rFVD)
- `rec_tokenbench_fps16_480p`: TokenBench 480p reconstruction (PSNR, SSIM, LPIPS, rFVD)
- `rec_tokenbench_fps16_720p`: TokenBench 720p reconstruction (PSNR, SSIM, LPIPS, rFVD)
- `activitynet_framewise_psnr`: Frame-wise PSNR/LPIPS traces on the online-protocol
  ActivityNet 400-frame clips by default; the legacy 1,000-frame diagnostic is
  available explicitly.
- `und_imagenet`: ImageNet zero-shot classification (Top-1, Top-5 accuracy)
- `und_coco_retrieval`: COCO image-text retrieval (T2I R@1/5/10, I2T R@1/5/10)

**Note on FID in distributed mode:**
    Distributed FID is supported when the torch-fidelity Inception weights are
    already cached or available via `TOKENIZER_FID_WEIGHTS_PATH` on each node.
    The evaluator coordinates one initialization per node and then lets
    tokenizer reduce the sufficient statistics explicitly on compute. If the
    standard torch-fidelity checkpoint exists under the local torch hub cache,
    this script pins `TOKENIZER_FID_WEIGHTS_PATH` to that exact file
    automatically.

**Distributed evaluation:**
    Reconstruction evaluation supports single-node multi-GPU and multi-node torchrun.
    Each rank iterates over its local shard subset independently and metric
    aggregates are synchronized only after the loop. This avoids collective-order
    mismatches when WebDataset yields slightly different per-rank sample counts.

    `--batch_size` and `--num_workers` are per process/rank, not global totals.

**TokenBench note:**
    Offline and online `rec_tokenbench_fps16_*` tasks both evaluate full videos.
    Reconstruction metrics use the full-video encoding path. Offline CDS
    independently re-encodes each restored source frame as a one-frame input
    and averages the resulting frame scores.
    Online validation selects fewer videos; this CLI evaluates the full benchmark
    unless `--max_batches` is explicit. TokenBench runtime chunking defaults to
    the same per-resolution settings used online:
    240p=e96_d96_s96_c0, 480p=e16_d16_s16_c0, and 720p=e8_d8_s8_c0. Pass a fixed
    `--video_runtime` to override all TokenBench resolutions with one runtime.
    UniAE video tasks use the generic video boundary padding knobs; defaults
    are matched to the selected runtime.
    Offline UniAE reconstruction inference defaults to `auto`, which selects
    the batched dense runtime when the checkpoint supports it and otherwise
    falls back to sparse execution. Pass `--inference_backend sparse` to force
    the mainline sparse path.
    To compile the dense runtime, explicitly select the `dense_batched` backend
    together with `--compile_dense_runtime`.
    When boundary padding is enabled, the dense path batches same-shaped padded
    chunks; cap that batch size with `TOKENIZER_EVAL_DENSE_CHUNK_BATCH_SIZE`
    (default: 16 on GPUs with at least 160 GiB, otherwise 4).
    MoViRec uses the same UniAE backend selection and repeated-frame boundary
    padding as TokenBench before trimming back to all 75 frames for JEDi scoring.

Example:
    # Run Wan 2.2 dense-native reconstruction baselines
    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline \
        --recon_model wan2pt2 \
        --checkpoint "s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth" \
        --tasks rec_davis_720x1280 rec_tokenbench_fps16_240p rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p

    # Run DC-AE 4x32x32 dense-native reconstruction baselines
    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline \
        --recon_model dc_ae \
        --checkpoint "s3://bucket/pretrained/tokenizers/video/cosmos/dcae4x32x32_c64_t120_256p_fps_all_encoder_causal_decoder_chunk_causal_4_nogan_cosmos_pad_7_v0.2.pt" \
        --tasks rec_davis_720x1280 rec_tokenbench_fps16_240p rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p

    # Run the current UniAE S3 checkpoint on both image and video reconstruction tasks
    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline \
        --recon_model uniae \
        --config projects/cosmos3/tokenizer/uniae/configs/experiment/uniae_s3_siglip2_so400m_singledec_l48_textdec_qwen0p6b_32node_gcp.py \
        --checkpoint "s3://bucket/uniae/tok_experiments/uniae_s3_prod32_ditval_video_b1_50k_r1/checkpoints/iter_000050000.pt" \
        --tasks rec_davis_720x1280 rec_tokenbench_fps16_240p rec_tokenbench_fps16_480p rec_tokenbench_fps16_720p \
        --inference_backend dense_batched \
        --compile_dense_runtime

    # Run Wan 2.2 ActivityNet frame-wise PSNR/LPIPS on every online-protocol clip
    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline \
        --recon_model wan2pt2 \
        --checkpoint "s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth" \
        --tasks activitynet_framewise_psnr \
        --output_dir logs/activitynet_online_wan2pt2_YYYYMMDD

    # Run UniAE ActivityNet frame-wise PSNR/LPIPS on every online-protocol 400-frame clip
    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline \
        --recon_model uniae \
        --config projects/cosmos3/tokenizer/uniae/configs/experiment/uniae_s3_siglip2_so400m_singledec_l48_textdec_qwen0p6b_32node_gcp.py \
        --checkpoint "s3://bucket/uniae/tok_experiments/<run>/checkpoints/iter_NNNNNNNN.pt" \
        --tasks activitynet_framewise_psnr \
        --inference_backend dense_batched \
        --compile_dense_runtime \
        --output_dir logs/activitynet_online_uniae_YYYYMMDD

    # Run S1 L48 both understanding and reconstruction evaluations
    torchrun --nproc_per_node=4 -m cosmos_framework.evaluation.tokenizer.visual.offline \
        --recon_model uniae \
        --config projects/cosmos3/tokenizer/uniae/configs/experiment/uniae_s1_siglip2_so400m_singledec_l48_video_32node_gcp.py \
        --checkpoint /path/to/tokenizer-checkpoint.pt \
        --tasks und_imagenet und_coco_retrieval rec_imagenet_256 rec_tokenbench_fps16_480p \
        --video_runtime e16_d16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from loguru import logger as logging
from tqdm import tqdm

# Ensure project root is in path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "../../../../../.."))

from cosmos_framework.data.tokenizer.visual.davis import DAVIS_480P_IMAGE_SIZE, DAVIS_720P_IMAGE_SIZE
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS,
    TOKENBENCH_RESOLUTION_RUNTIME_PRESETS,
    TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS,
)
from cosmos_framework.runtime.io.tokenizer.uniae_paths import (
    configure_hf_cache_env,
    resolve_checkpoint_cache_root,
)

FID_WEIGHTS_FILENAME = "weights-inception-2015-12-05-6726825d.pth"
EVAL_RECON_MODEL_CHOICES = ("uniae", "wan2pt2", "dc_ae", "minimax_h3", "kvae")
EVAL_TASK_CHOICES = (
    "rec_imagenet_256",
    "rec_davis_720x1280",
    "rec_davis_480x864",
    "rec_movirec_fps15_256p",
    "rec_tokenbench_fps16_240p",
    "rec_tokenbench_fps16_480p",
    "rec_tokenbench_fps16_720p",
    "activitynet_framewise_psnr",
    "und_imagenet",
    "und_coco_retrieval",
)
RECONSTRUCTION_RESULT_KEY_PREFIXES = (
    "psnr_",
    "ssim_",
    "lpips_",
    "fid_",
    "cds_",
    "reconstruction_",
    "model_",
)
RECONSTRUCTION_SPEED_RESULT_SUFFIXES = ("eval_seconds", "images_per_second", "videos_per_second")
DAVIS_RECON_TASK_TO_IMAGE_SIZE = {
    "rec_davis_720x1280": DAVIS_720P_IMAGE_SIZE,
    "rec_davis_480x864": DAVIS_480P_IMAGE_SIZE,
}
WAN_SUPPORTED_RECON_TASKS = {
    "rec_imagenet_256",
    *DAVIS_RECON_TASK_TO_IMAGE_SIZE,
    "rec_movirec_fps15_256p",
    "rec_tokenbench_fps16_240p",
    "rec_tokenbench_fps16_480p",
    "rec_tokenbench_fps16_720p",
    "activitynet_framewise_psnr",
}
DCAE_SUPPORTED_RECON_TASKS = {
    "rec_imagenet_256",
    *DAVIS_RECON_TASK_TO_IMAGE_SIZE,
    "rec_tokenbench_fps16_240p",
    "rec_tokenbench_fps16_480p",
    "rec_tokenbench_fps16_720p",
    "activitynet_framewise_psnr",
}
MINIMAX_H3_SUPPORTED_RECON_TASKS = set(WAN_SUPPORTED_RECON_TASKS)
KVAE_SUPPORTED_RECON_TASKS = {
    "rec_imagenet_256",
    *DAVIS_RECON_TASK_TO_IMAGE_SIZE,
    "rec_tokenbench_fps16_240p",
    "rec_tokenbench_fps16_480p",
    "rec_tokenbench_fps16_720p",
    "activitynet_framewise_psnr",
}
DENSE_RECON_MODELS = {"wan2pt2", "dc_ae", "minimax_h3", "kvae"}
TOKENBENCH_TASK_TO_DATASET = {
    "rec_tokenbench_fps16_240p": "tokenbench-v1-fps-16-240p",
    "rec_tokenbench_fps16_480p": "tokenbench-v1-fps-16-480p",
    "rec_tokenbench_fps16_720p": "tokenbench-v1-fps-16-720p",
}
TOKENBENCH_RESOLUTION_RUNTIME_PRESET = "tokenbench_resolution"
TOKENBENCH_RUNTIME_PRESETS: dict[str, dict[str, int] | None] = {
    "config": None,
    "e8_d8": dict(TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS["720p"]),
    "e8_d8_s8_c0": dict(TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS["720p"]),
    "e16_d16": dict(TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS["480p"]),
    "e16_d16_s16_c0": dict(TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS["480p"]),
    "e160_d160": {
        "encoder_batch_frames": 160,
        "decoder_window_frames": 160,
        "decoder_stride_frames": 160,
        "decoder_cache_frames": 0,
    },
    "e96_d96": dict(TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS["240p"]),
    "e96_d96_s96_c0": dict(TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS["240p"]),
    "e160_d160_s160_c0": {
        "encoder_batch_frames": 160,
        "decoder_window_frames": 160,
        "decoder_stride_frames": 160,
        "decoder_cache_frames": 0,
    },
    "e160_d160_s160_c32": {
        "encoder_batch_frames": 160,
        "decoder_window_frames": 160,
        "decoder_stride_frames": 160,
        "decoder_cache_frames": 32,
    },
    "e160_d160_s128_c0": {
        "encoder_batch_frames": 160,
        "decoder_window_frames": 160,
        "decoder_stride_frames": 128,
        "decoder_cache_frames": 0,
    },
    "e192_d192": {
        "encoder_batch_frames": 192,
        "decoder_window_frames": 192,
        "decoder_stride_frames": 192,
        "decoder_cache_frames": 0,
    },
}
TOKENBENCH_RUNTIME_PRESET_CHOICES = (TOKENBENCH_RESOLUTION_RUNTIME_PRESET, *TOKENBENCH_RUNTIME_PRESETS.keys())
TOKENBENCH_TASK_RUNTIME_PRESET_DEFAULTS: dict[str, str] = {
    f"rec_tokenbench_fps16_{resolution_label}": runtime_preset
    for resolution_label, runtime_preset in TOKENBENCH_RESOLUTION_RUNTIME_PRESETS.items()
}
TOKENBENCH_BOUNDARY_PADDING_PRESET_DEFAULTS: dict[str, dict[str, int | bool]] = {
    "e8_d8": dict(TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS["720p"]),
    "e8_d8_s8_c0": dict(TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS["720p"]),
    "e16_d16": dict(TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS["480p"]),
    "e16_d16_s16_c0": dict(TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS["480p"]),
    "e96_d96": dict(TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS["240p"]),
    "e96_d96_s96_c0": dict(TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS["240p"]),
    "e160_d160": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 158,
        "pixel_trim": True,
    },
    "e160_d160_s160_c0": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 158,
        "pixel_trim": True,
    },
    "e160_d160_s160_c32": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 158,
        "pixel_trim": True,
    },
    "e160_d160_s128_c0": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 158,
        "pixel_trim": True,
    },
    "e192_d192": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 190,
        "pixel_trim": True,
    },
}
EVAL_INFERENCE_BACKEND_CHOICES = ("auto", "sparse", "dense_varlen", "dense_batched")
DEFAULT_VIDEO_PAD_FRAMES = 1
DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING = 158
DEFAULT_VIDEO_PIXEL_TRIM = True
ACTIVITYNET_BUCKET = os.environ.get("COSMOS_TOKENIZER_BENCHMARK_BUCKET", "")
ACTIVITYNET_PREFIX = "datasets/long_activitynet/"  # Fixed 50-video benchmark subset (>=1000 frames, >=480p, seed=42)
ACTIVITYNET_ONLINE_PREFIX = "datasets/activitynet_online_400f_v1/"
ACTIVITYNET_CACHE_MANIFEST_FILENAME = ".activitynet_cache_manifest.json"
ACTIVITYNET_CREDENTIALS = "credentials/gcp_training.secret"
ACTIVITYNET_START_FRAME = 100  # Skip first N frames (avoids I-frame PSNR spike)
ACTIVITYNET_MIN_FRAMES = 1100  # Only evaluate videos with at least START+PROCESS frames
ACTIVITYNET_MIN_SHORT_SIDE = 480  # Only evaluate videos with min(H,W) >= this
ACTIVITYNET_PROCESS_FRAMES = 1000  # Number of frames to reconstruct (starting from START_FRAME)
ACTIVITYNET_BOUNDARY_RADIUS_FRAMES = 4  # Inspect the immediate ±4-frame neighborhood of each runtime boundary.
ACTIVITYNET_BOUNDARY_CONTEXT_RADIUS_FRAMES = 12  # Compare boundary frames against nearby non-boundary context.
ACTIVITYNET_OUTPUT_SYNC_TIMEOUT_SECONDS = 1800.0
ACTIVITYNET_OUTPUT_SYNC_POLL_SECONDS = 2.0
MOVIREC_FRAMES_PER_VIDEO = 75
MOVIREC_OFFICIAL_FPS = 15

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def normalize_requested_tasks(tasks: list[str]) -> list[str]:
    """Return tasks in CLI order with duplicates removed."""
    seen_tasks: set[str] = set()
    normalized_tasks: list[str] = []
    for task in tasks:
        if task in seen_tasks:
            continue
        seen_tasks.add(task)
        normalized_tasks.append(task)
    return normalized_tasks


def is_tokenbench_eval_task(task: str) -> bool:
    """Return whether one offline evaluation task is a TokenBench variant."""
    return task in TOKENBENCH_TASK_TO_DATASET


def get_tokenbench_dataset_for_task(task: str) -> str:
    """Return the TokenBench dataset name for one task-specific CLI entry."""
    try:
        return TOKENBENCH_TASK_TO_DATASET[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported TokenBench evaluation task: {task}") from exc


def get_tokenbench_runtime_preset_for_task(task: str, runtime_preset: str) -> str:
    """Return the concrete TokenBench runtime preset for one task."""
    if runtime_preset != TOKENBENCH_RESOLUTION_RUNTIME_PRESET:
        return runtime_preset
    try:
        return TOKENBENCH_TASK_RUNTIME_PRESET_DEFAULTS[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported TokenBench evaluation task: {task}") from exc


def get_tokenbench_boundary_padding_defaults(runtime_preset: str) -> dict[str, int | bool]:
    """Return boundary-padding defaults for one concrete TokenBench runtime preset."""
    return dict(TOKENBENCH_BOUNDARY_PADDING_PRESET_DEFAULTS.get(runtime_preset, {}))


def get_tokenbench_boundary_padding_defaults_for_task(task: str, runtime_preset: str) -> dict[str, int | bool]:
    """Return boundary-padding defaults after resolving per-task TokenBench runtime."""
    concrete_runtime_preset = get_tokenbench_runtime_preset_for_task(task, runtime_preset)
    return get_tokenbench_boundary_padding_defaults(concrete_runtime_preset)


def namespace_tokenbench_results(task: str, results: dict[str, float]) -> dict[str, float]:
    """Prefix TokenBench results with the task variant to avoid key collisions."""
    result_prefix = task.removeprefix("rec_")
    namespaced_results: dict[str, float] = {}
    for key, value in results.items():
        if not key.startswith("tokenbench_"):
            namespaced_results[key] = value
            continue
        metric_name = key.removeprefix("tokenbench_")
        namespaced_results[f"{result_prefix}_{metric_name}"] = value
    return namespaced_results


def namespace_reconstruction_results(task: str, results: dict[str, float]) -> dict[str, float]:
    """Prefix reconstruction results with their task to avoid key collisions."""
    result_prefix = f"{task.removeprefix('rec_')}_"
    return {f"{result_prefix}{key}": value for key, value in results.items()}


def build_model_phase_speed_results(
    *,
    result_prefix: str,
    sample_count: int | float,
    sample_unit: Literal["images", "videos"],
    model_timing: dict[str, float],
    frame_count: int | float | None = None,
) -> dict[str, float]:
    """Build model-only encode/decode timing and throughput metrics.

    ``model_total`` is encode + decode model time; it excludes dataloader, preprocessing,
    metric computation, gather, and FID/JEDi scoring. Video callers can provide
    ``frame_count`` to report length-normalized frame throughput alongside the
    legacy whole-video throughput.
    """
    prefix = result_prefix
    count = float(sample_count)
    encode_seconds = float(model_timing.get("model_encode_seconds", 0.0))
    decode_seconds = float(model_timing.get("model_decode_seconds", 0.0))
    total_seconds = float(model_timing.get("model_total_seconds", encode_seconds + decode_seconds))

    safe_encode_seconds = max(encode_seconds, 1e-12)
    safe_decode_seconds = max(decode_seconds, 1e-12)
    safe_total_seconds = max(total_seconds, 1e-12)
    results = {
        f"{prefix}model_encode_seconds": encode_seconds,
        f"{prefix}model_encode_{sample_unit}_per_second": count / safe_encode_seconds,
        f"{prefix}model_decode_seconds": decode_seconds,
        f"{prefix}model_decode_{sample_unit}_per_second": count / safe_decode_seconds,
        f"{prefix}model_total_seconds": total_seconds,
        f"{prefix}model_total_{sample_unit}_per_second": count / safe_total_seconds,
    }
    if frame_count is not None:
        frames = float(frame_count)
        results.update(
            {
                f"{prefix}model_encode_frames_per_second": frames / safe_encode_seconds,
                f"{prefix}model_decode_frames_per_second": frames / safe_decode_seconds,
                f"{prefix}model_total_frames_per_second": frames / safe_total_seconds,
            }
        )
    return results


def get_eval_results_filename(
    checkpoint_path: str,
    recon_model: str,
    evaluation_id: str | None = None,
) -> str:
    """Build the evaluation results filename for one run."""
    if evaluation_id is not None and (
        len(evaluation_id) != 16 or any(character not in "0123456789abcdef" for character in evaluation_id)
    ):
        raise ValueError(f"evaluation_id must be exactly 16 lowercase hexadecimal characters, got {evaluation_id!r}.")
    ckpt_stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    identity_suffix = f"_{evaluation_id}" if evaluation_id is not None else ""
    return f"eval_results_{ckpt_stem}_{recon_model}{identity_suffix}.json"


def get_default_fid_weights_path() -> str | None:
    """Return the cached torch-fidelity Inception checkpoint if it exists."""
    checkpoint_path = os.path.join(torch.hub.get_dir(), "checkpoints", FID_WEIGHTS_FILENAME)
    if os.path.exists(checkpoint_path):
        return checkpoint_path
    return None


def get_deterministic_eval_latent(
    z: Any,
    posterior_cls: type[Any] | None = None,
) -> Any:
    """Return a deterministic latent for evaluation.

    Reconstruction evaluation should decode the posterior mean rather than a
    random posterior sample so metrics are reproducible across different world
    sizes and rank layouts.
    """
    if posterior_cls is None:
        from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
            DiagonalGaussianDistribution,
        )

        posterior_cls = DiagonalGaussianDistribution

    posterior = posterior_cls(z)
    return z.replace(posterior.mode())


__all__ = [
    "ACTIVITYNET_BOUNDARY_CONTEXT_RADIUS_FRAMES",
    "ACTIVITYNET_BOUNDARY_RADIUS_FRAMES",
    "ACTIVITYNET_BUCKET",
    "ACTIVITYNET_CACHE_MANIFEST_FILENAME",
    "ACTIVITYNET_CREDENTIALS",
    "ACTIVITYNET_MIN_FRAMES",
    "ACTIVITYNET_MIN_SHORT_SIDE",
    "ACTIVITYNET_ONLINE_PREFIX",
    "ACTIVITYNET_OUTPUT_SYNC_POLL_SECONDS",
    "ACTIVITYNET_OUTPUT_SYNC_TIMEOUT_SECONDS",
    "ACTIVITYNET_PREFIX",
    "ACTIVITYNET_PROCESS_FRAMES",
    "ACTIVITYNET_START_FRAME",
    "DCAE_SUPPORTED_RECON_TASKS",
    "DENSE_RECON_MODELS",
    "DEFAULT_VIDEO_ENCODE_CHUNK_SIZE_BEFORE_PADDING",
    "DEFAULT_VIDEO_PAD_FRAMES",
    "DEFAULT_VIDEO_PIXEL_TRIM",
    "EVAL_INFERENCE_BACKEND_CHOICES",
    "EVAL_RECON_MODEL_CHOICES",
    "EVAL_TASK_CHOICES",
    "FID_WEIGHTS_FILENAME",
    "MOVIREC_FRAMES_PER_VIDEO",
    "MOVIREC_OFFICIAL_FPS",
    "MINIMAX_H3_SUPPORTED_RECON_TASKS",
    "KVAE_SUPPORTED_RECON_TASKS",
    "RECONSTRUCTION_RESULT_KEY_PREFIXES",
    "RECONSTRUCTION_SPEED_RESULT_SUFFIXES",
    "TOKENBENCH_BOUNDARY_PADDING_PRESET_DEFAULTS",
    "TOKENBENCH_RESOLUTION_RUNTIME_PRESET",
    "TOKENBENCH_RUNTIME_PRESETS",
    "TOKENBENCH_RUNTIME_PRESET_CHOICES",
    "TOKENBENCH_TASK_RUNTIME_PRESET_DEFAULTS",
    "TOKENBENCH_TASK_TO_DATASET",
    "WAN_SUPPORTED_RECON_TASKS",
    "build_model_phase_speed_results",
    "get_default_fid_weights_path",
    "get_deterministic_eval_latent",
    "get_eval_results_filename",
    "get_tokenbench_boundary_padding_defaults",
    "get_tokenbench_boundary_padding_defaults_for_task",
    "get_tokenbench_dataset_for_task",
    "get_tokenbench_runtime_preset_for_task",
    "is_tokenbench_eval_task",
    "namespace_reconstruction_results",
    "namespace_tokenbench_results",
    "normalize_requested_tasks",
]
