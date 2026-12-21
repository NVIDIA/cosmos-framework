# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# ruff: noqa: F401

"""Training callbacks for tokenizer training.

This module provides callbacks for:
    - Logging metrics to wandb
    - Visualizing reconstructions (SampleLogger)
    - Monitoring gradients and weights
    - Checkpointing

Usage with ImaginaireTrainer:
    ```python
    from cosmos_framework.callbacks.tokenizer.uniae import (
        MetricsLoggingCallback,
        SampleVisualizationCallback,
    )

    # Add to trainer callbacks
    trainer.callbacks.add(MetricsLoggingCallback(log_interval=50))
    trainer.callbacks.add(SampleVisualizationCallback(vis_interval=1000))
    ```
"""

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from loguru import logger as logging
from torchvision.utils import make_grid

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.callbacks.tokenizer.uniae import wandb_util
from cosmos_framework.callbacks.wandb import WandBCallback as ImaginaireWandBCallback
from cosmos_framework.data.tokenizer.visual.task_types import TaskFamily, task_type_is
from cosmos_framework.data.tokenizer.visual.vlm_prompt_format import densevl_add_vision_id_text
from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
    compute_tokenbench_frame_psnr_trace,
    is_tokenbench_task,
)
from cosmos_framework.parallelism import context as distributed

# Try to import wandb
try:
    import wandb

    HAS_WANDB = True
except ImportError:
    wandb = None  # type: ignore[assignment]
    HAS_WANDB = False


QWEN3_IM_END_TOKEN_ID = 151645
QWEN3_VISION_END_TOKEN_ID = 151653
QWEN3_NEWLINE_TOKEN_ID = 198
NEMOTRON_2B_EOS_TOKEN_ID = 11
NEMOTRON_2B_VISION_END_TOKEN_ID = 21
NEMOTRON_2B_NEWLINE_TOKEN_ID = 1010
ValidationMetricSummary = dict[str, float | int]
ValidationMetricAccumValue = float | int | ValidationMetricSummary
ValidationTemporalOverride = dict[str, int]
ValidationPerFrameTrace = dict[str, Any]
ValidationPerFrameTraceTargets = dict[str, dict[str, str]]
_TOKENBENCH_RUNTIME_SETTING_KEYS = frozenset(
    {"encoder_batch_frames", "decoder_window_frames", "decoder_stride_frames", "decoder_cache_frames"}
)

AUTORESEARCH_VALIDATION_RELATIVE_DIR = Path("autoresearch") / "online_validation"
AUTORESEARCH_VALIDATION_HISTORY_FILENAME = "history.jsonl"
AUTORESEARCH_VALIDATION_LATEST_FILENAME = "latest.json"
AUTORESEARCH_PRIMARY_METRIC_NAME = "autoresearch/composite_recon_score_v3"
AUTORESEARCH_VALIDATION_SUMMARY_VERSION = 3
VALIDATION_RECON_PREFIX = "val_recon"
VALIDATION_ROBUSTNESS_PREFIX = "val_robustness"
VALIDATION_UNDERSTANDING_PREFIX = "val_und"
AUTORESEARCH_RECON_SCORE_WEIGHTS = {
    "tokenbench_video_rec_480p_fps16": 1.8,
    "tokenbench_video_rec_720p_fps16": 1.0,
    "imagenet_image_rec": 0.8,
}
AUTORESEARCH_RECON_SCORE_METRICS = ("psnr", "ssim")
_VISION_BLOCK_PATTERN = re.compile(r"<\|vision_start\|>.*?<\|vision_end\|>", flags=re.DOTALL)
_FRAMEWISE_VIDEO_PLACEHOLDER_PATTERN = re.compile(
    r"(?:<\d+(?:\.\d+)?\s+seconds>\s*<image>\s*)+",
    flags=re.IGNORECASE,
)


def _normalize_tokenbench_runtime_settings(
    settings: ValidationTemporalOverride | None,
) -> ValidationTemporalOverride | None:
    """Return a validated copy of one TokenBench-style runtime setting dict."""
    if settings is None:
        return None
    normalized = {str(key): int(value) for key, value in settings.items()}
    missing_keys = _TOKENBENCH_RUNTIME_SETTING_KEYS - set(normalized)
    extra_keys = set(normalized) - _TOKENBENCH_RUNTIME_SETTING_KEYS
    if missing_keys or extra_keys:
        raise ValueError(
            "TokenBench runtime settings must contain exactly "
            f"{sorted(_TOKENBENCH_RUNTIME_SETTING_KEYS)}; "
            f"missing={sorted(missing_keys)}, extra={sorted(extra_keys)}."
        )
    for key in ("encoder_batch_frames", "decoder_window_frames", "decoder_stride_frames"):
        if normalized[key] <= 0:
            raise ValueError(f"TokenBench runtime setting {key!r} must be positive, got {normalized[key]}.")
    if normalized["decoder_cache_frames"] < 0:
        raise ValueError(
            "TokenBench runtime setting 'decoder_cache_frames' must be non-negative, "
            f"got {normalized['decoder_cache_frames']}."
        )
    return normalized


def _strip_generated_densevl_vision_ids(
    normalized_prompt: str,
    visual_media_types: list[str] | None,
) -> str:
    """Remove only the Dense-VL labels that replay prompt construction will restore."""
    if visual_media_types is None or normalized_prompt.count("<image>") != len(visual_media_types):
        return normalized_prompt
    normalized_media_types = [str(media_type).strip().lower() for media_type in visual_media_types]
    if any(media_type not in {"image", "video"} for media_type in normalized_media_types):
        return normalized_prompt
    media_type_counts = {media_type: normalized_media_types.count(media_type) for media_type in {"image", "video"}}
    if not any(media_count > 1 for media_count in media_type_counts.values()):
        return normalized_prompt

    media_type_ordinals = {"image": 0, "video": 0}
    for media_type in normalized_media_types:
        media_type_ordinals[media_type] += 1
        generated_label = densevl_add_vision_id_text(media_type, media_type_ordinals[media_type]).rstrip()
        normalized_prompt = re.sub(
            rf"{re.escape(generated_label)}\s*(?=<image>)",
            "",
            normalized_prompt,
            count=1,
        )
    return normalized_prompt


def _extract_vqa_question_text_from_prompt(
    prompt_text: str,
    family: str,
    visual_media_types: list[str] | None = None,
) -> str | None:
    """Recover the first user question from one serialized VQA prompt."""
    normalized_prompt = _VISION_BLOCK_PATTERN.sub("<image>", prompt_text)
    normalized_prompt = _FRAMEWISE_VIDEO_PLACEHOLDER_PATTERN.sub("<image>\n", normalized_prompt)
    normalized_prompt = _strip_generated_densevl_vision_ids(normalized_prompt, visual_media_types)

    if family == "qwen3":
        match = re.search(r"user\n(.*?)<\|im_end\|>", normalized_prompt, flags=re.DOTALL)
    elif family == "nemotron_2b":
        match = re.search(r"user\n(.*?)<\|im_end\|>", normalized_prompt, flags=re.DOTALL)
        if match is None:
            match = re.search(r"<SPECIAL_11>User\n(.*?)<SPECIAL_11>Assistant\n", normalized_prompt, flags=re.DOTALL)
        if match is None:
            match = re.search(r"User:\s*(.*?)\nAssistant:", normalized_prompt, flags=re.DOTALL)
    else:
        return None

    if match is None:
        return None

    question_text = match.group(1).strip()
    return question_text or None


def _write_json_atomic(output_path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON payload atomically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(output_path)


def _validation_key(task_type: str, metric_name: str) -> str:
    """Build the flattened validation metric key."""
    return f"{_validation_prefix(task_type, metric_name)}/{task_type}/{metric_name}"


def _validation_prefix(task_type: str, metric_name: str) -> str:
    """Return the top-level W&B namespace for one validation metric."""
    metric_leaf = metric_name.rsplit("/", maxsplit=1)[-1].lower()
    if (
        task_type_is(task_type, TaskFamily.IMAGE_VQA, TaskFamily.IMAGE_TEXT, TaskFamily.COCO_RETRIEVAL)
        or metric_leaf.startswith("itg_")
        or metric_leaf.startswith("imagenet_acc")
        or metric_leaf in {"acc1", "acc5"}
        or "accuracy" in metric_leaf
    ):
        return VALIDATION_UNDERSTANDING_PREFIX
    return VALIDATION_RECON_PREFIX


def _recon_validation_key(task_type: str, metric_name: str) -> str:
    """Build the flattened reconstruction-validation metric key."""
    return f"{VALIDATION_RECON_PREFIX}/{task_type}/{metric_name}"


def _default_validation_trace_display_name(task_type: str, family: str) -> str:
    """Return a readable default display name for one dynamic validation trace."""
    if task_type.startswith("tokenbench_video_rec_"):
        task_suffix = task_type.removeprefix("tokenbench_video_rec_")
        return f"{task_suffix}_{family}"
    if task_type.startswith("tokenbench_"):
        task_suffix = task_type.removeprefix("tokenbench_")
        return f"{task_suffix}_{family}"
    return f"{task_type}_{family}"


def _compute_autoresearch_component_score(psnr: float, ssim: float) -> float:
    """Compute the online scalar recon score without perceptual inference."""
    return 10.0 * psnr + 100.0 * ssim


def _build_autoresearch_recon_score(
    aggregated_metrics: dict[str, float],
    score_weights: dict[str, float] | None = None,
) -> tuple[float | None, dict[str, float], list[str]]:
    """Build the weighted autoresearch score from recon tasks and scalar metrics."""
    resolved_score_weights = score_weights or AUTORESEARCH_RECON_SCORE_WEIGHTS
    component_scores: dict[str, float] = {}
    missing_keys: list[str] = []

    for score_key, weight in resolved_score_weights.items():
        if score_key in aggregated_metrics:
            metric_value = aggregated_metrics[score_key]
            if not math.isfinite(metric_value):
                raise ValueError(f"Primary metric component {score_key!r} is non-finite: {metric_value!r}.")
            component_scores[score_key] = weight * metric_value
            continue
        if score_key.startswith(f"{VALIDATION_RECON_PREFIX}/") or score_key.startswith(
            f"{VALIDATION_UNDERSTANDING_PREFIX}/"
        ):
            missing_keys.append(score_key)
            continue

        task_type = score_key
        task_metric_values: dict[str, float] = {}
        for metric_name in AUTORESEARCH_RECON_SCORE_METRICS:
            key = _recon_validation_key(task_type, metric_name)
            if key not in aggregated_metrics:
                missing_keys.append(key)
                continue
            metric_value = aggregated_metrics[key]
            if not math.isfinite(metric_value):
                raise ValueError(f"Primary metric component {key!r} is non-finite: {metric_value!r}.")
            task_metric_values[metric_name] = metric_value
        if len(task_metric_values) != len(AUTORESEARCH_RECON_SCORE_METRICS):
            continue

        raw_score = _compute_autoresearch_component_score(
            psnr=task_metric_values["psnr"],
            ssim=task_metric_values["ssim"],
        )
        component_scores[task_type] = weight * raw_score

    if missing_keys:
        return None, component_scores, missing_keys

    primary_score = math.fsum(component_scores.values())
    if not math.isfinite(primary_score):
        raise ValueError(f"Primary metric aggregate is non-finite: {primary_score!r}.")
    return primary_score, component_scores, []


__all__ = [
    "AUTORESEARCH_PRIMARY_METRIC_NAME",
    "AUTORESEARCH_RECON_SCORE_METRICS",
    "AUTORESEARCH_RECON_SCORE_WEIGHTS",
    "AUTORESEARCH_VALIDATION_HISTORY_FILENAME",
    "AUTORESEARCH_VALIDATION_LATEST_FILENAME",
    "AUTORESEARCH_VALIDATION_RELATIVE_DIR",
    "AUTORESEARCH_VALIDATION_SUMMARY_VERSION",
    "NEMOTRON_2B_EOS_TOKEN_ID",
    "NEMOTRON_2B_NEWLINE_TOKEN_ID",
    "NEMOTRON_2B_VISION_END_TOKEN_ID",
    "QWEN3_IM_END_TOKEN_ID",
    "QWEN3_NEWLINE_TOKEN_ID",
    "QWEN3_VISION_END_TOKEN_ID",
    "VALIDATION_RECON_PREFIX",
    "VALIDATION_ROBUSTNESS_PREFIX",
    "VALIDATION_UNDERSTANDING_PREFIX",
    "ValidationMetricAccumValue",
    "ValidationMetricSummary",
    "ValidationPerFrameTrace",
    "ValidationPerFrameTraceTargets",
    "ValidationTemporalOverride",
]
