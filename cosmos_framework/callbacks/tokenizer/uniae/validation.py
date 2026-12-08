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

import numpy as np

from cosmos_framework.callbacks.tokenizer.uniae.common import (
    AUTORESEARCH_PRIMARY_METRIC_NAME,
    AUTORESEARCH_RECON_SCORE_WEIGHTS,
    AUTORESEARCH_VALIDATION_HISTORY_FILENAME,
    AUTORESEARCH_VALIDATION_LATEST_FILENAME,
    AUTORESEARCH_VALIDATION_RELATIVE_DIR,
    AUTORESEARCH_VALIDATION_SUMMARY_VERSION,
    HAS_WANDB,
    VALIDATION_RECON_PREFIX,
    VALIDATION_ROBUSTNESS_PREFIX,
    VALIDATION_UNDERSTANDING_PREFIX,
    Any,
    Callback,
    Path,
    ValidationMetricAccumValue,
    ValidationPerFrameTrace,
    ValidationPerFrameTraceTargets,
    ValidationTemporalOverride,
    _build_autoresearch_recon_score,
    _default_validation_trace_display_name,
    _normalize_tokenbench_runtime_settings,
    _validation_key,
    _write_json_atomic,
    compute_tokenbench_frame_psnr_trace,
    datetime,
    dist,
    distributed,
    is_tokenbench_task,
    json,
    logging,
    math,
    timezone,
    torch,
    wandb,
)
from cosmos_framework.data.tokenizer.visual.task_types import TaskFamily, task_type_is
from cosmos_framework.runtime.backends.precision import model_compute_autocast


def _build_latent_denoising_comparison_video(
    panels: dict[str, torch.Tensor],  # values: [T,3,H,W]
) -> torch.Tensor:  # returns [T,3,H_grid,W_grid]
    """Build a stable labeled two-column view from synchronized robustness-curve panels."""
    required_labels = ("Ground truth", "Clean")
    missing_labels = tuple(label for label in required_labels if label not in panels)
    if missing_labels:
        raise ValueError(f"Missing latent-denoising panels {missing_labels}; received {tuple(panels)}.")
    ordered_labels = (*required_labels, *(label for label in panels if label not in required_labels))
    reference_shape = tuple(panels[ordered_labels[0]].shape)
    if len(reference_shape) != 4 or reference_shape[1] != 3:
        raise ValueError(f"Expected comparison panels with shape [T,3,H,W], got {reference_shape}.")
    if any(tuple(panel.shape) != reference_shape for panel in panels.values()):
        raise ValueError("Latent-denoising comparison panels must have identical shapes.")

    from PIL import Image, ImageDraw

    _, _, height, width = reference_shape
    header_height = 32
    labeled_panels: list[torch.Tensor] = []
    for label in ordered_labels:
        panel = panels[label].detach().float().clamp(-1.0, 1.0).cpu()  # [T,3,H,W]
        panel_uint8 = ((panel + 1.0) * 127.5).round().to(torch.uint8)  # [T,3,H,W]
        header_image = Image.new("RGB", (width, header_height), color=(16, 16, 16))
        ImageDraw.Draw(header_image).text((10, 9), label, fill=(255, 255, 255))
        header_array = np.asarray(header_image).copy()  # [H_header,W,3]
        header = torch.from_numpy(header_array).permute(2, 0, 1).contiguous()  # [3,H_header,W]
        header_video = header.unsqueeze(0).expand(panel_uint8.shape[0], -1, -1, -1)  # [T,3,H_header,W]
        labeled_panel = torch.cat((header_video, panel_uint8), dim=2)  # [T,3,H+H_header,W]
        labeled_panels.append(labeled_panel)

    rows: list[torch.Tensor] = []
    for row_start in range(0, len(labeled_panels), 2):
        row_panels = labeled_panels[row_start : row_start + 2]
        if len(row_panels) == 1:
            blank_panel = torch.zeros_like(row_panels[0])  # [T,3,H+H_header,W]
            row_panels.append(blank_panel)
        row = torch.cat(tuple(row_panels), dim=3)  # [T,3,H+H_header,2W]
        rows.append(row)
    return torch.cat(tuple(rows), dim=2).contiguous()  # [T,3,R(H+H_header),2W]


class ValidationMetricsCallback(Callback):
    """Callback for logging validation metrics including zero-shot accuracy.

    Accumulates metrics across validation batches and logs aggregated results
    at the end of validation. Handles per-task-type metrics (e.g., image_text
    accuracy, image_rec PSNR).

    Args:
        log_to_wandb: Whether to log metrics to wandb.
    """

    _COMPACT_UNDERSTANDING_ITG_METRICS: tuple[str, ...] = ("itg_loss", "itg_token_accuracy", "itg_perplexity")
    # Keep W&B suitable for routine production monitoring. The complete
    # full-field diagnostic surface remains available in the local validation
    # summary for incident analysis and offline comparisons.
    _WANDB_ROBUSTNESS_METRIC_ALIASES: dict[str, str] = {
        "clean_fullfield_block_mae_u8_max": "artifact/block_mae_u8_max",
        "clean_fullfield_lowchroma_higherror_mae_gt30_chroma_lt8_block_fraction": (
            "artifact/lowchroma_severe_block_fraction"
        ),
        "clean_fullfield_lowchroma_higherror_mae_gt30_chroma_lt8_max_temporal_recurrence_fraction": (
            "artifact/lowchroma_severe_max_recurrence"
        ),
        "noise0p2_fullfield_tail_sensitivity_robustness_score": "noise0p2/tail_sensitivity_score",
        "latent_fullfield_signal_lowtail_to_median_ratio": "latent/signal_lowtail_to_median",
        "latent_fullfield_signal_min_to_median_ratio": "latent/signal_min_to_median",
        "latent_fullfield_posterior_to_signal_tail_ratio": "latent/posterior_to_signal_tail",
        "latent_fullfield_low_signal_tail_max_recurrence_fraction": "latent/low_signal_max_recurrence",
    }
    _ACTIVITYNET_RESULT_PREFIX: str = "activitynet_framewise_"
    _ACTIVITYNET_LPIPS_RESULT_PREFIX: str = "activitynet_framewise_lpips_"
    _LOCAL_ONLY_ROBUSTNESS_METRIC_KEYS: frozenset[str] = frozenset(
        {
            f"{VALIDATION_RECON_PREFIX}/tokenbench_480p_fps16_full_e16_d16_s16_c0/robustness_sample_count",
        }
    )

    def __init__(
        self,
        log_to_wandb: bool = True,
        write_local_summary: bool = True,
        primary_metric_name: str = AUTORESEARCH_PRIMARY_METRIC_NAME,
        primary_metric_weights: dict[str, float] | None = None,
        validation_temporal_overrides: dict[str, ValidationTemporalOverride] | None = None,
        validation_per_frame_psnr_trace_tasks: list[str] | None = None,
        validation_per_frame_psnr_trace_sample_keys: dict[str, str] | None = None,
        validation_per_frame_psnr_trace_display_names: dict[str, str] | None = None,
        validation_per_frame_psnr_trace_targets: ValidationPerFrameTraceTargets | None = None,
        validation_per_frame_psnr_trace_max_auto_targets_per_task: int | None = None,
        validation_per_frame_psnr_min_frames: int = 0,
        validation_tokenbench_online_pad_frames: int = 0,
        validation_tokenbench_online_encode_chunk_size_before_padding: int = 0,
        validation_tokenbench_online_pixel_trim: bool = False,
        validation_tokenbench_online_boundary_overrides: dict[str, dict[str, Any]] | None = None,
        validation_activitynet_online_num_videos: int = 0,
        validation_activitynet_online_start_frame: int = 100,
        validation_activitynet_online_process_frames: int = 1000,
        validation_activitynet_online_runtime_preset: str | None = None,
        validation_activitynet_online_runtime_settings: ValidationTemporalOverride | None = None,
        validation_activitynet_online_extra_runtime_settings: dict[str, ValidationTemporalOverride] | None = None,
        validation_activitynet_online_inference_backend: str = "sparse",
        validation_activitynet_online_pad_frames: int = 0,
        validation_activitynet_online_encode_chunk_size_before_padding: int = 0,
        validation_activitynet_online_pixel_trim: bool = False,
        validation_activitynet_online_compute_lpips: bool = False,
        validation_activitynet_online_credential_path: str | None = None,
        validation_activitynet_online_manifest_key: str | None = None,
        validation_activitynet_online_local_cache_dir: str | None = None,
        validation_activitynet_online_preprocessed_input: bool = False,
        validation_activitynet_online_fail_on_error: bool = False,
        validation_vision_online_enabled: bool = False,
        validation_vision_online_run_at_start: bool = False,
        validation_vision_online_interval: int = 0,
        validation_vision_online_data_root: str | None = None,
        validation_vision_online_credential_path: str | None = None,
        validation_vision_online_manifest_path: str | None = None,
        validation_vision_online_fail_on_error: bool = False,
        validation_vlmeval_online_enabled: bool = False,
        validation_vlmeval_online_run_at_start: bool = False,
        validation_vlmeval_online_interval: int = 0,
        validation_vlmeval_online_benchmarks: list[str | dict[str, Any]] | None = None,
        validation_vlmeval_online_work_dir: str | None = None,
        validation_vlmeval_online_vlmevalkit_path: str | None = None,
        validation_vlmeval_online_model_name: str = "uniae_online",
        validation_vlmeval_online_metric_prefix: str = f"{VALIDATION_UNDERSTANDING_PREFIX}/vlmeval",
        validation_vlmeval_online_patch_size: tuple[int, int, int] = (1, 16, 16),
        validation_vlmeval_online_min_resolution: tuple[int, int] = (384, 384),
        validation_vlmeval_online_max_resolution: tuple[int, int] = (384, 384),
        validation_vlmeval_online_min_pixels: int | None = None,
        validation_vlmeval_online_max_pixels: int | None = 384 * 384,
        validation_vlmeval_online_size_factor: int = 16,
        validation_vlmeval_online_temporal_padding_to: int = 1,
        validation_vlmeval_online_padding_type: str = "zero",
        validation_vlmeval_online_downsample_strategy: str = "single_pass",
        validation_vlmeval_online_max_new_tokens: int = 2048,
        validation_vlmeval_online_do_sample: bool = False,
        validation_vlmeval_online_temperature: float = 0.0,
        validation_vlmeval_online_answer_postprocess: str | None = "cosmos_reason2",
        validation_vlmeval_online_thinking_mode: str = "off",
        validation_vlmeval_online_system_prompt: str = "You are a helpful assistant.",
        validation_vlmeval_online_video_max_frames: int | None = 64,
        validation_vlmeval_online_video_max_pixels: int | None = None,
        validation_vlmeval_online_video_sampling_mode: str = "frame_indices",
        validation_vlmeval_online_plain_video_target_fps: float = 4.0,
        validation_vlmeval_online_plain_video_max_video_token_length: int = 12_288,
        validation_vlmeval_online_plain_video_min_fps_thres: int = 2,
        validation_vlmeval_online_plain_video_processor_min_height_width: int = 64,
        validation_vlmeval_online_plain_video_processor_patch_size: int = 16,
        validation_vlmeval_online_plain_video_processor_temporal_patch_size: int = 1,
        validation_vlmeval_online_plain_video_processor_merge_size: int = 2,
        validation_vlmeval_online_video_framewise_image_encoding: bool = False,
        validation_vlmeval_online_row_level_media_budget: bool = False,
        validation_vlmeval_online_max_context_tokens: int | None = None,
        validation_vlmeval_online_verbose: bool = False,
        validation_vlmeval_online_api_nproc: int = 1,
        validation_vlmeval_online_judge: str | None = None,
        validation_vlmeval_online_judge_args: str | dict[str, Any] | None = None,
        validation_vlmeval_online_judge_nproc: int = 1,
        validation_vlmeval_online_vlmeval_metric_root: str | None = None,
        validation_vlmeval_online_cache_root: str | None = None,
        validation_vlmeval_online_use_vlmeval_metric_score_parser: bool = True,
        validation_vlmeval_online_fail_on_error: bool = False,
    ) -> None:
        super().__init__()
        self.log_to_wandb = log_to_wandb
        self.write_local_summary = write_local_summary
        self.primary_metric_name = primary_metric_name
        self.primary_metric_weights = (
            dict(primary_metric_weights)
            if primary_metric_weights is not None
            else dict(AUTORESEARCH_RECON_SCORE_WEIGHTS)
        )
        self.validation_temporal_overrides = (
            {task_type: dict(settings) for task_type, settings in validation_temporal_overrides.items()}
            if validation_temporal_overrides is not None
            else {}
        )
        normalized_trace_targets: ValidationPerFrameTraceTargets = {}
        if validation_per_frame_psnr_trace_targets is not None:
            normalized_trace_targets = {
                str(task_type): {
                    str(sample_key): str(display_name) for sample_key, display_name in trace_targets.items()
                }
                for task_type, trace_targets in validation_per_frame_psnr_trace_targets.items()
            }
        elif validation_per_frame_psnr_trace_tasks is not None:
            normalized_trace_targets = {str(task_type): {} for task_type in validation_per_frame_psnr_trace_tasks}
            legacy_sample_keys = (
                {
                    str(task_type): str(sample_key)
                    for task_type, sample_key in validation_per_frame_psnr_trace_sample_keys.items()
                }
                if validation_per_frame_psnr_trace_sample_keys is not None
                else {}
            )
            legacy_display_names = (
                {
                    str(task_type): str(display_name)
                    for task_type, display_name in validation_per_frame_psnr_trace_display_names.items()
                }
                if validation_per_frame_psnr_trace_display_names is not None
                else {}
            )
            for task_type in normalized_trace_targets:
                legacy_sample_key = legacy_sample_keys.get(task_type)
                if legacy_sample_key is None:
                    continue
                normalized_trace_targets[task_type][legacy_sample_key] = legacy_display_names.get(
                    task_type,
                    task_type,
                )
        self._configured_validation_per_frame_psnr_trace_targets = {
            str(task_type): dict(trace_targets) for task_type, trace_targets in normalized_trace_targets.items()
        }
        self.validation_per_frame_psnr_trace_targets = {
            str(task_type): dict(trace_targets) for task_type, trace_targets in normalized_trace_targets.items()
        }
        self.validation_per_frame_psnr_trace_max_auto_targets_per_task = (
            None
            if validation_per_frame_psnr_trace_max_auto_targets_per_task is None
            else max(0, int(validation_per_frame_psnr_trace_max_auto_targets_per_task))
        )
        self.validation_per_frame_psnr_min_frames = int(validation_per_frame_psnr_min_frames)
        self.validation_tokenbench_online_pad_frames = max(0, int(validation_tokenbench_online_pad_frames))
        self.validation_tokenbench_online_encode_chunk_size_before_padding = max(
            0,
            int(validation_tokenbench_online_encode_chunk_size_before_padding),
        )
        self.validation_tokenbench_online_pixel_trim = bool(validation_tokenbench_online_pixel_trim)
        self.validation_tokenbench_online_boundary_overrides: dict[str, dict[str, int | bool]] = {}
        if validation_tokenbench_online_boundary_overrides is not None:
            for task_type, settings in validation_tokenbench_online_boundary_overrides.items():
                self.validation_tokenbench_online_boundary_overrides[str(task_type)] = {
                    "pad_frames": max(
                        0,
                        int(settings.get("pad_frames", self.validation_tokenbench_online_pad_frames)),
                    ),
                    "encode_chunk_size_before_padding": max(
                        0,
                        int(
                            settings.get(
                                "encode_chunk_size_before_padding",
                                self.validation_tokenbench_online_encode_chunk_size_before_padding,
                            )
                        ),
                    ),
                    "pixel_trim": bool(settings.get("pixel_trim", self.validation_tokenbench_online_pixel_trim)),
                }
        self.validation_activitynet_online_num_videos = max(0, int(validation_activitynet_online_num_videos))
        self.validation_activitynet_online_start_frame = max(0, int(validation_activitynet_online_start_frame))
        self.validation_activitynet_online_process_frames = max(1, int(validation_activitynet_online_process_frames))
        self.validation_activitynet_online_runtime_preset = (
            str(validation_activitynet_online_runtime_preset)
            if validation_activitynet_online_runtime_preset is not None
            else None
        )
        self.validation_activitynet_online_runtime_settings = _normalize_tokenbench_runtime_settings(
            validation_activitynet_online_runtime_settings
        )
        self.validation_activitynet_online_extra_runtime_settings: dict[str, ValidationTemporalOverride] = {}
        if validation_activitynet_online_extra_runtime_settings is not None:
            for runtime_suffix, runtime_settings in validation_activitynet_online_extra_runtime_settings.items():
                normalized_runtime_settings = _normalize_tokenbench_runtime_settings(runtime_settings)
                if normalized_runtime_settings is None:
                    continue
                runtime_suffix = str(runtime_suffix)
                if not runtime_suffix:
                    raise ValueError("ActivityNet online extra runtime suffix must be non-empty.")
                self.validation_activitynet_online_extra_runtime_settings[runtime_suffix] = normalized_runtime_settings
        self.validation_activitynet_online_inference_backend = str(validation_activitynet_online_inference_backend)
        self.validation_activitynet_online_pad_frames = max(0, int(validation_activitynet_online_pad_frames))
        self.validation_activitynet_online_encode_chunk_size_before_padding = max(
            0,
            int(validation_activitynet_online_encode_chunk_size_before_padding),
        )
        self.validation_activitynet_online_pixel_trim = bool(validation_activitynet_online_pixel_trim)
        self.validation_activitynet_online_compute_lpips = bool(validation_activitynet_online_compute_lpips)
        self.validation_activitynet_online_credential_path = (
            str(validation_activitynet_online_credential_path)
            if validation_activitynet_online_credential_path is not None
            else None
        )
        self.validation_activitynet_online_manifest_key = (
            str(validation_activitynet_online_manifest_key)
            if validation_activitynet_online_manifest_key is not None
            else None
        )
        self.validation_activitynet_online_local_cache_dir = (
            str(validation_activitynet_online_local_cache_dir)
            if validation_activitynet_online_local_cache_dir is not None
            else None
        )
        self.validation_activitynet_online_preprocessed_input = bool(validation_activitynet_online_preprocessed_input)
        self.validation_activitynet_online_fail_on_error = bool(validation_activitynet_online_fail_on_error)
        self.validation_vision_online_enabled = bool(validation_vision_online_enabled)
        self.validation_vision_online_run_at_start = bool(validation_vision_online_run_at_start)
        self.validation_vision_online_interval = max(0, int(validation_vision_online_interval))
        self.validation_vision_online_data_root = (
            str(validation_vision_online_data_root) if validation_vision_online_data_root is not None else None
        )
        self.validation_vision_online_credential_path = (
            str(validation_vision_online_credential_path)
            if validation_vision_online_credential_path is not None
            else None
        )
        self.validation_vision_online_manifest_path = (
            str(validation_vision_online_manifest_path) if validation_vision_online_manifest_path is not None else None
        )
        self.validation_vision_online_fail_on_error = bool(validation_vision_online_fail_on_error)
        self.validation_vlmeval_online_enabled = bool(validation_vlmeval_online_enabled)
        self.validation_vlmeval_online_run_at_start = bool(validation_vlmeval_online_run_at_start)
        self.validation_vlmeval_online_interval = max(0, int(validation_vlmeval_online_interval))
        self.validation_vlmeval_online_benchmarks = (
            list(validation_vlmeval_online_benchmarks) if validation_vlmeval_online_benchmarks is not None else []
        )
        self.validation_vlmeval_online_work_dir = (
            str(validation_vlmeval_online_work_dir) if validation_vlmeval_online_work_dir is not None else None
        )
        self.validation_vlmeval_online_vlmevalkit_path = (
            str(validation_vlmeval_online_vlmevalkit_path)
            if validation_vlmeval_online_vlmevalkit_path is not None
            else None
        )
        self.validation_vlmeval_online_model_name = str(validation_vlmeval_online_model_name)
        self.validation_vlmeval_online_metric_prefix = str(validation_vlmeval_online_metric_prefix)
        self.validation_vlmeval_online_patch_size = tuple(int(value) for value in validation_vlmeval_online_patch_size)
        self.validation_vlmeval_online_min_resolution = tuple(
            int(value) for value in validation_vlmeval_online_min_resolution
        )
        self.validation_vlmeval_online_max_resolution = tuple(
            int(value) for value in validation_vlmeval_online_max_resolution
        )
        self.validation_vlmeval_online_min_pixels = (
            int(validation_vlmeval_online_min_pixels) if validation_vlmeval_online_min_pixels is not None else None
        )
        self.validation_vlmeval_online_max_pixels = (
            int(validation_vlmeval_online_max_pixels) if validation_vlmeval_online_max_pixels is not None else None
        )
        self.validation_vlmeval_online_size_factor = int(validation_vlmeval_online_size_factor)
        self.validation_vlmeval_online_temporal_padding_to = int(validation_vlmeval_online_temporal_padding_to)
        self.validation_vlmeval_online_padding_type = str(validation_vlmeval_online_padding_type)
        self.validation_vlmeval_online_downsample_strategy = str(validation_vlmeval_online_downsample_strategy)
        self.validation_vlmeval_online_max_new_tokens = int(validation_vlmeval_online_max_new_tokens)
        self.validation_vlmeval_online_do_sample = bool(validation_vlmeval_online_do_sample)
        self.validation_vlmeval_online_temperature = float(validation_vlmeval_online_temperature)
        self.validation_vlmeval_online_answer_postprocess = (
            str(validation_vlmeval_online_answer_postprocess)
            if validation_vlmeval_online_answer_postprocess is not None
            else None
        )
        self.validation_vlmeval_online_thinking_mode = str(validation_vlmeval_online_thinking_mode).strip().lower()
        self.validation_vlmeval_online_system_prompt = str(validation_vlmeval_online_system_prompt)
        if self.validation_vlmeval_online_thinking_mode not in {"off", "on", "raw"}:
            raise ValueError(
                "validation_vlmeval_online_thinking_mode must be one of 'off', 'on', or 'raw', "
                f"got {validation_vlmeval_online_thinking_mode!r}."
            )
        self.validation_vlmeval_online_video_max_frames = (
            int(validation_vlmeval_online_video_max_frames)
            if validation_vlmeval_online_video_max_frames is not None
            else None
        )
        self.validation_vlmeval_online_video_max_pixels = (
            int(validation_vlmeval_online_video_max_pixels)
            if validation_vlmeval_online_video_max_pixels is not None
            else None
        )
        self.validation_vlmeval_online_video_sampling_mode = str(validation_vlmeval_online_video_sampling_mode)
        self.validation_vlmeval_online_plain_video_target_fps = float(validation_vlmeval_online_plain_video_target_fps)
        self.validation_vlmeval_online_plain_video_max_video_token_length = int(
            validation_vlmeval_online_plain_video_max_video_token_length
        )
        self.validation_vlmeval_online_plain_video_min_fps_thres = int(
            validation_vlmeval_online_plain_video_min_fps_thres
        )
        self.validation_vlmeval_online_plain_video_processor_min_height_width = int(
            validation_vlmeval_online_plain_video_processor_min_height_width
        )
        self.validation_vlmeval_online_plain_video_processor_patch_size = int(
            validation_vlmeval_online_plain_video_processor_patch_size
        )
        self.validation_vlmeval_online_plain_video_processor_temporal_patch_size = int(
            validation_vlmeval_online_plain_video_processor_temporal_patch_size
        )
        self.validation_vlmeval_online_plain_video_processor_merge_size = int(
            validation_vlmeval_online_plain_video_processor_merge_size
        )
        self.validation_vlmeval_online_video_framewise_image_encoding = bool(
            validation_vlmeval_online_video_framewise_image_encoding
        )
        self.validation_vlmeval_online_row_level_media_budget = bool(validation_vlmeval_online_row_level_media_budget)
        self.validation_vlmeval_online_max_context_tokens = (
            int(validation_vlmeval_online_max_context_tokens)
            if validation_vlmeval_online_max_context_tokens is not None
            else None
        )
        self.validation_vlmeval_online_verbose = bool(validation_vlmeval_online_verbose)
        self.validation_vlmeval_online_api_nproc = max(1, int(validation_vlmeval_online_api_nproc))
        self.validation_vlmeval_online_judge = (
            str(validation_vlmeval_online_judge) if validation_vlmeval_online_judge is not None else None
        )
        self.validation_vlmeval_online_judge_args = validation_vlmeval_online_judge_args
        self.validation_vlmeval_online_judge_nproc = max(1, int(validation_vlmeval_online_judge_nproc))
        self.validation_vlmeval_online_vlmeval_metric_root = (
            str(validation_vlmeval_online_vlmeval_metric_root)
            if validation_vlmeval_online_vlmeval_metric_root is not None
            else None
        )
        self.validation_vlmeval_online_cache_root = (
            str(validation_vlmeval_online_cache_root) if validation_vlmeval_online_cache_root is not None else None
        )
        self.validation_vlmeval_online_use_vlmeval_metric_score_parser = bool(
            validation_vlmeval_online_use_vlmeval_metric_score_parser
        )
        self.validation_vlmeval_online_fail_on_error = bool(validation_vlmeval_online_fail_on_error)
        # Accumulators: task_type -> metric_name -> list of values
        self._metrics_accum: dict[str, dict[str, list[ValidationMetricAccumValue]]] = {}
        self._validation_original_temporal_settings: ValidationTemporalOverride | None = None
        self._active_validation_override_task: str | None = None
        self._should_capture_per_frame_psnr_traces = True
        self._per_frame_psnr_traces: dict[str, ValidationPerFrameTrace] = {}
        self._per_frame_psnr_trace_history: dict[str, dict[int, ValidationPerFrameTrace]] = {}
        self._validation_is_startup = False
        self._tokenbench_robustness_sample_keys: dict[str, set[str]] = {}
        self._tokenbench_robustness_visualization_sample_keys: dict[str, str] = {}
        self._tokenbench_robustness_observed_counts: dict[str, dict[str, int]] = {}
        self._tokenbench_robustness_tail_positions: dict[str, dict[str, dict[str, Any]]] = {}
        self._logged_tokenbench_robustness_visualization = False

    def _run_activitynet_online_probe(self, model: Any) -> tuple[dict[str, float], dict[str, ValidationPerFrameTrace]]:
        """Run the fixed ActivityNet online-protocol probe on rank zero."""
        if self.validation_activitynet_online_num_videos <= 0 or not self._should_capture_per_frame_psnr_traces:
            return {}, {}

        # Keep the online probe off distributed collectives so it cannot reorder
        # default-process-group calls against the following VLMEval probe.
        if dist.is_initialized() and not distributed.is_rank0():
            return {}, {}

        from cosmos_framework.evaluation.tokenizer.visual.offline import (
            apply_tokenbench_runtime_settings,
            capture_tokenbench_runtime_settings,
            evaluate_activitynet_framewise_psnr,
            get_tokenbench_runtime_settings,
        )

        network = getattr(model, "network", None)
        if not isinstance(network, torch.nn.Module):
            return {}, {}

        try:
            device = next(network.parameters()).device
        except StopIteration:
            return {}, {}

        runtime_settings = capture_tokenbench_runtime_settings(model)
        runtime_override = self.validation_activitynet_online_runtime_settings
        if runtime_override is None and self.validation_activitynet_online_runtime_preset is not None:
            runtime_override = get_tokenbench_runtime_settings(self.validation_activitynet_online_runtime_preset)
        precision = str(getattr(getattr(model, "config", None), "precision", "bfloat16"))

        aggregated_metrics: dict[str, float] = {}

        activitynet_traces: dict[str, ValidationPerFrameTrace] = {}
        runtime_variants: list[tuple[str, ValidationTemporalOverride | None]] = [
            (self.validation_activitynet_online_runtime_preset or "config", runtime_override),
            *self.validation_activitynet_online_extra_runtime_settings.items(),
        ]
        for runtime_index, (trace_task_suffix, variant_runtime_override) in enumerate(runtime_variants):
            if runtime_index > 0 and runtime_settings is None and variant_runtime_override is not None:
                continue
            if runtime_settings is not None and variant_runtime_override is not None:
                apply_tokenbench_runtime_settings(model, variant_runtime_override)
            try:
                with model_compute_autocast(model):
                    results = evaluate_activitynet_framewise_psnr(
                        model=model,
                        recon_model="uniae",
                        device=device,
                        num_videos=self.validation_activitynet_online_num_videos,
                        start_frame=self.validation_activitynet_online_start_frame,
                        process_frames=self.validation_activitynet_online_process_frames,
                        rank=0,
                        world_size=1,
                        credential_path=self.validation_activitynet_online_credential_path,
                        output_dir=None,
                        save_videos=False,
                        inference_backend=self.validation_activitynet_online_inference_backend,
                        precision=precision,
                        pad_frames=self.validation_activitynet_online_pad_frames,
                        encode_chunk_size_before_padding=(
                            self.validation_activitynet_online_encode_chunk_size_before_padding
                        ),
                        pixel_trim=self.validation_activitynet_online_pixel_trim,
                        compute_lpips_traces=self.validation_activitynet_online_compute_lpips,
                        manifest_key=self.validation_activitynet_online_manifest_key,
                        local_cache_dir=self.validation_activitynet_online_local_cache_dir,
                        preprocessed_input=self.validation_activitynet_online_preprocessed_input,
                    )
            finally:
                if runtime_settings is not None:
                    apply_tokenbench_runtime_settings(model, runtime_settings)

            metric_task = "activitynet_online" if runtime_index == 0 else f"activitynet_online_{trace_task_suffix}"
            for result_key, result_value in results.items():
                if not result_key.startswith(self._ACTIVITYNET_LPIPS_RESULT_PREFIX):
                    continue
                if isinstance(result_value, bool) or not isinstance(result_value, int | float):
                    continue
                scalar_value = float(result_value)
                if not math.isfinite(scalar_value):
                    continue
                metric_name = result_key.removeprefix(self._ACTIVITYNET_RESULT_PREFIX)
                aggregated_metrics[f"{VALIDATION_RECON_PREFIX}/{metric_task}/{metric_name}"] = scalar_value

            psnr_values = results.get("activitynet_framewise_psnr_mean_curve")
            if isinstance(psnr_values, list) and psnr_values:
                display_name = f"activitynet_{trace_task_suffix}_mean"
                trace: ValidationPerFrameTrace = {
                    "task_type": f"activitynet_video_rec_mean_{trace_task_suffix}",
                    "sample_key": "activitynet_mean",
                    "num_frames": len(psnr_values),
                    "psnr_values": [float(value) for value in psnr_values],
                }
                lpips_values = results.get("activitynet_framewise_lpips_mean_curve")
                if isinstance(lpips_values, list) and lpips_values:
                    trace["lpips_values"] = [float(value) for value in lpips_values]
                activitynet_traces[display_name] = trace

        return aggregated_metrics, activitynet_traces

    def _should_run_vision_online_probe(self, iteration: int) -> bool:
        """Return whether the bounded task-space vision canary is due."""
        if not self.validation_vision_online_enabled:
            return False
        if self._validation_is_startup:
            return self.validation_vision_online_run_at_start
        if int(iteration) <= 0 and not self.validation_vision_online_run_at_start:
            return False
        if self.validation_vision_online_interval <= 0:
            return True
        return int(iteration) % self.validation_vision_online_interval == 0

    def _run_vision_online_probe(self, model: Any, iteration: int) -> dict[str, float]:
        """Run the pinned absolute vision canary on every distributed rank."""
        if not self._should_run_vision_online_probe(iteration):
            return {}
        from cosmos_framework.evaluation.tokenizer.visual.vision.online import run_online_vision_canary

        return run_online_vision_canary(
            model,
            data_root=self.validation_vision_online_data_root,
            credential_path=self.validation_vision_online_credential_path,
            manifest_path=self.validation_vision_online_manifest_path,
        )

    def _should_run_vlmeval_online_probe(self, iteration: int) -> bool:
        """Return whether the optional VLMEvalKit online probe is due."""
        if not self.validation_vlmeval_online_enabled:
            return False
        if not self.validation_vlmeval_online_benchmarks:
            return False
        if self._validation_is_startup:
            return self.validation_vlmeval_online_run_at_start
        if int(iteration) <= 0 and not self.validation_vlmeval_online_run_at_start:
            return False
        if self.validation_vlmeval_online_interval <= 0:
            return True
        return int(iteration) % self.validation_vlmeval_online_interval == 0

    @staticmethod
    def _activitynet_online_failed_across_ranks(local_failed: bool) -> bool:
        """Return a synchronized ActivityNet failure decision for every rank."""
        if not dist.is_initialized():
            return local_failed
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        failure_status = torch.tensor([int(local_failed)], dtype=torch.int32, device=device)  # [1]
        dist.all_reduce(failure_status, op=dist.ReduceOp.MAX)  # [1]
        return bool(failure_status.item())

    def _get_vlmeval_online_work_dir(self) -> str | None:
        """Return the output directory for VLMEvalKit prediction artifacts."""
        if self.validation_vlmeval_online_work_dir is not None:
            return self.validation_vlmeval_online_work_dir

        config = getattr(self, "config", None)
        if config is None or getattr(config, "job", None) is None:
            return None

        job_output_root = getattr(config.job, "path_local", None)
        if not job_output_root:
            return None
        return str(Path(job_output_root) / "vlmeval_online")

    def _sync_vlmeval_online_error(self, local_error: str | None, *, phase: str) -> str | None:
        """Synchronize one VLMEval failure phase with fixed-size tensors."""
        if not dist.is_initialized():
            return local_error

        rank = int(dist.get_rank())
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        failure_status = torch.tensor(
            [1 if local_error is not None else 0, rank if local_error is not None else -1],
            dtype=torch.int32,
            device=device,
        )  # [2]
        dist.all_reduce(failure_status, op=dist.ReduceOp.MAX)  # [2]

        if int(failure_status[0].item()) == 0:
            return None

        if local_error is not None:
            return f"rank {rank}: {local_error}"

        failed_rank = int(failure_status[1].item())
        if failed_rank >= 0:
            return f"rank {failed_rank}: VLMEval online {phase} failed on another rank"
        return f"VLMEval online {phase} failed on at least one rank"

    def _run_vlmeval_online_probe(self, model: Any, iteration: int) -> dict[str, float]:
        """Run the optional VLMEvalKit online probe across ranks and broadcast rank-0 metrics."""
        if not self._should_run_vlmeval_online_probe(iteration):
            return {}

        metrics: dict[str, float] = {}
        error_message: str | None = None
        broadcast_object_list: Any = None
        run_vlmeval_online_probe: Any = None
        import_error: str | None = None
        try:
            from cosmos_framework.evaluation.tokenizer.visual.vlmeval_online import (
                broadcast_vlmeval_object_list,
                run_vlmeval_online_probe,
            )

            broadcast_object_list = broadcast_vlmeval_object_list
        except Exception as exc:
            import_error = f"{type(exc).__name__}: {exc}"

        if dist.is_initialized():
            error_message = self._sync_vlmeval_online_error(import_error, phase="import/setup")
            if error_message is not None:
                broadcast_object_list = None
        elif import_error is not None:
            error_message = import_error

        if error_message is None:
            try:
                assert run_vlmeval_online_probe is not None
                metrics = run_vlmeval_online_probe(
                    model=model,
                    benchmarks=self.validation_vlmeval_online_benchmarks,
                    iteration=iteration,
                    work_dir=self._get_vlmeval_online_work_dir(),
                    vlmevalkit_path=self.validation_vlmeval_online_vlmevalkit_path,
                    model_name=self.validation_vlmeval_online_model_name,
                    metric_prefix=self.validation_vlmeval_online_metric_prefix,
                    patch_size=self.validation_vlmeval_online_patch_size,
                    min_resolution=self.validation_vlmeval_online_min_resolution,
                    max_resolution=self.validation_vlmeval_online_max_resolution,
                    min_pixels=self.validation_vlmeval_online_min_pixels,
                    max_pixels=self.validation_vlmeval_online_max_pixels,
                    size_factor=self.validation_vlmeval_online_size_factor,
                    temporal_padding_to=self.validation_vlmeval_online_temporal_padding_to,
                    padding_type=self.validation_vlmeval_online_padding_type,
                    downsample_strategy=self.validation_vlmeval_online_downsample_strategy,
                    max_new_tokens=self.validation_vlmeval_online_max_new_tokens,
                    do_sample=self.validation_vlmeval_online_do_sample,
                    temperature=self.validation_vlmeval_online_temperature,
                    answer_postprocess=self.validation_vlmeval_online_answer_postprocess,
                    thinking_mode=self.validation_vlmeval_online_thinking_mode,
                    system_prompt=self.validation_vlmeval_online_system_prompt,
                    video_max_frames=self.validation_vlmeval_online_video_max_frames,
                    video_max_pixels=self.validation_vlmeval_online_video_max_pixels,
                    video_sampling_mode=self.validation_vlmeval_online_video_sampling_mode,
                    plain_video_target_fps=self.validation_vlmeval_online_plain_video_target_fps,
                    plain_video_max_video_token_length=(
                        self.validation_vlmeval_online_plain_video_max_video_token_length
                    ),
                    plain_video_min_fps_thres=self.validation_vlmeval_online_plain_video_min_fps_thres,
                    plain_video_processor_min_height_width=(
                        self.validation_vlmeval_online_plain_video_processor_min_height_width
                    ),
                    plain_video_processor_patch_size=self.validation_vlmeval_online_plain_video_processor_patch_size,
                    plain_video_processor_temporal_patch_size=(
                        self.validation_vlmeval_online_plain_video_processor_temporal_patch_size
                    ),
                    plain_video_processor_merge_size=self.validation_vlmeval_online_plain_video_processor_merge_size,
                    video_framewise_image_encoding=self.validation_vlmeval_online_video_framewise_image_encoding,
                    row_level_media_budget=self.validation_vlmeval_online_row_level_media_budget,
                    max_context_tokens=self.validation_vlmeval_online_max_context_tokens,
                    verbose=self.validation_vlmeval_online_verbose,
                    api_nproc=self.validation_vlmeval_online_api_nproc,
                    judge=self.validation_vlmeval_online_judge,
                    judge_args=self.validation_vlmeval_online_judge_args,
                    judge_nproc=self.validation_vlmeval_online_judge_nproc,
                    vlmeval_metric_root=self.validation_vlmeval_online_vlmeval_metric_root,
                    cache_root=self.validation_vlmeval_online_cache_root,
                    use_vlmeval_metric_score_parser=self.validation_vlmeval_online_use_vlmeval_metric_score_parser,
                )
                failed_metrics = {
                    key: value for key, value in metrics.items() if key.endswith("/failed") and float(value) > 0.0
                }
                if self.validation_vlmeval_online_fail_on_error and failed_metrics:
                    failed_names = ", ".join(sorted(failed_metrics))
                    raise RuntimeError(f"VLMEval online reported failed benchmarks: {failed_names}")
            except Exception as exc:
                error_message = f"{type(exc).__name__}: {exc}"

            if dist.is_initialized():
                error_message = self._sync_vlmeval_online_error(error_message, phase="probe")

        is_rank0 = distributed.is_rank0()
        payload: list[object] = [metrics if is_rank0 else {}, error_message if is_rank0 else None]

        if dist.is_initialized():
            if broadcast_object_list is not None:
                broadcast_object_list(payload, src=0)
            else:
                dist.broadcast_object_list(payload, src=0)

        metrics_payload = payload[0]
        error_payload = payload[1]
        if isinstance(error_payload, str) and error_payload:
            if self.validation_vlmeval_online_fail_on_error:
                raise RuntimeError(f"VLMEval online probe failed: {error_payload}")
            if distributed.is_rank0():
                logging.warning(f"VLMEval online probe failed: {error_payload}")
            return {}

        if not isinstance(metrics_payload, dict):
            return {}
        return {str(key): float(value) for key, value in metrics_payload.items()}

    def _get_validation_network(self, model: Any) -> Any | None:
        """Return the underlying tokenizer network when available."""
        return getattr(model, "network", None)

    def _capture_validation_temporal_settings(self, model: Any) -> None:
        """Capture the default inference-time temporal settings before overrides."""
        if self._validation_original_temporal_settings is not None:
            return
        network = self._get_validation_network(model)
        if network is None or not hasattr(network, "num_sample_frames_batch_size"):
            return
        self._validation_original_temporal_settings = {
            "encoder_batch_frames": int(getattr(network, "num_sample_frames_batch_size")),
            "decoder_window_frames": int(
                getattr(
                    network, "inference_num_sample_frames_batch_size", getattr(network, "num_sample_frames_batch_size")
                )
            ),
            "decoder_stride_frames": int(
                getattr(network, "inference_num_sample_frames_stride", getattr(network, "num_sample_frames_batch_size"))
            ),
            "decoder_cache_frames": int(getattr(network, "inference_kv_cache_size", 0)),
        }

    def _apply_validation_temporal_settings(self, model: Any, settings: ValidationTemporalOverride) -> None:
        """Apply encoder/decoder inference chunk overrides to the tokenizer network."""
        network = self._get_validation_network(model)
        if network is None or not hasattr(network, "num_sample_frames_batch_size"):
            return
        network.num_sample_frames_batch_size = int(settings["encoder_batch_frames"])
        if hasattr(network, "inference_num_sample_frames_batch_size"):
            network.inference_num_sample_frames_batch_size = int(settings["decoder_window_frames"])
        if hasattr(network, "inference_num_sample_frames_stride"):
            network.inference_num_sample_frames_stride = int(
                settings.get("decoder_stride_frames", settings["decoder_window_frames"])
            )
        if hasattr(network, "inference_kv_cache_size"):
            network.inference_kv_cache_size = int(settings.get("decoder_cache_frames", 0))

    def on_validation_start(
        self,
        model: Any,
        dataloader_val: torch.utils.data.DataLoader,
        iteration: int = 0,
    ) -> None:
        """Prepare per-dataset temporal overrides for the upcoming validation pass."""
        trainer = getattr(self, "trainer", None)
        self._validation_is_startup = bool(getattr(trainer, "startup_validation_active", False))
        self._active_validation_override_task = None
        self._validation_original_temporal_settings = None
        self._per_frame_psnr_traces = {}
        self._tokenbench_robustness_sample_keys = {}
        self._tokenbench_robustness_visualization_sample_keys = {}
        self._tokenbench_robustness_observed_counts = {}
        self._tokenbench_robustness_tail_positions = {}
        self._logged_tokenbench_robustness_visualization = False
        self.validation_per_frame_psnr_trace_targets = {
            str(task_type): dict(trace_targets)
            for task_type, trace_targets in self._configured_validation_per_frame_psnr_trace_targets.items()
        }
        self._should_capture_per_frame_psnr_traces = True
        self._populate_dynamic_validation_trace_targets(dataloader_val)
        self._populate_tokenbench_robustness_targets(dataloader_val)
        if self.validation_temporal_overrides:
            self._capture_validation_temporal_settings(model)

    def _populate_tokenbench_robustness_targets(self, dataloader_val: Any) -> None:
        """Capture fixed-resolution robustness sample keys from TokenBench dataloaders."""
        dataloaders = getattr(dataloader_val, "dataloaders", None)
        if not isinstance(dataloaders, dict):
            return
        for task_type, dataloader in dataloaders.items():
            raw_sample_keys = getattr(dataloader, "tokenbench_robustness_sample_keys", ())
            if not isinstance(raw_sample_keys, list | tuple) or not raw_sample_keys:
                continue
            sample_keys = {str(sample_key) for sample_key in raw_sample_keys}
            visualization_sample_key = getattr(
                dataloader,
                "tokenbench_robustness_visualization_sample_key",
                None,
            )
            if visualization_sample_key is None or str(visualization_sample_key) not in sample_keys:
                raise ValueError(f"TokenBench robustness visualization key is invalid for task {task_type!r}.")
            self._tokenbench_robustness_sample_keys[str(task_type)] = sample_keys
            self._tokenbench_robustness_visualization_sample_keys[str(task_type)] = str(visualization_sample_key)
            self._tokenbench_robustness_observed_counts[str(task_type)] = {}
            self._tokenbench_robustness_tail_positions[str(task_type)] = {}

    def _populate_dynamic_validation_trace_targets(self, dataloader_val: Any) -> None:
        """Populate empty trace-target maps from TokenBench dataloader metadata."""
        dataloaders = getattr(dataloader_val, "dataloaders", None)
        if not isinstance(dataloaders, dict):
            return

        for task_type, trace_targets in list(self.validation_per_frame_psnr_trace_targets.items()):
            if trace_targets:
                continue
            dataloader = dataloaders.get(task_type)
            family_trace_sample_keys = getattr(dataloader, "tokenbench_family_trace_sample_keys", None)
            if not isinstance(family_trace_sample_keys, dict) or not family_trace_sample_keys:
                continue
            trace_items = list(family_trace_sample_keys.items())
            if self.validation_per_frame_psnr_trace_max_auto_targets_per_task is not None:
                trace_items = trace_items[: self.validation_per_frame_psnr_trace_max_auto_targets_per_task]
            self.validation_per_frame_psnr_trace_targets[task_type] = {
                str(sample_key): _default_validation_trace_display_name(task_type, str(family))
                for family, sample_key in trace_items
            }

    def on_validation_step_start(
        self,
        model: Any,
        data: dict[str, Any],
        iteration: int = 0,
    ) -> None:
        """Apply per-dataset inference-time temporal overrides before validation."""
        del iteration
        task_type = data.get("task_type")
        if not isinstance(task_type, str):
            return
        self._maybe_attach_tokenbench_boundary_padding(data, task_type)
        self._maybe_attach_tokenbench_robustness_selection(data, task_type)
        if not self.validation_temporal_overrides:
            return
        override = self.validation_temporal_overrides.get(task_type)
        if override is None:
            if (
                self._active_validation_override_task is not None
                and self._validation_original_temporal_settings is not None
            ):
                self._apply_validation_temporal_settings(model, self._validation_original_temporal_settings)
                self._active_validation_override_task = None
            return
        if task_type == self._active_validation_override_task:
            return
        self._capture_validation_temporal_settings(model)
        self._apply_validation_temporal_settings(model, override)
        self._active_validation_override_task = task_type

    def _maybe_attach_tokenbench_robustness_selection(self, data: dict[str, Any], task_type: str) -> None:
        """Mark batches selected for fixed-resolution latent-denoising validation."""
        data.pop("tokenbench_robustness_enabled", None)
        data.pop("tokenbench_robustness_visualization", None)
        sample_keys = self._tokenbench_robustness_sample_keys.get(task_type)
        if not sample_keys:
            return
        raw_sample_keys = data.get("__key__")
        if not isinstance(raw_sample_keys, list | tuple) or len(raw_sample_keys) != 1:
            raise ValueError("TokenBench robustness validation requires batch_size=1 and one stable __key__.")
        sample_key = str(raw_sample_keys[0])
        if sample_key not in sample_keys:
            return
        data["tokenbench_robustness_enabled"] = True
        data["tokenbench_robustness_visualization"] = (
            sample_key == self._tokenbench_robustness_visualization_sample_keys[task_type]
        )

    def _record_tokenbench_robustness_observation(self, data_batch: dict[str, Any], task_type: str) -> None:
        """Record one successfully completed fixed-canary validation batch."""
        if data_batch.get("tokenbench_robustness_enabled") is not True:
            return
        raw_sample_keys = data_batch.get("__key__")
        if not isinstance(raw_sample_keys, list | tuple) or len(raw_sample_keys) != 1:
            raise ValueError("TokenBench robustness observation requires one stable __key__.")
        sample_key = str(raw_sample_keys[0])
        expected_sample_keys = self._tokenbench_robustness_sample_keys.get(task_type, set())
        if sample_key not in expected_sample_keys:
            raise ValueError(f"Unexpected TokenBench robustness sample {sample_key!r} for task {task_type!r}.")
        observed_counts = self._tokenbench_robustness_observed_counts.setdefault(task_type, {})
        observed_counts[sample_key] = observed_counts.get(sample_key, 0) + 1

    def _record_tokenbench_robustness_tail_positions(
        self,
        data_batch: dict[str, Any],
        output_batch: dict[str, Any],
        task_type: str,
    ) -> None:
        """Record compact whole-field tail locations for cross-sample recurrence."""
        if data_batch.get("tokenbench_robustness_enabled") is not True:
            return
        raw_sample_keys = data_batch.get("__key__")
        if not isinstance(raw_sample_keys, list | tuple) or len(raw_sample_keys) != 1:
            raise ValueError("TokenBench robustness tail positions require one stable __key__.")
        sample_key = str(raw_sample_keys[0])
        payload = output_batch.get("latent_denoising_field_tail_positions")
        if not isinstance(payload, dict):
            raise RuntimeError(f"TokenBench robustness sample {sample_key!r} did not emit full-field tail positions.")
        position_count = payload.get("position_count")
        raw_positions = payload.get("positions")
        if isinstance(position_count, bool) or not isinstance(position_count, int) or position_count <= 0:
            raise ValueError("TokenBench robustness position_count must be a positive integer.")
        if not isinstance(raw_positions, dict) or not raw_positions:
            raise ValueError("TokenBench robustness tail positions must be a nonempty mapping.")
        positions: dict[str, list[int]] = {}
        for label, raw_indices in raw_positions.items():
            if not isinstance(raw_indices, list) or not raw_indices:
                raise ValueError(f"TokenBench robustness tail {label!r} must contain positions.")
            indices = [int(index) for index in raw_indices]
            if len(indices) != len(set(indices)) or any(index < 0 or index >= position_count for index in indices):
                raise ValueError(f"TokenBench robustness tail {label!r} contains invalid positions.")
            positions[str(label)] = indices
        task_records = self._tokenbench_robustness_tail_positions.setdefault(task_type, {})
        if sample_key in task_records:
            raise RuntimeError(f"TokenBench robustness tail positions duplicated sample {sample_key!r}.")
        task_records[sample_key] = {"position_count": position_count, "positions": positions}

    def _derive_tokenbench_robustness_recurrence(self) -> dict[str, float]:
        """Aggregate tail-location recurrence across every pinned full-field sample."""
        local_records = self._tokenbench_robustness_tail_positions
        gathered_records: list[dict[str, dict[str, dict[str, Any]]] | None]
        if dist.is_initialized():
            gathered_records = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_records, local_records)
        else:
            gathered_records = [local_records]

        global_records: dict[str, dict[str, dict[str, Any]]] = {}
        for rank_records in gathered_records:
            if not isinstance(rank_records, dict):
                raise RuntimeError("Invalid TokenBench robustness tail-position payload.")
            for task_type, sample_records in rank_records.items():
                task_records = global_records.setdefault(str(task_type), {})
                for sample_key, record in sample_records.items():
                    if sample_key in task_records:
                        raise RuntimeError(
                            f"TokenBench robustness tail positions duplicated sample {sample_key!r} globally."
                        )
                    task_records[str(sample_key)] = record

        metrics: dict[str, float] = {}
        for task_type, expected_sample_keys in self._tokenbench_robustness_sample_keys.items():
            task_records = global_records.get(task_type, {})
            if set(task_records) != expected_sample_keys:
                raise RuntimeError(
                    "TokenBench robustness tail positions must cover every pinned sample exactly once, got "
                    f"task={task_type!r}, expected={sorted(expected_sample_keys)}, actual={sorted(task_records)}."
                )
            position_counts = {int(record["position_count"]) for record in task_records.values()}
            if len(position_counts) != 1:
                raise RuntimeError(f"TokenBench robustness task {task_type!r} used inconsistent field geometries.")
            label_sets = {frozenset(record["positions"]) for record in task_records.values()}
            if len(label_sets) != 1:
                raise RuntimeError(f"TokenBench robustness task {task_type!r} emitted inconsistent tail labels.")
            sample_count = len(task_records)
            labels = next(iter(label_sets))
            for label in labels:
                recurrence = torch.zeros(next(iter(position_counts)), dtype=torch.int32)  # [Hp*Wp]
                for record in task_records.values():
                    recurrence[record["positions"][label]] += 1  # [K]
                if label == "latent_low_signal":
                    metric_label = "latent_fullfield_low_signal"
                elif label.endswith("_sensitivity"):
                    metric_label = f"{label.removesuffix('_sensitivity')}_fullfield_sensitivity"
                else:
                    metric_label = f"{label}_fullfield_error"
                metrics[f"{VALIDATION_RECON_PREFIX}/{task_type}/{metric_label}_tail_max_recurrence_fraction"] = float(
                    recurrence.max().item() / sample_count
                )
        return metrics

    def _validate_tokenbench_robustness_coverage(self) -> dict[str, int]:
        """Return verified global sample counts or fail unless every pinned canary completed exactly once."""
        if not self._tokenbench_robustness_sample_keys:
            return {}

        local_counts = self._tokenbench_robustness_observed_counts
        gathered_counts: list[dict[str, dict[str, int]] | None]
        if dist.is_initialized():
            gathered_counts = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_counts, local_counts)
        else:
            gathered_counts = [local_counts]

        global_counts: dict[str, dict[str, int]] = {}
        for rank_counts in gathered_counts:
            if not isinstance(rank_counts, dict):
                continue
            for task_type, sample_counts in rank_counts.items():
                if not isinstance(sample_counts, dict):
                    raise RuntimeError(f"Invalid TokenBench robustness coverage payload for task {task_type!r}.")
                task_counts = global_counts.setdefault(str(task_type), {})
                for sample_key, count in sample_counts.items():
                    normalized_sample_key = str(sample_key)
                    task_counts[normalized_sample_key] = task_counts.get(normalized_sample_key, 0) + int(count)

        failures: list[str] = []
        for task_type, expected_sample_keys in self._tokenbench_robustness_sample_keys.items():
            observed_counts = global_counts.get(task_type, {})
            missing = sorted(
                sample_key for sample_key in expected_sample_keys if observed_counts.get(sample_key, 0) == 0
            )
            duplicates = {
                sample_key: observed_counts[sample_key]
                for sample_key in sorted(expected_sample_keys)
                if observed_counts.get(sample_key, 0) > 1
            }
            unexpected = {
                sample_key: count
                for sample_key, count in sorted(observed_counts.items())
                if sample_key not in expected_sample_keys
            }
            if missing or duplicates or unexpected:
                failures.append(
                    f"task={task_type!r}, missing={missing}, duplicates={duplicates}, unexpected={unexpected}"
                )
        if failures:
            raise RuntimeError(
                "TokenBench robustness canary coverage must contain every pinned sample exactly once globally: "
                + "; ".join(failures)
            )
        return {
            task_type: sum(global_counts.get(task_type, {}).values())
            for task_type in self._tokenbench_robustness_sample_keys
        }

    def _maybe_attach_tokenbench_boundary_padding(self, data: dict[str, Any], task_type: str) -> None:
        """Attach online TokenBench boundary-padding settings to the current batch."""
        boundary_keys = (
            "tokenbench_pad_frames",
            "tokenbench_encode_chunk_size_before_padding",
            "tokenbench_pixel_trim",
        )
        task_boundary_settings = self.validation_tokenbench_online_boundary_overrides.get(task_type)
        pad_frames = (
            int(task_boundary_settings["pad_frames"])
            if task_boundary_settings is not None
            else self.validation_tokenbench_online_pad_frames
        )
        if not is_tokenbench_task(task_type) or pad_frames <= 0:
            for key in boundary_keys:
                data.pop(key, None)
            return
        encode_chunk_size_before_padding = (
            int(task_boundary_settings["encode_chunk_size_before_padding"])
            if task_boundary_settings is not None
            else self.validation_tokenbench_online_encode_chunk_size_before_padding
        )
        pixel_trim = (
            bool(task_boundary_settings["pixel_trim"])
            if task_boundary_settings is not None
            else self.validation_tokenbench_online_pixel_trim
        )
        data["tokenbench_pad_frames"] = pad_frames
        data["tokenbench_encode_chunk_size_before_padding"] = encode_chunk_size_before_padding
        data["tokenbench_pixel_trim"] = pixel_trim

    def _get_local_summary_paths(self) -> tuple[Path, Path] | None:
        """Return the local summary paths for online validation artifacts."""
        config = getattr(self, "config", None)
        if config is None or getattr(config, "job", None) is None:
            return None

        job_output_root = getattr(config.job, "path_local", None)
        if not job_output_root:
            return None

        summary_dir = Path(job_output_root) / AUTORESEARCH_VALIDATION_RELATIVE_DIR
        latest_path = summary_dir / AUTORESEARCH_VALIDATION_LATEST_FILENAME
        history_path = summary_dir / AUTORESEARCH_VALIDATION_HISTORY_FILENAME
        return latest_path, history_path

    def _write_local_validation_summary(self, aggregated: dict[str, float], iteration: int) -> None:
        """Persist machine-readable online validation summaries for autoresearch."""
        summary_paths = self._get_local_summary_paths()
        if summary_paths is None:
            return

        latest_path, history_path = summary_paths
        primary_metric, component_scores, missing_keys = _build_autoresearch_recon_score(
            aggregated,
            score_weights=self.primary_metric_weights,
        )
        payload = {
            "summary_version": AUTORESEARCH_VALIDATION_SUMMARY_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "iteration": iteration,
            "primary_metric_name": self.primary_metric_name,
            "primary_metric": primary_metric,
            "primary_metric_direction": "higher",
            "missing_primary_metric_keys": missing_keys,
            "score_components": component_scores,
            "metrics": dict(sorted(aggregated.items())),
        }

        latest_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(latest_path, payload)
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

        logging.info(f"[Validation Iter {iteration}] wrote local summary to {latest_path}")

    @staticmethod
    def _select_compact_vqa_task(aggregated: dict[str, float]) -> str | None:
        """Return the VQA task used for compact understanding aliases."""
        candidate_tasks: list[str] = []
        prefix = f"{VALIDATION_UNDERSTANDING_PREFIX}/"
        for key in aggregated:
            if not key.startswith(prefix) or not key.endswith("/itg_loss"):
                continue
            parts = key.split("/")
            if len(parts) != 3:
                continue
            task_type = parts[1]
            if task_type_is(task_type, TaskFamily.IMAGE_VQA):
                candidate_tasks.append(task_type)

        if not candidate_tasks:
            return None
        return sorted(candidate_tasks)[0]

    def _add_compact_understanding_aliases(self, aggregated: dict[str, float]) -> None:
        """Add compact VQA aliases to the detailed local validation metrics."""
        task_type = self._select_compact_vqa_task(aggregated)
        if task_type is None:
            return

        for metric_name in self._COMPACT_UNDERSTANDING_ITG_METRICS:
            source_key = f"{VALIDATION_UNDERSTANDING_PREFIX}/{task_type}/{metric_name}"
            if source_key in aggregated:
                aggregated[f"{VALIDATION_UNDERSTANDING_PREFIX}/{metric_name}"] = aggregated[source_key]

    def _wandb_validation_payload(self, aggregated: dict[str, float]) -> dict[str, float]:
        """Build the W&B validation payload while keeping local summaries detailed."""
        understanding_prefix = f"{VALIDATION_UNDERSTANDING_PREFIX}/"
        vlmeval_prefix = f"{understanding_prefix}vlmeval/"
        reconstruction_prefix = f"{VALIDATION_RECON_PREFIX}/"
        payload: dict[str, float] = {}
        for key, value in aggregated.items():
            if key in self._LOCAL_ONLY_ROBUSTNESS_METRIC_KEYS:
                continue
            if key.startswith(understanding_prefix):
                if not key.startswith(vlmeval_prefix) or not key.endswith("/overall_score"):
                    continue
                task_name = key.removeprefix(vlmeval_prefix).removesuffix("/overall_score")
                if not task_name or "/" in task_name:
                    continue
                payload[f"{vlmeval_prefix}{task_name}/overall_score"] = value
                continue
            if key.startswith(reconstruction_prefix) and "/" in key.removeprefix(reconstruction_prefix):
                task_type, metric_name = key.removeprefix(reconstruction_prefix).rsplit("/", maxsplit=1)
                if "fullfield" in metric_name:
                    robustness_alias = self._WANDB_ROBUSTNESS_METRIC_ALIASES.get(metric_name)
                    if robustness_alias is not None:
                        payload[f"{VALIDATION_ROBUSTNESS_PREFIX}/{task_type}/{robustness_alias}"] = value
                    continue
            payload[key] = value
        return payload

    @staticmethod
    def _derive_latent_denoising_metrics(aggregated: dict[str, float]) -> None:
        """Replace internal exact-MSE components with concise denoising signals."""
        components_by_task: dict[str, dict[str, float]] = {}
        for key in list(aggregated):
            task_prefix, metric_name = key.rsplit("/", maxsplit=1)
            if not metric_name.startswith("__latent_denoising_"):
                continue
            components_by_task.setdefault(task_prefix, {})[metric_name] = aggregated.pop(key)

        epsilon = 1e-12
        for task_prefix, components in components_by_task.items():
            for metric_name, value in components.items():
                latent_prefix = "__latent_denoising_latent_"
                if metric_name.startswith(latent_prefix):
                    aggregated[f"{task_prefix}/latent_{metric_name.removeprefix(latent_prefix)}"] = value
            clean_field_prefix = "__latent_denoising_clean_field_"
            clean_field_mse_by_label = {
                metric_name.removeprefix(clean_field_prefix).removesuffix("_mse"): field_mse
                for metric_name, field_mse in components.items()
                if metric_name.startswith(clean_field_prefix) and metric_name.endswith("_mse")
            }
            for field_label, clean_field_mse in clean_field_mse_by_label.items():
                aggregated[f"{task_prefix}/clean_{field_label}_psnr"] = 10.0 * math.log10(
                    4.0 / max(clean_field_mse, epsilon)
                )

            tail_scores: dict[tuple[str, str], list[float]] = {}
            sensitivity_tail_scores: dict[tuple[str, str], list[float]] = {}
            for metric_name, field_mse in components.items():
                if (
                    not metric_name.startswith("__latent_denoising_")
                    or "_field_" not in metric_name
                    or not metric_name.endswith("_mse")
                ):
                    continue
                point_and_field = metric_name.removeprefix("__latent_denoising_").removesuffix("_mse")
                point_label, field_label = point_and_field.split("_field_", maxsplit=1)
                if point_label == "clean":
                    continue
                aggregated[f"{task_prefix}/{point_label}_{field_label}_psnr"] = 10.0 * math.log10(
                    4.0 / max(field_mse, epsilon)
                )
                if point_label.endswith("_sensitivity"):
                    clean_field_mse = clean_field_mse_by_label.get(field_label)
                    if clean_field_mse is None:
                        continue
                    source_point_label = point_label.removesuffix("_sensitivity")
                    sensitivity_score = (
                        100.0
                        * max(clean_field_mse, epsilon)
                        / (max(clean_field_mse, epsilon) + max(field_mse, epsilon))
                    )
                    aggregated[f"{task_prefix}/{source_point_label}_{field_label}_sensitivity_robustness_score"] = (
                        sensitivity_score
                    )
                    for tail_marker in ("_blocktail", "_spatialtail"):
                        if tail_marker in field_label:
                            base_field_label = field_label.split(tail_marker, maxsplit=1)[0]
                            sensitivity_tail_scores.setdefault((source_point_label, base_field_label), []).append(
                                sensitivity_score
                            )
                            break
                    continue
                clean_field_mse = clean_field_mse_by_label.get(field_label)
                if clean_field_mse is None:
                    continue
                # For blockmax fields this compares the independently worst clean and noisy envelopes;
                # it is deliberately not a paired same-block degradation metric.
                drop_db = 10.0 * math.log10(max(field_mse, epsilon) / max(clean_field_mse, epsilon))
                robustness_score = 100.0 * min(
                    1.0,
                    max(clean_field_mse, epsilon) / max(field_mse, epsilon),
                )
                aggregated[f"{task_prefix}/{point_label}_{field_label}_drop_db"] = drop_db
                aggregated[f"{task_prefix}/{point_label}_{field_label}_robustness_score"] = robustness_score
                for tail_marker in ("_blocktail", "_spatialtail"):
                    if tail_marker in field_label:
                        base_field_label = field_label.split(tail_marker, maxsplit=1)[0]
                        tail_scores.setdefault((point_label, base_field_label), []).append(robustness_score)
                        break

            for (point_label, base_field_label), scores in tail_scores.items():
                if len(scores) == 2:
                    aggregated[f"{task_prefix}/{point_label}_{base_field_label}_tail_robustness_score"] = min(scores)
            for (point_label, base_field_label), scores in sensitivity_tail_scores.items():
                if len(scores) == 2:
                    aggregated[f"{task_prefix}/{point_label}_{base_field_label}_tail_sensitivity_robustness_score"] = (
                        min(scores)
                    )

    def on_validation_step_end(
        self,
        model: Any,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, Any],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Accumulate validation metrics from each batch.

        Args:
            model: The model.
            data_batch: Input data batch.
            output_batch: Output from validation_step.
            loss: Loss tensor.
            iteration: Current iteration.
        """
        task_type = output_batch.get("task_type", "unknown")
        metrics = output_batch.get("metrics", {})
        self._record_tokenbench_robustness_observation(data_batch, str(task_type))
        self._record_tokenbench_robustness_tail_positions(data_batch, output_batch, str(task_type))

        comparison_panels = output_batch.get("latent_denoising_visualization")
        if (
            not self._logged_tokenbench_robustness_visualization
            and self.log_to_wandb
            and distributed.is_rank0()
            and isinstance(comparison_panels, dict)
        ):
            comparison_video = _build_latent_denoising_comparison_video(comparison_panels)  # [T,3,H_grid,W_grid]
            if HAS_WANDB and wandb.run is not None:
                wandb.log(
                    {
                        "vis/vae_video_rec_robustness": wandb.Video(
                            comparison_video.numpy(),
                            fps=16,
                            format="mp4",
                        )
                    },
                    step=iteration,
                )
            self._logged_tokenbench_robustness_visualization = True

        if not metrics:
            return

        if task_type not in self._metrics_accum:
            self._metrics_accum[task_type] = {}

        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.item()
            if key not in self._metrics_accum[task_type]:
                self._metrics_accum[task_type][key] = []
            self._metrics_accum[task_type][key].append(value)

        if (
            self._should_capture_per_frame_psnr_traces
            and task_type in self.validation_per_frame_psnr_trace_targets
            and is_tokenbench_task(task_type)
        ):
            trace_inputs = output_batch.get("trace_inputs")
            trace_reconstructions = output_batch.get("trace_reconstructions")
            sample_key = "unknown"
            raw_key = data_batch.get("__key__")
            if isinstance(raw_key, list) and raw_key:
                sample_key = str(raw_key[0])
            elif isinstance(raw_key, tuple) and raw_key:
                sample_key = str(raw_key[0])
            elif isinstance(raw_key, str):
                sample_key = raw_key
            display_name = self.validation_per_frame_psnr_trace_targets[task_type].get(sample_key)
            if display_name in self._per_frame_psnr_traces:
                return
            if (
                isinstance(trace_inputs, torch.Tensor)
                and isinstance(trace_reconstructions, torch.Tensor)
                and trace_inputs.ndim == 4
                and trace_reconstructions.ndim == 4
                and trace_inputs.shape == trace_reconstructions.shape
                and trace_inputs.shape[0] >= self.validation_per_frame_psnr_min_frames
                and display_name is not None
            ):
                psnr_values = compute_tokenbench_frame_psnr_trace(
                    trace_inputs,  # [T,C,H,W]
                    trace_reconstructions,  # [T,C,H,W]
                )
                self._per_frame_psnr_traces[display_name] = {
                    "task_type": task_type,
                    "sample_key": sample_key,
                    "num_frames": int(trace_inputs.shape[0]),
                    "psnr_values": psnr_values,
                }

    def on_validation_end(self, model: Any, iteration: int = 0) -> None:
        """Log aggregated validation metrics including FID.

        Args:
            model: The model.
            iteration: Current iteration.
        """
        import torch.distributed as dist

        aggregated = {}
        robustness_sample_counts = self._validate_tokenbench_robustness_coverage()
        robustness_recurrence_metrics = self._derive_tokenbench_robustness_recurrence()

        def finite_max(
            values: list[ValidationMetricAccumValue],
            *,
            metric_name: str,
            synchronize_failure: bool,
        ) -> float:
            maxima = [float(value["max"]) for value in values if isinstance(value, dict) and "max" in value]
            if len(maxima) != len(values) or not all(math.isfinite(value) for value in maxima):
                # Distributed ranks must reach the same collective before failing. Positive infinity survives
                # the MAX reduction and then makes every rank reject the same metric below.
                if synchronize_failure:
                    return math.inf
                raise RuntimeError(f"Validation maximum metric {metric_name!r} contains invalid values.")
            return max(maxima)

        if self._validation_original_temporal_settings is not None:
            self._apply_validation_temporal_settings(model, self._validation_original_temporal_settings)
            self._validation_original_temporal_settings = None
            self._active_validation_override_task = None

        if dist.is_initialized():
            local_keys: set[tuple[str, str, str]] = set()
            for task_type, metrics in self._metrics_accum.items():
                for metric_name, values in metrics.items():
                    if not values:
                        continue
                    reduction = "max" if isinstance(values[0], dict) and "max" in values[0] else "mean"
                    local_keys.add((task_type, metric_name, reduction))

            all_keys_list: list[set[tuple[str, str, str]] | None] = [None] * dist.get_world_size()
            dist.all_gather_object(all_keys_list, local_keys)
            global_schema: dict[tuple[str, str], str] = {}
            for rank_keys in all_keys_list:
                if not isinstance(rank_keys, set):
                    raise RuntimeError("Invalid distributed validation metric schema.")
                for task_type, metric_name, reduction in rank_keys:
                    key = (task_type, metric_name)
                    previous = global_schema.setdefault(key, reduction)
                    if previous != reduction:
                        raise RuntimeError(
                            f"Validation metric {key!r} used inconsistent reductions {previous!r} and {reduction!r}."
                        )

            max_entries: list[tuple[str, str, float]] = []
            mean_entries: list[tuple[str, str, float, float]] = []
            for (task_type, metric_name), reduction in sorted(global_schema.items()):
                values = self._metrics_accum.get(task_type, {}).get(metric_name, [])
                uses_summary_dict = (
                    bool(values) and isinstance(values[0], dict) and "sum" in values[0] and "count" in values[0]
                )
                uses_max_summary = reduction == "max"
                if values:
                    if uses_summary_dict:
                        local_sum = sum(v["sum"] for v in values)
                        local_count = sum(v["count"] for v in values)
                    elif uses_max_summary:
                        local_max = finite_max(values, metric_name=metric_name, synchronize_failure=True)
                    else:
                        scalar_values = [float(v) for v in values]
                        local_sum = sum(scalar_values)
                        local_count = len(values)
                elif uses_max_summary:
                    local_max = -math.inf
                else:
                    local_sum = 0.0
                    local_count = 0

                if uses_max_summary:
                    max_entries.append((task_type, metric_name, local_max))
                else:
                    mean_entries.append((task_type, metric_name, float(local_sum), float(local_count)))

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if max_entries:
                max_tensor = torch.tensor(  # [M]
                    [local_max for _task_type, _metric_name, local_max in max_entries],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(max_tensor, op=dist.ReduceOp.MAX)  # [M]
                finite_maxima = torch.isfinite(max_tensor)  # [M]
                if not bool(finite_maxima.all().item()):
                    invalid_metrics = [
                        _validation_key(task_type, metric_name)
                        for (task_type, metric_name, _local_max), is_finite in zip(
                            max_entries,
                            finite_maxima.cpu().tolist(),
                            strict=True,
                        )
                        if not is_finite
                    ]
                    raise RuntimeError(f"Non-finite distributed validation maxima for {invalid_metrics}.")
                for (task_type, metric_name, _local_max), value in zip(
                    max_entries,
                    max_tensor.cpu().tolist(),
                    strict=True,
                ):
                    aggregated[_validation_key(task_type, metric_name)] = float(value)

            if mean_entries:
                sum_tensor = torch.tensor(  # [K]
                    [local_sum for _task_type, _metric_name, local_sum, _local_count in mean_entries],
                    dtype=torch.float64,
                    device=device,
                )
                count_tensor = torch.tensor(  # [K]
                    [local_count for _task_type, _metric_name, _local_sum, local_count in mean_entries],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(sum_tensor, op=dist.ReduceOp.SUM)  # [K]
                dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)  # [K]
                for (task_type, metric_name, _local_sum, _local_count), total, count in zip(
                    mean_entries,
                    sum_tensor.cpu().tolist(),
                    count_tensor.cpu().tolist(),
                    strict=True,
                ):
                    aggregated[_validation_key(task_type, metric_name)] = total / count if count > 0 else 0.0
        else:
            for task_type, metrics in self._metrics_accum.items():
                for metric_name, values in metrics.items():
                    uses_summary_dict = (
                        bool(values) and isinstance(values[0], dict) and "sum" in values[0] and "count" in values[0]
                    )
                    uses_max_summary = bool(values) and isinstance(values[0], dict) and "max" in values[0]
                    if values:
                        if uses_summary_dict:
                            local_sum = sum(v["sum"] for v in values)
                            local_count = sum(v["count"] for v in values)
                        elif uses_max_summary:
                            avg_value = finite_max(values, metric_name=metric_name, synchronize_failure=False)
                        else:
                            scalar_values = [float(v) for v in values]
                            local_sum = sum(scalar_values)
                            local_count = len(values)
                        if not uses_max_summary:
                            avg_value = local_sum / local_count if local_count > 0 else 0.0
                        key = _validation_key(task_type, metric_name)
                        aggregated[key] = avg_value

        self._derive_latent_denoising_metrics(aggregated)
        aggregated.update(robustness_recurrence_metrics)
        for task_type, sample_count in robustness_sample_counts.items():
            aggregated[f"{VALIDATION_RECON_PREFIX}/{task_type}/robustness_sample_count"] = float(sample_count)

        # FID computation: all ranks must call compute() together for proper sync.
        # torchmetrics FID uses internal all-reduce to aggregate features across ranks.

        if hasattr(model, "fid_metric") and model.fid_metric is not None:
            try:
                # Barrier ensures all ranks are ready before compute
                if dist.is_initialized():
                    dist.barrier()
                # All ranks call compute() - torchmetrics handles the sync internally
                fid_value = model.fid_metric.compute()
                # Only rank 0 logs the result
                if distributed.is_rank0() and math.isfinite(float(fid_value)):
                    aggregated[f"{VALIDATION_RECON_PREFIX}/fid"] = float(fid_value)
            except Exception as e:
                if distributed.is_rank0():
                    logging.warning(f"FID computation failed: {e}")
            # All ranks reset
            model.fid_metric.reset()

        # Compute discrete FID if available
        if hasattr(model, "fid_metric_discrete") and model.fid_metric_discrete is not None:
            try:
                if dist.is_initialized():
                    dist.barrier()
                fid_value_discrete = model.fid_metric_discrete.compute()
                if distributed.is_rank0() and math.isfinite(float(fid_value_discrete)):
                    aggregated[f"{VALIDATION_RECON_PREFIX}/fid_discrete"] = float(fid_value_discrete)
            except Exception as e:
                if distributed.is_rank0():
                    logging.warning(f"Discrete FID computation failed: {e}")
            model.fid_metric_discrete.reset()

        # Compute COCO retrieval metrics from accumulated embeddings
        if (
            hasattr(model, "config")
            and getattr(model.config, "eval_coco_retrieval", False)
            and hasattr(model, "retrieval_image_embeddings")
            and len(model.retrieval_image_embeddings) > 0
        ):
            from cosmos_framework.evaluation.tokenizer.visual.retrieval_utils import (
                build_ground_truth_mapping,
                calculate_recall_at_k,
            )

            try:
                # Concatenate accumulated embeddings
                image_embs = torch.cat(model.retrieval_image_embeddings, dim=0)
                text_embs = torch.cat(model.retrieval_text_embeddings, dim=0)

                # Handle distributed gathering if needed
                if dist.is_initialized():
                    dist.barrier()
                    world_size = dist.get_world_size()
                    gathered_image_embs = [None] * world_size
                    gathered_text_embs = [None] * world_size
                    gathered_caption_counts = [None] * world_size

                    dist.all_gather_object(gathered_image_embs, image_embs)
                    dist.all_gather_object(gathered_text_embs, text_embs)
                    dist.all_gather_object(gathered_caption_counts, model.retrieval_caption_counts)

                    image_embs = torch.cat(gathered_image_embs, dim=0)
                    text_embs = torch.cat(gathered_text_embs, dim=0)
                    all_caption_counts = []
                    for counts in gathered_caption_counts:
                        all_caption_counts.extend(counts)
                else:
                    all_caption_counts = model.retrieval_caption_counts

                # Build ground truth mappings
                text_to_image, image_to_text = build_ground_truth_mapping(all_caption_counts)

                # Compute recall@K metrics on rank 0
                if distributed.is_rank0():
                    device = next(model.network.parameters()).device
                    image_embs = image_embs.to(device)
                    text_embs = text_embs.to(device)

                    # Text-to-Image retrieval
                    t2i_recalls = calculate_recall_at_k(
                        query=text_embs,
                        target=image_embs,
                        top_k=[1, 5, 10],
                        ground_truth=text_to_image,
                    )

                    # Image-to-Text retrieval
                    i2t_recalls = calculate_recall_at_k(
                        query=image_embs,
                        target=text_embs,
                        top_k=[1, 5, 10],
                        ground_truth=image_to_text,
                    )

                    # Log metrics
                    aggregated[f"{VALIDATION_UNDERSTANDING_PREFIX}/coco_retrieval/T2I_R@1"] = t2i_recalls[1] * 100
                    aggregated[f"{VALIDATION_UNDERSTANDING_PREFIX}/coco_retrieval/I2T_R@1"] = i2t_recalls[1] * 100

            except Exception as e:
                if distributed.is_rank0():
                    logging.warning(f"COCO retrieval metrics computation failed: {e}")
                    import traceback

                    traceback.print_exc()

            # Reset accumulators on all ranks
            model.retrieval_image_embeddings = []
            model.retrieval_text_embeddings = []
            model.retrieval_caption_counts = []

        if dist.is_initialized() and self.validation_per_frame_psnr_trace_targets:
            gathered_trace_payloads = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_trace_payloads, self._per_frame_psnr_traces)
            merged_traces: dict[str, ValidationPerFrameTrace] = {}
            for trace_payload in gathered_trace_payloads:
                if not isinstance(trace_payload, dict):
                    continue
                for display_name, trace in trace_payload.items():
                    merged_traces.setdefault(str(display_name), trace)
            self._per_frame_psnr_traces = merged_traces

        activitynet_error: str | None = None
        try:
            activitynet_metrics, activitynet_traces = self._run_activitynet_online_probe(model)
        except Exception as exc:
            activitynet_metrics, activitynet_traces = {}, {}
            activitynet_error = f"{type(exc).__name__}: {exc}"
        if (
            dist.is_initialized()
            and self.validation_activitynet_online_num_videos > 0
            and self._should_capture_per_frame_psnr_traces
        ):
            # Nonzero ranks wait here while rank 0 runs or skips ActivityNet,
            # then all ranks enter VLMEval in the same collective order.
            dist.barrier()
        if self.validation_activitynet_online_fail_on_error and self._activitynet_online_failed_across_ranks(
            activitynet_error is not None
        ):
            error_detail = activitynet_error or "failed on another rank"
            raise RuntimeError(f"ActivityNet online probe failed: {error_detail}")
        if activitynet_error is not None and distributed.is_rank0():
            logging.warning(f"ActivityNet online probe failed: {activitynet_error}")
        aggregated.update(activitynet_metrics)
        self._per_frame_psnr_traces.update(activitynet_traces)

        vision_online_error: str | None = None
        try:
            vision_online_metrics = self._run_vision_online_probe(model, iteration)
        except Exception as exc:
            vision_online_metrics = {}
            vision_online_error = f"{type(exc).__name__}: {exc}"
        if self.validation_vision_online_fail_on_error and vision_online_error is not None:
            raise RuntimeError(f"Vision online canary failed: {vision_online_error}")
        if vision_online_error is not None and distributed.is_rank0():
            logging.warning(f"Vision online canary failed: {vision_online_error}")
        aggregated.update(vision_online_metrics)

        vlmeval_metrics = self._run_vlmeval_online_probe(model, iteration)
        aggregated.update(vlmeval_metrics)

        for key, value in list(aggregated.items()):
            if key.endswith("/itg_loss"):
                aggregated[key.replace("/itg_loss", "/itg_perplexity")] = min(math.exp(value), 1e4)
        self._add_compact_understanding_aliases(aggregated)

        # Log concise console markers for the key online validation metrics.
        if distributed.is_rank0():
            primary_metric, _, _ = _build_autoresearch_recon_score(
                aggregated,
                score_weights=self.primary_metric_weights,
            )
            if primary_metric is not None:
                aggregated[self.primary_metric_name] = primary_metric

            log_parts = []

            # ImageNet accuracy
            for key in sorted(aggregated.keys()):
                if "acc" in key.lower():
                    log_parts.append(f"{key.split('/')[-1]}: {aggregated[key]:.2f}%")

            # FID
            fid_key = f"{VALIDATION_RECON_PREFIX}/fid"
            fid_discrete_key = f"{VALIDATION_RECON_PREFIX}/fid_discrete"
            if fid_key in aggregated:
                log_parts.append(f"FID: {aggregated[fid_key]:.2f}")
            if fid_discrete_key in aggregated:
                log_parts.append(f"FID_discrete: {aggregated[fid_discrete_key]:.2f}")

            # COCO Retrieval
            t2i_retrieval_key = f"{VALIDATION_UNDERSTANDING_PREFIX}/coco_retrieval/T2I_R@1"
            i2t_retrieval_key = f"{VALIDATION_UNDERSTANDING_PREFIX}/coco_retrieval/I2T_R@1"
            if t2i_retrieval_key in aggregated:
                log_parts.append(f"T2I_R@1: {aggregated[t2i_retrieval_key]:.2f}%")
            if i2t_retrieval_key in aggregated:
                log_parts.append(f"I2T_R@1: {aggregated[i2t_retrieval_key]:.2f}%")

            vlmeval_prefix = f"{VALIDATION_UNDERSTANDING_PREFIX}/vlmeval/"
            for key in sorted(aggregated.keys()):
                if key.startswith(vlmeval_prefix) and key.endswith("/overall_score"):
                    benchmark_name = key.split("/")[-2]
                    log_parts.append(f"VLMEval {benchmark_name}: {aggregated[key]:.3f}")

            vision_prefix = "val_vision/"
            for key in sorted(aggregated.keys()):
                if key.startswith(vision_prefix):
                    log_parts.append(f"{key}: {aggregated[key]:.4f}")

            for key in sorted(aggregated.keys()):
                if key.endswith("/CIDEr") or key.endswith("/BERTScore_F1"):
                    task_name = key.split("/")[-2]
                    metric_name = key.split("/")[-1]
                    log_parts.append(f"{task_name} {metric_name}: {aggregated[key]:.3f}")

            if log_parts:
                logging.info(f"[Validation Iter {iteration}] {', '.join(log_parts)}")

            # Log the W&B metric subset while preserving full validation detail in local JSON.
            if self.log_to_wandb and HAS_WANDB and wandb.run is not None:
                wandb_payload = self._wandb_validation_payload(aggregated)
                if wandb_payload:
                    wandb.log(wandb_payload, step=iteration)

                for display_name, trace in self._per_frame_psnr_traces.items():
                    history = self._per_frame_psnr_trace_history.setdefault(display_name, {})
                    history[int(iteration)] = trace
                    sorted_history = sorted(history.items())
                    task_type = str(trace.get("task_type", display_name))

                    if not (hasattr(wandb, "plot") and hasattr(wandb.plot, "line_series")):
                        logging.warning(
                            "Skipping per-frame PSNR overlay for %s because wandb.plot.line_series is unavailable.",
                            task_type,
                        )
                        continue

                    overlay_plot = wandb.plot.line_series(
                        xs=[list(range(len(logged_trace["psnr_values"]))) for _, logged_trace in sorted_history],
                        ys=[
                            [float(psnr_value) for psnr_value in logged_trace["psnr_values"]]
                            for _, logged_trace in sorted_history
                        ],
                        keys=[f"iter_{logged_iteration}" for logged_iteration, _ in sorted_history],
                        title=f"{display_name} per-frame PSNR",
                        xname="frame_idx",
                    )
                    stale_table_key = f"val_trace/{display_name}/per_frame_psnr_table"
                    if hasattr(wandb.run, "summary"):
                        try:
                            del wandb.run.summary[stale_table_key]
                        except KeyError:
                            pass
                        except Exception:
                            logging.debug(
                                "Skipping cleanup of stale W&B summary key %s because the summary object does not "
                                "support item deletion.",
                                stale_table_key,
                            )
                    wandb.log(
                        {
                            f"val_trace/{display_name}/per_frame_psnr": overlay_plot,
                        },
                        step=iteration,
                    )

                    lpips_history = [
                        (logged_iteration, logged_trace)
                        for logged_iteration, logged_trace in sorted_history
                        if isinstance(logged_trace.get("lpips_values"), list) and bool(logged_trace["lpips_values"])
                    ]
                    if lpips_history:
                        lpips_overlay_plot = wandb.plot.line_series(
                            xs=[list(range(len(logged_trace["lpips_values"]))) for _, logged_trace in lpips_history],
                            ys=[
                                [float(lpips_value) for lpips_value in logged_trace["lpips_values"]]
                                for _, logged_trace in lpips_history
                            ],
                            keys=[f"iter_{logged_iteration}" for logged_iteration, _ in lpips_history],
                            title=f"{display_name} per-frame LPIPS",
                            xname="frame_idx",
                        )
                        wandb.log(
                            {
                                f"val_trace/{display_name}/per_frame_lpips": lpips_overlay_plot,
                            },
                            step=iteration,
                        )

            if self.write_local_summary and aggregated:
                self._write_local_validation_summary(aggregated=aggregated, iteration=iteration)

        # Reset accumulators
        self._metrics_accum = {}
        self._per_frame_psnr_traces = {}


__all__ = ["ValidationMetricsCallback"]
