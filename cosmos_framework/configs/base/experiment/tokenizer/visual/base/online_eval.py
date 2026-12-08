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

"""Shared tokenizer online-eval policy for training configs.

This module packages generic TokenBench and ActivityNet online-validation
building blocks. The current Unified policy and its production-only monitors
live in ``s4_online_eval.py``.
"""

from __future__ import annotations  # noqa: I001

import os
from collections.abc import Mapping
from typing import Any

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.callbacks.tokenizer.uniae import ValidationMetricsCallback
from cosmos_framework.data.tokenizer.visual.eval_dataloader import EvaluateDataloader
from cosmos_framework.data.tokenizer.visual.dataset_provider import (
    SparseDatasetConfig,
    get_imagenet_dense_reconstruction_dataloader,
    get_imagenet_val_dataloader,
)
from cosmos_framework.data.tokenizer.visual.tokenbench import (
    get_tokenbench_dataloader,
    get_tokenbench_dense_dataloader,
)
from cosmos_framework.evaluation.tokenizer.visual.protocol import (
    ACTIVITYNET_ONLINE_MANIFEST_KEY,
    ACTIVITYNET_ONLINE_PROCESS_FRAMES,
)

STANDARD_ONLINE_EVAL_PRIMARY_METRIC_NAME = "autoresearch/composite_recon_score_dit_v3"
_STANDARD_ONLINE_EVAL_DEFAULT_RUNTIME_SETTINGS = {
    "encoder_batch_frames": 160,
    "decoder_window_frames": 160,
    "decoder_stride_frames": 160,
    "decoder_cache_frames": 0,
}
_STANDARD_ONLINE_EVAL_RUNTIME_KEYS = frozenset(_STANDARD_ONLINE_EVAL_DEFAULT_RUNTIME_SETTINGS)


def _resolve_online_eval_runtime_settings(runtime_settings: Mapping[str, int] | None = None) -> dict[str, int]:
    """Return a validated copy of one online-eval temporal runtime."""
    settings = dict(_STANDARD_ONLINE_EVAL_DEFAULT_RUNTIME_SETTINGS if runtime_settings is None else runtime_settings)
    missing_keys = _STANDARD_ONLINE_EVAL_RUNTIME_KEYS - set(settings)
    extra_keys = set(settings) - _STANDARD_ONLINE_EVAL_RUNTIME_KEYS
    if missing_keys or extra_keys:
        raise ValueError(
            "Online-eval runtime settings must contain exactly "
            f"{sorted(_STANDARD_ONLINE_EVAL_RUNTIME_KEYS)}; "
            f"missing={sorted(missing_keys)}, extra={sorted(extra_keys)}."
        )
    positive_keys = ("encoder_batch_frames", "decoder_window_frames", "decoder_stride_frames")
    for key in positive_keys:
        if settings[key] <= 0:
            raise ValueError(f"Online-eval runtime setting {key!r} must be positive, got {settings[key]}.")
    if settings["decoder_cache_frames"] < 0:
        raise ValueError(
            "Online-eval runtime setting 'decoder_cache_frames' must be non-negative, "
            f"got {settings['decoder_cache_frames']}."
        )
    return settings


def _format_explicit_runtime_suffix(
    encoder_batch_frames: int,
    decoder_window_frames: int,
    decoder_stride_frames: int,
    decoder_cache_frames: int,
) -> str:
    """Return the metric/task suffix with explicit stride/cache values."""
    return f"e{encoder_batch_frames}_d{decoder_window_frames}_s{decoder_stride_frames}_c{decoder_cache_frames}"


def format_standard_online_eval_runtime_suffix(runtime_settings: Mapping[str, int] | None = None) -> str:
    """Return the TokenBench/ActivityNet runtime suffix for one temporal runtime."""
    settings = _resolve_online_eval_runtime_settings(runtime_settings)
    return _format_explicit_runtime_suffix(**settings)


def get_standard_online_eval_tokenbench_task_name(
    resolution_label: str,
    runtime_settings: Mapping[str, int] | None = None,
) -> str:
    """Return the TokenBench online-validation task key for one resolution label."""
    runtime_suffix = format_standard_online_eval_runtime_suffix(runtime_settings)
    return f"tokenbench_{resolution_label}_fps16_full_{runtime_suffix}"


def get_standard_online_eval_tokenbench_task_names(
    runtime_settings: Mapping[str, int] | None = None,
) -> dict[str, str]:
    """Return TokenBench online-validation task keys keyed by resolution label."""
    return {
        resolution_label: get_standard_online_eval_tokenbench_task_name(resolution_label, runtime_settings)
        for resolution_label in ("240p", "480p", "720p")
    }


def build_standard_online_eval_primary_metric_weights(
    runtime_settings: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """Return composite-metric weights for one online-eval temporal runtime."""
    tokenbench_tasks = get_standard_online_eval_tokenbench_task_names(runtime_settings)
    return {
        tokenbench_tasks["240p"]: 1.5,
        tokenbench_tasks["480p"]: 1.5,
        tokenbench_tasks["720p"]: 1.5,
        "imagenet_image_rec": 0.6,
    }


def build_standard_online_eval_temporal_overrides(
    runtime_settings: Mapping[str, int] | None = None,
) -> dict[str, dict[str, int]]:
    """Return per-task temporal runtime overrides for TokenBench online eval."""
    settings = _resolve_online_eval_runtime_settings(runtime_settings)
    return {
        task_name: dict(settings) for task_name in get_standard_online_eval_tokenbench_task_names(settings).values()
    }


def build_standard_online_eval_trace_targets(
    runtime_settings: Mapping[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the W&B per-frame trace target policy for one online-eval runtime."""
    tokenbench_tasks = get_standard_online_eval_tokenbench_task_names(runtime_settings)
    return {
        tokenbench_tasks["480p"]: {},
    }


def build_standard_online_eval_activitynet_extra_runtime_settings(
    runtime_settings: Mapping[str, int] | None = None,
) -> dict[str, dict[str, int]]:
    """Return extra ActivityNet-only runtime probes for the same online-eval stack."""
    settings = _resolve_online_eval_runtime_settings(runtime_settings)
    if (
        settings["encoder_batch_frames"] != 160
        or settings["decoder_window_frames"] != 160
        or settings["decoder_cache_frames"] != 0
        or settings["decoder_stride_frames"] not in {128, 160}
    ):
        return {}
    companion_stride_frames = 128 if settings["decoder_stride_frames"] == 160 else 160
    companion_settings = dict(settings)
    companion_settings["decoder_stride_frames"] = companion_stride_frames
    return {
        _format_explicit_runtime_suffix(**companion_settings): companion_settings,
    }


STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS = _resolve_online_eval_runtime_settings()
STANDARD_ONLINE_EVAL_ENCODER_BATCH_FRAMES = STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS["encoder_batch_frames"]
STANDARD_ONLINE_EVAL_DECODER_WINDOW_FRAMES = STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS["decoder_window_frames"]
STANDARD_ONLINE_EVAL_DECODER_STRIDE_FRAMES = STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS["decoder_stride_frames"]
STANDARD_ONLINE_EVAL_DECODER_CACHE_FRAMES = STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS["decoder_cache_frames"]
STANDARD_ONLINE_EVAL_RUNTIME_SUFFIX = format_standard_online_eval_runtime_suffix(STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS)
STANDARD_ONLINE_EVAL_TOKENBENCH_TASK_NAMES = get_standard_online_eval_tokenbench_task_names(
    STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS
)
STANDARD_ONLINE_EVAL_PRIMARY_METRIC_WEIGHTS = build_standard_online_eval_primary_metric_weights(
    STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS
)
STANDARD_ONLINE_EVAL_TEMPORAL_OVERRIDES = build_standard_online_eval_temporal_overrides(
    STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS
)
STANDARD_ONLINE_EVAL_TRACE_TARGETS = build_standard_online_eval_trace_targets(STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS)
STANDARD_ONLINE_EVAL_ACTIVITYNET_EXTRA_RUNTIME_SETTINGS = build_standard_online_eval_activitynet_extra_runtime_settings(
    STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS
)
STANDARD_ONLINE_EVAL_TRACE_MAX_AUTO_TARGETS_PER_TASK = None
STANDARD_ONLINE_EVAL_VALIDATION_PERIOD = 2000
# The deterministic first-64-shard online selection contains exactly 49
# samples per shard. Keep the count explicit so reportable audits validate the
# selected dataset rather than deriving coverage from a per-rank batch cap.
STANDARD_ONLINE_EVAL_IMAGENET_VAL_SHARD_LIMIT = 64
STANDARD_ONLINE_EVAL_IMAGENET_VAL_SAMPLE_COUNT = 3_136
STANDARD_ONLINE_EVAL_ACTIVITYNET_NUM_VIDEOS = 1
STANDARD_ONLINE_EVAL_ACTIVITYNET_MANIFEST_KEY = ACTIVITYNET_ONLINE_MANIFEST_KEY
STANDARD_ONLINE_EVAL_ACTIVITYNET_LOCAL_CACHE_DIR = os.path.join(
    os.environ.get("TMPDIR", "/tmp"),
    "activitynet_online_400f_cache",
)
VLMEVAL_ONLINE_GENERAL_MAX_SAMPLES = 128
VLMEVAL_ONLINE_VIDEO_MAX_SAMPLES = 32
VLMEVAL_ONLINE_REPRESENTATIVE_SAMPLE_FRACTION = 0.30
VLMEVAL_ONLINE_FULL_SAMPLE_COUNTS_BY_NAME = {
    "DocVQA_VAL": 5_349,
    "InfoVQA_VAL": 2_801,
    "AI2D_TEST": 3_088,
    "CVBench": 2_638,
    "BlinkSpatial": 143,
    "BlinkDepth": 124,
    "CountBenchQA": 487,
    "OCRBench_v2": 10_000,
    "Video-MME_2fps": 2_700,
    "MVBench_2fps64f": 4_000,
}
VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME = {
    "DocVQA_VAL": 1_605,
    "InfoVQA_VAL": 841,
    "CVBench": 792,
    "BlinkSpatial": 143,
    "BlinkDepth": 124,
    "CountBenchQA": 487,
    "OCRBench_v2": 3_000,
}
VLMEVAL_ONLINE_MONITOR_VIDEO_MAX_SAMPLES_BY_NAME = {
    "Video-MME_2fps": 810,
    "MVBench_2fps64f": 1_200,
}
VLMEVAL_ONLINE_COUNTBENCH_MAX_SAMPLES = VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME["CountBenchQA"]
VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES = VLMEVAL_ONLINE_GENERAL_MAX_SAMPLES
VLMEVAL_ONLINE_MONITOR_VIDEO_MAX_SAMPLES = VLMEVAL_ONLINE_VIDEO_MAX_SAMPLES
VLMEVAL_ONLINE_SAMPLE_STRATEGY = "random"
VLMEVAL_ONLINE_SAMPLE_SEED = 0
VLMEVAL_ONLINE_MAX_NEW_TOKENS = 8192
VLMEVAL_ONLINE_THINKING_MODE = "off"
VLMEVAL_ONLINE_CACHE_ROOT = os.environ.get("TOKENIZER_VLMEVAL_CACHE")
VLMEVAL_ONLINE_JUDGE = os.environ.get("TOKENIZER_VLMEVAL_JUDGE")
VLMEVAL_ONLINE_JUDGE_ARGS = os.environ.get("TOKENIZER_VLMEVAL_JUDGE_ARGS")
VLMEVAL_ONLINE_VIDEO_MAX_FRAMES: int | None = None
VLMEVAL_ONLINE_MIN_RESOLUTION = (64, 64)
VLMEVAL_ONLINE_MAX_RESOLUTION = (512, 512)
VLMEVAL_ONLINE_IMAGE_MIN_PIXELS = 3_136
VLMEVAL_ONLINE_IMAGE_MAX_PIXELS = 6_000_000
VLMEVAL_ONLINE_VIDEO_MAX_PIXELS = 2_500_000
VLMEVAL_ONLINE_VIDEO_SAMPLING_MODE = "s4_plain_video"
VLMEVAL_ONLINE_PLAIN_VIDEO_TARGET_FPS = 4.0
VLMEVAL_ONLINE_PLAIN_VIDEO_MAX_VIDEO_TOKEN_LENGTH = 12_288
VLMEVAL_ONLINE_PLAIN_VIDEO_MIN_FPS_THRES = 2
VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_MIN_HEIGHT_WIDTH = 64
VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_PATCH_SIZE = 16
VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_TEMPORAL_PATCH_SIZE = 1
VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_MERGE_SIZE = 2
VLMEVAL_ONLINE_ANSWER_POSTPROCESS = "cosmos_reason2"
VLMEVAL_ONLINE_USE_METRIC_SCORE_PARSER = True
VLMEVAL_ONLINE_PERCENT_SCORE_RANGE = (0.0, 100.0)
VLMEVAL_ONLINE_CR_PROFILE_SAMPLE_TEMPERATURE = 0.7
VLMEVAL_ONLINE_CR_PROFILE_PRESENCE_PENALTY = 1.5
VLMEVAL_ONLINE_CR_PROFILE_SAMPLED_BENCHMARKS = frozenset({"HallusionBench"})
VLMEVAL_ONLINE_GENERAL_UNSUPPORTED_BENCHMARKS = {
    "IFBench": "text-only benchmark; the current UniAE generation path requires image features",
    "MathVista": "judge-required benchmark deferred until tokenizer VLMEval judge config is enabled",
    "MathVista_MINI": "judge-required benchmark deferred until tokenizer VLMEval judge config is enabled",
    "MathVerse": "judge-required benchmark deferred until tokenizer VLMEval judge config is enabled",
    "MathVision": "judge-required benchmark deferred until tokenizer VLMEval judge config is enabled",
}


def _with_vlmeval_subset_sampling(
    benchmarks: list[dict[str, Any]],
    *,
    sample_strategy: str = VLMEVAL_ONLINE_SAMPLE_STRATEGY,
    sample_seed: int = VLMEVAL_ONLINE_SAMPLE_SEED,
) -> list[dict[str, Any]]:
    """Attach the default deterministic subset sampling policy to online VLMEval benchmarks."""
    return [
        {
            **benchmark,
            "sample_strategy": sample_strategy,
            "sample_seed": int(sample_seed),
        }
        for benchmark in benchmarks
    ]


def _with_vlmeval_percent_score_contract(benchmarks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Require one finite 0-100 primary score from verified percent-valued benchmarks."""
    return [
        {
            **benchmark,
            "require_overall_score": True,
            "overall_score_range": VLMEVAL_ONLINE_PERCENT_SCORE_RANGE,
        }
        for benchmark in benchmarks
    ]


def _with_vlmeval_cr_profile_generation_overrides(benchmarks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach tokenizer-supported Cosmos Reason profile generation overrides."""
    return [
        {
            **benchmark,
            "generation_do_sample": True,
            "generation_temperature": VLMEVAL_ONLINE_CR_PROFILE_SAMPLE_TEMPERATURE,
            "vlm_profile": "cr",
            "unsupported_generation_kwargs": {
                "presence_penalty": VLMEVAL_ONLINE_CR_PROFILE_PRESENCE_PENALTY,
            },
        }
        if benchmark["name"] in VLMEVAL_ONLINE_CR_PROFILE_SAMPLED_BENCHMARKS
        else benchmark
        for benchmark in benchmarks
    ]


def _resolve_vlmeval_named_max_samples(
    benchmark_name: str,
    *,
    override_max_samples: int | None,
    max_samples_by_name: Mapping[str, int],
) -> int:
    """Return the benchmark-specific online VLMEval sample cap unless explicitly overridden."""
    if override_max_samples is not None:
        return int(override_max_samples)
    return int(max_samples_by_name[benchmark_name])


def build_vlmeval_online_general_image_benchmarks(
    *,
    general_max_samples: int = VLMEVAL_ONLINE_GENERAL_MAX_SAMPLES,
    countbench_max_samples: int = VLMEVAL_ONLINE_COUNTBENCH_MAX_SAMPLES,
) -> list[dict[str, Any]]:
    """Return tokenizer-local VLMEval General-suite image benchmark configs."""
    benchmarks = _with_vlmeval_subset_sampling(
        _with_vlmeval_cr_profile_generation_overrides(
            [
                {
                    "name": "MMBench_DEV_EN",
                    "dataset_name": "MMBench_DEV_EN",
                    "dataset_class": "ImageMCQDataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "MMBench_DEV_EN_V11",
                    "dataset_name": "MMBench_DEV_EN_V11",
                    "dataset_class": "ImageMCQDataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "RealWorldQA",
                    "dataset_name": "RealWorldQA",
                    "dataset_class": "ImageMCQDataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "CVBench",
                    "dataset_name": "CVBench",
                    "dataset_class": "CVBench",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "CountBenchQA",
                    "dataset_name": "CountBenchQA",
                    "dataset_class": "CountBenchQA",
                    "max_samples": int(countbench_max_samples),
                },
                {
                    "name": "AI2D_TEST",
                    "dataset_name": "AI2D_TEST",
                    "dataset_class": "ImageMCQDataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "DocVQA_VAL",
                    "dataset_name": "DocVQA_VAL",
                    "dataset_class": "ImageVQADataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "InfoVQA_VAL",
                    "dataset_name": "InfoVQA_VAL",
                    "dataset_class": "ImageVQADataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "OCRBench_v2",
                    "dataset_name": "OCRBench_v2",
                    "dataset_class": "OCRBench_v2",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "LogicVista",
                    "dataset_name": "LogicVista",
                    "dataset_class": "LogicVista",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "MMMU_Pro_10c",
                    "dataset_name": "MMMU_Pro_10c",
                    "dataset_class": "MMMUProDataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "MMMU_Pro_V",
                    "dataset_name": "MMMU_Pro_V",
                    "dataset_class": "MMMUProDataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "BlinkSpatial",
                    "dataset_name": "BlinkSpatial",
                    "dataset_class": "BlinkSpatial",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "BlinkDepth",
                    "dataset_name": "BlinkDepth",
                    "dataset_class": "BlinkDepth",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "RefCOCO",
                    "dataset_name": "RefCOCO",
                    "dataset_class": "RefCOCODataset",
                    "max_samples": int(general_max_samples),
                },
                {
                    "name": "HallusionBench",
                    "dataset_name": "HallusionBench",
                    "dataset_class": "ImageYORNDataset",
                    "max_samples": int(general_max_samples),
                },
            ]
        )
    )
    return _with_vlmeval_percent_score_contract(benchmarks)


VLMEVAL_ONLINE_GENERAL_IMAGE_BENCHMARKS = build_vlmeval_online_general_image_benchmarks()


def build_vlmeval_online_general_video_benchmarks(
    *,
    video_max_samples: int | None = None,
    video_max_frames: int | None = VLMEVAL_ONLINE_VIDEO_MAX_FRAMES,
) -> list[dict[str, Any]]:
    """Return tokenizer-local VLMEval General-suite video benchmark configs."""
    video_dataset_kwargs_by_name: dict[str, dict[str, Any]] = {
        "Video-MME_2fps": {
            "dataset": "Video-MME",
            "fps": 2.0,
        },
        "MVBench_2fps64f": {
            "dataset": "MVBench",
        },
        "VideoPhy2": {
            "dataset": "VideoPhy2",
            "fps": 16.0,
            "total_pixels": 6_422_528,
        },
        "CausalVQA_4fps": {
            "dataset": "CausalVQA",
            "fps": 4.0,
            "total_pixels": 16_777_216,
            "max_frames": 256,
        },
        "MVPBench": {
            "fps": 4.0,
            "total_pixels": 8_388_608,
        },
    }
    model_video_kwargs_by_name: dict[str, dict[str, Any]] = {
        "Video-MME_2fps": {
            "fps": 2.0,
            "max_frames": 64,
            "total_pixels": 16_777_216,
        },
        "MVBench_2fps64f": {
            "fps": 2.0,
            "max_frames": 64,
            "total_pixels": 16_777_216,
        },
    }
    if video_max_frames is not None:
        for video_kwargs in video_dataset_kwargs_by_name.values():
            if "max_frames" in video_kwargs:
                video_kwargs["max_frames"] = int(video_max_frames)
        for video_kwargs in model_video_kwargs_by_name.values():
            video_kwargs["max_frames"] = int(video_max_frames)

    # Keep the remaining video benchmarks out of the default monitor set for now:
    # VideoPhy2 cold-materializes a remote S3 HuggingFace dataset, CausalVQA is
    # currently forbidden with the canary credentials, and MVPBench downloads
    # the full S3 video corpus during dataset construction. Re-enable once each
    # benchmark has a persistent cache path that is suitable for canary startup.
    benchmarks = _with_vlmeval_subset_sampling(
        [
            {
                "name": "Video-MME_2fps",
                "dataset_name": "Video-MME_2fps",
                "dataset_class": "VideoMME",
                "max_samples": _resolve_vlmeval_named_max_samples(
                    "Video-MME_2fps",
                    override_max_samples=video_max_samples,
                    max_samples_by_name=VLMEVAL_ONLINE_MONITOR_VIDEO_MAX_SAMPLES_BY_NAME,
                ),
                "dataset_kwargs": video_dataset_kwargs_by_name["Video-MME_2fps"],
                "model_video_kwargs": model_video_kwargs_by_name["Video-MME_2fps"],
            },
            {
                "name": "MVBench_2fps64f",
                "dataset_name": "MVBench_2fps64f",
                "dataset_class": "MVBench",
                "max_samples": _resolve_vlmeval_named_max_samples(
                    "MVBench_2fps64f",
                    override_max_samples=video_max_samples,
                    max_samples_by_name=VLMEVAL_ONLINE_MONITOR_VIDEO_MAX_SAMPLES_BY_NAME,
                ),
                "dataset_kwargs": video_dataset_kwargs_by_name["MVBench_2fps64f"],
                "model_video_kwargs": model_video_kwargs_by_name["MVBench_2fps64f"],
            },
        ]
    )
    return _with_vlmeval_percent_score_contract(benchmarks)


VLMEVAL_ONLINE_GENERAL_VIDEO_BENCHMARKS = build_vlmeval_online_general_video_benchmarks()
VLMEVAL_ONLINE_GENERAL_BENCHMARKS = VLMEVAL_ONLINE_GENERAL_IMAGE_BENCHMARKS + VLMEVAL_ONLINE_GENERAL_VIDEO_BENCHMARKS


def build_vlmeval_online_tracking_image_benchmarks(
    *,
    tracking_max_samples: int | None = None,
    countbench_max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Return the tokenizer-local VLMEval tracking image benchmarks from the cosmos-core fork config."""
    benchmarks = _with_vlmeval_subset_sampling(
        _with_vlmeval_cr_profile_generation_overrides(
            [
                {
                    "name": "DocVQA_VAL",
                    "dataset_name": "DocVQA_VAL",
                    "dataset_class": "ImageVQADataset",
                    "max_samples": _resolve_vlmeval_named_max_samples(
                        "DocVQA_VAL",
                        override_max_samples=tracking_max_samples,
                        max_samples_by_name=VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME,
                    ),
                },
                {
                    "name": "InfoVQA_VAL",
                    "dataset_name": "InfoVQA_VAL",
                    "dataset_class": "ImageVQADataset",
                    "max_samples": _resolve_vlmeval_named_max_samples(
                        "InfoVQA_VAL",
                        override_max_samples=tracking_max_samples,
                        max_samples_by_name=VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME,
                    ),
                },
                {
                    "name": "CVBench",
                    "dataset_name": "CVBench",
                    "dataset_class": "CVBench",
                    "max_samples": _resolve_vlmeval_named_max_samples(
                        "CVBench",
                        override_max_samples=tracking_max_samples,
                        max_samples_by_name=VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME,
                    ),
                },
                {
                    "name": "BlinkSpatial",
                    "dataset_name": "BlinkSpatial",
                    "dataset_class": "BlinkSpatial",
                    "max_samples": _resolve_vlmeval_named_max_samples(
                        "BlinkSpatial",
                        override_max_samples=tracking_max_samples,
                        max_samples_by_name=VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME,
                    ),
                },
                {
                    "name": "BlinkDepth",
                    "dataset_name": "BlinkDepth",
                    "dataset_class": "BlinkDepth",
                    "max_samples": _resolve_vlmeval_named_max_samples(
                        "BlinkDepth",
                        override_max_samples=tracking_max_samples,
                        max_samples_by_name=VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME,
                    ),
                },
                {
                    "name": "CountBenchQA",
                    "dataset_name": "CountBenchQA",
                    "dataset_class": "CountBenchQA",
                    "max_samples": _resolve_vlmeval_named_max_samples(
                        "CountBenchQA",
                        override_max_samples=countbench_max_samples,
                        max_samples_by_name=VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME,
                    ),
                },
                {
                    "name": "OCRBench_v2",
                    "dataset_name": "OCRBench_v2",
                    "dataset_class": "OCRBench_v2",
                    "max_samples": _resolve_vlmeval_named_max_samples(
                        "OCRBench_v2",
                        override_max_samples=tracking_max_samples,
                        max_samples_by_name=VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME,
                    ),
                },
            ]
        )
    )
    return _with_vlmeval_percent_score_contract(benchmarks)


VLMEVAL_ONLINE_TRACKING_IMAGE_BENCHMARKS = build_vlmeval_online_tracking_image_benchmarks()


def build_vlmeval_online_monitor_benchmarks(
    *,
    countbench_max_samples: int | None = None,
    tracking_max_samples: int | None = None,
    video_max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Return the image tracking set plus a small video VLMEval probe enabled by default."""
    return build_vlmeval_online_tracking_image_benchmarks(
        tracking_max_samples=tracking_max_samples,
        countbench_max_samples=countbench_max_samples,
    ) + build_vlmeval_online_general_video_benchmarks(video_max_samples=video_max_samples)


VLMEVAL_ONLINE_MONITOR_BENCHMARKS = build_vlmeval_online_monitor_benchmarks()

_TOKENBENCH_EVAL_SELECTION_PARTNER_DATASETS_240_480 = [
    "tokenbench-v1-fps-16-240p",
    "tokenbench-v1-fps-16-480p",
]
_TOKENBENCH_EVAL_SELECTION_PARTNER_DATASETS_240_480_720 = [
    "tokenbench-v1-fps-16-240p",
    "tokenbench-v1-fps-16-480p",
    "tokenbench-v1-fps-16-720p",
]
_TOKENBENCH_EVAL_SELECTION_FAMILIES_720 = [
    "bdd",
    "egoexo4D",
    "panda70m",
]
_TOKENBENCH_EVAL_DATASET_NAMES = {
    "240p": "tokenbench-v1-fps-16-240p",
    "480p": "tokenbench-v1-fps-16-480p",
    "720p": "tokenbench-v1-fps-16-720p",
}
_TOKENBENCH_EVAL_SELECTION_PARTNER_DATASETS = {
    "240p": _TOKENBENCH_EVAL_SELECTION_PARTNER_DATASETS_240_480,
    "480p": _TOKENBENCH_EVAL_SELECTION_PARTNER_DATASETS_240_480,
    "720p": _TOKENBENCH_EVAL_SELECTION_PARTNER_DATASETS_240_480_720,
}
_TOKENBENCH_EVAL_SELECTION_FAMILIES = {
    "720p": _TOKENBENCH_EVAL_SELECTION_FAMILIES_720,
}
_TOKENBENCH_EVAL_VIDEOS_PER_FAMILY = 2
_TOKENBENCH_EVAL_MIN_PREFERRED_FRAMES = 192


def _get_standard_online_eval_order(runtime_settings: Mapping[str, int] | None = None) -> list[str]:
    """Return online-validation task order for one temporal runtime."""
    tokenbench_tasks = get_standard_online_eval_tokenbench_task_names(runtime_settings)
    return [
        "imagenet_image_rec",
        tokenbench_tasks["240p"],
        tokenbench_tasks["480p"],
        tokenbench_tasks["720p"],
    ]


def build_standard_online_eval_sparse_config(
    *,
    patch_size: tuple[int, int, int],
    temporal_padding_to: int,
    size_factor: int = 16,
) -> Any:
    """Return the shared sparse eval config used by tokenizer online validation."""
    return L(SparseDatasetConfig)(
        patch_size=patch_size,
        size_factor=size_factor,
        temporal_padding_to=temporal_padding_to,
        distributor_type="basic",
    )


def _build_standard_tokenbench_dataloader(
    *,
    resolution_label: str,
    eval_sparse_config: Any,
    batch_size: int,
    num_workers: int,
    s3_credential: str | None = None,
    dense_reconstruction: bool = False,
) -> Any:
    """Return one TokenBench dataloader config for the shared online-eval stack."""
    dataloader_kwargs: dict[str, Any] = {
        "dataset_name": _TOKENBENCH_EVAL_DATASET_NAMES[resolution_label],
        "batch_size": batch_size,
        "num_workers": num_workers,
        "config": eval_sparse_config,
        "temporal_window": None,
        "split_by_node": True,
        "selection_strategy": "family_balanced",
        "selection_partner_dataset_names": _TOKENBENCH_EVAL_SELECTION_PARTNER_DATASETS[resolution_label],
        "videos_per_family": _TOKENBENCH_EVAL_VIDEOS_PER_FAMILY,
        "min_preferred_frames": _TOKENBENCH_EVAL_MIN_PREFERRED_FRAMES,
    }
    selection_family_names = _TOKENBENCH_EVAL_SELECTION_FAMILIES.get(resolution_label)
    if selection_family_names is not None:
        dataloader_kwargs["selection_family_names"] = selection_family_names
    if s3_credential is not None:
        dataloader_kwargs["credentials"] = s3_credential
    dataloader_builder = get_tokenbench_dense_dataloader if dense_reconstruction else get_tokenbench_dataloader
    return L(dataloader_builder)(**dataloader_kwargs)


def build_standard_online_eval_dataloader(
    *,
    patch_size: tuple[int, int, int] | None = None,
    temporal_padding_to: int | None = None,
    runtime_settings: Mapping[str, int] | None = None,
    eval_sparse_config: Any | None = None,
    imagenet_val_shard_limit: int = STANDARD_ONLINE_EVAL_IMAGENET_VAL_SHARD_LIMIT,
    imagenet_batch_size: int = 64,
    tokenbench_batch_size: int = 1,
    num_workers: int = 1,
    max_batches_per_dataset: int = 50,
    s3_credential: str | None = None,
    include_sample_keys: bool = False,
    strict_imagenet_cache: bool = True,
    dense_reconstruction: bool = False,
) -> Any:
    """Return the shared online-eval dataloader stack for tokenizer training."""
    if eval_sparse_config is None:
        if patch_size is None or temporal_padding_to is None:
            raise ValueError("Provide either eval_sparse_config or both patch_size and temporal_padding_to.")
        eval_sparse_config = build_standard_online_eval_sparse_config(
            patch_size=patch_size,
            temporal_padding_to=temporal_padding_to,
        )
    tokenbench_tasks = get_standard_online_eval_tokenbench_task_names(runtime_settings)
    tokenbench_dataloaders = {
        task_name: _build_standard_tokenbench_dataloader(
            resolution_label=resolution_label,
            eval_sparse_config=eval_sparse_config,
            batch_size=tokenbench_batch_size,
            num_workers=num_workers,
            s3_credential=s3_credential,
            dense_reconstruction=dense_reconstruction,
        )
        for resolution_label, task_name in tokenbench_tasks.items()
    }

    imagenet_dataloader_kwargs: dict[str, Any] = {
        "object_store": "gcp",
        "batch_size": imagenet_batch_size,
        "num_workers": num_workers,
        "prefetch_factor": 2,
        "config": eval_sparse_config,
        "include_labels": False,
        "shard_limit": imagenet_val_shard_limit,
    }
    if s3_credential is not None:
        imagenet_dataloader_kwargs["credentials"] = s3_credential
    if include_sample_keys:
        imagenet_dataloader_kwargs["include_keys"] = True
    if strict_imagenet_cache:
        imagenet_dataloader_kwargs["strict_local_cache"] = True

    imagenet_dataloader = get_imagenet_val_dataloader(**imagenet_dataloader_kwargs)
    if dense_reconstruction:
        imagenet_dataloader = get_imagenet_dense_reconstruction_dataloader(
            data_path=imagenet_dataloader["data_sources"][0]["data_dir"],
            batch_size=imagenet_batch_size,
            num_workers=num_workers,
            prefetch_factor=2,
            config=eval_sparse_config,
            credentials=imagenet_dataloader["credentials"],
            include_keys=include_sample_keys,
            shard_limit=imagenet_val_shard_limit,
        )

    return L(EvaluateDataloader)(
        dataloaders={
            "imagenet_image_rec": imagenet_dataloader,
            **tokenbench_dataloaders,
        },
        eval_order=_get_standard_online_eval_order(runtime_settings),
        max_batches_per_dataset=max_batches_per_dataset,
    )


def get_standard_online_eval_validation_metrics_kwargs(
    runtime_settings: Mapping[str, int] | None = None,
    *,
    tokenbench_pad_frames: int | None = None,
    tokenbench_encode_chunk_size_before_padding: int | None = None,
    tokenbench_pixel_trim: bool | None = None,
    activitynet_pad_frames: int = 0,
    activitynet_encode_chunk_size_before_padding: int = 0,
    activitynet_pixel_trim: bool = False,
) -> dict[str, Any]:
    """Return shared ValidationMetricsCallback kwargs for tokenizer online eval."""
    settings = _resolve_online_eval_runtime_settings(runtime_settings)
    runtime_suffix = format_standard_online_eval_runtime_suffix(runtime_settings)
    resolved_tokenbench_pad_frames = activitynet_pad_frames if tokenbench_pad_frames is None else tokenbench_pad_frames
    resolved_tokenbench_encode_chunk_size_before_padding = (
        activitynet_encode_chunk_size_before_padding
        if tokenbench_encode_chunk_size_before_padding is None
        else tokenbench_encode_chunk_size_before_padding
    )
    resolved_tokenbench_pixel_trim = activitynet_pixel_trim if tokenbench_pixel_trim is None else tokenbench_pixel_trim
    return {
        "primary_metric_name": STANDARD_ONLINE_EVAL_PRIMARY_METRIC_NAME,
        "primary_metric_weights": build_standard_online_eval_primary_metric_weights(runtime_settings),
        "validation_temporal_overrides": build_standard_online_eval_temporal_overrides(runtime_settings),
        "validation_per_frame_psnr_trace_targets": build_standard_online_eval_trace_targets(runtime_settings),
        "validation_per_frame_psnr_trace_max_auto_targets_per_task": (
            STANDARD_ONLINE_EVAL_TRACE_MAX_AUTO_TARGETS_PER_TASK
        ),
        "validation_per_frame_psnr_min_frames": 0,
        "validation_tokenbench_online_pad_frames": int(resolved_tokenbench_pad_frames),
        "validation_tokenbench_online_encode_chunk_size_before_padding": int(
            resolved_tokenbench_encode_chunk_size_before_padding
        ),
        "validation_tokenbench_online_pixel_trim": bool(resolved_tokenbench_pixel_trim),
        "validation_activitynet_online_num_videos": STANDARD_ONLINE_EVAL_ACTIVITYNET_NUM_VIDEOS,
        "validation_activitynet_online_start_frame": 0,
        "validation_activitynet_online_process_frames": ACTIVITYNET_ONLINE_PROCESS_FRAMES,
        "validation_activitynet_online_runtime_preset": runtime_suffix,
        "validation_activitynet_online_runtime_settings": dict(settings),
        "validation_activitynet_online_extra_runtime_settings": (
            build_standard_online_eval_activitynet_extra_runtime_settings(runtime_settings)
        ),
        "validation_activitynet_online_inference_backend": "sparse",
        "validation_activitynet_online_pad_frames": int(activitynet_pad_frames),
        "validation_activitynet_online_encode_chunk_size_before_padding": int(
            activitynet_encode_chunk_size_before_padding
        ),
        "validation_activitynet_online_pixel_trim": bool(activitynet_pixel_trim),
        "validation_activitynet_online_compute_lpips": False,
        "validation_activitynet_online_manifest_key": STANDARD_ONLINE_EVAL_ACTIVITYNET_MANIFEST_KEY,
        "validation_activitynet_online_local_cache_dir": STANDARD_ONLINE_EVAL_ACTIVITYNET_LOCAL_CACHE_DIR,
        "validation_activitynet_online_preprocessed_input": True,
    }


def get_vlmeval_online_general_validation_metrics_kwargs(
    *,
    patch_size: tuple[int, int, int],
    temporal_padding_to: int,
    size_factor: int = 16,
    min_pixels: int = VLMEVAL_ONLINE_IMAGE_MIN_PIXELS,
    max_pixels: int = VLMEVAL_ONLINE_IMAGE_MAX_PIXELS,
    video_max_pixels: int | None = VLMEVAL_ONLINE_VIDEO_MAX_PIXELS,
    system_prompt: str = "You are a helpful assistant.",
    enabled: bool = True,
    benchmark_suite: str = "monitor",
    benchmarks: list[str | dict[str, Any]] | None = None,
    video_framewise_image_encoding: bool = False,
    row_level_media_budget: bool = False,
    max_context_tokens: int | None = None,
) -> dict[str, Any]:
    """Return ValidationMetricsCallback kwargs for tokenizer-local VLMEval monitoring."""
    if benchmarks is None:
        normalized_benchmark_suite = str(benchmark_suite).strip().lower()
        if normalized_benchmark_suite == "monitor":
            benchmarks = build_vlmeval_online_monitor_benchmarks()
        elif normalized_benchmark_suite in {"full", "general"}:
            benchmarks = (
                build_vlmeval_online_general_image_benchmarks() + build_vlmeval_online_general_video_benchmarks()
            )
        else:
            raise ValueError(
                f"Unsupported tokenizer VLMEval benchmark suite {benchmark_suite!r}; expected 'monitor' or 'full'."
            )

    return {
        "validation_vlmeval_online_enabled": bool(enabled),
        "validation_vlmeval_online_interval": STANDARD_ONLINE_EVAL_VALIDATION_PERIOD,
        "validation_vlmeval_online_benchmarks": list(benchmarks),
        "validation_vlmeval_online_patch_size": tuple(patch_size),
        "validation_vlmeval_online_min_resolution": VLMEVAL_ONLINE_MIN_RESOLUTION,
        "validation_vlmeval_online_max_resolution": VLMEVAL_ONLINE_MAX_RESOLUTION,
        "validation_vlmeval_online_min_pixels": int(min_pixels),
        "validation_vlmeval_online_max_pixels": int(max_pixels),
        "validation_vlmeval_online_size_factor": int(size_factor),
        "validation_vlmeval_online_temporal_padding_to": int(temporal_padding_to),
        "validation_vlmeval_online_max_new_tokens": VLMEVAL_ONLINE_MAX_NEW_TOKENS,
        "validation_vlmeval_online_do_sample": False,
        "validation_vlmeval_online_temperature": 0.0,
        "validation_vlmeval_online_answer_postprocess": VLMEVAL_ONLINE_ANSWER_POSTPROCESS,
        "validation_vlmeval_online_thinking_mode": VLMEVAL_ONLINE_THINKING_MODE,
        "validation_vlmeval_online_system_prompt": str(system_prompt),
        "validation_vlmeval_online_video_max_frames": VLMEVAL_ONLINE_VIDEO_MAX_FRAMES,
        "validation_vlmeval_online_video_max_pixels": (int(video_max_pixels) if video_max_pixels is not None else None),
        "validation_vlmeval_online_video_sampling_mode": VLMEVAL_ONLINE_VIDEO_SAMPLING_MODE,
        "validation_vlmeval_online_plain_video_target_fps": VLMEVAL_ONLINE_PLAIN_VIDEO_TARGET_FPS,
        "validation_vlmeval_online_plain_video_max_video_token_length": (
            VLMEVAL_ONLINE_PLAIN_VIDEO_MAX_VIDEO_TOKEN_LENGTH
        ),
        "validation_vlmeval_online_plain_video_min_fps_thres": VLMEVAL_ONLINE_PLAIN_VIDEO_MIN_FPS_THRES,
        "validation_vlmeval_online_plain_video_processor_min_height_width": (
            VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_MIN_HEIGHT_WIDTH
        ),
        "validation_vlmeval_online_plain_video_processor_patch_size": (VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_PATCH_SIZE),
        "validation_vlmeval_online_plain_video_processor_temporal_patch_size": (
            VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_TEMPORAL_PATCH_SIZE
        ),
        "validation_vlmeval_online_plain_video_processor_merge_size": (VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_MERGE_SIZE),
        "validation_vlmeval_online_video_framewise_image_encoding": bool(video_framewise_image_encoding),
        "validation_vlmeval_online_row_level_media_budget": bool(row_level_media_budget),
        "validation_vlmeval_online_max_context_tokens": (
            int(max_context_tokens) if max_context_tokens is not None else None
        ),
        "validation_vlmeval_online_api_nproc": 1,
        "validation_vlmeval_online_judge": VLMEVAL_ONLINE_JUDGE,
        "validation_vlmeval_online_judge_args": VLMEVAL_ONLINE_JUDGE_ARGS,
        "validation_vlmeval_online_judge_nproc": 1,
        "validation_vlmeval_online_cache_root": VLMEVAL_ONLINE_CACHE_ROOT,
        "validation_vlmeval_online_use_vlmeval_metric_score_parser": VLMEVAL_ONLINE_USE_METRIC_SCORE_PARSER,
        "validation_vlmeval_online_fail_on_error": False,
    }


def build_standard_online_eval_validation_metrics_callback(
    *,
    runtime_settings: Mapping[str, int] | None = None,
    log_to_wandb: bool = True,
    write_local_summary: bool = True,
) -> Any:
    """Return the shared validation-metrics callback config for tokenizer online eval."""
    return L(ValidationMetricsCallback)(
        log_to_wandb=log_to_wandb,
        write_local_summary=write_local_summary,
        **get_standard_online_eval_validation_metrics_kwargs(runtime_settings),
    )


__all__ = [
    "VLMEVAL_ONLINE_ANSWER_POSTPROCESS",
    "VLMEVAL_ONLINE_CACHE_ROOT",
    "VLMEVAL_ONLINE_COUNTBENCH_MAX_SAMPLES",
    "VLMEVAL_ONLINE_CR_PROFILE_PRESENCE_PENALTY",
    "VLMEVAL_ONLINE_CR_PROFILE_SAMPLED_BENCHMARKS",
    "VLMEVAL_ONLINE_CR_PROFILE_SAMPLE_TEMPERATURE",
    "VLMEVAL_ONLINE_GENERAL_BENCHMARKS",
    "VLMEVAL_ONLINE_GENERAL_IMAGE_BENCHMARKS",
    "VLMEVAL_ONLINE_GENERAL_MAX_SAMPLES",
    "VLMEVAL_ONLINE_GENERAL_UNSUPPORTED_BENCHMARKS",
    "VLMEVAL_ONLINE_GENERAL_VIDEO_BENCHMARKS",
    "VLMEVAL_ONLINE_FULL_SAMPLE_COUNTS_BY_NAME",
    "VLMEVAL_ONLINE_IMAGE_MAX_PIXELS",
    "VLMEVAL_ONLINE_IMAGE_MIN_PIXELS",
    "VLMEVAL_ONLINE_JUDGE",
    "VLMEVAL_ONLINE_JUDGE_ARGS",
    "VLMEVAL_ONLINE_MAX_RESOLUTION",
    "VLMEVAL_ONLINE_MAX_NEW_TOKENS",
    "VLMEVAL_ONLINE_MIN_RESOLUTION",
    "VLMEVAL_ONLINE_MONITOR_BENCHMARKS",
    "VLMEVAL_ONLINE_MONITOR_VIDEO_MAX_SAMPLES",
    "VLMEVAL_ONLINE_MONITOR_VIDEO_MAX_SAMPLES_BY_NAME",
    "VLMEVAL_ONLINE_PLAIN_VIDEO_MAX_VIDEO_TOKEN_LENGTH",
    "VLMEVAL_ONLINE_PLAIN_VIDEO_MIN_FPS_THRES",
    "VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_MERGE_SIZE",
    "VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_MIN_HEIGHT_WIDTH",
    "VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_PATCH_SIZE",
    "VLMEVAL_ONLINE_PLAIN_VIDEO_PROCESSOR_TEMPORAL_PATCH_SIZE",
    "VLMEVAL_ONLINE_PLAIN_VIDEO_TARGET_FPS",
    "VLMEVAL_ONLINE_SAMPLE_SEED",
    "VLMEVAL_ONLINE_SAMPLE_STRATEGY",
    "VLMEVAL_ONLINE_REPRESENTATIVE_SAMPLE_FRACTION",
    "VLMEVAL_ONLINE_TRACKING_IMAGE_BENCHMARKS",
    "VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES",
    "VLMEVAL_ONLINE_TRACKING_IMAGE_MAX_SAMPLES_BY_NAME",
    "VLMEVAL_ONLINE_THINKING_MODE",
    "VLMEVAL_ONLINE_USE_METRIC_SCORE_PARSER",
    "VLMEVAL_ONLINE_VIDEO_MAX_FRAMES",
    "VLMEVAL_ONLINE_VIDEO_MAX_PIXELS",
    "VLMEVAL_ONLINE_VIDEO_MAX_SAMPLES",
    "VLMEVAL_ONLINE_VIDEO_SAMPLING_MODE",
    "STANDARD_ONLINE_EVAL_IMAGENET_VAL_SHARD_LIMIT",
    "STANDARD_ONLINE_EVAL_IMAGENET_VAL_SAMPLE_COUNT",
    "STANDARD_ONLINE_EVAL_ACTIVITYNET_NUM_VIDEOS",
    "STANDARD_ONLINE_EVAL_ACTIVITYNET_LOCAL_CACHE_DIR",
    "STANDARD_ONLINE_EVAL_ACTIVITYNET_MANIFEST_KEY",
    "STANDARD_ONLINE_EVAL_ACTIVITYNET_EXTRA_RUNTIME_SETTINGS",
    "STANDARD_ONLINE_EVAL_DECODER_CACHE_FRAMES",
    "STANDARD_ONLINE_EVAL_DECODER_STRIDE_FRAMES",
    "STANDARD_ONLINE_EVAL_DECODER_WINDOW_FRAMES",
    "STANDARD_ONLINE_EVAL_ENCODER_BATCH_FRAMES",
    "STANDARD_ONLINE_EVAL_PRIMARY_METRIC_NAME",
    "STANDARD_ONLINE_EVAL_PRIMARY_METRIC_WEIGHTS",
    "STANDARD_ONLINE_EVAL_RUNTIME_SETTINGS",
    "STANDARD_ONLINE_EVAL_RUNTIME_SUFFIX",
    "STANDARD_ONLINE_EVAL_TEMPORAL_OVERRIDES",
    "STANDARD_ONLINE_EVAL_TOKENBENCH_TASK_NAMES",
    "STANDARD_ONLINE_EVAL_VALIDATION_PERIOD",
    "STANDARD_ONLINE_EVAL_TRACE_MAX_AUTO_TARGETS_PER_TASK",
    "STANDARD_ONLINE_EVAL_TRACE_TARGETS",
    "build_vlmeval_online_general_image_benchmarks",
    "build_vlmeval_online_general_video_benchmarks",
    "build_vlmeval_online_monitor_benchmarks",
    "build_vlmeval_online_tracking_image_benchmarks",
    "build_standard_online_eval_primary_metric_weights",
    "build_standard_online_eval_activitynet_extra_runtime_settings",
    "build_standard_online_eval_temporal_overrides",
    "build_standard_online_eval_trace_targets",
    "build_standard_online_eval_dataloader",
    "build_standard_online_eval_sparse_config",
    "build_standard_online_eval_validation_metrics_callback",
    "format_standard_online_eval_runtime_suffix",
    "get_vlmeval_online_general_validation_metrics_kwargs",
    "get_standard_online_eval_tokenbench_task_name",
    "get_standard_online_eval_tokenbench_task_names",
    "get_standard_online_eval_validation_metrics_kwargs",
]
