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

"""Base configuration definitions.

Exports LazyCall configs for the SigLIP2 SO400M tokenizer.
"""

from cosmos_framework.configs.base.experiment.tokenizer.visual.base.autoencoder import (
    SigLIP2_SO400M_SingleDec_L48_TextDec_Nemotron2B_Autoencoder,
    SigLIP2_SO400M_SingleDec_Video_Autoencoder,
    SigLIP2_SO400M_Video_Autoencoder,
)
from cosmos_framework.configs.base.experiment.tokenizer.visual.base.data import (
    DEFAULT_MAX_RESOLUTION,
    DEFAULT_MIN_RESOLUTION,
    DEFAULT_PATCH_SIZE,
    DEFAULT_SIZE_FACTOR,
    DEFAULT_TEXT_CONTEXT_LENGTH,
    VIDEO_PATCH_SIZE,
    VIDEO_TEMPORAL_PADDING,
    ImageNetZeroshotCollate,
    ImageRecCollate,
    ImageTextCollate,
    get_image_process_fn_kwargs,
    get_image_text_process_fn_kwargs,
    get_video_image_process_fn_kwargs,
    get_video_image_text_process_fn_kwargs,
)
from cosmos_framework.configs.base.experiment.tokenizer.visual.base.loss import (
    SigLIP2_SO400M_DualDec_S2_Loss,
    SigLIP2_SO400M_Loss,
    SigLIP2_SO400M_SingleDec_Loss,
)
from cosmos_framework.configs.base.experiment.tokenizer.visual.base.metric import DefaultMetricConfig
from cosmos_framework.configs.base.experiment.tokenizer.visual.base.model import (
    EMAConfig,
    ModelConfig,
    TokenizerPipeline,
)
from cosmos_framework.configs.base.experiment.tokenizer.visual.base.online_eval import (
    STANDARD_ONLINE_EVAL_IMAGENET_VAL_SHARD_LIMIT,
    STANDARD_ONLINE_EVAL_PRIMARY_METRIC_NAME,
    STANDARD_ONLINE_EVAL_PRIMARY_METRIC_WEIGHTS,
    STANDARD_ONLINE_EVAL_TEMPORAL_OVERRIDES,
    STANDARD_ONLINE_EVAL_TRACE_TARGETS,
    STANDARD_ONLINE_EVAL_VALIDATION_PERIOD,
    build_standard_online_eval_dataloader,
    build_standard_online_eval_primary_metric_weights,
    build_standard_online_eval_sparse_config,
    build_standard_online_eval_temporal_overrides,
    build_standard_online_eval_trace_targets,
    build_standard_online_eval_validation_metrics_callback,
    format_standard_online_eval_runtime_suffix,
    get_standard_online_eval_tokenbench_task_names,
    get_standard_online_eval_validation_metrics_kwargs,
)

__all__ = [
    # Autoencoder - Video
    "SigLIP2_SO400M_Video_Autoencoder",
    "SigLIP2_SO400M_SingleDec_Video_Autoencoder",
    "SigLIP2_SO400M_SingleDec_L48_TextDec_Nemotron2B_Autoencoder",
    # Data - Image defaults
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_MIN_RESOLUTION",
    "DEFAULT_MAX_RESOLUTION",
    "DEFAULT_SIZE_FACTOR",
    "DEFAULT_TEXT_CONTEXT_LENGTH",
    "get_image_process_fn_kwargs",
    "get_image_text_process_fn_kwargs",
    # Data - Video defaults
    "VIDEO_PATCH_SIZE",
    "VIDEO_TEMPORAL_PADDING",
    "get_video_image_process_fn_kwargs",
    "get_video_image_text_process_fn_kwargs",
    # Collate functions
    "ImageRecCollate",
    "ImageTextCollate",
    "ImageNetZeroshotCollate",
    # Loss
    "SigLIP2_SO400M_Loss",
    "SigLIP2_SO400M_SingleDec_Loss",
    "SigLIP2_SO400M_DualDec_S2_Loss",
    # Metric
    "DefaultMetricConfig",
    # Online eval
    "STANDARD_ONLINE_EVAL_IMAGENET_VAL_SHARD_LIMIT",
    "STANDARD_ONLINE_EVAL_PRIMARY_METRIC_NAME",
    "STANDARD_ONLINE_EVAL_PRIMARY_METRIC_WEIGHTS",
    "STANDARD_ONLINE_EVAL_TEMPORAL_OVERRIDES",
    "STANDARD_ONLINE_EVAL_VALIDATION_PERIOD",
    "STANDARD_ONLINE_EVAL_TRACE_TARGETS",
    "build_standard_online_eval_primary_metric_weights",
    "build_standard_online_eval_dataloader",
    "build_standard_online_eval_sparse_config",
    "build_standard_online_eval_temporal_overrides",
    "build_standard_online_eval_trace_targets",
    "build_standard_online_eval_validation_metrics_callback",
    "format_standard_online_eval_runtime_suffix",
    "get_standard_online_eval_tokenbench_task_names",
    "get_standard_online_eval_validation_metrics_kwargs",
    # Model
    "EMAConfig",
    "ModelConfig",
    "TokenizerPipeline",
]
