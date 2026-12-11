# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The public ``POST /v1/infer`` request and response contract."""

from .actions import Cosmos3ActionOutput
from .multiview import (
    MULTIVIEW_CAMERA_KEYS,
    MULTIVIEW_CONTROL_MODALITY,
    MULTIVIEW_DEFAULT_FLOW_SHIFT,
    MULTIVIEW_DEFAULT_FPS,
    MULTIVIEW_DEFAULT_GUIDANCE_SCALE,
    MULTIVIEW_DEFAULT_NUM_FRAMES,
    MULTIVIEW_DEFAULT_RESOLUTION,
    MULTIVIEW_DEFAULT_STEPS,
    MULTIVIEW_OUTPUT_MODALITIES,
    MultiviewCameraVideo,
    MultiviewCosmos3Request,
    MultiviewCosmos3Response,
    MultiviewImageToVideoRequest,
    MultiviewLidarOutput,
    MultiviewLidarParams,
    MultiviewOutput,
    MultiviewParams,
    MultiviewTextToVideoRequest,
    MultiviewView,
    generator_api_models,
    validate_multiview_request,
)
from .requests import (
    DEFAULT_NEGATIVE_PROMPT,
    Cosmos3Request,
    GeneratorRequest,
    ImageToVideoRequest,
    TextToImageRequest,
    TextToVideoRequest,
    VideoToVideoRequest,
)
from .responses import Cosmos3Response
from .shapes import (
    MAX_NUM_FRAMES_BY_TIER,
    SUPPORTED_RESOLUTIONS,
    TEMPORAL_COMPRESSION_FACTOR,
    model_frame_count,
)
from .transfer import TRANSFER_HINT_KEYS, BlurTransferCondition, EdgeTransferCondition

__all__ = [
    "DEFAULT_NEGATIVE_PROMPT",
    "MAX_NUM_FRAMES_BY_TIER",
    "MULTIVIEW_CAMERA_KEYS",
    "MULTIVIEW_CONTROL_MODALITY",
    "MULTIVIEW_DEFAULT_FLOW_SHIFT",
    "MULTIVIEW_DEFAULT_FPS",
    "MULTIVIEW_DEFAULT_GUIDANCE_SCALE",
    "MULTIVIEW_DEFAULT_NUM_FRAMES",
    "MULTIVIEW_DEFAULT_RESOLUTION",
    "MULTIVIEW_DEFAULT_STEPS",
    "MULTIVIEW_OUTPUT_MODALITIES",
    "SUPPORTED_RESOLUTIONS",
    "TEMPORAL_COMPRESSION_FACTOR",
    "TRANSFER_HINT_KEYS",
    "BlurTransferCondition",
    "Cosmos3ActionOutput",
    "Cosmos3Request",
    "Cosmos3Response",
    "EdgeTransferCondition",
    "GeneratorRequest",
    "ImageToVideoRequest",
    "TextToImageRequest",
    "TextToVideoRequest",
    "VideoToVideoRequest",
    "model_frame_count",
    "MultiviewCameraVideo",
    "MultiviewCosmos3Request",
    "MultiviewCosmos3Response",
    "MultiviewImageToVideoRequest",
    "MultiviewLidarOutput",
    "MultiviewLidarParams",
    "MultiviewOutput",
    "MultiviewParams",
    "MultiviewTextToVideoRequest",
    "MultiviewView",
    "generator_api_models",
    "validate_multiview_request",
]
