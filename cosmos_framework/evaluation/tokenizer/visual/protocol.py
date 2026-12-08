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

"""Canonical reconstruction protocol shared by online and offline evaluation."""

from __future__ import annotations

IMAGE_RECONSTRUCTION_DEFAULT_METRIC_RESIZE_TARGET = 256
DAVIS_FIXED_VIEW_IMAGE_RECONSTRUCTION_TASKS = frozenset(
    {
        "davis_720p_image_rec",
        "rec_davis_720x1280",
        "rec_davis_480x864",
    }
)
DEPRECATED_DAVIS_IMAGE_RECONSTRUCTION_TASKS = frozenset(
    {
        "davis_480p_image_rec",
    }
)


def get_image_reconstruction_metric_resize_target(task_type: str) -> int | None:
    """Return the spatial resize target for one image-reconstruction metric task.

    ImageNet retains its historical fixed-256 contract. Active DAVIS task names
    encode the fixed loader view being evaluated, so every DAVIS pixel must
    reach PSNR, SSIM, LPIPS, and FID without another resize or crop. The former
    online 480p identity fails closed; offline 480p remains supported.
    """
    if task_type in DEPRECATED_DAVIS_IMAGE_RECONSTRUCTION_TASKS:
        raise ValueError(f"DAVIS 480p task {task_type!r} is deprecated; use the corresponding 720p DAVIS task instead.")
    if task_type in DAVIS_FIXED_VIEW_IMAGE_RECONSTRUCTION_TASKS:
        return None
    if task_type.startswith(("davis_", "rec_davis_")):
        raise ValueError(
            f"Unrecognized DAVIS image-reconstruction task {task_type!r}; "
            f"supported tasks are {sorted(DAVIS_FIXED_VIEW_IMAGE_RECONSTRUCTION_TASKS)}"
        )
    return IMAGE_RECONSTRUCTION_DEFAULT_METRIC_RESIZE_TARGET


TOKENBENCH_RESOLUTION_RUNTIME_PRESETS: dict[str, str] = {
    "240p": "e96_d96_s96_c0",
    "480p": "e16_d16_s16_c0",
    "720p": "e8_d8_s8_c0",
}

# rFVD uses a bounded deterministic prefix so all models score the same temporal
# support without making the metric memory scale with source clip length.
TOKENBENCH_RFVD_MAX_FRAMES = 300

# Canonical full-set cardinalities used by reportable offline evaluation.
# DAVIS and TokenBench counts are resolved from their immutable selected-data
# manifests at runtime because those protocols are selection-driven.
IMAGENET_VAL_SAMPLE_COUNT = 50_000
COCO_KARPATHY_RETRIEVAL_SAMPLE_COUNTS = {
    "val": 5_000,
    "test": 5_000,
}
COCO_KARPATHY_CAPTIONS_PER_IMAGE = 5
OFFLINE_SEMANTIC_TASKS = frozenset({"und_imagenet", "und_coco_retrieval"})

# Offline ImageNet zero-shot and COCO retrieval use the retained SigLIP2
# representation head, independently of the production Nemotron decoder path.
# Pin both the text encoder and tokenizer to one immutable Hub snapshot.
SEMANTIC_SIGLIP2_MODEL_ID = "google/siglip2-so400m-patch16-naflex"
SEMANTIC_SIGLIP2_REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES = (
    ("config.json", 590, "c633ddede50ec15d5818e04325bc4a5ac47c2762194a02486baee7d2a3a3dbc5"),
    ("model.safetensors", 4_542_792_928, "11a61a2068800d5f4f35cb041c1fea25de86ce87725e4c97a9ed046d0b22c076"),
    ("special_tokens_map.json", 636, "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351"),
    ("tokenizer.json", 34_356_304, "58a1696e79c9d97937389ed116f552a15c84811d7b8023918b86f4bc5775b1b0"),
    ("tokenizer.model", 4_241_003, "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2"),
    ("tokenizer_config.json", 40_160, "d2343400f0f86133053325951b696df8fd0f53a007cf6a546e6c2b4361344f47"),
)
SEMANTIC_SIGLIP2_REQUIRED_FILES = tuple(identity[0] for identity in SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES)
SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256 = "7d14c7c82c239c2635b244cea2da9f7e787b51df635af3af577ea9a2a6a924ed"

WAN2PT2_PINNED_CHECKPOINT = "s3://bucket/pretrained/tokenizers/video/wan2pt2/Wan2.2_VAE.pth"
WAN2PT2_PINNED_CHECKPOINT_SHA256 = "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"
WAN2PT2_REPORTABLE_PRECISION = "bfloat16"

TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS: dict[str, dict[str, int]] = {
    "240p": {
        "encoder_batch_frames": 96,
        "decoder_window_frames": 96,
        "decoder_stride_frames": 96,
        "decoder_cache_frames": 0,
    },
    "480p": {
        "encoder_batch_frames": 16,
        "decoder_window_frames": 16,
        "decoder_stride_frames": 16,
        "decoder_cache_frames": 0,
    },
    "720p": {
        "encoder_batch_frames": 8,
        "decoder_window_frames": 8,
        "decoder_stride_frames": 8,
        "decoder_cache_frames": 0,
    },
}

TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS: dict[str, dict[str, int | bool]] = {
    "240p": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 94,
        "pixel_trim": True,
    },
    "480p": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 14,
        "pixel_trim": True,
    },
    "720p": {
        "pad_frames": 1,
        "encode_chunk_size_before_padding": 6,
        "pixel_trim": True,
    },
}

TOKENBENCH_NATIVE_RUNTIME_PRESETS: dict[str, str] = {
    "wan2pt2": "wan_native_dense",
    "dc_ae": "dc_ae_native_dense",
    "minimax_h3": "minimax_h3_native_dense",
    "kvae": "kvae_native_dense",
}
TOKENBENCH_NATIVE_BOUNDARY_SETTINGS: dict[str, str] = {
    "mode": "native_full_video",
}


def get_tokenbench_reportable_runtime_contract(
    recon_model: str,
    resolution_label: str,
) -> tuple[str, dict[str, int | bool | str]]:
    """Return the model-family-specific canonical TokenBench execution contract."""
    if resolution_label not in TOKENBENCH_RESOLUTION_RUNTIME_PRESETS:
        raise ValueError(f"Unsupported TokenBench resolution label {resolution_label!r}.")
    if recon_model == "uniae":
        return (
            TOKENBENCH_RESOLUTION_RUNTIME_PRESETS[resolution_label],
            dict(TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS[resolution_label]),
        )
    native_runtime = TOKENBENCH_NATIVE_RUNTIME_PRESETS.get(recon_model)
    if native_runtime is None:
        raise ValueError(f"Unsupported TokenBench reconstruction model {recon_model!r}.")
    return native_runtime, dict(TOKENBENCH_NATIVE_BOUNDARY_SETTINGS)


ACTIVITYNET_ONLINE_RUNTIME_SETTINGS: dict[str, int] = {
    "encoder_batch_frames": 16,
    "decoder_window_frames": 16,
    "decoder_stride_frames": 16,
    "decoder_cache_frames": 0,
}
ACTIVITYNET_ONLINE_PAD_FRAMES = 1
ACTIVITYNET_ONLINE_ENCODE_CHUNK_SIZE_BEFORE_PADDING = 14
ACTIVITYNET_ONLINE_PIXEL_TRIM = True
ACTIVITYNET_ONLINE_PROCESS_FRAMES = 400
ACTIVITYNET_ONLINE_MANIFEST_KEY = "datasets/activitynet_online_400f_v1/manifest.json"


__all__ = [
    "ACTIVITYNET_ONLINE_ENCODE_CHUNK_SIZE_BEFORE_PADDING",
    "ACTIVITYNET_ONLINE_MANIFEST_KEY",
    "ACTIVITYNET_ONLINE_PAD_FRAMES",
    "ACTIVITYNET_ONLINE_PIXEL_TRIM",
    "ACTIVITYNET_ONLINE_PROCESS_FRAMES",
    "ACTIVITYNET_ONLINE_RUNTIME_SETTINGS",
    "COCO_KARPATHY_CAPTIONS_PER_IMAGE",
    "OFFLINE_SEMANTIC_TASKS",
    "COCO_KARPATHY_RETRIEVAL_SAMPLE_COUNTS",
    "DAVIS_FIXED_VIEW_IMAGE_RECONSTRUCTION_TASKS",
    "DEPRECATED_DAVIS_IMAGE_RECONSTRUCTION_TASKS",
    "IMAGE_RECONSTRUCTION_DEFAULT_METRIC_RESIZE_TARGET",
    "IMAGENET_VAL_SAMPLE_COUNT",
    "SEMANTIC_SIGLIP2_MODEL_ID",
    "SEMANTIC_SIGLIP2_REQUIRED_FILE_IDENTITIES",
    "SEMANTIC_SIGLIP2_REQUIRED_FILES",
    "SEMANTIC_SIGLIP2_REVISION",
    "SEMANTIC_SIGLIP2_TEXT_ENCODER_STATE_SHA256",
    "TOKENBENCH_RESOLUTION_BOUNDARY_SETTINGS",
    "TOKENBENCH_NATIVE_BOUNDARY_SETTINGS",
    "TOKENBENCH_NATIVE_RUNTIME_PRESETS",
    "TOKENBENCH_RFVD_MAX_FRAMES",
    "TOKENBENCH_RESOLUTION_RUNTIME_PRESETS",
    "TOKENBENCH_RESOLUTION_RUNTIME_SETTINGS",
    "WAN2PT2_PINNED_CHECKPOINT",
    "WAN2PT2_PINNED_CHECKPOINT_SHA256",
    "WAN2PT2_REPORTABLE_PRECISION",
    "get_image_reconstruction_metric_resize_target",
    "get_tokenbench_reportable_runtime_contract",
]
