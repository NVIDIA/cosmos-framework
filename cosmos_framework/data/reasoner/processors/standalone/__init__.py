# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from typing import Optional

from cosmos_framework.checkpoint.formats.huggingface_vlm import resolve_hf_model_store
from cosmos_framework.data.reasoner.processors.standalone.nemotron3densevl_processor import (
    Nemotron3DenseVLProcessor,
)
from cosmos_framework.data.reasoner.processors.standalone.nemotronvl_processor import (
    NemotronVLProcessor,
)
from cosmos_framework.data.reasoner.processors.standalone.qwen3vl_processor import Qwen3VLProcessor


def build_processor(
    tokenizer_type: str,
    cache_dir: Optional[str] = None,
    credentials: str = "./credentials/s3_training.secret",
    bucket: str = "bucket",
):
    credentials, bucket = resolve_hf_model_store(credentials, bucket)
    if (
        "NVIDIA-Nemotron-3-Dense-VL" in tokenizer_type
        or "Qwen3-2B-ViT-Nemotron-2B-BF16" in tokenizer_type
        or "Cosmos3-Edge-Reasoner" in tokenizer_type
    ):
        return Nemotron3DenseVLProcessor(tokenizer_type, credentials=credentials, bucket=bucket, cache_dir=cache_dir)
    elif "Qwen3-VL" in tokenizer_type or "qwen3.5" in tokenizer_type.lower() or "Siglip2-Qwen3-1.7B" in tokenizer_type:
        return Qwen3VLProcessor(tokenizer_type, credentials=credentials, bucket=bucket, cache_dir=cache_dir)
    elif "nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16" in tokenizer_type:
        return NemotronVLProcessor(tokenizer_type, credentials=credentials, bucket=bucket, cache_dir=cache_dir)
    else:
        raise ValueError(f"Tokenizer type {tokenizer_type} not supported")
