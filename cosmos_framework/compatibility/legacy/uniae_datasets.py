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

"""Datasets module for cosmos3 tokenizer.

Provides data loading components for sparse tensor training:
- Sparse preprocessors for converting images/videos to (feats, coords) format
- Collate functions for batching sparse tensors
- Pattern-based and ratio-based multi-task dataloaders
- WebDataset factory functions for LazyCall configuration

Example usage with LazyCall:
    ```python
    from imaginaire.lazy_config import LazyCall as L
    from projects.cosmos3.tokenizer.uniae.datasets import (
        create_webdataset_dataloader,
        keep_aspect_ratio_image_process_fn,
        get_sparse_stack_collate_fn,
        PatternDataloader,
    )

    # Single source dataloader
    image_dataloader = L(create_webdataset_dataloader)(
        data_sources=[
            dict(
                data_dir="s3://bucket/images/{00000..00100}.tar",
                sampling_rate=1.0,
                process_fn=L(keep_aspect_ratio_image_process_fn)(
                    patch_size=(1, 16, 16),
                    min_resolution=(128, 128),
                    max_resolution=(384, 384),
                ),
            ),
        ],
        collate_fn=L(get_sparse_stack_collate_fn)(
            collate_keys=["text_inputs", "text_targets"],
            concat_keys=["feats", "coords"],
        ),
        batch_size=64,
        num_workers=4,
    )

    # Multi-task dataloader with pattern mixing
    train_dataloader = L(PatternDataloader)(
        dataloaders=dict(
            image_text=image_dataloader,
            image_rec=another_dataloader,
        ),
        pattern=dict(image_text=2, image_rec=1),
    )
    ```
"""

# Collate functions
# COCO retrieval evaluation
from cosmos_framework.data.tokenizer.visual.coco_retrieval import (
    coco_retrieval_collate_fn,
    coco_retrieval_process_fn,
    get_coco_retrieval_collate_fn,
    get_coco_retrieval_dataloader,
)
from cosmos_framework.data.tokenizer.visual.collate import (
    get_imagenet_zeroshot_collate_fn,
    get_sparse_pack_collate_fn,
    get_sparse_stack_collate_fn,
    sparse_stack_collate_fn,
)

# Sparse tensor augmentors and dataset providers
from cosmos_framework.data.tokenizer.visual.cosmos_adapter import (
    SparseImageAugmentor,
    SparseImageTextAugmentor,
    SparseVideoAugmentor,
    sparse_image_text_train_augmentations,
    sparse_image_train_augmentations,
    sparse_image_val_augmentations,
    sparse_video_train_augmentations,
    sparse_vlm_image_vqa_train_augmentations,
)

# Data utilities
from cosmos_framework.data.tokenizer.visual.data_utils import (
    RandomMix,
    TestSampleMode,
    decode_video_torchcodec,
    select_frame_indices,
)
from cosmos_framework.data.tokenizer.visual.dataset_provider import (
    SparseDatasetConfig,
    create_rank_stable_dataloader_generator,
    get_coco_retrieval_val_dataloader,
    get_imagenet_dense_reconstruction_dataloader,
    get_imagenet_reconstruction_dataloader,
    get_imagenet_train_reconstruction_dataloader,
    get_imagenet_val_dataloader,
    get_joint_sparse_dataloader,
    get_sparse_image_caption_datacollection_dataloader,
    get_sparse_image_caption_dataloader,
    get_sparse_image_datacollection_dataloader,
    get_sparse_image_dataloader,
    get_sparse_image_dataset,
    get_sparse_image_text_dataloader,
    get_sparse_image_text_dataset,
    get_sparse_video_datacollection_dataloader,
    get_sparse_video_dataloader,
    get_sparse_video_dataset,
    get_sparse_vlm_image_vqa_dataloader,
)
from cosmos_framework.data.tokenizer.visual.davis import (
    DAVIS_480P_IMAGE_SIZE,
    DAVIS_720P_IMAGE_SIZE,
    DAVISDenseImageDataset,
    DAVISDistributedSampler,
    DAVISImageDataset,
    get_davis_dense_reconstruction_dataloader,
    get_davis_reconstruction_dataloader,
)

# Evaluation dataloader
from cosmos_framework.data.tokenizer.visual.eval_dataloader import (
    BatchIterator,
    DatasetIterator,
    EvaluateDataloader,
)

# Multi-task dataloaders
from cosmos_framework.data.tokenizer.visual.pattern_dataloader import (
    MultiSourceTaskDataloader,
    PatternDataloader,
    RatioDataloader,
)
from cosmos_framework.data.tokenizer.visual.recipe_dataset_provider import (
    get_tokenizer_dataset_infos_from_datacollection,
)

# Preprocessors
from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import (
    TextTokenizer,
    calculate_pooled_patch_count,
    imagenet_dense_reconstruction_process_fn,
    imagenet_reconstruction_process_fn,
    imagenet_zeroshot_process_fn,
    keep_aspect_ratio_image_caption_process_fn,
    keep_aspect_ratio_image_process_fn,
    keep_aspect_ratio_image_text_process_fn,
    keep_aspect_ratio_video_process_fn,
    process_image,
)
from cosmos_framework.data.tokenizer.visual.tokenbench import (
    RESOLUTION_MAP,
    TOKENBENCH_DATASETS,
    download_tokenbench_dataset,
    get_tokenbench_dataloader,
    get_tokenbench_dense_dataloader,
    parse_resolution_from_dataset_name,
)

# Tokenizer-specific data sources
from cosmos_framework.data.tokenizer.visual.tokenizer_data_sources import (
    TOKENIZER_IMAGE_DATASETS,
    TOKENIZER_VIDEO_DATASETS,
)
from cosmos_framework.data.tokenizer.visual.vlm_image_vqa_adapter import (
    VLMToTokenizerImageVQAAugmentor,
    adapt_vlm_image_vqa_sample,
)

# WebDataset factory functions
from cosmos_framework.data.tokenizer.visual.webdataset import (
    WebDatasetConfig,
    create_single_source_dataloader,
    create_webdataset_dataloader,
    create_webdataset_pipeline,
    generate_presigned_url,
    glob_s3_uri,
    parse_data_dir,
)

__all__ = [
    # Collate functions
    "get_imagenet_zeroshot_collate_fn",
    "get_sparse_stack_collate_fn",
    "get_sparse_pack_collate_fn",
    "sparse_stack_collate_fn",
    # Preprocessors
    "process_image",
    "keep_aspect_ratio_image_process_fn",
    "keep_aspect_ratio_image_text_process_fn",
    "keep_aspect_ratio_image_caption_process_fn",
    "keep_aspect_ratio_video_process_fn",
    "imagenet_zeroshot_process_fn",
    "imagenet_reconstruction_process_fn",
    "imagenet_dense_reconstruction_process_fn",
    "calculate_pooled_patch_count",
    "TextTokenizer",
    # Data utilities
    "RandomMix",
    "TestSampleMode",
    "decode_video_torchcodec",
    "select_frame_indices",
    # Multi-task dataloaders
    "MultiSourceTaskDataloader",
    "PatternDataloader",
    "RatioDataloader",
    # Evaluation dataloader
    "EvaluateDataloader",
    "DatasetIterator",
    "BatchIterator",
    # WebDataset factory functions
    "WebDatasetConfig",
    "create_webdataset_dataloader",
    "create_single_source_dataloader",
    "create_webdataset_pipeline",
    "parse_data_dir",
    "glob_s3_uri",
    "generate_presigned_url",
    # Sparse tensor augmentors
    "SparseImageAugmentor",
    "SparseImageTextAugmentor",
    "SparseVideoAugmentor",
    "sparse_image_train_augmentations",
    "sparse_image_val_augmentations",
    "sparse_image_text_train_augmentations",
    "sparse_vlm_image_vqa_train_augmentations",
    "sparse_video_train_augmentations",
    "VLMToTokenizerImageVQAAugmentor",
    "adapt_vlm_image_vqa_sample",
    # Dataset providers
    "SparseDatasetConfig",
    "create_rank_stable_dataloader_generator",
    "get_sparse_image_dataset",
    "get_sparse_image_text_dataset",
    "get_sparse_video_dataset",
    "get_sparse_image_caption_dataloader",
    "get_sparse_image_caption_datacollection_dataloader",
    "get_sparse_image_datacollection_dataloader",
    "get_sparse_image_dataloader",
    "get_sparse_image_text_dataloader",
    "get_sparse_vlm_image_vqa_dataloader",
    "get_sparse_video_datacollection_dataloader",
    "get_sparse_video_dataloader",
    "get_joint_sparse_dataloader",
    "get_imagenet_dense_reconstruction_dataloader",
    "get_imagenet_reconstruction_dataloader",
    "get_imagenet_train_reconstruction_dataloader",
    "get_imagenet_val_dataloader",
    "get_coco_retrieval_val_dataloader",
    "get_tokenizer_dataset_infos_from_datacollection",
    # Tokenizer-specific data sources
    "TOKENIZER_IMAGE_DATASETS",
    "TOKENIZER_VIDEO_DATASETS",
    # COCO retrieval evaluation
    "coco_retrieval_process_fn",
    "coco_retrieval_collate_fn",
    "get_coco_retrieval_collate_fn",
    "get_coco_retrieval_dataloader",
    # DAVIS reconstruction evaluation
    "DAVIS_480P_IMAGE_SIZE",
    "DAVIS_720P_IMAGE_SIZE",
    "DAVISDistributedSampler",
    "DAVISDenseImageDataset",
    "DAVISImageDataset",
    "get_davis_dense_reconstruction_dataloader",
    "get_davis_reconstruction_dataloader",
    # TokenBench evaluation
    "TOKENBENCH_DATASETS",
    "RESOLUTION_MAP",
    "download_tokenbench_dataset",
    "get_tokenbench_dense_dataloader",
    "get_tokenbench_dataloader",
    "parse_resolution_from_dataset_name",
]
