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

from cosmos_framework.evaluation.tokenizer.visual.offline.common import (
    DAVIS_RECON_TASK_TO_IMAGE_SIZE,
    DENSE_RECON_MODELS,
    Any,
    logging,
)
from cosmos_framework.evaluation.tokenizer.visual.protocol import SEMANTIC_SIGLIP2_REVISION
from cosmos_framework.evaluation.tokenizer.visual.semantic_identity import (
    materialize_semantic_siglip2_tokenizer_snapshot,
)


def create_eval_dataloaders(
    batch_size: int,
    num_workers: int,
    tasks: set[str],
    coco_split: str = "val",
    recon_model: str = "uniae",
    davis_batch_size: int | None = None,
) -> dict[str, Any]:
    """Create evaluation dataloaders for the requested offline tasks.

    Args:
        batch_size: Batch size for evaluation
        davis_batch_size: Optional DAVIS-only batch size override
        num_workers: Number of data loading workers
        tasks: Requested evaluation tasks
        coco_split: COCO split for retrieval

    Returns:
        Dictionary of dataloaders keyed by evaluation family
    """
    from cosmos_framework.configs.core import instantiate  # noqa: I001
    from cosmos_framework.configs.base.experiment.tokenizer.visual.base.data import (
        VIDEO_PATCH_SIZE,
        VIDEO_TEMPORAL_PADDING,
    )
    from cosmos_framework.data.tokenizer.visual.dataset_provider import (
        SparseDatasetConfig,
        get_coco_retrieval_val_dataloader,
        get_imagenet_dense_reconstruction_dataloader,
        get_imagenet_val_dataloader,
    )
    from cosmos_framework.data.tokenizer.visual.davis import (
        get_davis_dense_reconstruction_dataloader,
        get_davis_reconstruction_dataloader,
    )

    dataloaders = {}
    eval_prefetch_factor = 2 if num_workers > 0 else None
    resolved_davis_batch_size = davis_batch_size if davis_batch_size is not None else batch_size

    # ImageNet validation config
    semantic_tokenizer_snapshot = (
        str(materialize_semantic_siglip2_tokenizer_snapshot())
        if {"und_imagenet", "und_coco_retrieval"}.intersection(tasks)
        else None
    )
    imagenet_config = SparseDatasetConfig(
        patch_size=tuple(VIDEO_PATCH_SIZE),
        size_factor=16,
        temporal_padding_to=VIDEO_TEMPORAL_PADDING,
        distributor_type="basic",
        tokenizer_name="siglip2",
        tokenizer_revision=SEMANTIC_SIGLIP2_REVISION,
        tokenizer_snapshot_path=semantic_tokenizer_snapshot,
    )

    if "und_imagenet" in tasks:
        logging.info("Creating ImageNet zero-shot dataloader...")
        dl_config = get_imagenet_val_dataloader(
            object_store="gcp",
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=eval_prefetch_factor,
            config=imagenet_config,
            include_labels=True,
            include_keys=True,
            strict_local_cache=True,
        )
        dataloaders["imagenet_zeroshot"] = instantiate(dl_config)

    if "und_coco_retrieval" in tasks:
        logging.info(f"Creating COCO retrieval ({coco_split}) dataloader...")
        dl_config = get_coco_retrieval_val_dataloader(
            object_store="gcp",
            batch_size=batch_size,
            num_workers=num_workers,
            prefetch_factor=eval_prefetch_factor,
            config=imagenet_config,
            split=coco_split,
        )
        dataloaders["coco_retrieval"] = instantiate(dl_config)

    if "rec_imagenet_256" in tasks:
        logging.info("Creating ImageNet reconstruction dataloader...")
        if recon_model in DENSE_RECON_MODELS:
            imagenet_dense_config = get_imagenet_val_dataloader(
                object_store="gcp",
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=eval_prefetch_factor,
                config=imagenet_config,
                include_labels=False,
                include_keys=True,
                strict_local_cache=True,
            )
            dl_config = get_imagenet_dense_reconstruction_dataloader(
                data_path=imagenet_dense_config["data_sources"][0]["data_dir"],
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=eval_prefetch_factor,
                config=imagenet_config,
                credentials=imagenet_dense_config["credentials"],
                include_keys=True,
            )
            dataloaders["imagenet_rec"] = instantiate(dl_config)
        else:
            dl_config = get_imagenet_val_dataloader(
                object_store="gcp",
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=eval_prefetch_factor,
                config=imagenet_config,
                include_labels=False,
                include_keys=True,
                strict_local_cache=True,
            )
            dataloaders["imagenet_rec"] = instantiate(dl_config)

    for task, image_size in DAVIS_RECON_TASK_TO_IMAGE_SIZE.items():
        if task not in tasks:
            continue
        logging.info(f"Creating DAVIS reconstruction dataloader for {task}...")
        if recon_model in DENSE_RECON_MODELS:
            dataloaders[task] = get_davis_dense_reconstruction_dataloader(
                batch_size=resolved_davis_batch_size,
                num_workers=num_workers,
                prefetch_factor=eval_prefetch_factor,
                config=imagenet_config,
                image_size=image_size,
            )
        else:
            dataloaders[task] = get_davis_reconstruction_dataloader(
                batch_size=resolved_davis_batch_size,
                num_workers=num_workers,
                prefetch_factor=eval_prefetch_factor,
                config=imagenet_config,
                image_size=image_size,
            )

    return dataloaders


__all__ = ["create_eval_dataloaders"]
