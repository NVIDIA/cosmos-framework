# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""
GA WebDataset pretrain baselines for Lance benchmarking (inherit ``cosmos3_ga_16bm8b_v2p1_pretrain``):

torchrun --nproc_per_node=gpu -m scripts.train --config=projects/cosmos3/cosmos3/configs/base/config.py -- experiment=cosmos3_8b_webdataset_pretrain_video_only

torchrun --nproc_per_node=gpu -m scripts.train --config=projects/cosmos3/cosmos3/configs/base/config.py -- experiment=cosmos3_8b_webdataset_pretrain_video_only_no_compile_tokenizer

torchrun --nproc_per_node=gpu -m scripts.train --config=projects/cosmos3/cosmos3/configs/base/config.py -- experiment=cosmos3_8b_webdataset_pretrain_video_only_no_checkpoint

torchrun --nproc_per_node=gpu -m scripts.train --config=projects/cosmos3/cosmos3/configs/base/config.py -- experiment=cosmos3_8b_webdataset_pretrain_video_256

torchrun --nproc_per_node=gpu -m scripts.train --config=projects/cosmos3/cosmos3/configs/base/config.py -- experiment=cosmos3_8b_webdataset_pretrain_video_256_no_compile_tokenizer

torchrun --nproc_per_node=gpu -m scripts.train --config=projects/cosmos3/cosmos3/configs/base/config.py -- experiment=cosmos3_8b_webdataset_pretrain_video_256_no_checkpoint
"""

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.core import LazyDict

cs = ConfigStore.instance()

GA_PRETRAIN_EXPERIMENT_NAME = "cosmos3_ga_16bm8b_v2p1_pretrain"
GA_PRETRAIN_VIDEO_ONLY_EXPERIMENT_NAME = "cosmos3_8b_webdataset_pretrain_video_only"
GA_PRETRAIN_VIDEO_256_EXPERIMENT_NAME = "cosmos3_8b_webdataset_pretrain_video_256"

_NO_COMPILE_TOKENIZER_TRAINER = dict(
    callbacks=dict(
        compile_tokenizer=dict(
            enabled=False,
        ),
    ),
)

_NO_CHECKPOINT_OVERRIDES = dict(
    checkpoint=dict(
        load_from_object_store=dict(
            enabled=False,
        ),
        load_path="",
        load_training_state=False,
    ),
    model=dict(
        config=dict(
            vlm_config=dict(
                pretrained_weights=dict(
                    enabled=False,
                ),
            ),
        ),
    ),
)


cosmos3_8b_webdataset_pretrain_video_only = LazyDict(
    dict(
        defaults=[
            f"/experiment/{GA_PRETRAIN_EXPERIMENT_NAME}",
            "_self_",
        ],
        job=dict(
            group="cosmos3_8b_lance_debug",
            name=GA_PRETRAIN_VIDEO_ONLY_EXPERIMENT_NAME,
        ),
        dataloader_train=dict(
            dataloaders=dict(
                images=dict(ratio=0),
            ),
        ),
    ),
    flags={"allow_objects": True},
)


cosmos3_8b_webdataset_pretrain_video_256 = LazyDict(
    dict(
        defaults=[
            f"/experiment/{GA_PRETRAIN_EXPERIMENT_NAME}",
            "_self_",
        ],
        job=dict(
            group="cosmos3_8b_lance_debug",
            name=GA_PRETRAIN_VIDEO_256_EXPERIMENT_NAME,
        ),
        dataloader_train=dict(
            dataloaders=dict(
                images=dict(ratio=0),
                video_480=dict(ratio=0),
                video_720=dict(ratio=0),
            ),
        ),
    ),
    flags={"allow_objects": True},
)


cosmos3_8b_webdataset_pretrain_video_only_no_compile_tokenizer = LazyDict(
    dict(
        defaults=[
            f"/experiment/{GA_PRETRAIN_VIDEO_ONLY_EXPERIMENT_NAME}",
            "_self_",
        ],
        job=dict(
            group="cosmos3_8b_lance_debug",
            name=f"{GA_PRETRAIN_VIDEO_ONLY_EXPERIMENT_NAME}_no_compile_tokenizer",
        ),
        trainer=_NO_COMPILE_TOKENIZER_TRAINER,
    ),
    flags={"allow_objects": True},
)


cosmos3_8b_webdataset_pretrain_video_only_no_checkpoint = LazyDict(
    dict(
        defaults=[
            f"/experiment/{GA_PRETRAIN_VIDEO_ONLY_EXPERIMENT_NAME}_no_compile_tokenizer",
            "_self_",
        ],
        job=dict(
            group="cosmos3_8b_lance_debug",
            name=f"{GA_PRETRAIN_VIDEO_ONLY_EXPERIMENT_NAME}_no_checkpoint",
        ),
        **_NO_CHECKPOINT_OVERRIDES,
    ),
    flags={"allow_objects": True},
)


cosmos3_8b_webdataset_pretrain_video_256_no_compile_tokenizer = LazyDict(
    dict(
        defaults=[
            f"/experiment/{GA_PRETRAIN_VIDEO_256_EXPERIMENT_NAME}",
            "_self_",
        ],
        job=dict(
            group="cosmos3_8b_lance_debug",
            name=f"{GA_PRETRAIN_VIDEO_256_EXPERIMENT_NAME}_no_compile_tokenizer",
        ),
        trainer=_NO_COMPILE_TOKENIZER_TRAINER,
    ),
    flags={"allow_objects": True},
)


cosmos3_8b_webdataset_pretrain_video_256_no_checkpoint = LazyDict(
    dict(
        defaults=[
            f"/experiment/{GA_PRETRAIN_VIDEO_256_EXPERIMENT_NAME}_no_compile_tokenizer",
            "_self_",
        ],
        job=dict(
            group="cosmos3_8b_lance_debug",
            name=f"{GA_PRETRAIN_VIDEO_256_EXPERIMENT_NAME}_no_checkpoint",
        ),
        **_NO_CHECKPOINT_OVERRIDES,
    ),
    flags={"allow_objects": True},
)


for experiment in (
    cosmos3_8b_webdataset_pretrain_video_only,
    cosmos3_8b_webdataset_pretrain_video_only_no_compile_tokenizer,
    cosmos3_8b_webdataset_pretrain_video_only_no_checkpoint,
    cosmos3_8b_webdataset_pretrain_video_256,
    cosmos3_8b_webdataset_pretrain_video_256_no_compile_tokenizer,
    cosmos3_8b_webdataset_pretrain_video_256_no_checkpoint,
):
    cs.store(
        group="experiment",
        package="_global_",
        name=experiment["job"]["name"],
        node=experiment,
    )
