# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from cosmos_framework.configs.base.config import import_all_modules_from_package
from cosmos_framework.configs.base.defaults.checkpointer import register_checkpoint, register_ckpt_type
from cosmos_framework.configs.base.defaults.reasoner import register_sound_understanding
from cosmos_framework.configs.base.reasoner.defaults.callbacks import register_callbacks
from cosmos_framework.configs.base.reasoner.defaults.config import Config
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.trainer import Trainer

# isort: split
from cosmos_framework.configs.base.reasoner.defaults.dataloader import register_data_debug
# isort: split
from cosmos_framework.configs.base.defaults.reasoner_optimizer import (
    register_optimizer,
    register_scheduler,
)
from cosmos_framework.configs.base.reasoner.defaults.model import register_model
from cosmos_framework.configs.base.reasoner.defaults.vlm_policy import register_vlm_policy


def make_config() -> Config:
    c = Config(
        model=None,
        optimizer=None,
        scheduler=None,
        dataloader_train=None,
        dataloader_val=None,
    )

    # Specifying values through instances of attrs
    c.job.project = "cosmos_reason2"
    c.job.group = "debug"
    c.job.name = "delete_${now:%Y-%m-%d}_${now:%H-%M-%S}"

    # Unified path: Trainer drives both VLM and VFM.
    c.trainer.type = Trainer
    c.trainer.straggler_detection.enabled = False
    c.trainer.max_iter = 400_000
    c.trainer.logging_iter = 20
    c.trainer.validation_iter = 100
    c.trainer.run_validation = False
    c.trainer.callbacks = None
    # Avoid shape-dependent decoder/audio reduction guards without compile warmup.
    c.trainer.compile_config.mix_order_reduction_non_strict_mode = True
    c.trainer.cudnn.benchmark = False
    c.upload_reproducible_setup = True

    # Call this function to register config groups for advanced overriding. The order follows the default config groups
    register_model()
    register_sound_understanding()
    register_vlm_policy()
    # Register dataloader configs
    register_data_debug()
    log.info("Registering optimizer, scheduler, checkpoint, ckpt type, and callbacks")
    register_optimizer()
    register_scheduler()
    register_checkpoint()
    register_ckpt_type()
    register_callbacks()
    import_all_modules_from_package("cosmos_framework.configs.base.reasoner.experiment", reload=True)
    return c
