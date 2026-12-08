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

"""Dataloader config options.
Based on projects/cosmos/ar/v1/configs/registry.py
"""

from hydra.core.config_store import ConfigStore

from cosmos_framework.callbacks.data_stats_writer import DataStatsWriterCallback
from cosmos_framework.callbacks.dataloader_state import DataLoaderStateCallback

from cosmos_framework.callbacks.grad_clip import GradClip
from cosmos_framework.callbacks.hf_export import HFExportCallback
from cosmos_framework.callbacks.iter_speed import IterSpeed
from cosmos_framework.callbacks.learning_rate_logger import LearningRateLogger
from cosmos_framework.callbacks.log_tensor_shape import LogTensorShapeCallback
from cosmos_framework.callbacks.low_precision import LowPrecisionCallback
from cosmos_framework.callbacks.manual_gc import ManualGarbageCollection

from cosmos_framework.callbacks.loss_spike_rollback import LossSpikeRollback
from cosmos_framework.callbacks.ofu import OFUCallback
from cosmos_framework.callbacks.param_count import ParamCount
from cosmos_framework.callbacks.sampled_media_recorder import SampledMediaRecorder
from cosmos_framework.callbacks.tokens_per_sec import VLMTokensPerSec
from cosmos_framework.callbacks.wandb import WandBCallback
from cosmos_framework.callbacks.wandb_log import WandbCallback as WandBCallbackMultiplier
from cosmos_framework.callbacks.wandb_vis import VisualizationLoggingCallback
from cosmos_framework.configs.base.defaults.job_monitor import JOB_MONITOR_CALLBACKS
from cosmos_framework.configs.core import PLACEHOLDER
from cosmos_framework.configs.core import LazyCall as L

from cosmos_framework.callbacks.workflow_status import WorkflowStatusCallback

# from imaginaire.utils.callback import NVTXCallback


def register_callbacks() -> None:
    cs = ConfigStore.instance()
    BASIC_CALLBACKS = dict(
        iter_speed=L(IterSpeed)(  # does not use model or optimizer
            every_n="${trainer.logging_iter}",
            save_s3="${upload_reproducible_setup}",
            save_s3_every_log_n=500,
            hit_thres=50,
        ),
        vlm_tokens_per_sec=L(VLMTokensPerSec)(  # per-GPU tokens/sec + packing efficiency
            every_n="${trainer.logging_iter}",
            hit_thres=50,
        ),
        manual_gc=L(ManualGarbageCollection)(every_n=5),  # does not use model or optimizer
        wandb=L(WandBCallback)(),
        param_count=L(ParamCount)(  # use model
            save_s3="${upload_reproducible_setup}",
        ),
        # Observe the full accumulated gradient once per update, before clipping.
        loss_spike_rollback=L(LossSpikeRollback)(enabled=False),  # use model + optimizer
        grad_clip=L(GradClip)(clip_norm=1.0, force_finite=False, error_if_nonfinite=False),  # use model
        learning_rate_logger=L(LearningRateLogger)(every_n=10),
        low_precision=L(LowPrecisionCallback)(
            update_iter=1,
            config=PLACEHOLDER,
            trainer=PLACEHOLDER,
        ),  # reads model.precision; no extra kwarg needed
        workflow_status=L(WorkflowStatusCallback)(
            enabled=False,
            status_file_path=None,
            experiment_name="",
            logging_interval=1,
            validation_heartbeat_interval=1,
        ),
        sampled_media=L(SampledMediaRecorder)(
            enabled=False,
            output_uri=(
                "${oc.env:IMAGINAIRE_OUTPUT_ROOT,/tmp/cosmos-framework-output}/"
                "${job.project}/${job.group}/${job.name}/sampled_media.lance"
            ),
            creds_path=None,
            flush_every_n_batches=100,
        ),
        data_stats_writer=L(DataStatsWriterCallback)(
            enabled="${data_setting.data_stats_writer_enabled}",
        ),
        # Tensor-core OFU from GPM hardware counters (nvidia-smi dmon on global rank 0's node), as in generator training.
        ofu=L(OFUCallback)(every_n="${trainer.logging_iter}"),

        # nvtx=L(NVTXCallback)(synchronize=True),
    )

    LOG_CALLBACKS = dict(
        wandb_10x=L(WandBCallbackMultiplier)(
            logging_iter_multipler=10,
            save_logging_iter_multipler=1,
            save_s3="${upload_reproducible_setup}",
        ),
        wandb_2x=L(WandBCallbackMultiplier)(
            logging_iter_multipler=2,
            save_logging_iter_multipler=1,
            save_s3="${upload_reproducible_setup}",
        ),
        log_tensor_shape=L(LogTensorShapeCallback)(num_log=10),
        dataloader_state=L(DataLoaderStateCallback)(
            distributor_type="${data_setting.distributor_type}",
        ),
    )

    cs.store(group="callbacks", package="trainer.callbacks", name="basic_vlm", node=BASIC_CALLBACKS)
    cs.store(group="callbacks", package="trainer.callbacks", name="basic_log", node=LOG_CALLBACKS)
    cs.store(group="callbacks", package="trainer.callbacks", name="job_monitor", node=JOB_MONITOR_CALLBACKS)

    DATA_VIS_CALLBACKS_QWEN = dict(
        wandb_vis=L(VisualizationLoggingCallback)(
            every_n=500,
        ),
    )
    cs.store(group="callbacks", package="trainer.callbacks", name="data_vis_qwen", node=DATA_VIS_CALLBACKS_QWEN)

    HF_EXPORT_CALLBACKS = dict(
        hf_export=L(HFExportCallback)(
            dtype="${model.config.precision}",
        ),
    )
    cs.store(group="callbacks", package="trainer.callbacks", name="hf_export", node=HF_EXPORT_CALLBACKS)
