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

"""Self-forcing DMD model for Cosmos3 interactive VFM."""

from __future__ import annotations

import collections
import copy
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.distributed.checkpoint as dcp
from omegaconf import DictConfig
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.checkpoint.expert_layout import ExpertLayoutLoadPlanner
from cosmos_framework.checkpoint.interactive.storage_reader import get_storage_reader
from cosmos_framework.configs.base.defaults.compile import (
    CompileConfig as CompileConfig,
)
from cosmos_framework.configs.base.defaults.interactive_dmd2 import (
    DMD2OptimizerConfig as DMD2OptimizerConfig,
)
from cosmos_framework.configs.base.defaults.reasoner_schema import (
    PretrainedWeightsConfig as PretrainedWeightsConfig,
)
from cosmos_framework.configs.base.defaults.reasoner_schema import (
    VLMConfig as VLMConfig,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    get_ar_forward_cuda_graph_runtime as get_ar_forward_cuda_graph_runtime,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    is_ar_post_saturation_cuda_graph_frame as is_ar_post_saturation_cuda_graph_frame,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    is_ar_post_saturation_static_compile_frame as is_ar_post_saturation_static_compile_frame,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    run_ar_forward_cuda_graph as run_ar_forward_cuda_graph,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    run_ar_post_saturation_cuda_graph as run_ar_post_saturation_cuda_graph,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    uses_ar_forward_cuda_graph as uses_ar_forward_cuda_graph,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.mot.pipeline import _get_master_dtype_and_mp_policy

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.interactive.self_forcing_dmd_pipeline import (
        SelfForcingDMDPipeline,
    )


def initialize_self_forcing_roles(pipeline: SelfForcingDMDPipeline, is_inference_mode: bool) -> None:
    if is_inference_mode:
        log.info("[SF-DMD] inference mode: skipping teacher and fake-score networks.")
        pipeline.denoiser_nets = {"student": pipeline.net}
        return

    teacher_load_path = pipeline._get_load_from_value(pipeline.config.teacher_load_from, "load_path")
    if pipeline.config.load_teacher_weights and not teacher_load_path:
        raise ValueError("A pretrained teacher model checkpoint is required for self-forcing distillation")

    saved_vlm_config = pipeline.vlm_config
    # Typed DictConfig assignment can update the existing node in place.
    # Preserve its values before temporarily applying the fake-score policy.
    saved_compile = copy.deepcopy(pipeline.config.compile)
    saved_video_temporal_causal = pipeline.config.video_temporal_causal
    pipeline.config.video_temporal_causal = pipeline._scorer_video_temporal_causal()
    try:
        pipeline.config.vlm_config_teacher.pretrained_weights.enabled = False
        pipeline.vlm_config = pipeline.config.vlm_config_teacher
        no_cast_mp_policy = MixedPrecisionPolicy()
        pipeline._net_teacher_holder = [pipeline.build_net(pipeline.precision, mp_policy=no_cast_mp_policy)]

        pipeline.config.vlm_config_fake_score.pretrained_weights.enabled = False
        pipeline.vlm_config = pipeline.config.vlm_config_fake_score
        fake_score_compile = getattr(pipeline.config, "fake_score_compile", None)
        if fake_score_compile is not None:
            pipeline.config.compile = fake_score_compile
        master_dtype, mp_policy = _get_master_dtype_and_mp_policy(pipeline.config, pipeline.precision)
        pipeline._net_fake_score_holder = [pipeline.build_net(master_dtype, mp_policy=mp_policy)]
    finally:
        pipeline.vlm_config = saved_vlm_config
        pipeline.config.compile = saved_compile
        pipeline.config.video_temporal_causal = saved_video_temporal_causal

    if pipeline.config.load_teacher_weights:
        assert pipeline.config.teacher_load_from is not None
        # Load the FP32 fake-score parameters directly; copying the BF16
        # teacher would discard checkpoint precision before training starts.
        for net in (pipeline.net_teacher, pipeline.net_fake_score):
            pipeline._load_checkpoint_to_net(
                net,
                teacher_load_path,
                credential_path=pipeline._get_load_from_value(pipeline.config.teacher_load_from, "credentials"),
            )

    student_load_from = pipeline.config.student_load_from
    if not pipeline._get_load_from_value(student_load_from, "load_path") and pipeline.config.load_teacher_weights:
        student_load_from = pipeline.config.teacher_load_from
    student_load_path = pipeline._get_load_from_value(student_load_from, "load_path")
    if student_load_path:
        pipeline._load_checkpoint_to_net(
            pipeline.net,
            student_load_path,
            credential_path=pipeline._get_load_from_value(student_load_from, "credentials"),
        )
        if pipeline.config.ema.enabled:
            pipeline.net_ema_worker.copy_to(src_model=pipeline.net, tgt_model=pipeline.net_ema)

    pipeline.net_teacher.requires_grad_(False)
    pipeline.net_teacher.eval()
    pipeline.denoiser_nets = {
        "teacher": pipeline.net_teacher,
        "fake_score": pipeline.net_fake_score,
        "student": pipeline.net,
    }


def load_checkpoint_to_net(
    pipeline: SelfForcingDMDPipeline,
    net: torch.nn.Module,
    ckpt_path: str,
    prefix: str = "net_ema",
    credential_path: str | None = None,
) -> None:
    """Load a DCP checkpoint into one denoiser network."""
    storage_reader = get_storage_reader(ckpt_path, credential_path)
    if ckpt_path.endswith(".dcp/model"):
        prefix = "net"
    state_dict = get_model_state_dict(net)

    metadata = storage_reader.read_metadata()
    checkpoint_keys = set(metadata.state_dict_metadata.keys())
    prefixed_model_keys = {f"{prefix}.{key}" for key in state_dict.keys()}
    missing_keys = sorted(key for key in prefixed_model_keys - checkpoint_keys if not key.endswith("_extra_state"))
    if missing_keys:
        raise RuntimeError(
            f"Self-forcing DMD checkpoint load is missing model keys; first missing keys: {missing_keys[:20]}"
        )

    unexpected_keys = sorted(checkpoint_keys - prefixed_model_keys)
    if prefix == "net_ema":
        unexpected_keys = [key for key in unexpected_keys if "net." not in key]
    else:
        unexpected_keys = [key for key in unexpected_keys if "net_ema." not in key]
    unexpected_keys = [key for key in unexpected_keys if "_extra_state" not in key]
    if unexpected_keys:
        log.warning(f"Unexpected keys in checkpoint: {unexpected_keys[:20]}")

    prefixed_state_dict = collections.OrderedDict()
    for key in state_dict.keys():
        prefixed_state_dict[f"{prefix}.{key}"] = state_dict[key]
    dcp.load(
        prefixed_state_dict, storage_reader=storage_reader, planner=ExpertLayoutLoadPlanner(allow_partial_load=True)
    )
    for key in state_dict.keys():
        state_dict[key] = prefixed_state_dict[f"{prefix}.{key}"]

    log.info(set_model_state_dict(net, state_dict, options=StateDictOptions(strict=False)))
    del state_dict, prefixed_state_dict


@contextmanager
def active_role_config(pipeline: SelfForcingDMDPipeline) -> Iterator[None]:
    """Bind T's active role to the shared constructor's config input and restore its typed node."""
    saved_config = pipeline.config.vlm_config
    saved_values = copy.deepcopy(saved_config)
    try:
        pipeline.config.vlm_config = pipeline.vlm_config
        yield
    finally:
        pipeline.config.vlm_config = saved_values if isinstance(pipeline.config, DictConfig) else saved_config
