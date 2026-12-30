# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Four-rank vision SFT with Qwen3-VL-30B-A3B-Instruct and MoT expert parallelism.

See docs/recipes/vision_sft_qwen30b_ep.md for staged weights, the data layout,
the four-rank command and the EP1 reference. Use a persistent, separate
IMAGINAIRE_OUTPUT_ROOT per trial. Resume only with the same topology.
"""

from copy import deepcopy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.defaults.reasoner import Qwen3VLMoT_VLM_30b_a3b_Instruct_Config
from cosmos_framework.configs.base.experiment.sft.vision_sft_nano import vision_sft_nano

vision_sft_qwen30b_ep = deepcopy(vision_sft_nano)
# Give each topology its own checkpoint directory, including the EP1 reference.
vision_sft_qwen30b_ep.job.name = "vision_sft_qwen30b_ep${model.config.parallelism.expert_parallel_shard_degree}"

# The inherited _self_ overrides the vlm_config group. Replace the entire
# backbone, including both the sparse decoder factory and the dataset tokenizer.
_model = vision_sft_qwen30b_ep.model.config
_vlm = deepcopy(Qwen3VLMoT_VLM_30b_a3b_Instruct_Config)
# Resolve both through a single pinned local snapshot, including offline runs.
_vlm.tokenizer.config_variant = "hf"
_vlm.tokenizer.tokenizer_type = "${oc.env:QWEN30B_PATH}"
_vlm.pretrained_weights.backbone_path = "${oc.env:QWEN30B_PATH}"
_vlm.pretrained_weights.enabled = True
_vlm.pretrained_weights.credentials_path = ""
_model.vlm_config = _vlm
_model.diffusion_expert_config.load_weights_from_pretrained = True
_model.tokenizer.vae_path = "${oc.env:WAN_VAE_PATH}"

# Bound packing to a single example on every rank, including the EP1 reference.
_loader = vision_sft_qwen30b_ep.dataloader_train
_loader.max_samples_per_batch = 1
_loader.dataloader.num_workers = 1
_loader.dataloader.prefetch_factor = 2

# Dense FSDP and expert sharding use the same four ranks. Infer expert DP
# from the requested EP degree. Keep the reference and EP runs in eager mode.
_model.parallelism.data_parallel_shard_degree = 4
_model.parallelism.data_parallel_replicate_degree = 1
_model.parallelism.expert_parallel_shard_degree = 2
_model.compile.enabled = False
_model.ema.enabled = False

# A fresh run seeds both towers from Qwen. The existing LoadPretrained callback
# skips the generation copy when DCP finds a checkpoint for this job.
vision_sft_qwen30b_ep.checkpoint.load_path = ""
vision_sft_qwen30b_ep.checkpoint.load_training_state = True
vision_sft_qwen30b_ep.checkpoint.keys_to_skip_loading = []
vision_sft_qwen30b_ep.checkpoint.save_iter = 20
vision_sft_qwen30b_ep.trainer.max_iter = 25

ConfigStore.instance().store(
    group="experiment", package="_global_", name="vision_sft_qwen30b_ep", node=vision_sft_qwen30b_ep
)
