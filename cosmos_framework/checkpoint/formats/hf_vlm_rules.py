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

"""Per-model-type rules for loading Hugging Face VLM checkpoints.

Pure functions of a model type or a (meta) model. ``checkpoint/formats/huggingface.py`` re-exports them
under these names and under its former private names (``_tensor_names_to_skip_for``, ``_is_moe_vlm``).
This module imports nothing beyond ``torch``, so a caller with its own loader can apply the same rules
without loading the S3/IO stack that ``huggingface.py`` imports.
"""

import torch


def tensor_names_to_skip_for(model_type: str) -> list[str]:
    """Per-model-type tensor-name regex skip list for load_vlm_model.

    Mirrors the upstream HF-model ``tensor_names_to_skip`` property from the
    legacy VLM policy registry.  Patterns match the **resolved model key**
    (post-name_converter).  These patterns are concatenated with any
    caller-supplied ``extra_skip_patterns`` and forwarded as the unified
    ``skip_patterns`` kwarg of ``load_vlm_model``, where they drive both
    Phase-5 (skip copy of matched model keys) and Phase-6 (tolerate
    matched model keys absent from the checkpoint).

    Registered VLMs (see
    cosmos_framework/configs/base/reasoner/defaults/vlm_policy.py):
    - Qwen3-VL dense (2B/4B/8B/32B): no skips needed.
    - NemotronH_Nano_VL_V2 (nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16):
      RADIO backbone buffers — initialized by the module, not from ckpt.
    """
    table: dict[str, list[str]] = {
        "NemotronH_Nano_VL_V2": [
            r"vision_model\.radio_model\.summary_idxs",
            r"vision_model\.radio_model\.input_conditioner\.norm_mean",
            r"vision_model\.radio_model\.input_conditioner\.norm_std",
        ],
    }
    return table.get(model_type, [])


def is_moe_vlm(model: torch.nn.Module) -> bool:
    """Detect whether an HF VLM is a Mixture-of-Experts model.

    MoE VLMs (Qwen3-VL-30B-A3B, Qwen3-VL-235B-A22B) keep their experts as
    fused ``[num_experts, ...]`` parameters (see
    ``model/reasoner/qwen3_vl_moe/moe.py``), so the expert axis IS dim 0 and
    FSDP shards them with the same rule as any dense weight — load_vlm_model
    needs no MoE-specific shard handling.  load_vlm_model uses detection for
    logging, so a mis-shaped expert tensor can be attributed to an MoE checkpoint.

    Detection sources (any one is sufficient):
    - ``model.config.text_config.num_experts`` (if present and non-None)
    - ``model.config.text_config.num_local_experts`` (if present and non-None)
    - Same attributes on ``model.config`` directly (text-only fallback)
    - Any state-dict key containing ``.mlp.experts.``
    """
    text_cfg = getattr(model.config, "text_config", None) or model.config
    for attr in ("num_experts", "num_local_experts"):
        value = getattr(text_cfg, attr, None)
        if value is not None and value != 0:
            return True
    for name in model.state_dict().keys():
        if ".mlp.experts." in name:
            return True
    return False
