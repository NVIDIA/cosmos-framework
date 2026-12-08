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


"""Reasoner/VLM freeze, policy, load-balancing and model config schemas.

Moved unchanged from ``configs/base/reasoner/freeze_config.py`` (``VLMFreezeConfig``, read by
``_apply_freeze_config``) and ``configs/base/reasoner/defaults/policy_config.py``
(OWNERSHIP_MAP M-2.16). The reasoner pipeline/executor schemas reuse these classes.
"""

from typing import Union

import attrs

from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.ema import EMAConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.base.defaults.reasoner_schema import VLMConfig
from cosmos_framework.configs.base.defaults.sound_understanding import SoundUnderstandingConfig
from cosmos_framework.configs.core.config import make_freezable


@make_freezable
@attrs.define(slots=False)
class VLMFreezeConfig:
    """Selects which parts of a VLM stay trainable.

    Applied at model construction, before the optimizer is built; the optimizer
    only sees the resulting ``requires_grad`` state.
    """

    # Named freeze flags. Supported architectures: Qwen2.5-VL,
    # Qwen3-VL (dense + MoE), InternVL3_5.
    freeze_vision_encoder: bool = False
    freeze_mm_projector: bool = False
    freeze_llm: bool = False

    # Regex-based freeze (mutually exclusive with each other).
    # trainable_params: whitelist — only matching params are trainable.
    # frozen_params:    blacklist — matching params get frozen.
    trainable_params: list[str] | None = None
    frozen_params: list[str] | None = None

    def __attrs_post_init__(self) -> None:
        if self.trainable_params is not None and self.frozen_params is not None:
            raise ValueError("VLMFreezeConfig: set at most one of trainable_params or frozen_params, not both.")


@attrs.define(slots=False)
class PolicyConfig:
    # VLM backbone identity, shared with OmniMoTModelConfig.vlm_config.
    backbone: VLMConfig = VLMConfig()
    # The maximum length for training, longer than this will be ignored for training stability
    model_max_length: int = 16000

    # The maximum length for video tokens, only applied to qwen model
    qwen_max_video_token_length: int = 8000

    use_weighted_ce: bool = False
    # Controls the interpolation between per-token (0) and per-sample (1) loss:
    #   exponent=1 -> per-sample loss: every sample contributes equally to the global loss
    #   exponent=0 -> per-token loss: every token contributes equally to the global loss
    #   0 < exponent < 1 -> interpolation; e.g. exponent=0.5 gives square-root per-token loss (Qwen3-VL)
    weighted_ce_exponent: float = 1.0
    # Opt-in objective change: normalize CE once over the full gradient-accumulation window
    # instead of averaging independently normalized microbatch ratios.
    normalize_weighted_ce_over_accumulation_window: bool = False

    # Parameter-efficient fine-tuning.  These fields intentionally live on
    # the VLM policy instead of reusing the VFM/MoT model config: the two
    # backends have different module names and checkpoint layouts.
    lora_enabled: bool = False
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj"
    lora_bias: str = "none"
    lora_use_rslora: bool = False
    lora_modules_to_save: str = ""
    lora_precision: str | None = None

    # Legacy free-form field retained for config compatibility. New recipes
    # must use the explicit fields above so PEFT equivalence can be validated.
    lora: Union[str, None] = None
    enable_liger_kernel: bool = False
    # Fused loss uses native bindings for Qwen3-VL/Signemo; default recipes retain logits loss.
    enable_fused_weighted_ce: bool = False
    # Recompute scalar CE during backward instead of retaining one dense head gradient per conversation.
    recompute_fused_weighted_ce: bool = False
    # Packed Qwen3-VL segmented CE: sum native per-conversation head gradients in FP32, then cast once.
    qwen3_vl_accumulate_head_grad_fp32: bool = True
    # The recurrent precision option is specific to dense Qwen3.5 caption models.
    qwen35_fp32_recurrent_a_log: bool = False
    # Experimental numerical stabilization; preserves expert parameter/checkpoint layouts.
    qwen3_vl_moe_fixed_sum: bool = False
    # Experimental CP: replicate vision encoding, then shard merged decoder inputs.
    qwen3_vl_cp_multimodal: bool = False
    # Bound vision varlen backward workspaces; zero preserves one attention call.
    qwen3_vl_vision_attention_max_padded_tokens: int = 0
    # Group complete packed conversations to bound decoder varlen backward workspaces.
    qwen3_vl_decoder_attention_max_padded_tokens: int = 0
    trainable_map: Union[str, None] = None
    monkey_patch_for_text_only_data: bool = False

    # HF attention impl. Default "cosmos" routes through imaginaire.attention
    # (NATTEN/blackwell-fmha on GB200). Override to "flash_attention_2",
    # "sdpa", or "eager" for fallback.
    attn_implementation: str = "cosmos"

    # Qwen3-VL's patch projection is a non-overlapping Conv3d and is therefore
    # algebraically equivalent to a linear projection. ``auto`` selects the
    # linear implementation on A100 (SM80), where large FSDP runs have exposed
    # a cuDNN Conv3d backward failure.  No environment-time monkey patch is
    # required.
    qwen3_vl_patch_embed: str = "auto"

    # Qwen3-VL/Signemo shared fused loss defaults to chunked; segmented retains the scalar Liger path.
    fused_weighted_ce_backend: str = attrs.field(
        default="chunked", validator=attrs.validators.in_({"segmented", "chunked"})
    )
    fused_weighted_ce_chunk_size: int = attrs.field(default=4096, validator=attrs.validators.gt(0))
    # Chunked ignores the segmented-only recompute and qwen3_vl_accumulate_head_grad_fp32 flags.

    def __attrs_post_init__(self) -> None:
        if self.lora_rank <= 0:
            raise ValueError("lora_rank must be positive")
        if self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be positive")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.lora_bias not in {"none", "all", "lora_only"}:
            raise ValueError("lora_bias must be one of: none, all, lora_only")
        if self.lora_precision not in {None, "float32", "float16", "bfloat16"}:
            raise ValueError("lora_precision must be float32, float16, bfloat16, or unset")
        if self.qwen3_vl_patch_embed not in {"auto", "linear", "conv3d"}:
            raise ValueError("qwen3_vl_patch_embed must be auto, linear, or conv3d")


@attrs.define(slots=False)
class LBLConfig:
    """MoE load-balancing auxiliary loss for the Qwen3-VL-MoE backbone.

    Routing statistics are collected every step; these knobs control whether an auxiliary
    loss is built from them. The decoder adapter publishes the returned statistics for the
    loss collector outside compilation and checkpointing.
    """

    # "local" balances each rank's own token counts; "global" sums the counts across the
    # DP mesh first, balancing the global batch at the cost of a collective per step.
    method: str = attrs.field(default="local", validator=attrs.validators.in_({"local", "global"}))

    # Multiplier on the load-balancing loss added to the CE objective. None disables the
    # term entirely, which is the default so existing recipes are unchanged.
    coeff: float | None = None


@attrs.define(slots=False)
class VLMModelConfig:
    """Config for VLM model."""

    # Training infrastructure: parallelism mesh, torch.compile, activation
    # checkpointing, and FSDP / dtype precision. Consumed by VLMModel at
    # construction time.
    parallelism: ParallelismConfig = ParallelismConfig()
    compile: CompileConfig = CompileConfig()
    activation_checkpointing: ActivationCheckpointingConfig = ActivationCheckpointingConfig()
    precision: str = "bfloat16"

    policy: PolicyConfig = PolicyConfig()

    # MoE load-balancing auxiliary loss (Qwen3-VL-MoE only), disabled by default.
    lbl: LBLConfig = LBLConfig()

    # Optional audio inputs for standalone Reasoner CE/SFT, disabled by default.
    sound_und: bool = False
    sound_und_config: SoundUnderstandingConfig = SoundUnderstandingConfig()
    # Applied at model construction, before the optimizer is built.
    freeze: VLMFreezeConfig = VLMFreezeConfig()
    ema: EMAConfig = EMAConfig(enabled=False)

    # Force deterministic kernels in Flash-Attention init (slower; required for
    # parity bit-exactness). VLM-only knob — consumed by VLMModel.__init__ via
    # init_flash_attn_meta.
    deterministic: bool = False
