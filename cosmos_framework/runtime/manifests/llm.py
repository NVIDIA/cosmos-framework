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

"""Existing native LLM meta builders and attention diagnostics."""

from __future__ import annotations

import json
from typing import Any, Callable

import torch
import torch.nn as nn

from cosmos_framework.configs.base.defaults.experimental.llm import LLMPretrainModelConfig
from cosmos_framework.runtime.backends.llm import get_sdp_backend_flags
from cosmos_framework.runtime.logging import log

# ---------------------------------------------------------------------------
# Model builders per family
# ---------------------------------------------------------------------------


def _build_qwen3(
    config: LLMPretrainModelConfig, dtype: torch.dtype
) -> tuple[nn.Module, Callable[[nn.Module], nn.ModuleList]]:
    """Instantiate a Qwen3ForCausalLM on the meta device.

    Returns ``(model, get_transformer_layers)`` where ``get_transformer_layers``
    is a callable ``(net) -> nn.ModuleList`` used by ``build_net`` to apply
    per-layer torch.compile and FSDP2 sharding without hardcoding the path.

    Building on meta allocates no memory and consumes no RNG, so per-rank
    seed divergence (from ``set_random_seed(by_rank=True)``) has no effect.
    Actual weight values are set later in ``build_net``.
    """
    from cosmos_framework.model.reasoner.llm.qwen3.configuration_qwen3 import Qwen3Config
    from cosmos_framework.model.reasoner.llm.qwen3.qwen3 import Qwen3ForCausalLM

    if config.config_path is not None:
        with open(config.config_path) as f:
            cfg_dict = json.load(f)
        # Ensure pad_token_id is set (required by Qwen3Model but often missing from JSON configs)
        cfg_dict.setdefault("pad_token_id", cfg_dict.get("eos_token_id"))
        cfg_dict.update(config.hf_config_overrides)
        model_cfg = Qwen3Config(**cfg_dict)
    else:
        model_cfg = Qwen3Config(**config.hf_config_overrides)

    with torch.device("meta"):
        model = Qwen3ForCausalLM(model_cfg)

    # Dtype cast on meta is free — no data movement, just metadata update.
    model = model.to(dtype=dtype)
    return model, lambda net: net.model.layers


def _build_deepseekv3(
    config: LLMPretrainModelConfig, dtype: torch.dtype
) -> tuple[nn.Module, Callable[[nn.Module], nn.ModuleList]]:
    """Instantiate a DeepseekV3ForCausalLM on the meta device."""
    from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.configuration_deepseek_v3 import (
        DeepseekV3Config,
    )
    from cosmos_framework.model.reasoner.llm.experimental.deepseekv3.deepseek_v3 import (
        DeepseekV3ForCausalLM,
    )

    if config.config_path is not None:
        with open(config.config_path) as f:
            cfg_dict = json.load(f)
        cfg_dict.setdefault("pad_token_id", cfg_dict.get("eos_token_id"))
        cfg_dict.update(config.hf_config_overrides)
        model_cfg = DeepseekV3Config(**cfg_dict)
    else:
        model_cfg = DeepseekV3Config(**config.hf_config_overrides)

    with torch.device("meta"):
        model = DeepseekV3ForCausalLM(model_cfg)

    model = model.to(dtype=dtype)
    return model, lambda net: net.model.layers


def _build_gptoss(
    config: LLMPretrainModelConfig, dtype: torch.dtype
) -> tuple[nn.Module, Callable[[nn.Module], nn.ModuleList]]:
    """Instantiate a dense GptOssForCausalLM on the meta device."""
    from cosmos_framework.model.reasoner.llm.experimental.gptoss.configuration_gptoss import (
        GptOssConfig,
    )
    from cosmos_framework.model.reasoner.llm.experimental.gptoss.gptoss import GptOssForCausalLM

    if config.config_path is not None:
        with open(config.config_path) as f:
            cfg_dict = json.load(f)
        cfg_dict.update(config.hf_config_overrides)
        model_cfg = GptOssConfig(**cfg_dict)
    else:
        model_cfg = GptOssConfig(**config.hf_config_overrides)

    with torch.device("meta"):
        model = GptOssForCausalLM(model_cfg)

    model = model.to(dtype=dtype)
    return model, lambda net: net.model.layers


def _build_gemma4(
    config: LLMPretrainModelConfig, dtype: torch.dtype
) -> tuple[nn.Module, Callable[[nn.Module], nn.ModuleList]]:
    """Instantiate a dense Gemma4ForCausalLM on the meta device."""
    from cosmos_framework.model.reasoner.llm.experimental.gemma4.configuration_gemma4 import (
        Gemma4TextConfig,
    )
    from cosmos_framework.model.reasoner.llm.experimental.gemma4.gemma4 import Gemma4ForCausalLM

    if config.config_path is not None:
        with open(config.config_path) as f:
            cfg_dict = json.load(f)
        cfg_dict.update(config.hf_config_overrides)
        model_cfg = Gemma4TextConfig(**cfg_dict)
    else:
        model_cfg = Gemma4TextConfig(**config.hf_config_overrides)

    with torch.device("meta"):
        model = Gemma4ForCausalLM(model_cfg)

    model = model.to(dtype=dtype)
    return model, lambda net: net.model.layers


_MODEL_BUILDERS: dict[str, Callable[..., tuple[nn.Module, Callable[[nn.Module], nn.ModuleList]]]] = {
    "deepseek_v3": _build_deepseekv3,
    "deepseekv3": _build_deepseekv3,
    "gemma4": _build_gemma4,
    "gemma4_e2b": _build_gemma4,
    "gpt_oss": _build_gptoss,
    "gptoss": _build_gptoss,
    "qwen3": _build_qwen3,
}


def _describe_attention_kernel(
    attn_implementation: str,
    sdpa_backends: dict[str, bool | str],
    use_i4_attention: bool,
    i4_attention_backend: str | None,
) -> str:
    """Return the expected attention kernel family from the configured frontend/backend flags."""
    if use_i4_attention:
        return f"i4_attention_{i4_attention_backend or 'auto'}"
    if attn_implementation == "flash_attention_2":
        return "flash_attention_2"
    if attn_implementation == "eager":
        return "eager_attention_forward"
    if attn_implementation != "sdpa":
        return f"{attn_implementation}_attention"

    enabled_backends = [name for name, enabled in sdpa_backends.items() if enabled is True]
    if enabled_backends == ["cudnn"]:
        return "torch_sdpa_cudnn"
    return f"torch_sdpa_dispatcher(enabled={enabled_backends})"


def _get_transformers_attention_interface_name(attn_implementation: str, use_i4_attention: bool) -> str:
    """Resolve the Transformers attention callable name for logging."""
    if use_i4_attention:
        return "i4_attention_forward"
    if attn_implementation == "eager":
        return "eager_attention_forward"

    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception as error:
        return f"unavailable:{type(error).__name__}"

    try:
        attention_interface = ALL_ATTENTION_FUNCTIONS[attn_implementation]
    except KeyError:
        return "unregistered"
    except Exception as error:
        return f"unavailable:{type(error).__name__}"
    return getattr(attention_interface, "__name__", attention_interface.__class__.__name__)


def _find_first_attention_module(net: nn.Module) -> nn.Module | None:
    """Find one attention module for architecture-shape logging."""
    for module in net.modules():
        if module.__class__.__name__.endswith("Attention"):
            return module
    return None


def _get_deepseek_value_padding_info(model_config: Any, attn_implementation: str) -> dict[str, bool | int | str | None]:
    """Return whether the DeepSeek MLA path will pad V before attention."""
    qk_head_dim = getattr(model_config, "qk_head_dim", None)
    v_head_dim = getattr(model_config, "v_head_dim", None)
    pad_value_for_sdpa = getattr(model_config, "pad_value_to_qk_head_dim_for_sdpa", None)
    if not isinstance(qk_head_dim, int) or not isinstance(v_head_dim, int):
        return {
            "value_pad_width": None,
            "will_pad_value": None,
            "reason": "unknown_head_dims",
        }

    value_pad_width = qk_head_dim - v_head_dim
    will_pad_value = value_pad_width > 0 and (
        attn_implementation == "flash_attention_2" or (attn_implementation == "sdpa" and bool(pad_value_for_sdpa))
    )
    return {
        "value_pad_width": max(value_pad_width, 0),
        "will_pad_value": will_pad_value,
        "reason": "flash_attention_2_requires_equal_qkv_dims"
        if attn_implementation == "flash_attention_2" and will_pad_value
        else "sdpa_pad_flag"
        if attn_implementation == "sdpa" and will_pad_value
        else "not_required",
    }


def _log_attention_kernel_config(net: nn.Module) -> None:
    """Log the configured LLM attention path once during model construction."""
    model_config = getattr(net, "config", None)
    attn_implementation = getattr(model_config, "_attn_implementation", None)
    if attn_implementation is None:
        attn_implementation = getattr(model_config, "attn_implementation", "unknown")
    use_i4_attention = bool(getattr(model_config, "use_i4_attention", False))
    i4_attention_backend = getattr(model_config, "i4_attention_backend", None)

    attention_module = _find_first_attention_module(net)
    attention_module_name = attention_module.__class__.__name__ if attention_module is not None else "unknown"
    attention_info = {
        "num_attention_heads": getattr(model_config, "num_attention_heads", None),
        "num_key_value_heads": getattr(model_config, "num_key_value_heads", None),
        "head_dim": getattr(model_config, "head_dim", None),
        "qk_head_dim": getattr(model_config, "qk_head_dim", None),
        "v_head_dim": getattr(model_config, "v_head_dim", None),
        "qk_nope_head_dim": getattr(model_config, "qk_nope_head_dim", None),
        "qk_rope_head_dim": getattr(model_config, "qk_rope_head_dim", None),
        "sliding_window": getattr(model_config, "sliding_window", None),
        "use_sliding_window": getattr(model_config, "use_sliding_window", None),
        "use_qk_norm": getattr(model_config, "use_qk_norm", None),
        "use_i4_attention": use_i4_attention,
        "i4_attention_backend": i4_attention_backend,
        "i4_attention_deterministic": getattr(model_config, "i4_attention_deterministic", None),
        "pad_value_to_qk_head_dim_for_sdpa": getattr(model_config, "pad_value_to_qk_head_dim_for_sdpa", None),
        "deepseek_value_padding": _get_deepseek_value_padding_info(model_config, str(attn_implementation)),
    }
    support_info = {
        "supports_flash_attn": getattr(net, "_supports_flash_attn", None),
        "supports_sdpa": getattr(net, "_supports_sdpa", None),
        "supports_flex_attn": getattr(net, "_supports_flex_attn", None),
        "supports_attention_backend": getattr(net, "_supports_attention_backend", None),
    }
    sdpa_backends = get_sdp_backend_flags()
    log.critical(
        "[LLMPretrainModel] attention kernel config: "
        f"impl={attn_implementation}, "
        f"transformers_interface={_get_transformers_attention_interface_name(str(attn_implementation), use_i4_attention)}, "
        f"expected_kernel={_describe_attention_kernel(str(attn_implementation), sdpa_backends, use_i4_attention, i4_attention_backend)}, "
        f"attention_module={attention_module_name}, "
        f"attention_info={attention_info}, "
        f"sdpa_backends={sdpa_backends}, "
        f"support_info={support_info}. "
        "For impl=sdpa with more than one backend enabled, PyTorch selects the actual runtime kernel."
    )


from types import MethodType

from cosmos_framework.configs.base.defaults.experimental.llm import _coerce_llm_pretrain_config
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.backends.llm import resolve_dtype, set_sdp_backend_flags
from cosmos_framework.runtime.profiling.timers import timer
from cosmos_framework.trainer.optimization.ema import llm_ema_scope, set_up_llm_ema_decay
from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.trainer.pipelines.reasoner.llm import LLMPretrainModel


def set_precision(self: LLMPretrainModel) -> None:
    self._dtype = resolve_dtype(self.config.precision)
    self.precision = self._dtype
    self.tensor_kwargs = {"device": "cuda", "dtype": self.precision}
    self.tensor_kwargs_fp32 = {"device": "cuda", "dtype": torch.float32}
    log.critical(f"[{self.log_prefix}] precision: {self.precision}")


def set_up_attention_backend(self: LLMPretrainModel) -> None:
    """Apply process-wide attention backend settings before model construction."""
    set_sdp_backend_flags(self.config.sdpa_kernel_backends, self.log_prefix)


def set_up_parallelism(self: LLMPretrainModel) -> None:
    """Build ParallelDims and device meshes when distributed is initialized."""
    if not torch.distributed.is_initialized():
        self._parallel_dims = None
        return

    self._parallel_dims = ParallelDims(
        enable_inference_mode=False,
        world_size=torch.distributed.get_world_size(),
        dp_shard=self.config.parallelism.data_parallel_shard_degree,
    )
    self._parallel_dims.build_meshes(device_type="cuda")


@timer("LLMBaseModel: set_up_model")
def set_up_model(self: LLMPretrainModel) -> None:
    self.net = build_net(self, dtype=self.precision)
    n_params = sum(p.numel() for p in self.net.parameters())

    if self.config.ema.enabled:
        from cosmos_framework.trainer.optimization.ema import DTensorFastEmaModelUpdater

        self.net_ema = build_net(self, dtype=torch.float32)
        self.net_ema.requires_grad_(False)
        self.net_ema_worker = DTensorFastEmaModelUpdater()

        set_up_llm_ema_decay(self)
        self.net_ema_worker.copy_to(src_model=self.net, tgt_model=self.net_ema)

    log.critical(f"[{self.log_prefix}] {n_params / 1e6:.1f}M parameters")


def build_net(self: LLMPretrainModel, dtype: torch.dtype) -> nn.Module:
    """Build, meta-parallelize, materialize, then initialize/load a net."""
    from cosmos_framework.model.reasoner.llm.parallelize import parallelize_llm

    net, get_transformer_layers = self.build_meta_net(dtype)
    self._get_transformer_layers: Callable[[nn.Module], nn.ModuleList] = get_transformer_layers
    self.on_meta_net_built(net)

    should_shard = self._parallel_dims is not None and self._parallel_dims.dp_shard_enabled
    parallelize_llm(
        net,
        get_transformer_layers,
        parallel_dims=self._parallel_dims if should_shard else None,
        config=self.config.parallelism,
    )
    if self.config.parallelism.use_activation_checkpointing:
        log.critical(f"[{self.log_prefix}] Activation checkpointing enabled (PTD checkpoint_wrapper)")
    if self.config.parallelism.use_torch_compile:
        log.critical(f"[{self.log_prefix}] Per-layer torch.compile enabled")
    if should_shard:
        log.critical(
            f"[{self.log_prefix}] FSDP2 enabled on meta model before materialization: "
            f"dp_shard={self._parallel_dims.dp_shard}, "
            f"dp_replicate={self._parallel_dims.dp_replicate}"
        )

    net.to_empty(device="cuda")
    self.initialize_or_load_weights(net)
    self.register_training_buffers(net)

    if self._parallel_dims is not None and not should_shard and self._parallel_dims.dp_replicate_enabled:
        log.critical(
            f"[{self.log_prefix}] FSDP2 disabled for replicate-only data parallelism: "
            f"dp_shard={self._parallel_dims.dp_shard}, "
            f"dp_replicate={self._parallel_dims.dp_replicate}; "
            "use trainer.distributed_parallelism=ddp for gradient synchronization"
        )

    return net


def build_meta_net(
    self: LLMPretrainModel, dtype: torch.dtype
) -> tuple[nn.Module, Callable[[nn.Module], nn.ModuleList]]:
    """Build the causal LM on meta and return the transformer-layer accessor."""
    builder = _MODEL_BUILDERS.get(self.config.model_key)
    if builder is None:
        raise ValueError(f"Unknown model_key '{self.config.model_key}'. Supported: {list(_MODEL_BUILDERS)}")

    net, get_transformer_layers = builder(self.config, dtype)
    _log_attention_kernel_config(net)
    return net, get_transformer_layers


def initialize_or_load_weights(self: LLMPretrainModel, net: nn.Module) -> None:
    """Initialise random weights during ``build_net``."""
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        torch.cuda.manual_seed(0)
        net.init_weights()
    log.critical("[LLMPretrainModel] Random weight initialization complete (all ranks, seed=0)")


def initialize_llm_pretrain(self: LLMPretrainModel, config: LLMPretrainModelConfig | dict[str, Any] | None) -> None:
    config = _coerce_llm_pretrain_config(config)
    PipelineBase.__init__(self)
    self.build_meta_net = MethodType(build_meta_net, self)
    self.ema_scope = MethodType(llm_ema_scope, self)
    self.initialize_or_load_weights = MethodType(initialize_or_load_weights, self)
    self.config = config
    self.log_prefix = self.__class__.__name__
    log.critical(f"[{self.log_prefix}] config: {self.config}")

    set_precision(self)
    set_up_attention_backend(self)
    set_up_parallelism(self)
    self.set_up_components()
    set_up_model(self)
    log.critical(f"[LLMPretrainModel] max_seq_len={self.config.max_seq_len} (dataloader must not exceed this)")
    self.set_up_post_model()
