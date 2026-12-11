# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import sys
from typing import Any, Self

from ..configs import ReasonerConfig
from ..plugins import vllm_plugins
from ..plugins.reasoner import ReasonerEndpointPlugin
from .command import Command


class VllmStartupCommand(Command):
    """`vllm serve` for the Reasoner, with engine arguments rendered as CLI flags."""

    @classmethod
    def from_config(
        cls, config: ReasonerConfig, *, host: str = "0.0.0.0", port: int | None = None,
        endpoint_plugin: str = ReasonerEndpointPlugin.name,
    ) -> Self:
        return cls(
            # The launcher's interpreter, so vLLM loads the plugins installed beside it.
            executable=[sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"],
            arguments={
                "host": host,
                "port": config.server.http_api_port if port is None else port,
                "api_server_count": config.server.api_server_count
                if config.server.api_server_count > 1
                else None,
                **build_engine_args(config),
            },
            environment={
                # In-process readers of StreamingSettings() see only the environment.
                "COSMOS3_CORE__MODEL_VARIANT": config.core.model_variant,
                **config.streaming.environment(),
                **config.multimodal.environment(),
                "VLLM_PLUGINS": vllm_plugins(streaming=config.streaming.enabled, endpoint=endpoint_plugin),
            },
        )


def build_engine_args(config: ReasonerConfig) -> dict[str, Any]:
    """Translate resolved settings into vLLM's wire format without caching copies."""
    speculative = config.speculative
    speculative_config = None
    if speculative.method == "dflash":
        speculative_config = {
            "method": "dflash",
            "model": str(speculative.dflash_model_path),
            "num_speculative_tokens": speculative.num_speculative_tokens,
            "attention_backend": speculative.attention_backend,
        }
    elif speculative.method == "ngram":
        speculative_config = {
            "method": "ngram_gpu",
            "num_speculative_tokens": speculative.num_speculative_tokens,
            "prompt_lookup_min": speculative.prompt_lookup_min,
            "prompt_lookup_max": speculative.prompt_lookup_max,
        }
    if speculative_config is not None and speculative.config:
        speculative_config = {**speculative_config, **speculative.config}
    attention_config = {
        name: value
        for name, value in {
            "backend": config.acceleration.attention_backend,
            "disable_flashinfer_q_quantization": config.acceleration.disable_flashinfer_q_quantization,
        }.items()
        if value is not None
    }
    args: dict[str, Any] = {
        "model": str(config.model.model_path),
        "served_model_name": config.served_model_name,
        "tensor_parallel_size": config.core.num_gpus,
        "trust_remote_code": True,
        "trust_request_chat_template": True,
        # The Reasoner API accepts per-request media_io_kwargs, such as video fps.
        "trust_request_mm_kwargs": True,
        "enable_auto_tool_choice": True,
        "tool_call_parser": "hermes",
        "chat_template_content_format": "auto",
        "reasoning_config": {
            "reasoning_start_str": "<think>",
            "reasoning_end_str": "</think>",
        },
        "structured_outputs_config": {
            "enable_in_reasoning": True,
            "backend": config.acceleration.guided_decoding_backend,
        },
        "enable_log_requests": config.server.enable_log_requests,
        "max_model_len": config.batching.max_model_len,
        "max_num_seqs": config.batching.max_num_seqs,
        "max_num_batched_tokens": config.batching.max_num_batched_tokens,
        "stream_interval": config.batching.stream_interval,
        "gpu_memory_utilization": config.memory.gpu_memory_utilization,
        "enable_prefix_caching": config.batching.enable_prefix_caching,
        "enable_chunked_prefill": config.batching.enable_chunked_prefill,
        "disable_chunked_mm_input": config.multimodal.disable_chunked_mm_input,
        "media_io_kwargs": config.multimodal.media_io_kwargs,
        "mm_processor_kwargs": config.multimodal.mm_processor_kwargs,
        "mm_encoder_attn_backend": config.multimodal.mm_encoder_attn_backend,
        "mm_encoder_tp_mode": config.multimodal.mm_encoder_tp_mode,
        "kv_cache_dtype": config.acceleration.kv_cache_dtype,
        "speculative_config": speculative_config,
        "enable_flashinfer_autotune": config.acceleration.enable_flashinfer_autotune,
        "attention_config": attention_config or None,
        "compilation_config": config.acceleration.compilation_config,
        "video_pruning_rate": config.multimodal.video_pruning_rate,
        "video_pruning_method": config.multimodal.video_pruning_method,
        "linear_backend": config.acceleration.linear_backend,
        "async_scheduling": config.acceleration.async_scheduling,
    }
    mm_limits = {}
    if config.multimodal.max_images_per_prompt is not None:
        mm_limits["image"] = config.multimodal.max_images_per_prompt
    if config.multimodal.max_videos_per_prompt is not None:
        mm_limits["video"] = config.multimodal.max_videos_per_prompt
    if mm_limits:
        args["limit_mm_per_prompt"] = mm_limits
    if config.multimodal.disable_mm_preprocessor_cache:
        args["mm_processor_cache_gb"] = 0
    return args
