# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import logging
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cosmos3_serving.configs.common import ModelSourceConfig, Port, ServerConfig, normalized, override
from cosmos3_serving.configs.core import ReasonerCore, validate_core
from cosmos3_serving.configs.env import read_env
from cosmos3_serving.configs.sources import Cosmos3Settings
from cosmos3_serving.model import hardware
from cosmos3_serving.model.contracts import reasoner_compilation_config
from cosmos3_serving.model.model_source import (
    parse_model_source,
    validate_checkpoint_directory,
    validate_dflash_checkpoint_directory,
)
from cosmos3_serving.model.optimization_presets import preset_overrides
from cosmos3_serving.model.profile_contract import (
    DFLASH_DIRECTORIES,
    PRECISION_MIN_CC,
    UNIFIED_MEMORY_GPU_MEMORY_UTILIZATION,
)

REASONER_MIN_UNCHUNKED_MM_BATCH_TOKENS = 16_384
EDGE_REASONER_MIN_UNCHUNKED_MM_BATCH_TOKENS = 24_300
ENCODER_CUDAGRAPH_MIN_VRAM_GIB = 40.0
# One CUDA context outside vLLM: the API process.
CUDA_CONTEXT_GIB = 0.5
# vLLM overshoots its share after allocating the KV cache: DFlash CUDA graphs
# and the speculative decode warmup OOM a TP=2 BF16 Super at 0.973 on GB200.
MAX_GPU_MEMORY_UTILIZATION = 0.91
# Leave room for the vision encoder and NVDEC during concurrent video requests.
L20_VIDEO_MEMORY_CAPS = {
    ("edge", "bf16", "dflash"): 0.80,
    ("edge", "bf16", "none"): 0.80,
    ("edge", "fp8", "dflash"): 0.80,
    ("edge", "fp8", "none"): 0.70,
    ("nano", "fp8", "dflash"): 0.80,
}

logger = logging.getLogger(__name__)


def min_unchunked_mm_batch_tokens(model_variant: str) -> int:
    """Batch budget that fits one whole multimodal input when chunking is disabled."""
    if model_variant == "edge":
        return EDGE_REASONER_MIN_UNCHUNKED_MM_BATCH_TOKENS
    return REASONER_MIN_UNCHUNKED_MM_BATCH_TOKENS


class ReasonerServerConfig(ServerConfig):
    enable_log_requests: bool = False
    # API server processes in front of one vLLM engine; each has its own video decoders.
    api_server_count: int = Field(1, ge=1, le=16)


class BatchingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_model_len: int = -1
    max_num_seqs: int | None = Field(None, ge=1)
    max_num_batched_tokens: int | None = Field(None, ge=1)
    stream_interval: int = Field(1, ge=1)
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True

    @field_validator("max_model_len")
    @classmethod
    def _auto_or_positive(cls, value: int) -> int:
        if value == 0 or value < -1:
            raise ValueError(f"must be -1 (auto) or >= 1, got {value}")
        return value

    def resolve(self, model_variant: str, unchunked_mm: bool) -> None:
        if self.max_num_seqs is None:
            name = hardware.current_host().devices[0].name.lower()
            small = not any(chip in name for chip in ("spark", "gb10")) and (
                "4500" in name or "graphics device" in name
            )
            self.max_num_seqs = 8 if small else 256
        minimum = min_unchunked_mm_batch_tokens(model_variant) if unchunked_mm else 1
        if self.max_num_batched_tokens is None:
            self.max_num_batched_tokens = max(8192, minimum)
        elif self.max_num_batched_tokens < minimum:
            raise ValueError(
                f"COSMOS3_BATCHING__MAX_NUM_BATCHED_TOKENS must be at least {minimum} "
                "while chunked multimodal input is disabled, got "
                f"{self.max_num_batched_tokens}"
            )


class ReasonerMemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gpu_memory_headroom_gib: float = Field(1.0, ge=0.0)
    # GPU memory kept outside vLLM for the NVDEC video decoders and their CUDA
    # contexts.
    video_decoder_memory_gib: float = Field(0.0, ge=0.0)
    gpu_memory_utilization: float | None = Field(None, gt=0.0, le=1.0)

    def resolve(self, api_servers: int, core: ReasonerCore, speculative_method: str) -> None:
        if self.gpu_memory_utilization is not None:
            return
        gpu = hardware.current_host().devices[0]
        if gpu.total_vram_gib <= 0.0:
            self.gpu_memory_utilization = 0.93
            return
        pool_gib = gpu.total_vram_gib * (
            UNIFIED_MEMORY_GPU_MEMORY_UTILIZATION if gpu.unified_memory else 1.0
        )
        outside_gib = (
            api_servers * (CUDA_CONTEXT_GIB + self.video_decoder_memory_gib)
            + self.gpu_memory_headroom_gib
        )
        utilization_cap = MAX_GPU_MEMORY_UTILIZATION
        if core.num_gpus == 1 and "l20" in gpu.name.lower().split():
            profile = (core.model_variant, core.precision, speculative_method)
            utilization_cap = L20_VIDEO_MEMORY_CAPS.get(profile, utilization_cap)
        vllm_gib = min(pool_gib - outside_gib, gpu.total_vram_gib * utilization_cap)
        logger.debug(
            "GPU memory: vLLM gets %.2f GiB of the %.2f GiB pool; at least %.2f GiB is "
            "kept for CUDA contexts, video decoders and headroom.",
            vllm_gib,
            pool_gib,
            outside_gib,
        )
        if vllm_gib <= 0.0:
            raise ValueError(
                f"{gpu.name} has {pool_gib:.2f} GiB for the Reasoner, less than the "
                f"{outside_gib:.2f} GiB it needs outside vLLM; lower "
                "COSMOS3_MEMORY__GPU_MEMORY_HEADROOM_GIB or the video decoder budget."
            )
        self.gpu_memory_utilization = vllm_gib / gpu.total_vram_gib


class StreamingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    max_sessions: int | None = Field(2, ge=1)
    max_video_segments: int | None = Field(8, ge=1)
    idle_timeout_s: float | None = Field(900.0, gt=0.0)
    rest_idle_timeout_s: float | None = Field(120.0, gt=0.0)

    def resolve(self) -> None:
        for name in (
            "max_sessions", "max_video_segments", "idle_timeout_s", "rest_idle_timeout_s"
        ):
            if not self.enabled:
                setattr(self, name, None)
            elif getattr(self, name) is None:
                setattr(self, name, type(self).model_fields[name].default)

    def environment(self) -> dict[str, str]:
        """Every field as the env var that makes `StreamingSettings()` reproduce it."""
        return {
            f"COSMOS3_STREAMING__{name.upper()}": (
                "" if value is None
                else str(int(value)) if isinstance(value, bool)
                else str(value)
            )
            for name, value in self.model_dump().items()
        }

    @property
    def min_images(self) -> int:
        return 2 * self.max_sessions * self.max_video_segments if self.enabled else 0


class StreamingSettings(StreamingConfig, BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="COSMOS3_STREAMING__", env_ignore_empty=True
    )

    @model_validator(mode="after")
    def _resolve_settings(self) -> Self:
        self.resolve()
        return self


class MultimodalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    disable_chunked_mm_input: bool = True
    disable_mm_preprocessor_cache: bool = False
    max_images_per_prompt: int | None = Field(None, ge=0)
    max_videos_per_prompt: int | None = Field(None, ge=0)
    # The media stack has no H.264/HEVC software decoder; PyNvVideoCodec decodes
    # them on NVDEC.
    media_io_kwargs: dict[str, Any] | None = {"video": {"video_backend": "pynvvc"}}
    mm_processor_kwargs: dict[str, Any] | None = None
    mm_encoder_attn_backend: str | None = "FLASH_ATTN"
    mm_encoder_tp_mode: str | None = None
    video_pruning_rate: float = Field(0.6, ge=0.0, le=1.0)
    video_pruning_method: Literal["evs", "vidcom2"] | None = "vidcom2"

    def environment(self) -> dict[str, str]:
        return {"VLLM_VIDEO_LOADER_BACKEND": "pynvvc"}

    def resolve(self, streaming: StreamingConfig) -> None:
        if self.video_pruning_rate == 0:
            self.video_pruning_method = None
        elif self.video_pruning_method is None:
            self.video_pruning_method = "vidcom2"
        if streaming.enabled:
            override(
                self,
                "max_images_per_prompt",
                max(self.max_images_per_prompt or 0, streaming.min_images),
                "streaming is enabled",
            )
            override(
                self, "disable_mm_preprocessor_cache", True, "streaming is enabled"
            )


class ReasonerAccelerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    compilation_config: dict[str, Any] | None = None
    linear_backend: Annotated[
        Literal["auto", "cutlass", "flashinfer_cutlass", "flashinfer_cutedsl", "torch"]
        | None,
        normalized(str.lower),
    ] = None
    attention_backend: str | None = None
    guided_decoding_backend: str = "xgrammar"
    optimization_preset: Annotated[
        Literal["TTFT", "TPOT"] | None, normalized(str.upper)
    ] = None
    kv_cache_dtype: Literal["bfloat16", "fp8"] | None = None
    disable_flashinfer_q_quantization: bool | None = None
    async_scheduling: bool | None = None
    enable_flashinfer_autotune: bool | None = None

    def resolve(
        self, core: ReasonerCore, speculative_method: str, streaming: bool, dynamo: bool
    ) -> None:
        host, precision = hardware.current_host(), core.precision
        if self.kv_cache_dtype is None:
            if precision != "bf16" and host.capability >= PRECISION_MIN_CC["fp8"]:
                self.kv_cache_dtype = "fp8"
            # FP8 KV lets co-scheduled streaming sessions change each other's answers,
            # and DFlash with FP8 KV fails to start on Ada and RTX Blackwell.
            if streaming or (speculative_method == "dflash" and host.sm_version != "sm_90"):
                self.kv_cache_dtype = "bfloat16"
        if self.attention_backend is None:
            if host.sm_version == "sm_90" and precision == "fp8":
                self.attention_backend = "FLASH_ATTN"
            elif precision == "fp8":
                self.attention_backend = "FLASHINFER"
                if (
                    self.disable_flashinfer_q_quantization is None
                    and core.model_variant == "edge"
                ):
                    self.disable_flashinfer_q_quantization = True
        if self.enable_flashinfer_autotune is None and speculative_method == "dflash":
            self.enable_flashinfer_autotune = False
        if streaming:
            override(self, "async_scheduling", False, "streaming is enabled")
        elif self.async_scheduling is None and dynamo:
            self.async_scheduling = True
        if self.linear_backend is None:
            # The Torch NVFP4 kernel is available only on SM10x.
            self.linear_backend = (
                "auto" if precision == "nvfp4" and host.capability[0] != 10 else "torch"
            )
        if self.compilation_config is None:
            gpu = host.devices[0]
            if any(chip in gpu.name.lower() for chip in ("spark", "gb10")):
                self.compilation_config = {
                    "cudagraph_mode": "NONE",
                    "compile_mm_encoder": True,
                }
            else:
                self.compilation_config = {
                    "cudagraph_mode": "FULL_AND_PIECEWISE",
                    "compile_mm_encoder": True,
                    "cudagraph_mm_encoder": True,
                    "encoder_cudagraph_token_budgets": [4096, 8192, 10240],
                }
                if (
                    not gpu.unified_memory
                    and 0.0 < gpu.total_vram_gib < ENCODER_CUDAGRAPH_MIN_VRAM_GIB
                ):
                    self.compilation_config.pop("encoder_cudagraph_token_budgets")
                    self.compilation_config["cudagraph_mm_encoder"] = False
        self.compilation_config = reasoner_compilation_config(
            precision, self.compilation_config
        )
        if streaming and self.compilation_config.get("cudagraph_mm_encoder"):
            logger.info(
                "Disabling multimodal encoder CUDA graphs for better streaming "
                "stability under high load."
            )
            self.compilation_config["cudagraph_mm_encoder"] = False
            self.compilation_config.pop("encoder_cudagraph_token_budgets", None)


class SpeculativeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["dflash", "ngram", "none"] = "dflash"
    num_speculative_tokens: int | None = Field(None, ge=1)
    dflash_model_path: Path | None = None
    attention_backend: str | None = "FLASH_ATTN"
    prompt_lookup_min: int | None = 2
    prompt_lookup_max: int | None = 5
    # Extra vLLM speculative_config keys, merged over the method's settings.
    config: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _ignore_inactive_settings(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        method = data.get("method", "dflash")
        if method != "dflash" and data.get("dflash_model_path"):
            raise ValueError(
                "COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH cannot be used when DFlash is disabled"
            )
        if method == "none" and data.get("config"):
            raise ValueError("COSMOS3_SPECULATIVE__CONFIG requires speculation to be enabled")
        if method == "none":
            ignored = cls.model_fields.keys() - {"method"}
        elif method == "ngram":
            ignored = {"dflash_model_path", "attention_backend"}
        else:
            return data
        # Drop inactive values before field validation, including stale or
        # malformed values inherited from env files and optimization presets.
        return {key: value for key, value in data.items() if key not in ignored}

    @field_validator("config")
    @classmethod
    def _keep_method_settings(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value and {"method", "model"} & value.keys():
            raise ValueError("COSMOS3_SPECULATIVE__CONFIG cannot set reserved keys method or model")
        return value

    @field_validator("dflash_model_path", mode="before")
    @classmethod
    def _local_draft_path(cls, value: Any) -> Path | None:
        source = parse_model_source(
            str(value) if value is not None else None,
            env_var_name="COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH",
            allow_huggingface=False,
        )
        return Path(source.original_value) if source is not None else None

    def resolve(self, default_draft: Path) -> None:
        if self.method == "none":
            for name in type(self).model_fields.keys() - {"method"}:
                setattr(self, name, None)
            return
        if self.num_speculative_tokens is None:
            self.num_speculative_tokens = 7 if self.method == "dflash" else 3
        if self.method == "dflash":
            self.prompt_lookup_min = self.prompt_lookup_max = None
            if self.attention_backend is None:
                self.attention_backend = "FLASH_ATTN"
            self.dflash_model_path = self.dflash_model_path or default_draft
            validate_dflash_checkpoint_directory(self.dflash_model_path)
        else:
            self.dflash_model_path = self.attention_backend = None
            if self.prompt_lookup_min is None:
                self.prompt_lookup_min = 2
            if self.prompt_lookup_max is None:
                self.prompt_lookup_max = 5


class DynamoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker: bool = False
    frontend_port: Port | None = 8080
    discovery_backend: Annotated[str, normalized(str), Field(min_length=1)] | None = "file"
    arguments: dict[str, Any] = {}
    streaming_endpoint: str | None = None

    def resolve(self, streaming: StreamingConfig) -> None:
        if not self.worker:
            self.frontend_port = None
            self.discovery_backend = None
            self.arguments = {}
            self.streaming_endpoint = None
            return
        if self.frontend_port is None:
            self.frontend_port = 8080
        if self.discovery_backend is None:
            self.discovery_backend = "file"
        if "discovery_backend" in self.arguments:
            raise ValueError(
                "Set the Dynamo discovery backend with COSMOS3_DYNAMO__DISCOVERY_BACKEND"
            )
        self.arguments.setdefault("enable_multimodal", True)
        if not streaming.enabled:
            override(self, "streaming_endpoint", None, "streaming is disabled")
        elif self.streaming_endpoint is None:
            namespace = self.arguments.get(
                "namespace", read_env("DYN_NAMESPACE", default="dynamo")
            )
            if suffix := read_env("DYN_NAMESPACE_WORKER_SUFFIX"):
                namespace += "-" + suffix
            component = self.arguments.get("component", "backend")
            if endpoint := self.arguments.get("endpoint", read_env("DYN_ENDPOINT")):
                namespace, component, _ = endpoint.removeprefix("dyn://").split(".")
            self.streaming_endpoint = f"{namespace}.{component}.streaming"


class ReasonerConfig(Cosmos3Settings):
    model_type: Annotated[Literal["reasoner"], normalized(str.lower)] = "reasoner"
    core: ReasonerCore = ReasonerCore()
    model: ModelSourceConfig = ModelSourceConfig()
    server: ReasonerServerConfig = ReasonerServerConfig()
    batching: BatchingConfig = BatchingConfig()
    memory: ReasonerMemoryConfig = ReasonerMemoryConfig()
    multimodal: MultimodalConfig = MultimodalConfig()
    acceleration: ReasonerAccelerationConfig = ReasonerAccelerationConfig()
    speculative: SpeculativeConfig = SpeculativeConfig()
    streaming: StreamingConfig = StreamingConfig()
    dynamo: DynamoConfig = DynamoConfig()

    @property
    def served_model_name(self) -> str:
        return f"nvidia/cosmos3-{self.core.model_variant}-reasoner"

    def api_metadata(self) -> dict[str, str | bool]:
        return {
            "model_type": self.model_type,
            "model_variant": self.core.model_variant,
            "served_model_name": self.served_model_name,
            "streaming_enabled": self.streaming.enabled,
            "inference_endpoint": "/v1/chat/completions",
        }

    @model_validator(mode="before")
    @classmethod
    def _apply_preset(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Fill unset values from the optimization preset; explicit values win."""
        name = dict(data.get("acceleration") or {}).get("optimization_preset")
        if name is None:
            return data
        core = dict(data.get("core") or {})
        chunking = dict(data.get("multimodal") or {}).get("disable_chunked_mm_input")
        overrides = preset_overrides(
            name,
            gpu_memory_gib=hardware.current_host().usable_total_gib,
            tensor_parallel_size=int(core.get("num_gpus") or 1),
            disable_chunked_mm_input=(
                None if chunking is None else TypeAdapter(bool).validate_python(chunking)
            ),
            min_unchunked_mm_batch_tokens=min_unchunked_mm_batch_tokens(
                core.get("model_variant", ReasonerCore.model_fields["model_variant"].default)
            ),
        )
        for group, values in overrides.items():
            data[group] = {**values, **dict(data.get(group) or {})}
        return data

    def resolve(self, *, validate_checkpoint: bool = False) -> Self:
        core, model = self.core, self.model
        core.resolve()
        model.resolve()
        if validate_checkpoint or "model_path" in model.model_fields_set:
            checkpoint = validate_checkpoint_directory(model.model_path)
            if mismatched := [
                f"{name}={getattr(core, name)} (checkpoint: {getattr(checkpoint, name)})"
                for name in ("model_variant", "precision")
                if getattr(core, name) != getattr(checkpoint, name)
            ]:
                raise ValueError(
                    f"core does not match checkpoint {model.model_path}: {', '.join(mismatched)}"
                )
        validate_core("reasoner", core)

        self.speculative.resolve(
            model.model_path / DFLASH_DIRECTORIES[core.model_variant]
        )
        self.streaming.resolve()
        if self.dynamo.worker and self.server.api_server_count > 1:
            raise ValueError("COSMOS3_SERVER__API_SERVER_COUNT > 1 is not supported for Dynamo workers")
        if self.streaming.enabled and self.server.api_server_count > 1:
            # Each API server keeps its own sessions, and a client's requests can reach any of them.
            raise ValueError("COSMOS3_SERVER__API_SERVER_COUNT > 1 is not supported with streaming")
        self.memory.resolve(self.server.api_server_count, core, self.speculative.method)
        self.acceleration.resolve(
            core, self.speculative.method, self.streaming.enabled, self.dynamo.worker
        )
        self.batching.resolve(
            core.model_variant, self.multimodal.disable_chunked_mm_input
        )
        self.multimodal.resolve(self.streaming)
        self.dynamo.resolve(self.streaming)
        return self
