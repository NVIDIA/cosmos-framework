# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import os
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from ..model import hardware
from ..model.profile_contract import (
    MODEL_VARIANT_BY_SHAPE,
    MODEL_VARIANT_FAMILIES,
    MODEL_WORKSPACE,
    PRECISION_BY_QUANTIZATION,
    PRECISION_MIN_CC,
    cublas_fp8_linear_backend,
)
from .common import ModelSourceConfig, Port, ServerConfig, normalized
from .core import GeneratorCore, derive_parallelism, validate_core
from .sources import Cosmos3Settings

# Model variant -> (supported request mode, fixed steps, default flow shift).
_VARIANT_CONTRACTS: dict[str, tuple[str, int | None, float | None]] = {
    "edge-droid": ("action", None, None),
    "nano": ("any", None, None),
    "multiview": ("any", None, None),
    "nano-droid": ("action", None, None),
    "super": ("any", None, None),
    "super-t2i": ("text2image", None, 3.0),
    "super-t2i-4step": ("text2image", 4, 1.0),
    "super-i2v": ("image2video", None, 10.0),
    "super-i2v-4step": ("image2video", 4, 1.0),
}
_PROMPT_UPSAMPLING_STYLES = ("external_api", "reasoner")
# Default token rows per SeaCache residual chunk, applied to multiview only.
_MULTIVIEW_SEACACHE_CHUNK_ROWS = 65536
# Multiview requests run for hours: a 4 h request deadline, and a keep-alive above
# uvicorn's 5 s because pooled clients build large bodies slowly.
_MULTIVIEW_REQUEST_TIMEOUT_S = 14400.0
# Layout name the bundled sparse recipes use for all-dense attention.
DENSE_ATTENTION_LAYOUT = "dense"
# Bundled recipes run requests with fewer generation tokens fully dense. A
# request has latent_frames * height/32 * width/32 of them. One value for every
# SKU, measured with Nano FP8 at 35 steps on H100, H200, GH200, B200 and B300.
# With SeaCache off sparse breaks even between 2,300 tokens (H100) and 5,700
# (B300); with the default SeaCache it wins reliably only from 6,000-6,400 on
# all five. Below 2,000 tokens it is 15-55% slower everywhere.
SPARSE_ATTENTION_MIN_TOKENS = 6144
_MULTIVIEW_KEEP_ALIVE_TIMEOUT_S = 10
# Multiview layer-offload engine memory settings; a value already in the environment wins.
MULTIVIEW_LAYER_ENGINE_ENV = {
    "VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS": "8",
    "VLLM_OMNI_SEACACHE_HISTORY_DEVICE": "cpu",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "VLLM_OMNI_COSMOS3_MULTIVIEW_VAE_OFFLOAD": "1",
}
_SEA_CACHE_DEFAULTS = {
    "sea_threshold": 0.25,
    "sea_residual_order": 1,
    "sea_max_consecutive_cached": 2,
    "sea_power_exp": 3.0,
}


class GeneratorServerConfig(ServerConfig):
    triton_grpc_port: Port = 8001
    triton_metrics_port: Port = 8002
    request_timeout_s: float | None = None
    keep_alive_timeout_s: int | None = Field(None, ge=1)
    enable_perf_log: bool = False


class ParallelismConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cfg_size: int | None = Field(None, ge=1)
    tp_size: int | None = Field(None, ge=1)
    ulysses_size: int | None = Field(None, ge=1)
    dp_replicas: int | None = Field(None, ge=1)

    @property
    def world_size(self) -> int:
        return self.cfg_size * self.tp_size * self.ulysses_size

    def resolve(self, num_gpus: int, profile: str, distilled: bool) -> None:
        sizes = self.model_dump()
        if all(value is None for value in sizes.values()):
            sizes = derive_parallelism(num_gpus, profile, distilled)
        for name, value in sizes.items():
            setattr(self, name, value or 1)


class GeneratorMemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offload_mode: Annotated[
        Literal["none", "model", "layer"], normalized(str.lower)
    ] = "none"
    text_guard_offload: bool = False
    video_guard_offload: bool = False
    transfer_vram_ok: bool = True
    unified_memory: bool | None = None

    def resolve(self) -> None:
        if self.unified_memory is None:
            self.unified_memory = hardware.current_host().unified


class GuardrailConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path | None = None
    enable_text: bool = True
    enable_video: bool = True
    enable_siglip: bool = False
    qwen3guard_max_input_tokens: int | None = Field(8192, ge=512)
    qwen3guard_enforce_eager: bool | None = None
    # Face detector and SigLIP runtime; unset uses the variant default.
    video_backend: Annotated[Literal["onnx", "tensorrt"] | None, normalized(str.lower)] = None
    trt_engine_cache: Path | None = None

    def resolve(self, default_path: Path, model_variant: str) -> None:
        if not self.enable_video:
            self.video_backend = self.trt_engine_cache = None
        else:
            # ONNX Runtime as on the pre-existing variants; TensorRT for multiview.
            if self.video_backend is None:
                self.video_backend = "tensorrt" if model_variant == "multiview" else "onnx"
            if self.video_backend != "tensorrt":
                self.trt_engine_cache = None
            elif self.trt_engine_cache is None:
                cache_home = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser()
                self.trt_engine_cache = cache_home / "cosmos3" / "tensorrt-engines"
        if not self.enable_text:
            self.qwen3guard_max_input_tokens = None
            self.qwen3guard_enforce_eager = None
        elif self.qwen3guard_max_input_tokens is None:
            self.qwen3guard_max_input_tokens = 8192
        if not self.enable_video:
            self.enable_siglip = False
        self.path = (
            (self.path or default_path) if self.enable_text or self.enable_video else None
        )


class GeneratorAccelerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enable_torch_compile: bool = True
    enable_vae_parallelism: bool | None = None
    vae_fast_path: Annotated[
        Literal["off", "lossless", "channels_last"], normalized(str.lower)
    ] = "channels_last"
    vae_spatial_temporal_chunk_size: int | None = Field(None, ge=1)
    cache_backend: Annotated[
        Literal["sea_cache", "cache_dit", "none"] | None, normalized(str.lower)
    ] = None
    cache_config: dict[str, Any] | None = None
    max_sequence_length: int = Field(5120, ge=2)
    attention_backend: str | None = None
    # Multiview-only engine knobs; other variants ignore them. Unset keeps the engine default.
    multiview_fa3_num_splits: int | None = Field(None, ge=0)
    multiview_fused_indexed_merge: bool = True
    multiview_maskless_kernel: Literal["sage", "fa"] | None = None
    vae_tiling: bool = False
    enable_sparse_attention: bool = True
    # A JSON attention strategy for the engine; overrides the built-in sparse recipes.
    attention_config_path: Path | None = None
    diffusion_attention_config: dict[str, Any] | None = None
    # Requests with fewer generation tokens run the strategy's dense layout; 0 turns
    # this off. Unset uses SPARSE_ATTENTION_MIN_TOKENS for the bundled recipes.
    sparse_attention_min_tokens: int | None = Field(None, ge=0)
    # Transfer requests run the dense layout for every step unless this is set.
    transfer_sparse_attention: bool = False
    transfer_attention_layout: str | None = None
    linear_backend: Annotated[
        Literal["auto", "cutlass", "flashinfer_cutlass", "flashinfer_cutedsl", "torch"]
        | None,
        normalized(str.lower),
    ] = None

    def resolve(
        self,
        core: GeneratorCore,
        parallelism: ParallelismConfig,
        memory: GeneratorMemoryConfig,
        custom_model: bool,
    ) -> None:
        host = hardware.current_host()
        multiview = core.model_variant == "multiview"
        requested_attention = self.attention_backend
        # SageAttention 2.2 has no explicit-mask support, so Ulysses (padding
        # masks) keeps Omni's automatic backend.
        if (
            self.attention_backend is None
            and (8, 0) <= host.capability <= (9, 0)
            and parallelism.ulysses_size == 1
        ):
            self.attention_backend = "SAGE_ATTN"
        # Multiview keeps the automatic choice its profiles were measured with.
        if self.attention_backend is None and not multiview and (10, 0) <= host.capability < (13, 0):
            # SM12x uses cuDNN; other Blackwell devices use FA4.
            self.attention_backend = "CUDNN_ATTN" if host.capability >= (12, 0) else "FLASH_ATTN"
        if multiview:
            # Maskless passes follow the attention backend rule; they take no
            # masks, so SageAttention also applies under Ulysses.
            if requested_attention is None or requested_attention.lower() == "auto":
                use_sage = host.capability < (10, 0)
            else:
                use_sage = requested_attention.upper() == "SAGE_ATTN"
            self.multiview_maskless_kernel = "sage" if use_sage else "fa"
            # Multiview layer offload is one setting: it also enables VAE tiling.
            self.vae_tiling = memory.offload_mode == "layer"
            # Multiview codecs do not support spatial VAE parallelism.
            self.enable_vae_parallelism = False
        if self.linear_backend is None and core.precision != "bf16":
            self.linear_backend = (
                cublas_fp8_linear_backend(core.precision, host.sm_version) or "cutlass"
            )
        if self.enable_vae_parallelism is None:
            self.enable_vae_parallelism = parallelism.world_size > 1
        if parallelism.world_size == 1:
            self.enable_vae_parallelism = False
        if not self.enable_vae_parallelism:
            self.vae_spatial_temporal_chunk_size = None
        if self.cache_backend is None:
            self.cache_backend = (
                "none" if core.model_variant == "edge-droid" else "sea_cache"
            )
        # Multiview is validated with SeaCache only; Cache-DiT is untested there.
        if multiview and self.cache_backend == "cache_dit":
            raise ValueError("Cosmos3 multiview supports cache_backend sea_cache or none, not cache_dit.")
        if multiview and parallelism.tp_size not in (1, 2):
            raise ValueError("Cosmos3 multiview profiles require tp_size 1 or 2.")
        if self.cache_backend == "none":
            if self.cache_config:
                raise ValueError(
                    "COSMOS3_ACCELERATION__CACHE_CONFIG cannot be set when "
                    "COSMOS3_ACCELERATION__CACHE_BACKEND=none"
                )
            self.cache_config = None
        if self.cache_backend == "sea_cache":
            self.cache_config = {**_SEA_CACHE_DEFAULTS, **(self.cache_config or {})}
            # Multiview residuals reach GiBs: chunk them by default; a user value wins.
            if multiview:
                self.cache_config.setdefault("sea_history_chunk_rows", _MULTIVIEW_SEACACHE_CHUNK_ROWS)
        self._resolve_attention_config(core, parallelism, host.capability, custom_model)

    def _resolve_attention_config(
        self,
        core: GeneratorCore,
        parallelism: ParallelismConfig,
        capability: tuple[int, int],
        custom_model: bool,
    ) -> None:
        if self.attention_config_path is not None:
            if not self.enable_sparse_attention:
                raise ValueError("attention_config_path cannot be combined with enable_sparse_attention=false")
            try:
                config = json.loads(self.attention_config_path.expanduser().read_text())
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot read attention_config_path {self.attention_config_path}: {exc}") from exc
            if not isinstance(config, dict) or not config:
                raise ValueError("attention_config_path must contain a non-empty JSON object")
            self.diffusion_attention_config = config
        else:
            self.diffusion_attention_config = self._bundled_attention_config(
                core, parallelism, capability, custom_model
            )
        self._resolve_dense_requests()

    def _bundled_attention_config(
        self,
        core: GeneratorCore,
        parallelism: ParallelismConfig,
        capability: tuple[int, int],
        custom_model: bool,
    ) -> dict[str, Any] | None:
        # The 60% sparse recipes are measured on the shipped Nano checkpoints only.
        recipe = None
        if self.enable_sparse_attention and core.model_variant == "nano" and not custom_model:
            if (
                core.precision in ("nvfp4", "fp8")
                and capability in ((10, 0), (10, 3))
                and self.attention_backend == "FLASH_ATTN"
            ):
                recipe = "nano_sparse60_flash_attn.json"
            elif core.precision == "fp8" and capability == (9, 0):
                if self.attention_backend == "SAGE_ATTN" and parallelism.ulysses_size == 1:
                    recipe = "nano_sparse60_sage_attn.json"
                elif parallelism.ulysses_size > 1 and self.attention_backend in (None, "FLASH_ATTN"):
                    recipe = "nano_sparse60_flash_attn.json"
        return json.loads((resources.files(__package__) / "attention" / recipe).read_text()) if recipe else None

    def _resolve_dense_requests(self) -> None:
        """Keep transfer (quality) and small requests (block selection costs more
        than sparse attention saves) on the strategy's dense layout for every step."""
        strategy = self.diffusion_attention_config or {}
        min_tokens = self.sparse_attention_min_tokens
        self.transfer_attention_layout = None
        if DENSE_ATTENTION_LAYOUT in (strategy.get("layouts") or {}) and "schedule" in strategy:
            if not self.transfer_sparse_attention:
                self.transfer_attention_layout = DENSE_ATTENTION_LAYOUT
            if min_tokens is None and self.attention_config_path is None:
                min_tokens = SPARSE_ATTENTION_MIN_TOKENS
            if min_tokens == 0:
                strategy.pop("small_request", None)
            elif min_tokens is not None:
                strategy["small_request"] = {"below_tokens": min_tokens, "layout": DENSE_ATTENTION_LAYOUT}
        elif min_tokens:
            raise ValueError(
                f"sparse_attention_min_tokens needs a scheduled attention strategy with a {DENSE_ATTENTION_LAYOUT!r} layout"
            )


class PromptUpsamplingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    endpoint_url: str = ""
    model: str = ""
    api_key: SecretStr = SecretStr("")
    template_style: str | None = "external_api"
    timeout_s: int | None = Field(120, ge=1)
    max_tokens: int | None = Field(8192, ge=1)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    extra_body: dict[str, Any] = {}

    def resolve(self) -> None:
        if not self.enabled:
            self.endpoint_url = self.model = ""
            self.api_key = SecretStr("")
            self.template_style = None
            self.timeout_s = self.max_tokens = None
            self.temperature = self.top_p = self.top_k = None
            self.extra_body = {}
            return
        for name in ("template_style", "timeout_s", "max_tokens"):
            if getattr(self, name) is None:
                setattr(self, name, type(self).model_fields[name].default)
        self._enabled_requires_settings()

    @model_validator(mode="after")
    def _enabled_requires_settings(self) -> Self:
        if not self.enabled:
            return self
        if self.template_style not in _PROMPT_UPSAMPLING_STYLES:
            raise ValueError(
                f"COSMOS3_PROMPT_UPSAMPLING__TEMPLATE_STYLE: expected one of "
                f"{_PROMPT_UPSAMPLING_STYLES}, got {self.template_style!r}"
            )
        required = {
            "COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL": self.endpoint_url,
            "COSMOS3_PROMPT_UPSAMPLING__MODEL": self.model,
            "COSMOS3_PROMPT_UPSAMPLING__API_KEY": self.api_key.get_secret_value(),
        }
        if missing := [name for name, value in required.items() if not value]:
            raise ValueError(
                "COSMOS3_PROMPT_UPSAMPLING__ENABLED is set but required config is missing: "
                f"{missing}"
            )
        return self


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enable_warmup: bool = False
    enable_vram_monitoring: bool = False
    serving_name: str | None = None
    allow_url_input: bool = True
    video_save_quality: int = Field(7, ge=1, le=9)
    allow_unsafe_transfer: bool = False
    visible_devices: str | None = None

    @property
    def video_crf(self) -> int:
        return int(63 - (self.video_save_quality - 1) / 8 * 63)

    def resolve(self) -> None:
        if "visible_devices" not in self.model_fields_set:
            self.visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES") or None


class GeneratorConfig(Cosmos3Settings):
    model_type: Annotated[Literal["generator"], normalized(str.lower)] = "generator"
    core: GeneratorCore = GeneratorCore()
    model: ModelSourceConfig = ModelSourceConfig()
    server: GeneratorServerConfig = GeneratorServerConfig()
    parallelism: ParallelismConfig = ParallelismConfig()
    memory: GeneratorMemoryConfig = GeneratorMemoryConfig()
    guardrails: GuardrailConfig = GuardrailConfig()
    acceleration: GeneratorAccelerationConfig = GeneratorAccelerationConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    prompt_upsampling: PromptUpsamplingConfig = PromptUpsamplingConfig()

    @property
    def allowed_mode(self) -> str:
        return _VARIANT_CONTRACTS[self.core.model_variant][0]

    @property
    def default_steps(self) -> int | None:
        return _VARIANT_CONTRACTS[self.core.model_variant][1]

    @property
    def default_flow_shift(self) -> float | None:
        return _VARIANT_CONTRACTS[self.core.model_variant][2]

    @property
    def transfer_allowed(self) -> bool:
        return self.runtime.allow_unsafe_transfer or self.memory.transfer_vram_ok

    def resolve(self, *, validate_checkpoint: bool = False) -> Self:
        core, model = self.core, self.model
        model.resolve()
        self.memory.resolve()
        self.runtime.resolve()
        if validate_checkpoint or "model_path" in model.model_fields_set:
            self._match_checkpoint()
        self.parallelism.resolve(
            core.num_gpus, core.performance_profile, self.default_steps is not None
        )
        validate_core("generator", core)
        self._resolve_h200_latency_memory()
        self.guardrails.resolve(model.workspace / MODEL_WORKSPACE, core.model_variant)
        if not self.guardrails.enable_text:
            self.memory.text_guard_offload = False
        if not self.guardrails.enable_video:
            self.memory.video_guard_offload = False
        self.acceleration.resolve(
            core, self.parallelism, self.memory, custom_model="model_path" in model.model_fields_set
        )
        if self.resident_h200_transfer and self.acceleration.cache_backend == "sea_cache":
            self.acceleration.cache_config.setdefault("sea_history_chunk_rows", 16384)
        self._resolve_server()
        self.prompt_upsampling.resolve()
        return self

    @property
    def _h200_super_latency(self) -> bool:
        core = self.core
        return (
            core.model_variant in ("super", "super-i2v-4step")
            and core.precision == "bf16"
            and core.performance_profile == "latency"
            and "model_path" not in self.model.model_fields_set
            and hardware.current_host().devices[0].name == "NVIDIA H200"
        )

    @property
    def resident_h200_transfer(self) -> bool:
        return (
            self.core.num_gpus == 1 and self.core.model_variant == "super"
            and self.memory.offload_mode == "none" and self._h200_super_latency
        )

    def _resolve_h200_latency_memory(self) -> None:
        eight = self.parallelism.world_size == 8 and self._h200_super_latency
        if not (eight or self.resident_h200_transfer):
            return
        if "text_guard_offload" not in self.memory.model_fields_set:
            self.memory.text_guard_offload = True
        if eight and self.acceleration.vae_spatial_temporal_chunk_size is None:
            self.acceleration.vae_spatial_temporal_chunk_size = 1

    def _resolve_server(self) -> None:
        multiview = self.core.model_variant == "multiview"
        server = self.server
        if server.request_timeout_s is None:
            if multiview:
                server.request_timeout_s = _MULTIVIEW_REQUEST_TIMEOUT_S
            elif self.core.num_gpus == 1 and self.core.model_variant == "super" and self._h200_super_latency:
                # Dual-control Transfer runs two full diffusion windows on this profile.
                server.request_timeout_s = 2 * 60 * 60
            else:
                server.request_timeout_s = 1800.0
        if server.keep_alive_timeout_s is None and multiview:
            server.keep_alive_timeout_s = _MULTIVIEW_KEEP_ALIVE_TIMEOUT_S

    @property
    def multiview_engine_env(self) -> dict[str, str]:
        """Engine memory defaults for multiview; a value already in the environment wins.

        Part of the multiview layer-offload setting, at every TP size: these bound
        attention, SeaCache and VAE memory. Resident profiles omit them for speed;
        their VRAM floors keep them off smaller GPUs.
        """
        if self.core.model_variant != "multiview" or self.memory.offload_mode != "layer":
            return {}
        return dict(MULTIVIEW_LAYER_ENGINE_ENV)

    def _match_checkpoint(self) -> None:
        core, path = self.core, self.model.model_path
        config = json.loads((path / "transformer" / "config.json").read_text())
        shape = (config.get("hidden_size"), config.get("num_hidden_layers"))
        found_variant = MODEL_VARIANT_BY_SHAPE.get(shape)
        if found_variant is None:
            raise ValueError(
                f"Checkpoint transformer config has unrecognised shape {shape}"
            )
        found_multiview = config.get("backbone_type") == "cosmos3_multiview"
        quantization = config.get("quantization_config") or {}
        quant_algo = quantization.get("quant_algo")
        if quant_algo is None:
            found_precision = "bf16"
        else:
            algorithms = {quant_algo}
            if quant_algo == "MIXED_PRECISION":
                algorithms = {
                    layer.get("quant_algo")
                    for layer in quantization.get("quantized_layers", {}).values()
                }
            precisions = {PRECISION_BY_QUANTIZATION.get(algo) for algo in algorithms}
            if not precisions or None in precisions:
                raise ValueError(
                    f"Checkpoint quantization {quant_algo!r} is not recognised"
                )
            found_precision = max(precisions, key=PRECISION_MIN_CC.__getitem__)
        checks = (
            (
                "model_variant",
                MODEL_VARIANT_FAMILIES.get(core.model_variant, core.model_variant.split("-", 1)[0]),
                found_variant,
            ),
            ("precision", core.precision, found_precision),
            ("multiview", core.model_variant == "multiview", found_multiview),
        )
        if mismatched := [
            f"{name}={value} (checkpoint: {found})"
            for name, value, found in checks
            if value != found
        ]:
            raise ValueError(
                f"core does not match checkpoint {path}: {', '.join(mismatched)}"
            )
