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

"""Pretrained construction of the UniAE text decoder (RF-021 U2 runtime owner).

Holds the public ``TextDecoderWrapper``: its source constructor (HF snapshot/cache resolution,
``AutoModelForCausalLM`` loading, Nemotron rotary repair, native RMSNorm installation) and the lazy
``_ensure_caption_tokenizer``. Every other method forwards to its canonical owner with the same
receiver, so the module state, ``text_decoder.*`` keys and call order are unchanged.
"""

import math
import os
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
from loguru import logger as logging

from cosmos_framework.data.tokenizer.visual.text_prompt import (
    VQA_REASONING_SUFFIX,
    VQA_THINKING_MODE_OFF,
    _build_vqa_user_turn_with_visual_blocks,
)
from cosmos_framework.generation.autoregressive.tokenizer_text import (
    _generate_from_prefix_embeddings,
    _sample_next_token,
)
from cosmos_framework.inference.pipelines.tokenizer.text import (
    _decode_generation_result,
    generate_answer,
    generate_caption,
)
from cosmos_framework.model.attention.natten import NATTEN_SUPPORTED, get_natten_version

# Source text_decoder.py names that original callers import together with TextDecoderWrapper.
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    NEMOTRON_2B_IMAGE_PAD_TOKEN_ID as NEMOTRON_2B_IMAGE_PAD_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    NEMOTRON_2B_SPEC,
    PACKED_ATTENTION_BACKEND_NATTEN,
    PACKED_ATTENTION_BACKEND_SDPA,
    PACKED_ATTENTION_BACKENDS,
    TEXT_DECODER_CHECKPOINT_SCOPE_FULL_LAYER,
    TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY,
    TEXT_DECODER_CHECKPOINT_SCOPES,
    TEXT_DECODER_POSITION_EMBEDDING_MODES,
    TEXT_DECODER_POSITION_EMBEDDING_MROPE,
    TEXT_DECODER_POSITION_EMBEDDING_ROPE,
    ImagePositionEmbeddings,
    SpatialPatchMerger,
    TextDecoderFamilySpec,
    _add_image_position_embeddings,
    _embed_input_ids,
    _forward_from_embeddings,
    _forward_nemotron_mrope_from_embeddings,
    _forward_nemotron_native_rms_norm,
    _forward_nemotron_natten_from_embeddings,
    _forward_packed,
    _forward_standard,
    _get_eos_token_ids,
    _get_visual_placeholder_mask,
    _lm_head,
    get_text_decoder_family_spec,
    text_decoder_forward,
    text_decoder_output_projection,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    NEMOTRON_2B_VIDEO_PAD_TOKEN_ID as NEMOTRON_2B_VIDEO_PAD_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    QWEN3_IM_END_TOKEN_ID as QWEN3_IM_END_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    QWEN3_IM_START_TOKEN_ID as QWEN3_IM_START_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    QWEN3_THINK_END_TOKEN_ID as QWEN3_THINK_END_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    QWEN3_THINK_START_TOKEN_ID as QWEN3_THINK_START_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    QWEN3_VISION_END_TOKEN_ID as QWEN3_VISION_END_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    QWEN3_VISION_PAD_TOKEN_ID as QWEN3_VISION_PAD_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    QWEN3_VISION_START_TOKEN_ID as QWEN3_VISION_START_TOKEN_ID,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    _forward_nemotron_mlp_sublayer as _forward_nemotron_mlp_sublayer,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    _forward_nemotron_natten_attention_sublayer as _forward_nemotron_natten_attention_sublayer,
)
from cosmos_framework.model.tokenizer.visual.uniae.models.text_decoder import (
    _forward_nemotron_natten_decoder_layer as _forward_nemotron_natten_decoder_layer,
)
from cosmos_framework.parallelism.strategies.activation_checkpointing import (
    apply_text_decoder_gradient_checkpointing,
)
from cosmos_framework.runtime.io.tokenizer_hf import (
    load_auto_tokenizer_from_cache,
    prepare_nemotron_tokenizer_snapshot,
    resolve_hf_snapshot_path,
)

TEXT_DECODER_ATTN_IMPLEMENTATION_ENV = "TOKENIZER_TEXT_DECODER_ATTN_IMPLEMENTATION"


def _validate_optional_positive_int(value: int | None, *, name: str) -> None:
    """Validate an optional positive integer before loading heavyweight dependencies."""
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{name} must be a positive integer or None, got {value!r}.")


def _resolve_attn_implementation(attn_implementation: str) -> str:
    """Resolve the attention backend, allowing an env override for eval flows."""
    env_override = os.environ.get(TEXT_DECODER_ATTN_IMPLEMENTATION_ENV)
    if env_override:
        return env_override
    return attn_implementation


def _is_flash_attention_error(exc: Exception) -> bool:
    """Return whether one model-load failure is caused by FlashAttention selection."""
    error_text = str(exc).lower()
    return "flash attention" in error_text or "flash_attention" in error_text


def _repair_nemotron_rotary_buffers(module: nn.Module) -> int:
    """Reset Nemotron RoPE inv_freq buffers after low-memory HF loading.

    Nemotron's remote-code rotary module registers ``inv_freq`` as a
    non-persistent buffer. With ``low_cpu_mem_usage=True`` those buffers are not
    restored from the checkpoint and can contain uninitialized values.
    """
    repaired_count = 0
    for child_module in module.modules():
        if (
            not hasattr(child_module, "inv_freq")
            or not hasattr(child_module, "dim")
            or not hasattr(child_module, "base")
        ):
            continue
        old_inv_freq = child_module.inv_freq
        if isinstance(old_inv_freq, torch.Tensor) and old_inv_freq.device.type != "meta":
            device = old_inv_freq.device
        else:
            device = torch.device("cpu")
        dim = int(child_module.dim)
        base = float(child_module.base)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))  # [D/2]
        child_module.register_buffer("inv_freq", inv_freq, persistent=False)
        repaired_count += 1
    return repaired_count


def _install_nemotron_native_rms_norm(text_decoder: nn.Module) -> int:
    """Validate the pinned remote RMSNorm contract and replace only instance forwards."""
    config = getattr(text_decoder, "config", None)
    model_type = getattr(config, "model_type", None)
    architectures = tuple(getattr(config, "architectures", ()) or ())
    hidden_size = getattr(config, "hidden_size", None)
    config_epsilon = getattr(config, "rms_norm_eps", None)
    if model_type != "cosmos_nemotron" or architectures != ("CosmosNemotronForCausalLM",):
        raise ValueError(
            "natten_native_rms_norm requires the pinned CosmosNemotronForCausalLM architecture, "
            f"got model_type={model_type!r}, architectures={architectures!r}."
        )
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError(f"Nemotron hidden_size must be a positive integer, got {hidden_size!r}.")
    if (
        isinstance(config_epsilon, bool)
        or not isinstance(config_epsilon, (float, int))
        or not math.isfinite(float(config_epsilon))
        or float(config_epsilon) <= 0.0
    ):
        raise ValueError(f"Nemotron rms_norm_eps must be finite and positive, got {config_epsilon!r}.")

    model = getattr(text_decoder, "model", None)
    decoder_layers = getattr(model, "layers", None)
    final_norm = getattr(model, "norm", None)
    if not isinstance(decoder_layers, nn.ModuleList) or len(decoder_layers) == 0:
        raise ValueError("natten_native_rms_norm requires a non-empty Nemotron decoder ModuleList.")
    if not isinstance(final_norm, nn.Module):
        raise ValueError("natten_native_rms_norm requires a final Nemotron RMSNorm module.")

    norm_modules: list[nn.Module] = []
    for layer_index, decoder_layer in enumerate(decoder_layers):
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            norm_module = getattr(decoder_layer, norm_name, None)
            if not isinstance(norm_module, nn.Module):
                raise ValueError(f"Nemotron decoder layer {layer_index} has no nn.Module {norm_name}.")
            norm_modules.append(norm_module)
    norm_modules.append(final_norm)

    expected_norm_type = type(norm_modules[0])
    expected_forward = expected_norm_type.forward
    if expected_norm_type.__name__ != "CosmosNemotronRMSNorm":
        raise ValueError(
            f"natten_native_rms_norm requires CosmosNemotronRMSNorm modules, got {expected_norm_type.__name__}."
        )

    incompatible_norms: list[str] = []
    for norm_index, norm_module in enumerate(norm_modules):
        direct_parameter_names = {name for name, _ in norm_module.named_parameters(recurse=False)}
        norm_weight = getattr(norm_module, "weight", None)
        norm_epsilon = getattr(norm_module, "variance_epsilon", None)
        has_expected_epsilon = (
            not isinstance(norm_epsilon, bool)
            and isinstance(norm_epsilon, (float, int))
            and math.isfinite(float(norm_epsilon))
            and float(norm_epsilon) == float(config_epsilon)
        )
        is_compatible = (
            type(norm_module) is expected_norm_type
            and type(norm_module).forward is expected_forward
            and "forward" not in norm_module.__dict__
            and direct_parameter_names == {"weight"}
            and not list(norm_module.named_buffers(recurse=False))
            and not list(norm_module.named_children())
            and isinstance(norm_weight, nn.Parameter)
            and tuple(norm_weight.shape) == (hidden_size,)
            and norm_weight.device.type != "meta"
            and norm_weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and has_expected_epsilon
        )
        if not is_compatible:
            incompatible_norms.append(str(norm_index))
    if incompatible_norms:
        raise ValueError(
            "natten_native_rms_norm requires homogeneous, state-free CosmosNemotronRMSNorm modules with "
            f"one [{hidden_size}] weight and eps={float(config_epsilon)}; incompatible norm indices: "
            f"{incompatible_norms}."
        )

    reference_norm = norm_modules[0]
    reference_weight = reference_norm.weight  # type: ignore[attr-defined]
    probe = torch.linspace(
        -0.5,
        0.5,
        hidden_size,
        device=reference_weight.device,
        dtype=reference_weight.dtype,
    ).reshape(1, 1, hidden_size)  # [1,1,D]
    with torch.inference_mode():
        reference_output = reference_norm(probe)  # [1,1,D]
        probe_float = probe.float()  # [1,1,D]
        probe_variance = probe_float.pow(2).mean(dim=-1, keepdim=True)  # [1,1,1]
        normalized_probe = probe_float * torch.rsqrt(probe_variance + float(config_epsilon))  # [1,1,D]
        expected_output = reference_weight * normalized_probe.to(dtype=probe.dtype)  # [1,1,D]
    if not torch.equal(reference_output, expected_output):
        raise ValueError(
            "CosmosNemotronRMSNorm forward no longer matches the validated FP32-normalize, cast-before-weight contract."
        )

    state_dict_keys_before = tuple(text_decoder.state_dict())
    parameter_ids_before = {name: id(parameter) for name, parameter in text_decoder.named_parameters()}
    for norm_module in norm_modules:
        # A top-level partial keeps the override instance-local while remaining
        # round-trippable through deepcopy, pickle, and full-object torch.save.
        norm_module.forward = partial(_forward_nemotron_native_rms_norm, norm_module)
    if (
        tuple(text_decoder.state_dict()) != state_dict_keys_before
        or {name: id(parameter) for name, parameter in text_decoder.named_parameters()} != parameter_ids_before
    ):
        raise RuntimeError("Installing native Nemotron RMSNorm unexpectedly changed model state.")
    return len(norm_modules)


class TextDecoderWrapper(nn.Module):
    """Family-aware causal LM wrapper with vision token injection for image captioning.

    The wrapper keeps the Qwen3 path intact while adding a Nemotron-specific
    adapter for models that do not expose ``inputs_embeds`` on the standard
    decoder forward/generation API.
    """

    def __init__(
        self,
        model_name: str | None = None,
        image_hidden_size: int = 1152,
        spatial_pool_size: int = 2,
        gradient_checkpointing: bool = True,
        dtype: torch.dtype | None = None,
        attn_implementation: str = "flash_attention_2",
        family_spec: TextDecoderFamilySpec | None = None,
        packed_attention_backend: str = PACKED_ATTENTION_BACKEND_SDPA,
        natten_native_rms_norm: bool = False,
        gradient_checkpoint_scope: str = TEXT_DECODER_CHECKPOINT_SCOPE_FULL_LAYER,
        projector_intermediate_size: int | None = None,
        position_embedding_mode: str = TEXT_DECODER_POSITION_EMBEDDING_ROPE,
        use_image_position_embeddings: bool = True,
        use_distinct_media_tokens: bool = False,
        model_revision: str | None = None,
    ) -> None:
        super().__init__()

        _validate_optional_positive_int(
            projector_intermediate_size,
            name="projector_intermediate_size",
        )
        if dtype is None:
            dtype = torch.float32

        self.spec = family_spec or get_text_decoder_family_spec(model_name=model_name)
        if position_embedding_mode not in TEXT_DECODER_POSITION_EMBEDDING_MODES:
            raise ValueError(
                f"Unsupported position_embedding_mode={position_embedding_mode!r}; "
                f"expected one of {sorted(TEXT_DECODER_POSITION_EMBEDDING_MODES)}."
            )
        if (
            position_embedding_mode == TEXT_DECODER_POSITION_EMBEDDING_MROPE
            and self.spec.family != NEMOTRON_2B_SPEC.family
        ):
            raise ValueError("Multimodal RoPE currently supports only the Nemotron 2B text decoder.")
        if (
            position_embedding_mode == TEXT_DECODER_POSITION_EMBEDDING_MROPE
            and packed_attention_backend != PACKED_ATTENTION_BACKEND_NATTEN
        ):
            raise ValueError("Multimodal RoPE requires the NATTEN packed attention backend.")
        if packed_attention_backend not in PACKED_ATTENTION_BACKENDS:
            raise ValueError(
                f"Unsupported packed_attention_backend={packed_attention_backend!r}; "
                f"expected one of {sorted(PACKED_ATTENTION_BACKENDS)}."
            )
        if packed_attention_backend == PACKED_ATTENTION_BACKEND_NATTEN and self.spec.family != NEMOTRON_2B_SPEC.family:
            raise ValueError("NATTEN packed attention currently supports only the Nemotron 2B text decoder.")
        if natten_native_rms_norm and packed_attention_backend != PACKED_ATTENTION_BACKEND_NATTEN:
            raise ValueError("natten_native_rms_norm requires the NATTEN packed attention backend.")
        if gradient_checkpoint_scope not in TEXT_DECODER_CHECKPOINT_SCOPES:
            raise ValueError(
                f"Unsupported gradient_checkpoint_scope={gradient_checkpoint_scope!r}; "
                f"expected one of {sorted(TEXT_DECODER_CHECKPOINT_SCOPES)}."
            )
        if (
            gradient_checkpoint_scope == TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY
            and packed_attention_backend != PACKED_ATTENTION_BACKEND_NATTEN
        ):
            raise ValueError("MLP-only text checkpointing requires the NATTEN packed attention backend.")
        if gradient_checkpoint_scope == TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY and not gradient_checkpointing:
            raise ValueError("MLP-only text checkpointing requires gradient_checkpointing=True.")
        if (
            packed_attention_backend == PACKED_ATTENTION_BACKEND_NATTEN
            and torch.cuda.is_available()
            and not NATTEN_SUPPORTED
        ):
            raise RuntimeError("NATTEN packed attention was requested but NATTEN is unavailable or unsupported.")
        self.packed_attention_backend: str = packed_attention_backend
        self.natten_native_rms_norm: bool = natten_native_rms_norm
        self.gradient_checkpoint_scope: str = gradient_checkpoint_scope
        self.position_embedding_mode: str = position_embedding_mode
        self._model_name: str = model_name or self.spec.default_model_name
        self._model_revision: str | None = model_revision
        resolved_attn_implementation = _resolve_attn_implementation(attn_implementation)
        if packed_attention_backend == PACKED_ATTENTION_BACKEND_NATTEN:
            # Packed training bypasses the remote decoder attention. Keep all
            # non-packed calls on the explicit dependency-free fallback.
            resolved_attn_implementation = "eager"
            if NATTEN_SUPPORTED:
                logging.info(f"Using NATTEN {get_natten_version()} for packed text decoder attention")
        logging.info(f"Loading text decoder: {self._model_name}")
        logging.info(f"Using text decoder attention backend: {resolved_attn_implementation}")
        from transformers import AutoModelForCausalLM

        hf_cache_dir = os.environ.get("HF_HOME")
        local_files_only = hf_cache_dir is not None
        local_snapshot = resolve_hf_snapshot_path(
            self._model_name,
            hf_cache_dir,
            required_files=("config.json",),
            revision=self._model_revision,
        )
        model_source = local_snapshot or self._model_name
        model_cache_dir = None if local_snapshot is not None else hf_cache_dir
        model_local_files_only = True if local_snapshot is not None else local_files_only
        model_revision_kwargs = {} if local_snapshot is not None else {"revision": self._model_revision}

        try:
            self.text_decoder = AutoModelForCausalLM.from_pretrained(
                model_source,
                dtype=dtype,
                attn_implementation=resolved_attn_implementation,
                device_map=None,
                low_cpu_mem_usage=True,
                trust_remote_code=self.spec.trust_remote_code,
                cache_dir=model_cache_dir,
                local_files_only=model_local_files_only,
                **model_revision_kwargs,
            )
        except Exception as e:
            if _is_flash_attention_error(e):
                logging.warning("Flash attention unavailable, falling back to eager")
                self.text_decoder = AutoModelForCausalLM.from_pretrained(
                    model_source,
                    dtype=dtype,
                    attn_implementation="eager",
                    device_map=None,
                    low_cpu_mem_usage=True,
                    trust_remote_code=self.spec.trust_remote_code,
                    cache_dir=model_cache_dir,
                    local_files_only=model_local_files_only,
                    **model_revision_kwargs,
                )
            else:
                raise

        if self.spec.family == NEMOTRON_2B_SPEC.family:
            repaired_rotary_buffers = _repair_nemotron_rotary_buffers(self.text_decoder)
            if repaired_rotary_buffers == 0:
                logging.warning(
                    "No Nemotron rotary embedding buffers were reinitialized; "
                    "the remote-code rotary module may have changed its inv_freq/dim/base attributes."
                )
            else:
                logging.info(f"Reinitialized {repaired_rotary_buffers} Nemotron rotary embedding buffers")

        if self.natten_native_rms_norm:
            native_rms_norm_count = _install_nemotron_native_rms_norm(self.text_decoder)
            logging.info(f"Installed native RMSNorm forwards on {native_rms_norm_count} Nemotron modules")

        self.lm_config = self.text_decoder.config
        self.lm_config.pad_token_id = self.spec.pad_token_id
        if getattr(self.lm_config, "eos_token_id", None) is None:
            if len(self.spec.eos_token_ids) == 1:
                self.lm_config.eos_token_id = self.spec.eos_token_ids[0]
            else:
                self.lm_config.eos_token_id = list(self.spec.eos_token_ids)
        if use_distinct_media_tokens:
            if self.spec.distinct_image_pad_token_id is None or self.spec.distinct_video_pad_token_id is None:
                raise ValueError(f"Text decoder family {self.spec.family!r} has no distinct media token contract.")
            self.image_token_id = self.spec.distinct_image_pad_token_id
            self.video_token_id = self.spec.distinct_video_pad_token_id
        else:
            self.image_token_id = self.spec.vision_pad_token_id
            self.video_token_id = self.spec.vision_pad_token_id
        self.visual_token_ids: tuple[int, ...] = tuple(dict.fromkeys((self.image_token_id, self.video_token_id)))
        # Compatibility alias for callers that construct image-only test inputs.
        self.vision_token_id = self.image_token_id
        self.use_distinct_media_tokens: bool = use_distinct_media_tokens
        self.image_hidden_size = image_hidden_size
        self.spatial_pool_size = spatial_pool_size
        self._caption_tokenizer: Any | None = None
        hidden_size = self.lm_config.hidden_size

        # Spatial merging or simple projection
        self.spatial_merger: SpatialPatchMerger | None
        self.image_proj: nn.Sequential | None
        if spatial_pool_size > 1:
            self.spatial_merger = SpatialPatchMerger(
                input_hidden_size=image_hidden_size,
                out_hidden_size=hidden_size,
                spatial_merge_size=spatial_pool_size,
                intermediate_hidden_size=projector_intermediate_size,
            )
            self.image_proj = None
            logging.info(
                f"SpatialPatchMerger enabled: {self.spatial_merger.merged_hidden_size} -> "
                f"{self.spatial_merger.intermediate_hidden_size} -> {hidden_size}, "
                f"merge_size={spatial_pool_size} ({spatial_pool_size**2}x token reduction)"
            )
        else:
            self.spatial_merger = None
            resolved_projector_intermediate_size = (
                image_hidden_size * 2 if projector_intermediate_size is None else projector_intermediate_size
            )
            self.image_proj = nn.Sequential(
                nn.Linear(image_hidden_size, resolved_projector_intermediate_size),
                nn.GELU(),
                nn.Linear(resolved_projector_intermediate_size, hidden_size),
            )

        # Legacy Unified checkpoints learned an additional post-projector 2D
        # table. Edge-compatible mRoPE recipes omit it and rely on the vision
        # encoder positions plus the decoder's multimodal RoPE instead.
        self.image_pos_embed: ImagePositionEmbeddings | None
        if use_image_position_embeddings:
            self.image_pos_embed = ImagePositionEmbeddings(
                hidden_size=hidden_size,
                max_position=128,  # supports up to ~2048px / patch_size=16
                coord_dim=2,  # (H, W) only
            )
        else:
            self.image_pos_embed = None

        # Disable KV cache for training forwards. Generation paths opt back in.
        self.text_decoder.config.use_cache = False

        gradient_checkpointing_enabled = apply_text_decoder_gradient_checkpointing(self, gradient_checkpointing)

        if (
            self.gradient_checkpoint_scope == TEXT_DECODER_CHECKPOINT_SCOPE_MLP_ONLY
            and not self._manual_gradient_checkpointing_enabled
        ):
            raise RuntimeError("MLP-only text checkpointing requires the manual decoder-layer checkpoint path.")

        logging.info(
            f"TextDecoderWrapper ready: family={self.spec.family}, hidden_size={hidden_size}, "
            f"layers={len(self.text_decoder.model.layers)}, "
            f"gradient_checkpointing={gradient_checkpointing_enabled}, "
            f"packed_attention_backend={self.packed_attention_backend}, "
            f"natten_native_rms_norm={self.natten_native_rms_norm}, "
            f"gradient_checkpoint_scope={self.gradient_checkpoint_scope}, "
            f"position_embedding_mode={self.position_embedding_mode}, "
            f"visual_token_ids={self.visual_token_ids}, "
            f"image_position_embeddings={self.image_pos_embed is not None}, use_cache=False"
        )

    def _get_visual_placeholder_mask(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:  # input_ids: [B,S], returns: [B,S]
        """Return the union of configured image and video placeholder positions."""
        return _get_visual_placeholder_mask(self, input_ids=input_ids)

    def _add_image_position_embeddings(
        self,
        image_features: torch.Tensor,
        image_coords: torch.Tensor,
    ) -> torch.Tensor:  # image_features: [N,D], image_coords: [N,4|5], returns: [N,D]
        """Apply the optional legacy post-projector 2D position embedding."""
        return _add_image_position_embeddings(self, image_features=image_features, image_coords=image_coords)

    def _get_eos_token_ids(self) -> tuple[int, ...]:
        """Resolve all EOS token IDs used for generation and bookkeeping."""
        return _get_eos_token_ids(self)

    def _ensure_caption_tokenizer(self) -> Any:
        """Lazily load the tokenizer used for generation-time decoding."""
        if self._caption_tokenizer is None:
            hf_cache_dir = os.environ.get("HF_HOME")
            if self.spec.family == NEMOTRON_2B_SPEC.family:
                from transformers import AutoTokenizer

                patched_snapshot = prepare_nemotron_tokenizer_snapshot(
                    self._model_name,
                    hf_cache_dir,
                    use_distinct_media_tokens=self.use_distinct_media_tokens,
                    revision=self._model_revision,
                )
                if patched_snapshot is not None:
                    self._caption_tokenizer = AutoTokenizer.from_pretrained(
                        patched_snapshot,
                        local_files_only=True,
                        trust_remote_code=self.spec.trust_remote_code,
                    )
                else:
                    self._caption_tokenizer = load_auto_tokenizer_from_cache(
                        self._model_name,
                        hf_cache_dir,
                        revision=self._model_revision,
                        trust_remote_code=self.spec.trust_remote_code,
                    )
            else:
                self._caption_tokenizer = load_auto_tokenizer_from_cache(
                    self._model_name,
                    hf_cache_dir,
                    revision=self._model_revision,
                    trust_remote_code=self.spec.trust_remote_code,
                )
        return self._caption_tokenizer

    def _embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs using the model's input embedding module."""
        return _embed_input_ids(self, input_ids=input_ids)

    def _forward_nemotron_natten_from_embeddings(
        self,
        text_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        cumulative_seqlen: torch.Tensor,
        max_seqlen: int,
    ) -> SimpleNamespace:
        """Run packed Nemotron layers with NATTEN varlen self-attention."""
        return _forward_nemotron_natten_from_embeddings(
            self,
            text_embeds=text_embeds,
            position_ids=position_ids,
            cumulative_seqlen=cumulative_seqlen,
            max_seqlen=max_seqlen,
        )

    def _forward_nemotron_mrope_from_embeddings(
        self,
        text_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        past_key_values: Any | None,
        use_cache: bool,
    ) -> SimpleNamespace:
        """Run non-packed mRoPE for validation and cached generation.

        Args:
            text_embeds: Current-token embeddings with shape ``[B,T,D]``.
            attention_mask: Optional key mask with shape ``[B,Tkv]``.
            position_ids: Current-token multimodal positions with shape ``[3,B,T]``.
            past_key_values: Optional per-layer key/value caches.
            use_cache: Whether to return extended per-layer caches.

        Returns:
            Decoder hidden states with shape ``[B,T,D]`` and optional caches.
        """
        return _forward_nemotron_mrope_from_embeddings(
            self,
            text_embeds=text_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    def _forward_from_embeddings(
        self,
        text_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = False,
        past_key_values: Any | None = None,
        packed_cumulative_seqlen: torch.Tensor | None = None,
        packed_max_seqlen: int | None = None,
    ) -> SimpleNamespace:
        """Run the LM from caller-provided token embeddings."""
        return _forward_from_embeddings(
            self,
            text_embeds=text_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache_position=cache_position,
            use_cache=use_cache,
            past_key_values=past_key_values,
            packed_cumulative_seqlen=packed_cumulative_seqlen,
            packed_max_seqlen=packed_max_seqlen,
        )

    def _lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project decoder hidden states to token logits."""
        return _lm_head(self, hidden_states=hidden_states)

    @property
    def output_projection(self) -> nn.Module:
        """Return the LM head used by the chunked training loss."""
        return text_decoder_output_projection(self)

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        *,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        suppress_token_ids: tuple[int, ...],
    ) -> torch.Tensor:
        """Sample or greedily select the next token from one-step logits."""
        return _sample_next_token(
            self,
            logits=logits,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            suppress_token_ids=suppress_token_ids,
        )

    def _build_vqa_user_turn_with_visual_blocks(
        self,
        tokenizer: Any,
        question: str,
        image_token_counts_by_visual: list[int],
        image_token_block_counts_by_visual: list[list[int]] | None = None,
        image_token_block_prefixes_by_visual: list[list[str]] | None = None,
        visual_media_types: list[str] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Build one multimodal user turn and return image-pad offsets per visual."""
        return _build_vqa_user_turn_with_visual_blocks(
            self,
            tokenizer=tokenizer,
            question=question,
            image_token_counts_by_visual=image_token_counts_by_visual,
            image_token_block_counts_by_visual=image_token_block_counts_by_visual,
            image_token_block_prefixes_by_visual=image_token_block_prefixes_by_visual,
            visual_media_types=visual_media_types,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        image_feats_tensor: torch.Tensor,
        image_coords: torch.Tensor,
        image_patch_indices: torch.Tensor,
        image_layout: list[slice] | None = None,
        segment_ids: torch.Tensor | None = None,
        return_hidden_states: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Forward pass: inject image features into text and run causal LM.

        When segment_ids are provided, SDPA reshapes the packed sequence into a
        padded per-segment batch, while NATTEN retains the packed layout and uses
        cumulative sequence offsets. Both paths provide segment-isolated causal attention.
        Position IDs reset per segment for correct RoPE.

        Args:
            input_ids: [B, S] text token IDs (with <|image_pad|> as placeholders).
            image_feats_tensor: [N, encoder_dim] raw encoder output features.
            image_coords: [N, 4 or 5] spatial coordinates.
            image_patch_indices: [N_pooled] flat indices into [B*S] sequence where
                merged image features should be inserted. The host collator validates
                and removes padding sentinels before device transfer.
            image_layout: Optional batch layout slices for the image features.
            segment_ids: [B, S] segment IDs for packed sequences. Values >= 0 indicate
                valid segments, -1 indicates padding. When provided, enables
                segment-isolated attention and per-segment position IDs.
            return_hidden_states: Return decoder hidden states instead of projecting
                the complete sequence to vocabulary logits. This is used by the
                chunked training loss to bound LM-head memory.

        Returns:
            Dense [B, S, vocab_size] logits, or [B, S, hidden_size] hidden
            states when ``return_hidden_states=True``.
            num_pooled_tokens: Number of image tokens after spatial merging.
        """
        return text_decoder_forward(
            self,
            input_ids=input_ids,
            image_feats_tensor=image_feats_tensor,
            image_coords=image_coords,
            image_patch_indices=image_patch_indices,
            image_layout=image_layout,
            segment_ids=segment_ids,
            return_hidden_states=return_hidden_states,
        )

    def _forward_standard(
        self,
        text_embeds: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Standard forward pass without segment isolation.

        Args:
            text_embeds: Input embeddings with shape ``[B,S,D]``.
            input_ids: Optional token IDs with shape ``[B,S]``.
            return_hidden_states: Return hidden states instead of vocabulary logits.
            position_ids: Optional multimodal positions with shape ``[3,B,S]``.

        Returns:
            Hidden states or vocabulary logits with shape ``[B,S,D|Vocab]``.
        """
        return _forward_standard(
            self,
            text_embeds=text_embeds,
            input_ids=input_ids,
            return_hidden_states=return_hidden_states,
            position_ids=position_ids,
        )

    def _forward_packed(
        self,
        text_embeds: torch.Tensor,
        segment_ids: torch.Tensor,
        return_hidden_states: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Segment-isolated forward pass for packed sequences.

        SDPA reshapes packed [B, S] into padded per-segment batches. NATTEN keeps
        valid tokens contiguous and uses cumulative sequence offsets. Position IDs
        reset per segment for correct RoPE in both paths.

        Args:
            text_embeds: [B, S, d] embeddings with image features already injected.
            segment_ids: [B, S] segment IDs (>=0 for valid, -1 for padding).
            position_ids: Optional mRoPE IDs with shape [3, B, S].

        Returns:
            Dense [B, S, vocab_size] logits, or [B, S, hidden_size] hidden
            states when ``return_hidden_states=True``.
        """
        return _forward_packed(
            self,
            text_embeds=text_embeds,
            segment_ids=segment_ids,
            return_hidden_states=return_hidden_states,
            position_ids=position_ids,
        )

    def _decode_generation_result(
        self,
        generated_ids: torch.Tensor,
        input_len: int,
        tokenizer: Any,
        max_new_tokens: int,
        eos_token_ids: tuple[int, ...],
        skip_special_tokens: bool = True,
        decode_prefix_ids: list[int] | None = None,
    ) -> tuple[str, dict[str, bool | int]]:
        """Decode generated token IDs and expose basic generation metadata."""
        return _decode_generation_result(
            self,
            generated_ids=generated_ids,
            input_len=input_len,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids,
            skip_special_tokens=skip_special_tokens,
            decode_prefix_ids=decode_prefix_ids,
        )

    def _generate_from_prefix_embeddings(
        self,
        *,
        input_ids: torch.Tensor,
        text_embeds: torch.Tensor,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        eos_token_ids: tuple[int, ...],
        suppress_token_ids: tuple[int, ...] | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate from a caller-provided embedding prefix.

        Args:
            input_ids: Prefix token IDs with shape ``[B,S]``.
            text_embeds: Prefix embeddings with shape ``[B,S,D]``.
            max_new_tokens: Maximum number of tokens to generate.
            do_sample: Whether to sample instead of selecting greedily.
            temperature: Sampling temperature.
            eos_token_ids: Token IDs that terminate generation.
            suppress_token_ids: Optional token IDs excluded from sampling.
            position_ids: Optional multimodal prefix positions with shape ``[3,B,S]``.

        Returns:
            Prefix and generated token IDs with shape ``[B,S+T_generated]``.
        """
        return _generate_from_prefix_embeddings(
            self,
            input_ids=input_ids,
            text_embeds=text_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            eos_token_ids=eos_token_ids,
            suppress_token_ids=suppress_token_ids,
            position_ids=position_ids,
        )

    @torch.no_grad()
    def generate_caption(
        self,
        image_feats_tensor: torch.Tensor,
        image_coords: torch.Tensor,
        max_new_tokens: int = 256,
        do_sample: bool = True,
        temperature: float = 0.7,
        return_metadata: bool = False,
    ) -> str | tuple[str, dict[str, bool | int]]:
        """Generate a caption from a single image's encoder features.

        Args:
            image_feats_tensor: [N, encoder_dim] features for ONE image.
            image_coords: [N, 4 or 5] coordinates.
            max_new_tokens: Maximum tokens to generate.
            do_sample: Whether to sample (False = greedy for deterministic vis).
            temperature: Sampling temperature if do_sample=True.
            return_metadata: Whether to also return generation metadata.

        Returns:
            Generated caption string, or ``(caption, metadata)`` when requested.
        """
        return generate_caption(
            self,
            image_feats_tensor=image_feats_tensor,
            image_coords=image_coords,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            return_metadata=return_metadata,
        )

    @torch.no_grad()
    def generate_answer(
        self,
        image_feats_tensor: torch.Tensor,
        image_coords: torch.Tensor,
        question: str,
        max_new_tokens: int = 512,
        do_sample: bool = True,
        temperature: float = 0.7,
        image_token_counts_by_visual: list[int] | None = None,
        image_token_block_counts_by_visual: list[list[int]] | None = None,
        image_token_block_prefixes_by_visual: list[list[str]] | None = None,
        visual_media_types: list[str] | None = None,
        thinking_mode: str = VQA_THINKING_MODE_OFF,
        reasoning_suffix: str = VQA_REASONING_SUFFIX,
        system_prompt: str = "You are a helpful assistant.",
        decode_skip_special_tokens: bool | None = None,
        return_metadata: bool = False,
        max_context_tokens: int | None = None,
    ) -> str | tuple[str, dict[str, bool | int]]:
        """Generate an answer to a question about an image.

        Qwen3 uses its native chat template. Nemotron uses its own native
        chat template with ``<|im_start|>``, ``<|im_end|>``, and an empty
        ``<think></think>`` no-thinking prefix.

        Args:
            image_feats_tensor: [N, encoder_dim] features for ONE image.
            image_coords: [N, 4 or 5] coordinates.
            question: Question text about the image.
            max_new_tokens: Maximum tokens to generate.
            do_sample: Whether to sample.
            temperature: Sampling temperature if do_sample=True.
            image_token_counts_by_visual: Merged visual-token counts for each visual block.
            image_token_block_counts_by_visual: Optional per-visual subdivision into
                ordered frame token blocks.
            image_token_block_prefixes_by_visual: Optional text emitted immediately
                before each corresponding visual token block.
            visual_media_types: Optional ordered ``image``/``video`` labels used
                for Dense-VL multi-visual identifiers.
            thinking_mode: ``off`` forces direct-answer mode, ``on`` requests a
                visible thinking block, and ``raw`` leaves the assistant turn unconstrained.
            reasoning_suffix: User-turn suffix appended in Qwen ``on`` mode. Nemotron
                follows Dense VL generation and uses only the assistant think prefix.
            system_prompt: System prompt included before the VQA user turn.
            decode_skip_special_tokens: Whether tokenizer special tokens are hidden
                in the returned answer text. When unset, ``off`` keeps the
                legacy skip-special decode and ``on``/``raw`` preserve tags for
                answer postprocessing.
            return_metadata: Whether to also return generation metadata.
            max_context_tokens: Optional hard limit for prompt plus requested generation.

        Returns:
            Generated answer string, or ``(answer, metadata)`` when requested.
        """
        return generate_answer(
            self,
            image_feats_tensor=image_feats_tensor,
            image_coords=image_coords,
            question=question,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            image_token_counts_by_visual=image_token_counts_by_visual,
            image_token_block_counts_by_visual=image_token_block_counts_by_visual,
            image_token_block_prefixes_by_visual=image_token_block_prefixes_by_visual,
            visual_media_types=visual_media_types,
            thinking_mode=thinking_mode,
            reasoning_suffix=reasoning_suffix,
            system_prompt=system_prompt,
            decode_skip_special_tokens=decode_skip_special_tokens,
            return_metadata=return_metadata,
            max_context_tokens=max_context_tokens,
        )
