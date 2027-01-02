# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Backend-neutral placeholder validation and raw-HF forward integration for audio tokens."""

import copy
import inspect
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from numbers import Integral
from types import MethodType
from typing import TYPE_CHECKING, Any, TypeVar

import attrs
import torch
import torch.nn as nn
from accelerate import init_on_device

from cosmos_framework.checkpoint.formats.huggingface import load_vlm_model

# isort: split
# Two direct imports, as legacy binds them separately (vlm_model.py load_vlm_model; HFModel.load_weights): the RF-027
# HF construction gate requires load_weights' canonical direct import statement.
from omegaconf import DictConfig, OmegaConf, open_dict, read_write
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from cosmos_framework.checkpoint.formats.huggingface import load_weights
from cosmos_framework.checkpoint.loading import _get_overlay_config
from cosmos_framework.checkpoint.reasoner_model_path import resolve_hf_model_path
from cosmos_framework.configs.base.defaults.parallelism import PRECISION_TO_TORCH_DTYPE
from cosmos_framework.configs.core.ownership import copy_owned_config
from cosmos_framework.contracts.offline_kd import OfflineKDConfig, offline_kd_config
from cosmos_framework.data.sequence_packing.reasoner.true_packing import (
    TRUE_PACKING_MODEL_TYPES,
)
from cosmos_framework.model.common.load_balancing_stats import LBLMetadata
from cosmos_framework.model.common.moe import collect_hf_moe_lbl_metadata, set_hf_moe_token_mask
from cosmos_framework.model.reasoner.audio.adapters import (
    _AUDIO_FORWARD_ARGUMENTS,
    _TIED_OUTPUT_PATCH_MARKER,
    _make_detached_weight_forward,
    _make_reasoner_audio_forward,
)

from cosmos_framework.model.reasoner.hf_model import HFModel
from cosmos_framework.model.reasoner.offline_kd import configure_offline_kd
from cosmos_framework.model.reasoner.parallelize import parallelize
from cosmos_framework.model.reasoner.qwen3_vl.rope import configure_qwen3_vl_fp32_rope
from cosmos_framework.model.reasoner.qwen35_caption.model import (
    configure_qwen35_caption_model,
    named_parameters_with_qwen35_decay,
)
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.manifests.reasoner_fused_ce import configure_fused_weighted_ce
from cosmos_framework.runtime.transforms.freeze import (
    _apply_freeze_config,
    configure_sound_und_encoder_trainability,
)
from cosmos_framework.trainer.pipelines.base import PipelineBase

# Annotation-only: the eager manifest must not import the pipeline config graph, which
# reaches the legacy-bridged configs/base/defaults/reasoner.py.
if TYPE_CHECKING:
    from cosmos_framework.compatibility.legacy.models.vlm_model import VLMModel
    from cosmos_framework.configs.base.defaults.reasoner import SoundUnderstandingConfig
    from cosmos_framework.configs.base.defaults.reasoner_policy import (
        VLMModelConfig,
    )
    from cosmos_framework.configs.core.config import CheckpointConfig
    from cosmos_framework.trainer.pipelines.reasoner.config import (
        ReasonerExecutorConfig,
        ReasonerPipelineConfig,
    )
    from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

_SUPPORTED_AUDIO_REASONER_TYPES = frozenset({"nemotron_siglip2", "qwen3_vl", "qwen3_vl_moe"})
_PATCH_MARKER = "_cosmos_reasoner_audio_forward_patch"
_FIXED_SUM_DEPRECATION = (
    "policy.qwen3_vl_moe_fixed_sum is deprecated and has no effect: the grouped-MM MoE experts now always "
    "sum each token's top-k outputs and input gradients in a fixed order in FP32. Numerics differ slightly "
    "from the removed fixed-sum path because routing scores and expert weighting are now FP32. "
    "Remove the setting to silence this warning."
)


def _normalize_loss_per_local_microbatch(policy: Any) -> bool:
    # Old CLI overrides must also be able to disable a recipe that defaults to True.
    legacy = getattr(policy, "production_microbatch_mean", None)
    return legacy if legacy is not None else getattr(policy, "normalize_loss_per_local_microbatch", False)


def _warn_deprecated_qwen3_vl_moe_fixed_sum(policy: Any) -> None:
    """Warn when a saved command or config.yaml still enables the removed fixed-sum option."""
    # getattr: config.yaml files saved without the field reach here as a DictConfig lacking the key.
    if getattr(policy, "qwen3_vl_moe_fixed_sum", False):
        log.warning(_FIXED_SUM_DEPRECATION)


def _patch_tied_output_embedding_forward(model: torch.nn.Module) -> None:
    """Prevent the tied output projection from updating the shared embedding table."""
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    output_embeddings = get_output_embeddings() if callable(get_output_embeddings) else None
    if output_embeddings is None:
        output_embeddings = getattr(model, "lm_head", None)
    if not isinstance(output_embeddings, torch.nn.Linear):
        raise ValueError(
            "Boundary-token-only training with tied embeddings requires a torch.nn.Linear output embedding module"
        )
    if getattr(output_embeddings, _TIED_OUTPUT_PATCH_MARKER, False):
        return

    detached_weight_forward = _make_detached_weight_forward()

    output_embeddings.forward = detached_weight_forward.__get__(output_embeddings, type(output_embeddings))
    setattr(output_embeddings, _TIED_OUTPUT_PATCH_MARKER, True)


def patch_reasoner_audio_forward(
    model: torch.nn.Module,
    *,
    audio_token_id: int,
    model_type: str,
    trainable_token_ids: tuple[int, ...] | None = None,
) -> None:
    """Add optional audio inputs at a raw HF reasoner's embedding boundary.

    The patch deliberately wraps the raw conditional-generation model rather
    than its text tower. This keeps the audio projector owned by (and executed
    inside) the same FSDP root as the native vision merger. With audio absent,
    the original forward receives the original arguments, with a zero-valued
    audio dependency during training when the audio encoder is trainable. With audio
    present, native multimodal positions are computed from the untouched token
    IDs before only audio placeholder embeddings are replaced; the original
    forward then performs its normal image/video encoding and masked scatter.
    When ``trainable_token_ids`` is set, gradient-enabled training requires
    audio inputs on every batch. For tied models, the output projection reads a
    detached view of the shared embedding weight so only selected input lookup
    positions can update that table.
    """
    if model_type not in _SUPPORTED_AUDIO_REASONER_TYPES:
        raise NotImplementedError(
            f"Reasoner audio forwarding does not support model_type={model_type!r}; "
            f"supported types are {sorted(_SUPPORTED_AUDIO_REASONER_TYPES)}"
        )
    if isinstance(audio_token_id, bool) or not isinstance(audio_token_id, Integral) or audio_token_id < 0:
        raise ValueError(f"audio_token_id must be a non-negative integer, got {audio_token_id!r}")
    normalized_trainable_token_ids = tuple(trainable_token_ids or ())
    if any(
        isinstance(token_id, bool) or not isinstance(token_id, Integral) or token_id < 0
        for token_id in normalized_trainable_token_ids
    ):
        raise ValueError(f"trainable_token_ids must contain non-negative integers, got {trainable_token_ids!r}")
    if len(set(normalized_trainable_token_ids)) != len(normalized_trainable_token_ids):
        raise ValueError(f"trainable_token_ids must be unique, got {trainable_token_ids!r}")
    if audio_token_id in normalized_trainable_token_ids:
        raise ValueError("The replaced audio placeholder embedding cannot be selected as a trainable boundary token")
    sound_und_model = getattr(model, "sound_und_model", None)
    if sound_und_model is None or not all(hasattr(sound_und_model, name) for name in ("encoder", "projector")):
        raise ValueError("The raw reasoner must own sound_und_model with encoder and projector submodules")
    if not callable(getattr(model, "get_input_embeddings", None)):
        raise ValueError("The raw reasoner must expose get_input_embeddings()")

    patch_identity = (model_type, int(audio_token_id), normalized_trainable_token_ids)
    existing_patch = getattr(model, _PATCH_MARKER, None)
    if existing_patch is not None:
        if existing_patch == patch_identity:
            return
        raise ValueError(
            "Reasoner audio forward is already patched with a different configuration: "
            f"existing={existing_patch}, requested={patch_identity}"
        )
    if normalized_trainable_token_ids and bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False)):
        _patch_tied_output_embedding_forward(model)

    original_forward = model.forward
    original_signature = inspect.signature(original_forward)

    patched_forward = _make_reasoner_audio_forward(
        original_forward, original_signature, model_type, audio_token_id, normalized_trainable_token_ids
    )

    # ``original_forward`` is already bound, so plain ``@wraps`` would make
    # ``inspect.signature(model.forward)`` drop its first real argument when
    # ``patched_forward`` is bound again. Publish an explicit unbound signature
    # and include the four newly supported keyword-only inputs.
    patched_parameters: list[inspect.Parameter] = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    inserted_audio_parameters = False
    for parameter in original_signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            patched_parameters.extend(
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
                for name in _AUDIO_FORWARD_ARGUMENTS
            )
            inserted_audio_parameters = True
        patched_parameters.append(parameter)
    if not inserted_audio_parameters:
        patched_parameters.extend(
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None) for name in _AUDIO_FORWARD_ARGUMENTS
        )
    setattr(
        patched_forward,
        "__signature__",
        original_signature.replace(parameters=patched_parameters),
    )
    model.forward = patched_forward.__get__(model, type(model))
    setattr(model, _PATCH_MARKER, patch_identity)


__all__ = ["patch_reasoner_audio_forward"]




def build_hf_model(
    model_name_or_path: str,
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "cosmos",
    trust_remote_code: bool = True,
    sound_und: bool = False,
    sound_und_config: "SoundUnderstandingConfig | None" = None,
    configured_model_name_or_path: str | None = None,
    qwen35_fp32_recurrent_a_log: bool = False,
    enable_fused_weighted_ce: bool = False,
    recompute_fused_weighted_ce: bool = False,
    weighted_ce_exponent: float = 0.5,
    qwen3_vl_vision_attention_max_padded_tokens: int = 0,
    qwen3_vl_decoder_attention_max_padded_tokens: int = 0,
    qwen3_vl_accumulate_head_grad_fp32: bool = True,
    fused_weighted_ce_backend: str = "chunked",
    fused_weighted_ce_chunk_size: int = 4096,
    normalize_loss_per_local_microbatch: bool = False,
    offline_kd: OfflineKDConfig | None = None,
    context_parallel_size: int = 1,
) -> HFModel:
    self = HFModel(model_name_or_path, configured_model_name_or_path, sound_und, sound_und_config)
    if not isinstance(sound_und, bool):
        raise TypeError(f"sound_und must be a bool, got {type(sound_und).__name__}")
    if sound_und and sound_und_config is None:
        raise ValueError("sound_und_config is required when sound_und=True")
    hf_config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    self.hf_config = hf_config
    # Audio with the native Signemo fused binding has not been validated.
    # Qwen uses the upstream audio wrapper around the shared CE forward.
    if sound_und and enable_fused_weighted_ce and hf_config.model_type == "nemotron_siglip2":
        raise ValueError("Native Signemo fused weighted CE does not support sound_und=True")
    from cosmos_framework.model.attention.attention_chunks import (
        validate_qwen3_vl_attention_chunk_budgets,
    )

    validate_qwen3_vl_attention_chunk_budgets(
        hf_config.model_type,
        attn_implementation,
        vision_max_padded_tokens=qwen3_vl_vision_attention_max_padded_tokens,
        decoder_max_padded_tokens=qwen3_vl_decoder_attention_max_padded_tokens,
    )
    use_varlen_vision = (
        hf_config.model_type in {"qwen3_vl", "qwen3_vl_moe"} and attn_implementation == "cosmos"
    )
    if qwen3_vl_decoder_attention_max_padded_tokens < 0:
        raise ValueError("Decoder attention padded-token budget must be nonnegative")
    if qwen3_vl_decoder_attention_max_padded_tokens and (
        hf_config.model_type not in {"qwen3_vl", "qwen3_vl_moe"} or attn_implementation != "cosmos"
    ):
        raise ValueError("Bounded decoder varlen attention requires Qwen3-VL with the cosmos backend")
    if qwen3_vl_vision_attention_max_padded_tokens < 0:
        raise ValueError("Vision attention padded-token budget must be nonnegative")
    if qwen3_vl_vision_attention_max_padded_tokens and not use_varlen_vision:
        raise ValueError("Bounded vision varlen attention requires Qwen3-VL with the cosmos backend")
    if qwen35_fp32_recurrent_a_log and hf_config.model_type != "qwen3_5":
        raise ValueError("Caption FP32 recurrent decay requires dense qwen3_5")
    model_config = hf_config
    if enable_fused_weighted_ce and hf_config.model_type not in {
        "qwen3_5",
        "qwen3_vl",
        "qwen3_vl_moe",
        "nemotron_siglip2",
    }:
        raise ValueError("This native model has no supported fused weighted CE implementation")
    if fused_weighted_ce_backend not in {"segmented", "chunked"}:
        raise ValueError(f"Unknown fused weighted CE backend: {fused_weighted_ce_backend}")
    if fused_weighted_ce_chunk_size < 1:
        raise ValueError("fused_weighted_ce_chunk_size must be positive")
    # CE-specific memory policy is dormant when fused CE is disabled.
    if (
        enable_fused_weighted_ce
        and recompute_fused_weighted_ce
        and hf_config.model_type not in {"qwen3_vl", "qwen3_vl_moe", "nemotron_siglip2"}
    ):
        raise ValueError("CE recomputation requires Qwen3-VL/Signemo with enable_fused_weighted_ce=True")

    # Register cosmos before from_config validates it. Gated so non-cosmos
    # paths don't import imaginaire.attention.
    if attn_implementation == "cosmos":
        # isort: off
        from transformers import AttentionInterface

        from cosmos_framework.model.attention.hf_attention_cosmos import hf_attention_cosmos
        # isort: on

        AttentionInterface.register("cosmos", hf_attention_cosmos)

    # AutoClass selection by model type:
    # - Standard VLM (Qwen3-VL, etc.): AutoModelForImageTextToText returns the full causal
    #   LM with .logits (Qwen3VLForConditionalGeneration, etc.).
    # - Custom VLM with auto_map (e.g. NemotronVL): AutoModelForImageTextToText is not
    #   registered; use AutoModel instead which maps to the full causal LM via auto_map.
    # - LLM (no vision_config): AutoModelForCausalLM → standard causal LM with .logits.
    is_vlm = getattr(hf_config, "vision_config", None) is not None
    auto_map = getattr(hf_config, "auto_map", None) or {}
    if is_vlm:
        if "AutoModelForImageTextToText" in auto_map or not auto_map:
            # Standard VLM or no auto_map (rely on registered transformers type)
            model_cls = AutoModelForImageTextToText
        else:
            # Custom VLM: use AutoModel which maps to the full causal-LM class via auto_map
            model_cls = AutoModel
    else:
        model_cls = AutoModelForCausalLM

    # Meta init: allocates no GPU memory. FSDP2's ``fully_shard`` does NOT
    # auto-materialize meta tensors; the caller (see ``vlm_model._init_vlm``)
    # must explicitly materialize via ``_apply(empty_like, ...)`` between
    # ``parallelize()`` and ``load_weights()``.
    with init_on_device("meta", include_buffers=False):
        self.model = model_cls.from_config(
            model_config,
            attn_implementation=attn_implementation,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
        )

    if sound_und:
        # isort: off
        from cosmos_framework.runtime.manifests.reasoner_audio import get_audio_encoder_backend
        from cosmos_framework.runtime.manifests.reasoner import patch_reasoner_audio_forward
        from cosmos_framework.data.reasoner.processors.audio_utils import (
            add_reasoner_audio_special_tokens,
        )
        # isort: on

        audio_backend = get_audio_encoder_backend(sound_und_config.audio_encoder_type)

        input_embeddings = self.model.get_input_embeddings()
        if input_embeddings is None or not hasattr(input_embeddings, "weight"):
            raise ValueError("Audio understanding requires a Reasoner input embedding table")
        embedding_rows, reasoner_hidden_size = input_embeddings.weight.shape
        if embedding_rows <= 0 or reasoner_hidden_size <= 0:
            raise ValueError(
                "Reasoner input embeddings must have positive vocabulary and hidden dimensions, got "
                f"{tuple(input_embeddings.weight.shape)}"
            )

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
        special_tokens = add_reasoner_audio_special_tokens(
            tokenizer,
            model_name_or_path=self.configured_model_name_or_path,
            audio_start_token=sound_und_config.audio_start_token,
            audio_pad_token=sound_und_config.audio_pad_token,
            audio_end_token=sound_und_config.audio_end_token,
        )
        invalid_ids = [token_id for token_id in special_tokens.token_ids if not 0 <= token_id < embedding_rows]
        if invalid_ids:
            raise ValueError(
                f"Audio token IDs {invalid_ids} fall outside the Reasoner embedding table with "
                f"{embedding_rows} rows; embedding resize is intentionally unsupported"
            )

        with init_on_device("meta", include_buffers=False):
            self.model.sound_und_model = audio_backend.build_model(
                sound_und_config.projection_hidden_size,
                reasoner_hidden_size,
            )
        configure_sound_und_encoder_trainability(
            self.model.sound_und_model, freeze_encoder=sound_und_config.freeze_encoder
        )
        if sound_und_config.freeze_projector:
            self.model.sound_und_model.projector.requires_grad_(False)
            self.model.sound_und_model.projector.eval()

        self.sound_und_token_id = special_tokens.token_ids[1]
    log.info(f"HFModel: {hf_config.model_type} ({'VLM' if is_vlm else 'LLM'}), dtype={dtype}")

    # Normalize floating-point *parameter* dtypes to ``dtype``. HF's
    # ``from_config`` installs ``torch.set_default_dtype(dtype)`` around the
    # init, but some HF submodules (and vendored remote-code classes) read
    # ``config.torch_dtype`` directly or build tensors with an explicit
    # ``dtype=`` kwarg, so their params can end up in the checkpoint's dtype
    # (typically bf16) while the rest of the model is in ``dtype``. FSDP2's
    # ``_init_mp_dtypes`` then asserts "uniform original parameter dtype …
    # {bf16, fp32}". Normalize on meta (no GPU memory) so all FSDP units see
    # a single original dtype. Buffers are left alone — ``inv_freq`` etc.
    # must stay fp32 (enforced by e.g. qwen3_vl.py's inv_freq assertion).
    n_cast = 0
    with torch.no_grad():
        for p in self.model.parameters(recurse=True):
            if p.is_floating_point() and p.dtype != dtype:
                p.data = p.data.to(dtype)
                n_cast += 1
    if n_cast:
        log.info(f"HFModel: normalized {n_cast} param(s) to {dtype} post-from_config")

    self._cosmos_validation_video_cache_keys = None
    self._cosmos_validation_video_cache_active = False
    self._cosmos_validation_video_feature_cache = None

    if hf_config.model_type == "qwen3_5":
        configure_qwen35_caption_model(
            self.model,
            fp32_recurrent_a_log=qwen35_fp32_recurrent_a_log,
            fused_weighted_ce=enable_fused_weighted_ce,
            weighted_ce_exponent=weighted_ce_exponent,
        )

    # Patch Qwen3-VL / Qwen3-VL-MoE forward for text-only batches (no pixel_values /
    # image_grid_thw). Required to avoid errors when a batch contains only text: every
    # FSDP rank must call visual() each step for all-gather sync; the patch runs a
    # lightweight dummy image and slices the output to [0:0] so it contributes no features.
    # Both backbones share the same patch (see patch_qwen3_vl_forward).
    # Must happen BEFORE parallelize() so FSDP captures the patched forward.
    if hf_config.model_type in ("qwen3_vl", "qwen3_vl_moe") and hasattr(self.model, "model"):
        from cosmos_framework.runtime.manifests.reasoner_patches import patch_qwen3_vl_forward

        patch_qwen3_vl_forward(self.model.model)
        log.info(f"HFModel: applied patch_qwen3_vl_forward ({hf_config.model_type}) for text-only batch support")
        if enable_fused_weighted_ce:
            # Preserve the validated native Qwen position phases.
            configure_qwen3_vl_fp32_rope(self.model.model.language_model.rotary_emb)
    if enable_fused_weighted_ce and hf_config.model_type in {
        "qwen3_vl",
        "qwen3_vl_moe",
        "nemotron_siglip2",
    }:
        configure_fused_weighted_ce(
            self.model,
            self.fused_weighted_ce_spec(),
            exponent=weighted_ce_exponent,
            recompute=recompute_fused_weighted_ce,
            accumulate_head_grad_fp32=(
                qwen3_vl_accumulate_head_grad_fp32 and hf_config.model_type in {"qwen3_vl", "qwen3_vl_moe"}
            ),
            backend=fused_weighted_ce_backend,
            chunk_size=fused_weighted_ce_chunk_size,
            local_microbatch_mean=normalize_loss_per_local_microbatch,
        )
    if offline_kd is not None:
        configure_offline_kd(
            self.model,
            self.fused_weighted_ce_spec(),
            offline_kd,
            local_microbatch_mean=normalize_loss_per_local_microbatch,
            chunk_size=fused_weighted_ce_chunk_size,
            backend=fused_weighted_ce_backend,
            exponent=weighted_ce_exponent,
        )

    # Wrap the final loss forward so audio fusion also precedes fused CE.
    if sound_und:
        patch_reasoner_audio_forward(
            self.model,
            audio_token_id=special_tokens.token_ids[1],
            model_type=hf_config.model_type,
            trainable_token_ids=(
                (special_tokens.token_ids[0], special_tokens.token_ids[2])
                if sound_und_config.train_boundary_token_embeddings_only
                else None
            ),
        )
    # Swap HF's per-expert Python loop for the fused grouped_mm expert kernel. HF's loop
    # is never the faster choice on the GPUs this trains on, and the patch keeps the
    # expert parameter names (storing them output-dimension first; load_vlm_model
    # transposes HF checkpoints), so there is nothing to trade off and no knob: the
    # FSDP layout is unchanged. Also must precede parallelize().
    if hf_config.model_type == "qwen3_vl_moe":
        from cosmos_framework.model.reasoner.hf_moe_lbl import prepare_hf_moe_lbl_decoders
        from cosmos_framework.runtime.manifests.reasoner_patches import (
            patch_qwen3_vl_moe_grouped_mm_experts,
        )

        n_moe_blocks = patch_qwen3_vl_moe_grouped_mm_experts(self.model)
        prepare_hf_moe_lbl_decoders(self.model)
        log.info(f"HFModel: applied grouped_mm experts to {n_moe_blocks} MoE block(s)")

    # Give the vision tower a single varlen attention call per block. HF only does that for
    # flash_attention_2 and otherwise splits the packed patches per image, which costs a
    # device-to-host sync (and a graph break) in every block; imaginaire.attention takes the
    # packed layout directly. Only the cosmos adapter reaches it, so the other
    # implementations keep HF's split path. Also must precede parallelize().
    if use_varlen_vision:
        from cosmos_framework.runtime.manifests.reasoner_patches import (
            patch_qwen3_vl_vision_varlen_attention,
        )

        n_vision_attns = patch_qwen3_vl_vision_varlen_attention(
            self.model,
            max_padded_tokens=qwen3_vl_vision_attention_max_padded_tokens,
        )
        log.info(f"HFModel: applied varlen attention to {n_vision_attns} vision attention module(s)")

    elif hf_config.model_type == "qwen3_vl" and hasattr(self.model, "model"):
        # Preserve the parent's batched fallback for sdpa/eager without
        # replacing the upstream cosmos varlen attention implementation.
        if os.environ.get("COSMOS_FRAMEWORK_BATCH_VISION_ATTENTION", "1") not in {"0", "false", "no"}:
            from cosmos_framework.runtime.manifests.reasoner_patches import (
                patch_qwen3_vl_vision_attention,
            )

            patch_qwen3_vl_vision_attention(self.model.model)

    if torch.are_deterministic_algorithms_enabled():
        from cosmos_framework.runtime.manifests.reasoner_patches import (
            patch_siglip2_pos_embed_antialias_off,
        )

        for m in self.model.modules():
            if type(m).__name__ == "Siglip2VisionTransformer":
                patch_siglip2_pos_embed_antialias_off(m)

    # Wrap the final visual entrypoint, including the upstream varlen wrapper.
    self._configure_validation_video_feature_cache()

    self.load_weights = MethodType(load_weights, self)
    return self


# ---------------------------------------------------------------------------
# Standalone reasoner pipeline construction (reasoner training migration stage 2).
# ---------------------------------------------------------------------------


def _set_sound_und_encoder_dtype_for_fsdp(
    hf_model: HFModel,
    *,
    precision: str,
    fsdp_enabled: bool,
) -> None:
    """Store the replicated encoder in forward dtype only with FSDP MP.

    Without FSDP, the projector stays in the model's master dtype, so the
    encoder must stay there too. With FSDP mixed precision, the raw root casts
    its projector to the forward dtype while the ignored encoder is not cast;
    explicitly matching the encoder avoids an encoder→projector dtype mismatch.
    """
    if hf_model.sound_und and fsdp_enabled:
        encoder = hf_model.model.sound_und_model.encoder
        target_dtype = PRECISION_TO_TORCH_DTYPE[precision]
        # Trainable audio parameters retain FP32 master weights under FSDP.
        for parameter in encoder.parameters():
            if parameter.is_floating_point() and not parameter.requires_grad:
                parameter.data = parameter.data.to(dtype=target_dtype)
        for buffer in encoder.buffers():
            if buffer.is_floating_point():
                buffer.data = buffer.data.to(dtype=target_dtype)


def named_parameters(
    self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
) -> Iterator[tuple[str, nn.Parameter]]:
    return named_parameters_with_qwen35_decay(self, prefix, recurse, remove_duplicate)


# Preserve the source docstring value; Ruff would dedent its retained interior whitespace.
# fmt: off
def _set_moe_token_mask(self, attention_mask: torch.Tensor | None) -> None:
    """Tell the MoE blocks which rows of this step are real tokens.

        HF's sparse MoE block takes ``forward(hidden_states)`` and nothing else, so the
        patched forward reads the mask off the module instead; see
        ``moe_utils.set_hf_moe_token_mask``. Without it the padded rows are dispatched to
        experts and counted in the routing statistics, and the auxiliary loss trains the
        router to balance rows that carry no supervision — ``ignore_index`` keeps them out of
        the cross-entropy, not out of this.

        Publishing it unconditionally (rather than only when ``config.lbl.coeff`` is set) is
        deliberate: the mask also decides which rows the experts compute, so skipping it would
        leave the expert GEMMs padding-dependent even with the aux loss off.
        """
    if self.hf_config.model_type != "qwen3_vl_moe":
        return

    set_hf_moe_token_mask(self.model, attention_mask)
# fmt: on


def lbl_metadata(self) -> LBLMetadata | None:
    """Pop this forward's MoE routing statistics for the executor's load-balancing objective."""
    return collect_hf_moe_lbl_metadata(self.model)


def _init_vlm(self, config: "ReasonerPipelineConfig | VLMModelConfig", checkpoint) -> None:
    """Initialize VLM without the legacy ModelRegistry (Phase 2+).

    Sequence (ordering is critical — do not reorder):
      a. Download HF weights from S3 to local cache.
      b. Meta-init HFModel (params on meta, buffers on CPU via include_buffers=False;
      c. Build ParallelDims + device mesh.
      d. Apply activation checkpointing, torch.compile and FSDP2 via parallelize() —
         meta tensors are NOT auto-materialized.
      e. Explicitly materialize meta tensors; move CPU buffers to CUDA.
      f. Tie output embedding → input embedding if tie_word_embeddings=True.
      g. Load pretrain weights into sharded CUDA tensors.
    """
    policy = config.policy
    _warn_deprecated_qwen3_vl_moe_fixed_sum(policy)

    load_pretrain_weights = checkpoint.load_path == ""
    log.info(f"checkpoint.load_path: {checkpoint.load_path!r} | load_pretrain_weights: {load_pretrain_weights}")

    # ── a. Download HF model files (config + tokenizer; weights only if no ckpt) ──
    local_path = resolve_hf_model_path(
        policy.backbone.model_name,
        checkpoint.load_from_object_store.credentials,
        checkpoint.load_from_object_store.bucket,
        include_model_weights=load_pretrain_weights,
    )
    # local_path is exposed below as self.model_name_or_path; the (frozen) policy
    # config is not mutated.

    # ── b. Meta-init HFModel ──
    # Allocate params in the FSDP master dtype (float32) so each rank's
    # sharded param storage matches ``MixedPrecisionPolicy.reduce_dtype``
    # (the same field); MixedPrecisionPolicy down-casts to ``precision``
    # (bfloat16) for forward/backward.
    hf_model = build_hf_model(
        model_name_or_path=local_path,
        dtype=PRECISION_TO_TORCH_DTYPE[config.parallelism.fsdp_master_dtype],
        # Default "cosmos" → imaginaire.attention (NATTEN/blackwell-fmha);
        # set policy.attn_implementation=flash_attention_2 to fall back.
        attn_implementation=policy.attn_implementation,
        sound_und=config.sound_und,
        sound_und_config=config.sound_und_config,
        # Token policy needs the configured identity because local_path is
        # a cache directory and no longer identifies the Edge Reasoner.
        configured_model_name_or_path=policy.backbone.model_name,
        qwen35_fp32_recurrent_a_log=policy.qwen35_fp32_recurrent_a_log,
        enable_fused_weighted_ce=policy.enable_fused_weighted_ce,
        recompute_fused_weighted_ce=policy.recompute_fused_weighted_ce,
        qwen3_vl_accumulate_head_grad_fp32=policy.qwen3_vl_accumulate_head_grad_fp32,
        fused_weighted_ce_backend=policy.fused_weighted_ce_backend,
        fused_weighted_ce_chunk_size=policy.fused_weighted_ce_chunk_size,
        weighted_ce_exponent=policy.weighted_ce_exponent,
        qwen3_vl_vision_attention_max_padded_tokens=policy.qwen3_vl_vision_attention_max_padded_tokens,
        qwen3_vl_decoder_attention_max_padded_tokens=policy.qwen3_vl_decoder_attention_max_padded_tokens,
        normalize_loss_per_local_microbatch=_normalize_loss_per_local_microbatch(policy),
        offline_kd=offline_kd_config(policy),
        context_parallel_size=config.parallelism.context_parallel_shard_degree,
    )

    from cosmos_framework.model.reasoner.qwen3_vl_compat import apply_qwen3_vl_patch_embed_compat

    patch_embed_changed = apply_qwen3_vl_patch_embed_compat(
        hf_model.model,
        model_type=hf_model.hf_config.model_type,
        mode=policy.qwen3_vl_patch_embed,
    )
    if patch_embed_changed:
        log.info("Using repository-owned linear Qwen3-VL PatchEmbed compatibility path")

    if policy.lora_enabled:
        from cosmos_framework.runtime.transforms.lora import inject_lora_pre_fsdp

        inject_lora_pre_fsdp(
            hf_model.model,
            lora_rank=policy.lora_rank,
            lora_alpha=policy.lora_alpha,
            lora_dropout=policy.lora_dropout,
            lora_target_modules=policy.lora_target_modules,
            lora_bias=policy.lora_bias,
            lora_use_rslora=policy.lora_use_rslora,
            lora_modules_to_save=policy.lora_modules_to_save,
            lora_precision=policy.lora_precision,
        )
        if config.sound_und:
            # LoRA injection froze every base parameter and added adapters, in the audio encoder too.
            # apply_reasoner_freeze() re-applies the audio policy after FSDP; apply it here as well so
            # that parallelize() decides which audio blocks stay outside FSDP from the final flags.
            configure_sound_und_encoder_trainability(
                hf_model.model.sound_und_model, freeze_encoder=config.sound_und_config.freeze_encoder
            )

    # ── b.1. Early family-gate for backbone.pretrained_weights ──
    # Fail-fast on unsupported VLM families BEFORE any expensive work
    # (parallelize, materialize, base-weight load, overlay download).
    # ``hf_config.model_type`` is populated by HFModel's meta-init; no
    # weights touched yet. Empty backbone_path == no overlay, matching
    # the later overlay guard at step g.2.
    if policy.backbone.pretrained_weights.backbone_path:
        _get_overlay_config(hf_model.hf_config.model_type)

    # ── c. Build ParallelDims + device mesh ──
    # Overlay-mesh design (see vfm/utils/parallelism.py): cp/cfgp do NOT
    # consume FSDP rank slots, so dp_replicate * dp_shard == world_size
    # alone. Qwen3-VL uses a Ulysses CP overlay on that same world.
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    _dp_replicate = config.parallelism.data_parallel_replicate_degree
    # Single-process run: force dp_replicate=1 so ParallelDims doesn't
    # auto-infer it to world_size (which would equal 1 anyway, but guards
    # against environments where WORLD_SIZE is unset/inconsistent).
    if not torch.distributed.is_initialized():
        _dp_replicate = 1

    # Expert parallelism shards the MoE experts over their own mesh (``ParallelDims.moe_mesh``), carved
    # from the same ranks; ``parallelize`` applies it. Configs saved before the expert data-parallel degrees
    # existed lack them, so fall back to their defaults as the MoT pipeline does.
    parallel_dims = ParallelDims(
        world_size=world_size,
        dp_shard=config.parallelism.data_parallel_shard_degree,
        dp_replicate=_dp_replicate,
        cp=config.parallelism.context_parallel_shard_degree,
        ep=config.parallelism.expert_parallel_shard_degree,
        dp_shard_with_ep=getattr(config.parallelism, "expert_data_parallel_shard_degree", -1),
        dp_replicate_with_ep=getattr(config.parallelism, "expert_data_parallel_replicate_degree", 1),
        enable_inference_mode=False,
    )

    # CP is opt-in for validated native fused-loss integrations; Qwen multimodal encoding has a separate flag.
    # The CP-aware attention path is wired before AC/FSDP wrap the blocks;
    # CFGP remains inference-only and unsupported here.
    assert parallel_dims.cfgp == 1, f"VLM does not support CFGP (got cfgp={parallel_dims.cfgp})"
    if parallel_dims.cp_enabled:
        # Native Qwen audio fusion precedes the shared decoder CP slice;
        # HFModel retains full inputs until that fusion has completed.
        if config.lbl.coeff is not None and config.lbl.method != "global":
            raise NotImplementedError("Initial Qwen3-VL CP requires global load balancing")
        if not policy.enable_fused_weighted_ce:
            raise ValueError("Qwen3-VL CP requires enable_fused_weighted_ce=True")
    if torch.distributed.is_initialized():
        parallel_dims.build_meshes(device_type="cuda")

    # dp_enabled, not dp_shard_enabled: replicate-only (dp_shard == 1,
    # dp_replicate == world_size) still goes through fully_shard — on a 2-D
    # mesh whose shard dim is 1 — so its mixed-precision policy applies and
    # the encoder must be cast alongside the projector. Must track
    # ``apply_fsdp``'s own guard.
    _set_sound_und_encoder_dtype_for_fsdp(
        hf_model,
        precision=config.precision,
        fsdp_enabled=parallel_dims.dp_enabled,
    )


    # ── d. Apply CP, activation checkpointing, torch.compile and FSDP2 ──
    # config.compile is threaded through so model.config.compile.enabled=True
    # actually compiles each block in place (was previously a dead config on
    # the VLM path — only the MoT path consumed it). See parallelize_vlm for why the
    # wrapping passes must run after CP setup in this order (AC wraps, compile compiles the wrapper, FSDP
    # shards it).
    # Called unconditionally, NOT under an is_initialized() guard: activation
    # checkpointing and compile are independent of distribution, and a single-process
    # run needs AC as much as a sharded one. apply_fsdp no-ops on its own when there is
    # no data-parallel axis at all, which is the only case reachable without dist, so no
    # mesh is touched here.
    parallelize(
        hf_model,
        parallel_dims,
        config.parallelism,
        config.precision,
        activation_checkpointing=config.activation_checkpointing,
        compile_config=config.compile,
        allow_multimodal_cp=policy.qwen3_vl_cp_multimodal,
        moe_config=config.moe,
    )

    # ── e. Materialize meta tensors on CUDA ──
    # FSDP2 fully_shard does not auto-materialize meta tensors, so allocate
    # empty CUDA tensors here for load_weights() to copy into.
    # To enable FSDP-2 CPU offload later: add a CPU-materialize branch and
    # pair with ``offload_policy=CPUOffloadPolicy()`` in ``parallelize_vlm``.
    hf_model.model._apply(
        lambda t: torch.empty_like(t, device="cuda") if t.device.type == "meta" else t.to("cuda"),
        recurse=True,
    )
    if config.sound_und:
        # ``to_empty`` deliberately discards meta initialization. Encoder
        # tensors are populated by the authoritative artifact below. Let
        # each audio backend restore its fresh state before checkpoint load;
        # a VLM/DCP checkpoint may overwrite the projector later.
        audio_model = hf_model.model.sound_und_model
        buffer_device = audio_model.projector.linear_fc1.weight.device
        audio_model.init_weights(buffer_device=buffer_device)

    # ── f. Tie embeddings (replaces the legacy post_to_empty_hook) ──
    hf_model.tie_embeddings()

    # ── g. Load pretrain weights ──
    if load_pretrain_weights:
        if policy.backbone.safetensors_path:
            safetensors_local_path = resolve_hf_model_path(
                policy.backbone.safetensors_path,
                checkpoint.load_from_object_store.credentials,
                checkpoint.load_from_object_store.bucket,
                include_model_weights=True,
            )
        else:
            safetensors_local_path = local_path

        base_skip_patterns = [r".*\.lora_[AB]\.weight"] if policy.lora_enabled else None

        def load_base_weights(more_skip_patterns: list[str] | None = None) -> None:
            hf_model.load_weights(
                checkpoint_path=safetensors_local_path,
                credential_path=None,  # local path after download
                parallel_dims=parallel_dims if torch.distributed.is_initialized() else None,
                extra_skip_patterns=(base_skip_patterns or []) + (more_skip_patterns or []) or None,
            )

        # ── g.2. Optional LLM overlay (backbone.pretrained_weights) ──
        # Overlay the language tower with a separate LLM checkpoint.
        # Visual + projector params are preserved from the VLM load above
        # (the overlay's visual/projector keys are folded into load_vlm_model's
        # unified skip_patterns by HFModel.load_weights).  The existing name
        # converter in load_vlm_model tail-matches raw LLM keys into
        # model.language_model.*, so no temp-dir remap is needed.
        # Mirrors legacy vlm/train.py:221-233 semantics.
        llm_path = policy.backbone.pretrained_weights.backbone_path
        # Resolved before anything is loaded: switching Loop v2 on checks every checkpoint first.
        llm_local_path = (
            resolve_hf_model_path(
                llm_path,
                checkpoint.load_from_object_store.credentials,
                checkpoint.load_from_object_store.bucket,
                include_model_weights=True,
                require_s3_exists=True,
            )
            if llm_path
            else None
        )

        def load_overlay_weights(more_skip_patterns: list[str] | None = None) -> None:
            if llm_local_path is None:
                return
            overlay_skip_patterns, is_lm_key = _get_overlay_config(hf_model.hf_config.model_type)
            keys_loaded = hf_model.load_weights(
                checkpoint_path=llm_local_path,
                credential_path=None,
                parallel_dims=parallel_dims if torch.distributed.is_initialized() else None,
                extra_skip_patterns=overlay_skip_patterns + (base_skip_patterns or []) + (more_skip_patterns or []),
            )
            lm_loaded = {k for k in keys_loaded if is_lm_key(k)}
            if not lm_loaded:
                raise RuntimeError(
                    f"VLMModel overlay: loaded 0 language-model parameters from "
                    f"{llm_path!r} (local path: {llm_local_path!r}). The LLM "
                    "checkpoint did not match any language_model.* key in the "
                    "VLM; check model-family / layer-count compatibility."
                )
            log.info(f"VLMModel: overlaid {len(lm_loaded)} language-model params from {llm_path}")

        def load_base_then_overlay(more_skip_patterns: list[str] | None = None) -> None:
            load_base_weights(more_skip_patterns)
            load_overlay_weights(more_skip_patterns)

        loop_switch_on = False
        if not loop_switch_on:
            load_base_then_overlay()

    # ── h. Load the immutable standalone audio encoder artifact ──
    # This runs for both fresh starts and DCP resumes. On resume, DCP may
    # subsequently restore the same encoder when it was checkpointed; when
    # exclusion is enabled, these artifact weights remain authoritative.
    if config.sound_und:
        audio_config = config.sound_und_config
        loaded_audio_keys = load_vlm_model(
            model=hf_model.model.sound_und_model.encoder,
            checkpoint_path=audio_config.encoder_checkpoint_path,
            credential_path=audio_config.encoder_checkpoint_credentials_path or None,
            parallel_dims=parallel_dims if torch.distributed.is_initialized() else None,
        )
        log.info(
            f"VLMModel: loaded {len(loaded_audio_keys)} audio encoder tensors from "
            f"{audio_config.encoder_checkpoint_path}"
        )

    if policy.lora_enabled:
        from cosmos_framework.runtime.transforms.lora import init_lora_weights_post_materialization

        init_lora_weights_post_materialization(hf_model.model)

    self.model = hf_model
    self.parallel_dims = parallel_dims
    self.model_name_or_path = local_path
    self.hf_config = hf_model.hf_config

    trainable = sum(p.numel() for p in hf_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in hf_model.parameters())
    log.info(
        "parameter summary: "
        f"mode={'peft' if policy.lora_enabled else 'dense_sft'}, "
        f"trainable={trainable}, total={total}, frozen={total - trainable}"
    )


def initialize_reasoner_pipeline(
    self: "ReasonerPipeline",
    config: "ReasonerPipelineConfig",
    executor_config: "ReasonerExecutorConfig",
    checkpoint: Any,
) -> None:
    """Construct a ReasonerPipeline: the model-setup statements of the original ``VLMModel.__init__``."""
    PipelineBase.__init__(self)
    from cosmos_framework.model.attention.flash_attn import init_flash_attn_meta
    from cosmos_framework.runtime.manifests.reasoner_audio import validate_sound_understanding_config

    self.config = copy_owned_config(config)
    # The executor owns the objective; model construction reads the weighted-CE switches
    # (the fused Qwen3.5 loss and its guard), so bind them before setup.
    with read_write(self.config) if OmegaConf.is_config(self.config) else nullcontext():
        self.config.policy.use_weighted_ce = executor_config.policy.use_weighted_ce
        self.config.policy.weighted_ce_exponent = executor_config.policy.weighted_ce_exponent
        self.config.policy.normalize_weighted_ce_over_accumulation_window = (
            executor_config.policy.normalize_weighted_ce_over_accumulation_window
        )
        # Saved policies may predate the new key. Only the executor selects the training objective.
        with open_dict(self.config.policy) if isinstance(self.config.policy, DictConfig) else nullcontext():
            self.config.policy.normalize_loss_per_local_microbatch = _normalize_loss_per_local_microbatch(
                executor_config.policy
            )
            self.config.policy.production_microbatch_mean = None
    config = self.config
    if config.compile.enabled and config.compile.avoid_32bit_indexing_guards:
        from cosmos_framework.runtime.compile_indexing import enable_avoid_32bit_indexing_guards

        enable_avoid_32bit_indexing_guards()
    self.named_parameters = MethodType(named_parameters, self)
    self._set_moe_token_mask = MethodType(_set_moe_token_mask, self)
    self.lbl_metadata = MethodType(lbl_metadata, self)
    validate_sound_understanding_config(config.sound_und_config, sound_und=config.sound_und)
    initialize_reasoner_precision(self, config)
    init_flash_attn_meta(config.deterministic)
    validate_reasoner_fused_loss(config)
    _init_vlm(self, config, checkpoint)

    apply_reasoner_freeze(self, config)
    if torch.cuda.is_available():
        from cosmos_framework.runtime.manifests.reasoner_patches import (
            warm_up_qwen3_vl_vision_attention,
        )

        # Compile the vision attention kernels on every rank now, not when a rank first meets a new frame size: after
        # LoRA initialization and the freeze, so the warm-up runs a backward only where training will.
        warmup_start = time.perf_counter()
        n_warmups = warm_up_qwen3_vl_vision_attention(self.model, torch.device("cuda", torch.cuda.current_device()))
        if n_warmups:
            log.info(f"Warmed up vision attention in {n_warmups} call(s), {time.perf_counter() - warmup_start:.1f} s")

    initialize_reasoner_window_policy(self, config)


def initialize_reasoner_precision(self: "ReasonerPipeline", config: "ReasonerPipelineConfig | VLMModelConfig") -> None:
    # Expose model.precision so LowPrecisionCallback can read it (mirrors OmniMoTModel).
    self.precision = getattr(torch, config.precision)


def validate_reasoner_fused_loss(config: "ReasonerPipelineConfig | VLMModelConfig") -> None:
    if _normalize_loss_per_local_microbatch(config.policy) and (
        not config.policy.enable_fused_weighted_ce
        or config.policy.weighted_ce_exponent != 0
        or config.policy.normalize_weighted_ce_over_accumulation_window
        or config.lbl.coeff is not None
    ):
        raise ValueError(
            "normalize_loss_per_local_microbatch requires fused token CE, "
            "no accumulation-window normalization and no auxiliary objective"
        )
    if config.policy.enable_fused_weighted_ce and not config.policy.use_weighted_ce:
        raise ValueError("enable_fused_weighted_ce requires policy.use_weighted_ce=True")


def apply_reasoner_freeze(self: "ReasonerPipeline", config: "ReasonerPipelineConfig | VLMModelConfig") -> None:
    # Apply freeze before the optimizer is built — ``build_optimizer`` reads
    # ``requires_grad`` off ``named_parameters``.
    if self.config.policy.lora_enabled:
        from cosmos_framework.runtime.transforms.lora import apply_lora_trainable_scope

        peft_summary = apply_lora_trainable_scope(
            self.model.model,
            lora_target_modules=self.config.policy.lora_target_modules,
            lora_bias=self.config.policy.lora_bias,
            lora_modules_to_save=self.config.policy.lora_modules_to_save,
        )
        n_trainable = int(peft_summary["trainable_parameter_tensors"])
    else:
        n_trainable = _apply_freeze_config(self.model.model, self.hf_config.model_type, self.config.freeze)
    if config.sound_und:
        # The standalone artifact supplies the initial encoder weights.
        # Apply the explicit audio policy even when a broad trainable_params
        # expression or a full-finetune config changes the encoder flags.
        # A Stage1 checkpoint can then initialize the trainable encoder.
        configure_sound_und_encoder_trainability(
            self.model.model.sound_und_model, freeze_encoder=config.sound_und_config.freeze_encoder
        )
        if config.sound_und_config.freeze_projector:
            self.model.model.sound_und_model.projector.requires_grad_(False)
            self.model.model.sound_und_model.projector.eval()
        n_trainable = sum(parameter.requires_grad for parameter in self.model.model.parameters())
        assert n_trainable > 0, "audio freeze policy left 0 trainable parameters — check freeze patterns"
    trainable_parameters = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in self.model.parameters())
    peft_summary = getattr(self.model.model, "_cosmos_peft_parameter_summary", None)
    self.parameter_summary = peft_summary or {
        "training_mode": "dense_sft",
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "frozen_parameters": total_parameters - trainable_parameters,
        "trainable_parameter_tensors": n_trainable,
    }
    log.info(f"freeze config applied (model_type={self.hf_config.model_type}): {self.parameter_summary}")


def initialize_reasoner_window_policy(
    self: "ReasonerPipeline", config: "ReasonerPipelineConfig | VLMModelConfig"
) -> None:
    # Opt-in weighted CE for the true-packing families (Qwen3-VL) and Qwen3.5
    # normalizes over the whole accumulation window.
    # The trainer averages microbatch losses by K. CE-only windows backprop the
    # unnormalized WORLD numerator and the optimizer hook applies K / sum(D).
    # Active MoE auxiliary loss uses label lookahead to scale CE before backward,
    # preserving the separate mean auxiliary objective without a gradient buffer.
    self._window_normalize_weighted_ce = bool(
        config.policy.use_weighted_ce
        and config.policy.normalize_weighted_ce_over_accumulation_window
        and self.hf_config.model_type in (TRUE_PACKING_MODEL_TYPES | {"qwen3_5"})
    )


_LegacyReasoner = TypeVar("_LegacyReasoner", bound="ReasonerPipeline")


def allocate_legacy_reasoner(cls: type[_LegacyReasoner]) -> _LegacyReasoner:
    """Allocate the sole pipeline and objective receiver without initializing source state."""
    from cosmos_framework.trainer.pipelines.reasoner.executor import ReasonerExecutor

    self = object.__new__(cls)
    executor = object.__new__(ReasonerExecutor)
    object.__setattr__(self, "_legacy_reasoner_executor", executor)
    executor.pipeline = self
    return self


def bind_legacy_reasoner_config(self: "VLMModel", config: "VLMModelConfig") -> None:
    """Keep the old public config as one reference shared with its objective receiver."""
    object.__setattr__(self, "_legacy_reasoner_config", config)
    self._legacy_reasoner_executor.config = config


def initialize_legacy_reasoner(self: "VLMModel", config: "VLMModelConfig", checkpoint: "CheckpointConfig") -> None:
    """Replay the complete T VLMModel constructor through shared single-owner blocks."""
    PipelineBase.__init__(self)
    from cosmos_framework.model.attention.flash_attn import init_flash_attn_meta
    from cosmos_framework.runtime.manifests.reasoner_audio import validate_sound_understanding_config
    from cosmos_framework.trainer.pipelines.reasoner.executor import (
        ReasonerExecutor,
        initialize_reasoner_loss,
    )

    self.config = config
    if config.compile.enabled and config.compile.avoid_32bit_indexing_guards:
        from cosmos_framework.runtime.compile_indexing import enable_avoid_32bit_indexing_guards

        enable_avoid_32bit_indexing_guards()
    validate_sound_understanding_config(config.sound_und_config, sound_und=config.sound_und)
    initialize_reasoner_precision(self, config)
    ReasonerExecutor.initialize_reasoner_probe(self._legacy_reasoner_executor)
    init_flash_attn_meta(config.deterministic)
    validate_reasoner_fused_loss(config)
    self._init_vlm(config, checkpoint)
    apply_reasoner_freeze(self, config)
    initialize_reasoner_loss(self._legacy_reasoner_executor, config)
    initialize_reasoner_window_policy(self, config)
    ReasonerExecutor.initialize_reasoner_window_state(self._legacy_reasoner_executor, config)


def legacy_reasoner_forward(self: "ReasonerPipeline", *args: Any, **kwargs: Any) -> Any:
    raise NotImplementedError
