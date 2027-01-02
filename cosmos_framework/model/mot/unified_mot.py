# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cosmos_framework.contracts.model import ReplicatedAttentionIOProjectionPort
from cosmos_framework.contracts.state import KVToStore, ReasonerKVCachePort
from cosmos_framework.contracts.state import MemoryStatePort as MemoryState
from cosmos_framework.contracts.state import MemoryValuePort as MemoryValue
from cosmos_framework.model.attention.frontend import attention as imaginaire_attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.common.load_balancing_stats import LBLConfig, LBLMetadata
from cosmos_framework.model.common.numerics import native_rms_norm
from cosmos_framework.model.mot.attention.mot_attention import (
    AttentionMaskType,
    _use_varlen,
    dispatch_attention,
    two_way_generator_attention,
)
from cosmos_framework.model.mot.complementary_kv import (
    ComplementaryKVLinear,
    complementary_basis_for_target,
    delta_seed,
    split_kv_delta_name,
)
from cosmos_framework.model.mot.kv_head_expansion import (
    find_gen_attention_head_dim,
    is_gen_kv_projection_key,
    repeat_kv_heads,
)
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_all_seq,
    from_und_gen_splits,
    get_full_only_seq,
    get_gen_seq,
    get_num_real_samples,
    get_num_real_tokens,
    get_und_seq,
    has_pad_segment,
    set_gen_seq,
    set_und_seq,
    zeros_like,
)

# dense vision-language backbone imports
from cosmos_framework.model.reasoner.nemotron.configuration_nemotron_3_dense_vl import (
    Nemotron3DenseVLTextConfig,
)
from cosmos_framework.model.reasoner.nemotron.nemotron_3_dense_vl import (
    MultiModalRotaryEmbedding,
    Nemotron3DenseVLMLP,
    Nemotron3DenseVLRMSNorm,
    apply_rotary_pos_emb_partial,
)

# Qwen3-VL imports
from cosmos_framework.model.reasoner.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLConfig,
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import (
    Qwen3VLTextMLP,
    Qwen3VLTextRMSNorm,
    Qwen3VLTextRotaryEmbedding,
)
from cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl import (
    apply_rotary_pos_emb as qwen3_vl_apply_rotary_pos_emb,
)

# Qwen3-VL-MoE imports
from cosmos_framework.model.reasoner.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeConfig,
    Qwen3VLMoeTextConfig,
    Qwen3VLMoeVisionConfig,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.qwen3_vl_moe import (
    AuxLossFreeLoadBalancingConfig,
    CosineRouterConfig,
    Qwen3VLMoeTextMLP,
    Qwen3VLMoeTextRMSNorm,
    Qwen3VLMoeTextRotaryEmbedding,
    Qwen3VLMoeTextSparseMoeBlock,
)


def _pad_packed_tokens_by_sample(
    tokens: torch.Tensor,  # [N_padded,H,D]
    lengths: tuple[int, ...],
    num_real_tokens: int,
) -> torch.Tensor:  # [B,S_max,H,D]
    """Restore the batch dimension needed to store packed K/V in the AR cache.

    Attention projects one flat, sample-major token stream, but the cache stores independent
    ``[B,S,H,D]`` rows.  ``lengths`` are the per-sample token counts of this pathway, taken from
    the pack's host-side layout (``per_sample_pathway_lengths``), so no device->host sync happens
    inside the compiled block.  Equal lengths (every AR generation split, and ``B=1``) are a pure
    view of the real prefix; unequal prompt lengths are copied into a zero-padded tensor whose
    padding is storage only -- readers must use the real lengths.
    """
    if sum(lengths) != num_real_tokens:
        raise AssertionError(f"Packed token lengths {lengths} sum to {sum(lengths)}, expected {num_real_tokens}")
    batch_size = len(lengths)
    if batch_size == 1:
        # The legacy single-sample path, kept literally: no shape arithmetic on lengths, which are
        # symbolic under dynamic-shape compilation and may disagree with the (possibly empty)
        # traced stream (e.g. the und stream of a gen-only frame).
        return tokens[:num_real_tokens].unsqueeze(0)  # [1,S,H,D]
    # Traced under torch.compile with symbolic lengths (dynamic shapes): keep to builtins Dynamo
    # handles on SymInts (no ``max(..., default=)``).
    max_length = max(lengths) if lengths else 0
    if all(length == max_length for length in lengths):
        return tokens[:num_real_tokens].view(batch_size, max_length, *tokens.shape[1:])  # [B,S,H,D]
    padded = tokens.new_zeros((batch_size, max_length, *tokens.shape[1:]))  # [B,S_max,H,D]
    offset = 0
    for sample_idx, length in enumerate(lengths):
        padded[sample_idx, :length] = tokens[offset : offset + length]  # [S_i,H,D]
        offset += length
    return padded


# -----------------------------------------------------------------------------
# Unified MoT (Mixture of Transformers) implementation supporting:
#   - Qwen3-VL Dense, Qwen3-VL MoE, and dense vision-language backbone
#
# Shared components:
#   - PackedAttentionMoT (config-driven QK norm and RoPE)
#   - MoTDecoderLayer (used by all variants)
#   - _impl_* (shared init/forward)
#
# Variant-specific wrapper classes are needed for different PreTrainedModel bases.
# Sub-layer classes (MLP, RMSNorm, RotaryEmbedding, RoPE fn) are selected via LayerTypes.
# -----------------------------------------------------------------------------


class LayerTypes:
    """Architecture-family dispatch table for the shared MoT layers.

    A single ``LayerTypes(variant)`` instance bundles the four sub-layer
    classes / functions that the MoT decoder layers swap in based on the
    text-model family: the MLP block, the RMSNorm class, the rotary
    embedding module, and the ``apply_rotary_pos_emb`` function.  Passed
    through ``_impl_init`` to ``MoTDecoderLayer`` so a single decoder
    implementation works across all three families.

    Supported variants: ``"qwen3_vl_dense"``, ``"qwen3_vl_moe"``,
    ``"nemotron_dense"``.
    """

    def __init__(self, variant: str):
        self.variant = variant
        if variant == "qwen3_vl_dense":
            self.mlp = Qwen3VLTextMLP
            self.rms_norm = Qwen3VLTextRMSNorm
            self.rotary_embedding = Qwen3VLTextRotaryEmbedding
            self.apply_rotary_pos_emb = qwen3_vl_apply_rotary_pos_emb
        elif variant == "qwen3_vl_moe":
            self.mlp = Qwen3VLMoeTextMLP
            self.rms_norm = Qwen3VLMoeTextRMSNorm
            self.rotary_embedding = Qwen3VLMoeTextRotaryEmbedding
            self.apply_rotary_pos_emb = qwen3_vl_apply_rotary_pos_emb
        elif variant == "nemotron_dense":
            self.mlp = Nemotron3DenseVLMLP
            self.rms_norm = Nemotron3DenseVLRMSNorm
            self.rotary_embedding = MultiModalRotaryEmbedding
            self.apply_rotary_pos_emb = apply_rotary_pos_emb_partial
        else:
            raise ValueError(f"Unknown LayerTypes variant: {variant!r}")

    @property
    def is_moe(self) -> bool:
        return self.variant == "qwen3_vl_moe"


def _copy_und_param_into_gen(model: nn.Module, name: str, param: torch.Tensor, und_value: torch.Tensor) -> None:
    """``init_moe`` copy of one und-tower tensor into its gen-tower counterpart.

    A gen K/V projection with more KV heads than the und tower (``gen_num_key_value_heads``)
    receives the und heads repeated per GQA group, so the gen tower starts out computing the
    same attention as the und tower.
    """
    delta = split_kv_delta_name(name)
    if delta is not None:
        prefix, kind = delta
        if kind == "a":
            param.data.zero_()
        else:
            base = model.get_parameter(prefix + "weight")
            heads = base.shape[0] // find_gen_attention_head_dim(model)
            param.data.copy_(complementary_basis_for_target(und_value, param, heads, delta_seed(prefix + "delta_b")))
        return
    if und_value.shape != param.shape and is_gen_kv_projection_key(name):
        head_dim = find_gen_attention_head_dim(model)
        und_value = repeat_kv_heads(und_value, head_dim, param.shape[0] // und_value.shape[0])
    param.data.copy_(und_value.data)


class _MoTConfigBase(object):
    """Shared MoT wrapper logic for all three architecture families.

    Concrete subclasses: :class:`Qwen3VLMoTConfig` (dense Qwen3-VL),
    :class:`Qwen3VLMoeMoTConfig` (Qwen3-VL MoE), and
    :class:`Nemotron3DenseVLMoTConfig`.

    Stores the **JSON config dict** (as loaded from the per-family
    config JSON) plus a small fixed set of MoT-specific fields, and
    materializes fresh HF configs on demand via :pyattr:`full_config`,
    :pyattr:`text_config`, and :pyattr:`vision_config`.  Three concerns
    are kept separate:

    1. The HF *text* config that ``*TextModel`` / decoder layers
       actually consume — built from the nested ``text_config``
       sub-section of the JSON (or the flat dict for LLM-only configs),
       optionally massaged by :meth:`_transform_text_dict`, then splatted
       into :pyattr:`_text_config_cls`.  MoT-specific fields are *not*
       merged in here; see point 3.
    2. The HF *vision* sub-section (``config_dict["vision_config"]``)
       that the visual tower needs but the text model must never see —
       surfaced via :pyattr:`vision_config`.
    3. MoT-specific knobs (``qk_norm_for_text`` / ``qk_norm_for_diffusion``,
       ``include_visual``) that are read directly off the wrapper:
       ``qk_norm_for_*`` are passed as constructor kwargs to the
       ``*TextModel`` (and from there to the decoder layers / packed
       attention), and ``include_visual`` gates whether the ViT is built
       at all by the ``*TextForCausalLM`` __init__.

    Constructor surface:

    - ``config_dict``: full JSON dict (nested-VLM with top-level
      ``text_config`` / ``vision_config`` / ``image_token_id``, or flat
      LLM-only).  Stored verbatim under ``self.config_dict`` and never
      mutated; the materialization properties build fresh dicts.
    - MoT kwargs (``qk_norm_for_text``, ``qk_norm_for_diffusion``,
      ``include_visual``): stored as plain attributes.  These do *not*
      flow into :pyattr:`text_config` — the ``*TextForCausalLM.__init__``
      flow reads them directly off the wrapper.
    - ``text_config_overrides``: optional ``{field: value}`` mapping
      that the :pyattr:`text_config` property merges into the text
      dict *after* :meth:`_transform_text_dict` (so SMOKE-style
      shrinks like ``num_hidden_layers=2`` win over both the JSON
      defaults and the Nemotron ``56 -> 28`` fold).  Stored as a
      plain attribute so the ``create_vlm_config`` ``setattr`` flow
      can drop a fresh mapping in post-construction; the next
      ``text_config`` access picks it up.

    Post-construction overrides via plain ``setattr`` (the
    ``create_vlm_config`` flow in ``configs/base/defaults/reasoner.py``)
    just update the same plain attributes, so the next property access
    picks up the latest values.  No cache, no ``__setattr__``
    interception, no override bucket — the property rebuild is cheap
    relative to model init and consumers (``*TextForCausalLM.__init__``)
    read each property once and store the result locally.

    Subclasses customize four things:

    - :pyattr:`_full_config_cls`: HF full-config class (e.g.
      ``Qwen3VLConfig``); used by :pyattr:`full_config` to build the
      base ``PreTrainedModel.config`` for the ``*ForCausalLM`` wrapper.
    - :pyattr:`_text_config_cls`: HF text-config class (e.g.
      ``Qwen3VLTextConfig``); used by :pyattr:`text_config`.
    - :pyattr:`_vision_config_cls`: HF vision-config class for the
      visual tower (only relevant when ``include_visual=True``).
    - :meth:`_transform_text_dict`: optional hook for architecture-
      specific massaging of the text-config dict (e.g. the Nemotron 3
      Dense VL ``56 -> 28`` layer fold).  Default is identity.
    """

    # Concrete HF config classes used at materialization time.
    # Subclasses override these to switch between dense and MoE; the
    # bases default to ``type(None)`` (i.e. ``NoneType``) so mis-
    # configured subclasses fail loudly the moment any of the
    # ``*_config`` properties is read — :pyattr:`full_config` /
    # :pyattr:`text_config` / :pyattr:`vision_config` each detect the
    # ``type(None)`` sentinel and raise ``ValueError`` with an
    # actionable message before the splat-into-NoneType ``TypeError``.
    _full_config_cls: type = type(None)
    _text_config_cls: type = type(None)
    _vision_config_cls: type = type(None)

    def __init__(
        self,
        config_dict: Mapping[str, Any],
        *,
        qk_norm_for_text: bool = True,
        qk_norm_for_diffusion: bool = True,
        include_visual: bool = False,
        include_gen_pathway: bool = True,
        gen_noisy_gating: bool = False,
        gen_cosine_router_config: CosineRouterConfig | None = None,
        gen_aux_loss_free_load_balancing_config: AuxLossFreeLoadBalancingConfig | None = None,
        gen_moe_shared_expert: bool = False,
        gen_moe_shared_expert_intermediate_scale: int = 1,
        gen_moe_top_k: int | None = None,
        gen_num_key_value_heads: int | None = None,
        gen_kv_delta_rank: int | None = None,
        gen_kv_delta_lambda: float = 1.0,
        text_config_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        # Defensive copy so downstream materialization can't mutate the
        # caller's input.
        self.config_dict = dict(config_dict)
        self.qk_norm_for_text = qk_norm_for_text
        self.qk_norm_for_diffusion = qk_norm_for_diffusion
        self.include_visual = include_visual
        # Build the MoT generation tower (the ``*_moe_gen`` duplicates).  Reasoner-only
        # inference disables this; every other caller keeps the default and is unchanged.
        self.include_gen_pathway = include_gen_pathway
        # Noisy top-k gating on the generation-tower MoE blocks (Shazeer 2017).
        # Gen-tower only; the understanding tower never receives this flag.
        self.gen_noisy_gating = gen_noisy_gating
        # Cosine similarity on the generation-tower MoE blocks: optionally
        # centered, L2-normalized input × L2-normalized gate rows, scaled by a
        # learnable temperature. Gen-tower only; the understanding tower keeps
        # the standard dot-product router.
        self.gen_cosine_router_config: CosineRouterConfig = gen_cosine_router_config or CosineRouterConfig()
        # Aux-loss-free load balancing on the gen-tower MoE blocks.
        # Gen-tower only; the understanding tower uses the disabled default.
        self.gen_aux_loss_free_load_balancing_config: AuxLossFreeLoadBalancingConfig = (
            gen_aux_loss_free_load_balancing_config or AuxLossFreeLoadBalancingConfig()
        )
        # Shared (always-on) expert on the gen-tower MoE blocks (gen-tower only).
        self.gen_moe_shared_expert = gen_moe_shared_expert
        # Shared-expert FFN width as a multiple of ``moe_intermediate_size``.
        self.gen_moe_shared_expert_intermediate_scale = gen_moe_shared_expert_intermediate_scale
        # Routed experts per token on the gen tower only; ``None`` keeps the
        # checkpoint's ``num_experts_per_tok``. The und tower always keeps the
        # pretrained value, so lowering this does not perturb the frozen backbone.
        self.gen_moe_top_k = gen_moe_top_k
        # KV heads of the gen-tower attention; ``None`` keeps the checkpoint's
        # ``num_key_value_heads``. Setting it to ``num_attention_heads`` turns the gen
        # tower's GQA into MHA while the und tower keeps its pretrained GQA layout.
        self.gen_num_key_value_heads = gen_num_key_value_heads
        self.gen_kv_delta_rank = gen_kv_delta_rank
        self.gen_kv_delta_lambda = gen_kv_delta_lambda
        # Plain attribute (not a property) so the ``create_vlm_config``
        # post-construction ``setattr`` flow can replace the whole
        # mapping in one shot; default to ``{}`` so the merge in
        # :pyattr:`text_config` is unconditionally a no-op when no
        # overrides were supplied.
        self.text_config_overrides: dict[str, Any] = dict(text_config_overrides) if text_config_overrides else {}

    @property
    def full_config(self) -> Any:
        """Materialize the full HF LLM/VLM config from the stored dict.

        Splats :pyattr:`config_dict` directly into :pyattr:`_full_config_cls`.
        Used by ``*TextForCausalLM.__init__`` to build the
        ``PreTrainedModel.config`` that the HF base class stores under
        ``self.config``.
        """
        if self._full_config_cls is type(None):
            raise ValueError(f"No _full_config_cls defined for {self.__class__.__name__}")
        return self._full_config_cls(**self.config_dict)

    @property
    def text_config(self) -> Any:
        """Materialize a fresh HF text config from the stored dict.

        Built from scratch on every access — cheap relative to model
        init and naturally correct under the ``create_vlm_config``
        post-init ``setattr`` flow.  Construction steps:

        1. Pick the source dict: the ``text_config`` sub-section of
           :pyattr:`config_dict` when nested, or the dict itself for
           flat / LLM-only configs.
        2. Run :meth:`_transform_text_dict` on it (default identity;
           the Nemotron variant uses it for the ``56 -> 28`` layer
           fold).
        3. Merge :pyattr:`text_config_overrides` on top (last write
           wins) so caller-supplied per-field overrides (SMOKE
           shrinks like ``num_hidden_layers=2``) beat both the JSON
           defaults and the Nemotron transform.  Applied as a
           post-transform overlay rather than a pre-transform merge
           so transform-aware overrides (final layer counts) don't
           get re-halved by the Nemotron fold.
        4. Splat into :pyattr:`_text_config_cls`.

        MoT-specific fields (``qk_norm_for_*``, ``include_visual``) are
        deliberately *not* injected into the returned HF text config —
        they're read directly off the wrapper by
        ``*TextForCausalLM.__init__`` and forwarded as ``*TextModel``
        constructor kwargs.  Likewise ``tie_word_embeddings`` is only
        consumed via :pyattr:`full_config` (it lives at the JSON
        top-level for nested VLM configs and is not duplicated into the
        text sub-section).
        """
        # Nested VLM configs put the text-tower fields under
        # ``text_config``; flat LLM-only configs (e.g. Qwen3-0.6B.json)
        # carry them at the top level.  A single ``isinstance`` check
        # keeps both paths working without an external helper.
        nested = self.config_dict.get("text_config")
        text_dict = nested if isinstance(nested, dict) else self.config_dict
        # Subclass hook (default identity) — gives architecture-specific
        # variants a single seam to massage the dict before HF
        # instantiation.  Used today by the Nemotron variant for the
        # 56 -> 28 layer fold.
        text_dict = self._transform_text_dict(text_dict)
        # Caller-supplied per-field overrides (SMOKE knobs, debug
        # shrinks).  ``getattr`` default keeps us robust against
        # ``setattr(wrapper, "text_config_overrides", None)`` from
        # the ``create_vlm_config`` flow — None means "no overrides".
        overrides = getattr(self, "text_config_overrides", None) or {}
        if overrides:
            text_dict = {**text_dict, **overrides}

        if self._text_config_cls is type(None):
            raise ValueError(f"No _text_config_cls defined for {self.__class__.__name__}")
        return self._text_config_cls(**text_dict)

    def _transform_text_dict(self, text_dict: Mapping[str, Any]) -> Mapping[str, Any]:
        """Subclass hook: transform the text-config dict before MoT fields are merged.

        Default implementation is identity.  Override in subclasses to
        apply architecture-specific massaging (e.g. the Nemotron 3
        Dense VL ``56 -> 28`` layer fold).  The hook receives the dict
        already split out of the nested ``text_config`` sub-section
        (or the flat dict for LLM-only configs) and must return a
        dict-like object suitable for splatting into
        :pyattr:`_text_config_cls`.
        """
        return text_dict

    @property
    def vision_config(self) -> Any | None:
        """Materialize the HF vision config for the visual tower, or None.

        Mirrors :pyattr:`text_config`'s "build on demand" pattern:
        gates on :pyattr:`include_visual`, splats the JSON's
        ``vision_config`` sub-section into :pyattr:`_vision_config_cls`,
        and returns the built HF config (caller plugs it into
        ``Qwen3VL{,Moe}VisionModel._from_config``).

        Returns ``None`` when ``include_visual=False``.  When
        ``include_visual=True`` but the JSON has no ``vision_config``
        sub-section (e.g. an LLM-only checkpoint mistakenly used as a
        VLM), raises ``ValueError`` eagerly rather than silently
        building an empty ViT.
        """
        if not self.include_visual:
            return None
        vision_dict = self.config_dict.get("vision_config")
        if vision_dict is None:
            raise ValueError(
                "include_visual=True requires a vision_config sub-section in the language-model JSON config."
            )
        if self._vision_config_cls is type(None):
            raise ValueError(f"No _vision_config_cls defined for {self.__class__.__name__}")
        return self._vision_config_cls(**vision_dict)

    @classmethod
    def from_json_file(cls, json_file: str) -> "_MoTConfigBase":
        """Load the JSON file verbatim and wrap it.

        The full dict is stored under ``self.config_dict``; sibling
        ``vision_config`` / ``image_token_id`` / ``vision_*_token_id``
        fields (when present) are surfaced lazily via
        :pyattr:`vision_config` and by HF downstream consumers reading
        the dict directly.
        """
        path = Path(json_file)
        # Edge Policy DROID snapshots embed a repository-relative path from before
        # the Nemotron package move. Keep explicit files and custom paths intact.
        if (
            path == Path("cosmos_framework/model/reasoner/nemotron_3_dense_vl/configs/Nemotron-2B-Dense-VL.json")
            and not path.exists()
        ):
            path = Path(__file__).resolve().parents[1] / "reasoner/nemotron/configs" / path.name
        with path.open(encoding="utf-8") as reader:
            config_dict = json.load(reader)
        return cls(config_dict=config_dict)


class Qwen3MoTConfig(_MoTConfigBase):
    """MoT wrapper config for the Qwen3 family."""

    _full_config_cls = Qwen3VLTextConfig
    _text_config_cls = Qwen3VLTextConfig


class Qwen3VLMoTConfig(_MoTConfigBase):
    """MoT wrapper config for the dense Qwen3-VL family."""

    _full_config_cls = Qwen3VLConfig
    _text_config_cls = Qwen3VLTextConfig
    _vision_config_cls = Qwen3VLVisionConfig


class Qwen3VLMoeMoTConfig(_MoTConfigBase):
    """MoT wrapper config for the Qwen3-VL MoE family."""

    _full_config_cls = Qwen3VLMoeConfig
    _text_config_cls = Qwen3VLMoeTextConfig
    _vision_config_cls = Qwen3VLMoeVisionConfig


class Nemotron3DenseVLMoTConfig(_MoTConfigBase):
    """MoT wrapper config for the Nemotron 3 Dense VL family.

    Inherits the shared ``config_dict``-storing wrapper, MoT field
    handling, nested-vs-flat ``text_config`` resolution, and
    ``from_json_file`` loader from :class:`_MoTConfigBase`.  Only two
    things are Nemotron-specific:

    1. :pyattr:`_text_config_cls` — the materialized HF text config
       class is :class:`Nemotron3DenseVLTextConfig`.
    2. :meth:`_transform_text_dict` — folds the upstream VLM's
       alternating ``(attn, MLP)`` blocks (``num_hidden_layers == 56``)
       into MoT's fused decoder layers (28 effective).

    Nemotron 3 Dense VL has no nested ``vision_config`` sub-section in
    its JSON, so the inherited ``vision_config`` property is unused —
    callers leave the inherited ``include_visual`` at its default of
    ``False`` and never access the property.
    """

    _full_config_cls = Nemotron3DenseVLTextConfig
    _text_config_cls = Nemotron3DenseVLTextConfig

    def _transform_text_dict(self, text_dict: Mapping[str, Any]) -> Mapping[str, Any]:
        if text_dict.get("num_hidden_layers") == 56:
            # Upstream VLM stores attention and MLP as separate
            # alternating blocks (56 total); MoT combines each pair
            # into a single transformer layer (28 effective).
            return {**text_dict, "num_hidden_layers": 28}
        return text_dict


def _stack_lbl_metadata(
    lbl_metadata_all: dict[str, list[LBLMetadata]],
) -> dict[str, LBLMetadata]:
    """Stack per-layer load-balancing metadata for each MoT pathway."""
    final_lbl_metadata: dict[str, LBLMetadata] = {}
    for pathway, lbl_metadata_list in lbl_metadata_all.items():
        if not lbl_metadata_list:
            continue

        num_tokens_per_expert = torch.stack(
            [lbl_metadata.num_tokens_per_expert for lbl_metadata in lbl_metadata_list]
        )  # [num_layers,num_experts]
        num_tokens = torch.stack([lbl_metadata.num_tokens for lbl_metadata in lbl_metadata_list])  # [num_layers,1]
        mean_router_prob_per_expert = torch.stack(
            [lbl_metadata.mean_router_prob_per_expert for lbl_metadata in lbl_metadata_list]
        )  # [num_layers,num_experts]
        top_k = torch.stack([lbl_metadata.top_k for lbl_metadata in lbl_metadata_list])  # [num_layers,1]

        sample_num_tokens_per_expert = None
        sample_num_tokens = None
        sample_router_prob_sum_per_expert = None
        if lbl_metadata_list[0].sample_num_tokens_per_expert is not None:
            assert all(metadata.sample_num_tokens_per_expert is not None for metadata in lbl_metadata_list)
            assert all(metadata.sample_num_tokens is not None for metadata in lbl_metadata_list)
            assert all(metadata.sample_router_prob_sum_per_expert is not None for metadata in lbl_metadata_list)
            sample_num_tokens_per_expert = torch.stack(
                [metadata.sample_num_tokens_per_expert for metadata in lbl_metadata_list]
            )  # [num_layers,num_samples,num_experts]
            sample_num_tokens = torch.stack(
                [metadata.sample_num_tokens for metadata in lbl_metadata_list]
            )  # [num_layers,num_samples,1]
            sample_router_prob_sum_per_expert = torch.stack(
                [metadata.sample_router_prob_sum_per_expert for metadata in lbl_metadata_list]
            )  # [num_layers,num_samples,num_experts]

        final_lbl_metadata[pathway] = LBLMetadata(
            num_tokens_per_expert=num_tokens_per_expert,
            num_tokens=num_tokens,
            mean_router_prob_per_expert=mean_router_prob_per_expert,
            top_k=top_k,
            sample_num_tokens_per_expert=sample_num_tokens_per_expert,
            sample_num_tokens=sample_num_tokens,
            sample_router_prob_sum_per_expert=sample_router_prob_sum_per_expert,
        )
    return final_lbl_metadata


def _real_token_mask(num_rows: int, num_real_tokens: int, device: torch.device) -> torch.Tensor:
    """Which of a stream's ``num_rows`` rows hold real tokens rather than trailing padding.

    A mask keeps every downstream shape independent of the count. Slicing the stream by the
    count instead makes the MLP input's length data dependent, so ``torch.compile`` guards on
    it and recompiles the layer whenever context-parallel sharding lands a different amount
    of padding on a rank.
    """
    return torch.arange(num_rows, device=device) < num_real_tokens


def _apply_request_rms_norm(norm: nn.Module, value: torch.Tensor, memory_value: MemoryValue | None) -> torch.Tensor:
    """Preserve only the current Transfer request, without changing shared norm modules."""
    if (
        getattr(memory_value, "preserve_transfer_numerics", False)
        and isinstance(norm, Qwen3VLTextRMSNorm)
        and torch.compiler.is_compiling()
        and not norm.training
        and not torch.is_grad_enabled()
    ):
        return native_rms_norm(value, norm.weight, norm.variance_epsilon)
    return norm(value)


class PackedAttentionMoT(nn.Module):
    """
    Dual-pathway packed attention for MoT architectures.
    Implements understanding and generation pathways with separate projections.

    Used for Qwen3VL (Dense), Qwen3VL-MoE, and Nemotron 3 Dense VL variants.
    QK normalisation and RoPE function are selected via ``layer_types`` and the
    ``qk_norm_for_text`` config attribute (the generation pathway always installs
    QK norm).
    """

    replicated_attention_io_projection: ReplicatedAttentionIOProjectionPort

    def __init__(
        self,
        config: Qwen3VLTextConfig | Qwen3VLMoeTextConfig | Nemotron3DenseVLTextConfig,
        *,
        layer_idx: int,
        layer_types: LayerTypes,
        qk_norm_for_text: bool,
        qk_norm_for_diffusion: bool,
        use_und_k_norm_for_gen: bool = False,
        include_und_pathway: bool = True,
        include_gen_pathway: bool = True,
        gen_num_key_value_heads: int | None = None,
        gen_kv_delta_rank: int | None = None,
        gen_kv_delta_lambda: float = 1.0,
    ):
        super().__init__()
        self.config = config
        self.include_gen_pathway = include_gen_pathway
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        # KV heads of the generation-pathway K/V projections. ``None`` keeps the und tower's
        # count; a larger value (e.g. ``num_attention_heads`` for MHA) widens only the gen tower.
        # The joint attention needs one KV head count, so und K/V are repeated to match
        # (``und_kv_repeat``), which leaves the und tower's GQA attention unchanged.
        if gen_num_key_value_heads is not None and not include_gen_pathway:
            raise ValueError("gen_num_key_value_heads requires the generation pathway")
        self.gen_num_key_value_heads = gen_num_key_value_heads or self.num_key_value_heads
        if (
            self.num_attention_heads % self.gen_num_key_value_heads != 0
            or self.gen_num_key_value_heads % self.num_key_value_heads != 0
        ):
            raise ValueError(
                f"gen_num_key_value_heads({self.gen_num_key_value_heads}) must divide num_attention_heads"
                f"({self.num_attention_heads}) and be a multiple of num_key_value_heads({self.num_key_value_heads})"
            )
        self.und_kv_repeat = self.gen_num_key_value_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout

        eps = config.rms_norm_eps

        # Understanding pathway projections. ``include_und_pathway=False`` builds only the generation
        # tower, for a layer whose text keys and values come from a separately built reasoner
        # (``forward_generator_with_text_kv``); the joint ``forward`` needs this tower.
        if include_und_pathway:
            self.q_proj = nn.Linear(
                self.hidden_size, self.num_attention_heads * self.head_dim, bias=config.attention_bias
            )
            self.k_proj = nn.Linear(
                self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
            )
            self.v_proj = nn.Linear(
                self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
            )
            self.o_proj = nn.Linear(
                self.num_attention_heads * self.head_dim, self.hidden_size, bias=config.attention_bias
            )

            # Understanding pathway QK norm
            if qk_norm_for_text:
                self.q_norm = layer_types.rms_norm(self.head_dim, eps=eps)
                self.k_norm = layer_types.rms_norm(self.head_dim, eps=eps)
            else:
                self.q_norm = nn.Identity()
                self.k_norm = nn.Identity()

        # Generation pathway QK norm.  Everything below this point belongs to the
        # generation tower and is skipped wholesale when it is not built.
        if include_gen_pathway:
            if qk_norm_for_diffusion:
                self.q_norm_moe_gen = layer_types.rms_norm(self.head_dim, eps=eps)
                self.k_norm_moe_gen = layer_types.rms_norm(self.head_dim, eps=eps)
            else:
                self.q_norm_moe_gen = nn.Identity()
                self.k_norm_moe_gen = nn.Identity()

        # Cross-attention K norm: normalises und K tokens seen by the generator in the
        # gen→und cross-attention path.  Only needed when the generation pathway has QK
        # norm (qk_norm_for_diffusion=True) but the understanding pathway does not
        # (qk_norm_for_text=False), i.e. the Nemotron-3 configuration.  Without this,
        # the joint softmax computes norm(Q_gen) · K_und_raw^T where K_und_raw has large
        # uncontrolled magnitude and dominates attention over the gen self-attention path.
        # When both pathways share the same QK norm (or neither has one) k_norm_und_for_gen
        # is None and the standard packed K tensor is used for all paths unchanged.
        # It serves the generation pathway only, so it is None whenever that tower is absent.
        if (
            include_und_pathway
            and include_gen_pathway
            and use_und_k_norm_for_gen
            and qk_norm_for_diffusion
            and not qk_norm_for_text
        ):
            self.k_norm_und_for_gen: nn.Module | None = layer_types.rms_norm(self.head_dim, eps=eps)
        else:
            self.k_norm_und_for_gen = None

        # Generation pathway linear projections
        if include_gen_pathway:
            self.q_proj_moe_gen = nn.Linear(
                self.hidden_size, self.num_attention_heads * self.head_dim, bias=config.attention_bias
            )
            self.k_proj_moe_gen = nn.Linear(
                self.hidden_size, self.gen_num_key_value_heads * self.head_dim, bias=config.attention_bias
            )
            self.v_proj_moe_gen = nn.Linear(
                self.hidden_size, self.gen_num_key_value_heads * self.head_dim, bias=config.attention_bias
            )
            self.o_proj_moe_gen = nn.Linear(
                self.num_attention_heads * self.head_dim, self.hidden_size, bias=config.attention_bias
            )

        if gen_kv_delta_rank is not None:
            if not include_gen_pathway or self.gen_num_key_value_heads != self.num_attention_heads:
                raise ValueError("complementary KV deltas require generation MHA")
            for kind in ("k", "v"):
                setattr(
                    self,
                    f"{kind}_proj_moe_gen",
                    ComplementaryKVLinear(
                        self.hidden_size,
                        self.gen_num_key_value_heads * self.head_dim,
                        head_dim=self.head_dim,
                        rank=gen_kv_delta_rank,
                        delta_lambda=gen_kv_delta_lambda,
                        bias=config.attention_bias,
                    ),
                )

        self._apply_rotary_pos_emb = layer_types.apply_rotary_pos_emb
        self.dispatch_attention_fn = dispatch_attention
        self.replicated_attention_io_local_head_o_proj = False
        self.replicated_attention_io_cp_mesh: Any | None = None

    def _uses_replicated_attention_io_local_head_o_proj(self, memory_value: MemoryValue | None) -> bool:
        return (
            self.replicated_attention_io_local_head_o_proj
            and memory_value is not None
            and (
                getattr(memory_value, "post_saturation_static_compile", False)
                or getattr(memory_value, "frame_idx", 0) > 0
            )
            and not getattr(memory_value, "for_cuda_graphs", False)
        )

    def _forward_target_only_no_text(
        self,
        pack: SequencePack,
        attention_mask: AttentionMaskType,
        packed_position_embeddings: tuple[SequencePack, SequencePack],
        memory_value: MemoryValue,
    ) -> tuple[SequencePack, None]:
        """Project and attend only target GEN rows in optimized TF Pass 2."""
        gen_hidden = get_gen_seq(pack)  # [N_target,hidden_size]
        q_gen_in = self.q_proj_moe_gen(gen_hidden)  # [N_target,num_heads*head_dim]
        k_gen_in = self.k_proj_moe_gen(gen_hidden)  # [N_target,num_kv_heads*head_dim]
        v_gen_in = self.v_proj_moe_gen(gen_hidden)  # [N_target,num_kv_heads*head_dim]
        q_gen = q_gen_in.view(-1, self.num_attention_heads, self.head_dim)  # [N_target,num_heads,head_dim]
        k_gen = k_gen_in.view(-1, self.gen_num_key_value_heads, self.head_dim)  # [N_target,num_kv_heads,head_dim]
        v_gen = v_gen_in.view(-1, self.gen_num_key_value_heads, self.head_dim)  # [N_target,num_kv_heads,head_dim]
        if torch.compiler.is_compiling():
            for head_split in (q_gen, k_gen, v_gen):
                torch._dynamo.mark_static(head_split, 1)
        q_gen = _apply_request_rms_norm(self.q_norm_moe_gen, q_gen, memory_value)  # [N_target,num_heads,head_dim]
        k_gen = _apply_request_rms_norm(self.k_norm_moe_gen, k_gen, memory_value)  # [N_target,num_kv_heads,head_dim]
        packed_cos, packed_sin = packed_position_embeddings
        q_gen_, k_gen_ = self._apply_rotary_pos_emb(
            q_gen,
            k_gen,
            get_gen_seq(packed_cos),
            get_gen_seq(packed_sin),
            unsqueeze_dim=1,
        )  # q_gen_: [N_target,num_heads,head_dim], k_gen_: [N_target,num_kv_heads,head_dim]
        empty_q_und = q_gen_.new_empty((0, self.num_attention_heads, self.head_dim))  # [0,num_heads,head_dim]
        empty_kv_und = k_gen_.new_empty((0, self.gen_num_key_value_heads, self.head_dim))  # [0,num_kv_heads,head_dim]
        packed_query_states = from_und_gen_splits(empty_q_und, q_gen_, pack)
        packed_key_states = from_und_gen_splits(empty_kv_und, k_gen_, pack)
        packed_value_states = from_und_gen_splits(empty_kv_und, v_gen, pack)
        packed_attn_output, kv_to_store = self.dispatch_attention_fn(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
            natten_metadata=None,
            memory_value=memory_value,
            packed_key_states_normalized=None,
        )
        if kv_to_store is not None:
            raise ValueError("Target-only teacher-forcing attention must not return K/V to store.")
        gen_seq = self.o_proj_moe_gen(get_gen_seq(packed_attn_output))  # [N_target,hidden_size]
        empty_und = gen_seq.new_empty((0, self.hidden_size))  # [0,hidden_size]
        return from_und_gen_splits(empty_und, gen_seq, pack), None

    def _prepare_generator_qkv(
        self,
        q: torch.Tensor,  # [N_gen,num_heads*head_dim]
        k: torch.Tensor,  # [N_gen,gen_kv_heads*head_dim]
        v: torch.Tensor,  # [N_gen,gen_kv_heads*head_dim]
        packed_position_embeddings: tuple[SequencePack, SequencePack],
        memory_value: MemoryValue | None = None,
        *,
        skip_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # q, k after QK norm and RoPE; v; each [N_gen,H,head_dim]
        """Split the generation tower's projections into heads, then QK-norm and rotate them.

        Shared by ``forward`` and ``forward_generator_with_text_kv`` so both build the generation
        queries and keys identically. ``skip_norm`` serves the ``und_only`` path, whose inputs are empty.
        """
        q = q.view(-1, self.num_attention_heads, self.head_dim)  # [N_gen,num_heads,head_dim]
        k = k.view(-1, self.gen_num_key_value_heads, self.head_dim)  # [N_gen,gen_kv_heads,head_dim]
        v = v.view(-1, self.gen_num_key_value_heads, self.head_dim)  # [N_gen,gen_kv_heads,head_dim]
        # Static head counts for Dynamo, for the reason given in ``forward``.
        if torch.compiler.is_compiling():
            for head_split in (q, k, v):
                torch._dynamo.mark_static(head_split, 1)
        if not skip_norm:
            q = _apply_request_rms_norm(self.q_norm_moe_gen, q, memory_value)  # [N_gen,num_heads,head_dim]
            k = _apply_request_rms_norm(self.k_norm_moe_gen, k, memory_value)  # [N_gen,gen_kv_heads,head_dim]
        packed_cos, packed_sin = packed_position_embeddings
        q, k = self._apply_rotary_pos_emb(
            q,
            k,
            get_gen_seq(packed_cos),
            get_gen_seq(packed_sin),
            unsqueeze_dim=1,
        )  # q: [N_gen,num_heads,head_dim], k: [N_gen,gen_kv_heads,head_dim]
        return q, k, v

    def forward_generator_with_text_kv(
        self,
        gen: torch.Tensor,  # [N_gen,hidden_size], after the generation input norm
        text_key: torch.Tensor,  # [N_und,num_kv_heads,head_dim], normalized and rotated
        text_value: torch.Tensor,  # [N_und,num_kv_heads,head_dim]
        pack: SequencePack,
        packed_position_embeddings: tuple[SequencePack, SequencePack],
    ) -> torch.Tensor:  # [N_gen,hidden_size]
        """Generation-tower attention over text K/V supplied by the caller instead of this layer's und tower.

        Lets a separately built reasoner (run elsewhere, possibly frozen) provide the text keys and values
        that the joint generation softmax attends over: the queries are this layer's generation queries,
        the keys and values per sample are ``[text ; generation]``, exactly as in the two-way ``forward``.
        The text rows of the packed attention, which this tower does not own, are not computed. The caller
        applies the text keys' position encoding. Packed two-way attention only: no memory, NATTEN or
        context parallelism.
        """
        q, k, v = self._prepare_generator_qkv(
            self.q_proj_moe_gen(gen),
            self.k_proj_moe_gen(gen),
            self.v_proj_moe_gen(gen),
            packed_position_embeddings,
        )  # [N_gen,num_heads,head_dim], [N_gen,gen_kv_heads,head_dim] x2
        if torch.compiler.is_compiling():
            for head_split in (text_key, text_value):
                torch._dynamo.mark_static(head_split, 1)
        # The pack's offsets describe its padded und stream, so text K/V of any other length (e.g. the
        # real tokens only) would leave the attention buffer shorter than the offsets and let a varlen
        # kernel read past its end. Checked while compiling too: the row counts are compared with each
        # other, never with a constant, so this guards the graph without specializing it on a length.
        expected_text_shape = (get_und_seq(pack).shape[0], self.num_key_value_heads, self.head_dim)
        if tuple(text_key.shape) != expected_text_shape or tuple(text_value.shape) != expected_text_shape:
            raise ValueError(
                "External text K/V must cover every und row of the pack, padding included, as "
                f"[N_und,num_kv_heads,head_dim]={expected_text_shape}; got text_key={tuple(text_key.shape)}, "
                f"text_value={tuple(text_value.shape)}."
            )
        if self.und_kv_repeat > 1:
            # The same GQA head grouping as ``forward``.
            text_key = text_key.repeat_interleave(self.und_kv_repeat, dim=1)  # [N_und,gen_kv_heads,head_dim]
            text_value = text_value.repeat_interleave(self.und_kv_repeat, dim=1)  # [N_und,gen_kv_heads,head_dim]
        _, query_offsets = get_full_only_seq(pack)
        output = two_way_generator_attention(
            q,
            query_offsets,
            pack["max_full_len"],
            from_und_gen_splits(text_key, k, pack),  # [N_und+N_gen,gen_kv_heads,head_dim]
            from_und_gen_splits(text_value, v, pack),  # [N_und+N_gen,gen_kv_heads,head_dim]
            use_varlen=_use_varlen(get_num_real_samples(pack), has_caption_offsets=False),
        )  # [N_gen,num_heads*head_dim]
        return self.o_proj_moe_gen(output)  # [N_gen,hidden_size]

    def forward(
        self,
        pack: SequencePack,
        attention_mask: AttentionMaskType,
        packed_position_embeddings: tuple[SequencePack, SequencePack],
        natten_metadata: dict | None = None,
        memory_value: MemoryValue | None = None,
    ) -> tuple[SequencePack, KVToStore | None]:
        """Forward pass with optional memory-augmented attention.

        When ``memory_value`` is provided, ``dispatch_attention_fn`` routes to
        the appropriate attention kernel (e.g. three-way KV-cache attention
        for training, or AR inference concat + dense attention).

        ``kv_to_store`` is produced when ``memory_value`` is present:
        ``(gen_k, gen_v, und_k, und_v)`` for the caller to write back via
        ``MemoryState.write_for_layer()``.  The tensors are passed with
        gradients attached; each ``MemoryState`` decides whether to detach
        (e.g. for truncated BPTT) or keep gradients (e.g. teacher forcing).

        Args:
            pack: Packed sequence with und/gen tokens
            attention_mask: Attention metadata (SplitInfo).
            packed_position_embeddings: RoPE embeddings (cos, sin)
            natten_metadata: Optional NATTEN metadata for neighborhood attention.
            memory_value: Optional read-only tensor container for memory-augmented attention.
        """

        if memory_value is not None and bool(getattr(memory_value, "target_only_no_text", False)):
            if natten_metadata is not None:
                raise ValueError("Target-only teacher forcing does not support context-parallel NATTEN metadata.")
            return self._forward_target_only_no_text(
                pack,
                attention_mask,
                packed_position_embeddings,
                memory_value,
            )

        und, gen = get_und_seq(pack), get_gen_seq(pack)
        skip_gen = getattr(memory_value, "und_only", False)
        # Skipping an empty training projection changes zero gradients to None,
        # which changes optimizer weight decay. Keep that shortcut inference-only.
        skip_und = (
            not self.training
            and not torch.is_grad_enabled()
            and getattr(memory_value, "frame_idx", 0) > 0
            and und.shape[0] == 0
        )
        text_cache = getattr(memory_value, "text_cache", None)
        projected_text = text_cache.projected if text_cache is not None else None
        cached_text = projected_text is not None

        if not skip_und and not skip_gen:
            # Preserve the established interleaved projection order. LoRA dropout
            # consumes RNG inside each projection, so regrouping the two towers
            # changes seeded training outputs and gradients even at equal weights.
            q_und_in = self.q_proj(und) if projected_text is None else projected_text[0].flatten(-2)
            q_gen_in = self.q_proj_moe_gen(gen)
            k_und_in = self.k_proj(und) if projected_text is None else projected_text[1].flatten(-2)
            k_gen_in = self.k_proj_moe_gen(gen)
            v_und_in = self.v_proj(und) if projected_text is None else projected_text[2].flatten(-2)
            v_gen_in = self.v_proj_moe_gen(gen)
            q_und = q_und_in.view(-1, self.num_attention_heads, self.head_dim)
            k_und = k_und_in.view(-1, self.num_key_value_heads, self.head_dim)
            v_und = v_und_in.view(-1, self.num_key_value_heads, self.head_dim)
        else:
            if skip_und:
                q_und = gen.new_empty((0, self.num_attention_heads, self.head_dim))
                k_und = gen.new_empty((0, self.num_key_value_heads, self.head_dim))
                v_und = gen.new_empty((0, self.num_key_value_heads, self.head_dim))
            elif projected_text is not None:
                q_und, k_und, v_und = projected_text
            else:
                q_und = self.q_proj(und).view(-1, self.num_attention_heads, self.head_dim)
                k_und = self.k_proj(und).view(-1, self.num_key_value_heads, self.head_dim)
                v_und = self.v_proj(und).view(-1, self.num_key_value_heads, self.head_dim)

            if skip_gen:
                q_gen_in = und.new_empty((0, self.num_attention_heads * self.head_dim))
                k_gen_in = und.new_empty((0, self.gen_num_key_value_heads * self.head_dim))
                v_gen_in = und.new_empty((0, self.gen_num_key_value_heads * self.head_dim))
            else:
                q_gen_in = self.q_proj_moe_gen(gen)
                k_gen_in = self.k_proj_moe_gen(gen)
                v_gen_in = self.v_proj_moe_gen(gen)

        # The sequence length is the only size that varies between steps, but Dynamo lifts the int
        # attributes of a module into SymInts, so the head counts reach the views above as symbols.
        # That breaks FlexAttention's Inductor lowering, which tests the Q:KV head ratio for a power
        # of two with ``ratio & (ratio - 1)`` and raises a TypeError on a symbolic ratio, and it
        # leaves the head count inside every index expression downstream instead of folding it away.
        # Specialise here, where the size is still a bare symbol: after the CP all-to-all it is
        # ``FloorDiv(head, cp_world_size)``, and marking a compound expression only guards its value
        # instead of folding the symbol away.
        if torch.compiler.is_compiling():
            for head_split in (q_und, k_und, v_und):
                torch._dynamo.mark_static(head_split, 1)

        if not cached_text and not skip_und:
            q_und = _apply_request_rms_norm(self.q_norm, q_und, memory_value)  # [N_und,num_heads,head_dim]
            k_und = _apply_request_rms_norm(self.k_norm, k_und, memory_value)  # [N_und,num_kv_heads,head_dim]

        packed_cos = packed_position_embeddings[0]
        packed_sin = packed_position_embeddings[1]

        if cached_text:
            q_und_, k_und_ = q_und, k_und  # each [N_und,H,D], already post-RoPE
        else:
            q_und_, k_und_ = self._apply_rotary_pos_emb(
                q_und,
                k_und,
                get_und_seq(packed_cos),
                get_und_seq(packed_sin),
                unsqueeze_dim=1,
            )  # q_und_: [N_und,num_heads,head_dim], k_und_: [N_und,num_kv_heads,head_dim]
            if text_cache is not None:
                text_cache.projected = (q_und_, k_und_, v_und)
        q_gen_, k_gen_, v_gen = self._prepare_generator_qkv(
            q_gen_in, k_gen_in, v_gen_in, packed_position_embeddings, memory_value, skip_norm=skip_gen
        )  # q_gen_: [N_gen,num_heads,head_dim], k_gen_, v_gen: [N_gen,gen_kv_heads,head_dim]

        if self.und_kv_repeat > 1:
            # Head j reads und KV head j // und_kv_repeat: the same GQA grouping the und tower
            # was trained with, so its attention output is unchanged.
            k_und_ = k_und_.repeat_interleave(self.und_kv_repeat, dim=1)  # [N_und,gen_kv_heads,head_dim]
            v_und = v_und.repeat_interleave(self.und_kv_repeat, dim=1)  # [N_und,gen_kv_heads,head_dim]

        packed_query_states_ = from_und_gen_splits(q_und_, q_gen_, pack)  # [N_und+N_gen,num_heads,head_dim]
        packed_key_states_ = from_und_gen_splits(k_und_, k_gen_, pack)  # [N_und+N_gen,num_kv_heads,head_dim]
        packed_value_states_ = from_und_gen_splits(v_und, v_gen, pack)  # [N_und+N_gen,num_kv_heads,head_dim]

        # Build a separate K pack where the und tokens are normalised for gen→und
        # cross-attention (fixes scale mismatch when qk_norm_for_diffusion=True but
        # qk_norm_for_text=False, i.e. the Nemotron-3 config).  The raw k_und_ is kept
        # in packed_key_states_ for the reasoner's own causal self-attention.
        if self.k_norm_und_for_gen is not None:
            if cached_text:
                assert text_cache is not None and text_cache.projected_normalized_k is not None
                k_und_for_gen_ = text_cache.projected_normalized_k  # [N_und,num_kv_heads,head_dim]
            else:
                k_und_normalized = self.k_norm_und_for_gen(k_und)  # [N_und,num_kv_heads,head_dim], RMSNorm before RoPE
                _, k_und_for_gen_ = self._apply_rotary_pos_emb(
                    q_und_,  # dummy q — already RoPE-applied, output discarded; only k is used
                    k_und_normalized,
                    get_und_seq(packed_cos),
                    get_und_seq(packed_sin),
                    unsqueeze_dim=1,
                )  # k_und_for_gen_: [N_und,num_kv_heads,head_dim]
                if text_cache is not None:
                    text_cache.projected_normalized_k = k_und_for_gen_
            if self.und_kv_repeat > 1:
                k_und_for_gen_ = k_und_for_gen_.repeat_interleave(self.und_kv_repeat, dim=1)
            packed_key_states_normalized_: SequencePack | None = from_und_gen_splits(k_und_for_gen_, k_gen_, pack)
        else:
            packed_key_states_normalized_ = None

        packed_attn_output, kv_to_store = self.dispatch_attention_fn(
            packed_query_states_,
            packed_key_states_,
            packed_value_states_,
            attention_mask,
            natten_metadata=natten_metadata,
            memory_value=memory_value,
            packed_key_states_normalized=packed_key_states_normalized_,
        )

        # Produce kv_to_store for MemoryState.write_for_layer() when the
        # dispatch didn't already provide one (e.g. standard or AR frame-0
        # non-CP paths).  CP dispatch returns local KV-head kv_to_store
        # directly, so kv_to_store is already non-None in that case.
        #
        # Gradient detach is NOT done here; each MemoryState.write_for_layer()
        # decides its own gradient policy (e.g. detach for truncated BPTT,
        # keep gradients for teacher forcing).
        if (
            memory_value is not None
            and kv_to_store is None
            and not bool(getattr(memory_value, "target_only_no_text", False))
        ):
            und_len = pack["_num_causal_tokens"]
            gen_len = 0 if skip_gen else pack["_num_full_tokens"]
            # When und K-norm is active, AR frame 1+ gen→und cross-attention uses
            # the normalised K, so cache k_und_for_gen_ (RMSNorm+RoPE applied) instead
            # of raw k_und_.  Without the norm, k_und_for_gen_ is not defined, so
            # fall back to k_und_.
            k_und_to_store = k_und_for_gen_ if self.k_norm_und_for_gen is not None else k_und_
            # Undo sample packing before cache writes: batch row i must keep sample i's history
            # across AR steps.  One construction for every batch size and no device->host sync
            # inside the compiled block: AR packs give every sample the same generation split, so
            # the gen rows are a view of the real prefix (B=1 included); prompt lengths come from
            # the memory state, which read them on the host at frame 0.  Unequal prompts are
            # zero-padded and ARMemoryState excludes the padding on reads.
            memory_batch_size = int(getattr(memory_value, "batch_size", 1))
            if gen_len % memory_batch_size:
                raise AssertionError(f"{gen_len} generation tokens do not split evenly over {memory_batch_size} rows")
            gen_lengths = (gen_len // memory_batch_size,) * memory_batch_size
            if und_len == 0:
                und_lengths = (0,) * memory_batch_size
            elif memory_batch_size == 1:
                und_lengths = (und_len,)
            else:
                und_lengths = tuple(memory_value.und_lens)
            kv_to_store = (
                _pad_packed_tokens_by_sample(k_gen_, gen_lengths, gen_len),  # [B,S_gen,H,D]
                _pad_packed_tokens_by_sample(v_gen, gen_lengths, gen_len),  # [B,S_gen,H,D]
                _pad_packed_tokens_by_sample(k_und_to_store, und_lengths, und_len),  # [B,S_und_max,H,D]
                _pad_packed_tokens_by_sample(v_und, und_lengths, und_len),  # [B,S_und_max,H,D]
            )

        # Attention compute is local-head under both sequence-sharded and
        # replicated attention I/O layouts.  The difference here is the output
        # layout returned to this module.  Replicated attention I/O returns only
        # this rank's local heads from AR frame 1+ attention:
        # gen [N_gen,H_local*D] and und [0,H_local*D].  We therefore apply the
        # matching o_proj input-column slice and all-reduce partial outputs back
        # to replicated hidden states.  The else path receives full attention
        # heads at this boundary, so regular o_proj applies:
        # und [N_und,H*D] -> [N_und,hidden_size],
        # gen [N_gen,H*D] -> [N_gen,hidden_size].
        if self._uses_replicated_attention_io_local_head_o_proj(memory_value):
            local_und_attn = get_und_seq(packed_attn_output)  # [0,H_local*D]
            local_gen_attn = get_gen_seq(packed_attn_output)  # [N_gen,H_local*D]
            und_seq, gen_seq = self.replicated_attention_io_projection(local_und_attn, local_gen_attn)
        else:
            if cached_text:
                assert text_cache is not None and text_cache.hidden_output is not None
                # The layer restores its cached final caption output; this value
                # only keeps the existing packed geometry during media execution.
                und_seq = text_cache.hidden_output  # [N_und,hidden_size]
            else:
                und_seq = (
                    get_gen_seq(pack).new_empty((0, self.hidden_size))
                    if skip_und
                    else self.o_proj(get_und_seq(packed_attn_output))
                )  # [N_und,hidden_size]
            gen_seq = (
                get_und_seq(pack).new_empty((0, self.hidden_size))
                if skip_gen
                else self.o_proj_moe_gen(get_gen_seq(packed_attn_output))
            )  # [N_gen,hidden_size]
        return from_und_gen_splits(und_seq, gen_seq, pack), kv_to_store  # [N_und+N_gen,hidden_size]

    def reasoner_forward(
        self,
        hidden_states: torch.Tensor,  # [B,T,hidden_size]
        cos: torch.Tensor,  # [B,T,head_dim]
        sin: torch.Tensor,  # [B,T,head_dim]
        cache: "ReasonerKVCachePort | None",  # noqa: F821 - concrete cache owner moves to inference
        layer_idx: int,
    ) -> torch.Tensor:
        """Run the reasoner (und) projections with a per-layer KV cache.

        Operates in standard ``[B, T, hidden_size] -> [B, T, hidden_size]``
        layout (rather than the factored sequence-packed layout used during
        training in :meth:`forward`) so it can drive a per-layer KV cache
        in a clean AR loop.

        All attention compute is dispatched through
        ``imaginaire.attention.attention`` (per repo policy) which expects the
        heads-last contiguous layout ``[B, S, H, D]`` and natively handles GQA
        (``H_KV != H``) — no manual head expansion is needed.

        Causal masking semantics:
            - Prefill (``T>1`` with empty cache): ``is_causal=True`` with
              ``CausalType.DontCare`` (``seq_q == seq_kv``).
            - Decode (``T==1`` with non-empty cache): ``is_causal=False``;
              the single query attends to all cached keys (it is always the
              rightmost position, so no masking is needed).

        Multi-token incremental prefill on top of an existing cache is not
        supported here — ``_impl_generate_reasoner_text`` never triggers it.
        """
        B, T, _ = hidden_states.shape
        H = self.num_attention_heads
        H_kv = self.num_key_value_heads
        D = self.head_dim

        q = self.q_proj(hidden_states).view(B, T, H, D)  # [B,T,num_heads,head_dim]
        k = self.k_proj(hidden_states).view(B, T, H_kv, D)  # [B,T,num_kv_heads,head_dim]
        v = self.v_proj(hidden_states).view(B, T, H_kv, D)  # [B,T,num_kv_heads,head_dim]

        # qk_norm_for_text=False -> q_norm/k_norm are nn.Identity().
        q = self.q_norm(q)
        k = self.k_norm(k)

        # ``apply_rotary_pos_emb`` uses ``unsqueeze_dim`` to broadcast cos/sin
        # over the heads.  q/k are [B, T, n_heads, head_dim] so ``unsqueeze_dim=2``.
        q, k = self._apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
        # q: [B,T,num_heads,head_dim], k: [B,T,num_kv_heads,head_dim]

        # The KV cache stores tensors in the same BSHD layout that
        # ``imaginaire.attention.attention`` expects, with the seq dim at axis 1.
        if cache is not None:
            k_full, v_full = cache.update(layer_idx, k, v)
        else:
            k_full, v_full = k, v
        # k_full / v_full: [B, T_total, num_kv_heads, head_dim]

        # is_causal must only be True when seq_q == seq_kv (prefill).  For
        # decode (T=1, T_total > 1) the single query at the rightmost position
        # attends to every cached key without any mask.
        is_causal = T > 1 and k_full.shape[1] == T

        out = imaginaire_attention(
            query=q,  # [B,T,num_heads,head_dim]
            key=k_full,  # [B,T_total,num_kv_heads,head_dim]
            value=v_full,  # [B,T_total,num_kv_heads,head_dim]
            is_causal=is_causal,
            causal_type=CausalType.DontCare if is_causal else None,
            scale=self.scaling,
        )  # [B,T,num_heads,head_dim] (return_lse=False -> single Tensor)

        return self.o_proj(out.reshape(B, T, H * D))  # type: ignore[union-attr]  # [B,T,hidden_size]


def _run_mlp(
    mlp: torch.nn.Module,
    input: torch.Tensor,  # [N,hidden_size]
    token_mask: torch.Tensor | None,  # [N]
    sample_ids: torch.Tensor | None = None,  # [N]
    num_samples: int | None = None,
) -> tuple[torch.Tensor, LBLMetadata | None]:
    """Run an MLP block and normalize the return shape across dense / MoE.

    ``Qwen3VLMoeTextSparseMoeBlock`` returns ``(Tensor, LBLMetadata)`` so the
    caller can aggregate the load-balancing-loss metadata across layers; every
    other MLP block (dense ``*MLP``) returns just the output tensor.  This
    helper unifies both into a single ``(output, lbl_metadata_or_None)`` shape
    so the decoder layers and the reasoner-tower forward don't need to branch
    on the MLP type.

    ``token_mask`` marks which rows of ``input`` are real tokens rather than trailing
    padding. Only the MoE block has routing statistics for padding to distort; a dense
    MLP is row-wise, so it takes the padded rows as they come.
    """
    if sample_ids is not None:
        assert sample_ids.shape == (input.shape[0],)
    if isinstance(mlp, Qwen3VLMoeTextSparseMoeBlock):
        (
            output_tensor,
            lbl_metadata,
        ) = mlp(
            input,
            token_mask=token_mask,
            sample_ids=sample_ids,
            num_samples=num_samples,
        )
    else:
        if token_mask is not None:
            # A dense MLP has no statistics to protect, but zeroing the padding rows still keeps a
            # non-finite value left there by an upstream masked attention out of its weight
            # gradients, which the rows would otherwise reach now that they are no longer sliced off.
            input = torch.where(token_mask.unsqueeze(1), input, input.new_zeros(()))
        output_tensor = mlp(input)
        lbl_metadata = None
    return output_tensor, lbl_metadata


def _get_local_sample_ids(pack: SequencePack, pathway: str) -> tuple[torch.Tensor, int]:
    """Return per-token sample IDs and the LBL bucket count for a packed pathway.

    The count comes from the pad-segment offsets rather than the plain ``sample_offsets``, and is
    therefore one *more* than the number of real samples: it counts the padded layout's segments,
    the ``N`` real ones plus the trailing pad segment. Both are read for their length only -- the
    offset values describe the unsharded stream and are stale on a context-parallel local shard
    (which is why :func:`get_causal_seq` refuses them there), but the segment count they
    encode is the same on every rank.

    That extra bucket is what keeps this compile-friendly. ``compute_sample_lbl_stats`` sizes
    tensors by this count, and ``sample_offsets.shape[0] - 1`` is 1 for a pack holding a single
    sample -- a size-1 dim, which PyTorch always specializes to a constant, in turn pinning
    ``sample_offsets.shape[0]`` itself to 2, so the block recompiles once a later pack holds more
    samples. Reading the
    pad-segment length instead makes the count ``N + 1``, which is never 0 or 1, so nothing
    downstream specializes and the block compiles once for every pack shape.

    The extra bucket stays empty and costs nothing: padding tokens carry sample id ``N`` from the
    packer, but ``Qwen3VLMoeTextSparseMoeBlock.forward`` re-routes every masked row to bucket
    ``num_samples`` (= ``N + 1``), which ``compute_sample_lbl_stats`` discards as its sentinel. So
    bucket ``N`` receives no tokens, and ``compute_load_balancing_loss`` drops it through the
    ``valid_samples = sample_num_tokens > 0`` mask it already applies to zero-token CP shards.

    Asserted rather than silently falling back to ``sample_offsets``: the fallback would restore
    the specialization above on exactly the packs that took it, and a fallback branch keyed on a
    pack field is itself a recompile source. Every config that enables sample LBL today packs one
    causal and one full split per sample, which is what makes the pad segment present (see
    ``sequence_pack_from_packed_sequence``); a layout that breaks that pairing has to decide what
    its LBL buckets mean before it can run this loss.
    """
    assert pathway in ("und", "gen")
    sample_ids_key = "_causal_sample_ids" if pathway == "und" else "_full_only_sample_ids"
    sample_ids = pack[sample_ids_key]  # [N_pathway]
    if not has_pad_segment(pack):
        raise ValueError(
            "Sample LBL needs the pack's pad segment, which only exists when every sample "
            "contributes both a causal and a full split. This pack carries none, so it cannot be one "
            "of the two-way layouts sample LBL is defined for."
        )
    num_samples = pack["sample_offsets"].shape[0] - 1  # N real samples + 1 pad segment
    return sample_ids, num_samples


class MoTDecoderLayer(nn.Module):
    """
    Unified MoT (Mixture of Transformers) decoder layer.
    Features dual-pathway attention for understanding vs generation.

    This is used for both Dense and MoE models.
    """

    def __init__(
        self,
        config: Qwen3VLTextConfig | Qwen3VLMoeTextConfig | Nemotron3DenseVLTextConfig,
        *,
        layer_idx: int,
        layer_types: LayerTypes,
        qk_norm_for_text: bool,
        qk_norm_for_diffusion: bool,
        use_und_k_norm_for_gen: bool = False,
        gen_noisy_gating: bool = False,
        gen_cosine_router_config: CosineRouterConfig | None = None,
        gen_aux_loss_free_load_balancing_config: AuxLossFreeLoadBalancingConfig | None = None,
        lbl_config: LBLConfig | None = None,
        gen_moe_shared_expert: bool = False,
        gen_moe_shared_expert_intermediate_scale: int = 1,
        gen_moe_top_k: int | None = None,
        include_und_pathway: bool = True,
        include_gen_pathway: bool = True,
        gen_num_key_value_heads: int | None = None,
        gen_kv_delta_rank: int | None = None,
        gen_kv_delta_lambda: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.include_gen_pathway = include_gen_pathway
        self.self_attn = PackedAttentionMoT(
            config,
            layer_types=layer_types,
            layer_idx=layer_idx,
            qk_norm_for_text=qk_norm_for_text,
            qk_norm_for_diffusion=qk_norm_for_diffusion,
            use_und_k_norm_for_gen=use_und_k_norm_for_gen,
            include_und_pathway=include_und_pathway,
            include_gen_pathway=include_gen_pathway,
            gen_num_key_value_heads=gen_num_key_value_heads,
            gen_kv_delta_rank=gen_kv_delta_rank,
            gen_kv_delta_lambda=gen_kv_delta_lambda,
        )

        if (
            hasattr(config, "mlp_only_layers")
            and (layer_idx not in config.mlp_only_layers)
            and (config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0)
        ):
            if include_und_pathway:
                self.mlp = Qwen3VLMoeTextSparseMoeBlock(config)
            if include_gen_pathway:
                # Noisy gating, the cosine router, aux-loss-free load balancing,
                # the shared expert, and the top-k override are gen-tower only.
                self.mlp_moe_gen = Qwen3VLMoeTextSparseMoeBlock(
                    config,
                    noisy_gating=gen_noisy_gating,
                    cosine_router_config=gen_cosine_router_config,
                    aux_loss_free_load_balancing_config=gen_aux_loss_free_load_balancing_config,
                    enable_shared_expert=gen_moe_shared_expert,
                    shared_expert_intermediate_scale=gen_moe_shared_expert_intermediate_scale,
                    top_k=gen_moe_top_k,
                )
        else:
            if include_und_pathway:
                self.mlp = layer_types.mlp(config)
            if include_gen_pathway:
                self.mlp_moe_gen = layer_types.mlp(config)

        # Each ``*_moe_gen`` norm stays registered next to its und counterpart so the
        # module (and therefore state-dict) order is byte-for-byte the previous one
        # whenever the generation pathway is built.
        if include_und_pathway:
            self.input_layernorm = layer_types.rms_norm(config.hidden_size, eps=config.rms_norm_eps)
        if include_gen_pathway:
            self.input_layernorm_moe_gen = layer_types.rms_norm(config.hidden_size, eps=config.rms_norm_eps)
        if include_und_pathway:
            self.post_attention_layernorm = layer_types.rms_norm(config.hidden_size, eps=config.rms_norm_eps)
        if include_gen_pathway:
            self.post_attention_layernorm_moe_gen = layer_types.rms_norm(config.hidden_size, eps=config.rms_norm_eps)
        self.lbl_config: LBLConfig = lbl_config or LBLConfig()

        # Resolve the two sample-LBL predicates here rather than in ``forward``. When sample LBL is
        # on, ``omni_mot_model`` passes ``self.config.lbl`` straight through, which is an OmegaConf
        # ``DictConfig`` rather than an ``LBLConfig`` -- and ``forward`` is both compiled and
        # activation-checkpointed. Dynamo traces into ``DictConfig.__getattr__``, whose internals
        # raise, and OmegaConf's error formatter then reaches ``re.Pattern.sub`` with a callable
        # argument, which Dynamo cannot trace ("constant-like method call with non-constant args").
        # These are plain bools, so the compiled forward branches on a constant instead.
        self._sample_lbl_und: bool = self.lbl_config.method == "sample" and self.lbl_config.coeff_und is not None
        self._sample_lbl_gen: bool = self.lbl_config.method == "sample" and self.lbl_config.coeff_gen is not None

    def _normalize_generator_input(
        self, pack: SequencePack, memory_value: MemoryValue | None = None
    ) -> torch.Tensor:  # [N_gen,hidden_size]
        """Input norm of the generation rows; shared with layers that run only the generation tower."""
        return _apply_request_rms_norm(self.input_layernorm_moe_gen, get_gen_seq(pack), memory_value)

    def _forward_generator_mlp(
        self,
        residual: torch.Tensor,  # [N_gen,hidden_size], generation rows after attention and its residual
        pack: SequencePack,
        gen_len: int,
        memory_value: MemoryValue | None = None,
    ) -> tuple[torch.Tensor, LBLMetadata | None]:  # [N_gen,hidden_size], gen LBL metadata or None
        """Post-attention norm, generation MLP and residual; shared with layers that run only the generation tower."""
        ln_out_gen = _apply_request_rms_norm(
            self.post_attention_layernorm_moe_gen, residual, memory_value
        )  # [N_gen,hidden_size]
        # Padding rows are masked for the same reason as the und rows in ``forward``.
        gen_token_mask = _real_token_mask(ln_out_gen.shape[0], gen_len, ln_out_gen.device)  # [N_gen]
        gen_sample_ids, gen_num_samples = _get_local_sample_ids(pack, "gen") if self._sample_lbl_gen else (None, None)
        mlp_out_gen, lbl_metadata_gen = _run_mlp(
            self.mlp_moe_gen,
            ln_out_gen,
            gen_token_mask,
            sample_ids=gen_sample_ids,
            num_samples=gen_num_samples,
        )
        # mlp_out_gen: [N_gen,hidden_size], zero on the padding rows
        return residual + mlp_out_gen, lbl_metadata_gen  # [N_gen,hidden_size]

    def forward(
        self,
        input: SequencePack,
        attention_mask,
        packed_position_embeddings: tuple[SequencePack, SequencePack],
        natten_metadata: dict | None = None,
        memory_value: MemoryValue | None = None,
        gen_only: bool = False,
    ) -> tuple[SequencePack, dict[str, LBLMetadata], KVToStore | None]:
        """Forward pass with MoT routing and optional memory-augmented attention.

        Returns a 3-tuple: ``(hidden_states, lbl_metadata_dict, kv_to_store)``.
        ``kv_to_store`` is non-None when ``memory_value`` is provided,
        containing ``(gen_k, gen_v, und_k, und_v)`` to be written back by
        ``MemoryState.write_for_layer()`` outside the ``torch.compile``
        boundary.

        Args:
            input: Packed sequence with und/gen tokens
            attention_mask: Attention mask
            packed_position_embeddings: RoPE embeddings (cos, sin)
            natten_metadata: Optional NATTEN metadata for neighborhood attention.
            memory_value: Read-only tensor container from MemoryState.read_for_layer().
            gen_only: When True, skip the understanding pathway (und K/V come from cache).
                Target-only teacher forcing also slices away control GEN rows
                before every decoder operation and restores the full layout on return.
        """
        if getattr(memory_value, "und_only", False):
            und = get_und_seq(input)
            normalized = self.input_layernorm(und)
            und_pack = from_und_gen_splits(normalized, normalized.new_empty((0, normalized.shape[-1])), input)
            cos, sin = packed_position_embeddings
            positions = (
                from_und_gen_splits(get_und_seq(cos), get_gen_seq(cos)[:0], cos),
                from_und_gen_splits(get_und_seq(sin), get_gen_seq(sin)[:0], sin),
            )
            attn_out, kv_to_store = self.self_attn(
                und_pack,
                attention_mask,
                positions,
                memory_value=memory_value,
            )
            residual = und + get_und_seq(attn_out)
            normalized = self.post_attention_layernorm(residual)
            token_mask = _real_token_mask(normalized.shape[0], input["_num_causal_tokens"], normalized.device)
            mlp_out, metadata = _run_mlp(self.mlp, normalized, token_mask)
            return (
                from_und_gen_splits(residual + mlp_out, get_gen_seq(input), input),
                {"und": metadata} if metadata is not None else {},
                kv_to_store,
            )

        target_only_no_text = gen_only and bool(getattr(memory_value, "target_only_no_text", False))
        text_cache = getattr(memory_value, "text_cache", None)
        cached_text = text_cache is not None and text_cache.hidden_output is not None
        layer_input = input
        layer_position_embeddings = packed_position_embeddings
        target_start = 0
        target_end = 0
        if target_only_no_text:
            if natten_metadata is not None:
                raise ValueError("Target-only teacher forcing does not support context-parallel NATTEN metadata.")
            if self._sample_lbl_und or self._sample_lbl_gen:
                raise ValueError("Target-only teacher forcing does not support sample load-balancing metadata.")
            if isinstance(self.mlp, Qwen3VLMoeTextSparseMoeBlock) or isinstance(
                self.mlp_moe_gen, Qwen3VLMoeTextSparseMoeBlock
            ):
                raise ValueError("Target-only teacher forcing currently supports dense decoder MLPs only.")
            target_start = int(getattr(memory_value, "target_gen_start", 0))
            target_length = int(getattr(memory_value, "target_gen_length", 0))
            target_end = target_start + target_length
            full_gen_input = get_gen_seq(input)  # [N_gen,hidden_size]
            full_gen_real_tokens = int(input["_num_full_tokens"])
            if full_gen_real_tokens != target_end:
                raise ValueError(
                    "Target-only teacher forcing requires the real GEN stream to end at the target range; "
                    f"range ends at {target_end}, but the pack reports {full_gen_real_tokens} real rows."
                )
            if target_start < 0 or target_length <= 0 or target_end > full_gen_input.shape[0]:
                raise ValueError(
                    "Target-only teacher forcing received an invalid GEN range "
                    f"[{target_start}, {target_end}) for {full_gen_input.shape[0]} rows."
                )
            target_gen_input = full_gen_input[target_start:target_end]  # [N_target,hidden_size]
            empty_und_input = target_gen_input.new_empty((0, target_gen_input.shape[-1]))  # [0,hidden_size]
            layer_input = from_und_gen_splits(empty_und_input, target_gen_input, input)
            layer_input["_num_causal_tokens"] = 0
            layer_input["_num_full_tokens"] = target_length
            if "_causal_sample_ids" in layer_input:
                layer_input["_causal_sample_ids"] = layer_input["_causal_sample_ids"][:0]  # [0]
            if "_full_only_sample_ids" in layer_input:
                layer_input["_full_only_sample_ids"] = layer_input["_full_only_sample_ids"][
                    target_start:target_end
                ]  # [N_target]

            full_cos, full_sin = packed_position_embeddings
            target_cos = get_gen_seq(full_cos)[target_start:target_end]  # [N_target,head_dim]
            target_sin = get_gen_seq(full_sin)[target_start:target_end]  # [N_target,head_dim]
            empty_und_cos = target_cos.new_empty((0, target_cos.shape[-1]))  # [0,head_dim]
            empty_und_sin = target_sin.new_empty((0, target_sin.shape[-1]))  # [0,head_dim]
            layer_position_embeddings = (
                from_und_gen_splits(empty_und_cos, target_cos, full_cos),
                from_und_gen_splits(empty_und_sin, target_sin, full_sin),
            )

        # Pre-Attention layernorm
        if gen_only or cached_text:
            norm_und = get_und_seq(layer_input)  # [N_und,hidden_size], empty in target-only mode
        else:
            norm_und = _apply_request_rms_norm(
                self.input_layernorm, get_und_seq(layer_input), memory_value
            )  # [N_und,hidden_size]
        pack_norm_out = from_und_gen_splits(
            norm_und,
            self._normalize_generator_input(layer_input, memory_value),  # [N_gen,hidden_size]
            layer_input,
        )  # [N_und+N_gen,hidden_size]

        # Self Attention + Residual
        kv_to_store: KVToStore | None = None
        if gen_only:
            assert natten_metadata is None
            # gen_only: skip und, compute gen tokens only (und K/V come from cache)
            _gen_norm = get_gen_seq(pack_norm_out)
            gen_pack = from_und_gen_splits(
                _gen_norm.new_empty(0, _gen_norm.shape[-1]),
                _gen_norm,
                pack_norm_out,
            )

            # Build position embeddings whose und length matches gen_pack's
            # und length (always 0).  Required when the outer pack carries
            # a padded causal_seq (``pad_for_cuda_graphs=True``): without
            # this, the und RoPE inside ``PackedAttentionMoT.forward``
            # would broadcast cos/sin of shape ``(MAX_CAUSAL_LEN, head_dim)``
            # onto a length-0 ``q_und`` / ``k_und`` and crash.  When the
            # outer pack is unpadded (eager AR path), the und cos/sin
            # already have length 0 and this slice is a no-op.
            _cos, _sin = layer_position_embeddings
            _empty_cos_und = get_und_seq(_cos)[:0]
            _empty_sin_und = get_und_seq(_sin)[:0]
            gen_position_embeddings = (
                from_und_gen_splits(_empty_cos_und, get_gen_seq(_cos), _cos),
                from_und_gen_splits(_empty_sin_und, get_gen_seq(_sin), _sin),
            )

            pack_attn_out, kv_to_store = self.self_attn(
                gen_pack,
                attention_mask,
                gen_position_embeddings,
                natten_metadata=natten_metadata,
                memory_value=memory_value,
            )
            gen_attn_out = get_gen_seq(pack_attn_out)
            # No residual_und here: the gen_only MLP branch below builds its own
            # length-0 und sequence for ``mlp_out_und_seq``; carrying one through
            # this branch is dead code.
            residual_gen = get_gen_seq(layer_input) + gen_attn_out
        else:
            # STANDARD PATH: Process both und and gen tokens
            pack_attn_out, kv_to_store = self.self_attn(
                pack_norm_out,
                attention_mask,
                layer_position_embeddings,
                natten_metadata=natten_metadata,
                memory_value=memory_value,
            )
            residual_und = get_und_seq(layer_input) + get_und_seq(pack_attn_out)  # [N_und,hidden_size]
            residual_gen = get_gen_seq(layer_input) + get_gen_seq(pack_attn_out)  # [N_gen,hidden_size]

        # Pre-MLP layernorm and processing
        lbl_metadata_dict: dict[str, LBLMetadata] = dict()
        und_len, gen_len = get_num_real_tokens(pack_attn_out)
        if gen_only:
            # gen_only: skip und, compute gen tokens only (with the gen residual)
            mlp_out_und_seq = residual_gen.new_empty(0, residual_gen.shape[-1])
            mlp_out_gen_seq, lbl_metadata_gen = self._forward_generator_mlp(
                residual_gen, layer_input, gen_len, memory_value
            )  # [N_gen,hidden_size]

            # Build metadata dict (no und metadata in optimized path)
            if lbl_metadata_gen is not None:
                lbl_metadata_dict["gen"] = lbl_metadata_gen
        else:
            # STANDARD PATH: Process both und and gen tokens
            ln_out_und = (
                residual_und
                if cached_text
                else _apply_request_rms_norm(self.post_attention_layernorm, residual_und, memory_value)
            )  # [N_und,hidden_size]

            # MASK MLP PADDING ===============

            #       artificial expert inbalance due to routing padding tokens.
            und_token_mask = _real_token_mask(ln_out_und.shape[0], und_len, ln_out_und.device)  # [N_und]

            und_sample_ids = None
            und_num_samples = None
            if self._sample_lbl_und:
                und_sample_ids, und_num_samples = _get_local_sample_ids(layer_input, "und")

            if cached_text:
                mlp_out_und, lbl_metadata_und = ln_out_und, None  # [N_und,hidden_size], unused caption residual
            else:
                mlp_out_und, lbl_metadata_und = _run_mlp(
                    self.mlp,
                    ln_out_und,
                    und_token_mask,
                    sample_ids=und_sample_ids,
                    num_samples=und_num_samples,
                )
            # mlp_out_und: [N_und,hidden_size], zero on the padding rows
            mlp_out_gen_seq, lbl_metadata_gen = self._forward_generator_mlp(
                residual_gen, layer_input, gen_len, memory_value
            )  # [N_gen,hidden_size], with the gen residual

            if lbl_metadata_und is not None:
                lbl_metadata_dict["und"] = lbl_metadata_und
            if lbl_metadata_gen is not None:
                lbl_metadata_dict["gen"] = lbl_metadata_gen

            if cached_text:
                assert text_cache is not None and text_cache.hidden_output is not None
                mlp_out_und_seq = text_cache.hidden_output  # [N_und,hidden_size]
            else:
                mlp_out_und_seq = residual_und + mlp_out_und  # [N_und,hidden_size]
                if text_cache is not None:
                    text_cache.hidden_output = mlp_out_und_seq

        layer_output = from_und_gen_splits(mlp_out_und_seq, mlp_out_gen_seq, layer_input)
        if target_only_no_text:
            full_gen_len = get_gen_seq(input).shape[0]
            restored_gen = F.pad(  # [N_gen,hidden_size]
                get_gen_seq(layer_output),
                (0, 0, target_start, full_gen_len - target_end),
            )
            restored_und = get_und_seq(input).new_zeros(get_und_seq(input).shape)  # [N_und,hidden_size]
            layer_output = from_und_gen_splits(restored_und, restored_gen, input)
        return layer_output, lbl_metadata_dict, kv_to_store

    def reasoner_forward(
        self,
        hidden_states: torch.Tensor,  # [B,T,hidden_size]
        cos: torch.Tensor,  # [B,T,head_dim]
        sin: torch.Tensor,  # [B,T,head_dim]
        cache: "ReasonerKVCachePort | None",  # noqa: F821 - concrete cache owner moves to inference
        layer_idx: int,
    ) -> torch.Tensor:
        """Run this decoder layer through the reasoner (und) pathway only.

        Skips the ``*_moe_gen`` sub-modules — the dual-pathway training
        :meth:`forward` runs both und and gen towers, but autoregressive
        text decoding only needs und.  Called by
        :func:`_impl_reasoner_forward` (which iterates over
        ``model.layers`` in the AR loop).

        FSDP2 note: under ``data_parallel_shard_degree > 1`` each decoder
        layer is its own FSDP unit (see
        ``parallelize_unified_mot.apply_fsdp``) and its parameters live
        as ``DTensor`` shards until the layer's pre-forward hook
        materializes them.  This method is registered as a
        forward-equivalent via ``register_fsdp_forward_method`` in
        :func:`parallelize_unified_mot.apply_fsdp` so the layer's
        pre-forward unshard / post-forward reshard hooks fire here
        exactly as they would for :meth:`forward`, even though we call
        sub-modules (``input_layernorm`` / ``self_attn`` / ``mlp``)
        directly — without that registration,
        ``layer.input_layernorm.weight`` et al. stay sharded and
        ``self.weight * hidden_states`` raises ``RuntimeError:
        aten.mul.Tensor: got mixed torch.Tensor and DTensor``.  In
        single-rank settings the registration is a no-op and this
        method just runs the und pathway directly.
        """
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        attn_out = self.self_attn.reasoner_forward(h, cos, sin, cache, layer_idx)
        hidden = residual + attn_out  # [B,T,hidden_size]

        residual = hidden
        h = self.post_attention_layernorm(hidden)

        # ``_run_mlp`` transparently handles both dense MLPs (returns Tensor)
        # and ``Qwen3VLMoeTextSparseMoeBlock`` (returns ``(Tensor, LBLMetadata)``).
        # The MoE block expects flat ``[N, hidden_size]`` input, so we flatten and
        # reshape back.  In inference we discard the LBL metadata.
        # No token mask: this path runs one dense reasoner batch, whose rows are all real.
        B, T, H = h.shape
        mlp_out, _ = _run_mlp(self.mlp, h.reshape(B * T, H), None)  # [B*T,hidden_size]
        mlp_out = mlp_out.view(B, T, H)
        return residual + mlp_out  # [B,T,hidden_size]


def _impl_init(
    self,
    config: Qwen3VLTextConfig | Qwen3VLMoeTextConfig | Nemotron3DenseVLTextConfig,
    *,
    layer_types: LayerTypes,
    qk_norm_for_text: bool,
    qk_norm_for_diffusion: bool,
    use_und_k_norm_for_gen: bool = False,
    gen_noisy_gating: bool = False,
    gen_cosine_router_config: CosineRouterConfig | None = None,
    gen_aux_loss_free_load_balancing_config: AuxLossFreeLoadBalancingConfig | None = None,
    lbl_config: LBLConfig | None = None,
    gen_moe_shared_expert: bool = False,
    gen_moe_shared_expert_intermediate_scale: int = 1,
    gen_moe_top_k: int | None = None,
    include_gen_pathway: bool = True,
    gen_num_key_value_heads: int | None = None,
    gen_kv_delta_rank: int | None = None,
    gen_kv_delta_lambda: float = 1.0,
    decoder_layer_factory: Callable[..., MoTDecoderLayer] = MoTDecoderLayer,
) -> None:
    """Shared initialization for MoT text models.

    Used by ``Qwen3VLTextModel``, ``Qwen3VLMoeTextModel``, and
    ``Nemotron3DenseVLTextModel``.  Sub-layer classes (MLP, RMSNorm,
    rotary embedding) are dispatched through ``layer_types``.
    """
    self.padding_idx = getattr(config, "pad_token_id", None)
    self.vocab_size = config.vocab_size
    # Read back by ``_impl_forward``'s guard: the joint generation forward cannot
    # run on a model built without the generation tower.
    self.include_gen_pathway = include_gen_pathway

    self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)

    self.layers = nn.ModuleList()
    for layer_idx in range(config.num_hidden_layers):
        self.layers.append(
            decoder_layer_factory(
                config=config,
                layer_types=layer_types,
                layer_idx=layer_idx,
                qk_norm_for_text=qk_norm_for_text,
                qk_norm_for_diffusion=qk_norm_for_diffusion,
                use_und_k_norm_for_gen=use_und_k_norm_for_gen,
                gen_noisy_gating=gen_noisy_gating,
                gen_cosine_router_config=gen_cosine_router_config,
                gen_aux_loss_free_load_balancing_config=gen_aux_loss_free_load_balancing_config,
                lbl_config=lbl_config,
                gen_moe_shared_expert=gen_moe_shared_expert,
                gen_moe_shared_expert_intermediate_scale=gen_moe_shared_expert_intermediate_scale,
                gen_moe_top_k=gen_moe_top_k,
                include_gen_pathway=include_gen_pathway,
                gen_num_key_value_heads=gen_num_key_value_heads,
                gen_kv_delta_rank=gen_kv_delta_rank,
                gen_kv_delta_lambda=gen_kv_delta_lambda,
            )
        )

    # Reasoner-pathway final norm.
    self.norm = layer_types.rms_norm(config.hidden_size, eps=config.rms_norm_eps)
    if include_gen_pathway:
        # Generation-pathway final norm (parallel to ``self.norm``).
        self.norm_moe_gen = layer_types.rms_norm(config.hidden_size, eps=config.rms_norm_eps)

    # Rotary embedding (text-only optimized)
    self.rotary_emb = layer_types.rotary_embedding(config)

    # ``post_init`` is provided by each subclass's PreTrainedModel base
    # (Qwen3VL / Qwen3VLMoe / Nemotron3DenseVL).
    self.post_init()


def _impl_forward(
    self,
    pack: SequencePack,
    attention_mask,
    position_ids: torch.Tensor,
    natten_metadata_list: list | None = None,
    memory: MemoryState | None = None,
    decoder_layer_kwargs: Mapping[str, Any] | None = None,
) -> tuple[SequencePack, dict[str, LBLMetadata]]:
    """Shared forward pass for MoT text models.

    Used by ``Qwen3VLTextModel``, ``Qwen3VLMoeTextModel``, and
    ``Nemotron3DenseVLTextModel``.

    Args:
        pack: Packed sequence with und/gen tokens.
        attention_mask: Attention metadata (SplitInfo).
        position_ids: Position IDs (1D ``[N]`` for standard RoPE or 2D
            ``[3, N]`` for mrope).
        natten_metadata_list: Optional per-layer NATTEN metadata.
        memory: Optional ``MemoryState`` for persistent memory across
            forward passes.
        decoder_layer_kwargs: Extra inputs shared by every decoder layer.
    """

    # The joint forward drives both towers, so it cannot run on a model built
    # without the generation pathway.  Reasoner-only decoding goes through
    # ``_impl_reasoner_forward`` instead and is unaffected.
    assert getattr(self, "include_gen_pathway", True), (
        "The joint generation forward requires the MoT generation pathway, but this model was "
        "built with include_gen_pathway=False (reasoner-only). Drop the "
        "model.config.vlm_config.model_instance.config.include_gen_pathway=false override."
    )

    # Keep layer selection outside the compiled decoder. Each checkpointed layer
    # needs its own immutable scalar input when backward recomputes its forward.
    scales = None
    if "gen_text_value_scales" in pack:
        pack = dict(pack)
        scales = pack.pop("gen_text_value_scales").unbind()

    # Create position embeddings (Qwen3 style) - squeeze once at model level
    # tensor below is only used for its dtype and device
    _meta_tensor = get_gen_seq(pack)  # [S_gen,D]
    device = _meta_tensor.device
    if memory is not None:
        memory.init(pack, device)

    cos, sin = self.rotary_emb(
        _meta_tensor,
        position_ids=position_ids.unsqueeze(0) if position_ids.ndim == 1 else position_ids.unsqueeze(1),
    )  # if ndim == 2, the mrope position_ids is (3, seq_len); inject the batch dim in the
    # middle to get (3, 1, seq_len) so the rotary_emb's mrope branch broadcasts correctly.
    # In both branches Qwen3VLTextRotaryEmbedding.apply_interleaved_mrope collapses the
    # T/H/W axis, so cos / sin always come back as [1, N, head_dim].
    cos = cos.squeeze(0)  # [N,head_dim]
    sin = sin.squeeze(0)  # [N,head_dim]
    position_embeddings = (
        from_all_seq(cos, pack),
        from_all_seq(sin, pack),
    )
    # Tracking the load balancing loss across all layers. For dense models, lbl_metadata_all
    # will be a dictionary with empty lists for each pathway. For MoE models, the lists
    # for each pathway will be populated with the load balancing loss metadata for each layer.
    lbl_metadata_all: dict[str, list[LBLMetadata]] = dict(und=[], gen=[])

    hidden_states = pack

    # Derive gen_only once (outside compile) if using MemoryState
    memory_gen_only = memory.is_gen_only() if memory is not None else False

    layer_kwargs = {} if decoder_layer_kwargs is None else decoder_layer_kwargs
    for i, decoder_layer in enumerate(self.layers):
        # MemoryState: produce read-only MemoryValue for this layer (outside compile)
        memory_value = memory.read_for_layer(i) if memory is not None else None
        text_cache_layers = getattr(attention_mask, "ar_text_cache_layers", None)
        if text_cache_layers is not None:
            assert memory_value is not None
            memory_value.text_cache = text_cache_layers[i]

        hidden_states, lbl_metadata_dict, kv_to_store = decoder_layer(
            dict(hidden_states, gen_text_value_scale=scales[i]) if scales is not None else hidden_states,
            attention_mask,
            position_embeddings,
            natten_metadata=None if natten_metadata_list is None else natten_metadata_list[i],
            memory_value=memory_value,
            gen_only=memory_gen_only,
            **layer_kwargs,
        )

        # MemoryState: store K/V produced by this layer (outside compile)
        if kv_to_store is not None and memory is not None:
            memory.write_for_layer(i, kv_to_store)

        for pathway, lbl_metadata in lbl_metadata_dict.items():
            lbl_metadata_all[pathway].append(lbl_metadata)

    # Dense models produce no metadata. MoE models produce one stacked entry per pathway.
    final_lbl_metadata = _stack_lbl_metadata(lbl_metadata_all)

    hidden_states_out = zeros_like(hidden_states)
    if scales is not None:
        hidden_states_out.pop("gen_text_value_scale", None)
    set_und_seq(hidden_states_out, self.norm(get_und_seq(hidden_states)))  # [N_und,hidden_size]
    set_gen_seq(hidden_states_out, self.norm_moe_gen(get_gen_seq(hidden_states)))  # [N_gen,hidden_size]

    return hidden_states_out, final_lbl_metadata


def _impl_reasoner_forward(
    self,  # Qwen3VLTextModel | Qwen3VLMoeTextModel | Nemotron3DenseVLTextModel
    input_ids: torch.Tensor | None,  # [B,T]
    cache: ReasonerKVCachePort | None,
    position_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
    visual_pos_masks: torch.Tensor | None = None,
    deepstack_visual_embeds: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Shared reasoner-tower forward used by all three MoT text-model variants.

    Returns the final post-norm hidden states ``[B, T, hidden_size]``.

    Each per-layer call goes through ``MoTDecoderLayer.reasoner_forward``,
    which is registered as an FSDP2 forward-equivalent by
    ``parallelize_unified_mot.apply_fsdp`` so per-layer FSDP collectives
    fire correctly under ``data_parallel_shard_degree > 1``.  The
    outer ``self.embed_tokens`` / ``self.norm`` / ``self.rotary_emb``
    parameters live on the top-level FSDP unit and are materialized by
    the corresponding ``register_fsdp_forward_method(top, "generate_reasoner_text")``
    in ``parallelize_vfm_network`` — together those two registrations
    cover every FSDP-wrapped weight touched on the AR path.

    Args:
        input_ids: ``[B, T]`` integer token ids for this step.
        cache: Per-layer KV cache (mutated in place when not ``None``).
        position_ids: ``[B, T]`` absolute positions for these tokens.  When
            ``None``, positions are inferred from the cache so that prompts
            are indexed ``[0..T-1]`` and decode steps continue from the
            cache length.
        inputs_embeds: Pre-embedded inputs ``[B, T, hidden_size]``.
            Mutually exclusive with ``input_ids``.
        visual_pos_masks: ``[B, T]`` bool mask of visual token positions.
            Required (and must be on the same device as ``inputs_embeds``)
            when ``deepstack_visual_embeds`` is provided; ignored otherwise.
        deepstack_visual_embeds: Optional per-layer deepstack visual
            embeddings for the I2V path.  When provided, layer ``i``'s
            output is additively updated at the visual positions.  Every
            element must already match ``inputs_embeds.device`` and
            ``inputs_embeds.dtype``; the canonical producer
            ``prepare_multimodal_reasoner_inputs`` aligns both.
    """
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds.")

    if inputs_embeds is None:
        assert input_ids is not None
        B, T = input_ids.shape
        device = input_ids.device
        h = self.embed_tokens(input_ids)  # [B,T,hidden_size]
    else:
        B, T, _ = inputs_embeds.shape
        device = inputs_embeds.device
        h = inputs_embeds

    if position_ids is None:
        past_len = 0 if cache is None else cache.seq_len
        position_ids = torch.arange(past_len, past_len + T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)

    # The multimodal rotary embedding accepts ``[B, T]`` and returns
    # cos/sin in ``[B, T, head_dim]`` (mrope axes are collapsed inside).
    cos, sin = self.rotary_emb(h, position_ids=position_ids)

    # Contract: when ``deepstack_visual_embeds`` is provided, ``visual_pos_masks``
    # must be non-None and every tensor must already match ``h``'s device + dtype.
    # ``prepare_multimodal_reasoner_inputs`` (the canonical producer) enforces both
    # invariants, so no per-layer ``.to(h.device)`` coerce is needed here.
    if deepstack_visual_embeds is not None and visual_pos_masks is None:
        raise ValueError("visual_pos_masks is required when deepstack_visual_embeds is provided.")

    for layer_idx, decoder_layer in enumerate(self.layers):
        h = decoder_layer.reasoner_forward(h, cos, sin, cache, layer_idx)
        if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
            h = h.clone()
            h[visual_pos_masks, :] = h[visual_pos_masks, :] + deepstack_visual_embeds[layer_idx]

    # The reasoner tower's final norm is ``norm`` (NOT ``norm_moe_gen``).
    return self.norm(h)  # [B,T,hidden_size]
