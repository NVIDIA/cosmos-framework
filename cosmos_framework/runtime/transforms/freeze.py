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

"""Model freeze transforms: VLM freeze-config application and its model-type dispatch (OWNERSHIP_MAP M-1.17)."""

import re

import torch.nn as nn

from cosmos_framework.runtime.logging import log

# Model-type dispatch sets. Using hf_config.model_type (stable HF-defined string)
# rather than backbone.model_name avoids the brittleness of substring-matching a local
# filesystem path that VLMModel._init_vlm has already rewritten (see _init_vlm: the
# downloader returns a local cache path, so the configured model name is lost).
#
# ``qwen3_vl_moe`` covers the 30B-A3B / 235B-A22B variants: MoE dispatch in every
# family helper below is wired for them, and load_vlm_model loads their fused
# ``mlp.experts.*`` tensors through the dense dim-0 shard rule (dim 0 is the
# expert axis). Removing ``qwen3_vl_moe`` here would regress the family helpers.
_QWEN_VL_TYPES = {"qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "qwen3_5"}
# InternVL variants register both "internvl" and "internvl_chat" as model_type
# in the upstream InternVL HF policy registry.
_INTERNVL_TYPES = {"internvl", "internvl_chat"}


def _canonical_param_name(name: str) -> str:
    """Strip the wrapper prefixes ``parallelize`` inserts around each repeated block.

    ``torch.compile`` contributes ``_orig_mod.`` and the activation-checkpoint wrapper
    ``_checkpoint_wrapped_module.`` (see ``parallelize_vlm.apply_compile`` /
    ``apply_ac``). Unlike ``state_dict()``, ``named_parameters()`` called from the ROOT does
    not undo either rename — ``nn.Module._named_members`` reads each submodule's
    ``_parameters`` directly rather than dispatching to the wrapper's own override — so any
    name-based matching must canonicalize first or silently stop matching as soon as AC or
    compile is enabled.
    """
    return name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")


def _get_vision_encoder_modules(model: nn.Module, model_type: str) -> list:
    if model_type == "qwen3_5":
        visual = model.model.visual
        return [visual.patch_embed, visual.blocks, visual.pos_embed]
    if model_type in _QWEN_VL_TYPES:

        # which returns only [patch_embed, blocks]. Qwen3-VL adds a learnable `pos_embed`
        # (nn.Embedding — see qwen3_vl.py Qwen3VLVisionModel); leaving it trainable while
        # freezing the rest of the vision encoder contradicts the intent of
        # freeze_vision_encoder=True. `hasattr` gate preserves Qwen2.5-VL compatibility
        # (no pos_embed there).
        mods = [model.visual.patch_embed, model.visual.blocks]
        if hasattr(model.visual, "pos_embed"):
            mods.append(model.visual.pos_embed)
        return mods
    elif model_type in _INTERNVL_TYPES:
        return [model.vision_model]
    raise ValueError(f"freeze_vision_encoder not supported for model_type={model_type!r}")


def _get_mm_projector_modules(model: nn.Module, model_type: str) -> list:
    if model_type == "qwen3_5":
        return [model.model.visual.merger]
    if model_type == "qwen2_5_vl":
        return [model.visual.merger]
    elif model_type in {"qwen3_vl", "qwen3_vl_moe"}:
        mods = [model.visual.merger]
        if hasattr(model.visual, "deepstack_merger_list"):
            mods.append(model.visual.deepstack_merger_list)
        return mods
    elif model_type in _INTERNVL_TYPES:
        # Legacy InternVL helper used `model.model.model.multi_modal_projector`
        # because it operated on a wrapped HFModel (ImaginaireModel -> HFModel ->
        # raw HF InternVL).  We receive the raw HF model directly
        # (hf_model.model), so drop the two wrapper hops.  Best-effort until L1
        # GPU validation on a real InternVL3_5 checkpoint.
        return [model.model.multi_modal_projector]
    raise ValueError(f"freeze_mm_projector not supported for model_type={model_type!r}")


def _get_llm_modules(model: nn.Module, model_type: str) -> list:
    if model_type == "qwen3_5":
        return [model.model.language_model, model.lm_head]
    if model_type in _QWEN_VL_TYPES:
        # model.language_model is a @property on Qwen3VLForConditionalGeneration /
        # Qwen2_5_VLForConditionalGeneration that delegates to self.model.language_model
        # — avoids accidentally freezing `visual` which also lives inside self.model.
        # model.lm_head is a top-level submodule on the conditional-generation class.
        return [model.language_model, model.lm_head]
    elif model_type in _INTERNVL_TYPES:
        # Legacy InternVL helper returned `[model.language_model, model.model.lm_head]`
        # for the wrapped HFModel.  Same raw-HF adjustment as mm_projector above:
        # the raw HF InternVL class exposes `.language_model` at the top level but
        # its `lm_head` lives one level deeper under `.model`.  Best-effort until
        # L1 validation.
        return [model.language_model, model.model.lm_head]
    raise ValueError(f"freeze_llm not supported for model_type={model_type!r}")


def _apply_freeze_config(model: nn.Module, model_type: str, cfg) -> int:
    """Apply freeze config in-place. Returns trainable parameter-tensor count.

    ``cfg`` is duck-typed: accepts a ``VLMFreezeConfig`` instance or a
    ``DictConfig`` (LazyCall-backed) where ``__attrs_post_init__`` may not
    have fired. The mutual-exclusivity check below mirrors the attrs
    validator so both paths fail loudly before any parameter is frozen.
    """
    trainable_params = getattr(cfg, "trainable_params", None)
    frozen_params = getattr(cfg, "frozen_params", None)

    # Defensive mutual-exclusivity guard — runs BEFORE any freeze, even on LazyCall path.
    if trainable_params is not None and frozen_params is not None:
        raise ValueError("VLMFreezeConfig: set at most one of trainable_params or frozen_params, not both.")

    # Step 1 — legacy named flags via module-probing
    if cfg.freeze_vision_encoder:
        for m in _get_vision_encoder_modules(model, model_type):
            for p in m.parameters():
                p.requires_grad = False

    if cfg.freeze_mm_projector:
        for m in _get_mm_projector_modules(model, model_type):
            for p in m.parameters():
                p.requires_grad = False

    if cfg.freeze_llm:
        for m in _get_llm_modules(model, model_type):
            for p in m.parameters():
                p.requires_grad = False

    # Step 2 — regex override (mutually exclusive; already validated above).
    #
    # Patterns are matched against the CANONICAL name, so an expression aimed inside a
    # repeated block (e.g. r"layers\.\d+\.self_attn") keeps matching after `parallelize`
    # wraps that block for activation checkpointing and torch.compile. Matching the raw
    # `named_parameters()` name would fail silently: the `assert n > 0` below still passes as
    # long as some other parameter matched.
    #
    # `remove_duplicate=False` is required for tied weights. Qwen3 configs set
    # `tie_word_embeddings=True`, so `hf_model.tie_embeddings()` makes
    # `lm_head.weight` and `model.embed_tokens.weight` the same tensor. The default
    # `named_parameters()` dedups by tensor id and keeps only the first traversed
    # name (`model.embed_tokens.weight`); a regex aimed at `lm_head` would silently
    # match nothing and user intent would be lost. Iterating with duplicates
    # preserves both names so either can trigger a match.
    if trainable_params is not None:
        # OR-semantics across tied names: first freeze everything, then unfreeze
        # any tensor whose *any* registered name matches. Cannot write
        # `requires_grad = any(...)` directly because a second visit could flip
        # True back to False on the same shared tensor.
        for p in model.parameters():
            p.requires_grad = False
        for param_name, p in model.named_parameters(remove_duplicate=False):
            if any(re.search(pat, _canonical_param_name(param_name)) for pat in trainable_params):
                p.requires_grad = True
    elif frozen_params is not None:
        for param_name, p in model.named_parameters(remove_duplicate=False):
            if any(re.search(pat, _canonical_param_name(param_name)) for pat in frozen_params):
                p.requires_grad = False

    n = sum(p.requires_grad for p in model.parameters())
    if not any([cfg.freeze_vision_encoder, cfg.freeze_mm_projector, cfg.freeze_llm, trainable_params, frozen_params]):
        log.warning("freeze config: no freeze mechanism set — all parameters are trainable (full fine-tune)")
    assert n > 0, "freeze config left 0 trainable parameters — check patterns"
    return n


def configure_sound_und_encoder_trainability(sound_und_model: nn.Module, *, freeze_encoder: bool) -> None:
    """Apply the coarse audio policy plus backend-specific unused-parameter freezes."""
    encoder = getattr(sound_und_model, "encoder", None)
    if not isinstance(encoder, nn.Module):
        raise TypeError("sound_und_model.encoder must be an nn.Module")
    encoder.requires_grad_(not freeze_encoder)
    configure = getattr(sound_und_model, "configure_encoder_trainability", None)
    if configure is not None:
        if not callable(configure):
            raise TypeError("configure_encoder_trainability must be callable")
        configure(train_encoder=not freeze_encoder)
    if freeze_encoder:
        encoder.eval()
