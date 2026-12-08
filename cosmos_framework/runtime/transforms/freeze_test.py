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


"""Freeze-config originals from ``models/vlm_model_test.py`` (OWNERSHIP_MAP M-1.17).

``test_freeze_patterns_survive_activation_checkpointing_and_compile`` reuses the
activation-checkpoint/compile fakes moved beside ``model/reasoner/parallelize.py``.
"""

import re

import pytest
import torch.nn as nn

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.reasoner_policy import VLMFreezeConfig
from cosmos_framework.model.reasoner.parallelize import apply_ac, apply_compile
from cosmos_framework.model.reasoner.vlm_model_parallelize_test import (
    _ac_config,
    _FakeBackbone,
    _FakeHFModel,
)
from cosmos_framework.runtime.transforms.freeze import _apply_freeze_config


def _freeze_cfg(
    *,
    freeze_vision_encoder: bool = False,
    freeze_mm_projector: bool = False,
    freeze_llm: bool = False,
    trainable_params=None,
    frozen_params=None,
):
    """VFM-local freeze-config stub.

    Kept (rather than calling ``VLMFreezeConfig`` directly) because some tests
    want a partial config without going through the attrs validator — e.g. to
    exercise the defensive runtime guard in ``_apply_freeze_config`` itself.
    The mutual-exclusivity guard mirrors that runtime check.
    """
    if trainable_params is not None and frozen_params is not None:
        raise ValueError("VLMFreezeConfig: set at most one of trainable_params or frozen_params, not both.")
    from types import SimpleNamespace

    return SimpleNamespace(
        freeze_vision_encoder=freeze_vision_encoder,
        freeze_mm_projector=freeze_mm_projector,
        freeze_llm=freeze_llm,
        trainable_params=trainable_params,
        frozen_params=frozen_params,
    )


class _TinyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleDict(
            {
                "visual": nn.Linear(4, 4),
                "merger": nn.Linear(4, 4),
                "llm": nn.Linear(4, 4),
            }
        )


def _apply_trainable_params(model, patterns):
    for name, param in model.named_parameters():
        param.requires_grad = any(re.search(pat, name) for pat in patterns)
    n = sum(p.requires_grad for p in model.parameters())
    assert n > 0, f"patterns {patterns!r} matched no parameters"
    return n


@pytest.mark.L0
@pytest.mark.CPU
def test_trainable_params_regex_selects_llm():
    model = _TinyVLM()
    n = _apply_trainable_params(model, [r"model\.llm"])
    # llm has weight + bias = 2 params
    assert n == 2
    assert model.model["llm"].weight.requires_grad
    assert not model.model["visual"].weight.requires_grad


@pytest.mark.L0
@pytest.mark.CPU
def test_trainable_params_regex_selects_multiple():
    model = _TinyVLM()
    n = _apply_trainable_params(model, [r"model\.visual", r"model\.merger"])
    assert n == 4  # visual (w+b) + merger (w+b)


@pytest.mark.L0
@pytest.mark.CPU
def test_trainable_params_bad_regex_raises():
    model = _TinyVLM()
    with pytest.raises(AssertionError, match="matched no parameters"):
        _apply_trainable_params(model, [r"does_not_exist"])


@pytest.mark.L0
@pytest.mark.CPU
def test_mutual_exclusivity_raises():
    with pytest.raises(ValueError, match="at most one of"):
        _freeze_cfg(trainable_params=["foo"], frozen_params=["bar"])


# ---------------------------------------------------------------------------
# Stubs mirroring real Qwen3VLForConditionalGeneration object graph.
#
# Real Qwen3 registers ``self.model`` (= Qwen3VLModel) and ``self.lm_head`` as
# submodules. ``visual`` and ``language_model`` are @property delegates. This
# matters for regex-based freezing: named_parameters() emits ``model.visual.*``
# and ``model.language_model.*`` on the real class (qwen3_vl.py:1357, 1383, 1388),
# so the stub must do the same to keep the unit tests meaningful.
# ---------------------------------------------------------------------------


class _VisualStub(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(4, 4, bias=False)
        self.blocks = nn.Linear(4, 4, bias=False)
        self.merger = nn.Linear(4, 4, bias=False)
        self.deepstack_merger_list = nn.Linear(4, 4, bias=False)


class _Qwen3VLBackbone(nn.Module):
    """Mimics ``Qwen3VLModel``: visual + language_model as direct submodules."""

    def __init__(self):
        super().__init__()
        self.visual = _VisualStub()
        self.language_model = nn.Linear(4, 4, bias=False)


class _Qwen3VLStub(nn.Module):
    """Mirrors ``Qwen3VLForConditionalGeneration``: ``self.model`` + ``self.lm_head``
    as registered submodules; ``visual`` / ``language_model`` as @property delegates."""

    def __init__(self):
        super().__init__()
        self.model = _Qwen3VLBackbone()
        self.lm_head = nn.Linear(4, 4, bias=False)

    @property
    def visual(self):
        return self.model.visual

    @property
    def language_model(self):
        return self.model.language_model


_QWEN3_MODEL_TYPE = "qwen3_vl"  # matches hf_config.model_type for Qwen3-VL dense


@pytest.mark.L0
@pytest.mark.CPU
def test_freeze_legacy_vision_encoder():
    stub = _Qwen3VLStub()
    cfg = VLMFreezeConfig(freeze_vision_encoder=True)
    n = _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    assert not stub.model.visual.patch_embed.weight.requires_grad
    assert not stub.model.visual.blocks.weight.requires_grad
    assert stub.model.visual.merger.weight.requires_grad
    assert stub.model.visual.deepstack_merger_list.weight.requires_grad
    assert n == 4  # merger + deepstack + language_model + lm_head


@pytest.mark.L0
@pytest.mark.CPU
def test_freeze_legacy_mm_projector():
    stub = _Qwen3VLStub()
    cfg = VLMFreezeConfig(freeze_mm_projector=True)
    n = _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    assert not stub.model.visual.merger.weight.requires_grad
    assert not stub.model.visual.deepstack_merger_list.weight.requires_grad
    assert stub.model.visual.patch_embed.weight.requires_grad
    assert n == 4  # patch_embed + blocks + language_model + lm_head


@pytest.mark.L0
@pytest.mark.CPU
def test_freeze_legacy_llm():
    stub = _Qwen3VLStub()
    cfg = VLMFreezeConfig(freeze_llm=True)
    n = _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    assert not stub.model.language_model.weight.requires_grad
    assert not stub.lm_head.weight.requires_grad
    assert stub.model.visual.patch_embed.weight.requires_grad
    assert stub.model.visual.merger.weight.requires_grad
    assert n == 4  # patch_embed + blocks + merger + deepstack


@pytest.mark.L0
@pytest.mark.CPU
def test_trainable_params_only():
    stub = _Qwen3VLStub()
    cfg = _freeze_cfg(trainable_params=[r"visual\.merger"])
    n = _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    # re.search matches "visual.merger" substring in "model.visual.merger.weight"
    assert stub.model.visual.merger.weight.requires_grad
    # "visual.deepstack_merger_list" does NOT contain literal substring "visual.merger"
    assert not stub.model.visual.deepstack_merger_list.weight.requires_grad
    assert not stub.model.visual.patch_embed.weight.requires_grad
    assert not stub.model.language_model.weight.requires_grad
    assert n == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_frozen_params_only():
    # "language_model" targets only the LLM text backbone. Same surface behavior
    # on the stub and on real Qwen3VLForConditionalGeneration.
    stub = _Qwen3VLStub()
    cfg = _freeze_cfg(frozen_params=[r"language_model"])
    n = _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    assert not stub.model.language_model.weight.requires_grad
    assert stub.lm_head.weight.requires_grad
    assert stub.model.visual.merger.weight.requires_grad
    assert stub.model.visual.patch_embed.weight.requires_grad
    assert n == 5  # everything except model.language_model


@pytest.mark.L0
@pytest.mark.CPU
def test_legacy_then_trainable_params_override():
    # freeze_vision_encoder=True freezes patch_embed + blocks, but trainable_params un-freezes all visual.*
    stub = _Qwen3VLStub()
    cfg = _freeze_cfg(freeze_vision_encoder=True, trainable_params=[r"visual\."])
    n = _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    assert stub.model.visual.patch_embed.weight.requires_grad  # un-frozen by regex
    assert stub.model.visual.blocks.weight.requires_grad  # un-frozen by regex
    assert stub.model.visual.merger.weight.requires_grad
    assert stub.model.visual.deepstack_merger_list.weight.requires_grad
    assert not stub.model.language_model.weight.requires_grad  # not matched by visual\.
    assert not stub.lm_head.weight.requires_grad
    assert n == 4


@pytest.mark.L0
@pytest.mark.CPU
def test_legacy_then_frozen_params_additive():
    # freeze_vision_encoder freezes patch_embed + blocks; frozen_params adds merger.
    # re.search(r"visual\.merger", "model.visual.deepstack_merger_list.weight") is FALSE
    # (no literal "visual.merger" substring), so deepstack stays trainable.
    stub = _Qwen3VLStub()
    cfg = _freeze_cfg(freeze_vision_encoder=True, frozen_params=[r"visual\.merger"])
    n = _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    assert not stub.model.visual.patch_embed.weight.requires_grad  # legacy
    assert not stub.model.visual.blocks.weight.requires_grad  # legacy
    assert not stub.model.visual.merger.weight.requires_grad  # frozen_params
    assert stub.model.visual.deepstack_merger_list.weight.requires_grad  # not matched
    assert stub.model.language_model.weight.requires_grad
    assert stub.lm_head.weight.requires_grad
    assert n == 3


@pytest.mark.L0
@pytest.mark.CPU
def test_apply_freeze_config_runtime_mutual_exclusivity():
    """Defensive guard inside _apply_freeze_config catches the LazyCall/DictConfig path
    (where VLMFreezeConfig.__attrs_post_init__ has not yet fired). Uses a duck-typed
    object with both fields set to bypass the attrs validator."""
    stub = _Qwen3VLStub()

    class _BothSet:
        freeze_vision_encoder = False
        freeze_mm_projector = False
        freeze_llm = False
        trainable_params = [r"foo"]
        frozen_params = [r"bar"]

    with pytest.raises(ValueError, match="at most one of"):
        _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, _BothSet())


@pytest.mark.L0
@pytest.mark.CPU
def test_unsupported_model_type_raises():
    """Defensive: unknown model_type yields a clear ValueError rather than AttributeError
    on a missing attribute. Covers the regression risk from dispatch refactor (was
    previously path-substring-based and could silently fail to match)."""
    stub = _Qwen3VLStub()
    cfg = VLMFreezeConfig(freeze_vision_encoder=True)
    with pytest.raises(ValueError, match="freeze_vision_encoder not supported"):
        _apply_freeze_config(stub, "unknown_model_type", cfg)


class _TiedQwen3VLBackbone(nn.Module):
    """Like ``_Qwen3VLBackbone`` but also registers an ``embed_tokens`` sub-module
    whose weight is the same tensor as the top-level ``lm_head.weight`` (see
    ``_TiedQwen3VLStub`` below). Mirrors what ``HFModel.tie_embeddings()`` does to
    a real Qwen3 graph (``tie_word_embeddings=True``)."""

    def __init__(self):
        super().__init__()
        self.visual = _VisualStub()
        self.language_model = nn.Linear(4, 4, bias=False)
        self.embed_tokens = nn.Embedding(4, 4)


class _TiedQwen3VLStub(nn.Module):
    """Stub that reproduces the tied-lm_head layout of real Qwen3-VL models.

    ``named_parameters()`` with the default ``remove_duplicate=True`` yields only
    the first name traversed for shared tensors, so regex patterns aimed at
    ``lm_head`` would silently match nothing — this stub exists specifically to
    cover that failure mode and block regressions of the fix in
    ``_apply_freeze_config``.
    """

    def __init__(self):
        super().__init__()
        self.model = _TiedQwen3VLBackbone()
        self.lm_head = nn.Linear(4, 4, bias=False)
        # Tie: lm_head.weight and embed_tokens.weight reference the same tensor.
        self.lm_head.weight = self.model.embed_tokens.weight

    @property
    def visual(self):
        return self.model.visual

    @property
    def language_model(self):
        return self.model.language_model


@pytest.mark.L0
@pytest.mark.CPU
def test_trainable_params_with_tied_lm_head():
    """Regex aimed at ``lm_head`` must still match on real (tied) Qwen3. Default
    ``named_parameters()`` drops the tied ``lm_head.weight`` name; this test fails
    if ``_apply_freeze_config`` does not iterate with ``remove_duplicate=False``."""
    stub = _TiedQwen3VLStub()
    cfg = _freeze_cfg(trainable_params=[r"lm_head"])
    _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    # lm_head.weight IS embed_tokens.weight (shared tensor). Unfreezing via the
    # lm_head regex must flip requires_grad on the shared storage.
    assert stub.lm_head.weight.requires_grad
    assert stub.model.embed_tokens.weight.requires_grad
    assert stub.lm_head.weight is stub.model.embed_tokens.weight  # sanity: same tensor
    # Everything else stays frozen by the first-pass freeze in _apply_freeze_config.
    assert not stub.model.visual.patch_embed.weight.requires_grad
    assert not stub.model.language_model.weight.requires_grad


@pytest.mark.L0
@pytest.mark.CPU
def test_frozen_params_with_tied_lm_head():
    """Symmetric check: regex aimed at ``lm_head`` freezes the tied tensor even
    though the default dedup hides that name."""
    stub = _TiedQwen3VLStub()
    cfg = _freeze_cfg(frozen_params=[r"lm_head"])
    _apply_freeze_config(stub, _QWEN3_MODEL_TYPE, cfg)
    assert not stub.lm_head.weight.requires_grad
    assert not stub.model.embed_tokens.weight.requires_grad
    # Untied params stay trainable.
    assert stub.model.visual.patch_embed.weight.requires_grad
    assert stub.model.language_model.weight.requires_grad


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["none", "full"])
def test_freeze_patterns_survive_activation_checkpointing_and_compile(mode: str) -> None:
    """A pattern aimed inside a repeated block must match with or without AC / compile.

    ``parallelize`` runs before ``_apply_freeze_config`` and inserts
    ``_checkpoint_wrapped_module.`` / ``_orig_mod.`` into every in-block parameter name.
    ``named_parameters()`` from the root does not undo either rename, so without
    canonicalization the pattern silently matches nothing — and ``assert n > 0`` still passes
    because any out-of-block parameter keeps the count non-zero.
    """
    model = _FakeHFModel(_FakeBackbone(num_blocks=2))
    slots = apply_ac(model, _ac_config(mode))
    apply_compile(slots, CompileConfig(enabled=True))

    cfg = _freeze_cfg(trainable_params=[r"layers\.\d+\.linear"])
    n = _apply_freeze_config(model.model, _QWEN3_MODEL_TYPE, cfg)

    assert n == 4, "both blocks' weight+bias must be selected through the wrappers"
    assert all(p.requires_grad for p in model.model.layers.parameters())
