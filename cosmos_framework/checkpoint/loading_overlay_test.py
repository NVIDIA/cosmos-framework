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

import pytest

from cosmos_framework.checkpoint.loading import _get_overlay_config

# --- _get_overlay_config ----------------------------------------------------


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model_type", ["qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"])
def test_get_overlay_config_qwen_skip_patterns(model_type):
    """Qwen2.5-VL / Qwen3-VL dense + MoE overlay skips any ``(model.)*visual.*``.

    The ``(?:model\\.)*`` prefix covers the three layouts that reach this helper
    uniformly: (1) bare ``visual.*`` in Qwen2.5-VL's official HF class, (2) one
    wrapper ``model.visual.*`` in Qwen3-VL's official HF class, and (3) two+
    wrappers ``model.model.visual.*`` in the repo's HFModel-shim test scaffolding.
    """
    skip_patterns, _ = _get_overlay_config(model_type)
    assert skip_patterns == [r"^(?:model\.)*visual\..*"]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model_type", ["qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"])
def test_get_overlay_config_qwen_is_lm_key_predicate(model_type):
    """``is_lm_key`` counts every non-visual resolved key as an LM key.

    Mirrors ``load_vlm_model``'s Phase-5 skip semantics: a loaded key is an LM key
    iff it does NOT match any overlay skip pattern. Exercises all three Qwen-family
    layouts (Qwen2.5 bare, Qwen3 single-wrapper, shim double-wrapper) on BOTH the
    positive (LM) and negative (visual/projector) halves, so the predicate cannot
    drift from the loader under any caller or HF version skew.
    """
    _, is_lm_key = _get_overlay_config(model_type)

    # Qwen3-VL state-dict keys (one ``model.`` wrapper — Qwen3VLForConditionalGeneration).
    assert is_lm_key("model.language_model.embed_tokens.weight")
    assert is_lm_key("model.language_model.layers.0.self_attn.q_proj.weight")
    assert is_lm_key("model.language_model.norm.weight")
    assert is_lm_key("lm_head.weight")

    # Qwen2.5-VL state-dict keys (BARE ``visual.*`` — Qwen2_5_VLForConditionalGeneration
    # puts visual at the top level; see convert_qwenvl_ckpt.py:101-118).
    assert is_lm_key("model.embed_tokens.weight")
    assert is_lm_key("model.layers.0.self_attn.q_proj.weight")
    assert is_lm_key("model.norm.weight")

    # Shim-wrapped layouts (two+ ``model.`` wrappers — HFModel-shim callers).
    assert is_lm_key("model.model.embed_tokens.weight")
    assert is_lm_key("model.lm_head.weight")

    # Visual / projector keys must NOT be counted as LM keys — bare layout (Qwen2.5).
    assert not is_lm_key("visual.patch_embed.weight")
    assert not is_lm_key("visual.blocks.0.attn.qkv.weight")
    assert not is_lm_key("visual.merger.mlp.0.weight")

    # Visual / projector keys must NOT be counted as LM keys — single-wrapper (Qwen3).
    assert not is_lm_key("model.visual.patch_embed.weight")
    assert not is_lm_key("model.visual.blocks.0.attn.qkv.weight")
    assert not is_lm_key("model.visual.merger.mlp.0.weight")

    # Visual / projector keys must NOT be counted as LM keys — double-wrapper (shim;
    # see hf_model_test.py::test_vlm_load_hf_native_keys line 644).
    assert not is_lm_key("model.model.visual.patch_embed.weight")
    assert not is_lm_key("model.model.visual.blocks.0.attn.qkv.weight")
    assert not is_lm_key("model.model.visual.merger.mlp.0.weight")


@pytest.mark.L0
@pytest.mark.CPU
def test_get_overlay_config_unsupported_family_raises():
    """Non-Qwen families fail loudly with a message that names the model_type."""
    with pytest.raises(NotImplementedError, match="nemotron_h_nano_vl_v2"):
        _get_overlay_config("nemotron_h_nano_vl_v2")
    with pytest.raises(NotImplementedError, match="internvl_chat"):
        _get_overlay_config("internvl_chat")
