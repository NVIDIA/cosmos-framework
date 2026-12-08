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

"""Reject packed loader/model CP mismatches while preserving padded batches."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, MagicMock, call

import pytest
from torch import nn

from cosmos_framework.configs.base.defaults.sound_understanding import SoundUnderstandingConfig
from cosmos_framework.runtime.manifests.reasoner import build_hf_model
from cosmos_framework.trainer.pipelines.reasoner.pipeline import ReasonerPipeline

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.mark.parametrize("model_cp,loader_cp", [(1, 4), (4, 1), (2, 4)])
def test_context_parallel_mismatch_is_rejected(model_cp: int, loader_cp: int) -> None:
    model = cast(ReasonerPipeline, SimpleNamespace(parallel_dims=SimpleNamespace(cp_size=model_cp)))
    with pytest.raises(ValueError, match=f"Loader CP={loader_cp} must match model CP={model_cp}"):
        ReasonerPipeline._prepare_true_packing(model, {"true_packing": True, "context_parallel_size": loader_cp})


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_matching_context_parallel_size_preserves_unpacked_batch(cp: int) -> None:
    model = cast(ReasonerPipeline, SimpleNamespace(parallel_dims=SimpleNamespace(cp_size=cp)))
    batch = {"context_parallel_size": cp}
    ReasonerPipeline._prepare_true_packing(model, batch)
    assert batch == {"context_parallel_size": cp}


def test_plain_nonparallel_batch_needs_no_cp_metadata() -> None:
    model = cast(ReasonerPipeline, SimpleNamespace(parallel_dims=None))
    ReasonerPipeline._prepare_true_packing(model, {})


@pytest.mark.parametrize("backend", ["segmented", "chunked"])
def test_signemo_fused_ce_rejects_root_audio_before_model_construction(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoConfig.from_pretrained",
        MagicMock(return_value=SimpleNamespace(model_type="nemotron_siglip2")),
    )
    construct = MagicMock(side_effect=AssertionError("Invalid configuration must fail before model construction"))
    for auto_class in ("AutoModelForImageTextToText", "AutoModel", "AutoModelForCausalLM"):
        monkeypatch.setattr(
            f"cosmos_framework.runtime.manifests.reasoner.{auto_class}.from_config", construct
        )
    with pytest.raises(ValueError, match="fused weighted CE does not support sound_und=True"):
        build_hf_model(
            model_name_or_path="unused",
            sound_und=True,
            sound_und_config=SoundUnderstandingConfig(),
            enable_fused_weighted_ce=True,
            fused_weighted_ce_backend=backend,
        )
    construct.assert_not_called()


class _TinyReasoner(nn.Module):
    embeddings: nn.Embedding
    model: nn.Module

    def __init__(self) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(16, 4)
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.rotary_emb = nn.Identity()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embeddings


@pytest.mark.parametrize("model_type", ["qwen3_vl", "qwen3_vl_moe"])
@pytest.mark.parametrize("backend", ["segmented", "chunked"])
def test_qwen_fused_ce_supports_audio_and_wraps_final_loss_forward(
    model_type: str, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = SimpleNamespace(model_type=model_type, vision_config=SimpleNamespace())
    reasoner = _TinyReasoner()
    audio_model = nn.Module()
    audio_model.encoder = nn.Linear(4, 4)
    audio_model.projector = nn.Linear(4, 4)
    construct = MagicMock(return_value=reasoner)
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoConfig.from_pretrained",
        MagicMock(return_value=config),
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoModelForImageTextToText.from_config",
        construct,
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.AutoTokenizer.from_pretrained", MagicMock()
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner_audio.get_audio_encoder_backend",
        MagicMock(return_value=SimpleNamespace(build_model=MagicMock(return_value=audio_model))),
    )
    monkeypatch.setattr(
        "cosmos_framework.data.reasoner.processors.audio_utils.add_reasoner_audio_special_tokens",
        MagicMock(return_value=SimpleNamespace(token_ids=(6, 9, 7))),
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner_patches.patch_qwen3_vl_forward", MagicMock()
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner_patches.patch_qwen3_vl_moe_grouped_mm_experts",
        MagicMock(return_value=0),
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.configure_qwen3_vl_fp32_rope", MagicMock()
    )
    # Both patches replace forward: audio must wrap the final fused-loss implementation.
    patches = MagicMock()
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.configure_fused_weighted_ce", patches.fused_ce
    )
    monkeypatch.setattr(
        "cosmos_framework.runtime.manifests.reasoner.patch_reasoner_audio_forward", patches.audio
    )
    wrapper = build_hf_model(
        model_name_or_path="unused",
        attn_implementation="eager",
        sound_und=True,
        sound_und_config=SoundUnderstandingConfig(),
        enable_fused_weighted_ce=True,
        fused_weighted_ce_backend=backend,
    )
    construct.assert_called_once()
    assert wrapper.model is reasoner
    assert wrapper.model.sound_und_model is audio_model
    assert wrapper.sound_und_token_id == 9
    assert patches.mock_calls == [
        call.fused_ce(
            reasoner,
            ANY,
            exponent=0.5,
            recompute=False,
            accumulate_head_grad_fp32=True,
            backend=backend,
            chunk_size=4096,
        ),
        call.audio(reasoner, audio_token_id=9, model_type=model_type, trainable_token_ids=None),
    ]


@pytest.mark.parametrize("cp", [1, 2, 4])
def test_packed_audio_cp_reaches_shared_packing_validation(cp: int) -> None:
    model = cast(
        ReasonerPipeline,
        SimpleNamespace(
            parallel_dims=SimpleNamespace(cp_size=cp),
            hf_config=SimpleNamespace(model_type="qwen3_vl_moe"),
            config=SimpleNamespace(
                sound_und=True,
                policy=SimpleNamespace(
                    enable_fused_weighted_ce=True, attn_implementation="cosmos", use_weighted_ce=False
                ),
            ),
        ),
    )
    # Matching audio CP configurations retain the shared CPU-packing contract.
    with pytest.raises(RuntimeError, match="CPU-precomputed position_ids"):
        ReasonerPipeline._prepare_true_packing(model, {"true_packing": True, "context_parallel_size": cp})
