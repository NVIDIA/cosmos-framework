# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""CPU tests for audio placeholder merge helpers."""

import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers.utils import ModelOutput

from cosmos_framework.model.reasoner.audio import adapters
from cosmos_framework.model.reasoner.audio.adapters import (
    merge_audio_embeddings,
    merge_projected_audio_embeddings,
    select_clips,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio import (
    Qwen3OmniAudioModel,
    get_qwen3_omni_audio_output_lengths,
)
from cosmos_framework.model.reasoner.qwen3_omni_audio.qwen3_omni_audio_test import (
    _get_tiny_audio_config,
)
from cosmos_framework.runtime.manifests.reasoner import patch_reasoner_audio_forward

_AUDIO_TOKEN_ID = 9
_AUDIO_START_TOKEN_ID = 6
_AUDIO_END_TOKEN_ID = 7
_IMAGE_TOKEN_ID = 8
_HIDDEN_SIZE = 3


@dataclass
class _FakeReasonerOutput(ModelOutput):
    logits: torch.Tensor | None = None


@dataclass(frozen=True)
class _FakeReasonerConfig:
    tie_word_embeddings: bool = False


class _RecordingEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(_HIDDEN_SIZE), requires_grad=False)
        self.forward_calls = 0
        self.config: SimpleNamespace = SimpleNamespace(num_mel_bins=_HIDDEN_SIZE)

    def get_output_lengths(self, lengths: torch.Tensor) -> torch.Tensor:  # [B] -> [B]
        return lengths

    def forward(
        self,
        audio_features: torch.Tensor,
        audio_feature_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.forward_calls += 1
        return audio_features * self.scale, audio_feature_lengths


class _RecordingProjector(nn.Module):
    input_hidden_size = _HIDDEN_SIZE

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(_HIDDEN_SIZE, _HIDDEN_SIZE, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(_HIDDEN_SIZE))
        self.forward_calls = 0

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        return self.linear(hidden_states)


class _RecordingAudioModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _RecordingEncoder()
        self.projector = _RecordingProjector()

    def forward(
        self,
        audio_features: torch.Tensor,
        audio_feature_lengths: torch.Tensor,
        audio_token_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded, _ = self.encoder(audio_features, audio_feature_lengths)
        return self.projector(encoded), audio_token_lengths.to(torch.int32)


class _RecordingInnerModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rope_calls: list[dict[str, Any]] = []
        self.rope_deltas: torch.Tensor | None = None

    def get_rope_index(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.rope_calls.append(
            {
                "input_ids": input_ids,
                "image_grid_thw": image_grid_thw,
                "video_grid_thw": video_grid_thw,
                "attention_mask": attention_mask,
                "cu_seqlens": cu_seqlens,
            }
        )
        position_ids = torch.full(
            (3, input_ids.shape[0], input_ids.shape[1]),
            17,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        rope_deltas = torch.full(
            (input_ids.shape[0], 1),
            5,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        return position_ids, rope_deltas


class _FakeRawReasoner(nn.Module):
    """Tiny conditional model whose forward performs native-style vision scatter."""

    def __init__(self, *, tie_word_embeddings: bool = False) -> None:
        super().__init__()
        self.config = _FakeReasonerConfig(tie_word_embeddings=tie_word_embeddings)
        self.embedding = nn.Embedding(32, _HIDDEN_SIZE)
        with torch.no_grad():
            values = torch.arange(32 * _HIDDEN_SIZE, dtype=torch.float32).reshape(32, _HIDDEN_SIZE)
            self.embedding.weight.copy_(values)
        self.lm_head: nn.Linear | None = None
        if tie_word_embeddings:
            self.lm_head = nn.Linear(_HIDDEN_SIZE, 32, bias=False)
            self.lm_head.weight = self.embedding.weight
        self.model = _RecordingInnerModel()
        self.sound_und_model = _RecordingAudioModel()
        self.last_forward: dict[str, Any] = {}

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        return_dict: bool = True,
        **kwargs,
    ) -> _FakeReasonerOutput | tuple:
        self.last_forward = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "inputs_embeds": inputs_embeds,
            "labels": labels,
            "pixel_values": pixel_values,
            "pixel_values_videos": pixel_values_videos,
            "image_grid_thw": image_grid_thw,
            "video_grid_thw": video_grid_thw,
            "cu_seqlens": cu_seqlens,
            **kwargs,
        }
        hidden_states = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if pixel_values is not None:
            image_token_embedding = self.embedding.weight[_IMAGE_TOKEN_ID]
            image_mask = (hidden_states == image_token_embedding).all(dim=-1).unsqueeze(-1).expand_as(hidden_states)
            hidden_states = hidden_states.masked_scatter(image_mask, pixel_values)
        logits = self.lm_head(hidden_states) if self.lm_head is not None else hidden_states  # [B,N,V] or [B,N,D]
        if return_dict:
            return _FakeReasonerOutput(logits=logits)
        if labels is not None:
            return logits.mean(), logits, "past"
        return logits, "past"


def _audio_forward_kwargs(audio_features: torch.Tensor, sample_lengths: list[int]) -> dict[str, torch.Tensor]:
    num_clips, audio_time = audio_features.shape[:2]
    clip_lengths = torch.full((num_clips,), audio_time, dtype=torch.long)
    return {
        "audio_features": audio_features,
        "audio_feature_lengths": clip_lengths,
        "audio_token_lengths": clip_lengths,
        "audio_sample_token_lengths": torch.tensor(sample_lengths, dtype=torch.long),
    }


@pytest.mark.L0
@pytest.mark.CPU
def test_merge_supports_batched_embeddings() -> None:
    input_ids = torch.tensor([[1, 9, 2, 9], [9, 3, 4, 5]], dtype=torch.long)
    inputs_embeds = torch.zeros(2, 4, 3)
    audio_embeddings = torch.tensor(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]
    )

    merged = merge_audio_embeddings(input_ids, inputs_embeds, audio_embeddings, audio_token_id=9)

    assert torch.equal(merged[0, 1], audio_embeddings[0])
    assert torch.equal(merged[0, 3], audio_embeddings[1])
    assert torch.equal(merged[1, 0], audio_embeddings[2])
    assert torch.count_nonzero(inputs_embeds) == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_merge_supports_packed_embeddings() -> None:
    input_ids = torch.tensor([9, 1, 9, 2], dtype=torch.long)
    inputs_embeds = torch.zeros(4, 2)
    audio_embeddings = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    merged = merge_audio_embeddings(input_ids, inputs_embeds, audio_embeddings, audio_token_id=9)

    assert torch.equal(merged, torch.tensor([[1.0, 2.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]))


@pytest.mark.L0
@pytest.mark.CPU
def test_merge_rejects_placeholder_feature_count_mismatch() -> None:
    input_ids = torch.tensor([9, 1, 9], dtype=torch.long)
    inputs_embeds = torch.zeros(3, 2)
    audio_embeddings = torch.ones(1, 2)

    # Checked on the device (an assert, not a host-side ValueError): on CPU it raises a RuntimeError.
    with pytest.raises(RuntimeError, match="do not match"):
        merge_audio_embeddings(input_ids, inputs_embeds, audio_embeddings, audio_token_id=9)


@pytest.mark.L0
@pytest.mark.CPU
def test_projected_merge_rejects_cross_row_placeholder_mismatch_with_equal_global_total() -> None:
    input_ids = torch.tensor([[9, 9, 1], [2, 9, 3]], dtype=torch.long)

    with pytest.raises(ValueError, match="every text row"):
        merge_projected_audio_embeddings(
            input_ids,
            torch.zeros(2, 3, 2),
            torch.ones(2, 2, 2),
            audio_embedding_lengths=torch.tensor([1, 2]),
            audio_sample_token_lengths=torch.tensor([1, 2]),
            audio_token_id=9,
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model_type", ["qwen3_vl"])
def test_raw_forward_patch_supports_vision_audio_and_audio_visual_rows(model_type: str) -> None:
    model = _FakeRawReasoner()
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type=model_type)
    input_ids = torch.tensor(
        [
            [1, _IMAGE_TOKEN_ID, 2, 3],
            [1, _AUDIO_TOKEN_ID, _AUDIO_TOKEN_ID, 2],
            [_IMAGE_TOKEN_ID, _AUDIO_TOKEN_ID, 1, 2],
        ]
    )
    attention_mask = torch.ones_like(input_ids)
    image_grid_thw = torch.tensor([[1, 1, 1], [1, 1, 1]])
    image_embeddings = torch.tensor([[101.0, 102.0, 103.0], [201.0, 202.0, 203.0]])
    audio_features = torch.tensor(
        [
            [[11.0, 12.0, 13.0]],
            [[14.0, 15.0, 16.0]],
            [[21.0, 22.0, 23.0]],
        ]
    )

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=image_embeddings,
        image_grid_thw=image_grid_thw,
        audio_features=audio_features,
        audio_feature_lengths=torch.tensor([1, 1, 1]),
        audio_token_lengths=torch.tensor([1, 1, 1]),
        audio_sample_token_lengths=torch.tensor([0, 2, 1]),
    )

    assert isinstance(output, _FakeReasonerOutput)
    assert torch.equal(output.logits[0, 1], image_embeddings[0])
    assert torch.equal(output.logits[1, 1:3], audio_features[:2, 0])
    assert torch.equal(output.logits[2, 0], image_embeddings[1])
    assert torch.equal(output.logits[2, 1], audio_features[2, 0])
    assert torch.equal(output.logits[0, 0], model.embedding.weight[1])
    assert torch.equal(output.logits[1, 0], model.embedding.weight[1])
    assert torch.equal(output.logits[2, 2], model.embedding.weight[1])
    assert model.sound_und_model.encoder.forward_calls == 1
    assert model.sound_und_model.projector.forward_calls == 1

    assert model.last_forward["input_ids"] is None
    received_embeddings = model.last_forward["inputs_embeds"]
    assert torch.equal(received_embeddings[0, 1], model.embedding.weight[_IMAGE_TOKEN_ID])
    assert torch.equal(received_embeddings[1, 1:3], audio_features[:2, 0])
    assert torch.equal(received_embeddings[2, 0], model.embedding.weight[_IMAGE_TOKEN_ID])
    assert torch.equal(received_embeddings[2, 1], audio_features[2, 0])
    assert torch.equal(model.last_forward["position_ids"], torch.full((3, 3, 4), 17))
    assert len(model.model.rope_calls) == 1
    rope_call = model.model.rope_calls[0]
    assert rope_call["input_ids"] is input_ids
    assert rope_call["image_grid_thw"] is image_grid_thw
    assert rope_call["video_grid_thw"] is None
    assert rope_call["attention_mask"] is attention_mask
    assert torch.equal(model.model.rope_deltas, torch.full((3, 1), 5))

    output.logits.sum().backward()
    projector_grad = model.sound_und_model.projector.linear.weight.grad
    assert projector_grad is not None
    assert torch.count_nonzero(projector_grad) > 0
    assert model.sound_und_model.encoder.scale.grad is None


@pytest.mark.L0
@pytest.mark.CPU
def test_raw_forward_patch_restricts_input_embedding_gradients_to_boundary_tokens() -> None:
    model = _FakeRawReasoner()
    model.requires_grad_(False)
    model.embedding.weight.requires_grad_(True)
    model.sound_und_model.projector.requires_grad_(True)
    patch_reasoner_audio_forward(
        model,
        audio_token_id=_AUDIO_TOKEN_ID,
        model_type="qwen3_vl",
        trainable_token_ids=(_AUDIO_START_TOKEN_ID, _AUDIO_END_TOKEN_ID),
    )
    input_ids = torch.tensor(  # [1,5]
        [[1, _AUDIO_START_TOKEN_ID, _AUDIO_TOKEN_ID, _AUDIO_END_TOKEN_ID, 2]],
        dtype=torch.long,
    )
    audio_features = torch.ones(1, 1, _HIDDEN_SIZE)  # [1,1,D]

    output = model(
        input_ids=input_ids,
        **_audio_forward_kwargs(audio_features, [1]),
    )
    output.logits.sum().backward()  # scalar

    embedding_grad = model.embedding.weight.grad  # [V,D]
    assert embedding_grad is not None
    rows_with_grad = torch.nonzero(embedding_grad.abs().sum(dim=1), as_tuple=False).flatten()  # [2]
    expected_rows = torch.tensor([_AUDIO_START_TOKEN_ID, _AUDIO_END_TOKEN_ID])  # [2]
    assert torch.equal(rows_with_grad, expected_rows)
    projector_grad = model.sound_und_model.projector.linear.weight.grad  # [D,D]
    assert projector_grad is not None
    assert torch.count_nonzero(projector_grad) > 0
    assert model.sound_und_model.encoder.scale.grad is None


@pytest.mark.L0
@pytest.mark.CPU
def test_boundary_token_training_rejects_no_audio_batch() -> None:
    model = _FakeRawReasoner()
    patch_reasoner_audio_forward(
        model,
        audio_token_id=_AUDIO_TOKEN_ID,
        model_type="qwen3_vl",
        trainable_token_ids=(_AUDIO_START_TOKEN_ID, _AUDIO_END_TOKEN_ID),
    )
    input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)  # [B,N]

    with pytest.raises(ValueError, match="requires audio inputs on every training batch"):
        model(input_ids=input_ids)

    model.eval()
    with torch.no_grad():
        output = model(input_ids=input_ids)
        expected_logits = model.embedding(input_ids)  # [B,N,D]
    assert isinstance(output, _FakeReasonerOutput)
    assert torch.equal(output.logits, expected_logits)


@pytest.mark.L0
@pytest.mark.CPU
def test_tied_output_embedding_does_not_update_shared_weight() -> None:
    model = _FakeRawReasoner(tie_word_embeddings=True)
    model.requires_grad_(False)
    model.embedding.weight.requires_grad_(True)
    model.sound_und_model.projector.requires_grad_(True)
    assert model.lm_head is not None
    assert model.lm_head.weight is model.embedding.weight
    probe_hidden_states = torch.randn(1, 2, _HIDDEN_SIZE)  # [B,N,D]
    expected_logits = model.lm_head(probe_hidden_states).detach()  # [B,N,V]

    patch_reasoner_audio_forward(
        model,
        audio_token_id=_AUDIO_TOKEN_ID,
        model_type="qwen3_vl",
        trainable_token_ids=(_AUDIO_START_TOKEN_ID, _AUDIO_END_TOKEN_ID),
    )

    actual_logits = model.lm_head(probe_hidden_states)  # [B,N,V]
    assert torch.equal(actual_logits, expected_logits)
    assert tuple(inspect.signature(model.lm_head.forward).parameters) == ("hidden_states",)
    input_ids = torch.tensor(  # [B,N]
        [[1, _AUDIO_START_TOKEN_ID, _AUDIO_TOKEN_ID, _AUDIO_END_TOKEN_ID, 2]],
        dtype=torch.long,
    )
    audio_features = torch.ones(1, 1, _HIDDEN_SIZE)  # [C,T,D]

    output = model(
        input_ids=input_ids,
        **_audio_forward_kwargs(audio_features, [1]),
    )
    output.logits.sum().backward()  # scalar

    embedding_grad = model.embedding.weight.grad  # [V,D]
    assert embedding_grad is not None
    rows_with_grad = torch.nonzero(embedding_grad.abs().sum(dim=1), as_tuple=False).flatten()  # [2]
    expected_rows = torch.tensor([_AUDIO_START_TOKEN_ID, _AUDIO_END_TOKEN_ID])  # [2]
    assert torch.equal(rows_with_grad, expected_rows)
    projector_grad = model.sound_und_model.projector.linear.weight.grad  # [D,D]
    assert projector_grad is not None
    assert torch.count_nonzero(projector_grad) > 0


@pytest.mark.L0
@pytest.mark.CPU
def test_raw_forward_patch_uses_edge_native_cu_seqlens() -> None:
    model = _FakeRawReasoner()
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type="nemotron_siglip2")
    input_ids = torch.tensor([[_AUDIO_TOKEN_ID, 1]])
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)

    model(
        input_ids=input_ids,
        cu_seqlens=cu_seqlens,
        **_audio_forward_kwargs(torch.ones(1, 1, _HIDDEN_SIZE), [1]),
    )

    assert model.model.rope_calls[0]["input_ids"] is input_ids
    assert model.model.rope_calls[0]["cu_seqlens"] is cu_seqlens
    assert model.last_forward["cu_seqlens"] is cu_seqlens


@pytest.mark.L0
@pytest.mark.CPU
def test_raw_forward_patch_preserves_explicit_position_ids() -> None:
    model = _FakeRawReasoner()
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type="qwen3_vl")
    position_ids = torch.full((3, 1, 2), 29)

    model(
        input_ids=torch.tensor([[_AUDIO_TOKEN_ID, 1]]),
        position_ids=position_ids,
        **_audio_forward_kwargs(torch.ones(1, 1, _HIDDEN_SIZE), [1]),
    )

    assert model.last_forward["position_ids"] is position_ids
    assert model.model.rope_calls == []


@pytest.mark.L0
@pytest.mark.CPU
def test_no_audio_forward_is_unchanged_and_runs_the_frozen_encoder_dummy() -> None:
    model = _FakeRawReasoner()
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type="qwen3_vl")
    input_ids = torch.tensor([[1, 2, 3]])
    expected_logits = model.embedding(input_ids).detach()

    output = model(input_ids)

    assert isinstance(output, _FakeReasonerOutput)
    assert torch.equal(output.logits, expected_logits)
    assert model.last_forward["input_ids"] is input_ids
    assert model.last_forward["inputs_embeds"] is None
    assert model.last_forward["position_ids"] is None
    assert model.model.rope_calls == []
    # A frozen encoder runs the same dummy as a trainable one, so that every rank visits it.
    assert model.sound_und_model.encoder.forward_calls == 1
    assert model.sound_und_model.projector.forward_calls == 1
    assert not model.embedding._forward_hooks

    output.logits.sum().backward()
    projector_grad = model.sound_und_model.projector.linear.weight.grad
    assert projector_grad is not None
    assert torch.count_nonzero(projector_grad) == 0
    assert model.sound_und_model.encoder.scale.grad is None


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("use_inputs_embeds", [False, True])
def test_trainable_audio_encoder_connects_on_vision_batches_without_global_patches(use_inputs_embeds: bool) -> None:
    model = _FakeRawReasoner()
    model.sound_und_model.encoder.requires_grad_(True)
    other_model = _FakeRawReasoner()
    for instance in (model, other_model):
        patch_reasoner_audio_forward(instance, audio_token_id=_AUDIO_TOKEN_ID, model_type="qwen3_vl")
    input_ids = torch.tensor([[1, _IMAGE_TOKEN_ID, 3]])  # [1,3]
    kwargs: dict[str, Any] = {"input_ids": input_ids, "pixel_values": torch.ones(1, _HIDDEN_SIZE)}  # [1,D]
    if use_inputs_embeds:
        kwargs["inputs_embeds"] = model.embedding(input_ids)  # [1,3,D]
    output = model(**kwargs)
    expected = other_model(**kwargs)
    assert torch.equal(output.logits, expected.logits)
    output.logits.sum().backward()
    for parameter in model.sound_und_model.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) == 0
    assert model.sound_und_model.encoder.forward_calls == 1
    assert model.sound_und_model.projector.forward_calls == 1
    assert not model.embedding._forward_hooks
    # The other instance keeps its frozen encoder, which runs the same dummy.
    assert other_model.sound_und_model.encoder.forward_calls == 1
    assert other_model.sound_und_model.projector.forward_calls == 1


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("trainable_encoder", [False, True])
def test_audio_encoder_dummy_runs_without_grad_for_collective_alignment(
    training: bool, trainable_encoder: bool
) -> None:
    model = _FakeRawReasoner()
    model.sound_und_model.encoder.requires_grad_(trainable_encoder)
    model.train(training)
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type="qwen3_vl")
    with torch.no_grad():
        model(torch.tensor([[1, 2]]))
    assert model.sound_und_model.encoder.forward_calls == 1
    assert model.sound_und_model.projector.forward_calls == 1
    assert not model.embedding._forward_hooks


@pytest.mark.L0
@pytest.mark.CPU
def test_trainable_audio_encoder_hook_removed_after_forward_failure() -> None:
    model = _FakeRawReasoner()
    model.sound_und_model.encoder.requires_grad_(True)
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type="qwen3_vl")
    with pytest.raises(IndexError):
        model(torch.tensor([[1000]]))
    assert not model.embedding._forward_hooks


class _FakeFusedReasoner(_FakeRawReasoner):
    _cosmos_fused_weighted_ce: bool = True

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:  # input_ids: [B,T]
        output = super().forward(input_ids=input_ids, **kwargs)
        assert isinstance(output, _FakeReasonerOutput)
        return SimpleNamespace(loss=output.logits.sum())  # scalar


@pytest.mark.L0
@pytest.mark.CPU
def test_fused_no_audio_connects_frozen_encoder_projector_to_loss() -> None:
    model = _FakeFusedReasoner()
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type="qwen3_vl")
    output = model(torch.tensor([[1, 2, 3]]))  # scalar loss
    output.loss.backward()
    gradient = model.sound_und_model.projector.linear.weight.grad  # [D,D] or None
    assert gradient is not None and torch.count_nonzero(gradient) == 0
    assert model.sound_und_model.encoder.forward_calls == 1
    assert model.sound_und_model.projector.forward_calls == 1
    assert not model.embedding._forward_hooks


@pytest.mark.L0
@pytest.mark.CPU
def test_select_clips_keeps_whole_clips_holding_a_needed_token() -> None:
    audio_token_lengths = torch.tensor([2, 3, 1])  # [N_clip]
    token_needed = torch.tensor([False, True, False, False, False, False])  # [N_audio]

    clip_selected, token_selected = select_clips(audio_token_lengths, token_needed)

    assert clip_selected.tolist() == [True, False, False]
    assert token_selected.tolist() == [True, True, False, False, False, False]
    with pytest.raises(ValueError, match="audio tokens"):
        select_clips(audio_token_lengths, token_needed[:-1])


@pytest.mark.L0
@pytest.mark.CPU
def test_span_local_audio_matches_the_full_encode_inside_each_span(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each context-parallel rank encodes only its span's clips; the decoder slice sees the same inputs."""
    audio = _AUDIO_TOKEN_ID
    # Clip 0 (2 tokens) lies in the second span, clip 1 (3 tokens) crosses spans three and four.
    input_ids = torch.tensor([[1, 2, audio, audio, 3, audio, audio, audio]])  # [1,8]
    torch.manual_seed(0)
    audio_features = torch.randn(2, 3, _HIDDEN_SIZE)  # [N_clip,T,M]
    audio_kwargs = {
        "audio_features": audio_features,
        "audio_feature_lengths": torch.tensor([2, 3]),
        "audio_token_lengths": torch.tensor([2, 3]),
        "audio_sample_token_lengths": torch.tensor([5]),
    }
    span_weight = torch.randn(2, _HIDDEN_SIZE)  # [N_span,D]
    projector_weight = torch.randn(_HIDDEN_SIZE, _HIDDEN_SIZE)  # [D,D]

    def run(span: slice | None) -> tuple[torch.Tensor, torch.Tensor, int]:
        model = _FakeRawReasoner()
        with torch.no_grad():
            model.sound_und_model.projector.linear.weight.copy_(projector_weight)
        patch_reasoner_audio_forward(model, audio_token_id=audio, model_type="qwen3_vl")
        if span is not None:
            monkeypatch.setattr(model.sound_und_model, "supports_span_local_audio", True, raising=False)
            monkeypatch.setattr(model, "_cosmos_cp_local_audio_group", object(), raising=False)
            monkeypatch.setattr(adapters, "local_token_span", lambda length, group: (span.start, 2))
        model(input_ids=input_ids, **audio_kwargs)
        return (
            model.last_forward["inputs_embeds"],
            model.sound_und_model.projector.linear.weight,
            (model.sound_und_model.encoder.forward_calls),
        )

    for rank, expected_clips in enumerate([0, 1, 1, 1]):
        span = slice(2 * rank, 2 * rank + 2)
        full_embeddings, full_weight, _ = run(None)  # [1,8,D], [D,D]
        local_embeddings, local_weight, encoder_calls = run(span)  # [1,8,D], [D,D]
        # Every rank runs the audio tower once, a dummy call on the rank without audio in its span.
        assert encoder_calls == 1, rank
        torch.testing.assert_close(local_embeddings[:, span], full_embeddings[:, span])
        is_audio = input_ids[0] == audio  # [8]
        outside = torch.ones(8, dtype=torch.bool)  # [8]
        outside[span] = False
        zero_rows = local_embeddings[0, is_audio & outside]  # [N_outside_audio,D]
        if expected_clips == 1 and rank >= 2:
            # Clip 1 is encoded whole by both ranks it crosses; only clip 0's rows are zero.
            assert torch.count_nonzero(local_embeddings[0, 2:4]) == 0
        else:
            assert torch.count_nonzero(zero_rows) == 0
        (full_grad,) = torch.autograd.grad((full_embeddings[0, span] * span_weight).sum(), full_weight)
        (local_grad,) = torch.autograd.grad((local_embeddings[0, span] * span_weight).sum(), local_weight)
        torch.testing.assert_close(local_grad, full_grad)

    model = _FakeRawReasoner()
    patch_reasoner_audio_forward(model, audio_token_id=audio, model_type="qwen3_vl")
    monkeypatch.setattr(model, "_cosmos_cp_local_audio_group", object(), raising=False)
    monkeypatch.setattr(adapters, "local_token_span", lambda length, group: (0, 2))
    # No capability declaration: use every clip even with a CP group.
    with torch.no_grad():
        model.sound_und_model.projector.linear.weight.copy_(projector_weight)
    model(input_ids=input_ids, **audio_kwargs)
    torch.testing.assert_close(model.last_forward["inputs_embeds"][0, is_audio], full_embeddings[0, is_audio])
    monkeypatch.setattr(model.sound_und_model, "supports_span_local_audio", True, raising=False)
    with pytest.raises(ValueError, match="one complete row"):
        model(
            input_ids=torch.cat([input_ids, input_ids]),
            audio_features=torch.cat([audio_features, audio_features]),
            audio_feature_lengths=torch.tensor([2, 3, 2, 3]),
            audio_token_lengths=torch.tensor([2, 3, 2, 3]),
            audio_sample_token_lengths=torch.tensor([5, 5]),
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("other_length", [54, 672])
def test_span_local_short_clip_preserves_conv_padding(other_length: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Selecting the first clip must preserve its full-pack convolution boundary and gradients."""
    torch.manual_seed(42)
    model = Qwen3OmniAudioModel(_get_tiny_audio_config()).train()
    # Isolate the real stem from eager attention, which ignores packed window boundaries on CPU.
    model.encoder.encoder.layers = nn.ModuleList()
    features = torch.randn(2, other_length + 3, 128)  # Deliberately padded beyond both valid lengths.
    lengths = torch.tensor([22, other_length])
    tokens = get_qwen3_omni_audio_output_lengths(lengths)
    ids = torch.zeros(1, 256, dtype=torch.long)
    ids[0, : tokens[0]] = 1
    ids[0, 128 : 128 + tokens[1]] = 1
    monkeypatch.setattr(adapters, "local_token_span", lambda length, group: (0, 128))

    full, _ = model(features, lengths, tokens)
    expected = full[0, : tokens[0]]
    conv = model.encoder.encoder.conv2d1
    with patch.object(conv, "forward", wraps=conv.forward) as stem:
        local = adapters._span_local_audio_embeddings(
            SimpleNamespace(sound_und_model=model), ids, features, lengths, tokens, 1, None, features.dtype
        )[: tokens[0]]
    # Only one clip is encoded, at the same chunk width the full pack used.
    assert stem.call_args.args[0].shape == (1, 1, 128, min(other_length, 100))
    weight = conv.weight
    expected_grad = torch.autograd.grad(expected.sum(), weight)[0]
    local_grad = torch.autograd.grad(local.sum(), weight)[0]
    torch.testing.assert_close(local, expected, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(local_grad, expected_grad, atol=1e-8, rtol=1e-4)


@pytest.mark.L0
@pytest.mark.CPU
def test_eager_qwen_keeps_all_clips_under_cp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Eager attention needs the other clip even when only the first clip belongs to this rank."""
    torch.manual_seed(42)
    config = _get_tiny_audio_config()
    config.out_hidden_size = _HIDDEN_SIZE
    model = _FakeRawReasoner()
    tower = Qwen3OmniAudioModel(config).train()
    monkeypatch.setattr(model, "sound_und_model", tower)
    patch_reasoner_audio_forward(model, audio_token_id=_AUDIO_TOKEN_ID, model_type="qwen3_vl")
    lengths = torch.tensor([16, 16])
    ids = torch.tensor([[_AUDIO_TOKEN_ID, _AUDIO_TOKEN_ID, 1, 2] * 2])
    kwargs = {
        "audio_features": torch.randn(2, 16, 128),
        "audio_feature_lengths": lengths,
        "audio_token_lengths": get_qwen3_omni_audio_output_lengths(lengths),
        "audio_sample_token_lengths": torch.tensor([4]),
    }
    model(input_ids=ids, **kwargs)
    full = model.last_forward["inputs_embeds"][:, :2]
    monkeypatch.setattr(model, "_cosmos_cp_local_audio_group", object(), raising=False)
    monkeypatch.setattr(adapters, "local_token_span", lambda length, group: (0, 4))
    model(input_ids=ids, **kwargs)
    local = model.last_forward["inputs_embeds"][:, :2]
    torch.testing.assert_close(local, full, atol=0, rtol=0)
    weight = tower.encoder.encoder.conv2d1.weight
    torch.testing.assert_close(torch.autograd.grad(local.sum(), weight)[0], torch.autograd.grad(full.sum(), weight)[0])
    assert not tower.supports_span_local_audio
    monkeypatch.setattr(tower.encoder.encoder.config, "_attn_implementation", "flash_attention_2")
    assert tower.supports_span_local_audio
