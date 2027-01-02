# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Backend-neutral placeholder validation and raw-HF forward integration for audio tokens."""

import inspect
from functools import wraps
from typing import Any

import torch

from cosmos_framework.model.reasoner.qwen3_vl.utils import insert_placeholder_rows
from cosmos_framework.parallelism.vlm_context_parallel import local_token_span


def merge_audio_embeddings(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    audio_embeddings: torch.Tensor,
    audio_token_id: int,
) -> torch.Tensor:
    """Return token embeddings with audio placeholders replaced in row-major order.

    The placeholder count is checked against the feature rows on the device (``insert_placeholder_rows``), so the
    merge, forward and backward, never waits for the GPU.
    """
    return insert_placeholder_rows(inputs_embeds, input_ids == int(audio_token_id), audio_embeddings.flatten(0, -2))


def _restrict_token_embedding_gradients(
    input_ids: torch.Tensor,
    token_embeddings: torch.Tensor,
    trainable_token_ids: tuple[int, ...],
) -> torch.Tensor:  # input_ids: [B,N], token_embeddings: [B,N,D], returns: [B,N,D]
    """Preserve embedding values while limiting gradients to selected token positions."""
    if not torch.is_grad_enabled() or not token_embeddings.requires_grad:
        return token_embeddings

    trainable_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)  # [B,N]
    for token_id in trainable_token_ids:
        trainable_token_mask = trainable_token_mask | (input_ids == token_id)  # [B,N]
    gradient_mask = trainable_token_mask.unsqueeze(-1)  # [B,N,1]
    return torch.where(gradient_mask, token_embeddings, token_embeddings.detach())  # [B,N,D]


def merge_projected_audio_embeddings(
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    projected_audio_embeddings: torch.Tensor,
    audio_embedding_lengths: torch.Tensor,
    audio_sample_token_lengths: torch.Tensor,
    audio_token_id: int,
) -> torch.Tensor:
    """Flatten valid projected clips and merge them into independent text rows.

    ``projected_audio_embeddings`` and ``audio_embedding_lengths`` are ordered
    clip row-major: all clips belonging to text row 0, then row 1, and so on.
    ``audio_sample_token_lengths`` records the total valid audio tokens assigned
    to every text row, including zeros for rows without audio. The per-row check
    prevents a globally balanced batch from silently moving audio features
    across sample boundaries.
    """
    num_clips, padded_audio_time, _ = projected_audio_embeddings.shape
    batch_size = input_ids.shape[0]
    expected_length_shapes = {
        "audio_embedding_lengths": (num_clips,),
        "audio_sample_token_lengths": (batch_size,),
    }
    for name, lengths in (
        ("audio_embedding_lengths", audio_embedding_lengths),
        ("audio_sample_token_lengths", audio_sample_token_lengths),
    ):
        if lengths.shape != expected_length_shapes[name]:
            raise ValueError(f"{name} must have shape {expected_length_shapes[name]}, got {tuple(lengths.shape)}")
    if torch.any(audio_embedding_lengths <= 0):
        raise ValueError("audio_embedding_lengths values must be positive")
    if torch.any(audio_embedding_lengths > padded_audio_time):
        raise ValueError("audio_embedding_lengths cannot exceed the padded audio time dimension")
    if torch.any(audio_sample_token_lengths < 0):
        raise ValueError("audio_sample_token_lengths values must be non-negative")

    total_clip_tokens = int(audio_embedding_lengths.sum().item())
    total_sample_tokens = int(audio_sample_token_lengths.sum().item())
    if total_clip_tokens != total_sample_tokens:
        raise ValueError(
            "audio_embedding_lengths and audio_sample_token_lengths must have the same total: "
            f"{total_clip_tokens} != {total_sample_tokens}"
        )

    actual_sample_tokens = (input_ids == int(audio_token_id)).sum(dim=1)
    expected_sample_tokens = audio_sample_token_lengths.to(dtype=actual_sample_tokens.dtype)
    if not torch.equal(actual_sample_tokens, expected_sample_tokens):
        raise ValueError(
            "audio placeholder count must match audio_sample_token_lengths for every text row: "
            f"placeholders={actual_sample_tokens.tolist()}, "
            f"audio_sample_token_lengths={audio_sample_token_lengths.tolist()}"
        )

    valid_audio_mask = torch.arange(padded_audio_time, device=projected_audio_embeddings.device).unsqueeze(0) < (
        audio_embedding_lengths.unsqueeze(1)
    )
    flattened_audio_embeddings = projected_audio_embeddings[valid_audio_mask]

    return merge_audio_embeddings(
        input_ids,
        inputs_embeds,
        flattened_audio_embeddings,
        int(audio_token_id),
    )


def select_clips(
    audio_token_lengths: torch.Tensor,  # [N_clip]
    token_needed: torch.Tensor,  # [N_audio] bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the clips that hold at least one needed audio token.

    A clip is one row of the audio batch; the audio tower encodes rows independently, so encoding a
    subset reproduces their features when the tower retains the full batch's padding geometry.

    Args:
        audio_token_lengths: Audio tokens per clip, in the order of the audio placeholders.
        token_needed: Which audio tokens are needed, in placeholder order.

    Returns:
        ``(clip_selected, token_selected)``: boolean masks over the clips ``[N_clip]`` and over the audio
        tokens ``[N_audio]`` of the selected clips.
    """
    num_clips = audio_token_lengths.shape[0]
    clip_of_token = torch.repeat_interleave(
        torch.arange(num_clips, device=audio_token_lengths.device), audio_token_lengths
    )  # [N_audio]
    if clip_of_token.shape[0] != token_needed.shape[0]:
        raise ValueError(
            f"audio_token_lengths describe {clip_of_token.shape[0]} audio tokens, token_needed has "
            f"{token_needed.shape[0]}"
        )
    clip_selected = torch.zeros(num_clips, dtype=torch.bool, device=audio_token_lengths.device)  # [N_clip]
    clip_selected[clip_of_token[token_needed]] = True
    return clip_selected, clip_selected[clip_of_token]


def _span_local_audio_embeddings(
    model: Any,
    input_ids: torch.Tensor,  # [1,N]
    audio_features: torch.Tensor,  # [N_clip,T,M]
    audio_feature_lengths: torch.Tensor,  # [N_clip]
    audio_token_lengths: torch.Tensor,  # [N_clip]
    audio_token_id: int,
    group: Any,
    embedding_dtype: torch.dtype,
) -> torch.Tensor:  # returns [N_audio,D]
    """Encode only the clips with an audio token in this context-parallel rank's token span.

    Context parallelism keeps this rank's contiguous token span of the row. Rows of the other clips stay
    zero: the context-parallel slice drops them before the decoder.
    """
    if input_ids.shape[0] != 1:
        raise ValueError("Span-local audio encoding requires one complete row shaped [1,N]")
    span_start, span_length = local_token_span(input_ids.shape[1], group)
    positions = (input_ids[0] == int(audio_token_id)).nonzero(as_tuple=True)[0]  # [N_audio]
    token_needed = (positions >= span_start) & (positions < span_start + span_length)  # [N_audio]
    clip_selected, token_selected = select_clips(audio_token_lengths, token_needed)
    if bool(clip_selected.any()):
        # Some convolutional towers derive their padding from the longest valid clip in the pack.
        # Keep that boundary even when this rank only encodes shorter clips.
        padding: dict[str, torch.Tensor] = {}
        if getattr(model.sound_und_model, "requires_full_audio_max_length", False):
            padding["full_audio_max_length"] = audio_feature_lengths.max()
        projected, embedding_lengths = model.sound_und_model(
            audio_features=audio_features[clip_selected],
            audio_feature_lengths=audio_feature_lengths[clip_selected],
            audio_token_lengths=audio_token_lengths[clip_selected],
            **padding,
        )  # [N_selected_clip,T_out,D], [N_selected_clip]
        # Checked on the device: comparing on the host would wait for the GPU once per micro-step.
        torch._assert_async(
            (embedding_lengths.to(audio_token_lengths) == audio_token_lengths[clip_selected]).all(),
            "audio embedding lengths must match audio_token_lengths for every clip",
        )
        valid = torch.arange(projected.shape[1], device=projected.device).unsqueeze(0) < embedding_lengths.to(
            projected.device
        ).unsqueeze(1)  # [N_selected_clip,T_out]
        selected = projected[valid].to(dtype=embedding_dtype)  # [N_selected_audio,D]
        rows = token_selected.nonzero(as_tuple=True)[0]  # [N_selected_audio]
        return selected.new_zeros(token_selected.shape[0], selected.shape[-1]).index_copy(0, rows, selected)
    # No audio token in this span. Every rank must still call the audio tower once per step (FSDP
    # all-gathers stay in sync) and keep its parameters in the graph, as non-audio batches do.
    encoder_zero = _encoder_dummy_zero(model)  # scalar
    width = model.get_input_embeddings().weight.shape[-1]
    return torch.zeros(
        token_selected.shape[0], width, device=input_ids.device, dtype=embedding_dtype
    ) + encoder_zero.to(dtype=embedding_dtype)


_AUDIO_FORWARD_ARGUMENTS = (
    "audio_features",
    "audio_feature_lengths",
    "audio_token_lengths",
    "audio_sample_token_lengths",
)
_TIED_OUTPUT_PATCH_MARKER = "_cosmos_reasoner_boundary_only_output_patch"


def _get_bound_argument(
    bound_arguments: inspect.BoundArguments,
    signature: inspect.Signature,
    name: str,
) -> Any:
    if name in bound_arguments.arguments:
        return bound_arguments.arguments[name]
    for parameter_name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            return bound_arguments.arguments.get(parameter_name, {}).get(name)
    return None


def _set_bound_argument(
    bound_arguments: inspect.BoundArguments,
    signature: inspect.Signature,
    name: str,
    value: Any,
) -> None:
    if name in signature.parameters:
        bound_arguments.arguments[name] = value
        return
    for parameter_name, parameter in signature.parameters.items():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            extra_kwargs = bound_arguments.arguments.setdefault(parameter_name, {})
            extra_kwargs[name] = value
            return
    raise TypeError(f"The wrapped reasoner forward does not accept {name!r}")


def _compute_native_position_ids(
    model: torch.nn.Module,
    model_type: str,
    input_ids: torch.Tensor,
    bound_arguments: inspect.BoundArguments,
    signature: inspect.Signature,
) -> torch.Tensor:
    """Compute native multimodal positions while original token IDs still exist."""
    inner_model = getattr(model, "model", None)
    if inner_model is None or not callable(getattr(inner_model, "get_rope_index", None)):
        raise RuntimeError(f"Audio understanding requires {type(model).__name__}.model.get_rope_index for {model_type}")

    rope_kwargs = {
        "input_ids": input_ids,
        "image_grid_thw": _get_bound_argument(bound_arguments, signature, "image_grid_thw"),
        "video_grid_thw": _get_bound_argument(bound_arguments, signature, "video_grid_thw"),
        "attention_mask": _get_bound_argument(bound_arguments, signature, "attention_mask"),
    }
    if model_type == "nemotron_siglip2":
        cu_seqlens = _get_bound_argument(bound_arguments, signature, "cu_seqlens")
        if cu_seqlens is not None:
            rope_kwargs["cu_seqlens"] = cu_seqlens

    position_ids, rope_deltas = inner_model.get_rope_index(**rope_kwargs)
    inner_model.rope_deltas = rope_deltas
    return position_ids


def _encoder_dummy_zero(model: Any) -> torch.Tensor:  # returns scalar
    """Exercise the audio tower before the vision/LLM forward on non-audio batches."""
    # Raw HF models and registered audio backends expose these attributes dynamically.
    encoder = model.sound_und_model.encoder
    # Ranks can have different modalities, in training and in validation. A sharded
    # encoder, frozen or trainable, must participate in forward collectives on every
    # rank, even under eval/no_grad.
    reference = next(encoder.parameters())  # [...]
    lengths = torch.tensor([100], device=reference.device, dtype=torch.long)  # [1]
    features = torch.zeros(
        1, 100, encoder.config.num_mel_bins, device=reference.device, dtype=reference.dtype
    )  # [1,100,M]
    # Call the encoder and the projector themselves. The composed audio model also checks
    # the processor's token lengths, whose rule differs per backend and has no use here.
    encoded, _ = encoder(features, lengths)  # [1,T,H], [1]
    projector = model.sound_und_model.projector
    projected = projector(encoded.to(dtype=next(projector.parameters()).dtype))  # [1,T,D]
    return projected.sum() * 0  # scalar


def _make_detached_weight_forward() -> Any:
    def detached_weight_forward(self: torch.nn.Linear, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(hidden_states, self.weight.detach(), self.bias)  # [...,V]

    return detached_weight_forward


def _make_reasoner_audio_forward(
    original_forward: Any,
    original_signature: inspect.Signature,
    model_type: str,
    audio_token_id: int,
    normalized_trainable_token_ids: tuple[int, ...],
) -> Any:
    @wraps(original_forward)
    def patched_forward(self: torch.nn.Module, *args: Any, **kwargs: Any) -> Any:
        audio_arguments = {name: kwargs.pop(name, None) for name in _AUDIO_FORWARD_ARGUMENTS}
        has_any_audio_argument = any(value is not None for value in audio_arguments.values())
        has_all_audio_arguments = all(value is not None for value in audio_arguments.values())
        if has_any_audio_argument and not has_all_audio_arguments:
            raise ValueError(f"{', '.join(_AUDIO_FORWARD_ARGUMENTS)} must be provided together")

        bound_arguments = original_signature.bind_partial(*args, **kwargs)
        input_ids = _get_bound_argument(bound_arguments, original_signature, "input_ids")
        inputs_embeds = _get_bound_argument(bound_arguments, original_signature, "inputs_embeds")

        if not has_all_audio_arguments:
            if isinstance(input_ids, torch.Tensor) and torch.any(input_ids == int(audio_token_id)):
                raise ValueError("Reasoner input contains audio placeholders, but audio inputs were not provided")
            if normalized_trainable_token_ids and self.training and torch.is_grad_enabled():
                raise ValueError("Boundary-token-only training requires audio inputs on every training batch")
            encoder_zero = _encoder_dummy_zero(self)  # scalar

            # Keep the audio graph ahead of vision/LLM backward, without changing
            # native token IDs, multimodal positions, or another model instance.
            def connect(_module: torch.nn.Module, _inputs: Any, embeddings: torch.Tensor) -> torch.Tensor:
                # embeddings: [B,N,D], returns [B,N,D]
                return embeddings + encoder_zero.to(device=embeddings.device, dtype=embeddings.dtype)  # [B,N,D]

            if inputs_embeds is not None:
                connected = connect(self, (), inputs_embeds)  # [B,N,D]
                _set_bound_argument(bound_arguments, original_signature, "inputs_embeds", connected)
                return original_forward(*bound_arguments.args, **bound_arguments.kwargs)
            hook = getattr(self, "get_input_embeddings")().register_forward_hook(connect)
            try:
                return original_forward(*args, **kwargs)
            finally:
                hook.remove()

        if not isinstance(input_ids, torch.Tensor):
            raise ValueError("input_ids must be provided when audio inputs are provided")
        if inputs_embeds is not None:
            raise ValueError("Audio inputs cannot be combined with caller-provided inputs_embeds")

        token_embeddings = self.get_input_embeddings()(input_ids)  # [B,N,D]
        if normalized_trainable_token_ids:
            token_embeddings = _restrict_token_embedding_gradients(  # [B,N,D]
                input_ids,
                token_embeddings,
                normalized_trainable_token_ids,
            )
        encoder_parameter = next(self.sound_und_model.encoder.parameters(), None)
        encoder_dtype = encoder_parameter.dtype if encoder_parameter is not None else token_embeddings.dtype
        local_audio_group = getattr(self, "_cosmos_cp_local_audio_group", None)
        # Only opt in if encoding a clip is independent of the other clips in the batch.
        # Check at forward time because a frozen encoder can stay in eval while its projector trains.
        if local_audio_group is not None and getattr(self.sound_und_model, "supports_span_local_audio", False):
            # Only ``parallelize.apply_cp`` sets the group, on a model whose complete row reaches this
            # forward and is sliced across the context-parallel group at decoder entry.
            audio_sample_token_lengths = audio_arguments["audio_sample_token_lengths"].to(device=input_ids.device)
            actual_sample_tokens = (input_ids == int(audio_token_id)).sum(dim=1)  # [B]
            # Checked on the device: comparing on the host would wait for the GPU once per micro-step.
            torch._assert_async(
                (actual_sample_tokens == audio_sample_token_lengths.to(actual_sample_tokens.dtype)).all(),
                "audio placeholder count must match audio_sample_token_lengths for every text row",
            )
            merged_embeddings = merge_audio_embeddings(
                input_ids,
                token_embeddings,
                _span_local_audio_embeddings(
                    self,
                    input_ids,
                    audio_arguments["audio_features"].to(device=token_embeddings.device, dtype=encoder_dtype),
                    audio_arguments["audio_feature_lengths"].to(device=token_embeddings.device),
                    audio_arguments["audio_token_lengths"].to(device=token_embeddings.device),
                    int(audio_token_id),
                    local_audio_group,
                    token_embeddings.dtype,
                ),
                int(audio_token_id),
            )
        else:
            projected_audio, audio_embedding_lengths = self.sound_und_model(
                audio_features=audio_arguments["audio_features"].to(
                    device=token_embeddings.device,
                    dtype=encoder_dtype,
                ),
                audio_feature_lengths=audio_arguments["audio_feature_lengths"].to(device=token_embeddings.device),
                audio_token_lengths=audio_arguments["audio_token_lengths"].to(device=token_embeddings.device),
            )
            projected_audio = projected_audio.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
            merged_embeddings = merge_projected_audio_embeddings(
                input_ids,
                token_embeddings,
                projected_audio,
                audio_embedding_lengths.to(device=token_embeddings.device),
                audio_arguments["audio_sample_token_lengths"].to(device=token_embeddings.device),
                int(audio_token_id),
            )

        position_ids = _get_bound_argument(bound_arguments, original_signature, "position_ids")
        if position_ids is None:
            position_ids = _compute_native_position_ids(
                self,
                model_type,
                input_ids,
                bound_arguments,
                original_signature,
            )
        _set_bound_argument(bound_arguments, original_signature, "input_ids", None)
        _set_bound_argument(bound_arguments, original_signature, "inputs_embeds", merged_embeddings)
        _set_bound_argument(bound_arguments, original_signature, "position_ids", position_ids)
        return original_forward(*bound_arguments.args, **bound_arguments.kwargs)

    return patched_forward


__all__ = ["merge_audio_embeddings", "merge_projected_audio_embeddings"]
