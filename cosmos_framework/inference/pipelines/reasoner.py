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

import time  # noqa: I001
from typing import Any, Optional

import torch
from cosmos_framework.inference.optimization.cache import ReasonerKVCache
from cosmos_framework.inference.pipelines.nemotron_reasoner import (
    prepare_multimodal_reasoner_inputs as _nemotron_prepare_multimodal_reasoner_inputs,
)
from cosmos_framework.inference.sampling.decoding_policy import _all_ranks_finished, _sample_next_token
from cosmos_framework.model.reasoner.qwen3_vl.adapters import (
    get_image_features,
    get_placeholder_mask,
    get_rope_index,
)
from cosmos_framework.runtime.logging import log
from torch import nn


def prepare_multimodal_reasoner_inputs(
    causal_lm: Any,
    input_ids: torch.Tensor,  # [B,T_prompt]
    pixel_values: torch.Tensor | None = None,  # [N_patches,C,H,W]
    image_grid_thw: torch.Tensor | None = None,  # [num_images,3]
    pixel_values_videos: torch.Tensor | None = None,  # [N_patches,C,H,W]
    video_grid_thw: torch.Tensor | None = None,  # [num_videos,3]
    attention_mask: Optional[torch.Tensor] = None,
) -> tuple[
    torch.Tensor,  # inputs_embeds [B,T_prompt,hidden_size]
    torch.Tensor,  # visual_pos_masks [B,T_prompt] bool
    list[torch.Tensor],  # deepstack_visual_embeds (per deepstack layer)
    torch.Tensor,  # position_ids
    torch.Tensor,  # mrope_position_deltas
]:
    """Build the I2V prefill inputs for the reasoner-only autoregressive path.

    Bundles the standard Qwen3-VL multimodal preprocessing recipe — text
    embed → visual encode → ``masked_scatter`` of image features →
    derive ``visual_pos_masks`` → align deepstack embeds to the
    embeddings device/dtype → multimodal rope index — into the single
    helper that the reasoner-only AR generation path
    (``unified_mot._impl_generate_reasoner_text``) needs for its
    image-conditioned prefill step.

    Functionally mirrors the inline preprocessing in HuggingFace's
    ``Qwen3VLModel.forward`` (the ``pixel_values`` branch plus the
    ``image_mask``-only aggregation branch and the prefill
    ``get_rope_index`` call) but stops short of running the language
    model — the caller feeds the returned tensors into
    ``*TextModel.reasoner_forward`` instead of HF's full
    ``self.language_model(...)`` forward, so HF's
    ``past_key_values`` / ``cache_position`` lifecycle is replaced by
    the AR loop's :class:`ReasonerKVCache` lifecycle.  Either the
    image pair (``pixel_values`` + ``image_grid_thw``) or the
    video pair (``pixel_values_videos`` + ``video_grid_thw``) is consumed —
    not both. The video recipe mirrors the image recipe but routes through
    the video placeholder mask and ``video_grid_thw`` rope index.

    Validation: ``get_placeholder_mask`` raises ``ValueError`` if the
    number of image placeholder tokens in ``input_ids`` does not match
    the number of visual features produced by ``causal_lm.visual``.

    Args:
        causal_lm: A ``*ForCausalLM`` instance providing
            ``model.embed_tokens`` / ``visual`` / ``config``.  Must
            already have a vision tower attached (``causal_lm.visual``);
            language-only or combined checkpoints without one should be
            rejected by the caller before invoking this helper.
        input_ids: ``[B, T_prompt]`` integer token ids of the prompt.
            Must contain ``causal_lm.config.image_token_id`` placeholder
            tokens (one per patch *after* spatial merging) where the
            image features get scattered in.
        pixel_values: ``[N_patches, C, H, W]`` image patches
            concatenated across the whole batch (the layout
            ``Qwen3VLProcessor`` emits — pass it through unchanged).
            Moved to the embeddings device internally.
        image_grid_thw: ``[num_images, 3]`` long tensor giving
            ``(t, h, w)`` per image as produced by
            ``Qwen3VLProcessor``.  ``num_images`` is the total image
            count across the batch.  Moved to the embeddings device
            internally.
        attention_mask: Optional ``[B, T_prompt]`` attention mask
            forwarded to ``get_rope_index`` so positions of pad tokens
            are clamped correctly under multimodal rope.

    Returns:
        ``(inputs_embeds, visual_pos_masks, deepstack_visual_embeds,
        position_ids, mrope_position_deltas)``:
            inputs_embeds: ``[B, T_prompt, hidden_size]`` text
                embeddings with image features scattered into the
                placeholder positions.
            visual_pos_masks: ``[B, T_prompt]`` bool mask of visual
                token positions (consumed by per-layer deepstack
                additions inside ``reasoner_forward``).
            deepstack_visual_embeds: list of per-deepstack-layer
                tensors aligned to the embeddings device/dtype.
            position_ids: Multimodal rope position ids in the layout
                produced by ``get_rope_index``.
            mrope_position_deltas: Per-sample rope delta used by the
                caller to extend positions during decode.
    """
    if pixel_values is None and pixel_values_videos is None:
        raise ValueError(
            "prepare_multimodal_reasoner_inputs: exactly one of (pixel_values, image_grid_thw) "
            "or (pixel_values_videos, video_grid_thw) must be provided."
        )
    is_video = pixel_values_videos is not None
    inputs_embeds = causal_lm.model.embed_tokens(input_ids).clone()  # [B,T_prompt,hidden_size]

    if is_video:
        pixel_values_videos = pixel_values_videos.to(device=inputs_embeds.device)
        video_grid_thw = video_grid_thw.to(device=inputs_embeds.device)
        # get_video_features == get_image_features (same visual tower); reuse the free helper.
        video_embeds, deepstack_visual_embeds = get_image_features(causal_lm, pixel_values_videos, video_grid_thw)
        video_embeds = torch.cat(video_embeds, dim=0).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        _image_mask, video_mask = get_placeholder_mask(
            causal_lm,
            input_ids,
            inputs_embeds=inputs_embeds,
            video_features=video_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)  # [B,T_prompt,hidden_size]
        visual_pos_masks = video_mask[..., 0]  # [B,T_prompt]
    else:
        pixel_values = pixel_values.to(device=inputs_embeds.device)
        image_grid_thw = image_grid_thw.to(device=inputs_embeds.device)
        image_embeds, deepstack_visual_embeds = get_image_features(causal_lm, pixel_values, image_grid_thw)
        image_embeds = torch.cat(image_embeds, dim=0).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        image_mask, _video_mask = get_placeholder_mask(
            causal_lm,
            input_ids,
            inputs_embeds=inputs_embeds,
            image_features=image_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)  # [B,T_prompt,hidden_size]
        visual_pos_masks = image_mask[..., 0]  # [B,T_prompt]

    deepstack_visual_embeds = [
        embed.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype) for embed in deepstack_visual_embeds
    ]

    position_ids, mrope_position_deltas = get_rope_index(
        causal_lm,
        input_ids=input_ids,
        image_grid_thw=None if is_video else image_grid_thw,
        video_grid_thw=video_grid_thw if is_video else None,
        attention_mask=attention_mask,
    )

    return inputs_embeds, visual_pos_masks, deepstack_visual_embeds, position_ids, mrope_position_deltas


@torch.no_grad()
def _impl_generate_reasoner_text(
    causal_lm: nn.Module,
    input_ids: torch.Tensor,  # [B,T_prompt]
    max_new_tokens: int,
    *,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int | None = None,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: int | None = None,
    return_only_new_tokens: bool = False,
    prepare_multimodal_fn: Any = prepare_multimodal_reasoner_inputs,
) -> torch.Tensor:
    """Run a reasoner-tower autoregressive decode loop with a per-layer KV cache.

    ``prepare_multimodal_fn`` builds the image/video-conditioned prefill inputs
    (embeds + mrope positions). Defaults to the Qwen3-VL implementation; the
    Nemotron 3 Dense VL reasoner injects its own SigLIP2 variant so the same
    decode loop serves both families.

    The loop has two phases:
        1. Prefill — process the prompt in one forward pass. For I2V, this
           first reuses Qwen3-VL visual helpers to scatter image embeddings.
        2. Decode — repeatedly feed the just-sampled token (length 1) back
           through the model, attending to the cached K/V.

    Each sample maintains its own ``finished`` flag.  Once a sample emits an
    ``eos_token_id``, subsequent positions are filled with ``pad_token_id``;
    the loop exits early once every sample has finished.

    **Distributed semantics.**  Under multi-rank execution
    (``torch.distributed`` initialized, the model wrapped by FSDP via
    ``parallelize_unified_mot``), the early-exit decision is reduced
    across ranks via :func:`_all_ranks_finished` so every rank breaks
    out of the decode loop at the *same* iteration.  This guarantees
    the AR loop's FSDP all-gather collectives stay in lockstep even
    when ranks see different prompts (and therefore reach EOS at
    different decode steps).  Ranks that finish earlier keep iterating
    in lockstep with the slowest rank; their per-sample pad bookkeeping
    is unchanged, so already-finished samples on early-finishing ranks
    simply continue emitting ``pad_token_id`` until the slowest rank
    catches up.  The returned ``T_new`` therefore matches the
    *globally slowest* rank's decode length.

    Args:
        causal_lm: A ``*ForCausalLM`` instance providing ``embed_tokens``
            (via ``causal_lm.model``) and ``lm_head``.
        input_ids: ``[B, T_prompt]`` integer token ids of the prompt.
            For image conditioning, the prompt must contain
            ``model.config.image_token_id`` placeholder tokens (one per
            patch *after* spatial merging) where the image features get
            scattered in.
        pixel_values: Optional image inputs in the native Qwen3-VL image
            processor format: a single ``[N_patches, C, H, W]`` float
            tensor (``model.visual.dtype``) holding *all* image patches
            from *all* images in *all* samples in the batch, concatenated
            along the leading patch dimension.  ``N_patches`` equals
            ``sum_i(t_i * h_i * w_i)`` over the rows of
            ``image_grid_thw`` below.  This is the same layout that
            ``Qwen3VLProcessor`` emits — pass it through unchanged.
            Moved to the prompt's device internally.  ``None`` (default)
            means text-only prompt; in that case the multimodal prefill
            path is skipped entirely.  For video conditioning, pass ``pixel_values_videos`` +
            ``video_grid_thw`` instead (mutually exclusive with the image
            pair).
        image_grid_thw: Optional ``[num_images, 3]`` long tensor giving
            ``(t, h, w)`` — the temporal / height / width feature-grid
            size per image as produced by ``Qwen3VLProcessor`` (``t`` is
            typically 1 for still images).  ``num_images`` is the *total*
            image count across the entire batch, not per-sample.  Moved
            to the prompt's device internally.  Must be supplied together
            with ``pixel_values``; passing exactly one of the two raises
            ``ValueError``.  The number of image placeholder tokens in
            ``input_ids`` must equal
            ``sum_i(t_i * h_i * w_i) // model.visual.spatial_merge_size ** 2``;
            :func:`prepare_multimodal_reasoner_inputs` (which wraps
            :func:`get_placeholder_mask`) raises if this invariant is
            violated.  ``causal_lm.visual`` must exist when this is
            provided (a combined / language-only checkpoint without a
            vision tower will raise ``ValueError``).
        max_new_tokens: Maximum number of new tokens to generate per sample.
        eos_token_id: Token id (or list of ids) that terminates a sample.
            ``None`` disables early stopping.
        pad_token_id: Token id used to fill positions of finished samples
            so generated sequences can be returned as a single padded
            tensor.  Defaults to ``eos_token_id`` (or ``0`` if neither is
            provided).
        do_sample, temperature, top_k, top_p: Sampling controls.
        repetition_penalty: CTRL/HF-style multiplicative penalty
            applied to every logit at a vocab position seen in
            history (prompt + everything generated so far for this
            sample).  ``>1.0`` discourages repetition, ``<1.0``
            encourages it, ``1.0`` (default) is identity and skips
            all penalty bookkeeping.
        presence_penalty: OpenAI-style additive penalty applied once
            to every logit at a vocab position seen in history.
            ``>0`` discourages reuse, ``<0`` encourages it, ``0``
            (default) is identity.  Presence (binary), not frequency
            — appearing twice costs the same as appearing once.
            Both penalties are applied *before* the ``do_sample``
            argmax/multinomial branch, so they shift the greedy
            argmax too.  When both are at identity, no history mask
            is allocated and the loop is bit-identical to the
            un-penalized fast path. Repetition penalty uses prompt ∪
            output; presence penalty uses output only (OpenAI / vLLM
            convention).
        seed: Optional integer seed for the sampling RNG.  When provided
            (and ``do_sample=True``), a fresh ``torch.Generator`` is
            allocated on ``input_ids.device`` and seeded once with
            ``manual_seed(seed)``; this generator is threaded into every
            ``torch.multinomial`` call inside :func:`_sample_next_token`,
            making the decoded sequence reproducible across calls that
            share the same seed.  ``None`` (default) consumes the
            device's default RNG, preserving the pre-seed call surface
            and behavior.  Has no effect when ``do_sample=False``
            (greedy / argmax doesn't consume any RNG); the generator
            is still allocated in that case but is never read.  Under
            multi-rank execution, callers that need cross-rank agreement
            on the sampled tokens must pass the *same* ``seed`` on
            every rank — the generator is rank-local, so distinct seeds
            (or ``None``) produce per-rank divergent samples even
            though the prompts and logits agree.
        return_only_new_tokens: If ``True``, return only the generated
            suffix ``[B, T_new]``; otherwise return prompt + generated
            tokens ``[B, T_prompt + T_new]``.

    Returns:
        Token ids ``[B, T_prompt + T_new]`` (or ``[B, T_new]`` when
        ``return_only_new_tokens=True``).  ``T_new <= max_new_tokens``;
        early termination only occurs when every sample emits EOS.
    """
    if input_ids.dim() != 2 or input_ids.shape[1] < 1:
        raise ValueError(f"input_ids must have shape [B, T_prompt>=1], got {tuple(input_ids.shape)}")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    eos_ids: list[int] = []
    if isinstance(eos_token_id, int):
        eos_ids = [eos_token_id]
    elif eos_token_id is not None:
        eos_ids = [int(t) for t in eos_token_id]
    if pad_token_id is None:
        pad_token_id = eos_ids[0] if eos_ids else 0

    B = input_ids.shape[0]
    device = input_ids.device

    if max_new_tokens == 0:
        empty = input_ids.new_zeros((B, 0))
        return empty if return_only_new_tokens else input_ids.clone()

    model = causal_lm.model
    cache = ReasonerKVCache.empty(num_layers=len(model.layers))

    if (pixel_values is None) != (image_grid_thw is None):
        raise ValueError("pixel_values and image_grid_thw must be provided together.")
    if (pixel_values_videos is None) != (video_grid_thw is None):
        raise ValueError("pixel_values_videos and video_grid_thw must be provided together.")
    if pixel_values is not None and pixel_values_videos is not None:
        raise ValueError("Reasoner conditions on one medium at a time: pass image OR video, not both.")

    _prefill_start = time.time()

    mrope_position_deltas: torch.Tensor | None = None
    if pixel_values is None and pixel_values_videos is None:
        hidden = model.reasoner_forward(input_ids, cache=cache)  # [B,T_prompt,hidden_size]
    else:
        if not hasattr(causal_lm, "visual"):
            raise ValueError("Combined checkpoint does not include a visual module on the reasoner language model.")
        (
            inputs_embeds,
            visual_pos_masks,
            deepstack_visual_embeds,
            position_ids,
            mrope_position_deltas,
        ) = prepare_multimodal_fn(
            causal_lm,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        hidden = model.reasoner_forward(
            input_ids=None,
            cache=cache,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )  # [B,T_prompt,hidden_size]
    logits = causal_lm.lm_head(hidden[:, -1, :])  # [B,vocab_size]

    # seen_mask is seeded with prompt tokens (HF convention).
    # output_seen_mask stays empty until output tokens accumulate (OpenAI convention).
    seen_mask: torch.Tensor | None = None
    output_seen_mask: torch.Tensor | None = None
    if repetition_penalty != 1.0:
        seen_mask = torch.zeros(B, logits.size(-1), dtype=torch.bool, device=device)
        seen_mask.scatter_(1, input_ids, True)
    if presence_penalty != 0.0:
        output_seen_mask = torch.zeros(B, logits.size(-1), dtype=torch.bool, device=device)

    # Build a device-local ``torch.Generator`` only when an explicit
    # seed is supplied.  ``torch.multinomial(generator=None)`` falls
    # back to the device's default RNG, matching the pre-seed behavior
    # exactly, so an un-seeded call is bit-identical to the previous
    # signature.  We seed once here (not inside the decode loop) so
    # every multinomial draw consumes the same generator state — the
    # sequence of sampled tokens is then a deterministic function of
    # ``seed``, the logits, and the penalty masks.  Greedy decoding
    # (``do_sample=False``) doesn't touch the generator, so the
    # allocation is essentially free in that case.
    generator: torch.Generator | None = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))

    next_token = _sample_next_token(
        logits,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        seen_mask=seen_mask,
        output_seen_mask=output_seen_mask,
        generator=generator,
    )  # [B]
    # Fold the just-sampled token into both penalty histories.
    if seen_mask is not None:
        seen_mask.scatter_(1, next_token.unsqueeze(1), True)
    if output_seen_mask is not None:
        output_seen_mask.scatter_(1, next_token.unsqueeze(1), True)

    # Hoist invariants used by every decode step out of the loop body so we
    # don't pay per-iter Python and allocator overhead for what is in fact
    # step-invariant state.  Each of these used to be (re-)materialized
    # every iteration:
    #   * ``pad_tensor``  — replaces ``torch.full_like(next_token, pad_token_id)``
    #     in the per-step pad-fill of finished samples.  Allocator-free reuse.
    #   * ``eos_tensor`` — replaces the Python-level
    #     ``for t in eos_ids: finished = finished | (next_token == t)`` chain
    #     with one vectorized ``any(dim=-1)`` over a small EOS-id dim.  Also
    #     used as a guard to skip ``_all_ranks_finished`` entirely when no
    #     EOS ids are configured (the check can never trigger in that case,
    #     so the per-step ``.item()`` host-device sync is pure waste).
    #   * ``base_mrope_position_ids`` — replaces the per-step
    #     ``torch.full((B,1), cache.seq_len) + deltas.to(long)`` +
    #     ``unsqueeze(0).expand(3,-1,-1)`` chain with one scalar-add against
    #     a pre-expanded ``[3,B,1]`` view.
    pad_tensor = torch.full((B,), pad_token_id, dtype=next_token.dtype, device=device)
    eos_tensor: torch.Tensor | None = None
    if eos_ids:
        eos_tensor = torch.as_tensor(eos_ids, dtype=next_token.dtype, device=device)
    base_mrope_position_ids: torch.Tensor | None = None
    if mrope_position_deltas is not None:
        base_mrope_position_ids = mrope_position_deltas.to(dtype=torch.long).unsqueeze(0).expand(3, -1, -1)

    finished = torch.zeros(B, dtype=torch.bool, device=device)
    if eos_tensor is not None:
        finished |= (next_token.unsqueeze(-1) == eos_tensor).any(dim=-1)

    torch.cuda.synchronize()
    _prefill_time = time.time() - _prefill_start
    log.info(f"[generate_reasoner_text] prefill time: {_prefill_time:.2f} sec")

    _decode_start = time.time()
    # Pre-allocate the full ``[B, max_new_tokens]`` output buffer and write
    # per-step into it via scalar column indexing; this avoids the per-step
    # ``next_token.unsqueeze(1)`` alloc, the Python list append, and the
    # final ``torch.cat`` over the accumulated chunks.  We slice the buffer
    # at the end to honor any early-exit shrinkage.
    output_buf = torch.empty(B, max_new_tokens, dtype=next_token.dtype, device=device)
    output_buf[:, 0] = next_token
    num_generated = 1

    # Decode — feed one token at a time, attending to all cached K/V.
    for _ in range(max_new_tokens - 1):
        # Cross-rank early-exit: only break when every sample on every
        # rank has emitted EOS.  Under FSDP the loop body all-gathers
        # full weights every step, so a per-rank ``break`` would hang
        # the slower ranks on a collective the faster ranks never enter.
        # See ``_all_ranks_finished`` for the full rationale; on
        # single-process / non-distributed runs this reduces to the
        # original ``bool(finished.all())`` check.  When no ``eos_ids``
        # are configured ``finished`` stays all-False forever and the
        # check can never trigger, so we skip the per-step host-device
        # sync from ``_all_ranks_finished``'s ``.item()`` entirely.
        if eos_tensor is not None and _all_ranks_finished(finished):
            break
        step_input = next_token.unsqueeze(1)  # [B,1]
        position_ids = None
        if base_mrope_position_ids is not None:
            # Decode-step mrope position = cache.seq_len + per-sample delta.
            # cache.seq_len already grew by one with each previous decode step,
            # so the Nth decoded token (N>=0) lands at absolute position
            # ``T_prompt + N + delta``, matching HF's ``cache_position[0] + rope_deltas``.
            # Broadcasting a Python int onto the pre-expanded ``[3,B,1]``
            # view produces a fresh contiguous ``[3,B,1]`` long tensor in a
            # single elementwise kernel — strictly cheaper than the prior
            # ``torch.full + add + unsqueeze + expand`` chain.
            position_ids = base_mrope_position_ids + cache.seq_len
        hidden = model.reasoner_forward(step_input, cache=cache, position_ids=position_ids)  # [B,1,hidden_size]
        logits = causal_lm.lm_head(hidden[:, -1, :])  # [B,vocab_size]
        next_token = _sample_next_token(
            logits,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seen_mask=seen_mask,
            output_seen_mask=output_seen_mask,
            generator=generator,
        )  # [B]
        # Force pad on already-finished samples; finished stays True afterwards.
        # ``pad_tensor`` is hoisted above so we avoid the per-step
        # ``torch.full_like(next_token, pad_token_id)`` allocation.
        next_token = torch.where(finished, pad_tensor, next_token)
        # Record (post-pad) emitted token in both penalty histories. Finished
        # samples write pad_token_id, which is dead state and harmless.
        if seen_mask is not None:
            seen_mask.scatter_(1, next_token.unsqueeze(1), True)
        if output_seen_mask is not None:
            output_seen_mask.scatter_(1, next_token.unsqueeze(1), True)
        if eos_tensor is not None:
            # Vectorized EOS comparison: broadcast ``next_token`` (``[B,1]``)
            # against ``eos_tensor`` (``[E]``) and reduce-any across the
            # small E dim.  Equivalent to the previous Python OR chain
            # over ``eos_ids`` but builds only one transient tensor and a
            # single reduce, and updates ``finished`` in place.
            finished |= (next_token.unsqueeze(-1) == eos_tensor).any(dim=-1)
        output_buf[:, num_generated] = next_token
        num_generated += 1

    new_tokens_tensor = output_buf[:, :num_generated]  # [B,T_new]

    torch.cuda.synchronize()
    _decode_time = time.time() - _decode_start
    log.info(f"[generate_reasoner_text] decode time: {_decode_time:.2f} sec, number of tokens: {num_generated}")
    log.info(f"[generate_reasoner_text] average decode time per token: {_decode_time * 1e3 / num_generated:.2f} ms")

    if return_only_new_tokens:
        return new_tokens_tensor
    return torch.cat([input_ids, new_tokens_tensor], dim=1)  # [B,T_prompt+T_new]


# fmt: off
def generate_qwen3_vl_reasoner_text(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        seed: int | None = None,
        return_only_new_tokens: bool = False,
    ) -> torch.Tensor:
        """Autoregressively generate text tokens using only the reasoner tower.

        Handles both text-only and image-conditioned (I2V) prompts through a
        single entry point.  Pass ``pixel_values`` + ``image_grid_thw`` (and
        optionally ``attention_mask``) to drive image-conditioned prefill via
        the Qwen3-VL visual encoder; omit them for text-only prefill.  The
        two arguments are mutually required: passing exactly one raises
        ``ValueError`` inside :func:`_impl_generate_reasoner_text`.
        Video conditioning is also supported via ``pixel_values_videos`` +
        ``video_grid_thw``; the image and video pairs are mutually exclusive.

        Uses the und-pathway weights (those WITHOUT the ``_moe_gen`` suffix)
        plus the model-level ``embed_tokens`` / ``norm`` / ``lm_head``, and —
        for the I2V path — the visual encoder under ``self.visual``.  The
        generation pathway and all VFM-level multimodal embedders / heads
        (``vae2llm``, ``llm2vae``, etc.) are bypassed.  See
        :func:`_impl_generate_reasoner_text` for full argument docs.
        """
        return _impl_generate_reasoner_text(
            self,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            return_only_new_tokens=return_only_new_tokens,
        )

def generate_qwen3_vl_moe_reasoner_text(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        seed: int | None = None,
        return_only_new_tokens: bool = False,
    ) -> torch.Tensor:
        """Autoregressively generate text tokens using only the reasoner tower.

        Handles both text-only and image-conditioned (I2V) prompts through a
        single entry point.  Pass ``pixel_values`` + ``image_grid_thw`` (and
        optionally ``attention_mask``) to drive image-conditioned prefill via
        the Qwen3-VL visual encoder; omit them for text-only prefill.  The
        two arguments are mutually required: passing exactly one raises
        ``ValueError`` inside :func:`_impl_generate_reasoner_text`.
        Video conditioning is also supported via ``pixel_values_videos`` +
        ``video_grid_thw``; the image and video pairs are mutually exclusive.

        Uses the und-pathway weights (those WITHOUT the ``_moe_gen`` suffix)
        plus the model-level ``embed_tokens`` / ``norm`` / ``lm_head``, and —
        for the I2V path — the visual encoder under ``self.visual``.  The
        MoE generation pathway is bypassed entirely; the reasoner MLP can
        itself be a dense MLP or an MoE block — both are handled by
        :func:`_run_mlp` inside the loop.  See
        :func:`_impl_generate_reasoner_text` for full argument docs.
        """
        return _impl_generate_reasoner_text(
            self,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            return_only_new_tokens=return_only_new_tokens,
        )

def generate_nemotron_reasoner_text(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        eos_token_id: int | list[int] | None = None,
        pad_token_id: int | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        seed: int | None = None,
        return_only_new_tokens: bool = False,
    ) -> torch.Tensor:
        """Autoregressively generate text tokens using only the reasoner tower.

        Mirrors :meth:`Qwen3VLTextForCausalLM.generate_reasoner_text` for the
        **text-only** path: the reasoner-tower decode loop is shared —
        ``Nemotron3DenseVLTextModel.reasoner_forward`` delegates to the same
        ``_impl_reasoner_forward`` the Qwen text models use — so a text prompt
        simply flows through :func:`_impl_generate_reasoner_text`.

        The keyword arguments mirror the Qwen signature because
        ``Cosmos3VFMNetwork.generate_reasoner_text`` forwards the multimodal
        kwargs unconditionally; accepting them (rather than omitting them) is
        what lets text-only prompts reach this method instead of raising a
        ``TypeError`` on an unexpected ``pixel_values`` kwarg.

        **Image and video conditioning** are supported via a SigLIP2 vision
        tower. Unlike Qwen3-VL (whose ViT ships in the DCP checkpoint), Edge's
        understanding vision encoder is a self-contained SigLIP2 + projector
        stack published in the HF repo under ``vision_encoder/``;
        :meth:`_ensure_vision_tower` loads it lazily on the first vision prompt
        (directly from HF, no DCP remap) and caches it as ``self.visual``. The
        vision-conditioned prefill then runs through
        :func:`_impl_generate_reasoner_text` with the Nemotron variant of
        ``prepare_multimodal_reasoner_inputs`` (SigLIP2 encode → masked_scatter →
        multimodal rope, no deepstack). SigLIP2 has no temporal attention, so a
        video is encoded as its frames stacked along the ``video_grid_thw``
        temporal axis; the image and video pairs are mutually exclusive.
        """
        # Vision-conditioned prefill uses a SigLIP2 vision tower loaded lazily from
        # the HF checkpoint (see _ensure_vision_tower). Text-only prompts skip it.
        use_vision = (
            pixel_values is not None
            or image_grid_thw is not None
            or pixel_values_videos is not None
            or video_grid_thw is not None
        )
        if use_vision:
            self._ensure_vision_tower()
        return _impl_generate_reasoner_text(
            self,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            return_only_new_tokens=return_only_new_tokens,
            prepare_multimodal_fn=_nemotron_prepare_multimodal_reasoner_inputs,
        )
# fmt: on
