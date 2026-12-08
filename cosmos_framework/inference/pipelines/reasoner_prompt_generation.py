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

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.distributed as dist

from cosmos_framework.inference.optimization.component_offload import NO_OP_COMPONENT_OFFLOADER


# Preserve source docstring literals when moving methods to free functions.
# fmt: off
def _broadcast_outputs_to_parallel_groups(self, outputs: list[str]) -> list[str]:
    """Pin ``outputs`` to the lowest-numbered rank's value within each CP / CFGP group.

        Under context parallelism (CP) or CFG parallelism (CFGP), every
        rank within a parallel group is processing the same logical
        batch — CP splits the context dimension across ranks, CFGP splits
        the cfg/uncfg pair.  In a deterministic AR decode (e.g. greedy)
        the per-rank token streams should agree exactly, but numerical
        noise (kernel selection, FSDP all-gather ordering, RNG state in
        the sampling controls, EMA scope) can let those ranks emit
        token streams that differ at one or two greedy-tied positions.
        The public contract for ``generate_reasoner_text`` is "list[str]
        in, list[str] out" with a single canonical response per prompt
        across the parallel group, so we resolve any divergence by
        broadcasting rank 0's strings to every other rank within the
        group via :func:`torch.distributed.broadcast_object_list`.

        Order matches the seed-broadcast pattern used elsewhere in this
        class (CP first, then CFGP) so the final outputs are consistent
        across both groups when both are enabled.  No-op when neither CP
        nor CFGP is enabled (the typical case for pure-FSDP runs) — and
        also when ``parallel_dims`` is unset, e.g. CPU-only smoke tests.
        """
    if self.parallel_dims is None:
        return outputs
    if self.parallel_dims.cp_enabled and self.parallel_dims.cp_mesh is not None:
        cp_group = self.parallel_dims.cp_mesh.get_group()
        cp_bucket: list[Any] = [outputs]
        dist.broadcast_object_list(cp_bucket, group=cp_group, group_src=0)
        outputs = cp_bucket[0]
    if self.parallel_dims.cfgp_enabled and self.parallel_dims.cfgp_mesh is not None:
        cfgp_group = self.parallel_dims.cfgp_mesh.get_group()
        cfgp_bucket: list[Any] = [outputs]
        dist.broadcast_object_list(cfgp_bucket, group=cfgp_group, group_src=0)
        outputs = cfgp_bucket[0]
    return outputs

@torch.no_grad()
def generate_reasoner_text(
    self,
    inputs: list[str],
    max_new_tokens: int,
    *,
    images: list[Any] | None = None,
    videos: list[Any] | None = None,
    prompt_builder: Callable[[str], list[dict[str, Any]]] | None = None,
    do_sample: bool = False,
    temperature: float | None = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: int | None = None,
) -> list[str]:
    """Autoregressively generate text using only the reasoner tower.

        High-level prompt-driven entry point: for each input prompt this
        method (a) builds a chat-style messages list via ``prompt_builder``
        (or wraps the prompt as a single user message when no callback is
        given), (b) tokenizes it — text-only via :meth:`tokenize_text`, or
        multimodal via ``self.vlm_processor.apply_chat_template`` when
        ``images`` or ``videos`` is supplied (the image path lowers the chat
        into ``input_ids``, ``attention_mask``, ``pixel_values``, and
        ``image_grid_thw``; the video path yields ``pixel_values_videos`` and
        ``video_grid_thw`` instead), (c)
        runs the reasoner-only AR decode loop through
        ``self.net.generate_reasoner_text`` (the lower-level token-driven
        pass-through that delegates to ``unified_mot._impl_generate_reasoner_text``),
        and (d) decodes via :meth:`detokenize_text`.  Returns the list of
        generated strings (same length as ``inputs``).  Empty /
        whitespace-only prompts pass through unchanged; an empty
        generation falls back to the original prompt so downstream
        tokenization stays well-defined.

        Per-prompt iteration is deliberate: the reasoner AR loop's
        ``attention_mask`` is only consumed by the multimodal prefill
        (for ``get_rope_index``) and not by the dense attention on the
        decode side, so right-padding different-length prompts in a
        single batched call would let the shorter prompt's prefill
        predict from a pad token at position ``T-1``, producing garbage
        continuations.  Callers needing batched, same-length token-level
        decoding can drive ``self.net.generate_reasoner_text(input_ids=...)``
        directly.

        Only the und-pathway weights — those WITHOUT the ``_moe_gen``
        suffix — plus ``embed_tokens`` / ``norm`` / ``lm_head`` (and the
        Qwen3-VL ``visual`` tower for the image-conditioned path)
        participate; the generation pathway and all VFM-level multimodal
        embedders / heads are bypassed.

        ``eos_token_id`` and ``pad_token_id`` are resolved internally and
        not exposed as parameters.  EOS comes from
        ``self.llm_special_tokens["eos_token_id"]`` (so generation
        terminates on the assistant-turn boundary natural to the live
        VLM).  Pad mirrors the resolution used by :meth:`tokenize_text`:
        the VLM tokenizer's ``pad_token_id`` if set, else falling back
        to the EOS id (which is harmless here because the prompt-driven
        loop runs each prompt at ``B=1``, so there is never a shorter
        sequence to pad after EOS).

        For EMA inference, wrap the call in ``self.ema_scope()`` as with
        the other generation entry points::

            with model.ema_scope():
                out = model.generate_reasoner_text(prompts, ...)

        Args:
            inputs: List of raw prompt strings.
            max_new_tokens: Decode budget per prompt.
            images: Optional per-prompt conditioning images.  Must have
                the same length as ``inputs`` when provided.  When
                non-``None``, each prompt is routed through the Qwen3-VL
                multimodal chat template — ``pixel_values`` /
                ``image_grid_thw`` / ``attention_mask`` are computed
                internally from this list and the VLM processor.  Each
                entry is forwarded verbatim into
                ``processor.apply_chat_template``, so any input it
                accepts works (file path ``str``, ``PIL.Image.Image``,
                ``np.ndarray``, or a CHW / HWC tensor).
            videos: Optional per-prompt conditioning videos (mutually
                exclusive with ``images``). Each entry must be a
                ``{"frames": [...PIL...], "fps": float}`` payload
                (pre-decoded by the caller, e.g. via
                ``_decode_reasoner_video``). The frames list and fps are
                forwarded into the ``{"type": "video", "video": frames,
                "fps": fps}`` chat block so the processor produces
                ``pixel_values_videos`` / ``video_grid_thw``.
            prompt_builder: Optional callback that maps a raw prompt
                string to a chat-style messages list (e.g.
                :func:`projects.cosmos3.cosmos3.upsampler.prompts.build_messages`
                for V4.2 caption upsampling).  When ``None``, prompts are
                wrapped as ``[{"role": "user", "content": prompt}]`` with
                no system message.
            do_sample, temperature, top_k, top_p: Sampling controls.
                Greedy (the default) is recommended for deterministic
                upsampling across CP/CFGP ranks; see "Distributed
                semantics" below for how non-greedy or numerically-noisy
                drift between ranks within a parallel group is reconciled.
            repetition_penalty: Multiplicative penalty applied to logits
                at vocab positions already seen in this sample's history
                (prompt + everything generated so far).  ``>1.0``
                discourages repetition, ``<1.0`` encourages it, ``1.0``
                (default) is identity.  Forwarded to
                :func:`unified_mot._impl_generate_reasoner_text`.
            presence_penalty: Additive penalty subtracted from logits at
                vocab positions already seen in this sample's history.
                ``>0`` discourages reuse, ``<0`` encourages it, ``0``
                (default) is identity.  Forwarded to
                :func:`unified_mot._impl_generate_reasoner_text`.
            seed: Optional integer seed for the sampling RNG; forwarded
                verbatim to
                :func:`unified_mot._impl_generate_reasoner_text`, which
                allocates a device-local ``torch.Generator``, seeds it
                once with ``manual_seed(seed)``, and threads it into
                every ``torch.multinomial`` draw.  ``None`` (default)
                consumes the device's default RNG and is bit-identical
                to the pre-seed behavior.  Greedy decoding doesn't read
                the generator, so the value has no effect when
                ``do_sample=False``.  Under CP/CFGP, the same ``seed``
                must be passed on every rank within a parallel group
                for the per-prompt loop to produce identical token
                streams pre-broadcast; the post-decode
                :meth:`_broadcast_outputs_to_parallel_groups` pin masks
                divergences either way, but matching seeds keep the
                ranks doing the same work.

        Returns:
            ``list[str]`` of generated text (same length as ``inputs``).

        Distributed semantics:
            When CP or CFGP is enabled, every rank within a parallel
            group is processing the same logical batch, and is
            *expected* to produce identical strings.  Before returning,
            this method pins ``outputs`` to the lowest-numbered rank's
            value within each group via
            :func:`torch.distributed.broadcast_object_list` (CP first,
            then CFGP — matching the seed-broadcast ordering used
            elsewhere in this class).  This guarantees a single
            canonical ``list[str]`` per call even when numerical noise
            (kernel selection, RNG, FSDP all-gather ordering, EMA scope)
            makes the per-rank token streams disagree at greedy-tied
            positions.  No-op when neither CP nor CFGP is enabled.  See
            :meth:`_broadcast_outputs_to_parallel_groups` for the
            implementation.

        Raises:
            ValueError: If ``images`` length does not match ``inputs``
                length, or if ``videos`` length does not match ``inputs``
                length.  Also raised if both ``images`` and ``videos`` are
                supplied simultaneously (only one medium is allowed per
                call).
            RuntimeError: If ``images`` or ``videos`` is supplied but the
                live VLM processor does not implement
                ``apply_chat_template`` (i.e., the VLM is configured as
                text-only).
        """
    getattr(self, "_component_offloader", NO_OP_COMPONENT_OFFLOADER).activate("reasoner")

    # Decide whether the multimodal flow is in play, and validate the
    # image-list contract here so the failure happens before any
    # decoding work — far easier to debug than a downstream
    # ``apply_chat_template`` error.
    if images is not None and videos is not None:
        raise ValueError(
            "generate_reasoner_text conditions on one medium at a time: pass `images` OR `videos`, not both."
        )
    use_image = images is not None
    use_video = videos is not None
    use_multimodal = use_image or use_video
    media = images if use_image else videos
    if use_multimodal:
        assert media is not None  # narrowed by `use_multimodal`
        if len(media) != len(inputs):
            raise ValueError(
                f"generate_reasoner_text: media length ({len(media)}) "
                f"must equal `inputs` length ({len(inputs)}) for the "
                "vision-conditioned flow."
            )
        # The inference route binds the processor only to a pipeline loaded with its visual tower.
        processor = getattr(self, "vlm_processor", None)
        if not callable(getattr(processor, "apply_chat_template", None)):
            raise RuntimeError(
                "generate_reasoner_text(images=... / videos=...) requires a multimodal "
                "VLM processor (e.g. Qwen3VLProcessor) but the live processor "
                f"{type(processor).__name__!r} does not implement "
                "apply_chat_template — the live VLM is configured as text-only."
            )
    # Resolve EOS / pad ids internally so callers don't have to know
    # about VLM-specific id wiring.  EOS comes from the cached VLM
    # special-tokens dict (set in ``set_up_tokenizers``); pad mirrors
    # the resolution used by ``tokenize_text`` (vlm_tokenizer.pad_token_id,
    # falling back to EOS when the tokenizer has no dedicated pad).
    eos_raw = self.llm_special_tokens.get("eos_token_id")
    eos_id: int | None = int(eos_raw) if eos_raw is not None else None
    pad_raw = getattr(self.vlm_tokenizer, "pad_token_id", None)
    if pad_raw is None:
        pad_raw = eos_raw
    pad_id: int | None = int(pad_raw) if pad_raw is not None else None
    device = self.tensor_kwargs.get("device", "cuda")

    outputs: list[str] = []
    for idx, prompt in enumerate(inputs):
        # Empty / whitespace-only prompts pass through unchanged so
        # callers that drop them downstream don't have to special-case
        # the response shape.
        if not prompt or not prompt.strip():
            outputs.append(prompt)
            continue

        # The prompt_builder callback turns the raw prompt into a chat-
        # style messages list (e.g. ``build_messages`` for the V4.2
        # caption upsampler templates).  Default: a single user-role
        # message with no system prompt.  Annotate explicitly to
        # ``list[dict[str, Any]]`` so the multimodal branch's
        # mixed-type content (str + list[dict]) does not get narrowed
        # to ``dict[str, str]`` by the no-callback default.
        messages: list[dict[str, Any]]
        if prompt_builder is not None:
            messages = prompt_builder(prompt)
        else:
            messages = [{"role": "user", "content": prompt}]

        if use_multimodal:
            assert media is not None  # narrowed by `use_multimodal`
            last_user = messages[-1]
            last_text = last_user["content"] if isinstance(last_user.get("content"), str) else ""
            if use_video:
                media_item: dict[str, Any] = {
                    "type": "video",
                    "video": media[idx]["frames"],
                    "fps": media[idx]["fps"],
                }
            else:
                media_item = {"type": "image", "image": media[idx]}
            multimodal_messages = list(messages[:-1])
            multimodal_messages.append(
                {
                    "role": "user",
                    "content": [media_item, {"type": "text", "text": last_text}],
                }
            )
            processor_inputs = self.vlm_processor.apply_chat_template(
                multimodal_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            inner_input_ids = processor_inputs["input_ids"].to(device).unsqueeze(0)
            inner_attention_mask = processor_inputs["attention_mask"].to(device).unsqueeze(0)
            if use_video:
                inner_pixel_values_videos = processor_inputs["pixel_values_videos"].to(device)
                inner_video_grid_thw = processor_inputs["video_grid_thw"].to(device)
                out_ids = self.net.generate_reasoner_text(
                    input_ids=inner_input_ids,
                    max_new_tokens=max_new_tokens,
                    pixel_values_videos=inner_pixel_values_videos,
                    video_grid_thw=inner_video_grid_thw,
                    attention_mask=inner_attention_mask,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                    do_sample=do_sample,
                    temperature=temperature if temperature is not None else 1.0,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    seed=seed,
                    return_only_new_tokens=True,
                )
            else:
                inner_pixel_values = processor_inputs["pixel_values"].to(device)  # [N_patches,C,H,W]
                inner_image_grid_thw = processor_inputs["image_grid_thw"].to(device)  # [num_images,3]
                out_ids = self.net.generate_reasoner_text(
                    input_ids=inner_input_ids,
                    max_new_tokens=max_new_tokens,
                    pixel_values=inner_pixel_values,
                    image_grid_thw=inner_image_grid_thw,
                    attention_mask=inner_attention_mask,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                    do_sample=do_sample,
                    temperature=temperature if temperature is not None else 1.0,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    seed=seed,
                    return_only_new_tokens=True,
                )
        else:
            # Text-only path.  Pull the system prompt (if any) and
            # the last user message text out of the messages list,
            # then route through ``tokenize_text`` to get the chat-
            # templated prompt ids.  Falls back to the raw prompt if
            # the callback returned a non-string user content.
            system_prompt: str | None = None
            user_text: str = prompt
            if messages:
                first = messages[0]
                if first.get("role") == "system" and isinstance(first.get("content"), str):
                    system_prompt = first["content"]
                last_user = messages[-1]
                if last_user.get("role") == "user" and isinstance(last_user.get("content"), str):
                    user_text = last_user["content"]
            prompt_ids = self.tokenize_text(
                user_text,
                system_prompt=system_prompt,
                device=device,
            )
            out_ids = self.net.generate_reasoner_text(
                input_ids=prompt_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                do_sample=do_sample,
                temperature=temperature if temperature is not None else 1.0,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                seed=seed,
                return_only_new_tokens=True,
            )
        decoded = self.detokenize_text(out_ids, skip_special_tokens=True)
        assert isinstance(decoded, list) and len(decoded) == 1, (
            f"detokenize_text returned unexpected shape: {type(decoded)}"
        )
        result = decoded[0].strip()
        # If the reasoner returns an empty string (rare), keep the
        # original prompt so downstream tokenization stays well-defined.
        outputs.append(result if result else prompt)

    # Reconcile any per-rank divergence within CP/CFGP groups so
    # callers see a single canonical ``list[str]`` per call.  No-op
    # when neither CP nor CFGP is enabled.  See
    # :meth:`_broadcast_outputs_to_parallel_groups` for the contract.
    return _broadcast_outputs_to_parallel_groups(self, outputs)

# fmt: on
