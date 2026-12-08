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

"""Autoregressive token sampling for the UniAE text decoder (RF-021 U2 generation blocks)."""

import torch

from cosmos_framework.model.tokenizer.visual.uniae.tensor_ops import cat_with_bounded_inputs


# Preserve the original method docstring literals during relocation.
# fmt: off
def _sample_next_token(
    self,
    logits: torch.Tensor,
    *,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    suppress_token_ids: tuple[int, ...],
) -> torch.Tensor:
    """Sample or greedily select the next token from one-step logits."""
    next_token_logits = logits[:, -1, :].float()
    if suppress_token_ids:
        next_token_logits[:, list(suppress_token_ids)] = torch.finfo(next_token_logits.dtype).min

    if not do_sample:
        return torch.argmax(next_token_logits, dim=-1)

    safe_temperature = max(float(temperature), 1.0e-5)
    next_token_logits = next_token_logits / safe_temperature

    if top_k > 0:
        top_values, _ = torch.topk(next_token_logits, k=min(top_k, next_token_logits.shape[-1]), dim=-1)
        kth_values = top_values[:, -1].unsqueeze(-1)
        next_token_logits = next_token_logits.masked_fill(next_token_logits < kth_values, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
        sorted_mask[:, 0] = False
        next_token_logits.scatter_(
            1,
            sorted_indices,
            next_token_logits.gather(1, sorted_indices).masked_fill(sorted_mask, float("-inf")),
        )

    next_token_probs = torch.softmax(next_token_logits, dim=-1)
    return torch.multinomial(next_token_probs, num_samples=1).squeeze(-1)


def _generate_from_prefix_embeddings(
    self,
    *,
    input_ids: torch.Tensor,
    text_embeds: torch.Tensor,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    eos_token_ids: tuple[int, ...],
    suppress_token_ids: tuple[int, ...] | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Autoregressively generate from a caller-provided embedding prefix.

        Args:
            input_ids: Prefix token IDs with shape ``[B,S]``.
            text_embeds: Prefix embeddings with shape ``[B,S,D]``.
            max_new_tokens: Maximum number of tokens to generate.
            do_sample: Whether to sample instead of selecting greedily.
            temperature: Sampling temperature.
            eos_token_ids: Token IDs that terminate generation.
            suppress_token_ids: Optional token IDs excluded from sampling.
            position_ids: Optional multimodal prefix positions with shape ``[3,B,S]``.

        Returns:
            Prefix and generated token IDs with shape ``[B,S+T_generated]``.
        """
    resolved_suppress_token_ids = self.spec.suppress_token_ids if suppress_token_ids is None else suppress_token_ids
    if self.spec.supports_inputs_embeds_generate:
        if position_ids is not None:
            raise ValueError("Native text generation does not support caller-provided multimodal position IDs.")
        eos_token_id: int | list[int] = eos_token_ids[0] if len(eos_token_ids) == 1 else list(eos_token_ids)
        generate_kwargs = dict(
            input_ids=input_ids,
            inputs_embeds=text_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=self.spec.pad_token_id,
            eos_token_id=eos_token_id,
        )
        if resolved_suppress_token_ids:
            generate_kwargs["suppress_tokens"] = list(resolved_suppress_token_ids)
        if do_sample:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = 0.8
            generate_kwargs["top_k"] = 20
        else:
            generate_kwargs["top_p"] = 1.0
            generate_kwargs["top_k"] = 0
            generate_kwargs["temperature"] = 1.0
        return self.text_decoder.generate(**generate_kwargs)

    if input_ids.shape[0] != 1:
        raise ValueError("Manual caption generation for the Nemotron text decoder only supports batch size 1.")

    prefix_len = text_embeds.shape[1]
    if position_ids is None:
        prefix_position_ids = torch.arange(
            prefix_len,
            device=text_embeds.device,
            dtype=torch.long,
        ).unsqueeze(0)  # [B,S]
        next_multimodal_position = None
    else:
        expected_position_shape = (3, input_ids.shape[0], prefix_len)
        if tuple(position_ids.shape) != expected_position_shape:
            raise ValueError(
                f"Generation mRoPE position_ids must have shape {expected_position_shape}, "
                f"got {tuple(position_ids.shape)}."
            )
        prefix_position_ids = position_ids  # [3,B,S]
        next_multimodal_position = int(position_ids.amax().item()) + 1
    attention_mask = torch.ones_like(input_ids, dtype=torch.long)  # [B,S]
    outputs = self._forward_from_embeddings(
        text_embeds=text_embeds,
        attention_mask=attention_mask,
        position_ids=prefix_position_ids,
        use_cache=True,
    )
    logits = self._lm_head(outputs.last_hidden_state)  # [B,S,Vocab]
    past_key_values = outputs.past_key_values
    generated_tokens: list[torch.Tensor] = []
    eos_token_tensor = torch.tensor(
        eos_token_ids,
        device=input_ids.device,
        dtype=input_ids.dtype,
    )  # [E]

    for step_idx in range(max_new_tokens):
        next_token = self._sample_next_token(
            logits,
            do_sample=do_sample,
            temperature=temperature,
            top_p=0.8 if do_sample else 1.0,
            top_k=20 if do_sample else 0,
            suppress_token_ids=resolved_suppress_token_ids,
        )
        generated_tokens.append(next_token.unsqueeze(1))

        if bool(torch.isin(next_token, eos_token_tensor).all()):
            break
        if step_idx == max_new_tokens - 1:
            break

        total_len = input_ids.shape[1] + len(generated_tokens)
        attention_mask = torch.ones(
            (input_ids.shape[0], total_len),
            dtype=torch.long,
            device=input_ids.device,
        )  # [B,T_total]
        if next_multimodal_position is None:
            next_token_position_ids = torch.full(
                (input_ids.shape[0], 1),
                fill_value=total_len - 1,
                device=input_ids.device,
                dtype=torch.long,
            )  # [B,1]
        else:
            next_token_position_ids = torch.full(
                (3, input_ids.shape[0], 1),
                fill_value=next_multimodal_position,
                device=input_ids.device,
                dtype=torch.long,
            )  # [3,B,1]
            next_multimodal_position += 1
        next_token_embeds = self._embed_input_ids(next_token.unsqueeze(1))  # [B,1,D]
        outputs = self._forward_from_embeddings(
            text_embeds=next_token_embeds,
            attention_mask=attention_mask,
            position_ids=next_token_position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = self._lm_head(outputs.last_hidden_state)  # [B,1,Vocab]
        past_key_values = outputs.past_key_values

    if len(generated_tokens) == 0:
        return input_ids

    generated_ids = cat_with_bounded_inputs(generated_tokens, dim=1)  # [B,T_generated]
    return torch.cat([input_ids, generated_ids], dim=1)
# fmt: on
