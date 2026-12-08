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

"""Token sampling and local/distributed Reasoner termination policy."""

import torch


def _sample_next_token(
    logits: torch.Tensor,  # [B,vocab_size]
    *,
    do_sample: bool,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seen_mask: torch.Tensor | None = None,  # [B,vocab_size] bool — prompt ∪ output, for repetition_penalty
    output_seen_mask: torch.Tensor | None = None,  # [B,vocab_size] bool — output only,    for presence_penalty
    generator: torch.Generator | None = None,
) -> torch.Tensor:  # [B]
    """Greedy / multinomial sampling with optional top-k, top-p, and presence/repetition penalties.

    Pipeline (order matters):
        1. Repetition penalty (CTRL/HF formula) — multiplicative rescale
           of every logit at a position seen in history (``seen_mask``).
           ``>1.0`` discourages repetition, ``<1.0`` encourages it,
           ``1.0`` is identity.
        2. Presence penalty (OpenAI semantics) — additive shift of every
           logit at a position seen in **output** (``output_seen_mask``).  ``>0``
           discourages, ``<0`` encourages, ``0`` is identity.
        3. ``do_sample=False`` short-circuits to argmax.  The two
           penalties above are applied *before* this branch so they
           legitimately shift the greedy argmax — they're logit
           transformations, not sampling-only tricks.
        4. ``do_sample=True``: temperature → top-k → top-p → multinomial.

    Mask semantics (match vLLM):
      * ``seen_mask``  is seeded with prompt tokens and updated with each
        generated token — penalizes prompt ∪ output (HF convention).
      * ``output_seen_mask`` is updated with each generated token only — penalizes
        output only.
    Both penalties default to identity; the fast path (both off) leaves the
    existing greedy/sampling logic bit-identical.

    ``generator`` is the only RNG-consuming primitive in this module:
    when provided, it is threaded into ``torch.multinomial`` so the
    sampling branch becomes reproducible across calls that share the
    same seeded generator (see :func:`_impl_generate_reasoner_text`'s
    ``seed`` argument).  Passing ``None`` (default) preserves the
    pre-seed behavior of consuming the device's default RNG and is
    bit-identical to the previous call signature.
    """
    if seen_mask is not None and repetition_penalty != 1.0:
        # CTRL/HF formula: divide positive logits, multiply negative.
        penalty_factor = torch.where(
            logits > 0,
            torch.full_like(logits, 1.0 / repetition_penalty),
            torch.full_like(logits, repetition_penalty),
        )
        logits = torch.where(seen_mask, logits * penalty_factor, logits)
    if output_seen_mask is not None and presence_penalty != 0.0:
        # OpenAI semantics: subtract a constant from every seen
        # token's logit, once per token (presence, not frequency).
        logits = torch.where(
            output_seen_mask,
            logits - presence_penalty,
            logits,
        )

    if not do_sample:
        return torch.argmax(logits, dim=-1)

    if temperature != 1.0:
        logits = logits / max(temperature, 1e-6)

    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.size(-1))
        kth_values = torch.topk(logits, k, dim=-1).values[..., -1:]  # [B,1]
        logits = torch.where(logits < kth_values, torch.full_like(logits, float("-inf")), logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        # Keep the smallest set of tokens whose cumulative prob >= top_p.
        # ``cumprobs - probs`` is the cumulative prob *strictly before* the
        # current token, so we drop tokens for which that prefix already
        # exceeded ``top_p``.  This always keeps at least one token.
        mask = (cumprobs - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = torch.empty_like(logits).scatter_(-1, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _all_ranks_finished(finished: torch.Tensor) -> bool:
    """Reduce ``finished.all()`` across every rank in the default process group.

    Single-process / non-distributed runs return the local result.  Under
    multi-rank inference each rank may see different prompts (e.g. test
    fixtures that build prompts from per-rank ``torch.randint`` without
    seed sync, or batched serving where each rank handles a different
    request slice) and therefore reach the EOS-driven early-exit at
    different decode steps.      Letting any one rank ``break`` while the
    others keep running strands the still-decoding ranks on the next
    FSDP all-gather collective inside ``*TextModel.reasoner_forward``
    (the AR loop is sharded by ``parallelize_unified_mot`` whenever
    ``parallel_dims.dp_enabled`` is True), causing an NCCL hang.

    Reducing the per-rank ``finished.all()`` flag with a logical AND —
    implemented as ``ReduceOp.MIN`` on a 0/1 ``uint8`` tensor, which is
    natively supported by NCCL — guarantees every rank breaks at the
    same iteration: only when *every* rank's every sample has emitted
    EOS.  Ranks that finished earlier keep iterating in lockstep with
    the slowest rank; their per-sample pad bookkeeping
    (``torch.where(finished, pad_token_id, next_token)``) already pins
    finished samples to ``pad_token_id``, so the extra steps just
    extend the rank-local KV cache with pad-fill — no semantic change
    to the returned tokens.

    Returns the boolean global flag (True iff every rank reports every
    sample finished).
    """
    local = finished.all()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        flag = local.to(dtype=torch.uint8)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        return bool(flag.item())
    return bool(local)
