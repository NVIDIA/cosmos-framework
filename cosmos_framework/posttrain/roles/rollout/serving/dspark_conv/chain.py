# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""How a block of a ``Qwen3DSparkConvModel`` draft is drawn: the Markov chain over its positions.

A block is drafted in one pass, so a position's hidden state cannot depend on the token drafted before it. The
Markov head restores that dependence on the logits: position i adds a bias computed from the token drafted at i - 1.
This draft's head differs from vLLM 0.30.0's DSpark chain in two ways, both fixed by how the draft was trained
(`cosmos_specdec_train.heads`, served on vLLM 0.34 by `cosmos_specdec_vllm.dspark_conv`, which this follows):

* the bias reads the position as well as the previous token: a hidden MLP of the position's hidden state and the
  token's Markov embedding is added to that embedding before it is projected to the bias;
* with ``markov_skip_first_slot`` the first position takes no bias: its predecessor is the anchor, which the layers
  have already read.

The confidence head reads the embeddings without the MLP's addition, one row per drafted position.

A sampled draft can be truncated before it is drawn (`shape_draft_logits`): each position keeps its top-k
logits and, within them, the nucleus of its temperature-scaled distribution. The truncated logits are what the
speculator draws from and what it caches for the acceptance test, so verification, token-wise or block, still
emits tokens distributed as the target samples them; truncation only moves how many drafts are accepted.

Torch only: the speculator and the draft model are passed in, so the chain is tested without an engine.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class MarkovHiddenMLP(nn.Module):
    """What a position adds to the Markov embedding of the token before it.

    The layers and their names are those training builds (`cosmos_specdec_train.heads.MarkovHiddenMLP`), so an
    exported draft's ``markov_hidden_mlp.*`` weights load into it. No biases.
    """

    def __init__(self, hidden_size: int, rank: int, width: int) -> None:
        super().__init__()
        self.state = nn.Linear(hidden_size, width, bias=False)
        self.token = nn.Linear(rank, width, bias=False)
        self.out = nn.Linear(width, rank, bias=False)

    def forward(self, hidden: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        """``[..., H]`` hidden states and ``[..., rank]`` token embeddings -> ``[..., rank]`` to add to the embeddings."""
        return self.out(F.silu(self.state(hidden) + self.token(embed)))


def shape_draft_logits(logits: torch.Tensor, temperature: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Mask ``logits`` outside top-k, then outside the top-p nucleus of ``softmax(logits / temperature)``.

    The order is a sampler's: top-k first, the nucleus within it; the token that crosses the top-p threshold is
    kept. Masked entries become -inf, so they are excluded from the draw and from the cached draft distribution
    alike. The rule of `cosmos_specdec_vllm.shape_draft_logits`.

    Args:
        logits: ``[rows, V]`` pre-temperature draft logits.
        temperature: ``[rows]`` sampling temperature of each row's request.
        top_k: the number of largest logits a row keeps; 0 keeps all.
        top_p: the probability mass of the nucleus; 1.0 keeps all.
    """
    if top_k <= 0 and top_p >= 1.0:
        return logits
    k = top_k if 0 < top_k < logits.shape[-1] else logits.shape[-1]
    values, indices = logits.float().topk(k, dim=-1)  # sorted, so the nucleus is a prefix
    if top_p < 1.0:
        probs = torch.softmax(values / temperature.float().clamp_min(1e-5).unsqueeze(-1), dim=-1)
        outside = probs.cumsum(-1) - probs > top_p
        values = values.masked_fill(outside, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter_(-1, indices, values.to(logits.dtype))


def sample_chain(speculator: Any, num_reqs: int, head_hidden: torch.Tensor) -> None:
    """Draw every request's block position by position over the vocabulary, into ``speculator.draft_tokens``.

    The replacement of vLLM 0.30.0's ``DSparkSpeculator._sample_sequential`` for this draft. It reads the same
    buffers and draws each position with the speculator's own ``_sample_logits`` (greedy or sampled, the cache of
    draft distributions that verification reads, a reduced draft vocabulary), so everything but the bias is vLLM's.

    Args:
        speculator: the engine's DSpark speculator; its ``model`` is the draft.
        num_reqs: the number of requests drafted this step.
        head_hidden: ``[tokens, H]`` the draft backbone's output, indexed by ``speculator.sample_indices``.
    """
    model = speculator.model
    steps = speculator.num_speculative_steps
    num_sample = num_reqs * steps
    hidden = head_hidden[speculator.sample_indices[:num_sample]]  # [num_reqs * steps, H], ordered (request, position)
    base_logits = model.compute_draft_logits(hidden).view(num_reqs, steps, -1)  # [num_reqs, steps, V]
    hidden_by_step = hidden.view(num_reqs, steps, -1)  # [num_reqs, steps, H]
    idx_map = speculator.sample_idx_mapping[:num_sample].view(num_reqs, steps)
    sample_pos = speculator.sample_pos[:num_sample].view(num_reqs, steps)
    hidden_mlp = model.model.markov_hidden_mlp
    skip_first = model.model.markov_skip_first_slot
    top_k, top_p = model.model.draft_top_k, model.model.draft_top_p
    # Only a sampled draft is truncated: an argmax draft is its largest logit either way.
    truncates = speculator.draft_logits is not None and (top_k > 0 or top_p < 1.0)
    # The token before each block: the input id at the block's first query position.
    prev = speculator.input_buffers.input_ids[speculator._anchor_idx[:num_reqs]]  # [num_reqs]
    markov_embeds = []
    for step in range(steps):
        # Every position contributes its predecessor's embedding, whether or not the head biases it: the
        # confidence head reads one row per drafted position.
        markov_embed = model.markov_embed(prev)  # [num_reqs, rank]
        markov_embeds.append(markov_embed)
        if step == 0 and skip_first:
            logits = base_logits[:, step]
        else:
            if hidden_mlp is not None:
                markov_embed = markov_embed + hidden_mlp(hidden_by_step[:, step], markov_embed)
            logits = base_logits[:, step] + model.markov_bias(markov_embed)
        if truncates:
            logits = shape_draft_logits(logits, speculator.temperature[idx_map[:, step].clamp(min=0)], top_k, top_p)
        prev = speculator._sample_logits(logits, idx_map[:, step], sample_pos[:, step], step)
        speculator.draft_tokens[:num_reqs, step] = prev
    if speculator.use_confidence_head:
        confidence = model.compute_confidence(hidden, torch.stack(markov_embeds, dim=1).flatten(0, 1))
        speculator.draft_token_confidence_probs[:num_reqs] = confidence.view(num_reqs, steps)
