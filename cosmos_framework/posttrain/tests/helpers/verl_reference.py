# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""verl v0.8.0 loss and advantage math as the LEGO-RL reference ran it (test fixture for the parity tests).

Transcribed from verl ``v0.8.0`` ``verl/trainer/ppo/core_algos.py`` (blob ``5e6a19a1``): ``agg_loss`` in
``seq-mean-token-mean`` mode, ``compute_policy_loss_gspo``, ``kl_penalty_forward`` for ``low_var_kl`` and ``mse`` and
``compute_grpo_outcome_advantage``; ``verl/workers/utils/losses.py`` (blob ``c865b9dd``) composes them as
``pg_loss + kl_loss * kl_loss_coef``. The LEGO-RL ``verl_sao`` trajectory filter (``_neutralize``) zeroes a dropped
row's reward, gives it a singleton uid and zeroes its advantage after the estimator.
"""

from __future__ import annotations

from collections import defaultdict

import torch


def agg_loss_seq_mean_token_mean(
    loss_mat: torch.Tensor, loss_mask: torch.Tensor, global_batch_size: int, dp_size: int = 1
) -> torch.Tensor:  # [R,T], [R,T] -> []
    seq_mask = torch.sum(loss_mask, dim=-1)  # per-sequence token count
    seq_losses = torch.sum(loss_mat * loss_mask, dim=-1) / (seq_mask + 1e-8)  # token-mean
    seq_mask = (seq_mask > 0).float()  # exclude fully masked sequences
    return (seq_losses * seq_mask).sum() / global_batch_size * dp_size  # seq-mean


def gspo_pg_losses(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio_low: float,
    clip_ratio_high: float,
) -> torch.Tensor:  # [R,T] each -> [R,T]
    negative_approx_kl = log_prob - old_log_prob
    seq_lengths = torch.sum(response_mask, dim=-1).clamp(min=1)
    negative_approx_kl_seq = torch.sum(negative_approx_kl * response_mask, dim=-1) / seq_lengths
    log_seq_importance_ratio = log_prob - log_prob.detach() + negative_approx_kl_seq.detach().unsqueeze(-1)
    log_seq_importance_ratio = torch.clamp(log_seq_importance_ratio, max=10.0)
    seq_importance_ratio = torch.exp(log_seq_importance_ratio)
    pg_losses1 = -advantages * seq_importance_ratio
    pg_losses2 = -advantages * torch.clamp(seq_importance_ratio, 1 - clip_ratio_low, 1 + clip_ratio_high)
    return torch.maximum(pg_losses1, pg_losses2)


def low_var_kl(logprob: torch.Tensor, ref_logprob: torch.Tensor) -> torch.Tensor:  # [R,T] -> [R,T]
    kl = ref_logprob - logprob
    kl = torch.clamp(kl, min=-20, max=20)
    ratio = torch.exp(kl)
    kld = (ratio - kl - 1).contiguous()
    return torch.clamp(kld, min=-10, max=10)


def mse_kl(logprob: torch.Tensor, ref_logprob: torch.Tensor) -> torch.Tensor:  # [R,T] -> [R,T]
    return 0.5 * (logprob - ref_logprob).square()


def gspo_kl_policy_loss(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    ref_log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_ratio_low: float,
    clip_ratio_high: float,
    kl_loss_coef: float,
    global_batch_size: int,
    kl_penalty: str = "low_var_kl",
) -> torch.Tensor:  # []
    pg = gspo_pg_losses(old_log_prob, log_prob, advantages, response_mask, clip_ratio_low, clip_ratio_high)
    pg_loss = agg_loss_seq_mean_token_mean(pg, response_mask, global_batch_size)
    kl = {"low_var_kl": low_var_kl, "mse": mse_kl}[kl_penalty](log_prob, ref_log_prob)  # [R,T]
    kl_loss = agg_loss_seq_mean_token_mean(kl, response_mask, global_batch_size)
    return pg_loss + kl_loss * kl_loss_coef


def grpo_outcome_advantage(scores: list[float], index: list[str], epsilon: float = 1e-6) -> list[float]:
    values = torch.tensor(scores, dtype=torch.float32)
    id2score: dict[str, list[torch.Tensor]] = defaultdict(list)
    id2mean, id2std = {}, {}
    for i in range(len(values)):
        id2score[index[i]].append(values[i])
    for idx in id2score:
        if len(id2score[idx]) == 1:
            id2mean[idx] = torch.tensor(0.0)
            id2std[idx] = torch.tensor(1.0)
        else:
            scores_tensor = torch.stack(id2score[idx])
            id2mean[idx] = torch.mean(scores_tensor)
            id2std[idx] = torch.std(scores_tensor)
    return [float((values[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)) for i in range(len(values))]


def filtered_grpo_advantage(scores: list[float], index: list[str], dropped: list[bool]) -> list[float]:
    """``_neutralize`` (zero reward, singleton uid), the estimator, then the dropped rows' advantages zeroed."""
    scores = [0.0 if drop else score for score, drop in zip(scores, dropped, strict=True)]
    index = [f"{uid}__filtered_{i}" if drop else uid for i, (uid, drop) in enumerate(zip(index, dropped, strict=True))]
    advantages = grpo_outcome_advantage(scores, index)
    return [0.0 if drop else advantage for advantage, drop in zip(advantages, dropped, strict=True)]
