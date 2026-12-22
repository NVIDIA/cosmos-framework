# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Language NFT on the existing collated multimodal policy and trainer contracts."""

import math
from dataclasses import asdict
from numbers import Real
from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.annotators.advantage import GROUP_REWARD_MEAN, GROUP_REWARD_SPREAD
from cosmos_framework.posttrain.algorithm.annotators.binary_outcome import (
    BINARY_GROUP_REVISION,
    BINARY_GROUP_SIZE,
    BINARY_GROUP_SUCCESSES,
    BINARY_OUTCOME_REVISION,
)
from cosmos_framework.posttrain.algorithm.primitives.language_nft import REFERENCE_REVISION, token_loss
from cosmos_framework.posttrain.algorithm.primitives.objective import (
    OBJECTIVE_WEIGHT_SUM,
    MetricAdapter,
    Objective,
    Reduction,
)
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
    completion_projection_request,
    completion_token_logprobs,
    forward_policy,
    policy_logits,
    prepare_policy_capability,
    project_policy,
    tiled_policy_vocab_size,
    validate_collated_policy_batch,
)
from cosmos_framework.posttrain.algorithm.reward.contract import _terminal_reward
from cosmos_framework.posttrain.config.language_nft import LanguageNFTConfig
from cosmos_framework.posttrain.data.packer.base import DataPacker
from cosmos_framework.posttrain.data.packer.decoder_only_llm import shape_policy_input
from cosmos_framework.posttrain.schema import Trajectory
from cosmos_framework.posttrain.utils.dist import rank_mean_count, rank_sum_count, run_rank_converged


def validate_behavior_version(trajectories: list[Trajectory], iteration: int) -> None:
    """The synchronous objective may consume only the currently published policy."""
    for trajectory in trajectories:
        if len(trajectory.transitions) != 1:
            raise ValueError("language NFT requires exactly one transition")
        version = trajectory.transitions[0].policy_info.get("weight_version")
        if type(version) is not int or version != iteration:
            raise ValueError(f"language NFT behavior version {version!r} does not match policy version {iteration}")


def make_objective(packer: DataPacker, config: LanguageNFTConfig) -> Objective:
    """Build the fixed global SUM/1000 adaptation, invariant to DP and microbatching."""
    config.__post_init__()
    batch_size = config.batch_per_replica
    chunk_size = batch_size // config.n_micro

    def objective(model: Any, trajectories: list[Trajectory]) -> tuple[torch.Tensor, dict[str, Any]]:
        net = getattr(model, "net", model)
        device = next(net.parameters()).device
        if rank_sum_count(len(trajectories), device) != chunk_size:
            raise ValueError("language NFT requires the configured global microbatch trajectory count")

        def prepare() -> tuple[dict[str, Any], list[float], list[float], list[float]]:
            shaped: list[Any] = []
            rewards: list[float] = []
            rates: list[float] = []
            behavior: list[float] = []
            for trajectory in trajectories:
                if len(trajectory.transitions) != 1:
                    raise ValueError("language NFT requires exactly one transition")
                tr = trajectory.transitions[0]
                extra = tr.algo_extra
                count, successes = extra.get(BINARY_GROUP_SIZE), extra.get(BINARY_GROUP_SUCCESSES)
                if (
                    extra.get(BINARY_GROUP_REVISION) != BINARY_OUTCOME_REVISION
                    or type(count) is not int
                    or count != config.group_size
                    or type(successes) is not int
                    or not 0 < successes < count
                    or extra.get(GROUP_REWARD_MEAN) != successes / count
                    or extra.get(GROUP_REWARD_SPREAD) != 1.0
                ):
                    raise ValueError("language NFT requires valid frozen facts from a complete mixed binary group")
                reward = _terminal_reward(trajectory)
                if reward not in (0.0, 1.0):
                    raise ValueError("language NFT requires raw binary rewards")
                if tr.algo_extra.get("n_ignore_prefix_tokens", 0) != 0:
                    raise ValueError("language NFT does not permit shared-prefix masking")
                prompt = tr.policy_info.get("prompt_ids")
                if isinstance(prompt, torch.Tensor):
                    if prompt.ndim != 1 or prompt.dtype != torch.long:
                        raise ValueError("language NFT prompt_ids must be a one-dimensional long tensor")
                    prompt = prompt.tolist()
                completion = tr.policy_info.get("completion_ids")
                old = tr.policy_info.get("rollout_logprobs")
                if isinstance(tr.action, torch.Tensor) and (tr.action.ndim != 1 or tr.action.dtype != torch.long):
                    raise ValueError("language NFT action tensor must be one-dimensional long")
                action = tr.action.tolist() if isinstance(tr.action, torch.Tensor) else tr.action
                if not isinstance(action, list) or any(type(token) is not int for token in action):
                    raise ValueError("language NFT actions must be exact integer token ids")
                if not isinstance(prompt, list) or not prompt or not isinstance(completion, list) or not completion:
                    raise ValueError("language NFT requires exact nonempty rollout prompt/completion token ids")
                if action != completion or any(type(token) is not int or token < 0 for token in prompt + completion):
                    raise ValueError("language NFT action and recorded completion token ids disagree")
                if type(tr.policy_info.get("completion_token_count")) is not int or tr.policy_info[
                    "completion_token_count"
                ] != len(completion):
                    raise ValueError("language NFT completion count disagrees with realized tokens")
                finish = tr.policy_info.get("finish_reason")
                if finish not in ("stop", "length") or (finish == "length" and reward != 0.0):
                    raise ValueError("language NFT requires validated stop/length outcome semantics")
                if not isinstance(old, (list, tuple)) or len(old) != len(completion):
                    raise ValueError("language NFT needs exactly one behavior logprob per completion token")
                if any(
                    isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value > 0
                    for value in old
                ):
                    raise ValueError("language NFT behavior logprobs must be finite nonpositive reals")
                item = shape_policy_input(tr, packer, 0)
                expected_mask = [0] * (len(prompt) - 1) + [1] * len(completion) + [0]
                if list(item.input_ids) != prompt + completion or list(item.logprob_masks) != expected_mask:
                    raise ValueError("language NFT packer changed the realized tokens or completion mask")
                shaped.append(item)
                rewards.extend([reward] * len(completion))
                rates.extend([successes / count] * len(completion))
                behavior.extend(float(value) for value in old)
            if shaped:
                batch = packer.policy_collate_fn(shaped, packer.policy_compute_max_len(shaped))  # tensors [B,L,...]
            else:
                # A text-only probe participates in sharded model collectives on an empty rank.
                ids = torch.zeros((1, 2), dtype=torch.long, device=device)  # [1,2]
                batch = {"input_ids": ids, "logprob_masks": torch.zeros_like(ids, dtype=torch.bool)}  # [1,2]
            validate_collated_policy_batch(batch, max(1, len(shaped)), owner="language NFT")
            for index, item in enumerate(shaped):
                width = len(item.input_ids)
                if (
                    batch["input_ids"][index, :width].tolist() != list(item.input_ids)
                    or batch["logprob_masks"][index, :width].tolist() != list(item.logprob_masks)
                    or bool(batch["logprob_masks"][index, width:].any())
                ):
                    raise ValueError("language NFT collation changed token order or completion masks")
            if int(batch["logprob_masks"][:, :-1].sum()) != len(behavior):
                raise ValueError("language NFT collated selection is not aligned with behavior likelihoods")
            batch["input_ids"] = batch["input_ids"].to(device)  # [B,L]
            batch["logprob_masks"] = batch["logprob_masks"].to(device)  # [B,L]
            return batch, rewards, rates, behavior

        batch, rewards, rates, behavior = run_rank_converged(prepare, "language NFT preparation")
        prepared = run_rank_converged(lambda: prepare_policy_capability(model, batch), "language NFT policy preflight")
        selection = batch["logprob_masks"][:, :-1]  # [B,L-1]
        if tiled_policy_vocab_size(model) is not None:
            request = completion_projection_request(batch["input_ids"], selection)
            (scores,) = project_policy(model, prepared, request)
            current = scores.selected[:, 0]  # [N]
        else:
            output = forward_policy(model, net, prepared)
            logits = run_rank_converged(lambda: policy_logits(output, batch["input_ids"]), "language NFT logits")
            current = completion_token_logprobs(
                logits, batch["input_ids"], selection, temperature=1.0, dtype=torch.float32
            )  # [N]
        old = torch.tensor(behavior, dtype=current.dtype, device=device)  # [N]
        r = torch.tensor(rewards, dtype=current.dtype, device=device)  # [N]
        p = torch.tensor(rates, dtype=current.dtype, device=device)  # [N]
        losses = run_rank_converged(lambda: token_loss(current, old, r, p), "language NFT loss")  # [N]
        # FSDP averages rank gradients. This mean row mass cancels that averaging;
        # over the complete fixed-size optimizer window its global divisor is 1000.
        denominator = rank_mean_count(len(trajectories), device) * 1000.0 / batch_size
        loss = losses.sum() / denominator  # [] (empty selection retains the forward graph)
        return loss, {
            "language_nft_loss": float(loss.detach()),
            "language_nft_valid_tokens": len(rewards),
            OBJECTIVE_WEIGHT_SUM: denominator,
        }

    return Objective(
        objective,
        Reduction.TOKEN_SUM,
        metric_adapter=MetricAdapter(
            "language_nft_",
            {"language_nft_loss": "loss_avg", "language_nft_valid_tokens": "valid_token_count"},
            frozenset({"train", "val"}),
            # The trainer consumes this divisor before adapting public metrics.
            ignored=frozenset({OBJECTIVE_WEIGHT_SUM}),
        ),
        identity={
            "algorithm": "language_nft.v1",
            "reference_revision": REFERENCE_REVISION,
            "group_revision": BINARY_OUTCOME_REVISION,
            "reduction": "dp-invariant-global-token-sum/1000",
            "behavior": "actual-vllm-raw-T1-full-support-current-version",
            "mask": "all-generated-tokens-including-eos-and-truncations",
            "group_size": config.group_size,
            "batch_size": batch_size,
            "reward": config.reward,
            "reward_provider_catalog": config.reward_provider_catalog,
            "data": asdict(config.data),
        },
        validate_training_batch=validate_behavior_version,
    )
