# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Narrow, synchronous language-NFT configuration over the existing online lifecycle."""

from dataclasses import dataclass, field
from typing import Any

from cosmos_framework.posttrain.config.rl import DatasetConfig, GRPOConfig

# Transitional inheritance shares data/optimizer/checkpoint/placement, NOT PPO's
# surrogate. Reject changes to every inherited objective switch rather than
# advertising an ignored setting as a meaningful NFT ablation.
FIXED_FIELDS: dict[str, Any] = {
    "epsilon_low": 0.2,
    "epsilon_high": 0.2,
    "kl_beta": 0.0,
    "kl_coeff_clamp": None,
    "kl_value_clamp": None,
    "kl_estimator": "k3",
    "mu_iterations": 1,
    "temperature": 1.0,
    "min_filter_prefix_tokens": None,
    "use_rollout_logprobs_for_loss": True,
    "unbiased_advantage": False,
    "advantage_std_correction": 0,
    "lower_bound_ratio": 3.0,
    "importance_sampling_level": "token",
    "grpo_surrogate": "clipped",
    "sequence_packing": False,
    "loss_type": "token-mean",
    "mini_batch_per_replica": 0,
    "min_informative_groups": 0,
    "min_informative_groups_frac": 1.0,
    "dynamic_sampling_on_budget_exhausted": "raise",
    "mask_truncated_completions": False,
    "trajectory_selection": "all",
    "trajectory_filter": [],
    "routing_replay": "off",
    "certified_deterministic_forward": False,
    "logprob_dtype": "float32",
}


@dataclass
class LanguageNFTConfig(GRPOConfig):
    """One optimizer update per mixed-group batch; fixed global token sum / 1000.

    Inherited surrogate fields are compatibility sentinels only. They do not
    select NFT mathematics. All-zero/all-one groups are excluded with bounded
    refill; exhausting the budget aborts without an optimizer commit.
    """

    use_rollout_logprobs_for_loss: bool = True
    min_informative_groups_frac: float | None = 1.0
    data: DatasetConfig = field(default_factory=lambda: DatasetConfig(cursor_resume="strict"))

    def __post_init__(self) -> None:
        if self.data_pool.data_plane == "driver_planned":
            raise ValueError(
                "language NFT does not support data_pool.data_plane='driver_planned'; "
                "use 'bulk_store' or 'ray_nixl_pool'"
            )
        super().__post_init__()
        if self.weight_sync_tp_shards:
            raise ValueError("weight_sync_tp_shards is currently supported only for GRPO, not language NFT")
        if self.data.cursor_resume != "strict":
            raise ValueError("language NFT requires rl.data.cursor_resume='strict'")
        for name, expected in FIXED_FIELDS.items():
            if getattr(self, name) != expected:
                raise ValueError(f"language NFT requires rl.{name}={expected!r}; inherited GRPO variants are inactive")
        if self.ref.build_ref or self.ref.update_every or self.ref.model_dir:
            raise ValueError("language NFT does not build a KL reference policy")
        if self.resolved_train_order == "lpt_token_budget":
            # The token-sum math would be composition invariant, but the objective checks that every
            # microstep carries batch_per_replica // n_micro trajectories globally
            # (algorithm/language_nft.py::make_objective), and LPT bins vary that count.
            raise ValueError(
                "language NFT does not support rl.train_order='lpt_token_budget': its objective requires the "
                "configured global microbatch trajectory count (batch_per_replica // n_micro) in every "
                "microstep, which LPT token-budget bins do not keep; use 'canonical' or 'length_snake'"
            )


def validate_runtime(
    rl: LanguageNFTConfig,
    rollout: Any,
    model_backend: str | None,
    model_config: Any,
    policy_model_id: str | None = None,
) -> None:
    """Verify the actual vLLM behavior distribution before any model allocation."""
    from cosmos_framework.posttrain.config.build import _validate_online_policy_identity

    if not isinstance(rl, LanguageNFTConfig):
        raise TypeError("language NFT entry requires LanguageNFTConfig")
    rl.__post_init__()
    if not rl.data.factory:
        raise ValueError("language NFT requires an immutable dataset factory with cursor_fingerprint()")
    from cosmos_framework.posttrain.data.datasets.factory import build_custom_dataset

    dataset = build_custom_dataset(rl.data.factory, rl.data.factory_kwargs)
    fingerprint = getattr(dataset, "cursor_fingerprint", None)
    identity = fingerprint() if callable(fingerprint) else None
    if not isinstance(identity, str) or not identity:
        raise ValueError("language NFT source must expose a nonempty content-bound cursor_fingerprint()")
    _validate_online_policy_identity(rl, rollout, model_backend, model_config, policy_model_id=policy_model_id)
    if rollout.temperature != 1.0 or rollout.top_p != 1.0 or rollout.top_k > 0 or rollout.repetition_penalty != 1.0:
        raise ValueError("language NFT requires full-support T=1 sampling: top_p=1, top_k<=0, repetition_penalty=1")


def validate_run_config(config: Any, rl: LanguageNFTConfig) -> None:
    """P0 checkpoints own one logical data cursor, independent of Ray policy width."""
    from cosmos_framework.configs.core import instantiate

    if instantiate(config.grid).rollout_shape()[0] != 1:
        raise ValueError("language NFT exact cursor checkpoints currently require one rollout/data replica")
