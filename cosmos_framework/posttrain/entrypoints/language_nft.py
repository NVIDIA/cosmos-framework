# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Language-NFT entry selecting semantics over the shared online runner."""

from collections.abc import Callable
from typing import Any

from cosmos_framework.posttrain.config.language_nft import LanguageNFTConfig, validate_run_config, validate_runtime
from cosmos_framework.posttrain.entrypoints.online_algorithm import OnlineAlgorithmHooks


def build_objective(rl: LanguageNFTConfig, model_config: Any, packer: Any) -> Any:
    from cosmos_framework.posttrain.algorithm.language_nft import make_objective
    from cosmos_framework.posttrain.algorithm.reward import resolve_reward_provider_catalog
    from cosmos_framework.posttrain.roles.rollout.validation import (
        _packer_semantics_identity,
        _tokenizer_semantics_identity,
    )

    objective = make_objective(packer, rl)
    objective.identity["model_id"] = model_config.name_or_path
    objective.identity["sampling"] = model_config.rollout_sampling
    objective.identity["rollout_seed"] = model_config.rollout_seed
    objective.identity["max_response_length"] = model_config.max_response_length
    provider = resolve_reward_provider_catalog(rl.reward_provider_catalog).spec(rl.reward)
    objective.identity["reward_provider"] = {"revision": provider.revision, "identity_hash": provider.identity_hash}
    objective.identity["data_cursor_axis"] = "data-replica.v1"
    objective.identity["packer"] = _packer_semantics_identity(packer)
    objective.identity["tokenizer"] = _tokenizer_semantics_identity(packer.tokenizer)
    return objective


def build_reward_annotators(config: Any, rl: LanguageNFTConfig, name_or_path: str) -> tuple[Any, ...]:
    from cosmos_framework.posttrain.algorithm.annotators.binary_outcome import binary_outcomes

    return (binary_outcomes(rl.group_size),)


ALGORITHM_HOOKS = OnlineAlgorithmHooks(
    build_reward_annotators, validate_runtime, validate_run_config=validate_run_config
)


def _make_setup(
    config_path: str,
    opts: list[str],
    roles: list[str],
    *,
    build_objective_fn: Callable[[Any, Any, Any], Any],
    algorithm_hooks: OnlineAlgorithmHooks,
) -> Any:
    from cosmos_framework.posttrain.entrypoints.grpo import _make_online_setup
    from cosmos_framework.posttrain.entrypoints.online_rollout import build_inprocess_rollout, park_inprocess_for_resume

    def build_generation(config: Any, rl: Any) -> dict[str, Any]:
        rollout = build_inprocess_rollout(config)
        park_inprocess_for_resume(config, rl, rollout)
        return {"rollout": rollout}

    return _make_online_setup(
        config_path,
        opts,
        roles,
        build_objective_fn=build_objective_fn,
        algorithm_hooks=algorithm_hooks,
        build_generation=build_generation,
    )


def main() -> None:
    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.posttrain.entrypoints import grpo
    from cosmos_framework.posttrain.utils.entry import cli, out_dir

    config_path, opts, validate = cli(
        "Cosmos3 language NFT", default_config="cosmos_framework/posttrain/config/config_language_nft.py"
    )
    config = load_config(config_path, ["--", *opts])
    if validate:
        grpo._validate_online_and_exit(config, ALGORITHM_HOOKS, grpo_entry=False)
    if getattr(config, "algorithm", None) != "language_nft":
        raise ValueError("the language NFT entry requires its own recipe")
    grpo._run_online(
        config,
        config_path,
        opts,
        out_dir(config),
        build_objective_fn=build_objective,
        algorithm_hooks=ALGORITHM_HOOKS,
        setup_workers=_make_setup,
    )


if __name__ == "__main__":
    main()
