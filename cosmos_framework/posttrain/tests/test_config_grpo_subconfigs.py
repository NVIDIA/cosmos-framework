# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GRPO's clipped-objective knobs + prompt source on `GRPOConfig`, the additive optimizer/model
fields, and the `export_*` relocation onto `RunConfig`.

Mostly typed carriers, pinned for SCHEMA (shape, defaults, guards, placement) rather than behaviour.
The exception is `data`, which the GRPO entry now reads to build its prompt source — its behaviour
lives in tests/test_roles_env_dataset.py and tests/test_control_bind_field.py."""

import pytest

from cosmos_framework.posttrain.config.model import HFModelConfig
from cosmos_framework.posttrain.config.rl import (
    DatasetConfig,
    DPOConfig,
    GRPOConfig,
    RunConfig,
)


@pytest.mark.L0
@pytest.mark.CPU
def test_prompt_source_guards() -> None:
    """What one config object can decide alone fails here; what depends on the reward it is paired
    with is left to bind_check, which sees both roles."""
    with pytest.raises(ValueError, match="needs rl.data.prompt_column"):
        DatasetConfig(path="p.jsonl")
    with pytest.raises(ValueError, match="require rl.data.path"):
        DatasetConfig(prompt_column="question")
    with pytest.raises(ValueError, match="require rl.data.path"):
        DatasetConfig(response_column="answer")
    with pytest.raises(ValueError, match="require rl.data.path"):
        DatasetConfig(shuffle=True)
    with pytest.raises(ValueError, match="either rl.data.path or rl.data.name"):
        DatasetConfig(name="org/data", path="p.jsonl", prompt_column="question")
    # ANY hub dataset is accepted now. The allowlist that used to reject this named ONE dataset
    # inside the dependency-light typed schema, i.e. config knew about an env. What still fails
    # loud is an INCOMPLETE spec, whichever dataset it is.
    with pytest.raises(ValueError, match="needs rl.data.subset"):
        DatasetConfig(name="org/data", prompt_column="question", response_column="answer")
    # A named source needs its columns too: without them the config would VALIDATE and then fail at
    # run time, since the builtin column mapping reads both off this object.
    with pytest.raises(ValueError, match="needs rl.data.prompt_column"):
        DatasetConfig(name="openai/gsm8k")
    # response_column is required because `prompt_source` reports this source as carrying ground
    # truth -- the claim a verifiable reward is validated against.
    with pytest.raises(ValueError, match="needs rl.data.response_column"):
        DatasetConfig(name="openai/gsm8k", subset="main", prompt_column="question")
    # subset is the HF *config* name; empty is not "no config" -- it reaches load_dataset as "" and
    # fails at ACTOR SETUP, i.e. after --validate passed and after GPUs are already held.
    with pytest.raises(ValueError, match="needs rl.data.subset"):
        DatasetConfig(name="openai/gsm8k", prompt_column="question", response_column="answer")
    # ...and a fully-specified source is accepted, with its HF config name and its columns.
    DatasetConfig(name="openai/gsm8k", subset="main", prompt_column="question", response_column="answer")
    with pytest.raises(ValueError, match="require rl.data.name"):
        DatasetConfig(subset="main")
    with pytest.raises(ValueError, match="require rl.data.name"):
        DatasetConfig(split="test")
    DatasetConfig(path="p.jsonl", prompt_column="question")  # the minimum valid JSONL source


@pytest.mark.L0
@pytest.mark.CPU
def test_export_fields_live_on_runconfig_not_the_model_spec() -> None:
    # Exporting is an OUTPUT concern with the run's lifetime, so it sits beside save_every /
    # checkpoint_format on RunConfig — not on HFModelConfig, which specifies how weights are LOADED.
    r = RunConfig()
    assert r.export_dir == "" and r.export_every == 0  # defaults carried verbatim from HFModelConfig
    assert not hasattr(HFModelConfig(), "export_dir")
    assert not hasattr(HFModelConfig(), "export_every")
    # On RunConfig ⇒ every algorithm inherits it, not just GRPO.
    assert GRPOConfig().export_dir == "" and DPOConfig().export_dir == ""


@pytest.mark.L0
@pytest.mark.CPU
def test_no_duplicate_save_cadence_knob() -> None:
    # Guard against re-introducing a second save-cadence field: `save_every` on RunConfig is THE
    # cadence knob (an earlier draft added a CheckpointConfig.save_freq that silently duplicated it,
    # alongside an `enable` implied by save_every>0 and a save_mode duplicating DPOConfig.save_async).
    c = GRPOConfig()
    assert c.save_every == 0
    for dead in ("save_freq", "ckpt"):
        assert not hasattr(c, dead), f"{dead} duplicates existing RunConfig/DPOConfig state"


@pytest.mark.L0
@pytest.mark.CPU
def test_grpo_guards() -> None:
    # group_size guard is main's; the two objective guards moved here when the knobs were flattened.
    with pytest.raises(ValueError, match="group_size must be >= 2"):
        GRPOConfig(group_size=1)
    # mu_iterations is pinned at 1 in BOTH directions. 0 is nonsense; >1 names a feature whose
    # surrogate exists but whose driver does not, so accepting it would train on-policy while the
    # run config advertised inner epochs.
    for bad in (0, 2):
        with pytest.raises(ValueError, match="mu_iterations must be 1"):
            GRPOConfig(mu_iterations=bad)
    assert GRPOConfig(mu_iterations=1).mu_iterations == 1
    with pytest.raises(ValueError, match="kl_beta must be >= 0"):
        GRPOConfig(kl_beta=-0.1)


@pytest.mark.L0
@pytest.mark.CPU
def test_policy_temperature_must_be_positive() -> None:
    """`GRPOConfig.temperature` divides the training logits — 0 gives inf/NaN, negatives invert."""
    from cosmos_framework.posttrain.config.rl import GRPOConfig

    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="temperature"):
            GRPOConfig(temperature=bad)
    GRPOConfig(temperature=1.0)  # the default stays valid


@pytest.mark.L0
@pytest.mark.CPU
def test_grpo_objective_identity_records_each_loss_semantic() -> None:
    from cosmos_framework.posttrain.config.build import build_objective

    legacy = build_objective(
        GRPOConfig(grpo_surrogate="legacy_pg", temperature=0.9),
        "unused",
        packer=object(),
    )
    assert legacy.identity == {
        "schema_version": 1,
        "algorithm": "grpo",
        "surrogate": "legacy_pg",
        "temperature": 0.9,
        "loss_type": "token_sum",
    }

    clipped = build_objective(
        GRPOConfig(grpo_surrogate="clipped", temperature=0.9, epsilon_low=0.1),
        "unused",
        packer=object(),
    )
    token_level_keys = {
        "schema_version",
        "algorithm",
        "surrogate",
        "temperature",
        "loss_type",
        "logprob_dtype",
        "epsilon_low",
        "epsilon_high",
        "kl_beta",
        "lower_bound_ratio",
        "use_rollout_logprobs_for_loss",
    }
    # Token level is recorded by ABSENCE: every earlier clipped checkpoint was trained under it, and
    # an unconditional key would refuse their exact resume on a byte that carries no information.
    assert set(clipped.identity) == token_level_keys
    assert clipped.identity["surrogate"] == "clipped"
    assert clipped.identity["temperature"] == 0.9
    assert clipped.identity["epsilon_low"] == 0.1
    assert clipped.identity["use_rollout_logprobs_for_loss"] is False

    sequence = build_objective(
        GRPOConfig(
            grpo_surrogate="clipped",
            importance_sampling_level="sequence",
            lower_bound_ratio=0.0,
            batch_per_replica=128,
            group_size=16,
            mini_batch_per_replica=32,
            certified_deterministic_forward=True,
            epsilon_low=3e-4,
            epsilon_high=4e-4,
        ),
        "unused",
        packer=object(),
    )
    assert sequence.identity["importance_sampling_level"] == "sequence"
    assert set(sequence.identity) == token_level_keys | {"importance_sampling_level"}


@pytest.mark.L0
@pytest.mark.CPU
def test_cispo_recipe_binds_the_surrogate_and_refuses_incompatible_ratios(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from cosmos_framework.posttrain.algorithm.agent_grpo import make_recorded_objective
    from cosmos_framework.posttrain.config.build import build_objective
    from cosmos_framework.posttrain.config.config_grpo import PosttrainGRPOConfig
    from cosmos_framework.posttrain.config.rl import BehaviorCorrectionConfig, ScoreCenteringConfig
    from cosmos_framework.posttrain.configs import cispo_qwen3b_gsm8k, grpo_qwen3b_gsm8k
    from cosmos_framework.posttrain.entrypoints.grpo import _validate_online_backend
    from cosmos_framework.posttrain.tests.helpers.config import skip_recipe_registration

    skip_recipe_registration(monkeypatch, grpo_qwen3b_gsm8k._make_root_config, PosttrainGRPOConfig)
    cfg = cispo_qwen3b_gsm8k.make_config()
    rl = replace(cfg.rl)
    identity = build_objective(rl, "unused", packer=object()).identity
    assert identity["surrogate"] == cfg.algorithm == "cispo"
    assert (identity["epsilon_low"], identity["epsilon_high"]) == (1.0, 5.0)
    assert cfg.rollout.temperature == identity["temperature"] == 1.0
    assert identity["use_rollout_logprobs_for_loss"]
    tis = BehaviorCorrectionConfig(mode="tis", tis_clip=6.0)
    for invalid in (
        dict(importance_sampling_level="sequence"),
        dict(lower_bound_ratio=3.0),
        dict(epsilon_high=float("inf")),
        dict(behavior_correction=tis),
        dict(use_rollout_logprobs_for_loss=False),
    ):
        with pytest.raises(ValueError, match="CISPO|already clips"):
            replace(rl, **invalid)

    cfg.rl = replace(
        rl,
        use_rollout_logprobs_for_loss=False,
        score_centering=ScoreCenteringConfig(enabled=True, compose="tis", tis_clip=6.0),
    )
    _validate_online_backend(cfg, cfg.rl)
    assert build_objective(cfg.rl, "unused", packer=object()).identity["score_centering"]["compose"] == "tis"

    cfg.rl = replace(rl, use_rollout_logprobs_for_loss=False, behavior_correction=tis)
    agent = make_recorded_objective(replace(cfg.rl, loss_type="seq-mean-token-mean"))
    assert agent.identity["behavior_correction"] == {"mode": "tis", "clip": 6.0}
    with pytest.raises(ValueError, match="behavior_correction.mode='tis'"):
        build_objective(cfg.rl, "unused", packer=object())
    with pytest.raises(ValueError, match="behavior_correction.mode='tis'"):
        _validate_online_backend(cfg, cfg.rl)


@pytest.mark.L0
@pytest.mark.CPU
def test_cispo_tis_cap_allows_decimal_roundoff_only() -> None:
    from dataclasses import replace

    from cosmos_framework.posttrain.config.rl import BehaviorCorrectionConfig, ScoreCenteringConfig, validate_cispo

    text = GRPOConfig(
        grpo_surrogate="cispo",
        epsilon_low=1.0,
        epsilon_high=0.14,
        lower_bound_ratio=0.0,
        use_rollout_logprobs_for_loss=False,
        score_centering=ScoreCenteringConfig(enabled=True, compose="tis", tis_clip=1.14),
    )
    agent = replace(
        text,
        score_centering=ScoreCenteringConfig(),
        behavior_correction=BehaviorCorrectionConfig(mode="tis", tis_clip=1.14),
    )
    validate_cispo(agent, recorded=True)
    for rl in (text, agent):
        with pytest.raises(ValueError, match="matching TIS"):
            replace(rl, epsilon_high=0.14 + 1e-12)
