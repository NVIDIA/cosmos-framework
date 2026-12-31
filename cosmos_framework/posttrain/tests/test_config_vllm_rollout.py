# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""RolloutConfig → vLLM engine kwargs / sampling mapping. No vLLM import — the mapping is a pure
function precisely so it is CPU-testable. (The GRPO entry's config plumbing moved to the shared config
system — `config_grpo.py`'s root carries `rollout: RolloutConfig` and the `cli` dotlist reaches it, and
the config schema itself is covered by tests/test_config_rl.py. The trainer↔engine same-weights default
now lives in `grpo.build_trainer`, pinned by `test_grpo_trainer_checkpoint_defaults_to_rollout` /
`_explicit_wins` in tests/test_entrypoints_grpo.py.)"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from omegaconf import OmegaConf

from cosmos_framework.posttrain.config.build import (
    _configure_vllm_runtime,
    hf_sampling_params,
    ppo_vllm_engine_kwargs,
    sampling_params,
    vllm_engine_kwargs,
)
from cosmos_framework.posttrain.config.rl import RolloutConfig


def _save_draft(directory: Path, names: tuple[str, ...] = ("layers.0.mlp.down_proj.weight",)) -> str:
    """Write a one-file safetensors draft checkpoint with ``names`` into ``directory``."""
    import torch
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    save_file({name: torch.zeros(2, 2) for name in names}, str(directory / "model.safetensors"))
    return str(directory)


@pytest.mark.L0
@pytest.mark.CPU
def test_rollout_telemetry_preserves_positional_engine_settings() -> None:
    cfg = RolloutConfig("model", None, None, None, False, 4, True, 0.7)
    assert cfg.enable_expert_parallel and cfg.gpu_memory_utilization == 0.7
    assert not cfg.engine_metrics and not cfg.emit_all_engine_metrics


@pytest.mark.L0
@pytest.mark.CPU
def test_single_turn_recipe_writes_the_proxy_and_engine_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    image = "registry.example/posttrain/core@sha256:" + "a" * 64
    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", image)
    recipe = RolloutConfig(name_or_path=str(tmp_path), temperature=0.8, tensor_parallel_size=2)
    with agent_run_dir() as root:
        service = SingleTurnService.resolve(
            recipe, replicas=1, offload_cycle=False, out_dir=str(root), record_routed_experts=True
        )
        launch = json.loads(service.path.read_text())
    assert launch["runtime"]["image"] == image
    assert launch["proxy"]["sampling"]["temperature"] == 0.8
    assert launch["runtime"]["tensor_parallel_size"] == 2 and launch["runtime"]["sleep_level"] is None
    assert service.runtime.return_routed_experts
    assert "--enable-return-routed-experts" not in service.runtime.engine_arguments


@pytest.mark.L0
@pytest.mark.CPU
def test_single_turn_r3_defaults_and_checkpoint_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.config.rl import GRPORolloutConfig
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    template = tmp_path / "service.json"
    recipe = GRPORolloutConfig(name_or_path=str(tmp_path), service_config=str(template))
    off = dict(r3_snapshot_target_group_only=False, r3_skip_decode_snapshot=False, engine_core_numa_affinity=False)
    automatic = dict(off, r3_snapshot_target_group_only=True, r3_skip_decode_snapshot=True)
    saved = dict(off, r3_skip_decode_snapshot=True, engine_core_numa_affinity=True)

    def resolve(settings: dict, trainer: dict | None = None) -> SingleTurnService:
        template.write_text(json.dumps({"runtime": settings}))
        return SingleTurnService.resolve(
            recipe,
            replicas=1,
            offload_cycle=False,
            out_dir=str(root),
            record_routed_experts=True,
            resume_trainer=trainer,
        )

    with agent_run_dir() as root:
        fresh = resolve({})
        assert fresh.r3_checkpoint_settings(snapshot_supported=True) == automatic
        assert fresh.r3_checkpoint_settings(snapshot_supported=False) == off
        assert resolve(off).r3_checkpoint_settings(snapshot_supported=True) == off
        assert resolve({}, {}).r3_checkpoint_settings(snapshot_supported=True) == off
        assert resolve({"r3_skip_decode_snapshot": True}, {}).r3_checkpoint_settings(snapshot_supported=True) == dict(
            off, r3_skip_decode_snapshot=True
        )
        restored = resolve({}, {"single_turn_r3": saved})
        wire = json.loads(restored.path.read_text())["runtime"]
        assert {name: wire[name] for name in saved} == saved
        assert restored.r3_checkpoint_settings(snapshot_supported=True) == saved
        with pytest.raises(ValueError, match="require the vLLM R3 snapshot patch"):
            restored.r3_checkpoint_settings(snapshot_supported=False)
        for key in saved:
            with pytest.raises(ValueError, match=key):
                resolve({key: not saved[key]}, {"single_turn_r3": saved})
        for invalid in (None, {}, dict(saved, r3_skip_decode_snapshot=1)):
            with pytest.raises(ValueError, match="Invalid saved R3 scheduler settings"):
                resolve({}, {"single_turn_r3": invalid})


@pytest.mark.L0
@pytest.mark.CPU
def test_single_turn_service_refuses_controller_owned_routing(tmp_path: Path) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.config.rl import GRPORolloutConfig
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    template = tmp_path / "service.json"
    recipe = GRPORolloutConfig(name_or_path=str(tmp_path), service_config=str(template))
    with agent_run_dir() as root:
        for key in ("multi_turn_session_routing", "multi_turn_eval_session_routing"):
            template.write_text(json.dumps({"proxy": {key: "consistent_hash"}}))
            with pytest.raises(ValueError, match=key):
                SingleTurnService.resolve(recipe, replicas=1, offload_cycle=False, out_dir=str(root))


@pytest.mark.L0
@pytest.mark.CPU
def test_single_turn_recipe_forwards_the_speculative_config_to_the_served_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.config.speculative import uses_block_verification
    from cosmos_framework.posttrain.roles.rollout.serving.config import speculative_config_argument
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    speculative = {"method": "dspark", "model": str(tmp_path / "draft"), "num_speculative_tokens": 7}
    with agent_run_dir() as root:
        plain = SingleTurnService.resolve(
            RolloutConfig(name_or_path=str(tmp_path)), replicas=1, offload_cycle=True, out_dir=str(root)
        )
        # Level 1 keeps a host copy of the draft, so the offload cycle is allowed.
        service = SingleTurnService.resolve(
            RolloutConfig(name_or_path=str(tmp_path), speculative_config=speculative),
            replicas=1,
            offload_cycle=True,
            out_dir=str(root),
        )
    assert "--speculative-config" not in plain.runtime.engine_arguments
    arguments = list(service.runtime.engine_arguments)
    assert json.loads(arguments[arguments.index("--speculative-config") + 1]) == speculative
    assert service.runtime.sleep_level == 1

    # Resolve aliases in input order before serializing the recipe for vLLM.
    for aliases, expected in (
        ({"rejection_sample_method": "block"}, True),
        ({"rejection-sample-method": "block"}, True),
        ({"rejection-sample-method": "standard"}, False),
        ({"rejection_sample_method": "standard", "rejection-sample-method": "block"}, True),
        ({"rejection-sample-method": "block", "rejection_sample_method": "standard"}, False),
    ):
        rollout = RolloutConfig(name_or_path=str(tmp_path), speculative_config={**speculative, **aliases})
        with agent_run_dir() as root:
            service = SingleTurnService.resolve(rollout, replicas=1, offload_cycle=True, out_dir=str(root))
        forwarded = speculative_config_argument(service.runtime.engine_arguments)
        assert forwarded is not None
        assert forwarded == {**speculative, "rejection_sample_method": "block" if expected else "standard"}
        assert uses_block_verification(rollout.speculative_config) is expected
        assert uses_block_verification(forwarded) is expected


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("speculative", "sleep_level", "offload_cycle", "refusal"),
    [
        pytest.param({"method": "dspark", "model": "DRAFT"}, 2, True, None, id="separate-draft-level2"),
        pytest.param({"model": "DRAFT"}, 2, True, None, id="inferred-method-separate-draft-level2"),
        pytest.param({"model": "MOE"}, 2, True, "has routed-expert tensors", id="inferred-method-moe-draft"),
        pytest.param(
            {"method": "dspark", "model": "BIN"}, 2, True, "holds no top-level \\*.safetensors", id="bin-only-draft"
        ),
        pytest.param({"method": "dspark", "model": "MOE"}, 2, True, "has routed-expert tensors", id="moe-draft"),
        pytest.param({"method": "dspark", "model": "MOE"}, 1, True, None, id="moe-draft-level1"),
        pytest.param(
            {"method": "dspark"}, 2, True, "cannot restore the speculative draft", id="draft-in-target-level2"
        ),
        pytest.param(
            {"method": "dspark", "model": "TARGET"}, 2, True, "cannot restore the speculative draft", id="target-level2"
        ),
        pytest.param(
            {"method": "mtp", "num_speculative_tokens": 1}, 2, True, "cannot restore the speculative draft", id="mtp"
        ),
        pytest.param(
            {"method": "dspark", "model": "MISSING"}, 2, True, "must be a local checkpoint directory", id="no-draft-dir"
        ),
        pytest.param({"method": "ngram", "num_speculative_tokens": 3}, 2, True, None, id="ngram-level2"),
        pytest.param({"method": "dspark"}, 1, True, None, id="draft-in-target-level1"),
        pytest.param({"method": "dspark"}, 2, False, None, id="no-offload-cycle"),
    ],
)
def test_served_grpo_level2_offload_cycle_accepts_only_a_reloadable_draft_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    speculative: dict[str, Any],
    sleep_level: int,
    offload_cycle: bool,
    refusal: str | None,
) -> None:
    """A level-2 sleep discards the draft; served wake reloads only a separate draft checkpoint from disk."""
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService, validate_served_grpo
    from cosmos_framework.posttrain.config.rl import GRPOConfig
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    import torch

    (tmp_path / "bin").mkdir()
    torch.save({"layers.0.mlp.down_proj.weight": torch.zeros(2, 2)}, tmp_path / "bin" / "pytorch_model.bin")
    paths = {
        "DRAFT": _save_draft(tmp_path / "draft"),
        "BIN": str(tmp_path / "bin"),
        "MOE": _save_draft(tmp_path / "moe", ("model.layers.0.mlp.experts.3.gate_proj.weight",)),
        "TARGET": str(tmp_path),
        "MISSING": str(tmp_path / "missing"),
    }
    speculative = {key: paths.get(value, value) for key, value in speculative.items()}
    rollout = RolloutConfig(name_or_path=str(tmp_path), sleep_level=sleep_level, speculative_config=speculative)
    config = SimpleNamespace(
        algorithm="grpo",
        grid=SimpleNamespace(backend="ray", gpu_placement="colocated" if offload_cycle else "separate"),
    )
    if refusal is not None:
        with pytest.raises(ValueError, match=refusal):
            validate_served_grpo(config, rollout, GRPOConfig())
        with agent_run_dir() as root, pytest.raises(ValueError, match=refusal):
            SingleTurnService.resolve(rollout, replicas=1, offload_cycle=offload_cycle, out_dir=str(root))
        return
    with agent_run_dir() as root:
        service = SingleTurnService.resolve(rollout, replicas=1, offload_cycle=offload_cycle, out_dir=str(root))
    assert "--speculative-config" in service.runtime.engine_arguments
    assert service.runtime.sleep_level == (sleep_level if offload_cycle else None)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("compilation", [{}, {"cudagraph_mode": "NONE"}], ids=["cuda-graphs", "no-graphs"])
@pytest.mark.parametrize("method", [None, "draft_model"], ids=["omitted", "explicit-draft-model"])
def test_rollout_config_guards_a_draft_whose_inferred_method_is_dspark(
    tmp_path: Path, compilation: dict[str, str], method: str | None
) -> None:
    """A speculators-format DSpark draft meets the variable-length guard whether ``method`` is omitted or the
    ``draft_model`` that vLLM 0.30.0 re-detects as ``dspark``."""
    draft = _save_draft(tmp_path / "drafter_init")
    (tmp_path / "drafter_init" / "config.json").write_text(
        json.dumps({"architectures": ["DSparkDraftModel"], "speculators_model_type": "dspark"})
    )
    speculative = {
        "model": draft,
        "num_speculative_tokens": 7,
        "num_speculative_tokens_per_batch_size": [[1, 16, 7], [17, 128, 5]],
    }
    if method is not None:
        speculative["method"] = method
    kwargs = {"enforce_eager": False, "compilation_config": compilation, "speculative_config": speculative}
    if not compilation:
        with pytest.raises(ValueError, match="num_speculative_tokens_per_batch_size with method=dspark"):
            RolloutConfig(**kwargs)
        return
    assert RolloutConfig(**kwargs).speculative_config.get("method") == method


@pytest.mark.L0
@pytest.mark.CPU
def test_served_grpo_refuses_template_adaptive_verification_that_the_typed_checks_never_see(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty typed config skips the speculative checks; the template's flag must not reach the engines."""
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService, validate_served_grpo
    from cosmos_framework.posttrain.config.rl import GRPOConfig
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    spec = json.dumps({"method": "dspark", "model": "/draft", "enable_adaptive_verification": True})
    template = tmp_path / "service.json"
    template.write_text(json.dumps({"runtime": {"engine_arguments": ["--speculative_config", spec]}}))
    rollout = RolloutConfig(name_or_path=str(tmp_path))
    rollout.service_config = str(template)
    config = SimpleNamespace(algorithm="grpo", grid=SimpleNamespace(backend="ray", gpu_placement="separate"))
    with pytest.raises(ValueError, match="configure speculative decoding with rollout.speculative_config"):
        validate_served_grpo(config, rollout, GRPOConfig(routing_replay="rollout"))
    template.write_text(json.dumps({"runtime": {"engine_arguments": ["--config", "vllm.yaml"]}}))
    with pytest.raises(ValueError, match="--config"):
        validate_served_grpo(config, rollout, GRPOConfig(routing_replay="rollout"))
    # Other engine arguments, including one that shares the --spec prefix, still pass through.
    template.write_text(json.dumps({"runtime": {"engine_arguments": ["--specialize-active-lora"]}}))
    with agent_run_dir() as root:
        service = SingleTurnService.resolve(rollout, replicas=1, offload_cycle=False, out_dir=str(root))
    assert "--specialize-active-lora" in service.runtime.engine_arguments


@pytest.mark.L0
@pytest.mark.CPU
def test_served_grpo_resolves_a_relative_draft_path_once_for_preflight_and_engines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served engines start in the source root, so a relative draft path would name another directory there."""
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.roles.rollout.serving.config import speculative_config_argument
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    draft = Path(_save_draft(tmp_path / "drafts" / "q3"))
    monkeypatch.chdir(tmp_path)
    rollout = RolloutConfig(
        name_or_path=str(tmp_path), sleep_level=2, speculative_config={"method": "dspark", "model": "drafts/q3"}
    )
    with agent_run_dir() as root:
        service = SingleTurnService.resolve(rollout, replicas=1, offload_cycle=True, out_dir=str(root))
    assert speculative_config_argument(service.runtime.engine_arguments)["model"] == str(draft.resolve())
    # A relative name that is not a local path is a repository ID: forwarded unchanged (level 1, no reload).
    hub = RolloutConfig(name_or_path=str(tmp_path), speculative_config={"method": "dspark", "model": "org/draft"})
    with agent_run_dir() as root:
        service = SingleTurnService.resolve(hub, replicas=1, offload_cycle=True, out_dir=str(root))
    assert speculative_config_argument(service.runtime.engine_arguments)["model"] == "org/draft"


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("model", [123, "", ["/draft"]], ids=["int", "empty", "list"])
def test_rollout_config_refuses_a_draft_model_that_is_not_a_path_string(model: object) -> None:
    with pytest.raises(TypeError, match="speculative_config.model must be a non-empty string"):
        RolloutConfig(speculative_config={"method": "dspark", "model": model})
    assert "model" in RolloutConfig(speculative_config={"method": "mtp", "model": None}).speculative_config


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("adaptive", "routing_replay", "refused"),
    [
        pytest.param(True, "rollout", True, id="adaptive-replay"),
        pytest.param("true", "rollout", True, id="adaptive-string-replay"),
        pytest.param(True, "off", False, id="adaptive-no-replay"),
        pytest.param(False, "rollout", False, id="fixed-replay"),
    ],
)
def test_served_grpo_refuses_adaptive_verification_with_rollout_routing_replay(
    adaptive: object, routing_replay: str, refused: bool
) -> None:
    """vLLM 0.30.0's per-accepted-token routed-expert record fails under adaptive verification."""
    from cosmos_framework.posttrain.config.grpo_serving import _require_rl_compatible_speculation, validate_served_grpo
    from cosmos_framework.posttrain.config.rl import GRPOConfig

    rollout = RolloutConfig(
        speculative_config={"method": "dspark", "model": "/draft", "enable_adaptive_verification": adaptive}
    )
    rl = SimpleNamespace(routing_replay=routing_replay)
    if not refused:
        _require_rl_compatible_speculation(rollout, rl)
        return
    with pytest.raises(ValueError, match="enable_adaptive_verification=true cannot run with rl.routing_replay"):
        _require_rl_compatible_speculation(rollout, rl)
    config = SimpleNamespace(algorithm="grpo", grid=SimpleNamespace(backend="ray", gpu_placement="separate"))
    with pytest.raises(ValueError, match="cannot run with rl.routing_replay=rollout"):
        validate_served_grpo(config, rollout, GRPOConfig(routing_replay="rollout"))
    # A later hyphenated field overrides the earlier spelling in EngineArgs.
    override = "on" if adaptive is True else adaptive
    rollout = RolloutConfig(
        speculative_config={
            **rollout.speculative_config,
            "enable_adaptive_verification": False,
            "enable-adaptive-verification": override,
        }
    )
    with pytest.raises(ValueError, match="cannot run with rl.routing_replay=rollout"):
        validate_served_grpo(config, rollout, GRPOConfig(routing_replay="rollout"))


def _served_rollout(speculative: dict[str, Any], **fields: object) -> SimpleNamespace:
    """The rollout fields served GRPO's speculative preflight reads."""
    return SimpleNamespace(
        speculative_config=speculative,
        **{"name_or_path": "/target", "load_format": "auto", "tensor_parallel_size": 1, **fields},
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_rollout_config_refuses_dspark_adaptive_verification_above_tp_1() -> None:
    """The in-process engine's ranks run vLLM's V2 runner too: adaptive verification would let each rank pick the
    positions it verifies from its own draft confidences."""
    adaptive = {
        "method": "dspark",
        "model": "/draft",
        "num_speculative_tokens": 8,
        "enable_adaptive_verification": True,
    }
    with pytest.raises(ValueError, match="which the ranks do not share"):
        RolloutConfig(speculative_config=adaptive, tensor_parallel_size=2)
    assert RolloutConfig(speculative_config=adaptive).tensor_parallel_size == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_served_grpo_preflight_checks_the_draft_against_the_target(tmp_path: Path) -> None:
    """The recipe check runs the served runtime's draft checks before any service starts: a dspark_conv draft whose
    target cannot be read is refused there, not first at engine start."""
    from cosmos_framework.posttrain.config.grpo_serving import _require_rl_compatible_speculation
    from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import ARCHITECTURE

    draft, target = tmp_path / "draft", tmp_path / "target"
    draft.mkdir()
    target.mkdir()
    (draft / "config.json").write_text(json.dumps({"architectures": [ARCHITECTURE]}))
    rollout = _served_rollout({"method": "dspark", "model": str(draft)}, name_or_path=str(target))
    with pytest.raises(ValueError, match="has no config.json"):
        _require_rl_compatible_speculation(rollout, SimpleNamespace(routing_replay="off"))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "setting",
    [
        pytest.param({"enable-adaptive-verification": True}, id="hyphenated-key"),
        pytest.param({"enable_adaptive_verification": "yes"}, id="yes-string"),
    ],
)
def test_adaptive_verification_is_read_as_vllm_reads_it(setting: dict) -> None:
    """vLLM 0.30.0 turns '-' in a key into '_' and parses the flag as a pydantic bool: both spellings enable it, so
    both are refused with routing replay, and for a DSpark draft at tensor parallel > 1; fixed-length DSpec stays."""
    from cosmos_framework.posttrain.config.grpo_serving import _require_rl_compatible_speculation
    from cosmos_framework.posttrain.roles.rollout.serving.config import require_servable_draft

    replay = SimpleNamespace(routing_replay="rollout")
    adaptive = {"method": "dspark", "model": "/draft", **setting}
    with pytest.raises(ValueError, match="cannot run with rl.routing_replay=rollout"):
        _require_rl_compatible_speculation(_served_rollout(adaptive), replay)
    with pytest.raises(ValueError, match="records no routed experts"):
        require_servable_draft(adaptive, model_path="/target", load_format="auto", return_routed_experts=True)
    with pytest.raises(ValueError, match="which the ranks do not share"):
        require_servable_draft(
            adaptive, model_path="/target", load_format="auto", return_routed_experts=False, tensor_parallel_size=8
        )
    fixed = {"method": "dspark", "model": "/draft", "enable-adaptive-verification": "no"}
    _require_rl_compatible_speculation(_served_rollout(fixed, tensor_parallel_size=8), replay)
    require_servable_draft(
        fixed, model_path="/target", load_format="auto", return_routed_experts=True, tensor_parallel_size=8
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        require_servable_draft(
            {**fixed, "enable-adaptive-verification": "maybe"},
            model_path="/target",
            load_format="auto",
            return_routed_experts=False,
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("method", "enforce_eager", "compilation", "refused"),
    [
        pytest.param("dspark", False, {}, True, id="dspark-cuda-graphs"),
        pytest.param("dspark", False, {"cudagraph_mode": "FULL_DECODE_ONLY"}, True, id="dspark-full-decode-graphs"),
        pytest.param("dspark", False, {"cudagraph_mode": "NONE"}, False, id="dspark-compiled-without-graphs"),
        pytest.param("dspark", False, {"cudagraph_mode": "none"}, False, id="dspark-lowercase-none"),
        pytest.param("dspark", False, {"cudagraph_mode": None}, True, id="dspark-cudagraph-mode-null-is-unset"),
        pytest.param("dspark", True, {}, False, id="dspark-eager"),
        pytest.param("eagle", False, {}, False, id="other-method"),
    ],
)
def test_rollout_config_refuses_dspark_batch_size_draft_lengths_under_cuda_graphs(
    method: str, enforce_eager: bool, compilation: dict[str, str], refused: bool
) -> None:
    """DSpark with batch-size-dependent draft lengths crashed served GRPO under CUDA graphs (vLLM 0.30.0)."""
    speculative = {
        "method": method,
        "model": "/draft",
        "num_speculative_tokens": 7,
        "num_speculative_tokens_per_batch_size": [[1, 16, 7], [17, 64, 5], [65, 128, 4]],
    }
    kwargs = {"enforce_eager": enforce_eager, "compilation_config": compilation, "speculative_config": speculative}
    if refused:
        with pytest.raises(ValueError, match="num_speculative_tokens_per_batch_size with method=dspark"):
            RolloutConfig(**kwargs)
        speculative["num-speculative-tokens-per-batch-size"] = speculative.pop("num_speculative_tokens_per_batch_size")
        with pytest.raises(ValueError, match="num_speculative_tokens_per_batch_size with method=dspark"):
            RolloutConfig(**kwargs)
        return
    cfg = RolloutConfig(**kwargs)
    assert cfg.speculative_config["num_speculative_tokens_per_batch_size"][0] == [1, 16, 7]


_TEMPLATE_DRAFT = json.dumps({"method": "dspark", "model": "/draft", "num_speculative_tokens": 7})


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "engine_arguments",
    [
        pytest.param(["--speculative-config", _TEMPLATE_DRAFT], id="speculative-config"),
        pytest.param([f"--speculative-config={_TEMPLATE_DRAFT}"], id="speculative-config-equals"),
        pytest.param(["--speculative_config", _TEMPLATE_DRAFT], id="speculative-config-underscore"),
        pytest.param(["-sc", _TEMPLATE_DRAFT], id="short-flag"),
        pytest.param(["--speculative-c", _TEMPLATE_DRAFT], id="abbreviated"),
        pytest.param(["--speculative-config.enable_adaptive_verification", "true"], id="dotted-key"),
        pytest.param(["--spec-method", "dspark", "--spec-model", "/draft"], id="per-key-flags"),
        pytest.param(["--spec-tokens=7"], id="spec-tokens"),
    ],
)
def test_served_grpo_refuses_speculative_flags_in_the_service_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_arguments: list[str]
) -> None:
    """A template flag would reach the engines without the level-2 check that `rollout.speculative_config` gets."""
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService, validate_served_grpo
    from cosmos_framework.posttrain.config.rl import GRPOConfig, GRPORolloutConfig
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    template = tmp_path / "service.json"
    template.write_text(json.dumps({"runtime": {"engine_arguments": engine_arguments}}))
    # The case that bypassed the guard: colocated offload at level 2 with the draft only in the template.
    rollout = GRPORolloutConfig(name_or_path=str(tmp_path), sleep_level=2, service_config=str(template))
    config = SimpleNamespace(algorithm="grpo", grid=SimpleNamespace(backend="ray", gpu_placement="colocated"))
    with pytest.raises(ValueError, match="configure speculative decoding with rollout.speculative_config"):
        validate_served_grpo(config, rollout, GRPOConfig())
    with agent_run_dir() as root, pytest.raises(ValueError, match="rollout.speculative_config"):
        SingleTurnService.resolve(rollout, replicas=1, offload_cycle=True, out_dir=str(root))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("engine_arguments", "message"),
    [
        pytest.param(None, "must be a list of arguments", id="null"),
        pytest.param("--enforce-eager", "must be a list of arguments", id="string"),
        pytest.param([7], "each argument is a nonempty string", id="non-string-item"),
        pytest.param([""], "each argument is a nonempty string", id="empty-item"),
    ],
)
def test_served_grpo_explains_a_malformed_template_argument_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_arguments: Any, message: str
) -> None:
    """The flag scan validates the list first, so a malformed template gets `RuntimeConfig`'s error."""
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService, validate_served_grpo
    from cosmos_framework.posttrain.config.rl import GRPOConfig, GRPORolloutConfig
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    template = tmp_path / "service.json"
    template.write_text(json.dumps({"runtime": {"engine_arguments": engine_arguments}}))
    rollout = GRPORolloutConfig(name_or_path=str(tmp_path), service_config=str(template))
    config = SimpleNamespace(algorithm="grpo", grid=SimpleNamespace(backend="ray", gpu_placement="colocated"))
    with pytest.raises(ValueError, match=rf"runtime\.engine_arguments .*{message}"):
        validate_served_grpo(config, rollout, GRPOConfig())
    with agent_run_dir() as root, pytest.raises(ValueError, match=rf"runtime\.engine_arguments .*{message}"):
        SingleTurnService.resolve(rollout, replicas=1, offload_cycle=False, out_dir=str(root))


@pytest.mark.L0
@pytest.mark.CPU
def test_served_grpo_keeps_template_flags_that_only_share_the_spec_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.config.rl import GRPORolloutConfig
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    template = tmp_path / "service.json"
    template.write_text(json.dumps({"runtime": {"engine_arguments": ["--specialize-active-lora"]}}))
    rollout = GRPORolloutConfig(name_or_path=str(tmp_path), service_config=str(template))
    with agent_run_dir() as root:
        service = SingleTurnService.resolve(rollout, replicas=1, offload_cycle=False, out_dir=str(root))
    assert "--specialize-active-lora" in service.runtime.engine_arguments


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_single_gpu_defaults() -> None:
    cfg = RolloutConfig()
    kw = vllm_engine_kwargs(cfg)
    assert kw["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert kw["gpu_memory_utilization"] == 0.3  # colocated default (engine shares the GPU)
    assert kw["max_model_len"] == 1024 and kw["dtype"] == "bfloat16" and kw["enforce_eager"] is True
    assert cfg.sleep_level == 1
    assert kw["runner"] == "generate" and kw["convert"] == "none"
    # stale-KV guard: prefix caching must be OFF by default (weight sync never invalidates the cache)
    assert kw["enable_prefix_caching"] is False
    assert kw["enable_expert_parallel"] is False
    assert kw["moe_backend"] == "auto"
    assert "batch_invariant" not in kw
    assert "attention_config" not in kw
    # TP=1: NO distributed wiring keys (a bare LLM must not get an executor backend)
    for k in (
        "tensor_parallel_size",
        "distributed_executor_backend",
        "disable_custom_all_reduce",
        "load_format",
        "seed",
    ):
        assert k not in kw, f"unexpected key {k} for TP=1"


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (True, TypeError, "must be a non-bool integer"),
        (1.0, TypeError, "must be a non-bool integer"),
        (0, ValueError, "must be 1 or 2"),
        (3, ValueError, "must be 1 or 2"),
    ],
)
def test_rollout_config_rejects_invalid_sleep_level(
    value: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        RolloutConfig(sleep_level=value)  # type: ignore[arg-type]


@pytest.mark.L0
@pytest.mark.CPU
def test_rollout_config_threads_only_an_explicit_dummy_load_format() -> None:
    assert "load_format" not in vllm_engine_kwargs(RolloutConfig())
    assert vllm_engine_kwargs(RolloutConfig(load_format="dummy"))["load_format"] == "dummy"
    with pytest.raises(ValueError, match=r"load_format must be auto\|dummy"):
        RolloutConfig(load_format="safetensors")


@pytest.mark.L0
@pytest.mark.CPU
def test_generic_engine_weight_transfer_requires_compatible_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from cosmos_framework.posttrain.config.build import ppo_vllm_engine_kwargs
    from cosmos_framework.posttrain.config.config_language_nft import PosttrainLanguageNFTConfig
    from cosmos_framework.posttrain.config.config_opd import PosttrainOPDConfig
    from cosmos_framework.posttrain.config.config_ppo import PosttrainPPOConfig
    from cosmos_framework.posttrain.entrypoints.online_rollout import build_inprocess_rollout

    root_kwargs: dict[str, Any] = dict(
        model=None, optimizer=None, scheduler=None, dataloader_train=None, dataloader_val=None
    )
    cfg = RolloutConfig()
    assert cfg.weight_transfer_backend is None
    legacy = _build_with_fake_vllm(monkeypatch, cfg)
    assert "weight_transfer_config" not in legacy.model.kwargs
    cfg.weight_transfer_backend = "ipc"
    assert vllm_engine_kwargs(cfg)["weight_transfer_config"] == {"backend": "ipc"}
    assert PosttrainOPDConfig(**root_kwargs).rollout.weight_transfer_backend is None
    assert PosttrainPPOConfig(**root_kwargs).rollout.weight_transfer_backend is None
    assert PosttrainLanguageNFTConfig(**root_kwargs).rollout.weight_transfer_backend is None
    for algorithm in ("opd", "language_nft"):
        with pytest.raises(ValueError, match="IPC|weight_transfer_backend"):
            build_inprocess_rollout(SimpleNamespace(algorithm=algorithm, rollout=cfg))
    with pytest.raises(ValueError, match="supported only by the GRPO entrypoint"):
        ppo_vllm_engine_kwargs(cfg, behavior_top_k=1)
    # An old engine cannot silently change the explicitly requested backend.
    with pytest.raises(ValueError, match="configured native vLLM IPC requires the upgraded runtime"):
        _build_with_fake_vllm(monkeypatch, cfg)
    with pytest.raises(ValueError, match="weight_transfer_backend"):
        RolloutConfig(weight_transfer_backend="sharded_rdt")


@pytest.mark.L0
@pytest.mark.CPU
def test_local_hf_config_resolution_retries_transient_os_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    import transformers

    import cosmos_framework.posttrain.config.build as build

    calls: list[tuple[str, bool]] = []
    sleeps: list[float] = []

    def resolve(name_or_path: str, *, trust_remote_code: bool) -> Any:
        calls.append((name_or_path, trust_remote_code))
        if len(calls) < 3:
            raise OSError("transient shared-filesystem visibility failure")
        return SimpleNamespace(model_type="fake")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", resolve)
    monkeypatch.setattr(build.time, "sleep", sleeps.append)

    result = build._resolve_hf_config_with_local_retry(str(tmp_path), trust_remote_code=True)

    assert result.model_type == "fake"
    assert calls == [(str(tmp_path), True)] * 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.L0
@pytest.mark.CPU
def test_remote_hf_config_resolution_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    import cosmos_framework.posttrain.config.build as build

    calls: list[str] = []
    sleeps: list[float] = []

    def resolve(name_or_path: str, *, trust_remote_code: bool) -> Any:
        del trust_remote_code
        calls.append(name_or_path)
        raise OSError("remote repository failure")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", resolve)
    monkeypatch.setattr(build.time, "sleep", sleeps.append)

    with pytest.raises(OSError, match="remote repository failure"):
        build._resolve_hf_config_with_local_retry("org/model", trust_remote_code=False)

    assert calls == ["org/model"]
    assert sleeps == []


@pytest.mark.L0
@pytest.mark.CPU
def test_local_hf_config_resolution_reraises_after_the_last_retry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import transformers

    import cosmos_framework.posttrain.config.build as build

    failure = OSError("persistent shared-filesystem visibility failure")
    calls: list[str] = []
    sleeps: list[float] = []

    def resolve(name_or_path: str, *, trust_remote_code: bool) -> Any:
        del trust_remote_code
        calls.append(name_or_path)
        raise failure

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", resolve)
    monkeypatch.setattr(build.time, "sleep", sleeps.append)

    with pytest.raises(OSError) as raised:
        build._resolve_hf_config_with_local_retry(str(tmp_path), trust_remote_code=False)

    assert raised.value is failure
    assert calls == [str(tmp_path)] * 6
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0]


@pytest.mark.L0
@pytest.mark.CPU
def test_local_hf_config_resolution_does_not_retry_non_os_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import transformers

    import cosmos_framework.posttrain.config.build as build

    calls: list[str] = []
    sleeps: list[float] = []

    def resolve(name_or_path: str, *, trust_remote_code: bool) -> Any:
        del trust_remote_code
        calls.append(name_or_path)
        raise ValueError("unrecognized model config")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", resolve)
    monkeypatch.setattr(build.time, "sleep", sleeps.append)

    with pytest.raises(ValueError, match="unrecognized model config"):
        build._resolve_hf_config_with_local_retry(str(tmp_path), trust_remote_code=False)

    assert calls == [str(tmp_path)]
    assert sleeps == []


def _build_with_fake_vllm(
    monkeypatch: pytest.MonkeyPatch, cfg: RolloutConfig, resolved_speculative: object | None = None
) -> Any:
    """Run `build_vllm_rollout` against a recording `vllm.LLM`; the engine kwargs land on `.model.kwargs`.

    ``resolved_speculative`` stands in for the engine's resolved ``SpeculativeConfig``; when given, the fake
    exposes it as ``llm_engine.vllm_config.speculative_config``.
    """
    import sys
    from types import ModuleType, SimpleNamespace

    import transformers

    import cosmos_framework.posttrain.utils.rank_state as rank_state
    from cosmos_framework.posttrain.config.build import build_vllm_rollout

    class _FakeLLM:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.rpc_calls: list[object] = []
            if resolved_speculative is not None:
                self.llm_engine = SimpleNamespace(vllm_config=SimpleNamespace(speculative_config=resolved_speculative))

        def collective_rpc(self, method: object) -> list[int]:
            self.rpc_calls.append(method)
            return [1]  # one in-process worker that loaded one tensor

    vllm = ModuleType("vllm")
    vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(to_dict=lambda: {"model_type": "fake"}),
    )
    monkeypatch.setattr(rank_state, "gather_rank_states", lambda state, *, context: {0: state})
    return build_vllm_rollout(cfg, SimpleNamespace(adds_special_tokens=lambda: False))


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_threads_sleep_level(monkeypatch: pytest.MonkeyPatch) -> None:
    rollout = _build_with_fake_vllm(monkeypatch, RolloutConfig(sleep_level=2))

    assert rollout._sleep_level == 2
    assert rollout.model.kwargs["enable_sleep_mode"] is True


@pytest.mark.L0
@pytest.mark.CPU
def test_rollout_config_refuses_a_separate_draft_model_under_dummy_load(tmp_path: Path) -> None:
    """A dummy-built DSpark draft aliases the target's embedding and LM head (measured on G02: 1.7 instead of
    2.3-2.9 tokens per verifying forward), so a separate draft checkpoint requires the real load format."""
    with pytest.raises(ValueError, match="needs rollout.load_format=auto"):
        RolloutConfig(load_format="dummy", speculative_config={"method": "dspark", "model": str(tmp_path)})

    ngram = RolloutConfig(load_format="dummy", speculative_config={"method": "ngram", "num_speculative_tokens": 4})
    assert vllm_engine_kwargs(ngram)["speculative_config"] == {"method": "ngram", "num_speculative_tokens": 4}


def _resolved_speculative(method: str, draft_model: str) -> SimpleNamespace:
    """The fields of vLLM's resolved ``SpeculativeConfig`` that the rollout reads (bf16, non-MLA draft)."""
    return SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(model=draft_model, quantization=None, use_mla=False),
        target_model_config=SimpleNamespace(model="/ckpt/target", model_weights=""),
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_tracks_a_draft_model_only_when_it_must_be_reloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    speculative = {"method": "dspark", "model": _save_draft(tmp_path)}
    dspark = _resolved_speculative("dspark", str(tmp_path))
    ngram_cfg = {"method": "ngram", "num_speculative_tokens": 4}

    level1 = _build_with_fake_vllm(monkeypatch, RolloutConfig(speculative_config=speculative), dspark)
    ngram = _build_with_fake_vllm(
        monkeypatch, RolloutConfig(sleep_level=2, speculative_config=ngram_cfg), _resolved_speculative("ngram", "ngram")
    )
    level2 = _build_with_fake_vllm(monkeypatch, RolloutConfig(sleep_level=2, speculative_config=speculative), dspark)

    assert level1._draft_model_path is None and ngram._draft_model_path is None
    assert level2._draft_model_path == str(tmp_path)
    assert level1.model.rpc_calls == ngram.model.rpc_calls == level2.model.rpc_calls == []


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_reloads_a_draft_vllm_resolved_without_a_configured_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The draft path comes from the engine's resolved config, not from ``speculative_config.model``."""
    cfg = RolloutConfig(sleep_level=2, speculative_config={"method": "eagle", "num_speculative_tokens": 3})

    rollout = _build_with_fake_vllm(monkeypatch, cfg, _resolved_speculative("eagle", _save_draft(tmp_path)))

    assert rollout._draft_model_path == str(tmp_path)


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_refuses_a_level2_draft_its_reload_cannot_restore(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The in-process path refuses at construction what its first level-2 wake could not reload."""
    cfg = RolloutConfig(sleep_level=2, speculative_config={"method": "eagle", "num_speculative_tokens": 3})
    with pytest.raises(ValueError, match="holds no top-level"):
        _build_with_fake_vllm(monkeypatch, cfg, _resolved_speculative("eagle", str(tmp_path)))
    moe = _save_draft(tmp_path / "moe", ("model.layers.0.block_sparse_moe.experts.0.w1.weight",))
    with pytest.raises(ValueError, match="has routed-expert tensors"):
        _build_with_fake_vllm(monkeypatch, cfg, _resolved_speculative("eagle", moe))


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_refuses_a_draft_inside_the_target_checkpoint_at_level2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """vLLM resolves ``mtp`` without ``model`` to the target's checkpoint; level 2 would discard that draft."""
    mtp = {"method": "mtp", "num_speculative_tokens": 1}

    with pytest.raises(ValueError, match="uses draft weights from the target checkpoint"):
        _build_with_fake_vllm(
            monkeypatch,
            RolloutConfig(sleep_level=2, speculative_config=mtp),
            _resolved_speculative("mtp", "/ckpt/target"),
        )
    level1 = _build_with_fake_vllm(
        monkeypatch, RolloutConfig(speculative_config=mtp), _resolved_speculative("mtp", "/ckpt/target")
    )
    assert level1._draft_model_path is None


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_refuses_a_level2_draft_when_the_engine_cannot_resolve_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = RolloutConfig(sleep_level=2, speculative_config={"method": "dspark", "model": str(tmp_path)})

    with pytest.raises(ValueError, match="exposes no llm_engine.vllm_config"):
        _build_with_fake_vllm(monkeypatch, cfg)


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_refuses_a_reloaded_draft_model_that_is_not_a_local_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    speculative = {"method": "dspark", "model": "some-org/some-draft"}

    with pytest.raises(ValueError, match="must be a local checkpoint directory"):
        _build_with_fake_vllm(
            monkeypatch,
            RolloutConfig(sleep_level=2, speculative_config=speculative),
            _resolved_speculative("dspark", "some-org/some-draft"),
        )


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("validation", [False, True], ids=["training", "validation"])
def test_dummy_loaded_rollout_refuses_to_generate_before_a_publication_commits(
    monkeypatch: pytest.MonkeyPatch,
    validation: bool,
) -> None:
    from cosmos_framework.posttrain.roles.rollout.validation import ValidationRolloutContext
    from cosmos_framework.posttrain.schema import ObsBundle

    rollout = _build_with_fake_vllm(monkeypatch, RolloutConfig(load_format="dummy"))
    prompts = [ObsBundle(representations={"prompt": "1 + 1 ="}, id="p0")]
    context = ValidationRolloutContext(model_step=0) if validation else None

    # The initial publication also commits version 0, so the version alone cannot prove publication.
    assert rollout.weight_version() == 0
    with pytest.raises(RuntimeError, match="load_format='dummy' and holds random weights"):
        rollout.generate(prompts, group=1, validation=context)


@pytest.mark.L0
@pytest.mark.CPU
def test_dummy_loaded_rollout_may_generate_after_its_first_committed_publication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    _build_with_fake_vllm(monkeypatch, RolloutConfig())._require_published_weights()

    rollout = _build_with_fake_vllm(monkeypatch, RolloutConfig(load_format="dummy"))
    rollout._weight_backend = SimpleNamespace(mover=object())
    rollout.mark_weight_version_ready(0)
    rollout.prepare_weight_version(0, None)
    with pytest.raises(RuntimeError, match="no weight version has been committed"):
        rollout._require_published_weights()

    rollout.commit_weight_version(0)

    rollout._require_published_weights()
    assert rollout.weight_version() == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_dummy_loaded_rollout_refuses_stamp_only_apply_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    rollout = _build_with_fake_vllm(monkeypatch, RolloutConfig(load_format="dummy"))
    with pytest.raises(RuntimeError, match="needs a streaming weight edge"):
        rollout.apply_weights(None)
    assert rollout.weight_version() == 0

    static = _build_with_fake_vllm(monkeypatch, RolloutConfig())
    static.apply_weights(None)
    assert static.weight_version() == 1


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("load_format", "loaded", "destinations", "accepted"),
    [
        ("dummy", None, None, False),
        ("dummy", None, ("w",), False),
        ("dummy", {"w"}, None, True),
        ("auto", None, None, True),
    ],
    ids=["dummy-unverifiable", "dummy-mapped", "dummy-reported", "auto-unverifiable"],
)
def test_dummy_loaded_rollout_requires_a_verifiable_weight_stream(
    monkeypatch: pytest.MonkeyPatch,
    load_format: str,
    loaded: set[str] | None,
    destinations: tuple[str, ...] | None,
    accepted: bool,
) -> None:
    from types import SimpleNamespace

    rollout = _build_with_fake_vllm(monkeypatch, RolloutConfig(load_format=load_format))
    rollout._engine_names = {"w"}
    rollout._loaded_names = loaded
    backend = SimpleNamespace(bucket_count=lambda: 2, destination_names=lambda: destinations)

    rollout._coverage_check(backend, 0)
    if accepted:
        rollout._coverage_check(backend, 1)
    else:
        with pytest.raises(ValueError, match="cannot verify this weight stream"):
            rollout._coverage_check(backend, 1)


@pytest.mark.L0
@pytest.mark.CPU
def test_build_vllm_rollout_threads_performance_knobs_through_the_engine_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compilation = {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}
    rollout = _build_with_fake_vllm(
        monkeypatch,
        RolloutConfig(enforce_eager=False, compilation_config=compilation, async_scheduling=True, max_num_seqs=16),
    )

    kwargs = rollout.model.kwargs
    assert kwargs["enforce_eager"] is False
    assert kwargs["compilation_config"] == compilation
    assert kwargs["async_scheduling"] is True and kwargs["max_num_seqs"] == 16
    assert "kv_cache_memory_bytes" not in kwargs


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_tp_adds_spmd_wiring_and_seed():
    kw = vllm_engine_kwargs(
        RolloutConfig(tensor_parallel_size=2, seed=7, gpu_memory_utilization=0.5, moe_backend="triton")
    )
    assert kw["tensor_parallel_size"] == 2
    assert kw["distributed_executor_backend"] == "external_launcher"  # reuse the per-replica group as TP
    assert kw["disable_custom_all_reduce"] is True  # per-actor GPU isolation breaks vLLM's P2P probe
    assert kw["seed"] == 7 and kw["gpu_memory_utilization"] == 0.5
    assert kw["moe_backend"] == "triton"


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_enable_custom_all_reduce_only_when_opted_in() -> None:
    assert vllm_engine_kwargs(RolloutConfig(tensor_parallel_size=4))["disable_custom_all_reduce"] is True
    opted_in = vllm_engine_kwargs(RolloutConfig(tensor_parallel_size=4, custom_all_reduce=True))
    assert opted_in["disable_custom_all_reduce"] is False


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"custom_all_reduce": "yes", "tensor_parallel_size": 4}, TypeError, "must be a bool"),
        ({"custom_all_reduce": True, "tensor_parallel_size": 1}, ValueError, r"\[2, 4, 6, 8\]"),
        ({"custom_all_reduce": True, "tensor_parallel_size": 3}, ValueError, r"\[2, 4, 6, 8\]"),
    ],
    ids=["non-bool", "single-gpu-engine", "unsupported-world-size"],
)
def test_rollout_config_rejects_invalid_custom_all_reduce(
    overrides: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        RolloutConfig(**overrides)  # type: ignore[arg-type]


@pytest.mark.L0
@pytest.mark.CPU
def test_custom_all_reduce_engine_refuses_an_inexact_visible_tp_world(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM must see this TP replica exactly, never an isolated GPU or another replica's GPUs."""
    from cosmos_framework.posttrain.config.build import _require_visible_tensor_parallel_peers

    opted_in = RolloutConfig(tensor_parallel_size=4, custom_all_reduce=True)
    for visible in ("3", "3,0", "3,0,1,2,4"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        with pytest.raises(ValueError, match="exactly its tensor-parallel world"):
            _build_with_fake_vllm(monkeypatch, opted_in)
    _require_visible_tensor_parallel_peers(RolloutConfig(tensor_parallel_size=4))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,0,1,2")
    _require_visible_tensor_parallel_peers(opted_in)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    _require_visible_tensor_parallel_peers(opted_in)


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_threads_expert_parallel_to_vllm() -> None:
    kw = vllm_engine_kwargs(RolloutConfig(tensor_parallel_size=4, enable_expert_parallel=True))

    assert kw["enable_expert_parallel"] is True


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_thread_model_and_tokenizer_revisions() -> None:
    kw = vllm_engine_kwargs(
        RolloutConfig(
            name_or_path="org/model",
            revision="model-commit",
            tokenizer_revision="tokenizer-commit",
        )
    )

    assert kw["revision"] == "model-commit"
    assert kw["tokenizer_revision"] == "tokenizer-commit"


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_thread_remote_code_contract() -> None:
    """The rollout config carries its own trust opt-in, independent of the policy-owned decision."""
    kw = vllm_engine_kwargs(RolloutConfig(trust_remote_code=True))

    assert kw["trust_remote_code"] is True


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_propagate_policy_remote_code_trust() -> None:
    """The policy-owned trust decision reaches vLLM even when the rollout config leaves it off."""
    kw = vllm_engine_kwargs(RolloutConfig(), trust_remote_code=True)

    assert kw["trust_remote_code"] is True


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_thread_multimodal_attention_backend() -> None:
    kw = vllm_engine_kwargs(RolloutConfig(mm_encoder_attn_backend="TORCH_SDPA"))

    assert kw["mm_encoder_attn_backend"] == "TORCH_SDPA"


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_thread_decoder_attention_backend() -> None:
    kw = vllm_engine_kwargs(RolloutConfig(attention_backend="TRITON_ATTN"))

    assert kw["attention_config"] == {"backend": "TRITON_ATTN"}


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_omit_limit_mm_per_prompt_by_default() -> None:
    # Unset -> the kwarg is absent, so every existing run's engine construction is byte-identical.
    assert "limit_mm_per_prompt" not in vllm_engine_kwargs(RolloutConfig())


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_thread_limit_mm_per_prompt_as_a_copy() -> None:
    limits = {"image": 40, "video": 0}
    cfg = RolloutConfig(limit_mm_per_prompt=limits)

    kw = vllm_engine_kwargs(cfg)

    assert kw["limit_mm_per_prompt"] == {"image": 40, "video": 0}
    assert kw["limit_mm_per_prompt"] is not limits  # the engine never aliases the config mapping


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ({}, TypeError),  # empty mapping says nothing
        ([("image", 4)], TypeError),  # not a mapping
        ({"": 4}, TypeError),  # modality must be a non-empty string
        ({"image": True}, TypeError),  # bool is not a count
        ({"image": 4.0}, TypeError),  # float is not a count
        ({"image": -1}, ValueError),  # negative budget
    ],
)
def test_rollout_config_rejects_malformed_limit_mm_per_prompt(value, error) -> None:
    with pytest.raises(error):
        RolloutConfig(limit_mm_per_prompt=value)


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_omit_performance_knobs_by_default() -> None:
    kw = vllm_engine_kwargs(RolloutConfig())

    assert RolloutConfig().compilation_config == {}
    assert RolloutConfig().speculative_config == {}
    assert "compilation_config" not in vllm_engine_kwargs(RolloutConfig(compilation_config={}))
    for key in (
        "compilation_config",
        "speculative_config",
        "async_scheduling",
        "max_num_seqs",
        "kv_cache_memory_bytes",
    ):
        assert key not in kw


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_forward_a_materialized_copy_of_the_speculative_config() -> None:
    authored = OmegaConf.create(
        {"method": "dspark", "model": "/drafts/q3", "num_speculative_tokens": 7, "enable_adaptive_verification": True}
    )

    cfg = RolloutConfig(speculative_config=authored)
    kw = vllm_engine_kwargs(cfg)

    assert type(cfg.speculative_config) is dict
    assert kw["speculative_config"] == {
        "method": "dspark",
        "model": "/drafts/q3",
        "num_speculative_tokens": 7,
        "enable_adaptive_verification": True,
    }
    assert kw["speculative_config"] is not cfg.speculative_config


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_thread_performance_knobs_under_vllm_names() -> None:
    compilation = {"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4, 8]}
    cfg = RolloutConfig(
        enforce_eager=False,
        compilation_config=compilation,
        async_scheduling=False,
        max_num_seqs=64,
        kv_cache_memory_bytes=8 << 30,
    )

    kw = vllm_engine_kwargs(cfg)

    assert kw["compilation_config"] == compilation
    # vLLM builds its CompilationConfig from the mapping, so neither it nor its lists alias the config.
    assert kw["compilation_config"] is not cfg.compilation_config
    assert kw["compilation_config"]["cudagraph_capture_sizes"] is not cfg.compilation_config["cudagraph_capture_sizes"]
    assert kw["async_scheduling"] is False
    assert kw["max_num_seqs"] == 64 and kw["kv_cache_memory_bytes"] == 8 << 30


@pytest.mark.L0
@pytest.mark.CPU
def test_compilation_config_accepts_hydra_mappings_and_requires_graph_capture() -> None:
    authored = OmegaConf.create({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2]})

    cfg = RolloutConfig(enforce_eager=False, compilation_config=authored)

    assert cfg.compilation_config == {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2]}
    assert type(cfg.compilation_config) is dict and type(cfg.compilation_config["cudagraph_capture_sizes"]) is list
    with pytest.raises(ValueError, match="enforce_eager=True disables"):
        RolloutConfig(compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"})


@pytest.mark.L0
@pytest.mark.CPU
def test_compilation_config_takes_a_hydra_dict_override() -> None:
    """`++rollout.compilation_config={...}` is Hydra's struct-mode add-or-override: a force-added merge.

    The merge needs a dict node rather than None, and the struct flag Hydra sets on the composed
    config refuses new keys unless they are force-added, so the plain `key={...}` form fails.
    """
    from dataclasses import dataclass, field

    from omegaconf.errors import ConfigKeyError

    @dataclass
    class _Root:
        rollout: RolloutConfig = field(default_factory=RolloutConfig)

    cfg = OmegaConf.structured(_Root)
    OmegaConf.set_struct(cfg, True)
    OmegaConf.update(cfg, "rollout.enforce_eager", False, merge=True)
    compilation = {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2]}
    with pytest.raises(ConfigKeyError):
        OmegaConf.update(cfg, "rollout.compilation_config", compilation, merge=True)
    OmegaConf.update(cfg, "rollout.compilation_config", compilation, merge=True, force_add=True)

    rollout = OmegaConf.to_object(cfg).rollout

    assert rollout.compilation_config == {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2]}
    assert vllm_engine_kwargs(rollout)["compilation_config"] == rollout.compilation_config


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        pytest.param({"enforce_eager": False, "compilation_config": [("mode", 0)]}, TypeError, id="compilation-list"),
        pytest.param({"speculative_config": [("method", "ngram")]}, TypeError, id="speculative-list"),
        pytest.param({"speculative_config": {1: "ngram"}}, TypeError, id="speculative-int-key"),
        pytest.param({"async_scheduling": 1}, TypeError, id="async-scheduling-int"),
        pytest.param({"max_num_seqs": True}, TypeError, id="max-num-seqs-bool"),
        pytest.param({"max_num_seqs": 0}, ValueError, id="max-num-seqs-zero"),
        pytest.param({"kv_cache_memory_bytes": 1.5}, TypeError, id="kv-cache-float"),
        pytest.param({"kv_cache_memory_bytes": -1}, ValueError, id="kv-cache-negative"),
    ],
)
def test_rollout_config_rejects_malformed_performance_knobs(overrides: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        RolloutConfig(**overrides)


@pytest.mark.L0
@pytest.mark.CPU
def test_vllm_runtime_forces_the_supported_inprocess_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.delenv("VLLM_ALLOW_INSECURE_SERIALIZATION", raising=False)

    _configure_vllm_runtime()

    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert "VLLM_ALLOW_INSECURE_SERIALIZATION" not in os.environ


@pytest.mark.L0
@pytest.mark.CPU
def test_sampling_params_exclude_framework_owned_keys():
    sp = sampling_params(RolloutConfig(temperature=0.7, top_p=0.9, max_tokens=32))
    assert sp == {"temperature": 0.7, "top_p": 0.9, "top_k": -1, "repetition_penalty": 1.0, "max_tokens": 32}
    assert "n" not in sp and "logprobs" not in sp  # framework-owned; VLLMRollout rejects them


@pytest.mark.L0
@pytest.mark.CPU
def test_sampling_params_always_pins_top_k_and_repetition_penalty():
    """Both knobs must be EMITTED even at their neutral values, and must not disagree across flavors.

    Omitting them is not equivalent to passing the neutral value: `generate` merges kwargs onto the
    model object's generation_config, so an absent key takes whatever that object carries — which
    varies with the load path. Pinning them makes the rollout distribution a property of the config.
    """
    default = sampling_params(RolloutConfig())
    assert default["top_k"] == -1  # -1 is vLLM's "disabled"
    assert default["repetition_penalty"] == 1.0

    # A configured top_k passes through; any non-positive value normalizes to vLLM's -1 so the field
    # reads identically on both backends.
    assert sampling_params(RolloutConfig(top_k=20))["top_k"] == 20
    assert sampling_params(RolloutConfig(top_k=0))["top_k"] == -1
    assert sampling_params(RolloutConfig(repetition_penalty=1.05))["repetition_penalty"] == 1.05


@pytest.mark.L0
@pytest.mark.CPU
def test_hf_sampling_matches_vllm_sampling_for_the_same_config():
    """The HF and vLLM rollout flavors must sample from the SAME distribution for one RolloutConfig.

    They spell "no top-k" differently (HF wants None, vLLM wants -1), which is exactly the kind of
    difference that hides a real divergence, so the mapping is pinned on both sides.
    """
    rc = RolloutConfig(temperature=0.9, top_p=1.0, max_tokens=384)
    hf, vl = hf_sampling_params(rc), sampling_params(rc)
    assert hf["temperature"] == vl["temperature"] and hf["top_p"] == vl["top_p"]
    assert hf["max_new_tokens"] == vl["max_tokens"]
    assert hf["repetition_penalty"] == vl["repetition_penalty"] == 1.0
    assert hf["top_k"] is None and vl["top_k"] == -1  # same meaning, each backend's spelling

    rc = RolloutConfig(top_k=20, repetition_penalty=1.05)
    hf, vl = hf_sampling_params(rc), sampling_params(rc)
    assert hf["top_k"] == vl["top_k"] == 20
    assert hf["repetition_penalty"] == vl["repetition_penalty"] == 1.05


@pytest.mark.L0
@pytest.mark.CPU
def test_stop_controls_are_emitted_only_when_set_and_refused_by_hf() -> None:
    # The vLLM sampling dict feeds the persisted rollout identity; omit unset stop options.
    assert "stop" not in sampling_params(RolloutConfig())
    config = OmegaConf.to_object(
        OmegaConf.structured(RolloutConfig(stop=["</answer>"], include_stop_str_in_output=True))
    )
    assert isinstance(config, RolloutConfig)
    params = sampling_params(config)
    assert params["stop"] == ["</answer>"] and params["include_stop_str_in_output"] is True
    # HF `generate` would need a tokenizer-bound stopping criterion this mapping does not own.
    with pytest.raises(ValueError, match="vLLM rollout only"):
        hf_sampling_params(config)


@pytest.mark.L0
@pytest.mark.CPU
def test_dp_coords_reports_the_full_policy_dp_extent():
    """`_dp_coords` must span dp_replicate x dp_shard, not just the shard extent.

    Under HSDP both axes carry data parallelism. Reporting only `dp_shard` would give ranks in
    DIFFERENT replicas the same `dp_rank`, so the ingress predicate (`select_chunk`) would hand them
    the SAME groups and the cross-replica all-reduce would double-count them — silent, wrong gradients.
    """
    from types import SimpleNamespace

    from cosmos_framework.posttrain.config.build import _dp_coords

    def _mesh(*axes):
        """A stub with the REAL `DeviceMesh` contract: per-axis `get_local_rank(dim)`/`size(dim)`.

        The earlier stub exposed a NO-ARG `get_local_rank()`, which torch only permits on a 1-D
        mesh. That made a 2-D HSDP mesh look callable here while the real one raised
        "Optional kwarg `mesh_dim` needs to be specified when device_mesh.ndim > 1" — so this test
        passed against code that died on 4 GPUs. Axes are `(local_rank, size)` pairs, outermost
        first, matching the ('dp_replicate', 'dp_shard') order the real mesh reports.
        """
        import math

        return SimpleNamespace(
            ndim=len(axes),
            get_local_rank=lambda dim: axes[dim][0],
            size=lambda dim=None: axes[dim][1] if dim is not None else math.prod(a[1] for a in axes),
        )

    assert _dp_coords(None) == (0, 1)  # no mesh -> wrapper is a no-op
    assert _dp_coords(SimpleNamespace(dp_enabled=False)) == (0, 1)
    # Pure FSDP: the full DP mesh and shard mesh have the same four-rank extent.
    pure = SimpleNamespace(
        dp_enabled=True,
        dp_replicate=1,
        dp_shard_enabled=True,
        dp_shard_mesh=_mesh((2, 4)),
        dp_mesh=_mesh((0, 1), (2, 4)),
    )
    assert _dp_coords(pure) == (2, 4)
    # HSDP: policy has one execution replica, so both model-DP dimensions partition its one batch.
    hsdp = SimpleNamespace(
        dp_enabled=True,
        dp_replicate=2,
        dp_shard_enabled=True,
        dp_shard_mesh=_mesh((1, 2)),
        dp_mesh=_mesh((1, 2), (1, 2)),
    )
    assert _dp_coords(hsdp) == (3, 4)

    # Replicate-only still has a real four-rank DP extent.
    rep_only = SimpleNamespace(
        dp_enabled=True, dp_replicate=4, dp_shard_enabled=False, dp_shard_mesh=None, dp_mesh=_mesh((2, 4))
    )
    assert _dp_coords(rep_only) == (2, 4)


@pytest.mark.L0
@pytest.mark.CPU
def test_build_objective_ignores_pdims_for_both_flavors():
    """With `dp_group_sharded` deleted, a NON-TRIVIAL pdims must NOT change what `build_objective`
    returns — for BOTH flavors. Partitioning the dp axis is the ingress predicate's job now
    (`workers/dispatch.py::select_chunk`, applied by the WorkerGroup `train` edge); wrapping the
    objective on `pdims` here too would divide the same axis twice, training on `1/dp_world**2` of
    the batch while every metric reported the full count — the exact silent bug its deletion closes.
    """
    from types import SimpleNamespace

    import torch
    import torch.nn as nn

    from cosmos_framework.posttrain.algorithm.annotators.advantage import group_relative
    from cosmos_framework.posttrain.config.build import build_objective
    from cosmos_framework.posttrain.config.rl import GRPOConfig
    from cosmos_framework.posttrain.schema import ObsBundle, Status, Trajectory, Transition

    class _TinyLM(nn.Module):
        def __init__(self, vocab: int = 16, d: int = 8):
            super().__init__()
            self.emb, self.head = nn.Embedding(vocab, d), nn.Linear(d, vocab)

        def forward(self, ids):
            return SimpleNamespace(logits=self.head(self.emb(ids)))

    mesh = SimpleNamespace(ndim=1, get_local_rank=lambda dim: 0, size=lambda dim=None: 2)
    # dp_shard_enabled=True: a genuinely non-trivial mesh, so a wrap (if build_objective still did
    # one) would be observable — the negative result below is a real assertion, not a vacuous one.
    pdims = SimpleNamespace(dp_enabled=True, dp_replicate=1, dp_shard_enabled=True, dp_shard_mesh=mesh, dp_mesh=mesh)

    def _batch():
        trajs = [
            Trajectory(
                transitions=[
                    Transition(
                        obs=ObsBundle(),
                        action=torch.tensor([3 + k]),
                        policy_info={"prompt_ids": torch.tensor([1, 2])},
                        reward={"final": float(k)},
                        done=True,
                    )
                ],
                id=f"a{k}",
                group_id="a",
                status=Status.COMPLETED,
            )
            for k in range(4)
        ]
        group_relative(group_size=4)(trajs)  # the reward stage's job, done here
        return trajs

    # Asserted on the count the objective actually scored, for BOTH a pdims-carrying call and a
    # pdims=None one — the two must now agree (both see all 4 samples).
    for flavor in ("legacy_pg", "clipped"):
        rl = GRPOConfig(group_size=4)
        rl.grpo_surrogate = flavor
        torch.manual_seed(0)
        with_mesh = build_objective(rl, "gpt2", pdims=pdims)
        _, m_with_mesh = with_mesh.fn(_TinyLM(), _batch())
        torch.manual_seed(0)
        without_mesh = build_objective(rl, "gpt2", pdims=None)
        _, m_without_mesh = without_mesh.fn(_TinyLM(), _batch())

        assert m_without_mesh["grpo_n"] == 4, f"{flavor}: pdims=None objective must see the whole batch"
        assert m_with_mesh["grpo_n"] == 4, (
            f"{flavor}: build_objective must not shard on pdims any more — scored "
            f"{m_with_mesh['grpo_n']}/4 samples; dp partitioning is the ingress's job now (select_chunk)"
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_ppo_engine_kwargs_use_processed_logprobs_and_expand_topk_cap() -> None:
    kw = ppo_vllm_engine_kwargs(
        RolloutConfig(tensor_parallel_size=4, attention_backend="TRITON_ATTN"), behavior_top_k=128
    )
    assert kw["max_logprobs"] == 128
    assert kw["logprobs_mode"] == "processed_logprobs"
    assert kw["tensor_parallel_size"] == 4
    assert kw["attention_config"] == {"backend": "TRITON_ATTN"}
    with pytest.raises(ValueError, match="behavior_top_k"):
        ppo_vllm_engine_kwargs(RolloutConfig(), behavior_top_k=0)


@pytest.mark.L0
@pytest.mark.CPU
def test_ppo_engine_kwargs_refuse_custom_all_reduce() -> None:
    with pytest.raises(ValueError, match="custom_all_reduce"):
        ppo_vllm_engine_kwargs(RolloutConfig(tensor_parallel_size=4, custom_all_reduce=True), behavior_top_k=128)


@pytest.mark.L0
@pytest.mark.CPU
def test_limit_mm_per_prompt_key_policy_refuses_mistyped_and_unknown_modalities():
    """vLLM converts an unknown or mistyped key into a generic dummy option and the
    model's `allowed_mm_limits` iterates only its supported modalities, so `{'images': 40}` or `{' image': 40}`
    would be silently ignored. FAIL-ON-OLD: the first revision accepted both."""
    from cosmos_framework.posttrain.config.rl import VLLM_MODALITIES, RolloutConfig

    assert VLLM_MODALITIES == frozenset({"image", "video", "audio"})
    ok = RolloutConfig(limit_mm_per_prompt={"image": 40, "video": 0})
    assert ok.limit_mm_per_prompt == {"image": 40, "video": 0}
    from_hydra = RolloutConfig(limit_mm_per_prompt=OmegaConf.create({"image": 40}))
    assert from_hydra.limit_mm_per_prompt == {"image": 40}
    assert isinstance(from_hydra.limit_mm_per_prompt, dict)
    for bad in ({"images": 40}, {" image": 40}, {"image ": 40}, {"Image": 40}, {"image-1": 40}, {"pixels": 1}):
        with pytest.raises(ValueError, match="limit_mm_per_prompt key"):
            RolloutConfig(limit_mm_per_prompt=bad)


@pytest.mark.L0
@pytest.mark.CPU
def test_limit_mm_per_prompt_is_checked_against_the_built_engines_supported_modalities():
    """The model-specific supported set is checked at rollout construction without importing vLLM."""
    from types import SimpleNamespace

    from cosmos_framework.posttrain.roles.rollout.vllm import VLLMRollout, validate_limit_mm_against_engine

    class _Registry:
        def __init__(self, supported: dict, has_processor: bool = True) -> None:
            self.supported, self.has_processor = supported, has_processor

        def create_processor(self, model_config):
            if not self.has_processor:
                raise ValueError("not a multimodal model")
            return SimpleNamespace(info=SimpleNamespace(get_supported_mm_limits=lambda: self.supported))

    model = SimpleNamespace(llm_engine=SimpleNamespace(model_config=SimpleNamespace(model="qwen3-vl")))
    reg = _Registry({"image": None, "video": None})
    assert validate_limit_mm_against_engine(model, {"image": 40}, owner="t", registry=reg) == {"image", "video"}
    assert validate_limit_mm_against_engine(model, {"image": 0, "video": 0}, owner="t", registry=reg) == {
        "image",
        "video",
    }
    with pytest.raises(ValueError, match=r"\['audio'\] are not modalities"):
        validate_limit_mm_against_engine(model, {"image": 40, "audio": 1}, owner="t", registry=reg)
    with pytest.raises(ValueError, match="no registered multimodal processor"):
        validate_limit_mm_against_engine(model, {"image": 40}, owner="t", registry=_Registry({}, has_processor=False))
    with pytest.raises(ValueError, match="supports no multimodal inputs"):
        validate_limit_mm_against_engine(model, {"image": 40}, owner="t", registry=_Registry({}))
    with pytest.raises(ValueError, match="no llm_engine.model_config"):
        validate_limit_mm_against_engine(object(), {"image": 40}, owner="t", registry=reg)
    fake_packer = SimpleNamespace(adds_special_tokens=lambda: False)
    with pytest.raises(ValueError, match="no llm_engine.model_config"):
        VLLMRollout(
            object(),
            packer=fake_packer,
            engine_config={"model": "m", "limit_mm_per_prompt": {"image": 40}},
        )  # type: ignore[arg-type]
    VLLMRollout(object(), packer=fake_packer, engine_config={"model": "m"})  # type: ignore[arg-type]  # no key -> no check


@pytest.mark.L0
@pytest.mark.CPU
def test_engine_kwargs_thread_an_fp8_kv_cache_only_when_requested() -> None:
    assert "kv_cache_dtype" not in vllm_engine_kwargs(RolloutConfig())
    for dtype in ("fp8", "fp8_e4m3"):
        assert vllm_engine_kwargs(RolloutConfig(kv_cache_dtype=dtype))["kv_cache_dtype"] == dtype


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"kv_cache_dtype": "fp8_e5m2"}, ValueError, "rollout.kv_cache_dtype must be one of"),
        ({"kv_cache_dtype": "bfloat16"}, ValueError, "rollout.kv_cache_dtype must be one of"),
        ({"enable_prefix_caching": 1}, TypeError, "rollout.enable_prefix_caching must be a bool"),
    ],
)
def test_rollout_config_rejects_malformed_cache_knobs(
    overrides: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        RolloutConfig(**overrides)


@pytest.mark.L0
@pytest.mark.CPU
def test_inprocess_engines_refuse_prefix_caching(monkeypatch: pytest.MonkeyPatch) -> None:
    # The in-process engine keeps its cache across a weight sync; only the served publication resets it.
    cfg = RolloutConfig(enable_prefix_caching=True)
    assert vllm_engine_kwargs(cfg)["enable_prefix_caching"] is False
    with pytest.raises(ValueError, match="requires the served GRPO rollout"):
        _build_with_fake_vllm(monkeypatch, cfg)
    with pytest.raises(ValueError, match="requires the served GRPO rollout"):
        ppo_vllm_engine_kwargs(cfg, behavior_top_k=8)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_single_turn_service_threads_the_cache_knobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix_caching: bool
) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    recipe = RolloutConfig(name_or_path=str(tmp_path), kv_cache_dtype="fp8", enable_prefix_caching=prefix_caching)
    with agent_run_dir() as root:
        arguments = list(
            SingleTurnService.resolve(
                recipe, replicas=1, offload_cycle=False, out_dir=str(root)
            ).runtime.engine_arguments
        )
    assert arguments[arguments.index("--kv-cache-dtype") + 1] == "fp8"
    chosen = "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching"
    other = "--no-enable-prefix-caching" if prefix_caching else "--enable-prefix-caching"
    assert chosen in arguments and other not in arguments


@pytest.mark.L0
@pytest.mark.CPU
def test_single_turn_service_keeps_the_default_engine_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    with agent_run_dir() as root:
        arguments = SingleTurnService.resolve(
            RolloutConfig(name_or_path=str(tmp_path)), replicas=1, offload_cycle=False, out_dir=str(root)
        ).runtime.engine_arguments
    assert "--no-enable-prefix-caching" in arguments and "--kv-cache-dtype" not in arguments


@pytest.mark.L0
@pytest.mark.CPU
def test_single_turn_service_serves_fp8_weights_only_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.posttrain.config.grpo_serving import SingleTurnService
    from cosmos_framework.posttrain.roles.rollout.vllm_quantization import engine_arguments
    from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir

    monkeypatch.setenv("POSTTRAIN_CONTAINER_IMAGE", "registry.example/posttrain/core@sha256:" + "a" * 64)
    served = {}
    with agent_run_dir() as root:
        for quantization in ("none", "mxfp8"):
            recipe = RolloutConfig(name_or_path=str(tmp_path), quantization=quantization)
            service = SingleTurnService.resolve(recipe, replicas=1, offload_cycle=False, out_dir=str(root))
            served[quantization] = list(service.runtime.engine_arguments)
    assert "--quantization" not in served["none"]
    fp8 = engine_arguments("mxfp8")
    start = served["mxfp8"].index("--quantization")
    assert served["mxfp8"][start : start + len(fp8)] == fp8


@pytest.mark.L0
@pytest.mark.CPU
def test_inprocess_engines_refuse_fp8_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = RolloutConfig(quantization="fp8_per_channel")
    assert "quantization" not in vllm_engine_kwargs(cfg)
    with pytest.raises(ValueError, match="rollout.quantization requires the served GRPO rollout"):
        _build_with_fake_vllm(monkeypatch, cfg)
    with pytest.raises(ValueError, match="rollout.quantization requires the served GRPO rollout"):
        ppo_vllm_engine_kwargs(cfg, behavior_top_k=8)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("value", ["fp8", "FP8", "int8", "mxfp4", None])
def test_rollout_config_rejects_an_unknown_quantization(value: Any) -> None:
    with pytest.raises(ValueError, match="rollout.quantization must be one of"):
        RolloutConfig(quantization=value)
