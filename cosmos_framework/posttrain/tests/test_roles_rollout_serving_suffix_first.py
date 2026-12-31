# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Suffix-first speculation stays opt-in: preflight refusals, the engine variable, the vLLM hook's gating and
version pin, and exactness of verifying point-mass drafts. The GPU index is tested against a reference in
``test_roles_rollout_serving_suffix_first_gpu.py``."""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import random
import sys
import types
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.posttrain.config.rl import GRPORolloutConfig
from cosmos_framework.posttrain.roles.rollout.serving import identity, suffix_first, weight_extension
from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig
from cosmos_framework.posttrain.roles.rollout.serving.processes import set_suffix_first
from cosmos_framework.posttrain.roles.rollout.serving.suffix_first import hook

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_VALIDATED = {
    "method": "dspark",
    "model": "/draft",
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
    "rejection_sample_method": "block",
}
_REFUSALS = [
    pytest.param({"method": "eagle3"}, "requires rollout.speculative_config", id="not-dspark"),
    pytest.param({"draft_sample_method": "greedy"}, "requires rollout.speculative_config", id="greedy-draft"),
    pytest.param({"rejection_sample_method": "synthetic"}, "requires rollout.speculative_config", id="synthetic"),
    pytest.param({"enable_adaptive_verification": True}, "adaptive_verification", id="adaptive"),
    pytest.param(
        {"num_speculative_tokens_per_batch_size": {"1": 7}}, "fixed num_speculative_tokens", id="batch-size-k"
    ),
]
_HOOK_MODULE = "cosmos_framework.posttrain.roles.rollout.serving.suffix_first.hook"
_SPECULATOR_MODULE = "cosmos_framework.posttrain.roles.rollout.serving.suffix_first.speculator"


@pytest.mark.parametrize(
    "verification",
    [
        pytest.param({"rejection_sample_method": "block"}, id="block"),
        pytest.param({"rejection_sample_method": "standard"}, id="standard"),
        pytest.param({}, id="omitted"),
    ],
)
def test_rollout_config_accepts_the_validated_dspark_settings(verification: dict[str, str]) -> None:
    """Block or token-wise (standard, vLLM's default when omitted) verification checks the point-mass suffix draft."""
    assert not GRPORolloutConfig().suffix_first_speculation
    speculative = {key: value for key, value in _VALIDATED.items() if key != "rejection_sample_method"} | verification
    assert GRPORolloutConfig(speculative_config=speculative, suffix_first_speculation=True).suffix_first_speculation
    spec = {**speculative, "enable-adaptive-verification": True, "enable_adaptive_verification": "off"}
    assert GRPORolloutConfig(speculative_config=spec, suffix_first_speculation=True).suffix_first_speculation


@pytest.mark.parametrize(("change", "refusal"), _REFUSALS)
def test_rollout_config_refuses_unsupported_speculation(change: dict[str, Any], refusal: str) -> None:
    with pytest.raises(ValueError, match=refusal):
        GRPORolloutConfig(
            speculative_config={**_VALIDATED, **change}, suffix_first_speculation=True, enforce_eager=True
        )


def test_rollout_config_refuses_suffix_first_without_speculation_or_with_too_many_sequences() -> None:
    with pytest.raises(ValueError, match="requires rollout.speculative_config"):
        GRPORolloutConfig(suffix_first_speculation=True)
    with pytest.raises(ValueError, match="below 4096"):
        GRPORolloutConfig(speculative_config=_VALIDATED, suffix_first_speculation=True, max_num_seqs=4096)


def _speculators_draft(tmp_path: Path, name: str, algorithm: str) -> str:
    """A speculators-format draft checkpoint directory, whose method vLLM infers from its config."""
    draft = tmp_path / name
    draft.mkdir()
    (draft / "config.json").write_text(f'{{"speculators_model_type": "{algorithm}"}}')
    return str(draft)


def test_suffix_first_reads_the_method_vllm_infers_from_the_draft(tmp_path: Path) -> None:
    """With ``method`` omitted the preflights use the inferred method, as the engine does."""
    inferred = {key: value for key, value in _VALIDATED.items() if key != "method"}
    dspark = {**inferred, "model": _speculators_draft(tmp_path, "drafter_a", "dspark")}
    assert GRPORolloutConfig(speculative_config=dspark, suffix_first_speculation=True).suffix_first_speculation
    eagle = {**inferred, "model": _speculators_draft(tmp_path, "drafter_b", "eagle3")}
    with pytest.raises(ValueError, match="requires rollout.speculative_config"):
        GRPORolloutConfig(speculative_config=eagle, suffix_first_speculation=True)
    arguments = ("--speculative_config", json.dumps(dspark))
    assert _runtime(tmp_path, weight_updates=True, engine_arguments=arguments, suffix_first_speculation=True)
    with pytest.raises(ValueError, match="requires the engines' --speculative-config"):
        _runtime(
            tmp_path,
            weight_updates=True,
            engine_arguments=("--speculative-config", json.dumps(eagle)),
            suffix_first_speculation=True,
        )


def _runtime(tmp_path: Path, **fields: Any) -> RuntimeConfig:
    image, model = tmp_path / "image.sqsh", tmp_path / "model"
    image.write_bytes(b"image")
    model.mkdir(exist_ok=True)
    return RuntimeConfig(image=str(image), model_path=str(model), **fields)


def _speculative_argument(config: dict[str, Any]) -> tuple[str, str]:
    return ("--speculative-config", json.dumps(config))


def test_runtime_requires_the_worker_extension_and_the_validated_dspark_engine(tmp_path: Path) -> None:
    validated = _speculative_argument(_VALIDATED)
    assert _runtime(tmp_path, weight_updates=True, engine_arguments=validated, suffix_first_speculation=True)
    with pytest.raises(ValueError, match="requires runtime.weight_updates"):
        _runtime(tmp_path, engine_arguments=validated, suffix_first_speculation=True)
    with pytest.raises(ValueError, match="requires the engines' --speculative-config"):
        _runtime(tmp_path, weight_updates=True, suffix_first_speculation=True)
    with pytest.raises(ValueError, match="use runtime.suffix_first_speculation"):
        _runtime(tmp_path, engine_environment={suffix_first.ENVIRONMENT: "1"})


@pytest.mark.parametrize(("change", "refusal"), _REFUSALS)
def test_runtime_built_from_json_refuses_what_the_recipe_refuses(
    tmp_path: Path, change: dict[str, Any], refusal: str
) -> None:
    """A service file reaches ``RuntimeConfig`` without ``GRPORolloutConfig``: both run the same preflight."""
    refusal = refusal.replace("rollout.speculative_config", "the engines' --speculative-config")
    with pytest.raises(ValueError, match=refusal):
        _runtime(
            tmp_path,
            weight_updates=True,
            engine_arguments=_speculative_argument({**_VALIDATED, **change}),
            suffix_first_speculation=True,
        )


def test_runtime_refuses_adaptive_verification_with_probabilistic_dspark(tmp_path: Path) -> None:
    """The combination the service-file path used to accept: DSpark, probabilistic drafting, adaptive verification."""
    config = {**_VALIDATED, "enable_adaptive_verification": True}
    arguments = _speculative_argument(config)
    with pytest.raises(
        ValueError, match="runtime.suffix_first_speculation cannot run with enable_adaptive_verification"
    ):
        _runtime(tmp_path, weight_updates=True, engine_arguments=arguments, suffix_first_speculation=True)
    # The same engine without suffix-first drafting is the service's ordinary DSpark configuration.
    assert _runtime(tmp_path, weight_updates=True, engine_arguments=arguments)
    for override, error in (
        ({"enable-adaptive-verification": "yes"}, "enable_adaptive_verification"),
        ({"num-speculative-tokens-per-batch-size": [[1, 8, 3]]}, "fixed num_speculative_tokens"),
        ({"rejection-sample-method": "synthetic"}, "rejection_sample_method"),
    ):
        spec = {**_VALIDATED, **override}
        with pytest.raises(ValueError, match=error):
            GRPORolloutConfig(speculative_config=spec, suffix_first_speculation=True, enforce_eager=True)
        with pytest.raises(ValueError, match=error):
            _runtime(
                tmp_path,
                weight_updates=True,
                engine_arguments=_speculative_argument(spec),
                suffix_first_speculation=True,
            )
    with pytest.raises(ValueError, match="runtime.max_num_seqs below 4096"):
        _runtime(
            tmp_path,
            weight_updates=True,
            engine_arguments=_speculative_argument(_VALIDATED),
            max_num_seqs=4096,
            suffix_first_speculation=True,
        )


def test_only_the_runtime_setting_enables_the_engine_variable() -> None:
    inherited = {suffix_first.ENVIRONMENT: "1", "OTHER": "x"}
    assert set_suffix_first(dict(inherited), False) == {"OTHER": "x"}
    assert set_suffix_first(dict(inherited), True) == inherited
    assert set_suffix_first({}, True) == {suffix_first.ENVIRONMENT: "1"}


def _engine_hash_factors(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    variable: str = suffix_first.ENVIRONMENT,
    speculative: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """``_single_turn_engine_hash`` of one engine configuration with ``value`` in ``variable``, and the factors
    it hashed. vLLM's hash helpers are stand-ins that record their input; the configuration has the attributes
    the hash reads."""
    recorded: dict[str, Any] = {}

    def hash_factors(factors: dict[str, Any]) -> str:
        recorded.update(factors)
        return hashlib.sha256(json.dumps(factors, sort_keys=True, default=str).encode()).hexdigest()

    utils = types.ModuleType("vllm.config.utils")
    utils.get_hash_factors = lambda config, ignored: {}  # type: ignore[attr-defined]
    utils.hash_factors = hash_factors  # type: ignore[attr-defined]
    utils.normalize_value = lambda value: value  # type: ignore[attr-defined]
    for name in ("vllm", "vllm.config"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.config.utils", utils)
    if value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, value)
    model = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(to_json_string=lambda use_diff: '{"model_type": "qwen3_vl_moe"}'),
        multimodal_config=None,
        try_get_generation_config=lambda: {"temperature": 1.0},
        override_generation_config={},
        generation_config="auto",
        quantization=None,
        enforce_eager=False,
        disable_cascade_attn=False,
        use_fp64_gumbel=False,
    )
    config = types.SimpleNamespace(
        model_config=model,
        speculative_config=None
        if speculative is None
        else types.SimpleNamespace(compute_hash=lambda: "dspark-k7", **speculative),
        parallel_config=types.SimpleNamespace(compute_hash=lambda: "tp4", disable_custom_all_reduce=False),
        cache_config=types.SimpleNamespace(
            compute_hash=lambda: "bf16-kv",
            kv_cache_memory_bytes=None,
            gpu_memory_utilization=0.85,
            enable_prefix_caching=False,
        ),
        scheduler_config=object(),
        mamba_config=object(),
    )
    digest = identity._single_turn_engine_hash(config)
    return digest, dict(recorded)


def test_engine_identity_binds_suffix_first_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flag changes proposed tokens outside vLLM's config hash: enabling it changes the single-turn engine
    hash, and an engine without it hashes exactly the factors it hashed before the option existed."""
    off, off_factors = _engine_hash_factors(monkeypatch, None, speculative={})
    assert _engine_hash_factors(monkeypatch, "0", speculative={}) == (off, off_factors)
    on, on_factors = _engine_hash_factors(monkeypatch, "1", speculative={})
    assert "suffix_first" not in off_factors
    assert on_factors == {**off_factors, "suffix_first": suffix_first.RULE}
    assert on != off


def test_engine_identity_binds_the_rank_exchange_only_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The exchange replaces what ranks other than 0 sampled: an engine running it hashes its mode, and an engine
    with it off hashes exactly the factors it hashed before the exchange existed."""
    from cosmos_framework.posttrain.roles.rollout.serving import tp_ranks

    unset, unset_factors = _engine_hash_factors(monkeypatch, None, tp_ranks.ENVIRONMENT, speculative={})
    assert _engine_hash_factors(monkeypatch, "off", tp_ranks.ENVIRONMENT, speculative={}) == (unset, unset_factors)
    on, on_factors = _engine_hash_factors(monkeypatch, "on", tp_ranks.ENVIRONMENT, speculative={})
    assert on_factors == {**unset_factors, "tp_rank_exchange": "on"} and on != unset


def test_engine_identity_binds_the_speculative_sampling_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """vLLM 0.30.0's speculative hash covers the draft's graph only: the verification method and the posttrain draft's
    truncation change the identity, and an engine without a draft hashes no speculative factor."""
    from cosmos_framework.posttrain.roles.rollout.serving.dspark_conv import DRAFT_TOP_K_ENVIRONMENT

    monkeypatch.delenv(DRAFT_TOP_K_ENVIRONMENT, raising=False)
    block, _ = _engine_hash_factors(monkeypatch, None, speculative={"rejection_sample_method": "block"})
    standard, factors = _engine_hash_factors(monkeypatch, None, speculative={"rejection_sample_method": "standard"})
    assert block != standard and factors["speculative_sampling"]["rejection_sample_method"] == "standard"
    monkeypatch.setenv(DRAFT_TOP_K_ENVIRONMENT, "32")
    assert _engine_hash_factors(monkeypatch, None, speculative={"rejection_sample_method": "standard"})[0] != standard
    assert "speculative_sampling" not in _engine_hash_factors(monkeypatch, None)[1]


def _reload_extension(monkeypatch: pytest.MonkeyPatch, value: str | None) -> list[str]:
    """Reload the worker extension module with ``value`` in the environment; returns the recorded installs."""
    calls: list[str] = []
    fake_hook = types.ModuleType(_HOOK_MODULE)
    fake_hook.install = lambda: calls.append("install")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _HOOK_MODULE, fake_hook)
    if value is None:
        monkeypatch.delenv(suffix_first.ENVIRONMENT, raising=False)
    else:
        monkeypatch.setenv(suffix_first.ENVIRONMENT, value)
    importlib.reload(weight_extension)
    return calls


def test_worker_extension_installs_the_hook_only_with_the_engine_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        assert _reload_extension(monkeypatch, None) == []
        assert _reload_extension(monkeypatch, "0") == []
        assert _reload_extension(monkeypatch, "1") == ["install"]
    finally:
        monkeypatch.undo()
        importlib.reload(weight_extension)


def test_hook_refuses_an_unqualified_vllm_before_importing_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hook.importlib.metadata, "version", lambda name: "0.31.0")
    monkeypatch.delitem(sys.modules, "vllm.v1.worker.gpu.model_runner", raising=False)
    with pytest.raises(RuntimeError, match="requires vllm==0.30.0, found 0.31.0"):
        hook.install()
    assert "vllm.v1.worker.gpu.model_runner" not in sys.modules


def test_hook_routes_dspark_engines_and_hands_over_the_request_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runner module and the speculator are stand-ins with the attributes the hook touches."""

    def original_init_speculator(vllm_config: Any, device: Any) -> str:
        return "original"

    class GPUModelRunner:
        def __init__(self, vllm_config: Any) -> None:
            self.vllm_config = vllm_config
            self.req_states = object()
            self.speculator = None

    attached: list[Any] = []

    class SuffixFirstDSparkSpeculator:
        def __init__(self, vllm_config: Any, device: Any) -> None:
            self.device = device

    runner_module = types.ModuleType("vllm.v1.worker.gpu.model_runner")
    runner_module.init_speculator = original_init_speculator  # type: ignore[attr-defined]
    runner_module.GPUModelRunner = GPUModelRunner  # type: ignore[attr-defined]
    gpu_package = types.ModuleType("vllm.v1.worker.gpu")
    gpu_package.model_runner = runner_module  # type: ignore[attr-defined]
    speculator_module = types.ModuleType(_SPECULATOR_MODULE)
    speculator_module.SuffixFirstDSparkSpeculator = SuffixFirstDSparkSpeculator  # type: ignore[attr-defined]
    speculator_module.attach = attached.append  # type: ignore[attr-defined]
    for name in ("vllm", "vllm.v1", "vllm.v1.worker"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu", gpu_package)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", runner_module)
    monkeypatch.setitem(sys.modules, _SPECULATOR_MODULE, speculator_module)
    monkeypatch.setattr(suffix_first, "speculator", speculator_module, raising=False)
    monkeypatch.setattr(hook.importlib.metadata, "version", lambda name: "0.30.0")

    hook.install()
    patched = runner_module.init_speculator  # type: ignore[attr-defined]
    hook.install()  # idempotent
    assert runner_module.init_speculator is patched  # type: ignore[attr-defined]

    def config(method: str) -> Any:
        return types.SimpleNamespace(speculative_config=types.SimpleNamespace(method=method))

    assert isinstance(patched(config("dspark"), "cuda:0"), SuffixFirstDSparkSpeculator)
    with pytest.raises(RuntimeError, match="requires speculative method dspark"):
        patched(config("eagle3"), "cuda:0")
    runner = GPUModelRunner(config("dspark"))
    assert attached == [runner]


# Exactness: verifying deterministic drafts against a point-mass draft distribution emits the target law.
_VOCAB = 4


def _markov_target(seed: int) -> Any:
    rng = random.Random(seed)
    table = {}
    for context in itertools.product(range(_VOCAB), repeat=2):
        weights = [rng.randint(0, 6) for _ in range(_VOCAB)]
        weights[rng.randrange(_VOCAB)] += 1
        table[context] = [Fraction(w, sum(weights)) for w in weights]
    return lambda sequence: table[tuple(sequence[-2:])]


def _suffix_like_drafts(sequence: list[int], k: int) -> list[int]:
    """Deterministic and context dependent; often wrong, like a stale suffix match."""
    drafts, extended = [], list(sequence)
    for t in range(k):
        token = (extended[-3] + extended[-1] + t) % _VOCAB
        drafts.append(token)
        extended.append(token)
    return drafts


def _speculative_law(p: Any, prefix: list[int], length: int, k: int) -> dict[tuple[int, ...], Fraction]:
    """Law of the next ``length`` tokens under token-wise verification with q = one-hot(draft)."""
    law: dict[tuple[int, ...], Fraction] = {}

    def emit(sequence: list[int], emitted: list[int], weight: Fraction) -> None:
        if len(emitted) >= length:
            key = tuple(emitted[:length])
            law[key] = law.get(key, Fraction(0)) + weight
            return
        current, out = list(sequence), list(emitted)
        for draft in _suffix_like_drafts(sequence, k):
            target = p(current)
            accept = target[draft]  # min(1, p(x) / q(x)) with q(x) = 1
            residual = [Fraction(0) if y == draft else target[y] for y in range(_VOCAB)]
            total = sum(residual)
            for y in range(_VOCAB):
                if residual[y]:
                    emit(current + [y], out + [y], weight * (1 - accept) * residual[y] / total)
            if accept == 0:
                return
            weight *= accept
            current, out = current + [draft], out + [draft]
            if len(out) >= length:
                emit(current, out, weight)
                return
        for y in range(_VOCAB):  # bonus token after k accepted drafts
            if p(current)[y]:
                emit(current + [y], out + [y], weight * p(current)[y])

    emit(list(prefix), [], Fraction(1))
    return {key: value for key, value in law.items() if value}


def _target_law(p: Any, prefix: list[int], length: int) -> dict[tuple[int, ...], Fraction]:
    law = {}
    for sequence in itertools.product(range(_VOCAB), repeat=length):
        weight, current = Fraction(1), list(prefix)
        for y in sequence:
            weight *= p(current)[y]
            current.append(y)
        if weight:
            law[sequence] = weight
    return law


@pytest.mark.parametrize("k", [1, 2, 3])
def test_point_mass_drafts_reproduce_the_target_distribution_exactly(k: int) -> None:
    for seed in range(8):
        p = _markov_target(seed)
        for prefix in ([0, 1, 2], [3, 3, 1], [2, 0, 0]):
            assert _speculative_law(p, prefix, 4, k) == _target_law(p, prefix, 4)
