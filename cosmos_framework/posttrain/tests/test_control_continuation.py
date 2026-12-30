# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Continuation identity: checkpointed by both causal-policy backends, compared over shared keys, preflighted early;
the SFT entry records source fingerprints, the GRPO family records source configurations."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.configs.core import instantiate
from cosmos_framework.posttrain.algorithm.sft import make_objective
from cosmos_framework.posttrain.control.continuation import (
    artifact_identity,
    grpo_continuation_identity,
    grpo_continuation_ignored,
    preflight_resume_identity,
    sft_continuation_identity,
)
from cosmos_framework.posttrain.roles.trainer.factory import backend_objective_identity, causal_trainer_type
from cosmos_framework.posttrain.roles.trainer.llm import CausalPolicyTrainer
from cosmos_framework.posttrain.roles.trainer.validation.state import ValidationState
from cosmos_framework.posttrain.tests.helpers.sft_objective import MemoryPacker, Policy, sample_batch
from cosmos_framework.posttrain.utils.identity import json_identity_drift

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_CONTINUATION = {
    "version": 2,
    "model_build": {"backend": "hf", "auto_class": "AutoModelForCausalLM", "revision": None},
    "parallelism": [1, 1],
    "seed": 42,
    "deterministic": False,
}


def _trainer(
    backend: str, packer: MemoryPacker, continuation: dict[str, Any] | None, **kwargs: Any
) -> CausalPolicyTrainer:
    policy = Policy()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.03)
    return causal_trainer_type(backend)(
        policy, make_objective(packer), optimizer, grad_accum=1, continuation_identity=continuation, **kwargs
    )


def _saved(
    tmp_path: Path, backend: str, packer: MemoryPacker, continuation: dict[str, Any] | None
) -> tuple[CausalPolicyTrainer, str]:
    trainer = _trainer(backend, packer, continuation)
    assert trainer.train(sample_batch(packer))["optim/update_outcome"] == "applied"
    checkpoint = tmp_path / backend / "checkpoints" / "iter_000001"
    trainer.save(str(checkpoint))
    return trainer, str(checkpoint)


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_continuation_identity_is_checkpointed_and_compared_over_shared_keys(tmp_path: Path, backend: str) -> None:
    packer = MemoryPacker()
    trainer, checkpoint = _saved(tmp_path, backend, packer, _CONTINUATION)
    assert trainer.continuation_identity == _CONTINUATION
    same = _trainer(backend, packer, copy.deepcopy(_CONTINUATION))
    assert same.load(checkpoint) == 1
    # A fact recorded only on one side is not a mismatch, at the top level or inside a nested object: identities
    # grow and shrink across code versions (a new dataclass field in the model config must not refuse old checkpoints).
    grown = _trainer(backend, packer, {**_CONTINUATION, "cudnn": {"deterministic": True}})
    assert grown.load(checkpoint) == 1
    nested_grown = _trainer(backend, packer, {**_CONTINUATION, "model_build": {**_CONTINUATION["model_build"], "x": 1}})
    assert nested_grown.load(checkpoint) == 1
    nested_shrunk = _trainer(backend, packer, {**_CONTINUATION, "model_build": {"backend": "hf"}})
    assert nested_shrunk.load(checkpoint) == 1
    shrunk = _trainer(backend, packer, {"version": 2, "seed": 42})
    assert shrunk.load(checkpoint) == 1
    # A shared fact that changed is refused by name, before any state is mutated.
    changed = _trainer(backend, packer, {**_CONTINUATION, "seed": 7, "parallelism": [1, 2]})
    before = copy.deepcopy(changed._net().state_dict())
    with pytest.raises(RuntimeError, match=r"continuation identity differs from this run in \['parallelism', 'seed'\]"):
        changed.load(checkpoint)
    torch.testing.assert_close(changed._net().state_dict(), before)
    nested_changed = _trainer(backend, packer, {**_CONTINUATION, "model_build": {"backend": "i4", "extra": True}})
    with pytest.raises(RuntimeError, match=r"continuation identity differs from this run in \['model_build.backend'\]"):
        nested_changed.load(checkpoint)


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_checkpoints_without_continuation_identity_still_continue(tmp_path: Path, backend: str) -> None:
    packer = MemoryPacker()
    _, legacy = _saved(tmp_path, backend, packer, None)
    with_facts = _trainer(backend, packer, _CONTINUATION)
    assert with_facts.load(legacy) == 1
    without_facts = _trainer(backend, packer, None)
    assert without_facts.load(legacy) == 1

    # Before this mode existed, missing the entire identity and missing only this fact both meant off.
    selective = {**_CONTINUATION, "selective_determinism": True}
    _, enabled = _saved(tmp_path / "selective", backend, packer, selective)
    assert _trainer(backend, packer, selective).load(enabled) == 1
    _, default = _saved(tmp_path / "default", backend, packer, _CONTINUATION)
    for checkpoint, target in ((legacy, selective), (default, selective), (enabled, _CONTINUATION)):
        with pytest.raises(RuntimeError, match="selective_determinism"):
            preflight_resume_identity(checkpoint, objective_identity=None, continuation_identity=target)
        reader = _trainer(backend, packer, target)
        before = copy.deepcopy(reader._net().state_dict())
        with pytest.raises(RuntimeError, match="selective_determinism"):
            reader.load(checkpoint)
        torch.testing.assert_close(reader._net().state_dict(), before, rtol=0, atol=0)
        assert reader.iteration() == 0


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_preflight_reports_the_same_refusals_before_model_allocation(tmp_path: Path, backend: str) -> None:
    packer = MemoryPacker()
    trainer, checkpoint = _saved(tmp_path, backend, packer, _CONTINUATION)
    objective_identity = {**make_objective(packer).identity, **backend_objective_identity(backend)}
    assert objective_identity == trainer.objective_identity
    preflight_resume_identity(checkpoint, objective_identity=objective_identity, continuation_identity=_CONTINUATION)
    preflight_resume_identity(
        checkpoint, objective_identity=objective_identity, continuation_identity={"seed": 42, "new": 1}
    )
    other_backend = "framework" if backend == "posttrain" else "posttrain"
    with pytest.raises(
        RuntimeError, match=r"objective exact-resume identity differs from this run in \['trainer_backend'\]"
    ):
        preflight_resume_identity(
            checkpoint,
            objective_identity={**make_objective(packer).identity, **backend_objective_identity(other_backend)},
            continuation_identity=_CONTINUATION,
        )
    with pytest.raises(RuntimeError, match=r"continuation identity differs from this run in \['model_build.backend'\]"):
        preflight_resume_identity(
            checkpoint,
            objective_identity=objective_identity,
            continuation_identity={**_CONTINUATION, "model_build": {"backend": "i4", "new_field": 1}},
        )
    # Sources the preflight cannot read are left to the trainer's authoritative restore.
    preflight_resume_identity(
        "s3://bucket/run/checkpoints/iter_000001", objective_identity={"x": 1}, continuation_identity={}
    )
    preflight_resume_identity(str(tmp_path / "missing"), objective_identity={"x": 1}, continuation_identity={})


def _sft_identity(config: Any, rl: Any) -> dict[str, Any]:
    return sft_continuation_identity(config, rl, training_source="src-a", validation_source="src-b", world_size=4)


def test_sft_continuation_identity_names_the_resolved_run_facts_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config

    monkeypatch.setenv("SFT_MODEL_PATH", "/snapshots/qwen3p8-27b")
    config = make_config()
    rl = instantiate(config.rl)
    identity = _sft_identity(config, rl)
    assert identity["model_backend"] == "hf"
    assert identity["model_build"] == {
        "backend": "hf",
        "auto_class": config.model_hf.auto_class,
        "revision": config.model_hf.revision,
        "trust_remote_code": config.model_hf.trust_remote_code,
    }  # no "artifact": the snapshot path does not exist here; a local artifact's config.json would be pinned
    assert identity["training_source"] == "src-a" and identity["validation_source"] == "src-b"
    assert identity["parallelism"] == [1, 4]
    assert identity["seed"] == rl.seed and identity["deterministic"] == rl.deterministic
    # Deliberately absent: the optimizer, schedule and horizon (users change them on resume); the validation plan
    # (its own exact journal in trainer.pt); cuDNN flags (a function of `deterministic`); paths and credentials.
    assert not {"optimizer", "schedule", "max_steps", "validation", "cudnn", "model_source"} & set(identity)
    assert json_identity_drift(identity, {**identity, "extra": True}, context="test") == []


def test_sft_continuation_identity_ignores_memory_kernel_transport_and_unresolved_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The changes a user legitimately makes when relaunching a run must not refuse the resume: fixing an OOM with
    gradient checkpointing, another attention kernel, a dataset moved to another path or credential, a validation
    batch size, or writing the same parallel layout as `dp_shard=-1` instead of its resolved size."""
    from cosmos_framework.posttrain.configs.sft_qwen3p8_27b_multimodal import make_config

    monkeypatch.setenv("SFT_MODEL_PATH", "/snapshots/qwen3p8-27b")
    config = make_config()
    rl = instantiate(config.rl)
    baseline = _sft_identity(config, rl)

    config.model_hf.grad_ckpt = not config.model_hf.grad_ckpt
    config.model_hf.attn_impl = "sdpa"
    config.model_hf.parallelism.dp_shard = 4 if config.model_hf.parallelism.dp_shard == -1 else -1
    rl.validation.data.path = "/elsewhere/validation.jsonl"
    rl.validation.data.credentials = "/elsewhere/credentials.json"
    rl.validation.batch_size = rl.validation.batch_size + 1
    rl.max_steps = rl.max_steps * 2
    assert _sft_identity(config, rl) == baseline

    # What does change the trained function is still a different identity, by a nested path.
    config.model_hf.auto_class = "AutoModelForVision2Seq"
    assert [item["path"] for item in json_identity_drift(baseline, _sft_identity(config, rl), context="test")] == [
        "model_build.auto_class"
    ]


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_preflight_compares_the_validation_journal_before_model_allocation(tmp_path: Path, backend: str) -> None:
    """The validation plan has its own exact journal in trainer.pt; the preflight repeats that comparison early
    (so a changed `rl.max_steps` with validation enabled is refused in seconds) and skips it for a checkpoint
    without a journal, which the trainer's own rule governs."""
    packer = MemoryPacker()
    plan = {
        "enabled": True,
        "source_fingerprint": "val-src",
        "batch_size": 2,
        "max_samples": None,
        "seed": 1,
        "schedule": {"before_training": False, "every_steps": 2, "train_total_steps": 6},
    }
    # The SFT entry binds its plan through a plain `ValidationState` (exact comparison); the GRPO normalizer
    # expects rollout/reward fields.
    trainer = _trainer(backend, packer, _CONTINUATION, validation_state=ValidationState())
    trainer.configure_validation(plan)
    assert trainer.train(sample_batch(packer))["optim/update_outcome"] == "applied"
    checkpoint = tmp_path / backend / "checkpoints" / "iter_000001"
    trainer.save(str(checkpoint))
    objective_identity = {**make_objective(packer).identity, **backend_objective_identity(backend)}

    preflight_resume_identity(
        str(checkpoint),
        objective_identity=objective_identity,
        continuation_identity=_CONTINUATION,
        validation_identity=copy.deepcopy(plan),
    )
    longer = {**plan, "schedule": {**plan["schedule"], "train_total_steps": 12}}
    with pytest.raises(RuntimeError, match=r"validation identity differs from this run in \['schedule'\]"):
        preflight_resume_identity(
            str(checkpoint),
            objective_identity=objective_identity,
            continuation_identity=_CONTINUATION,
            validation_identity=longer,
        )
    # No journal in the checkpoint (validation never configured): left to the trainer.
    _, without_journal = _saved(tmp_path / "nojournal", backend, packer, _CONTINUATION)
    preflight_resume_identity(
        without_journal,
        objective_identity=objective_identity,
        continuation_identity=_CONTINUATION,
        validation_identity=copy.deepcopy(plan),
    )


def test_backend_objective_identity_matches_the_framework_trainer() -> None:
    assert backend_objective_identity("posttrain") == {}
    assert backend_objective_identity("framework") == {"trainer_backend": "framework-v1"}
    with pytest.raises(ValueError, match="unsupported trainer backend"):
        backend_objective_identity("other")


def test_grpo_continuation_identity_describes_sources_by_configuration() -> None:
    from cosmos_framework.posttrain.configs.grpo_qwen3b_gsm8k import build_config

    config = build_config()
    rl = instantiate(config.rl)
    identity = grpo_continuation_identity(config, rl, world_size=2)
    assert identity["model_backend"] == "hf" and identity["model_build"]["backend"] == "hf"
    assert identity["parallelism"] == [1, 2] and identity["seed"] == rl.seed
    # The prompt source lives on the data role: described by its configuration, never by where the run is in it.
    assert identity["training_source"]["name"] == "openai/gsm8k" and identity["training_source"]["split"] == "train"
    assert identity["training_source"]["items_fn"].endswith("gsm8k_items")
    assert not any(key.startswith("cursor") for key in identity["training_source"])
    assert "credentials" not in identity["training_source"] and identity["validation_source"] is None
    # The validation plan (sampling, reward, schedule) is the trainer's own journal, not duplicated here.
    assert not {"optimizer", "schedule", "max_steps", "validation", "model_source", "cudnn"} & set(identity)
    # A changed prompt projection or dataset is a continuation drift; a progressed cursor is not a fact at all.
    other = grpo_continuation_identity(config, instantiate(config.rl), world_size=2)
    other["training_source"]["split"] = "test"
    assert [item["path"] for item in json_identity_drift(identity, other, context="test")] == ["training_source.split"]


def test_grpo_continuation_identity_describes_a_local_prompt_file_by_content(tmp_path: Path) -> None:
    """The env dataset identifies JSONL rows by content, so the same prompt file at another path continues; a file
    with other rows is a drift."""
    from cosmos_framework.posttrain.configs.grpo_qwen3b_gsm8k import build_config

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, moved, changed = (
        tmp_path / "a" / "prompts.jsonl",
        tmp_path / "b" / "prompts.jsonl",
        tmp_path / "b" / "other.jsonl",
    )
    first.write_text('{"question": "1+1"}\n')
    moved.write_text(first.read_text())
    changed.write_text('{"question": "2+2"}\n')
    config = build_config()
    # A dataset id (not a local file) is recorded as given; checked first, `instantiate` hands back one shared `rl`.
    assert grpo_continuation_identity(config, instantiate(config.rl), world_size=2)["training_source"]["path"] == ""

    def identity(path: Path) -> dict:
        rl = instantiate(config.rl)
        rl.data.path = str(path)
        return grpo_continuation_identity(config, rl, world_size=2)

    source = identity(first)["training_source"]["path"]
    assert source["basename"] == "prompts.jsonl" and len(source["sha256"]) == 64
    assert json_identity_drift(identity(first), identity(moved), context="test") == []
    drift = [item["path"] for item in json_identity_drift(identity(first), identity(changed), context="test")]
    assert drift == ["training_source.path.basename", "training_source.path.sha256"]


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_preflight_without_an_objective_identity_still_checks_continuation(tmp_path: Path, backend: str) -> None:
    """The GRPO family assembles its objective after the model, so its preflight passes ``objective_identity=None``:
    the objective comparison is left to the trainer's restore, the continuation comparison still runs early."""
    packer = MemoryPacker()
    _, checkpoint = _saved(tmp_path, backend, packer, _CONTINUATION)
    preflight_resume_identity(checkpoint, objective_identity=None, continuation_identity={**_CONTINUATION, "new": 1})
    with pytest.raises(RuntimeError, match=r"continuation identity differs from this run in \['seed'\]"):
        preflight_resume_identity(
            checkpoint, objective_identity=None, continuation_identity={**_CONTINUATION, "seed": 7}
        )


def test_cursor_resume_off_records_the_prompt_source_but_does_not_compare_it() -> None:
    """`rl.data.cursor_resume='off'` restarts the prompt source on purpose: a new dataset or split is recorded for the
    next continuation and not held against the checkpoint; every other fact still is."""
    from cosmos_framework.posttrain.configs.grpo_qwen3b_gsm8k import build_config

    config = build_config()
    rl = instantiate(config.rl)
    assert grpo_continuation_ignored(rl) == ()
    rl.data.cursor_resume = "off"
    assert grpo_continuation_ignored(rl) == ("training_source",)
    identity = grpo_continuation_identity(config, rl, world_size=2)
    assert identity["training_source"]["split"] == "train"  # still recorded in full


@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_an_ignored_continuation_fact_is_saved_but_not_refused(tmp_path: Path, backend: str) -> None:
    packer = MemoryPacker()
    saved_identity = {**_CONTINUATION, "training_source": {"name": "a", "split": "train"}}
    _, checkpoint = _saved(tmp_path, backend, packer, saved_identity)
    new_source = {**_CONTINUATION, "training_source": {"name": "b", "split": "test"}}
    # Compared: refused by name, in the preflight and in the trainer's restore alike.
    with pytest.raises(RuntimeError, match=r"continuation identity differs from this run in \['training_source.name'"):
        preflight_resume_identity(checkpoint, objective_identity=None, continuation_identity=new_source)
    with pytest.raises(RuntimeError, match=r"\['training_source.name', 'training_source.split'\]"):
        _trainer(backend, packer, new_source).load(checkpoint)
    # Ignored (cursor_resume='off'): continues, the other facts still compared, and the new source is what is saved.
    preflight_resume_identity(
        checkpoint, objective_identity=None, continuation_identity=new_source, continuation_ignored=("training_source",)
    )
    with pytest.raises(RuntimeError, match=r"continuation identity differs from this run in \['seed'\]"):
        preflight_resume_identity(
            checkpoint,
            objective_identity=None,
            continuation_identity={**new_source, "seed": 7},
            continuation_ignored=("training_source",),
        )
    trainer = _trainer(backend, packer, new_source, continuation_ignored=("training_source",))
    assert trainer.load(checkpoint) == 1
    with pytest.raises(RuntimeError, match=r"\['seed'\]"):
        _trainer(backend, packer, {**new_source, "seed": 7}, continuation_ignored=("training_source",)).load(checkpoint)
    resaved = tmp_path / backend / "checkpoints" / "iter_000000002"
    trainer.save(str(resaved))
    from cosmos_framework.posttrain.checkpoint.io import load_component

    assert load_component(str(resaved), "trainer")["continuation_identity"]["training_source"]["name"] == "b"


def test_artifact_identity_pins_the_architecture_but_lets_the_artifact_move(tmp_path: Path) -> None:
    """A resume that points at a same-shaped artifact with other RoPE settings must be refused: the loader builds the
    model from the artifact's `config.json`, and restoring tensors never restores that. The path, the writer's
    Transformers version and dtype are not part of the identity, so the same artifact may move."""
    base = {
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "_name_or_path": "/old/place",
        "transformers_version": "4.57.0",
        "torch_dtype": "bfloat16",
        "text_config": {"hidden_size": 2048, "rope_theta": 5000000.0, "num_attention_heads": 16, "use_cache": True},
    }
    first = tmp_path / "a"
    first.mkdir()
    (first / "config.json").write_text(json.dumps(base))
    moved = tmp_path / "moved"
    moved.mkdir()
    (moved / "config.json").write_text(
        json.dumps({**base, "_name_or_path": "/new/place", "transformers_version": "5.0.0", "torch_dtype": "float32"})
    )
    other_rope = tmp_path / "rope"
    other_rope.mkdir()
    (other_rope / "config.json").write_text(
        json.dumps({**base, "text_config": {**base["text_config"], "rope_theta": 1e6}})
    )

    identity = artifact_identity(str(first))
    assert identity == {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "model_type": "qwen3_vl",
        "text_config": {"hidden_size": 2048, "num_attention_heads": 16, "rope_theta": 5000000.0},
    }
    assert artifact_identity(str(moved)) == identity
    drift = json_identity_drift(
        {"model_build": {"artifact": identity}},
        {"model_build": {"artifact": artifact_identity(str(other_rope))}},
        context="test",
    )
    assert [item["path"] for item in drift] == ["model_build.artifact.text_config.rope_theta"]
    # Not a local artifact (a hub id, a missing directory): no artifact fact is recorded at all, so a run that moves
    # between a hub id and a local snapshot of the same artifact compares on the loader fields alone and continues.
    assert artifact_identity("Qwen/Qwen3-VL-8B-Instruct") is None and artifact_identity("") is None
    assert artifact_identity(str(tmp_path / "absent")) is None
    assert (
        json_identity_drift(
            {"model_build": {"backend": "hf"}}, {"model_build": {"backend": "hf", "artifact": identity}}, context="test"
        )
        == []
    )
