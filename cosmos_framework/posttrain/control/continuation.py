# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Continuation identity: the run facts an exact resume must share, and the preflight that checks them early.

The trainer's ``objective_identity`` pins the loss semantics. The facts here pin the rest of what makes a
checkpoint continuable by *this* run: the facts that change the trained function or the data stream (model backend
and loader class, resolved parallel layout, seed, determinism, data content or configuration). Both causal-policy
backends checkpoint them (``CausalPolicyTrainer.continuation_identity``) and compare them on restore over the keys
both sides carry, at every nesting level. Absent selective determinism means off, including in legacy checkpoints.
The preflight reads the checkpoint's small ``trainer.pt`` before the model
is allocated, so a mismatch is reported in seconds instead of after a multi-minute load.

What is deliberately *not* a continuation fact: anything a user legitimately changes when continuing a run or moving
it. Memory-only knobs (gradient checkpointing, activation-checkpointing mode, attention kernel) change recompute, not
the math, and are how an OOM-ed run gets relaunched. Paths and credentials are transport: data is pinned by its content
fingerprint where the entry reads it, the tokenizer/processor by the packer's semantics identity inside the objective
identity. The optimizer hyperparameters, schedule and horizon travel as clock state. Unresolved parallel degrees
(``dp_shard=-1``) are compared in resolved form only. The validation plan has its own identity journal in
``trainer.pt`` (``ValidationState``), which the trainer compares exactly when validation is enabled; the preflight
repeats that comparison early rather than recording the plan a second time.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import asdict
from typing import Any

from cosmos_framework.posttrain.checkpoint.io import load_component
from cosmos_framework.posttrain.utils.identity import (
    json_identity_differences,
    json_identity_drift,
    normalize_json_dict,
)

#: Keys of a model artifact's ``config.json`` that say where or with what it was written, not what the model is.
_VOLATILE_ARTIFACT_KEYS = frozenset(
    {
        "_name_or_path",
        "name_or_path",
        "transformers_version",
        "torch_dtype",
        "dtype",
        "_attn_implementation",
        "_attn_implementation_internal",
        "use_cache",
        "_commit_hash",
    }
)


def _semantic_config(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _semantic_config(v) for k, v in sorted(value.items()) if k not in _VOLATILE_ARTIFACT_KEYS}
    if isinstance(value, list):
        return [_semantic_config(v) for v in value]
    return value


def artifact_identity(name_or_path: Any) -> dict[str, Any] | None:
    """The semantic identity of a local model artifact: its ``config.json`` minus the volatile keys.

    Restoring checkpoint tensors never restores the architecture the loader read from the artifact (``rope_theta``,
    ``rope_scaling``, head counts, vocabulary ...), so a resume that points at a same-shaped artifact with different
    settings would otherwise continue silently with a different model. The artifact's path and the writer's
    Transformers version/dtype are left out, so the same artifact may move. ``None`` when ``name_or_path`` is not a
    local directory with a readable ``config.json`` (a hub id is not resolved here: no network at preflight); the
    caller then leaves the fact out, so the comparison falls back to the loader fields alone, as before.
    """
    if not isinstance(name_or_path, str) or not name_or_path:
        return None
    path = os.path.join(os.path.expanduser(name_or_path), "config.json")
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return None
    return _semantic_config(raw) if isinstance(raw, dict) else None


def _continuation_identity(
    config: Any,
    rl: Any,
    *,
    training_source: Any,
    validation_source: Any,
    world_size: int,
    context: str,
) -> dict[str, Any]:
    """The facts every causal-policy entry shares, plus the entry's own description of its sources.

    ``model_build`` names what decides the trained function on the model side -- the backend, the loader (the HF
    ``auto_class`` with its ``revision`` and ``trust_remote_code``, or the native ``builder``) and the artifact's
    semantic configuration (:func:`artifact_identity`: the architecture the loader reads from ``config.json``, which
    restoring tensors never restores) -- not the whole model config: ``grad_ckpt``, activation checkpointing, the
    attention kernel, the raw parallelism section and the deprecated dtype fallbacks are memory, kernel or transport
    choices (the resolved layout and precision are pinned elsewhere).
    """
    from cosmos_framework.posttrain.config.build import resolve_policy_parallelism, select_policy_backend

    selection = select_policy_backend(config)
    model_build: dict[str, Any] = {"backend": selection.backend}
    if selection.native_spec is not None:
        model_build["builder"] = str(selection.native_spec.builder)
        artifact = artifact_identity(selection.model_id)
    else:
        model_config = selection.model_config
        model_build["auto_class"] = str(getattr(model_config, "auto_class", ""))
        model_build["revision"] = getattr(model_config, "revision", None)
        model_build["trust_remote_code"] = bool(getattr(model_config, "trust_remote_code", False))
        artifact = artifact_identity(getattr(model_config, "name_or_path", None))
    if artifact is not None:
        # Omitted, not None, when the artifact cannot be resolved (a hub id): the shared-key comparison then skips
        # it, so a run resumed from a local snapshot of the same hub artifact (or the other way round) continues.
        model_build["artifact"] = artifact
    identity: dict[str, Any] = {
        "version": 2,
        "model_backend": selection.backend,
        "model_build": model_build,
        "training_source": training_source,
        "validation_source": validation_source,
        "parallelism": list(resolve_policy_parallelism(config, world_size)),
        "seed": int(rl.seed),
        "deterministic": bool(rl.deterministic),
    }
    return normalize_json_dict(identity, context=context)


def sft_continuation_identity(
    config: Any,
    rl: Any,
    *,
    training_source: str,
    validation_source: str | None,
    world_size: int,
) -> dict[str, Any]:
    """The SFT entry's continuation facts, computable from the configuration before any model allocation.

    The SFT entry reads its sources on the trainer ranks, so ``training_source`` / ``validation_source`` are content
    fingerprints: a dataset moved to another path or credentialed differently continues.
    """
    return _continuation_identity(
        config,
        rl,
        training_source=training_source,
        validation_source=validation_source,
        world_size=world_size,
        context="SFT continuation identity",
    )


def _prompt_file_description(path: str) -> Any:
    """A local prompt file (JSONL) as a continuation fact: its content, not its location. The env dataset identifies
    its rows by content, so the same file at another path continues (``basename`` + ``sha256``); a path that is not
    a readable local file (a dataset id, a remote location) is recorded as given."""
    if path and os.path.isfile(path):
        from cosmos_framework.posttrain.utils.object_store import file_sha256

        return {"basename": os.path.basename(path), "sha256": file_sha256(path)}
    return path


def _dataset_description(data: Any) -> dict[str, Any]:
    """A `DatasetConfig` as a continuation fact: which prompts and how they are projected, never where the run is
    in them (the ``cursor_*`` fields are continuation PROGRESS, carried by the data cursor checkpoint). A local
    prompt file is described by its content (:func:`_prompt_file_description`), so moving it is not a drift."""
    description = {key: value for key, value in asdict(data).items() if not key.startswith("cursor")}
    if "path" in description:
        description["path"] = _prompt_file_description(description["path"])
    return description


def grpo_continuation_identity(config: Any, rl: Any, *, world_size: int) -> dict[str, Any]:
    """The GRPO-family entries' continuation facts (GRPO, agent GRPO, OPD, language NFT share `grpo.build_trainer`).

    The prompt source lives on the data role, not on the trainer ranks, so it is described by its configuration
    (dataset id, subset, split, projection; a local prompt file by its content) rather than by the trainer ranks'
    content fingerprint. The validation plan,
    including its sampling and reward, is the trainer's own validation journal, as for SFT.
    """
    from cosmos_framework.posttrain.config.build import resolve_policy_context_parallel

    validation = rl.validation
    identity = _continuation_identity(
        config,
        rl,
        training_source=_dataset_description(rl.data),
        validation_source=_dataset_description(validation.data) if validation.enabled else None,
        world_size=world_size,
        context="GRPO continuation identity",
    )
    if getattr(rl, "selective_determinism", False):
        identity["selective_determinism"] = True
    if getattr(rl, "kl_beta", 0) > 0 and "builder" in identity["model_build"]:
        build = identity["model_build"]
        build["reference_builder"] = (
            getattr(getattr(config, "model", None), "reference_builder", "") or build["builder"]
        )
    cp = resolve_policy_context_parallel(config)
    if cp > 1:
        identity["context_parallel"] = cp
    return identity


def continuation_drift(saved: Any, configured: dict[str, Any], ignored: Iterable[str]) -> list[dict[str, Any]]:
    """Compare shared facts except ignored top-level keys. A missing selective mode always means off."""
    skip = set(ignored)

    def compared(identity: dict[str, Any]) -> dict[str, Any]:
        facts = {key: value for key, value in identity.items() if key not in skip}
        # Unlike optional metadata, changing this choice changes the optimizer's floating-point reductions.
        facts.setdefault("selective_determinism", False)
        return facts

    restored = {} if saved is None else normalize_json_dict(saved, context="checkpoint continuation identity")
    return json_identity_drift(compared(restored), compared(configured), context="continuation identity")


def grpo_continuation_ignored(rl: Any) -> tuple[str, ...]:
    """Continuation facts the GRPO family does not hold a resume to.

    ``rl.data.cursor_resume='off'`` means the run restarts its prompt source deliberately (a new dataset, split or
    projection is the point of the mode, and the data cursor is not restored), so ``training_source`` is still
    recorded on save but not compared against the checkpoint; the model build, parallel layout, seed and validation
    source stay compared. In ``auto``/``strict`` the cursor is restored and the source it indexes must be the same.
    """
    from cosmos_framework.posttrain.config.rl import CURSOR_RESUME_OFF

    return ("training_source",) if str(rl.data.cursor_resume) == CURSOR_RESUME_OFF else ()


def checkpoint_objective_for_comparison(saved: Any, configured: dict[str, Any]) -> dict[str, Any]:
    """Compare a v1 agent checkpoint against v2 without changing the checkpoint or the running objective.

    Only the top-level action attribution tag may advance. Both preflight and restore still compare every
    other field; the trainer reports the upgrade only after a successful restore.
    """
    restored = normalize_json_dict(saved, context="checkpoint LLM objective exact-resume identity")
    if restored.get("agent_actions") == "root_chain_v1" and configured.get("agent_actions") == "root_chain_v2":
        restored["agent_actions"] = configured["agent_actions"]
    return restored


def preflight_resume_identity(
    checkpoint: str,
    *,
    objective_identity: dict[str, Any] | None,
    continuation_identity: dict[str, Any],
    validation_identity: dict[str, Any] | None = None,
    continuation_ignored: Iterable[str] = (),
) -> None:
    """Refuse a resume whose checkpoint cannot continue this run, before the model is allocated.

    Mirrors the trainer's own restore on the checkpoint's ``trainer.pt``: the objective identity must match exactly
    after the one-way agent action upgrade (``checkpoint_objective_for_comparison``;
    ``CausalPolicyTrainer._validate_objective_identity``; ``objective_identity=None`` skips this for an entry whose
    objective is only assembled after the model, the GRPO family, whose restore still performs it); the continuation
    identity is compared over shared keys at every level, except the top-level facts in ``continuation_ignored``
    (:func:`grpo_continuation_ignored`); and, when ``validation_identity`` is given, the checkpoint's
    validation journal must carry the same identity (``ValidationState.configure`` compares it exactly after the model
    load -- this is the same verdict, earlier; a checkpoint without a journal is left to the trainer, whose rule about
    enabling validation on an existing run stays authoritative). A checkpoint that cannot be read here (an object-store
    path, a legacy single file, an unreadable ``trainer.pt``) is left to the trainer's restore in every case.
    """
    if checkpoint.startswith("s3://") or not os.path.isdir(checkpoint):
        return
    try:
        state = load_component(checkpoint, "trainer")
    except Exception:  # noqa: BLE001 -- an unreadable `trainer.pt` is the restore's finding to report, with its context
        return
    if not isinstance(state, dict):
        return
    saved_objective = state.get("objective_identity")
    if saved_objective is None:
        raise RuntimeError(
            f"checkpoint {checkpoint} predates the objective exact-resume identity; its loss semantics cannot be "
            "verified. Resume with the original code/config, or start a fresh run."
        )
    if objective_identity is not None:
        configured = normalize_json_dict(dict(objective_identity), context="LLM objective exact-resume identity")
        differences = json_identity_differences(
            checkpoint_objective_for_comparison(saved_objective, configured),
            configured,
            context="LLM objective exact-resume identity",
        )
        if differences:
            raise RuntimeError(
                f"checkpoint {checkpoint} objective exact-resume identity differs from this run in "
                f"{[item['path'] for item in differences]}: {differences!r}"
            )
    drift = continuation_drift(
        state.get("continuation_identity"),
        normalize_json_dict(dict(continuation_identity), context="continuation identity"),
        continuation_ignored,
    )
    if drift:
        raise RuntimeError(
            f"checkpoint {checkpoint} continuation identity differs from this run in "
            f"{[item['path'] for item in drift]}: {drift!r} (continue with the same model backend and loader, "
            "parallel layout, seed, determinism and data, or start a fresh run)"
        )
    saved_validation = state.get("validation")
    if validation_identity is None or not isinstance(saved_validation, dict):
        return
    saved_plan = saved_validation.get("identity")
    if not isinstance(saved_plan, dict):
        return
    plan_differences = json_identity_differences(
        normalize_json_dict(saved_plan, context="checkpoint validation identity"),
        normalize_json_dict(dict(validation_identity), context="validation identity"),
        context="validation identity",
    )
    if plan_differences:
        raise RuntimeError(
            f"checkpoint {checkpoint} validation identity differs from this run in "
            f"{sorted({item['path'].split('.')[0] for item in plan_differences})}: {plan_differences!r} "
            "(the validation plan, including rl.max_steps while validation is enabled, is fixed for a run)"
        )
