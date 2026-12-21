# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run provenance: which framework code, interpreter, and launch produced one run attempt.

A run directory is reused across requeues and warm continuations, and the framework tree a job
executes is chosen by its batch script (``I4_ROOT``/``PYTHONPATH``), not by the checkout an operator
is reading. Git metadata alone does not identify that code either: several live trees can share one
HEAD (or none) while their working files differ. Each attempt therefore records a content hash of
the posttrain sources it actually imported next to the git view, the interpreter, and the launch
context, as ``<run_dir>/provenance.<attempt_ts>.json`` and as the top-level ``provenance`` mapping
of ``config_resolved.yaml``. When a recipe's ``build_config`` resolved a named variant it registers the
name here (:func:`record_recipe_variant`) and the record carries it as ``recipe_variant`` (review
The resolved config carries the variant's VALUES -- ``rl.mask_think_opener`` tells
``prefilled_opener`` from ``default`` today -- but not its NAME, so a readout could not name the variant
that produced them; the name is recorded here).

The git view is ``git_commit`` (HEAD) and ``git_dirty``: whether the tracked files under
``git_dirty_scope`` differ from HEAD. The scope is the posttrain package when it lives inside the
checkout (the tree ``tree_hash`` describes; ``git status`` limited to its pathspec stats hundreds of
files, not the checkout's twenty thousand on a networked filesystem, which is what made the
unscoped probe miss its time box and record ``null`` without a reason in the canaries),
else the whole checkout. ``(git_commit, git_dirty=False)`` therefore names the committed
posttrain tree; ``tree_hash`` names its bytes either way.

Failure semantics: provenance is best effort and must never fail or stall the run it describes.
Every probe is guarded individually (a failed probe records ``None`` and its reason under
``errors``), the source-tree walk runs in a subprocess with an outer timeout, and the git probes
are time-boxed. A git probe that cannot answer because git is absent or the directory is not a
checkout records ``None`` without an error (a tree exported with ``git archive`` has no git view);
one that times out or fails for another reason records ``None`` AND the reason, so a ``null`` is
never silent. All probes share ``budget_s``.

A process that builds a vLLM engine (the GRPO/PPO rollout, the OPD teacher) also records the
engine's EFFECTIVE configuration, so two environments can be diffed (:func:`stamp_vllm_config`):
the resolved ``VllmConfig`` knobs, the kernels the live layers picked, the ``SamplingParams`` the
role sends with every default vLLM filled in, and the ``VLLM_*`` environment. It lands in
``<run_dir>/vllm_config.<role>.<attempt>.json`` beside ``provenance.<attempt>.json`` when the
process knows the attempt (it stamped it, or received :func:`attempt_env`), and is otherwise logged
once at INFO as ``vllm_config[<role>] {json}``. Same semantics: never raises, never fails the run.
That log line reaches the job log only from a process the launcher owns (the local backend):
posttrain starts Ray with ``log_to_driver=False``, so a Ray actor's line stays in its node's Ray
worker log, and an entry that builds engines in Ray actors hands them :func:`attempt_env`.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

from cosmos_framework.posttrain.utils.log import logger

POSTTRAIN_ROOT = Path(__file__).resolve().parents[1]
"""The posttrain package this module was imported from: the tree whose code runs."""

REPO_ROOT = POSTTRAIN_ROOT.parents[2]
"""The checkout containing it (``<root>/cosmos_framework/posttrain``)."""

GIT_TIMEOUT_S = 5.0
BUDGET_S = 8.0
ENV_KEYS = ("I4_ROOT", "PYTHONPATH")
TREE_HASH_CHUNK_BYTES = 1024 * 1024
TREE_HASH_COMMAND = "--hash-tree-json"


class TreeHash(NamedTuple):
    sha256: str
    files: int


class _RecipeVariant:
    """Process-wide holder of the recipe variant name a config builder resolved; ``None`` until one did (a GRPO run, or
    a config loaded from YAML, records ``recipe_variant: null``)."""

    name: str | None = None


def record_recipe_variant(name: str) -> None:
    """Register the RESOLVED recipe variant name for this process's provenance record.

    ``SFT_RECIPE_VARIANT`` is not in ``ENV_KEYS`` and the resolved config carries the variant's VALUES
    (``rl.mask_think_opener`` tells ``prefilled_opener`` from ``default`` today) but not its NAME, so a readout could not
    name the variant that produced them; the name is recorded here. A recipe's ``build_config`` calls this after the
    variant applied
    (an explicit ``build_config(variant=...)`` is recorded like one taken from the environment); ``collect_provenance``
    records it as ``recipe_variant`` beside ``git_commit``. An empty or non-string name is refused.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"recipe variant name must be a non-empty string, got {name!r}")
    _RecipeVariant.name = name


def recipe_variant() -> str | None:
    """The registered recipe variant name, or ``None`` when no recipe resolved one in this process."""
    return _RecipeVariant.name


PROVENANCE_DIR_ENV = "POSTTRAIN_PROVENANCE_DIR"
PROVENANCE_ATTEMPT_ENV = "POSTTRAIN_PROVENANCE_ATTEMPT"


class _StampedAttempt:
    """Process-wide holder of the attempt :func:`stamp_provenance` recorded: its run directory and the ``<attempt>``
    of its ``provenance.<attempt>.json``; ``None`` until a stamp succeeds in this process, and again once one fails."""

    out_dir: str | None = None
    attempt: str | None = None


def attempt_env() -> dict[str, str]:
    """This process's stamped attempt as environment for a worker process; ``{}`` before a stamp.

    A Ray actor does not share the driver's in-process state, so an entry whose actors build vLLM engines passes these
    through the actor's ``env_vars``, where :func:`vllm_config_target` reads them. Without them the actor's record is
    only its fallback log line, which ``ray.init(log_to_driver=False)`` keeps in the node's Ray worker log.
    """
    if _StampedAttempt.out_dir is None or _StampedAttempt.attempt is None:
        return {}
    return {PROVENANCE_DIR_ENV: _StampedAttempt.out_dir, PROVENANCE_ATTEMPT_ENV: _StampedAttempt.attempt}


def vllm_config_target() -> tuple[str, str] | None:
    """``(run_dir, attempt)`` a vLLM config record of this process belongs to, or None when it cannot know.

    The in-process stamp wins (the local backend builds its engines in the process that stamped the attempt); a
    worker process falls back to the :func:`attempt_env` hand-off.
    """
    if _StampedAttempt.out_dir is not None and _StampedAttempt.attempt is not None:
        return _StampedAttempt.out_dir, _StampedAttempt.attempt
    out_dir = os.environ.get(PROVENANCE_DIR_ENV)
    attempt = os.environ.get(PROVENANCE_ATTEMPT_ENV)
    return (out_dir, attempt) if out_dir and attempt else None


def _file_sha256(path: Path, *, deadline: float | None) -> str:
    """Hash one file in chunks, honoring the direct caller's cooperative deadline."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"tree hash exceeded its deadline while reading {path}")
            chunk = handle.read(TREE_HASH_CHUNK_BYTES)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def hash_tree(root: str | os.PathLike[str], *, suffix: str = ".py", deadline: float | None = None) -> TreeHash:
    """Content identity of every ``suffix`` file under ``root``.

    sha256 over the sorted ``(relative posix path, sha256(file bytes))`` pairs, so the value depends
    only on source paths and contents: not on the root's location, traversal order, mtimes, or files
    without the suffix. Hidden and ``__pycache__`` directories are skipped; symlinked directories are
    not followed.

    Raises:
        FileNotFoundError: ``root`` is not a directory (a hash of nothing would look like a tree).
        TimeoutError: ``deadline`` (``time.monotonic`` seconds) passed between filesystem
            operations. Use :func:`hash_tree_with_timeout` when the caller must also bound a blocked
            walk or read syscall.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"tree hash root is not a directory: {root}")
    entries: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith(".") and name != "__pycache__")
        for filename in filenames:
            if not filename.endswith(suffix):
                continue
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"tree hash of {root} exceeded its deadline after {len(entries)} files")
            path = Path(dirpath, filename)
            entries.append((path.relative_to(root).as_posix(), _file_sha256(path, deadline=deadline)))
    digest = hashlib.sha256()
    for relative, file_sha256 in sorted(entries):
        digest.update(f"{relative}\0{file_sha256}\n".encode())
    return TreeHash(digest.hexdigest(), len(entries))


def hash_tree_with_timeout(
    root: str | os.PathLike[str],
    *,
    suffix: str = ".py",
    timeout_s: float,
) -> TreeHash:
    """Hash a tree in an isolated process whose walk and reads are bounded by ``timeout_s``.

    The inner cooperative deadline cannot interrupt an ``os.walk`` or ``read`` blocked in the
    kernel. The outer subprocess timeout can terminate that worker while the training driver
    continues, so provenance never waits indefinitely on a shared filesystem.
    """
    if timeout_s <= 0:
        raise TimeoutError(f"tree hash of {os.fspath(root)} has no time remaining")
    pythonpath = os.pathsep.join(os.path.abspath(entry or os.curdir) for entry in sys.path)
    env = {**os.environ, "PYTHONPATH": pythonpath}
    command = [
        sys.executable,
        os.fspath(Path(__file__).resolve()),
        TREE_HASH_COMMAND,
        os.fspath(root),
        suffix,
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        raise TimeoutError(f"tree hash of {os.fspath(root)} exceeded {timeout_s:g}s") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit {completed.returncode}"
        raise RuntimeError(f"tree hash worker failed: {detail}")
    try:
        payload = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"tree hash worker returned invalid JSON: {completed.stdout!r}") from error
    if not payload.get("ok", False):
        error_type = str(payload.get("error_type", "RuntimeError"))
        message = str(payload.get("error", "tree hash worker failed"))
        if error_type == "FileNotFoundError":
            raise FileNotFoundError(message)
        if error_type == "TimeoutError":
            raise TimeoutError(message)
        raise RuntimeError(f"{error_type}: {message}")
    return TreeHash(str(payload["sha256"]), int(payload["files"]))


NO_GIT_VIEW_MARKERS = (
    "not a git repository",
    "cannot change to",  # `git -C <dir>` on a directory that does not exist
    "unknown revision",
    "ambiguous argument",
    "bad revision",
)
"""git stderr that means "there is nothing to answer" (not a checkout, a missing directory, an unborn HEAD): ``None``
without an error."""


class GitProbeError(RuntimeError):
    """A git probe had an answer to give and did not get it: it exceeded its time box or git failed for a reason
    other than "not a repository". The message is the reason the record keeps under ``errors``."""


def _git(repo_root: str | os.PathLike[str], args: list[str], timeout_s: float) -> str | None:
    """stdout of one git command; None when git is absent or ``repo_root`` is not inside a checkout.

    Raises ``GitProbeError`` when the command exceeds ``timeout_s`` or exits non-zero for any other reason, so the
    caller's probe records why the field is ``None`` (the canaries' ``git_dirty: null`` carried no
    reason).
    """
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
    try:
        completed = subprocess.run(
            ["git", "-C", os.fspath(repo_root), *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        raise GitProbeError(f"git {args[0]} exceeded its {timeout_s:g}s time box") from error
    except FileNotFoundError:
        return None
    except (OSError, subprocess.SubprocessError) as error:
        raise GitProbeError(f"git {args[0]} did not run: {type(error).__name__}: {error}") from error
    if completed.returncode == 0:
        return completed.stdout
    reason = completed.stderr.strip().splitlines()[0] if completed.stderr.strip() else f"exit {completed.returncode}"
    if any(marker in reason for marker in NO_GIT_VIEW_MARKERS):
        return None
    raise GitProbeError(f"git {args[0]} exited {completed.returncode}: {reason[:200]}")


def git_commit(repo_root: str | os.PathLike[str], *, timeout_s: float = GIT_TIMEOUT_S) -> str | None:
    """``HEAD`` of the checkout at ``repo_root``; None when there is no git view (see ``_git`` for the raised cases)."""
    output = _git(repo_root, ["rev-parse", "HEAD"], timeout_s)
    return (output.strip() or None) if output else None


def git_dirty(
    repo_root: str | os.PathLike[str], *, paths: tuple[str, ...] = (), timeout_s: float = GIT_TIMEOUT_S
) -> bool | None:
    """Whether tracked files at ``repo_root`` (under ``paths``, pathspecs relative to it, when given) differ from
    ``HEAD``; None when there is no git view (see ``_git`` for the raised cases)."""
    args = ["status", "--porcelain", "--untracked-files=no"]
    if paths:
        args += ["--", *paths]
    output = _git(repo_root, args, timeout_s)
    return None if output is None else bool(output.strip())


def dirty_scope(repo_root: str | os.PathLike[str], posttrain_root: str | os.PathLike[str]) -> str | None:
    """The pathspec ``git_dirty`` is limited to: the posttrain package relative to the checkout when it lives inside
    it, else None (the whole checkout)."""
    try:
        relative = Path(posttrain_root).resolve().relative_to(Path(repo_root).resolve())
    except ValueError:
        return None
    scope = relative.as_posix()
    return scope if scope not in ("", ".") else None


def _torch_version() -> str | None:
    module = sys.modules.get("torch")
    if module is not None:
        return str(module.__version__)
    from importlib import metadata

    try:
        return metadata.version("torch")
    except metadata.PackageNotFoundError:
        return None


def collect_provenance(
    *,
    repo_root: str | os.PathLike[str] = REPO_ROOT,
    posttrain_root: str | os.PathLike[str] = POSTTRAIN_ROOT,
    attempt_ts: str | None = None,
    budget_s: float = BUDGET_S,
) -> dict[str, Any]:
    """One JSON-compatible provenance record for the current process; never raises.

    The tree hash runs first in a subprocess: it is the field that identifies the code, and the
    outer timeout bounds filesystem traversal and reads that block inside the kernel. The git probes
    then share what is left of ``budget_s``, each capped at ``GIT_TIMEOUT_S``. A probe that fails
    leaves ``None`` in its field and the reason under ``errors``.
    """
    deadline = time.monotonic() + budget_s
    errors: dict[str, str] = {}

    def probe(name: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 -- provenance must never fail the run it describes
            errors[name] = f"{type(error).__name__}: {error}"
            return None

    def remaining(cap: float) -> float:
        available = min(cap, deadline - time.monotonic())
        if available <= 0:
            raise TimeoutError(f"provenance collection exceeded its {budget_s:g}s budget")
        return available

    now = datetime.now().astimezone()
    tree = probe(
        "tree_hash",
        lambda: hash_tree_with_timeout(posttrain_root, timeout_s=remaining(BUDGET_S)),
    )
    scope = dirty_scope(repo_root, posttrain_root)
    record: dict[str, Any] = {
        "attempt_ts": attempt_ts or now.strftime("%Y%m%d%H%M%S"),
        "timestamp": now.isoformat(timespec="seconds"),
        "hostname": probe("hostname", socket.gethostname),
        # The torchrun launcher unsets SLURM_JOB_ID before the entry runs (it is the rendezvous id and must
        # not reach the workers); it re-exports the value as POSTTRAIN_SLURM_JOB_ID first.
        "slurm_job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("POSTTRAIN_SLURM_JOB_ID") or None,
        "python_version": platform.python_version(),
        "torch_version": probe("torch_version", _torch_version),
        "argv": list(sys.argv),
        "cwd": probe("cwd", os.getcwd),
        "env": {key: os.environ[key] for key in ENV_KEYS if key in os.environ},
        "repo_root": os.fspath(repo_root),
        "posttrain_root": os.fspath(posttrain_root),
        "git_commit": probe("git_commit", lambda: git_commit(repo_root, timeout_s=remaining(GIT_TIMEOUT_S))),
        "git_dirty": probe(
            "git_dirty",
            lambda: git_dirty(repo_root, paths=(scope,) if scope else (), timeout_s=remaining(GIT_TIMEOUT_S)),
        ),
        "git_dirty_scope": scope or ".",
        # The recipe variant a config builder resolved in this process; None when none did.
        "recipe_variant": recipe_variant(),
        "tree_hash": tree.sha256 if tree is not None else None,
        "tree_files": tree.files if tree is not None else None,
    }
    if errors:
        record["errors"] = errors
    return record


def write_provenance(out_dir: str | os.PathLike[str], record: Mapping[str, Any]) -> str:
    """Write ``record`` to ``<out_dir>/provenance.<attempt_ts>.json`` without overwriting an earlier attempt.

    Two attempts stamped in the same second get ``-1``, ``-2``, ... suffixes; the file is created
    exclusively so a concurrent writer can never clobber another attempt's record.
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = f"provenance.{record['attempt_ts']}"
    for suffix in ("", *(f"-{index}" for index in range(1, 100))):
        path = os.path.join(out_dir, f"{stem}{suffix}.json")
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return path
    raise FileExistsError(f"{stem}*.json: every candidate name is taken under {os.fspath(out_dir)}")


def embed_provenance(resolved_config: str | os.PathLike[str], record: Mapping[str, Any]) -> None:
    """Set ``provenance`` as a top-level mapping of the YAML document at ``resolved_config``.

    Load-modify-dump keeps the document one mapping (a re-stamp replaces the key instead of appending
    a duplicate). The file is the plain-scalar YAML ``LazyConfig.save_yaml`` writes with the same
    dumper settings, so the round trip changes nothing but the new key. The new document is written
    to a sibling ``.tmp`` and renamed over the original, so the run's primary config artifact is at
    every instant either the old or the new complete file, never truncated by a kill mid-dump.
    """
    import yaml

    with open(resolved_config) as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise TypeError(f"{os.fspath(resolved_config)}: expected a top-level mapping, found {type(document).__name__}")
    document["provenance"] = dict(record)
    staged = f"{os.fspath(resolved_config)}.tmp"
    try:
        with open(staged, "w") as handle:
            yaml.safe_dump(document, handle, default_flow_style=False, sort_keys=True)
        os.replace(staged, resolved_config)
    finally:
        if os.path.exists(staged):
            os.remove(staged)


def stamp_provenance(
    out_dir: str | os.PathLike[str],
    *,
    resolved_config: str | os.PathLike[str] | None = None,
    record: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Record this attempt's provenance beside the run artifacts; never raises.

    Writes ``provenance.<attempt_ts>.json`` under ``out_dir`` and, when ``resolved_config`` names a
    YAML mapping, embeds the same record as its top-level ``provenance`` key. ``record`` defaults to
    :func:`collect_provenance`. Returns the record, or None when not even the JSON could be written;
    either failure is a warning in the log, never an error for the run.
    """
    # A failed stamp leaves no target, so a later vLLM config record never lands under an earlier attempt or run.
    _StampedAttempt.out_dir = _StampedAttempt.attempt = None
    try:
        stamped = dict(record) if record is not None else collect_provenance()
        path = write_provenance(out_dir, stamped)
    except Exception as error:  # noqa: BLE001 -- provenance must never fail the run it describes
        logger.warning(
            f"provenance: not recorded under {os.fspath(out_dir)} ({type(error).__name__}: {error}); continuing"
        )
        return None
    # The attempt a vLLM config record built later in this process (or handed `attempt_env`) is filed under.
    _StampedAttempt.out_dir = os.fspath(out_dir)
    _StampedAttempt.attempt = os.path.basename(path)[len("provenance.") : -len(".json")]
    if resolved_config is not None:
        try:
            embed_provenance(resolved_config, stamped)
        except Exception as error:  # noqa: BLE001 -- the JSON record already exists; the YAML copy is a convenience
            logger.warning(
                f"provenance: not embedded in {os.fspath(resolved_config)} ({type(error).__name__}: {error}); see {path}"
            )
    logger.info(
        f"provenance: git_commit={stamped.get('git_commit')} git_dirty={stamped.get('git_dirty')} "
        f"(scope {stamped.get('git_dirty_scope')}) recipe_variant={stamped.get('recipe_variant')} "
        f"tree_hash={stamped.get('tree_hash')} "
        f"tree_files={stamped.get('tree_files')} errors={stamped.get('errors')} -> {path}"
    )
    return stamped


VLLM_CONFIG_LOG_PREFIX = "vllm_config"
VLLM_NUMERICS_ENV_KEYS = (
    "VLLM_USE_FLASHINFER_SAMPLER",
    "VLLM_BATCH_INVARIANT",
    "VLLM_USE_V2_MODEL_RUNNER",
    "VLLM_ATTENTION_BACKEND",
)
"""vLLM env knobs that change sampling or forward numerics: recorded even when unset (``None``), so a diff shows it."""

VLLM_STACK_DISTRIBUTIONS = ("vllm", "torch", "transformers", "flashinfer-python", "triton")

_VLLM_SUMMARY_FIELDS: tuple[tuple[str, str], ...] = (
    ("model", "model_config.model"),
    ("tokenizer", "model_config.tokenizer"),
    ("revision", "model_config.revision"),
    ("architectures", "model_config.architectures"),
    ("dtype", "model_config.dtype"),
    ("quantization", "model_config.quantization"),
    ("max_model_len", "model_config.max_model_len"),
    ("seed", "model_config.seed"),
    ("enforce_eager", "model_config.enforce_eager"),
    ("logprobs_mode", "model_config.logprobs_mode"),
    ("max_logprobs", "model_config.max_logprobs"),
    ("generation_config", "model_config.generation_config"),
    ("tensor_parallel_size", "parallel_config.tensor_parallel_size"),
    ("pipeline_parallel_size", "parallel_config.pipeline_parallel_size"),
    ("data_parallel_size", "parallel_config.data_parallel_size"),
    ("enable_expert_parallel", "parallel_config.enable_expert_parallel"),
    ("distributed_executor_backend", "parallel_config.distributed_executor_backend"),
    ("disable_custom_all_reduce", "parallel_config.disable_custom_all_reduce"),
    ("kv_cache_dtype", "cache_config.cache_dtype"),
    ("block_size", "cache_config.block_size"),
    ("enable_prefix_caching", "cache_config.enable_prefix_caching"),
    ("gpu_memory_utilization", "cache_config.gpu_memory_utilization"),
    ("max_num_seqs", "scheduler_config.max_num_seqs"),
    ("max_num_batched_tokens", "scheduler_config.max_num_batched_tokens"),
    ("async_scheduling", "scheduler_config.async_scheduling"),
    ("attention_backend", "attention_config.backend"),
    ("moe_backend", "kernel_config.moe_backend"),
    ("compilation_mode", "compilation_config.mode"),
    ("cudagraph_mode", "compilation_config.cudagraph_mode"),
    ("use_v2_model_runner", "use_v2_model_runner"),
)
"""``(record key, VllmConfig attribute path)`` of the knobs a parity diff reads first. ``attention_backend`` and
``moe_backend`` are the CONFIGURED choices (``None``/``"auto"`` lets vLLM pick); ``resolved_kernels`` holds what the
live layers picked."""

_VLLM_SUB_CONFIGS = ("compilation_config", "attention_config", "kernel_config")
"""Sub-configs recorded whole: their remaining fields (pass config, custom ops, FlashAttention version, linear
backend, ...) also change kernels or numerics."""

_VLLM_RUNTIME_STATE_FIELDS = frozenset(
    {"static_forward_context", "static_all_moe_layers", "traced_files", "compilation_time", "encoder_compilation_time"}
)
"""Fields vLLM fills with live runtime state (layer objects, timings), not configuration."""

_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
_JSON_MAX_DEPTH = 8
_REPLICA_INDEX_ENV = "POSTTRAIN_REPLICA_INDEX"
"""``config/build.py::REPLICA_INDEX_ENV``, spelled out so this module stays importable without the config stack."""


def _qualname(kind: type) -> str:
    return f"{kind.__module__}.{kind.__qualname__}"


def _jsonable(value: Any, depth: int = 0) -> Any:
    """JSON-compatible view of one config value.

    Enums by name, dataclasses (vLLM's pydantic config dataclasses) and msgspec structs (``SamplingParams``) by their
    public fields minus live runtime state, containers recursively, classes by qualified name, ``torch.dtype`` by its
    name, and anything else by its type name only: never ``repr``, which for a live layer prints the whole model.
    """
    if isinstance(value, enum.Enum):
        return value.name
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, type):
        return _qualname(value)
    if depth >= _JSON_MAX_DEPTH:
        return f"<{_qualname(type(value))}: depth limit>"
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item, depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item, depth + 1) for item in value), key=lambda item: json.dumps(item, sort_keys=True))
    if dataclasses.is_dataclass(value):
        names: Any = [field.name for field in dataclasses.fields(value)]
    else:
        names = getattr(type(value), "__struct_fields__", None)
    if names is not None:
        fields: dict[str, Any] = {}
        for name in names:
            if name.startswith("_") or name in _VLLM_RUNTIME_STATE_FIELDS:
                continue
            try:
                fields[name] = _jsonable(getattr(value, name), depth + 1)
            except Exception as error:  # noqa: BLE001 -- one unreadable field must not lose the others
                fields[name] = f"<unreadable: {type(error).__name__}>"
        return fields
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if type(value).__name__ in ("dtype", "device"):  # torch.dtype / torch.device print as their names
        return str(value)
    return f"<{_qualname(type(value))}>"


def _kernel_name(value: Any) -> str:
    """Name of one resolved kernel choice: an enum member, a string, or a backend class's ``get_name()``."""
    if isinstance(value, enum.Enum):
        return value.name
    if isinstance(value, str):
        return value
    try:
        name = value.get_name()
    except Exception:  # noqa: BLE001 -- no (static) get_name: fall back to the type
        name = None
    return name if isinstance(name, str) else _qualname(value if isinstance(value, type) else type(value))


def _is_fused_moe_method(method: Any) -> bool:
    """Whether a layer's quant method is a fused-MoE one: a subclass of vLLM's ``FusedMoEMethodBase`` (0.23 and 0.30;
    matched by name, so nothing private is imported), or else named ``*MoEMethod``."""
    kind = type(method)
    return any(base.__name__ == "FusedMoEMethodBase" for base in kind.__mro__) or kind.__name__.endswith("MoEMethod")


def _moe_kernel(method: Any) -> str:
    """One fused-MoE quant method's resolved kernel: its ``*backend`` and ``experts_cls`` choices (with those of the
    method a ``FusedMoEModularMethod`` wraps) and the experts class its built ``moe_kernel`` runs; ``default`` when it
    exposes none of them."""
    choices: dict[str, str] = {}
    for source in (getattr(method, "old_quant_method", None), method):
        for name, choice in getattr(source, "__dict__", {}).items():
            if (name.endswith("backend") or name == "experts_cls") and choice is not None:
                choices[name] = _kernel_name(choice)
    try:
        experts = method.moe_kernel.fused_experts
    except Exception:  # noqa: BLE001 -- no kernel built (yet), or a version that keeps none
        experts = None
    if experts is not None:
        choices["fused_experts"] = _kernel_name(experts)
    return ",".join(f"{name}={choice}" for name, choice in sorted(choices.items())) or "default"


def _resolved_kernels(model: Any) -> dict[str, dict[str, list[str]]]:
    """Kernel backends the live model's layers resolved, by layer class.

    ``attention``: each layer's ``attn_backend`` (decoder and vision-encoder attention alike). ``moe``: each fused-MoE
    quant method's kernel choices (:func:`_moe_kernel`). Runs where the model lives, through the public
    ``LLM.apply_model``, and reads attributes with defaults only, so a vLLM version that names them differently
    yields empty maps instead of an error.
    """
    attention: dict[str, set[str]] = {}
    moe: dict[str, set[str]] = {}
    modules = getattr(model, "modules", None)
    for module in modules() if callable(modules) else ():
        backend = getattr(module, "attn_backend", None)
        if backend is not None:
            attention.setdefault(type(module).__name__, set()).add(_kernel_name(backend))
        method = getattr(module, "quant_method", None)
        if method is not None and _is_fused_moe_method(method):
            moe.setdefault(type(method).__name__, set()).add(_moe_kernel(method))
    return {
        "attention": {name: sorted(values) for name, values in sorted(attention.items())},
        "moe": {name: sorted(values) for name, values in sorted(moe.items())},
    }


def _engine_vllm_config(engine: Any) -> Any:
    """The resolved ``VllmConfig`` of a ``vllm.LLM`` (``llm_engine.vllm_config``) or of an engine holding it directly
    (``AsyncLLM``/``LLMEngine``); None when neither exposes one."""
    direct = getattr(engine, "vllm_config", None)
    if direct is not None:
        return direct
    return getattr(getattr(engine, "llm_engine", None), "vllm_config", None)


def _attribute_path(root: Any, path: str) -> Any:
    value = root
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _distribution_version(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _vllm_env() -> tuple[dict[str, str | None], dict[str, Any]]:
    """The raw ``VLLM_*`` environment and the values the loaded ``vllm.envs`` resolves for the numerics keys.

    Raw: every numerics key (``None`` when unset) plus every other set ``VLLM_*`` variable, secret-looking names
    redacted. Resolved: only when ``vllm.envs`` is already imported (this never imports vLLM); a numerics key this vLLM
    does not read is absent.
    """
    raw: dict[str, str | None] = {key: os.environ.get(key) for key in VLLM_NUMERICS_ENV_KEYS}
    for key, value in os.environ.items():
        if key.startswith("VLLM_"):
            raw[key] = "<redacted>" if any(marker in key for marker in _SECRET_ENV_MARKERS) else value
    resolved: dict[str, Any] = {}
    envs = sys.modules.get("vllm.envs")
    for key in VLLM_NUMERICS_ENV_KEYS if envs is not None else ():
        try:
            resolved[key] = _jsonable(getattr(envs, key))
        except AttributeError:
            continue
        except Exception as error:  # noqa: BLE001 -- a malformed value is itself the finding
            resolved[key] = f"<error: {type(error).__name__}: {error}>"
    return raw, resolved


def collect_vllm_config(
    role: str,
    engine: Any,
    *,
    engine_kwargs: Mapping[str, Any] | None = None,
    sampling: Mapping[str, Any] | None = None,
    per_call: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """One JSON-compatible record of a built vLLM engine's effective configuration.

    Every probe past the ``VllmConfig`` lookup is guarded individually, as in :func:`collect_provenance`: an attribute
    this vLLM version does not have is listed under ``unavailable`` (``None`` in its field), and a probe that raised
    leaves its reason under ``errors``. Nothing here imports a private vLLM module; :func:`stamp_vllm_config` is the
    never-raising entry point.

    Args:
        role: which engine this is (``rollout``, ``teacher``); names the record and its file.
        engine: the built ``vllm.LLM``, or an engine holding ``vllm_config`` itself.
        engine_kwargs: the kwargs the engine was constructed from, recorded verbatim.
        sampling: the ``SamplingParams`` kwargs the role sends, recorded as given (``request``) and as the
            ``SamplingParams`` this vLLM builds from them (``effective``: every default the role left to vLLM).
        per_call: fields the role sets per request instead (``n``, ``seed``), with how; they are dropped from
            ``effective`` unless ``sampling`` sets them, so its defaults do not read as the values used.

    Returns:
        The record, or None when ``engine`` exposes no ``VllmConfig`` (a test double): there is nothing to record.
    """
    vllm_config = _engine_vllm_config(engine)
    if vllm_config is None:
        return None
    errors: dict[str, str] = {}
    unavailable: list[str] = []

    def probe(name: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 -- the record must never fail the engine it describes
            errors[name] = f"{type(error).__name__}: {error}"
            return None

    versions = {
        name: probe(f"versions.{name}", lambda name=name: _distribution_version(name))
        for name in VLLM_STACK_DISTRIBUTIONS
    }
    summary: dict[str, Any] = {}
    for key, path in _VLLM_SUMMARY_FIELDS:
        try:
            summary[key] = _jsonable(_attribute_path(vllm_config, path))
        except AttributeError:
            summary[key] = None
            unavailable.append(key)
        except Exception as error:  # noqa: BLE001 -- e.g. a vLLM property that raises for this configuration
            summary[key] = None
            errors[f"engine.{key}"] = f"{type(error).__name__}: {error}"
    configs: dict[str, Any] = {}
    for name in _VLLM_SUB_CONFIGS:
        if hasattr(vllm_config, name):
            configs[name] = probe(f"configs.{name}", lambda name=name: _jsonable(getattr(vllm_config, name)))
        else:
            unavailable.append(name)
    resolved_kernels = None
    apply_model = getattr(engine, "apply_model", None)
    if callable(apply_model):
        per_worker = probe("resolved_kernels", lambda: list(apply_model(_resolved_kernels)))
        if per_worker is not None:
            distinct = [value for index, value in enumerate(per_worker) if value not in per_worker[:index]]
            resolved_kernels = distinct[0] if len(distinct) == 1 else distinct
    else:
        unavailable.append("resolved_kernels")

    per_call = dict(per_call or {})
    sampling_record: dict[str, Any] = {
        "request": None if sampling is None else _jsonable(dict(sampling)),
        "per_call": per_call,
        "effective": None,
    }
    if sampling is not None:
        effective = probe(
            "sampling.effective", lambda: _jsonable(importlib.import_module("vllm").SamplingParams(**sampling))
        )
        if isinstance(effective, dict):
            for key in per_call:
                if key not in sampling:
                    effective.pop(key, None)
        sampling_record["effective"] = effective
    default_params = getattr(engine, "get_default_sampling_params", None)
    sampling_record["engine_default"] = (
        probe("sampling.engine_default", lambda: _jsonable(default_params())) if callable(default_params) else None
    )
    generation_fields = getattr(getattr(vllm_config, "model_config", None), "try_get_generation_config", None)
    sampling_record["generation_config_fields"] = (
        probe("sampling.generation_config_fields", lambda: _jsonable(generation_fields()))
        if callable(generation_fields)
        else None
    )
    raw_env, resolved_env = probe("env", _vllm_env) or ({}, {})

    record: dict[str, Any] = {
        "role": role,
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hostname": probe("hostname", socket.gethostname),
        "vllm_version": versions.get("vllm"),
        "versions": versions,
        "engine": summary,
        "resolved_kernels": resolved_kernels,
        "configs": configs,
        "engine_kwargs": None if engine_kwargs is None else _jsonable(dict(engine_kwargs)),
        "sampling": sampling_record,
        "env": raw_env,
        "env_resolved": resolved_env,
    }
    if unavailable:
        record["unavailable"] = unavailable
    if errors:
        record["errors"] = errors
    return record


def write_vllm_config(out_dir: str | os.PathLike[str], role: str, record: Mapping[str, Any], *, attempt: str) -> str:
    """Write ``record`` to ``<out_dir>/vllm_config.<role>.<attempt>.json`` without overwriting an earlier record.

    Same exclusive-create discipline as :func:`write_provenance`: a second record of one role in one attempt gets a
    ``-1``, ``-2``, ... suffix. ``role`` and ``attempt`` must be plain file-name components.
    """
    for name, value in (("role", role), ("attempt", attempt)):
        if not value or value in (".", "..") or os.sep in value or (os.altsep and os.altsep in value):
            raise ValueError(f"vLLM config {name} must be a plain file-name component, got {value!r}")
    os.makedirs(out_dir, exist_ok=True)
    stem = f"vllm_config.{role}.{attempt}"
    for suffix in ("", *(f"-{index}" for index in range(1, 100))):
        path = os.path.join(out_dir, f"{stem}{suffix}.json")
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return path
    raise FileExistsError(f"{stem}*.json: every candidate name is taken under {os.fspath(out_dir)}")


def _is_vllm_config_lead() -> bool:
    """Whether this process records the vLLM config: rank 0 of the first replica.

    Every TP rank and every replica builds the same engine from one config, so one record per attempt suffices; the
    others log it at DEBUG. ``torch.distributed`` is consulted only when something already imported it.
    """
    if os.environ.get(_REPLICA_INDEX_ENV, "0") not in ("", "0"):
        return False
    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return os.environ.get("RANK", "0") in ("", "0")


def stamp_vllm_config(
    role: str,
    engine: Any,
    *,
    engine_kwargs: Mapping[str, Any] | None = None,
    sampling: Mapping[str, Any] | None = None,
    per_call: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Record a just-built vLLM engine's effective configuration for this attempt; never raises.

    The lead process (:func:`_is_vllm_config_lead`) writes :func:`collect_vllm_config`'s record to
    ``<run_dir>/vllm_config.<role>.<attempt>.json`` when :func:`vllm_config_target` knows the attempt, and otherwise
    (or when the write fails) logs the same JSON once at INFO as ``vllm_config[<role>] {json}``. That line is in the
    job log only for a process the launcher owns; a Ray actor's stays in its node's Ray worker log (posttrain runs Ray
    with ``log_to_driver=False``), so its entry hands it :func:`attempt_env` for the file. Other processes collect
    only when DEBUG is on, and log at DEBUG.

    Returns:
        The record (with ``attempt`` when known), or None when this process recorded nothing: not the lead, the
        engine exposes no ``VllmConfig``, or collection failed (a warning).
    """
    try:
        lead = _is_vllm_config_lead()
        if not lead and not logger.isEnabledFor(logging.DEBUG):
            return None
        record = collect_vllm_config(role, engine, engine_kwargs=engine_kwargs, sampling=sampling, per_call=per_call)
        if record is None:
            logger.debug(f"{VLLM_CONFIG_LOG_PREFIX}[{role}]: the engine exposes no VllmConfig; nothing recorded")
            return None
        target = vllm_config_target()
        if target is not None:
            record["attempt"] = target[1]
        if not lead:
            logger.debug(
                f"{VLLM_CONFIG_LOG_PREFIX}[{role}] {json.dumps(record, sort_keys=True, separators=(',', ':'))}"
            )
            return record
        if target is not None:
            try:
                path = write_vllm_config(target[0], role, record, attempt=target[1])
            except Exception as error:  # noqa: BLE001 -- fall back to the log line below
                logger.warning(
                    f"{VLLM_CONFIG_LOG_PREFIX}[{role}]: not written under {target[0]} "
                    f"({type(error).__name__}: {error}); logging it instead"
                )
            else:
                logger.info(
                    f"{VLLM_CONFIG_LOG_PREFIX}[{role}]: vllm={record.get('vllm_version')} "
                    f"resolved_kernels={json.dumps(record.get('resolved_kernels'), sort_keys=True)} "
                    f"errors={record.get('errors')} -> {path}"
                )
                return record
        logger.info(f"{VLLM_CONFIG_LOG_PREFIX}[{role}] {json.dumps(record, sort_keys=True, separators=(',', ':'))}")
        return record
    except Exception as error:  # noqa: BLE001 -- provenance must never fail the engine it describes
        logger.warning(f"{VLLM_CONFIG_LOG_PREFIX}[{role}]: not recorded ({type(error).__name__}: {error}); continuing")
        return None


def _main(argv: list[str]) -> int:
    """Internal subprocess protocol for :func:`hash_tree_with_timeout`."""
    if len(argv) != 3 or argv[0] != TREE_HASH_COMMAND:
        return 2
    try:
        tree = hash_tree(argv[1], suffix=argv[2])
        payload: dict[str, Any] = {"ok": True, "sha256": tree.sha256, "files": tree.files}
    except Exception as error:  # noqa: BLE001 -- the parent records this probe failure
        payload = {"ok": False, "error_type": type(error).__name__, "error": str(error)}
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
