# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Closed-loop LIBERO-Spatial evaluation of the π0.5 and GR00T-N1.7 rollout adapters.

A test LAUNCHER, not a pytest: it needs a GPU, a staged checkpoint and the pinned LIBERO
interpreter. It runs the production fixed-case evaluation path --

    SimGatewayBody -> roles.env.sim_server -> CollectorBody.run_evaluation
        -> embodied.window.evaluate_episodes(LiberoSimulator, ...)

-- with the policy side answered by :class:`embodied.window.EvaluationRollout` around
``Pi05Rollout`` / ``Gr00tRollout``. Episodes are scored with ``validated_episodes`` and
``episode_metrics`` and written in ``WindowEvaluator``'s ``evaluation/step_*.json`` layout.

| layer | this CLI | Joint PPO evaluation |
|---|---|---|
| LIBERO simulator, protocol, success predicate | REAL | real |
| gateway / ``sim_server`` / ``evaluate_episodes`` | REAL | real |
| checkpoint, processor, sampler, action decode | REAL (in-process reference body) | vLLM-Omni body |
| per-decision seed | ``LiberoEnvironment.evaluation_seed`` | ``LiberoEnvironment.evaluation_seed`` |
| case inventory | ``--task-ids`` filter, then first ``--cases`` of the manifest | complete manifest |

The bodies are ``tests/embodied_rollout_smoke_cli.py``'s ``_Pi05ReferenceBody`` and
``_Gr00tReferenceBody``. A subset run is a smoke result, not a benchmark score.

```bash
export LIBERO_CONFIG_PATH=/path/to/libero-config MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES=0 B1K_SIM_IPC_DIR=/tmp/libero-ipc
python -m cosmos_framework.posttrain.tests.embodied_libero_eval_cli --model gr00t \
    --checkpoint /path/to/GR00T-N1.7-LIBERO/libero_spatial \
    --sim-python /path/to/libero-venv/bin/python --cases 3 --output /path/to/run
python -m cosmos_framework.posttrain.tests.embodied_libero_eval_cli --model pi05 \
    --checkpoint /path/to/pi05_libero --tokenizer /path/to/paligemma_tokenizer.model \
    --norm-stats /path/to/pi05_libero/physical-intelligence/libero/norm_stats.json \
    --sim-python /path/to/libero-venv/bin/python --cases 3 --output /path/to/run
```
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

from cosmos_framework.posttrain.embodied.sims.libero.protocol import (
    DEFAULT_EXECUTION_PROFILE,
    LEGACY_EVAL_PROFILE,
    PI05_SPATIAL_EXECUTION_PROFILE,
    SHARED_PROFILE,
    LiberoCase,
    LiberoManifest,
    execution_protocol,
    fixed_manifest,
)
from cosmos_framework.posttrain.embodied.window import EvaluationRollout
from cosmos_framework.posttrain.utils.provenance import collect_provenance

SUITE = "libero_spatial"
VERSION = 0


def _pi05(args: argparse.Namespace) -> Any:
    from cosmos_framework.posttrain.embodied.rollouts.pi05 import Pi05Rollout
    from cosmos_framework.posttrain.model.pi05.config import Pi05ModelConfig
    from cosmos_framework.posttrain.tests.embodied_rollout_smoke_cli import _Pi05ReferenceBody

    overrides = {} if args.denoise_steps is None else {"denoise_steps": args.denoise_steps}
    config = Pi05ModelConfig(
        checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer, norm_stats_path=args.norm_stats, **overrides
    )
    print(f"[libero-eval] pi05 config: {config}", flush=True)
    return Pi05Rollout(
        image_key="image",
        wrist_image_key="wrist_image",
        state_key="state",
        prompt_key="prompt",
        action_chunk=config.action_chunk,
        weight_version=VERSION,
        seed=args.seed,
        body=_Pi05ReferenceBody(config, device=args.device),
    )


def _gr00t(args: argparse.Namespace) -> Any:
    from cosmos_framework.posttrain.configs.gr00t_n1d7_libero_ppo import make_model_config
    from cosmos_framework.posttrain.embodied.rollouts.gr00t import Gr00tRollout
    from cosmos_framework.posttrain.tests.embodied_rollout_smoke_cli import _Gr00tReferenceBody

    config = make_model_config(args.checkpoint)
    print(f"[libero-eval] gr00t execution_horizon={config.execution_horizon} prompt_key={config.prompt_key}")
    return Gr00tRollout(
        prompt_key=config.prompt_key,
        embodiment="libero_sim",
        action_dim=config.action_dim,
        horizon=config.execution_horizon,
        weight_version=VERSION,
        seed=args.seed,
        body=_Gr00tReferenceBody(config, device=args.device),
    )


def _checkpoint_revision(checkpoint: str) -> str | None:
    """The Hub commit a ``hf download --local-dir`` snapshot was fetched at, or None.

    Read from ``<local_dir>/.cache/huggingface/download/<checkpoint relative to local_dir>/**/*.metadata``,
    whose first line is the commit. ``checkpoint`` may be a subfolder of the download root (GR00T's
    ``libero_spatial``). Only entries under the checkpoint's own relative path count, so a sibling
    checkpoint sharing the download root can neither lend its revision nor mask this one's.
    Mixed revisions return None: such a directory has no single identity to report. So do no entries,
    an empty revision line and an unreadable or undecodable metadata file: this runs after the
    evaluation, and an unknown revision must not discard its result.
    """
    path = Path(checkpoint).resolve()
    for root in (path, *path.parents):
        owned = root / ".cache" / "huggingface" / "download" / path.relative_to(root)
        if owned.is_dir():
            try:
                revisions = {meta.read_text().split("\n", 1)[0].strip() for meta in owned.rglob("*.metadata")}
            except (OSError, UnicodeDecodeError) as error:
                print(f"[libero-eval] checkpoint revision unknown: {type(error).__name__}: {error}", flush=True)
                return None
            return revisions.pop() if len(revisions) == 1 and "" not in revisions else None
    return None


def _manifest(profile: str) -> LiberoManifest:
    # The π0.5 fixed-episode profile is defined on shared_500 cases; see ``LiberoConfig``.
    fixed = execution_protocol(SUITE, profile).fixed_episode
    return fixed_manifest("eval", SUITE, SHARED_PROFILE if fixed else LEGACY_EVAL_PROFILE)


def _select_cases(
    manifest: LiberoManifest,
    *,
    task_ids: Sequence[int] | None,
    limit: int,
    init_state_ids: Sequence[int] | None = None,
) -> list[LiberoCase]:
    """Filter task/initial-state IDs, then take the first ``limit`` cases in manifest order.

    Raises before any model or simulator starts: a task id absent from the manifest would otherwise
    silently shrink the run, and an empty selection only fails after the expensive startup.
    """
    if limit < 0:
        raise ValueError(f"--cases must be nonnegative, got {limit}")
    cases = sorted(manifest.cases, key=lambda case: (case.init_state_id, case.task_id))
    if task_ids:
        known = {case.task_id for case in cases}
        unknown = sorted(set(task_ids) - known)
        if unknown:
            raise ValueError(
                f"--task-ids {unknown} are not in the {manifest.profile} manifest (task ids {sorted(known)})"
            )
        cases = [case for case in cases if case.task_id in set(task_ids)]
    if init_state_ids:
        known = {case.init_state_id for case in cases}
        unknown = sorted(set(init_state_ids) - known)
        if unknown:
            raise ValueError(f"--init-state-ids {unknown} are not in the selected manifest cases")
        cases = [case for case in cases if case.init_state_id in set(init_state_ids)]
    if limit:
        cases = cases[:limit]
    if not cases:
        raise ValueError(f"the selection leaves no cases in the {manifest.profile} manifest")
    return cases


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--model", choices=("pi05", "gr00t"), required=True)
    ap.add_argument("--checkpoint", required=True, help="local checkpoint directory")
    ap.add_argument("--tokenizer", default="", help="pi05 only: the PaliGemma SentencePiece model")
    ap.add_argument("--norm-stats", default="", help="pi05 only: norm_stats.json")
    ap.add_argument("--sim-python", required=True, help="interpreter with LIBERO_RUNTIME installed")
    ap.add_argument("--cases", type=int, default=3, help="first N manifest cases; 0 runs the complete manifest")
    ap.add_argument(
        "--task-ids", type=int, nargs="+", default=None, help="restrict to these task ids; a subset run like --cases"
    )
    ap.add_argument("--init-state-ids", type=int, nargs="+", default=None, help="restrict to these initial state ids")
    ap.add_argument("--denoise-steps", type=int, default=None, help="pi05 only: override Pi05ModelConfig.denoise_steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", required=True, help="directory for evaluation/step_000000.json")
    args = ap.parse_args(argv)

    profile = PI05_SPATIAL_EXECUTION_PROFILE if args.model == "pi05" else DEFAULT_EXECUTION_PROFILE
    protocol = execution_protocol(SUITE, profile)
    manifest = _manifest(profile)
    try:
        cases = _select_cases(manifest, task_ids=args.task_ids, init_state_ids=args.init_state_ids, limit=args.cases)
    except ValueError as error:
        ap.error(str(error))

    from cosmos_framework.posttrain.control.validation.rollout import episode_metrics
    from cosmos_framework.posttrain.embodied.sims.libero.adapter import LiberoEnvironment, validated_episodes
    from cosmos_framework.posttrain.embodied.sims.libero.config import LiberoConfig
    from cosmos_framework.posttrain.roles.env.ppo_window import build_window_gateway

    subset = bool(args.cases or args.task_ids or args.init_state_ids)
    environment = LiberoEnvironment(
        LiberoConfig(
            suite=SUITE,
            execution_horizon=protocol.execution_horizon,
            max_episode_steps=protocol.max_episode_steps,
            eval_profile=manifest.profile,
            sim_python=args.sim_python,
            execution_profile=profile,
        )
    )
    if args.denoise_steps is not None and args.model != "pi05":
        ap.error("--denoise-steps applies to --model pi05 only")
    case_rows = [{"task_id": case.task_id, "init_state_id": case.init_state_id, "suite": case.suite} for case in cases]
    print(
        f"[libero-eval] {args.model} profile={profile} horizon={protocol.execution_horizon} "
        f"max_steps={protocol.max_episode_steps} decisions={environment.evaluation_decisions} "
        f"cases={len(case_rows)}/{len(manifest.cases)} ({manifest.profile})",
        flush=True,
    )

    rollout = (_pi05 if args.model == "pi05" else _gr00t)(args)
    info = rollout.describe()
    if (info.action_dim, info.horizon) != (environment.action_dim, environment.execution_horizon):
        raise ValueError(
            f"rollout emits [{info.horizon},{info.action_dim}], LIBERO executes "
            f"[{environment.execution_horizon},{environment.action_dim}]"
        )
    gateway = build_window_gateway(environment, replica=0, n_lanes=1, seed=args.seed, evaluation=True)
    started = time.monotonic()
    try:
        shard = gateway.run_evaluation(
            policy=EvaluationRollout(rollout, version=VERSION, seed_for=environment.evaluation_seed),
            cases=case_rows,
            version=VERSION,
            seed=args.seed,
            decisions=environment.evaluation_decisions,
        )
    finally:
        gateway.close()
    wall_s = time.monotonic() - started
    if shard["policy_version"] != VERSION or shard["training_session_unchanged"] is not True:
        raise RuntimeError("evaluation changed collection state or used a different publication")

    episodes = validated_episodes(shard["episodes"], manifest, execution_profile=profile, require_complete=not subset)
    metrics = episode_metrics(episodes)
    result = {
        "publication_version": VERSION,
        "manifest": manifest.digest,
        "complete_manifest": not subset,
        "task_ids": args.task_ids,
        "init_state_ids": args.init_state_ids,
        "denoise_steps": args.denoise_steps,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "checkpoint_revision": _checkpoint_revision(args.checkpoint),
        "provenance": collect_provenance(),
        "execution_profile": profile,
        "protocol": protocol.identity(),
        "environment": environment.identity(),
        "rollout": {"name": info.name, "action_dim": info.action_dim, "horizon": rollout.describe().horizon},
        "wall_s": wall_s,
        "metrics": metrics,
        "episodes": [dict(row.details) for row in episodes],
    }
    directory = Path(args.output) / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "step_000000.json").write_text(json.dumps(result, indent=2, sort_keys=True, default=str))

    for row in episodes:
        print(f"[libero-eval]   {row.case_id}  success={row.success} steps={row.steps} return={row.reward:.3f}")
    print(f"[libero-eval] metrics {json.dumps(metrics, sort_keys=True)}")
    print(
        f"[libero-eval] code {result['provenance'].get('git_commit')} dirty={result['provenance'].get('git_dirty')} "
        f"checkpoint_revision={result['checkpoint_revision']}"
    )
    print(f"[libero-eval] wall={wall_s:.1f}s wrote {directory / 'step_000000.json'} pid={os.getpid()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
