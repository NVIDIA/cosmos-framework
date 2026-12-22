# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Command line: ``python -m cosmos_framework.tools.tokenizer.radar.cluster_score``.

``run`` (default) scores arms on a backend and writes ``summary.json`` / ``summary.md`` under ``--out-root``.
``unit`` and ``headline`` are the single phases a Slurm job runs; they are the same code ``--backend local`` runs in
one process.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from cosmos_framework.tools.tokenizer.radar.cluster_score import merge, publish
from cosmos_framework.tools.tokenizer.radar.cluster_score.backends import (
    Backend,
    BackendUnavailable,
    parse_free_nodes_output,
    select_backend,
)
from cosmos_framework.tools.tokenizer.radar.cluster_score.slurm import (
    JobSpec,
    Scheduler,
    SlurmSettings,
    render_sbatch,
    time_limit_seconds,
)
from cosmos_framework.tools.tokenizer.radar.cluster_score.spec import (
    Plan,
    Unit,
    build_plan,
    decode_argv,
    decoded_dir,
    load_spec_file,
    pair_key,
)


def _phases() -> Any:
    """The scoring phases, imported on first use: they pull in the numerical scoring stack (numpy, scipy, torch), which a
    login node that only renders and submits the Slurm jobs does not have."""
    from cosmos_framework.tools.tokenizer.radar.cluster_score import phases

    return phases


def _add_plan_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", type=Path, help="JSON file with arms and pairs (see spec.py)")
    p.add_argument(
        "--arm", action="append", default=[], metavar="NAME=DIR", help="an arm's dump dir; NAME may be ARM@SENSOR"
    )
    p.add_argument(
        "--pair", action="append", default=[], metavar="A:B", help="compare A with control B (per shared sensor)"
    )


def _decode_command(value: str) -> str:
    """``--decode-command`` as given. An explicitly empty value is an error: it must not pass for an omitted option
    (``None``), which means "no decode", because the rest of the run tests the command by truthiness."""
    if value == "":
        raise argparse.ArgumentTypeError("is empty: it names no program to run (leave the option out to skip decoding)")
    return value


MOTION_CACHE_HELP = (
    "directory of one fitted ceiling motion per clip (dit_headline_counts --motion-cache), given to every arm's "
    "counts so all arms are scored against the same motions, as the official scorer does; prepare it from the plain-map arms (an empty "
    "directory is filled by whichever arm gets there first). Without it each arm's ceiling is fitted from its own "
    "control raster and the summary says the arms were not given the same cache"
)


SENSOR_VELOCITY_GATE_HELP = (
    "the Doppler gate follows the radar's fitted sensor velocity (dit_headline_counts --sensor-velocity-gate, the "
    "default, which needs --motion-cache); --no-sensor-velocity-gate reads the ego speed along the boresight instead "
    "(the pre-2026-11-23 definition) and keeps --motion-cache optional. The same setting goes to every arm"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="score arms on a backend")
    _add_plan_args(run)
    run.add_argument(
        "--manifest", type=Path, required=True, help="fixed-clip manifest JSON (clips and their radar history)"
    )
    run.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="the results; they replace an earlier run's only when the new run has succeeded (shared filesystem on a "
        "cluster, same filesystem as its parent folder)",
    )
    run.add_argument(
        "--backend",
        type=Backend,
        choices=list(Backend),
        default=Backend.LOCAL,
        metavar="{" + ",".join(b.value for b in Backend) + "}",
    )
    run.add_argument(
        "--decode-command",
        type=_decode_command,
        help="calibrated re-decode per unit; placeholders {arm} {sensor} {dump_dir} {out_dir}",
    )
    run.add_argument("--workers", type=int, default=8, help="dumps scored in parallel per unit (local backend)")
    run.add_argument("--motion-cache", type=Path, help=MOTION_CACHE_HELP)
    run.add_argument(
        "--sensor-velocity-gate", action=argparse.BooleanOptionalAction, default=None, help=SENSOR_VELOCITY_GATE_HELP
    )
    run.add_argument("--reps", type=int, default=2000, help="bootstrap repetitions")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--dry-run", action="store_true", help="validate and render the jobs, submit nothing, run nothing")
    run.add_argument("--wait", action=argparse.BooleanOptionalAction, default=True, help="wait for the Slurm jobs")
    run.add_argument("--poll-seconds", type=float, default=30.0)
    run.add_argument(
        "--wait-timeout-hours",
        type=float,
        help="stop waiting (the jobs keep running) after this long; default: one --time-limit per phase of the chain "
        "(decode, counts, headline) plus 2 h of queue time",
    )
    slurm = run.add_argument_group("training-cluster settings")
    slurm.add_argument("--partition", help="CPU partition (counts, headline)")
    slurm.add_argument("--gpu-partition", help="GPU partition (decode; needs --decode-command)")
    slurm.add_argument("--account")
    slurm.add_argument("--qos")
    slurm.add_argument("--time-limit", default="04:00:00")
    slurm.add_argument("--cpus", type=int, default=16)
    slurm.add_argument("--gpus", type=int, default=4)
    slurm.add_argument("--repo-root", help="cosmos-framework checkout as the job sees it")
    slurm.add_argument("--python", default="python3")
    slurm.add_argument("--container-image")
    slurm.add_argument("--container-mounts")
    slurm.add_argument("--job-prefix", default="radar_kpi_score")
    slurm.add_argument(
        "--extra-sbatch", action="append", default=[], help="raw sbatch option, e.g. --wckey=p1 (repeatable)"
    )
    slurm.add_argument("--ssh-host", help="submit via ssh HOST (login node)")
    slurm.add_argument("--node-cap-command", help="shell command run before each submission; non-zero exit refuses it")
    slurm.add_argument("--free-nodes-command", help="shell command printing free nodes, for --backend auto")

    unit = sub.add_parser("unit", help="one phase of one unit (what a Slurm job runs)")
    unit.add_argument("--plan", type=Path, required=True)
    unit.add_argument("--unit", required=True)
    unit.add_argument("--phase", choices=["decode", "counts"], required=True)
    unit.add_argument("--out-root", type=Path, required=True)
    unit.add_argument("--decode-command", type=_decode_command)
    unit.add_argument("--workers", type=int, default=8)
    unit.add_argument("--motion-cache", type=Path, help=MOTION_CACHE_HELP)
    unit.add_argument(
        "--sensor-velocity-gate", action=argparse.BooleanOptionalAction, default=None, help=SENSOR_VELOCITY_GATE_HELP
    )
    unit.add_argument(
        "--no-write-under",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="a directory the motion cache must not write into, through a link in the cache (the published --out-root)",
    )

    head = sub.add_parser("headline", help="headline, pairs and summary of a run (what the last Slurm job runs)")
    head.add_argument("--plan", type=Path, required=True)
    head.add_argument("--out-root", type=Path, required=True)
    head.add_argument("--manifest", type=Path, required=True)
    head.add_argument("--reps", type=int, default=2000)
    head.add_argument("--seed", type=int, default=0)
    head.add_argument(
        "--publish-to",
        type=Path,
        help="once the summary is written and valid, swap this run's --out-root in as this directory (see publish.py)",
    )
    return parser


def _plan_from_args(args: argparse.Namespace) -> Plan:
    arms, pairs = list(args.arm), list(args.pair)
    if args.spec:
        spec_arms, spec_pairs = load_spec_file(args.spec)
        arms, pairs = spec_arms + arms, spec_pairs + pairs
    return build_plan(arms, pairs)


def _settings(args: argparse.Namespace) -> SlurmSettings:
    required = ["partition", "account", "repo_root"] + (["gpu_partition"] if args.decode_command else [])
    missing = [f"--{n}" for n in required if not getattr(args, n)]
    if missing:
        raise SystemExit(f"--backend training-cluster needs {', '.join(m.replace('_', '-') for m in missing)}")
    if not args.repo_root.startswith("/"):
        raise SystemExit(
            "--repo-root must be an absolute path as the job sees it (a relative one would be read on the login node)"
        )
    if any(c.isspace() for c in str(args.out_root)):
        raise SystemExit(
            f"--out-root {args.out_root} has whitespace, which Slurm cannot take in the #SBATCH --output path"
        )
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.job_prefix):
        raise SystemExit(f"--job-prefix {args.job_prefix!r} may only hold letters, digits, '_', '.' and '-'")
    try:
        time_limit_seconds(args.time_limit)
    except ValueError as e:
        raise SystemExit(f"--time-limit: {e}") from e
    return SlurmSettings(
        partition=args.partition,
        account=args.account,
        repo_root=args.repo_root,
        gpu_partition=args.gpu_partition,
        qos=args.qos,
        time_limit=args.time_limit,
        cpus=args.cpus,
        gpus=args.gpus,
        python=args.python,
        container_image=args.container_image,
        container_mounts=args.container_mounts,
        job_prefix=args.job_prefix,
        extra_sbatch=tuple(args.extra_sbatch),
        ssh_host=args.ssh_host,
        node_cap_command=args.node_cap_command,
    )


def cluster_jobs(plan: Plan, args: argparse.Namespace, settings: SlurmSettings) -> list[JobSpec]:
    """Per unit a decode job (GPU, only with ``--decode-command``) then a counts job; one headline job after all of them.

    The jobs write under ``args.out_root`` (the run's own directory); the headline job then publishes it as
    ``args.publish_to`` (see :mod:`publish`), so a run that never reaches that step changes nothing there.

    ``after`` holds unit indices here; :func:`submit_jobs` turns them into Slurm job ids.
    """
    plan_path = str(args.out_root / "plan.json")
    jobs: list[JobSpec] = []
    counts_idx: list[int] = []
    for unit in plan.units:
        common = ["unit", "--plan", plan_path, "--unit", unit.name, "--out-root", str(args.out_root)]
        deps: tuple[str, ...] = ()
        if args.decode_command:
            jobs.append(
                JobSpec(
                    f"{settings.job_prefix}_{unit.name}_decode",
                    "decode",
                    (*common, "--phase", "decode", "--decode-command", args.decode_command),
                    gpu=True,
                )
            )
            deps = (str(len(jobs) - 1),)
        counts = [*common, "--phase", "counts", "--workers", str(settings.cpus)]
        if args.motion_cache:
            counts += ["--motion-cache", str(args.motion_cache)]
            if args.publish_to:
                counts += ["--no-write-under", str(args.publish_to)]
        if args.sensor_velocity_gate is not None:
            counts.append("--sensor-velocity-gate" if args.sensor_velocity_gate else "--no-sensor-velocity-gate")
        if args.decode_command:
            counts += ["--decode-command", args.decode_command]
        jobs.append(JobSpec(f"{settings.job_prefix}_{unit.name}_counts", "counts", tuple(counts), after=deps))
        counts_idx.append(len(jobs) - 1)
    headline = [
        "headline",
        "--plan",
        plan_path,
        "--out-root",
        str(args.out_root),
        "--manifest",
        str(args.manifest),
        "--reps",
        str(args.reps),
        "--seed",
        str(args.seed),
    ]
    if args.publish_to:
        headline += ["--publish-to", str(args.publish_to)]
    jobs.append(
        JobSpec(f"{settings.job_prefix}_headline", "headline", tuple(headline), after=tuple(str(i) for i in counts_idx))
    )
    return jobs


def submit_jobs(
    jobs: Sequence[JobSpec],
    settings: SlurmSettings,
    out_root: Path,
    scheduler: Scheduler | None,
    dry_run: bool,
    preview_dir: Path | None = None,
    ledger: Path | None = None,
) -> dict[str, str]:
    """Render every job to ``out_root/jobs`` (``out_root`` is the run's own directory); unless ``dry_run`` submit them in order. Returns {job name: Slurm id}.

    The ids of the accepted jobs are recorded in ``ledger`` (default ``out_root/jobs/submitted.json``). The headline job
    moves ``out_root`` when it publishes, and it can finish before this function has recorded that Slurm accepted it, so
    :func:`cmd_run` gives a ledger outside the run directory.

    A dry run renders into ``preview_dir`` (a fresh directory the caller made) and creates nothing under ``out_root``:
    a preview must not write through a link or replace a file that is already there.
    """
    log_dir = out_root / "logs"  # in a preview this is only the path the script text names
    if dry_run:
        assert preview_dir is not None, "a dry run needs a preview directory"
        jobs_dir = preview_dir
    else:
        jobs_dir = out_root / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    ids: dict[int, str] = {}
    out: dict[str, str] = {}
    try:
        for index, job in enumerate(jobs):
            script = jobs_dir / f"{job.name}.sbatch"
            script.write_text(render_sbatch(job, settings, log_dir))
            if dry_run:
                out[job.name] = "dry-run"
                continue
            assert scheduler is not None
            resolved = JobSpec(job.name, job.phase, job.argv, job.gpu, tuple(ids[int(i)] for i in job.after))
            ids[index] = scheduler.submit(resolved, script)
            out[job.name] = ids[index]
            # Slurm has accepted the job: if recording its id fails (disk full), the handler below still knows it.
            _record_submitted(ledger or jobs_dir / SUBMITTED, out)
    except BaseException:
        if out and not dry_run:
            # a chain without its headline job can never publish its results: cancel exactly what this call submitted,
            # and log the ids in case that fails too
            assert scheduler is not None
            print(
                f"submission or recording failed; cancelling the jobs already submitted: {json.dumps(out)}",
                file=sys.stderr,
            )
            scheduler.cancel(list(out.values()))
        raise
    return out


SUBMITTED = "submitted.json"  # the default ledger name, under <run dir>/jobs


def _record_submitted(ledger: Path, ids: dict[str, str]) -> None:
    merge.write_text_atomic(ledger, json.dumps(ids, indent=1))


def _run_local(plan: Plan, args: argparse.Namespace) -> None:
    for unit in plan.units:
        if args.decode_command:
            _phases().run_decode(unit, args.out_root, args.decode_command)
        _phases().run_counts(
            unit,
            args.out_root,
            args.workers,
            args.decode_command,
            args.motion_cache,
            [args.publish_to],
            args.sensor_velocity_gate,
        )
    _phases().run_headline(plan, args.out_root, args.manifest, reps=args.reps, seed=args.seed)
    merge.write_summary(args.out_root)


def _free_nodes(args: argparse.Namespace) -> dict[Backend, Callable[[], int]]:
    if not args.free_nodes_command:
        return {}
    needed = ["partition", "account", "repo_root"] + (["gpu_partition"] if args.decode_command else [])
    if not all(getattr(args, n) for n in needed):
        print(
            f"--free-nodes-command ignored: {', '.join('--' + n.replace('_', '-') for n in needed)} are not all given",
            file=sys.stderr,
        )
        return {}

    def probe() -> int:
        try:
            # Like the node-cap command and sbatch, the probe runs on the login host when there is one.
            argv = ["ssh", "-o", "BatchMode=yes", args.ssh_host, "bash", "-s"] if args.ssh_host else ["bash", "-s"]
            out = subprocess.run(
                argv, input=f"{args.free_nodes_command}\n", capture_output=True, text=True, check=False, timeout=60
            )
        except subprocess.TimeoutExpired:
            print("--free-nodes-command timed out after 60 s: counted as no free nodes", file=sys.stderr)
            return 0
        if out.returncode != 0:
            print(f"--free-nodes-command exited {out.returncode}: counted as no free nodes", file=sys.stderr)
            return 0
        return parse_free_nodes_output(out.stdout)

    return {Backend.TRAINING_CLUSTER: probe}


CALIBRATION_MODULE = (
    "cosmos_framework.evaluation.tokenizer.radar.calibration"  # not imported: needs numpy
)
MANIFEST_HISTORY_FIELD = "camera_condition_latents"  # dit_headline_kpi.HISTORY_FIELD (not imported: needs numpy)


def _absolute(path: Path) -> Path:
    """``path`` made absolute against the current directory (symlinks kept: they may be what the jobs see)."""
    return Path(os.path.abspath(path.expanduser()))


def _node_only_inputs(args: argparse.Namespace, plan: Plan, backend: Backend) -> list[str]:
    """Inputs of a cluster run that cannot be seen from here (they may exist only on the nodes), so they are unchecked."""
    if backend is Backend.LOCAL:
        return []
    missing = [f"--manifest {args.manifest}"] if not args.manifest.exists() else []
    if args.motion_cache and not args.motion_cache.exists():
        missing.append(f"--motion-cache {args.motion_cache}")
    return missing + [f"dump directory {u.dump_dir} of {u.name}" for u in plan.units if not u.dump_dir.is_dir()]


def _check_manifest_readable(manifest: Path, backend: Backend) -> None:
    """Refuse a manifest the headline phase cannot read, up front instead of after hours of scoring (the headline phase needs it last).

    Mirrors what ``dit_headline_kpi.load_history`` reads (``entries[*].key`` and the history field, keys of the shape
    ``<drive>_<start>_<end>``) without importing it: this runs on a login node that has no numerical stack.
    """
    if not manifest.exists():
        if backend is Backend.LOCAL:  # on a cluster the file may only be visible to the nodes
            raise FileNotFoundError(f"--manifest {manifest} does not exist")
        return
    try:
        entries = json.loads(manifest.read_text())["entries"]
        if not isinstance(entries, list) or not entries:
            raise ValueError("'entries' must be a non-empty list")
        for entry in entries:
            key = entry["key"]
            int(entry[MANIFEST_HISTORY_FIELD])
            parts = key.split("_") if isinstance(key, str) else []
            if len(parts) < 3 or not all(parts):
                raise ValueError(f"clip key {key!r} does not have the shape '<drive>_<start>_<end>'")
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"--manifest {manifest} is not a fixed-clip manifest the headline can read: {e!r}") from e


def _sensor_velocity_gate(args: argparse.Namespace) -> bool:
    """The gate the counts jobs will use: the flag when given, else the shared default the counts writer also reads.

    The shared default (``calibration.SENSOR_VELOCITY_GATE``) is read without importing ``calibration``, which needs
    numpy: a submission host without the numerical stack must still reach the clear missing-cache message and the
    opt-out. If calibration is already loaded in this process its (possibly overridden) value is used; otherwise the
    constant is read from its source file. The counts job re-reads the real value on the compute node.
    """
    if args.sensor_velocity_gate is not None:
        return bool(args.sensor_velocity_gate)
    module = sys.modules.get(CALIBRATION_MODULE)
    if module is not None:
        return bool(module.SENSOR_VELOCITY_GATE)
    source = Path(__file__).resolve().parents[4] / "evaluation" / "tokenizer" / "radar" / "calibration.py"
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SENSOR_VELOCITY_GATE" for t in node.targets
        ):
            return bool(ast.literal_eval(node.value))
    raise SystemExit(
        f"cannot find SENSOR_VELOCITY_GATE in {source}; pass --sensor-velocity-gate or --no-sensor-velocity-gate"
    )


def _check_inputs(args: argparse.Namespace, plan: Plan, backend: Backend) -> None:
    """Refuse a run that cannot succeed, with a clear message and before any job runs.

    Nothing is deleted before a run has succeeded, so none of this protects earlier results; it only fails early
    instead of after hours of scoring.
    """
    publish.check_out_root(args.out_root)
    if not args.motion_cache and _sensor_velocity_gate(args):
        # the sensor-velocity gate needs one motion cache for every arm, and dit_headline_counts would stop each unit's
        # counts without one
        raise SystemExit(
            "--motion-cache is required with the sensor-velocity gate (the default): pass one cache directory for all "
            "arms, or use --no-sensor-velocity-gate to reproduce the pre-2026-11-23 numbers without one"
        )
    if backend is Backend.LOCAL:
        for unit in plan.units:
            if not unit.dump_dir.is_dir():
                raise FileNotFoundError(f"{unit.name}: dump directory {unit.dump_dir} does not exist")
    if args.motion_cache and args.motion_cache.resolve().is_relative_to(args.out_root.resolve()):
        # a cache miss writes into the cache: that would change the old results before the new run has succeeded
        raise SystemExit(f"--motion-cache {args.motion_cache} is inside --out-root; use a folder outside it")
    if args.motion_cache and os.path.lexists(args.motion_cache):
        try:
            os.scandir(args.motion_cache).close()
        except OSError as e:
            raise SystemExit(
                f"--motion-cache {args.motion_cache} cannot be read as a folder of per-clip motions: {e}"
            ) from e
    _check_manifest_readable(args.manifest, backend)
    if args.decode_command:
        for unit in plan.units:
            decode_argv(args.decode_command, unit, decoded_dir(args.out_root, unit))


def _publish(run_dir: Path, final_root: Path, plan: Plan) -> None:
    """Check the run's summary, then swap ``run_dir`` in as ``final_root``; raises (changing nothing) when it is not valid."""
    pair_keys = [pair_key(a, b) for a, b in plan.pairs]
    merge.validate_summary(run_dir, [u.name for u in plan.units], pair_keys)
    kept = publish.publish(run_dir, final_root)
    print(
        f"published {run_dir.name} as {final_root}"
        + (f"; the results it replaced: {final_root / publish.ARCHIVE}" if kept else "")
    )


def cmd_run(args: argparse.Namespace) -> int:
    # The jobs run from --repo-root on another host, so every path they get must not depend on this working directory.
    args.out_root, args.manifest = _absolute(args.out_root), _absolute(args.manifest)
    if args.out_root.is_symlink():
        args.out_root = Path(os.path.realpath(args.out_root))  # the swap replaces the directory, not the link to it
    if args.motion_cache:
        args.motion_cache = _absolute(args.motion_cache)
    plan = _plan_from_args(args)
    plan = Plan(tuple(Unit(u.arm, u.sensor, _absolute(u.dump_dir)) for u in plan.units), plan.pairs)
    try:
        backend = select_backend(args.backend, _free_nodes(args))
    except BackendUnavailable as e:
        print(e, file=sys.stderr)
        return 2
    settings = _settings(args) if backend is not Backend.LOCAL else None  # validate before creating anything
    _check_inputs(args, plan, backend)
    unchecked = _node_only_inputs(args, plan, backend)
    if unchecked:
        print(f"not visible from here, so only checked by the jobs: {'; '.join(unchecked)}", file=sys.stderr)
    # Everything is scored in a fresh directory next to --out-root and swapped in at the end (publish.py); --out-root
    # itself is not touched until then. A dry run creates nothing at all: not --out-root, not the run directory.
    final_root, run_id = args.out_root, publish.new_run_id()
    preview_dir: Path | None = None
    if args.dry_run:
        args.out_root = publish.run_dir_for(final_root, run_id)  # only the path the rendered scripts name
        preview_dir = Path(tempfile.mkdtemp(prefix="cluster_score_preview_"))
        merge.write_text_atomic(preview_dir / "plan.json", json.dumps(plan.to_json(), indent=1))
    else:
        args.out_root = publish.create_run_dir(final_root, run_id)
        merge.write_text_atomic(args.out_root / "plan.json", json.dumps(plan.to_json(), indent=1))
    args.publish_to = final_root
    print(f"backend: {backend.value}; {len(plan.units)} units, {len(plan.pairs)} pairs")
    if args.dry_run and backend is Backend.LOCAL:
        for unit in plan.units:
            print(f"would score {unit.name} from {_phases().source_dir(args.out_root, unit, args.decode_command)}")
        return 0
    kept = f"{args.out_root} keeps the files of this run for debugging; {final_root} is as it was"
    start = time.monotonic()
    try:
        if backend is Backend.LOCAL:
            _run_local(plan, args)
            _publish(args.out_root, final_root, plan)
        else:
            assert settings is not None
            jobs = cluster_jobs(plan, args, settings)
            scheduler = None if args.dry_run else Scheduler(settings)
            ids = submit_jobs(
                jobs,
                settings,
                args.out_root,
                scheduler,
                args.dry_run,
                preview_dir,
                publish.ledger_for(final_root, run_id),
            )
            print(json.dumps(ids, indent=1))
            if args.dry_run:
                print(
                    f"rendered {len(jobs)} job scripts under {preview_dir}; nothing submitted, nothing written under "
                    f"--out-root"
                )
                return 0
            assert scheduler is not None
            if not args.wait:
                print(
                    f"submitted {len(ids)} jobs writing under {args.out_root}; the headline job publishes them as "
                    f"{final_root} when it ends and the summary is valid"
                )
                return 0
            stages = 3 if args.decode_command else 2  # decode -> counts -> headline run one after the other
            timeout = (
                args.wait_timeout_hours * 3600
                if args.wait_timeout_hours is not None
                else stages * time_limit_seconds(settings.time_limit) + 2 * 3600
            )
            try:
                states = scheduler.wait(list(ids.values()), args.poll_seconds, timeout)
            except (TimeoutError, RuntimeError) as e:
                print(f"{e}; the jobs keep running: {json.dumps(ids)}; their results are published as {final_root} if "
                      f"the run succeeds, until then {final_root} is as it was", file=sys.stderr)  # fmt: skip
                return 1
            bad = {j: s for j, s in states.items() if s != "COMPLETED"}
            if bad:
                print(f"jobs did not complete: {bad}; {kept}", file=sys.stderr)
                return 1
    except BaseException:
        print(kept, file=sys.stderr)
        raise
    print(f"done in {time.monotonic() - start:.0f} s; summary under {final_root}")
    return 0


def cmd_unit(args: argparse.Namespace) -> int:
    plan = Plan.from_json(json.loads(args.plan.read_text()))
    unit = plan.unit(args.unit)
    if args.phase == "decode":
        _phases().run_decode(unit, args.out_root, args.decode_command)
    else:
        _phases().run_counts(
            unit,
            args.out_root,
            args.workers,
            args.decode_command,
            args.motion_cache,
            args.no_write_under,
            args.sensor_velocity_gate,
        )
    return 0


def cmd_headline(args: argparse.Namespace) -> int:
    plan = Plan.from_json(json.loads(args.plan.read_text()))
    _phases().run_headline(plan, args.out_root, args.manifest, reps=args.reps, seed=args.seed)
    merge.write_summary(args.out_root)
    if args.publish_to:
        _publish(args.out_root, _absolute(args.publish_to), plan)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in {"run", "unit", "headline", "-h", "--help"}:
        argv = ["run", *argv]
    args = build_parser().parse_args(argv)
    return {"run": cmd_run, "unit": cmd_unit, "headline": cmd_headline}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
