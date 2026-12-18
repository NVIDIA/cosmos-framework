# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Regression tests for the recipe's data, evaluation and summary scripts (CPU only, no model, no network).

Run from the skill directory in the cosmos-framework environment: ``python -m pytest tests/`` (the
repository's pytest configuration collects ``*_test.py``). The converter tests need numpy, pandas and
Pillow; the evaluation tests need bash and python3.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[1]
SCRIPTS = SKILL / "scripts"

pytestmark = [pytest.mark.CPU, pytest.mark.L0]


# --- convert_suturebot_to_lerobot.py: input and output roots must not overlap -------------------------


def _raw_tissue(root: Path) -> Path:
    """A raw tissue_1 with one episode CSV; returns the CSV path."""
    csv = root / "tissue_1" / "1_needle_pickup" / "episode_0" / "ee_csv.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text("psm1_pose.position.x\n0.0\n")
    return csv


def _convert(raw: Path, out: Path) -> subprocess.CompletedProcess:
    for module in ("numpy", "pandas", "PIL"):
        pytest.importorskip(module)
    cmd = [sys.executable, str(SCRIPTS / "convert_suturebot_to_lerobot.py"), "--raw-root", str(raw), "--out-root",
           str(out), "--tissues", "1"]  # fmt: skip
    return subprocess.run(cmd, capture_output=True, text=True)


@pytest.mark.parametrize("layout", ["same", "symlink", "out_inside_raw", "raw_inside_out"])
def test_converter_refuses_overlapping_roots_and_keeps_raw_data(tmp_path: Path, layout: str) -> None:
    if layout == "raw_inside_out":
        out = tmp_path / "data"
        raw = out / "raw"
    else:
        raw = tmp_path / "raw"
        out = {"same": raw, "symlink": tmp_path / "alias", "out_inside_raw": raw / "converted"}[layout]
    csv = _raw_tissue(raw)
    if layout == "symlink":
        out.symlink_to(raw, target_is_directory=True)
    before = csv.read_text()

    result = _convert(raw, out)

    assert result.returncode != 0
    assert "overlap; use separate, non-nested directories" in result.stderr
    assert csv.read_text() == before  # the raw recording survives


# --- summarize_results.py: refuse runs without paired samples ------------------------------------------


def _eval_run(root: Path, samples: dict[str, float]) -> Path:
    """An evaluate.sh-shaped output: <root>/test/seed_1/suturebot_test/forward_dynamics/<sample>/."""
    for name, psnr in samples.items():
        d = root / "test" / "seed_1" / "suturebot_test" / "forward_dynamics" / name
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"psnr": psnr}))
        (d / "sample_args.json").write_text(json.dumps({"prompt": "context. knot tying. The video is 2.0 seconds long."}))
    return root


def _summarize(tmp_path: Path, a: Path, b: Path) -> tuple[subprocess.CompletedProcess, Path]:
    out = tmp_path / "metrics.json"
    cmd = [sys.executable, str(SCRIPTS / "summarize_results.py"), "--reference", "base", "-o", str(out),
           "--run", f"base={a}", "--run", f"ft={b}"]  # fmt: skip
    return subprocess.run(cmd, capture_output=True, text=True), out


def test_summarize_fails_without_paired_samples(tmp_path: Path) -> None:
    a = _eval_run(tmp_path / "a", {"0": 25.0, "34": 26.0})
    b = _eval_run(tmp_path / "b", {"68": 27.0})

    result, out = _summarize(tmp_path, a, b)

    assert result.returncode != 0
    assert "share no" in result.stderr and "base: 2 samples" in result.stderr and "ft: 1 samples" in result.stderr
    assert not out.exists()


def test_summarize_keeps_partial_overlap(tmp_path: Path) -> None:
    a = _eval_run(tmp_path / "a", {"0": 25.0, "34": 26.0})
    b = _eval_run(tmp_path / "b", {"34": 27.5, "68": 27.0})

    result, out = _summarize(tmp_path, a, b)

    assert result.returncode == 0, result.stderr
    summary = json.loads(out.read_text())
    assert summary["paired_samples"] == 1
    assert summary["runs"]["ft"]["test"]["psnr"]["delta_vs_base"]["mean"] == pytest.approx(1.5)


# --- evaluate.sh: never mistake stale or pilot results for the requested evaluation --------------------

# Stands in for `python -m cosmos3_h_embodied.scripts.eval` (other `python -c` calls go to python3): records
# the call and writes what the pinned evaluator writes. It selects min(--dataset.num-samples, STUB_SPLIT_LEN)
# samples and creates a directory for each; the first STUB_SCORED of them (default: all) get a metrics.json
# (minus the metric STUB_DROP), and the aggregate counts the samples that have each metric.
_STUB_PYTHON = """#!/usr/bin/env bash
[[ "$1" == -c ]] && exec python3 "$@"
echo "$@" >> "$STUB_LOG"
out=""; n=0; family=""; metrics="psnr"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -o) out="$2"; shift;; --dataset.num-samples) n="$2"; shift;; --dataset.dataset) family="$2"; shift;;
        --full-metrics) metrics="psnr ssim lpips";;
    esac; shift
done
(( n > ${STUB_SPLIT_LEN:-100000} )) && n=$STUB_SPLIT_LEN
scored=${STUB_SCORED:-$n}
(( scored > n )) && scored=$n
entries=""; aggregate=""
for m in $metrics; do
    [[ "$m" == "${STUB_DROP:-}" ]] && continue
    entries+="${entries:+, }\\"$m\\": 27.0"
    aggregate+="${aggregate:+, }\\"$m\\": {\\"count\\": $scored, \\"mean\\": 27.0}"
done
for (( i = 0; i < n; i++ )); do
    d="$out/$family/forward_dynamics/$i"
    mkdir -p "$d"
    echo "{}" > "$d/sample_args.json"
    (( i < scored )) && echo "{\\"mode\\": \\"forward_dynamics\\", $entries}" > "$d/metrics.json"
done
echo "{\\"forward_dynamics\\": {$aggregate}}" > "$out/metrics_aggregate.json"
"""
_DEFAULT_NORMALIZER = "suturebot_backward_anchored_worldtrans_rot6d.json"


@pytest.fixture
def eval_env(tmp_path: Path) -> dict:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python"
    stub.write_text(_STUB_PYTHON)
    stub.chmod(0o755)
    ckpt = tmp_path / "ckpt" / "model"
    ckpt.mkdir(parents=True)
    (ckpt / ".metadata").write_bytes(b"dcp-metadata")
    (ckpt / "__0_0.distcp").write_bytes(b"weights-v1")
    (tmp_path / "data").mkdir()
    # A cosmos3_h_embodied with only the shipped SutureBot action statistics, which evaluate.sh digests.
    normalizers = tmp_path / "pkg" / "cosmos3_h_embodied" / "data" / "normalizers"
    normalizers.mkdir(parents=True)
    (normalizers.parents[1] / "__init__.py").write_text("")
    (normalizers / _DEFAULT_NORMALIZER).write_text('{"mean": [0.0]}')
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", OPENH_DATA_ROOT=str(tmp_path / "data"),
               PYTHONPATH=str(tmp_path / "pkg"), STUB_LOG=str(tmp_path / "calls.log"), SEEDS="1")  # fmt: skip
    for name in ("SUTUREBOT_NORMALIZER", "FULL_METRICS", "NUM_SAMPLES", "NPROC"):
        env.pop(name, None)
    return {"env": env, "ckpt": ckpt, "out": tmp_path / "eval", "log": tmp_path / "calls.log"}


def _evaluate(e: dict, ckpt: Path | None = None, **env) -> subprocess.CompletedProcess:
    cmd = ["bash", str(SCRIPTS / "evaluate.sh"), str(ckpt or e["ckpt"]), str(e["out"])]
    return subprocess.run(cmd, capture_output=True, text=True, env={**e["env"], **env})


def _calls(e: dict) -> int:
    return len(e["log"].read_text().splitlines()) if e["log"].exists() else 0


def _count(e: dict, split: str) -> int:
    agg = json.loads((e["out"] / split / "seed_1" / "metrics_aggregate.json").read_text())
    return agg["forward_dynamics"]["psnr"]["count"]


def test_evaluate_rejects_missing_checkpoint(eval_env: dict, tmp_path: Path) -> None:
    result = _evaluate(eval_env, ckpt=tmp_path / "does_not_exist")
    assert result.returncode != 0 and "not a DCP model directory" in result.stderr
    assert _calls(eval_env) == 0


def test_evaluate_refuses_results_without_manifest(eval_env: dict) -> None:
    stale = eval_env["out"] / "val" / "seed_1"
    stale.mkdir(parents=True)
    (stale / "metrics_aggregate.json").write_text('{"forward_dynamics": {"psnr": {"count": 1}}}')

    result = _evaluate(eval_env, NUM_SAMPLES="128")

    assert result.returncode != 0 and "without run_manifest.txt" in result.stderr
    assert _calls(eval_env) == 0


def test_evaluate_skips_only_a_matching_complete_run(eval_env: dict) -> None:
    pilot = _evaluate(eval_env, NUM_SAMPLES="1")
    assert pilot.returncode == 0, pilot.stderr
    assert _calls(eval_env) == 2 and _count(eval_env, "val") == 1 and _count(eval_env, "test") == 1

    same = _evaluate(eval_env, NUM_SAMPLES="1")
    assert same.returncode == 0 and same.stdout.count("skipping") == 2
    assert _calls(eval_env) == 2

    full = _evaluate(eval_env, NUM_SAMPLES="128", FULL_METRICS="1")
    assert full.returncode != 0 and "other settings" in full.stderr and "num_samples=128" in full.stderr
    assert _calls(eval_env) == 2 and _count(eval_env, "val") == 1  # the pilot is neither reused nor overwritten


def test_evaluate_refuses_a_checkpoint_rewritten_at_the_same_path(eval_env: dict) -> None:
    assert _evaluate(eval_env, NUM_SAMPLES="1").returncode == 0
    shard = eval_env["ckpt"] / "__0_0.distcp"
    shard.write_bytes(b"weights-v2, e.g. retrained into the same output root")
    os.utime(shard, ns=(shard.stat().st_atime_ns, shard.stat().st_mtime_ns + 10**9))

    result = _evaluate(eval_env, NUM_SAMPLES="1")

    assert result.returncode != 0 and "checkpoint_fingerprint" in result.stderr
    assert _calls(eval_env) == 2


def test_evaluate_refuses_a_normalizer_rewritten_at_the_same_path(eval_env: dict, tmp_path: Path) -> None:
    normalizer = tmp_path / "normalizer.json"
    normalizer.write_text('{"mean": [0.0]}')
    assert _evaluate(eval_env, NUM_SAMPLES="1", SUTUREBOT_NORMALIZER=str(normalizer)).returncode == 0
    normalizer.write_text('{"mean": [1.0]}')  # e.g. recomputed statistics written to the same file

    result = _evaluate(eval_env, NUM_SAMPLES="1", SUTUREBOT_NORMALIZER=str(normalizer))

    assert result.returncode != 0 and "other settings" in result.stderr and "normalizer_sha256" in result.stderr
    assert _calls(eval_env) == 2


def test_evaluate_refuses_a_missing_normalizer(eval_env: dict, tmp_path: Path) -> None:
    result = _evaluate(eval_env, SUTUREBOT_NORMALIZER=str(tmp_path / "does_not_exist.json"))
    assert result.returncode != 0 and "not found" in result.stderr
    assert _calls(eval_env) == 0


def _complete(e: dict, split: str) -> bool:
    return "complete=1" in (e["out"] / split / "seed_1" / "run_manifest.txt").read_text().splitlines()


def test_evaluate_neither_completes_nor_reuses_a_partial_aggregate(eval_env: dict) -> None:
    # 128 samples selected, one scored: the aggregate exists but covers one sample.
    partial = _evaluate(eval_env, NUM_SAMPLES="128", STUB_SCORED="1")
    assert partial.returncode != 0 and "127 of 128 selected samples have no psnr" in partial.stderr
    assert _calls(eval_env) == 1 and _count(eval_env, "val") == 1 and not _complete(eval_env, "val")

    retry = _evaluate(eval_env, NUM_SAMPLES="128", STUB_SCORED="1")
    assert retry.returncode != 0 and "skipping" not in retry.stdout
    assert _calls(eval_env) == 2

    # The same partial results marked complete, as the earlier script left them, are not reused either.
    with (eval_env["out"] / "val" / "seed_1" / "run_manifest.txt").open("a") as f:
        f.write("complete=1\n")
    full = _evaluate(eval_env, NUM_SAMPLES="128")
    assert full.returncode == 0, full.stderr
    assert "running it again" in full.stdout and "skipping" not in full.stdout
    assert _calls(eval_env) == 4 and _count(eval_env, "val") == 128 and _count(eval_env, "test") == 128
    assert _complete(eval_env, "val") and _complete(eval_env, "test")

    same = _evaluate(eval_env, NUM_SAMPLES="128")
    assert same.returncode == 0 and same.stdout.count("skipping") == 2
    assert _calls(eval_env) == 4


def test_evaluate_accepts_a_split_shorter_than_num_samples(eval_env: dict) -> None:
    short = _evaluate(eval_env, NUM_SAMPLES="128", STUB_SPLIT_LEN="5")
    assert short.returncode == 0, short.stderr
    assert "the split has 5 samples, fewer than the 128 requested" in short.stdout
    assert _count(eval_env, "val") == 5 and _complete(eval_env, "val")

    same = _evaluate(eval_env, NUM_SAMPLES="128", STUB_SPLIT_LEN="5")
    assert same.returncode == 0 and same.stdout.count("skipping") == 2
    assert _calls(eval_env) == 2


def test_evaluate_requires_every_requested_metric(eval_env: dict) -> None:
    result = _evaluate(eval_env, NUM_SAMPLES="4", FULL_METRICS="1", STUB_DROP="lpips")
    assert result.returncode != 0 and "4 of 4 selected samples have no lpips" in result.stderr
    assert not _complete(eval_env, "val")

    full = _evaluate(eval_env, NUM_SAMPLES="4", FULL_METRICS="1")
    assert full.returncode == 0, full.stderr
    assert _complete(eval_env, "val") and _complete(eval_env, "test")
