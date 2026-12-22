# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import pytest

from cosmos_framework.evaluation.tokenizer.radar import calibration as cal
from cosmos_framework.tools.tokenizer.radar.cluster_score import cli, merge, publish, slurm
from cosmos_framework.tools.tokenizer.radar.dit_headline_counts_test import _arm_dump
from cosmos_framework.tools.tokenizer.radar.score_dit_radar_test import _write_dump

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SEEDS = (1, 2, 3)


def _arm(root: Path, name: str, generated: str) -> Path:
    for seed in SEEDS:
        _write_dump(root / name / f"s{seed}_radar_kpi.npz", seed=seed, generated=generated)
    return root / name


@pytest.fixture
def dumps(tmp_path: Path) -> dict[str, Path]:
    out = {"a": _arm(tmp_path, "a", "real"), "b": _arm(tmp_path, "b", "noise")}
    out["manifest"] = tmp_path / "manifest.json"
    out["manifest"].write_text(
        json.dumps({"entries": [{"key": f"drive{s}_0_1", "camera_condition_latents": 0} for s in SEEDS]})
    )
    return out


def _args(dumps: dict[str, Path], out_root: Path, *extra: str) -> list[str]:
    # The sensor-velocity gate is the default since 2026-11-23 and needs a motion cache; a run given none is a run on
    # the pre-2026-11-23 ego-speed gate, so say so here instead of in every test.
    gate = [] if "--motion-cache" in extra or "--sensor-velocity-gate" in extra else ["--no-sensor-velocity-gate"]
    return ["--arm", f"a={dumps['a']}", "--arm", f"b={dumps['b']}", "--pair", "a:b", "--manifest", str(dumps["manifest"]),
            "--out-root", str(out_root), *gate, *extra]  # fmt: skip


def test_local_backend_scores_arms_and_pairs_end_to_end(dumps: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--backend", "local", "--workers", "1")) == 0
    assert len(list((out / "counts" / "a").rglob("*.json"))) == len(SEEDS)
    summary = json.loads((out / "summary.json").read_text())
    assert {r["unit"] for r in summary["arms"]} == {"a", "b"}
    assert [r["pair"] for r in summary["pairs"]] == ["a-vs-b"] * 3
    status = json.loads((out / "status" / "a.counts.json").read_text())
    assert status["count_files"] == len(SEEDS) and status["rc"] == 0 and status["seconds"] >= 0
    # three clips are far below the display floor, so no number is a result: the summary carries null, not a value
    assert all(r["headline"] is None for r in summary["arms"] if r["subset"] == "no_prefix")
    assert (out / "headline" / "headline.json").exists()


def test_the_unit_and_headline_phases_of_a_job_equal_the_local_run(dumps: dict[str, Path], tmp_path: Path) -> None:
    local, jobs = tmp_path / "local", tmp_path / "jobs"
    assert cli.main(_args(dumps, local, "--workers", "1")) == 0
    # what the Slurm jobs run, one phase at a time, from the plan file `run` wrote (a dry run writes none under --out-root)
    plan = local / "plan.json"
    for unit in ("a", "b"):
        assert (
            cli.main(
                [
                    "unit",
                    "--plan",
                    str(plan),
                    "--unit",
                    unit,
                    "--phase",
                    "counts",
                    "--out-root",
                    str(jobs),
                    "--workers",
                    "1",
                    "--no-sensor-velocity-gate",
                ]
            )
            == 0
        )
    assert (
        cli.main(["headline", "--plan", str(plan), "--out-root", str(jobs), "--manifest", str(dumps["manifest"])]) == 0
    )
    strip = lambda d: {k: v for k, v in d.items() if k != "headline_files"}  # noqa: E731
    assert strip(json.loads((jobs / "summary.json").read_text())) == strip(
        json.loads((local / "summary.json").read_text())
    )


def test_decode_command_output_is_what_gets_counted(dumps: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    decode = "cp -r {dump_dir}/. {out_dir}"
    assert cli.main(_args(dumps, out, "--decode-command", decode, "--workers", "1")) == 0
    assert (out / "decoded" / "a" / "s1_radar_kpi.npz").exists()
    assert json.loads((out / "status" / "a.counts.json").read_text())["dump_dir"] == "decoded/a"
    assert json.loads((out / "status" / "b.decode.json").read_text())["rc"] == 0


def test_a_decode_that_writes_nothing_fails_the_unit(dumps: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="wrote no"):
        cli.main(_args(dumps, tmp_path / "out", "--decode-command", "true {out_dir}"))
    with pytest.raises(ValueError, match="unknown placeholder"):
        cli.main(_args(dumps, tmp_path / "out2", "--decode-command", "echo {nope}"))


def test_missing_dump_dir_is_a_clear_error(dumps: dict[str, Path], tmp_path: Path) -> None:
    dumps["a"] = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        cli.main(_args(dumps, tmp_path / "out"))


def test_training_cluster_dry_run_renders_the_job_chain_and_submits_nothing(
    dumps: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise AssertionError("a dry run must not build a scheduler")

    monkeypatch.setattr(cli, "Scheduler", boom)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    out = tmp_path / "out"
    cluster = ["--backend", "training-cluster", "--dry-run", "--partition", "cpu", "--gpu-partition", "gpu", "--account", "acct",
              "--repo-root", "/shared/i4", "--decode-command", "decode {dump_dir} {out_dir}", "--job-prefix", "t"]  # fmt: skip
    assert cli.main(_args(dumps, out, *cluster)) == 0
    assert not out.exists()  # a preview writes nothing under --out-root
    (preview,) = (tmp_path / "tmp").glob("cluster_score_preview_*")
    names = sorted(p.name for p in preview.glob("*.sbatch"))
    assert names == [
        "t_a_counts.sbatch",
        "t_a_decode.sbatch",
        "t_b_counts.sbatch",
        "t_b_decode.sbatch",
        "t_headline.sbatch",
    ]
    assert "--gres=gpu:4" in (preview / "t_a_decode.sbatch").read_text()
    assert "--partition=cpu" in (preview / "t_headline.sbatch").read_text()


def test_training_cluster_submits_decode_then_counts_then_headline_in_dependency_order(
    dumps: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submitted: list[tuple[str, tuple[str, ...]]] = []

    class FakeScheduler:
        def __init__(self, settings: slurm.SlurmSettings) -> None:
            self.settings = settings

        def submit(self, job: slurm.JobSpec, script: Path) -> str:
            assert script.exists()
            submitted.append((job.name, job.after))
            return str(100 + len(submitted))

        def wait(self, ids: Sequence[str], poll: float, timeout: float) -> dict[str, str]:
            return {i: "COMPLETED" for i in ids}

    monkeypatch.setattr(cli, "Scheduler", FakeScheduler)
    cluster = ["--backend", "training-cluster", "--partition", "cpu", "--gpu-partition", "gpu", "--account", "acct",
              "--repo-root", "/r", "--decode-command", "decode", "--job-prefix", "t"]  # fmt: skip
    assert cli.main(_args(dumps, tmp_path / "out", *cluster)) == 0
    assert submitted == [
        ("t_a_decode", ()),
        ("t_a_counts", ("101",)),
        ("t_b_decode", ()),
        ("t_b_counts", ("103",)),
        ("t_headline", ("102", "104")),
    ]


def test_failed_cluster_job_fails_the_run(
    dumps: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Bad:
        def __init__(self, settings: slurm.SlurmSettings) -> None: ...
        def submit(self, job: slurm.JobSpec, script: Path) -> str:
            return "7"

        def wait(self, ids: Sequence[str], poll: float, timeout: float) -> dict[str, str]:
            return {"7": "FAILED"}

    monkeypatch.setattr(cli, "Scheduler", Bad)
    cluster = ["--backend", "training-cluster", "--partition", "cpu", "--account", "a", "--repo-root", "/r"]
    assert cli.main(_args(dumps, tmp_path / "out", *cluster)) == 1


def test_cluster_backend_needs_its_settings(dumps: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="--partition, --account, --repo-root"):
        cli.main(_args(dumps, tmp_path / "out", "--backend", "training-cluster", "--dry-run"))


def test_auto_runs_locally_without_a_free_cluster(
    dumps: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        cli.main(
            _args(dumps, tmp_path / "out", "--backend", "auto", "--free-nodes-command", "echo 0", "--workers", "1")
        )
        == 0
    )
    assert "backend: local" in capsys.readouterr().out


def test_submitting_does_not_import_the_scoring_stack() -> None:
    """A login node without numpy / scipy / torch must still be able to render and submit the Slurm jobs."""
    code = (
        "import sys\n"
        "from cosmos_framework.tools.tokenizer.radar.cluster_score import cli\n"
        "cli.build_parser()\n"
        "bad = [m for m in ('numpy', 'scipy', 'torch', "
        "'cosmos_framework.tools.tokenizer.radar.cluster_score.phases') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "from cosmos_framework.tools.tokenizer.radar.cluster_score import spec\n"
        "spec.decode_argv('run {dump_dir}', spec.Unit('a', None, __import__('pathlib').Path('/d')), "
        "__import__('pathlib').Path('/o'))\n"
        "bad = [m for m in ('numpy', 'scipy', 'torch') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_a_decode_path_with_spaces_stays_one_argument(dumps: dict[str, Path], tmp_path: Path) -> None:
    spaced = tmp_path / "my dumps"
    dumps["a"].rename(spaced)
    dumps["a"] = spaced
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--decode-command", "cp -r {dump_dir}/. {out_dir}", "--workers", "1")) == 0
    assert (out / "decoded" / "a" / "s1_radar_kpi.npz").exists()


def test_cluster_jobs_get_absolute_paths_whatever_the_working_directory(
    dumps: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    args = [
        "--arm",
        "a=a",
        "--arm",
        "b=b",
        "--pair",
        "a:b",
        "--manifest",
        "manifest.json",
        "--out-root",
        "rel-out",
        "--no-sensor-velocity-gate",
    ]
    cluster = ["--backend", "training-cluster", "--partition", "p", "--account", "x", "--repo-root", "/r", "--dry-run"]
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    assert cli.main([*args, *cluster]) == 0
    (preview,) = (tmp_path / "tmp").glob("cluster_score_preview_*")
    plan = json.loads((preview / "plan.json").read_text())
    assert [u["dump_dir"] for u in plan["units"]] == [str(tmp_path / "a"), str(tmp_path / "b")]
    script = (preview / "radar_kpi_score_headline.sbatch").read_text()
    # the jobs write into the run's own folder next to --out-root, and the headline job publishes it as --out-root
    assert str(tmp_path / "manifest.json") in script and f"{tmp_path}/.rel-out.run-" in script
    assert f"--publish-to {tmp_path / 'rel-out'}" in script
    assert not (tmp_path / "rel-out").exists() and not list(tmp_path.glob(".rel-out.run-*"))


def test_decode_on_the_cluster_needs_a_gpu_partition(dumps: dict[str, Path], tmp_path: Path) -> None:
    cluster = ["--backend", "training-cluster", "--partition", "p", "--account", "x", "--repo-root", "/r"]
    with pytest.raises(SystemExit, match="gpu-partition"):
        cli.main(_args(dumps, tmp_path / "out", *cluster, "--decode-command", "echo {out_dir}", "--dry-run"))


def test_a_refused_or_misconfigured_run_leaves_the_previous_results(dumps: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    with pytest.raises(SystemExit, match="needs --partition"):
        cli.main(_args(dumps, out, "--backend", "training-cluster"))
    relative_repo = ["--backend", "training-cluster", "--partition", "p", "--account", "x", "--repo-root", "repo"]
    with pytest.raises(SystemExit, match="absolute"):
        cli.main(_args(dumps, out, *relative_repo))
    assert (out / "summary.md").exists() and (out / "counts" / "a").is_dir()


def test_auto_takes_the_cluster_when_the_probe_reports_free_nodes(
    dumps: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cluster = ["--partition", "p", "--account", "x", "--repo-root", "/r", "--dry-run"]
    assert cli.main(_args(dumps, tmp_path / "o1", "--backend", "auto", "--free-nodes-command", "echo 3", *cluster)) == 0
    assert "backend: training-cluster" in capsys.readouterr().out
    assert cli.main(_args(dumps, tmp_path / "o2", "--backend", "auto", "--free-nodes-command", "exit 1", *cluster)) == 0
    assert "backend: local" in capsys.readouterr().out


def test_a_bad_rerun_leaves_the_previous_results(dumps: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    good_dir = dumps["a"]
    dumps["a"] = tmp_path / "mistyped"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        cli.main(_args(dumps, out, "--workers", "1"))
    dumps["a"] = good_dir
    with pytest.raises(ValueError, match="unknown placeholder"):
        cli.main(_args(dumps, out, "--decode-command", "echo {nope}"))
    assert (out / "summary.md").exists() and (out / "counts" / "a").is_dir()


def test_a_dry_run_in_a_fresh_directory_writes_nothing_and_the_real_run_follows(
    dumps: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "fresh"
    assert cli.main(_args(dumps, out, "--workers", "1", "--dry-run")) == 0
    assert not out.exists()
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0


@pytest.mark.parametrize("content", ["{}", '{"entries": []}', '{"entries": [{"key": "bad"}]}',
                                     '{"entries": [{"key": "d_0_1"}]}', '{"entries": {"d_0_1": 0}}', "[]"])  # fmt: skip
def test_a_manifest_the_headline_cannot_read_is_refused_before_anything_is_cleared(
    dumps: dict[str, Path], tmp_path: Path, content: str
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    dumps["manifest"].write_text(content)
    with pytest.raises(SystemExit, match="not a fixed-clip manifest"):
        cli.main(_args(dumps, out, "--workers", "1"))
    assert (out / "summary.md").exists() and (out / "counts" / "a").is_dir()


def test_a_bad_manifest_is_refused_before_the_previous_results_are_cleared(
    dumps: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    summary = (out / "summary.json").read_text()
    good = dumps["manifest"]
    dumps["manifest"] = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        cli.main(_args(dumps, out, "--workers", "1"))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    dumps["manifest"] = bad
    with pytest.raises(SystemExit, match="not a fixed-clip manifest"):
        cli.main(_args(dumps, out, "--workers", "1"))
    assert (out / "summary.json").read_text() == summary
    dumps["manifest"] = good


def test_a_surround_run_scores_each_sensor_and_merges_them(dumps: dict[str, Path], tmp_path: Path) -> None:
    """``ARM@SENSOR`` units go through counts, one headline per sensor, and the merge, with a pair per shared sensor."""
    args = [
        "--manifest",
        str(dumps["manifest"]),
        "--out-root",
        str(tmp_path / "out"),
        "--workers",
        "1",
        "--pair",
        "s:t",
        "--no-sensor-velocity-gate",
    ]
    for arm, generated in (("s", "real"), ("t", "noise")):
        for sensor in ("front_left", "rear_left"):
            args += ["--arm", f"{arm}@{sensor}={_arm(tmp_path / 'surround', f'{arm}_{sensor}', generated)}"]
    assert cli.main(args) == 0
    out = tmp_path / "out"
    assert sorted(p.name for p in (out / "counts").iterdir()) == [
        "s@front_left", "s@rear_left", "t@front_left", "t@rear_left",
    ]  # fmt: skip
    assert sorted(p.name for p in (out / "headline").iterdir()) == [
        "headline-front_left.json",
        "headline-rear_left.json",
    ]
    summary = json.loads((out / "summary.json").read_text())
    assert {(r["group"], r["unit"]) for r in summary["arms"]} == {
        (sensor, f"{arm}@{sensor}") for sensor in ("front_left", "rear_left") for arm in ("s", "t")
    }
    assert {(r["group"], r["pair"]) for r in summary["pairs"]} == {
        ("front_left", "s@front_left-vs-t@front_left"),
        ("rear_left", "s@rear_left-vs-t@rear_left"),
    }
    assert (out / "summary.md").exists()


class _RecordingScheduler:
    """Stands in for the Slurm scheduler: hands out ids, records waits, reports whatever states it is given."""

    states_reply: dict[str, str] = {}
    waits: list[float] = []
    submitted: list[str] = []
    cancelled: list[str] = []
    fail_on_submit: int | None = None

    def __init__(self, settings: slurm.SlurmSettings):
        self.settings = settings

    def submit(self, job: slurm.JobSpec, script_path: Path) -> str:
        if type(self).fail_on_submit is not None and len(type(self).submitted) == type(self).fail_on_submit:
            raise RuntimeError("sbatch failed for " + job.name)
        type(self).submitted.append(str(100 + len(type(self).submitted)))
        return type(self).submitted[-1]

    def cancel(self, job_ids: Sequence[str]) -> None:
        type(self).cancelled += list(job_ids)

    def states(self, job_ids: Sequence[str]) -> dict[str, str]:
        return {j: type(self).states_reply.get(j, "COMPLETED") for j in job_ids}

    def wait(self, job_ids: Sequence[str], poll_seconds: float, timeout_seconds: float) -> dict[str, str]:
        type(self).waits.append(timeout_seconds)
        return {j: "COMPLETED" for j in job_ids}


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch) -> type[_RecordingScheduler]:
    _RecordingScheduler.states_reply, _RecordingScheduler.waits = {}, []
    _RecordingScheduler.submitted, _RecordingScheduler.cancelled, _RecordingScheduler.fail_on_submit = [], [], None
    monkeypatch.setattr(cli, "Scheduler", _RecordingScheduler)
    return _RecordingScheduler


CLUSTER = ["--backend", "training-cluster", "--partition", "p", "--account", "x", "--repo-root", "/r"]


def test_the_wait_budget_covers_the_whole_job_chain(
    dumps: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    hour = 3600
    assert cli.main(_args(dumps, tmp_path / "o1", *CLUSTER, "--time-limit", "04:00:00")) == 0
    assert scheduler.waits[-1] == 2 * 4 * hour + 2 * hour  # counts then headline, one limit each, plus queue time
    decode = ["--gpu-partition", "g", "--decode-command", "cp -r {dump_dir}/. {out_dir}"]
    assert cli.main(_args(dumps, tmp_path / "o2", *CLUSTER, *decode, "--time-limit", "1-00:00:00")) == 0
    assert scheduler.waits[-1] == 3 * 24 * hour + 2 * hour  # decode, counts, headline
    assert cli.main(_args(dumps, tmp_path / "o3", *CLUSTER, "--wait-timeout-hours", "1.5")) == 0
    assert scheduler.waits[-1] == 1.5 * hour
    with pytest.raises(SystemExit, match="--time-limit"):
        cli.main(_args(dumps, tmp_path / "o4", *CLUSTER, "--time-limit", "soon"))


def test_a_failed_submission_cancels_the_jobs_already_submitted(
    dumps: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    scheduler.fail_on_submit = 2  # both counts jobs go in, the headline job fails
    with pytest.raises(RuntimeError, match="sbatch failed"):
        cli.main(_args(dumps, tmp_path / "out", *CLUSTER))
    assert scheduler.cancelled == ["100", "101"]


def test_a_summary_that_is_a_hard_link_is_replaced_not_written_through(tmp_path: Path) -> None:
    from cosmos_framework.tools.tokenizer.radar.cluster_score import merge

    target = tmp_path / "t.txt"
    target.write_text("precious")
    link = tmp_path / "summary.md"
    os.link(target, link)
    merge.write_text_atomic(link, "new")
    assert target.read_text() == "precious" and link.read_text() == "new"
    assert not list(tmp_path.glob("*.tmp"))


def test_a_job_that_slurm_accepted_but_could_not_be_recorded_is_cancelled(
    dumps: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def full_disk(jobs_dir: Path, ids: dict[str, str]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "_record_submitted", full_disk)
    with pytest.raises(OSError, match="No space"):
        cli.main(_args(dumps, tmp_path / "out", *CLUSTER))
    assert scheduler.cancelled == ["100", "101"]  # the job whose record failed is cancelled with the earlier ones


def test_a_job_prefix_cannot_name_a_path(
    dumps: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    victim = tmp_path / "victim"
    victim.write_text("precious")
    for prefix in (str(victim), "../x", "a b"):
        with pytest.raises(SystemExit, match="--job-prefix"):
            cli.main(_args(dumps, tmp_path / "out", *CLUSTER, "--dry-run", "--job-prefix", prefix))
    assert victim.read_text() == "precious"


def test_the_atomic_write_ignores_a_planted_temporary_name(tmp_path: Path) -> None:
    from cosmos_framework.tools.tokenizer.radar.cluster_score import merge

    victim = tmp_path / "victim"
    victim.write_text("precious")
    (tmp_path / f"plan.json.{os.getpid()}.tmp").symlink_to(victim)
    merge.write_text_atomic(tmp_path / "plan.json", "new")
    assert victim.read_text() == "precious" and (tmp_path / "plan.json").read_text() == "new"


@pytest.mark.parametrize("command", [" ", "   \t "])
def test_a_blank_decode_command_is_refused_before_the_previous_results_are_cleared(
    dumps: dict[str, Path], tmp_path: Path, command: str
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    with pytest.raises(ValueError, match="empty"):
        cli.main(_args(dumps, out, "--decode-command", command, "--workers", "1"))
    assert (out / "summary.md").exists() and (out / "counts" / "a").is_dir()


@pytest.mark.parametrize("quoted", ["''", '""', "'' {dump_dir}"])
def test_a_quoted_empty_decode_program_is_refused_before_the_previous_results_are_cleared(
    dumps: dict[str, Path], tmp_path: Path, quoted: str
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    with pytest.raises(ValueError, match="empty"):
        cli.main(_args(dumps, out, "--decode-command", quoted, "--workers", "1"))
    assert (out / "summary.md").exists() and (out / "counts" / "a").is_dir()


@pytest.mark.parametrize("command", ["run", "unit"])
def test_an_explicitly_empty_decode_command_is_refused_before_anything_is_cleared(
    dumps: dict[str, Path], tmp_path: Path, command: str
) -> None:
    """``--decode-command ''`` is an empty string, not an omitted option, so it must not pass as "no decode"."""
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    argv = _args(dumps, out, "--decode-command", "", "--workers", "1")
    if command == "unit":
        argv = [
            "unit",
            "--plan",
            str(out / "plan.json"),
            "--unit",
            "a",
            "--phase",
            "counts",
            "--out-root",
            str(out),
            "--decode-command",
            "",
        ]
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert (out / "summary.md").exists() and (out / "counts" / "a").is_dir()


def test_an_omitted_decode_command_still_means_no_decode(dumps: dict[str, Path], tmp_path: Path) -> None:
    assert cli.main(_args(dumps, tmp_path / "out", "--workers", "1")) == 0


def _first_run_with_decoded_output(dumps: dict[str, Path], out: Path) -> None:
    assert cli.main(_args(dumps, out, "--decode-command", "cp -r {dump_dir}/. {out_dir}", "--workers", "1")) == 0


def _run_dir(out: Path) -> Path:
    """The one fresh directory a run scores into (``--out-root`` itself is only replaced at the end)."""
    (run_dir,) = out.parent.glob(f".{out.name}.run-*")
    return run_dir


def _ceiling(out: Path, unit: str) -> dict[str, float]:
    """The ceiling counters of the unit's one count file."""
    (file,) = (out / "counts" / unit).rglob("*.json")
    return {k: v for k, v in json.loads(file.read_text()).items() if "lag1v2" in k and isinstance(v, int | float)}


@pytest.fixture
def two_rasters(tmp_path: Path) -> dict[str, Path]:
    """The same real clip scored by a plain-map arm and a track-fit arm: their control rasters differ."""
    _arm_dump(tmp_path / "plain" / "s1_radar_kpi.npz", 0.0)
    _arm_dump(tmp_path / "trackfit" / "s1_radar_kpi.npz", 0.8)
    manifest = tmp_path / "manifest_one.json"
    manifest.write_text(json.dumps({"entries": [{"key": "drive1_0_1", "camera_condition_latents": 0}]}))
    return {"a": tmp_path / "trackfit", "b": tmp_path / "plain", "manifest": manifest}


def test_without_a_motion_cache_arms_with_different_control_rasters_get_different_ceilings(
    two_rasters: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(two_rasters, out, "--workers", "1")) == 0
    assert _ceiling(out, "a") != _ceiling(out, "b")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["motion_cache"] == {"a": None, "b": None} and summary["same_motion_cache_configured"] is False
    assert "not given the same motion cache" in (out / "summary.md").read_text()


def test_one_prepared_motion_cache_gives_every_arm_of_a_local_run_the_same_ceiling(
    two_rasters: dict[str, Path], tmp_path: Path
) -> None:
    out, cache = tmp_path / "out", tmp_path / "motion"
    plain_only = ["--arm", f"b={two_rasters['b']}", "--manifest", str(two_rasters["manifest"])]
    # the official way to prepare it: the plain-map arm writes each clip's motion, every other arm only reads it
    assert (
        cli.main([*plain_only, "--out-root", str(tmp_path / "prep"), "--motion-cache", str(cache), "--workers", "1"])
        == 0
    )
    assert cli.main(_args(two_rasters, out, "--motion-cache", str(cache), "--workers", "1")) == 0
    assert _ceiling(out, "a") == _ceiling(out, "b")
    summary = json.loads((out / "summary.json").read_text())
    assert (
        summary["motion_cache"] == {"a": str(cache), "b": str(cache)}
        and summary["same_motion_cache_configured"] is True
    )
    assert (
        "given the same motion cache" in (out / "summary.md").read_text()
        and str(cache) in (out / "summary.md").read_text()
    )


def test_the_motion_cache_reaches_the_counts_job_of_every_arm_on_the_cluster(
    two_rasters: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    out, cache = tmp_path / "out", tmp_path / "motion"
    assert cli.main(_args(two_rasters, out, *CLUSTER, "--motion-cache", str(cache), "--no-wait")) == 0
    jobs = _run_dir(out) / "jobs"
    counts_scripts = sorted(jobs.glob("*_counts.sbatch"))
    assert len(counts_scripts) == 2
    for script in counts_scripts:
        assert f"--motion-cache {cache}" in script.read_text()
    assert not any("--motion-cache" in s.read_text() for s in jobs.glob("*_headline.sbatch"))
    for script in counts_scripts:  # the published results may not change through a link in the cache
        assert f"--no-write-under {out}" in script.read_text()


def test_the_default_sensor_velocity_gate_needs_a_motion_cache_and_is_refused_before_anything_runs(
    two_rasters: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    """Without ``--no-sensor-velocity-gate`` a run with no cache would stop every unit's counts; refuse it up front."""
    assert cal.SENSOR_VELOCITY_GATE is True  # the shipped default
    out = tmp_path / "out"
    base = ["--arm", f"a={two_rasters['a']}", "--manifest", str(two_rasters["manifest"]), "--out-root", str(out)]
    for extra in (["--workers", "1"], [*CLUSTER, "--no-wait"]):
        with pytest.raises(SystemExit, match="--motion-cache is required with the sensor-velocity gate"):
            cli.main([*base, *extra])
    assert not out.exists() and scheduler.submitted == []


def test_a_shared_default_switched_off_needs_no_motion_cache(
    two_rasters: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setting calibration.SENSOR_VELOCITY_GATE = False is the documented opt-out; the scorer follows it like the counts
    writer does, without also needing --no-sensor-velocity-gate."""
    monkeypatch.setattr(cal, "SENSOR_VELOCITY_GATE", False)
    out = tmp_path / "out"
    base = ["--arm", f"a={two_rasters['a']}", "--manifest", str(two_rasters["manifest"]), "--out-root", str(out)]
    cli.main([*base, *CLUSTER, "--no-wait"])
    assert scheduler.submitted


def test_reading_the_shared_gate_default_does_not_import_numpy() -> None:
    """A submission host without numpy must still get the shared default (and so the missing-cache message)."""
    code = (
        "import argparse, sys\n"
        "sys.modules['numpy'] = None  # importing numpy now raises ImportError, as on a host without it\n"
        "from cosmos_framework.tools.tokenizer.radar.cluster_score import cli\n"
        "assert cli._sensor_velocity_gate(argparse.Namespace(sensor_velocity_gate=None)) is True\n"
        "assert cli._sensor_velocity_gate(argparse.Namespace(sensor_velocity_gate=False)) is False\n"
        "assert 'scipy' not in sys.modules and 'torch' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_the_gate_default_read_from_source_matches_the_calibration_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """When calibration is not loaded the constant is read from its file; it must agree with the imported value."""
    monkeypatch.delitem(sys.modules, cli.CALIBRATION_MODULE)
    assert cli._sensor_velocity_gate(argparse.Namespace(sensor_velocity_gate=None)) is cal.SENSOR_VELOCITY_GATE


def test_the_sensor_velocity_gate_choice_reaches_every_counts_job_and_the_status_file(
    two_rasters: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    out = tmp_path / "out"
    assert cli.main([*_args(two_rasters, out, *CLUSTER, "--no-wait")]) == 0
    jobs = _run_dir(out) / "jobs"
    assert len(list(jobs.glob("*_counts.sbatch"))) == 2
    for script in jobs.glob("*_counts.sbatch"):
        assert "--no-sensor-velocity-gate" in script.read_text()
    assert not any("sensor-velocity-gate" in s.read_text() for s in jobs.glob("*_headline.sbatch"))
    local = tmp_path / "local"
    assert cli.main(_args(two_rasters, local, "--workers", "1")) == 0
    for unit in ("a", "b"):
        assert json.loads((local / "status" / f"{unit}.counts.json").read_text())["sensor_velocity_gate"] is False


def test_a_motion_cache_miss_may_not_write_through_a_clip_folder_that_links_into_the_published_results(
    two_rasters: dict[str, Path], tmp_path: Path
) -> None:
    out, cache = tmp_path / "out", tmp_path / "motion"
    plain_only = ["--arm", f"b={two_rasters['b']}", "--manifest", str(two_rasters["manifest"])]
    assert cli.main([*plain_only, "--out-root", str(out), "--no-sensor-velocity-gate", "--workers", "1"]) == 0
    store = out / "motion_store"  # the published results hold the folder the cache's clip entry links to
    store.mkdir()
    cache.mkdir()
    (cache / "drive1_0_1").symlink_to(store, target_is_directory=True)
    before = _snapshot(out)
    with pytest.raises(ValueError, match="resolves into"):
        cli.main(_args(two_rasters, out, "--motion-cache", str(cache), "--workers", "1"))
    assert _snapshot(out) == before and not list(store.iterdir())  # nothing was written into the published tree


def test_a_motion_cache_hit_through_a_clip_folder_linked_into_the_published_results_is_read_only(
    two_rasters: dict[str, Path], tmp_path: Path
) -> None:
    out, cache = tmp_path / "out", tmp_path / "motion"
    plain_only = ["--arm", f"b={two_rasters['b']}", "--manifest", str(two_rasters["manifest"])]
    assert cli.main([*plain_only, "--out-root", str(tmp_path / "prep"), "--motion-cache", str(cache)]) == 0
    assert cli.main([*plain_only, "--out-root", str(out), "--no-sensor-velocity-gate", "--workers", "1"]) == 0
    store = out / "motion_store"
    (cache / "drive1_0_1").rename(store)  # every entry the arms need is there, so no write is needed
    (cache / "drive1_0_1").symlink_to(store, target_is_directory=True)
    contents = {p.name: p.read_bytes() for p in store.iterdir()}
    assert cli.main(_args(two_rasters, out, "--motion-cache", str(cache), "--workers", "1")) == 0
    assert _ceiling(out, "a") == _ceiling(out, "b")
    assert {p.name: p.read_bytes() for p in (out / publish.ARCHIVE / "motion_store").iterdir()} == contents


def test_the_job_ids_are_recorded_even_when_the_headline_job_publishes_before_the_submit_returns(
    dumps: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    cancelled: list[str] = []

    class Quick(_RecordingScheduler):
        """The headline job finishes, and moves the run directory, before sbatch's reply gets back."""

        def submit(self, job: slurm.JobSpec, script_path: Path) -> str:
            job_id = super().submit(job, script_path)
            if job.phase == "headline":
                os.rename(Path(job.argv[job.argv.index("--out-root") + 1]), tmp_path / "published_early")
            return job_id

        def cancel(self, job_ids: Sequence[str]) -> None:
            cancelled.extend(job_ids)

    _RecordingScheduler.states_reply, _RecordingScheduler.waits = {}, []
    _RecordingScheduler.submitted, _RecordingScheduler.cancelled, _RecordingScheduler.fail_on_submit = [], [], None
    monkeypatch.setattr(cli, "Scheduler", Quick)
    assert cli.main(_args(dumps, out, *CLUSTER, "--no-wait")) == 0
    assert cancelled == []
    (ledger,) = tmp_path.glob(f".out.submitted-*.json")
    assert sorted(json.loads(ledger.read_text()).values()) == ["100", "101", "102"]  # two counts jobs and the headline


def test_a_motion_cache_that_is_a_file_is_refused_up_front(dumps: dict[str, Path], tmp_path: Path) -> None:
    out, cache_file = tmp_path / "out", tmp_path / "motion.json"
    _first_run_with_decoded_output(dumps, out)
    cache_file.write_text("{}")
    with pytest.raises(SystemExit, match="cannot be read as a folder"):
        cli.main(_args(dumps, out, "--motion-cache", str(cache_file), "--workers", "1"))
    assert (out / "summary.md").exists()


def test_a_dangling_link_as_the_motion_cache_is_refused_up_front(dumps: dict[str, Path], tmp_path: Path) -> None:
    out, cache = tmp_path / "out", tmp_path / "motion"
    _first_run_with_decoded_output(dumps, out)
    cache.symlink_to(tmp_path / "missing")
    with pytest.raises(SystemExit, match="cannot be read as a folder"):
        cli.main(_args(dumps, out, "--motion-cache", str(cache), "--workers", "1"))
    assert (out / "summary.md").exists()


def test_a_motion_cache_missing_here_on_a_cluster_run_with_a_fresh_out_root_is_allowed(
    two_rasters: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    assert (
        cli.main(
            _args(
                two_rasters, tmp_path / "fresh", *CLUSTER, "--motion-cache", str(tmp_path / "worker_only"), "--no-wait"
            )
        )
        == 0
    )


def test_a_relative_motion_cache_is_made_absolute_for_the_jobs(
    two_rasters: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(_args(two_rasters, tmp_path / "out", *CLUSTER, "--motion-cache", "rel_cache", "--no-wait")) == 0
    assert (
        f"--motion-cache {tmp_path / 'rel_cache'}"
        in next((_run_dir(tmp_path / "out") / "jobs").glob("*_counts.sbatch")).read_text()
    )


def _snapshot(root: Path) -> dict[str, bytes | str]:
    """Every file (bytes) and link (target) under ``root``, to prove a failed run left it exactly as it was."""
    out: dict[str, bytes | str] = {}
    for path in sorted(root.rglob("*")):
        key = str(path.relative_to(root))
        out[key] = os.readlink(path) if path.is_symlink() else (b"" if path.is_dir() else path.read_bytes())
    return out


def _malformed_cache(dumps: dict[str, Path], tmp_path: Path) -> Path:
    """A motion cache the scorer filled, then damaged."""
    cache = tmp_path / "motion"
    prepare = ["--arm", f"a={dumps['a']}", "--manifest", str(dumps["manifest"]), "--workers", "1"]
    assert cli.main([*prepare, "--out-root", str(tmp_path / "prep"), "--motion-cache", str(cache)]) == 0
    for entry in cache.rglob("*.json"):
        entry.write_text("{not json")
    return cache


@pytest.mark.parametrize("failure", ["decode_writes_nothing", "malformed_motion_cache", "unreadable_clip_folder"])
def test_a_failed_run_leaves_the_old_results_byte_identical(
    dumps: dict[str, Path], tmp_path: Path, failure: str
) -> None:
    out = tmp_path / "out"
    _first_run_with_decoded_output(dumps, out)
    before = _snapshot(out)
    extra: list[str] = []
    if failure == "decode_writes_nothing":
        extra = ["--decode-command", "true {out_dir}"]
    elif failure == "malformed_motion_cache":
        extra = ["--motion-cache", str(_malformed_cache(dumps, tmp_path))]
    else:  # a dump folder the scorer cannot list: the counts step finds no dumps
        (dumps["a"] / "locked").mkdir()
        dumps["a"] = dumps["a"] / "locked"
        extra = ["--workers", "1"]
    with pytest.raises(Exception):  # noqa: B017, PT011 - the type depends on the failing step
        cli.main(_args(dumps, out, *extra, *(() if "--workers" in extra else ("--workers", "1"))))
    assert _snapshot(out) == before
    failed = _run_dir(out)  # kept for debugging, next to --out-root and never inside it
    assert (failed / publish.SENTINEL).is_file() and not (out / "headline").parent == failed


def test_a_successful_run_swaps_and_keeps_only_the_latest_previous_results(
    dumps: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    first = _snapshot(out)
    assert not list(tmp_path.glob(".out.run-*")) and not (out / publish.ARCHIVE).exists()
    assert cli.main(_args(dumps, out, "--decode-command", "cp -r {dump_dir}/. {out_dir}", "--workers", "1")) == 0
    assert (out / "decoded" / "a" / "s1_radar_kpi.npz").exists()  # the new run
    assert _snapshot(out / publish.ARCHIVE) == first  # the old one, untouched
    assert not list(tmp_path.glob(".out.run-*"))
    second = {k: v for k, v in _snapshot(out).items() if not k.startswith(publish.ARCHIVE)}
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0  # replaces the older copy, never nests it
    assert {k: v for k, v in _snapshot(out / publish.ARCHIVE).items() if k not in ("plan.json", publish.SENTINEL)} == {
        k: v for k, v in second.items() if k not in ("plan.json", publish.SENTINEL)
    }
    assert not (out / publish.ARCHIVE / publish.ARCHIVE).exists()
    assert json.loads((out / "summary.json").read_text())["arms"]


@pytest.mark.parametrize("damage", ["not_json", "no_pair", "no_unit", "table_cut_short", "no_markdown"])
def test_an_invalid_summary_does_not_swap(
    dumps: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    before = _snapshot(out)
    real_write = merge.write_summary

    def damaged(run_dir: Path) -> dict[str, object]:
        summary = real_write(run_dir)
        if damage == "not_json":
            (run_dir / "summary.json").write_text("{")
        elif damage == "no_pair":
            (run_dir / "summary.json").write_text(json.dumps({**summary, "pairs": []}))
        elif damage == "no_unit":
            (run_dir / "summary.json").write_text(
                json.dumps({**summary, "arms": [r for r in summary["arms"] if r["unit"] != "b"]})
            )
        elif damage == "table_cut_short":
            (run_dir / "summary.md").write_text((run_dir / "summary.md").read_text()[:60])
        else:
            (run_dir / "summary.md").unlink()
        return summary

    monkeypatch.setattr(merge, "write_summary", damaged)
    with pytest.raises(ValueError, match="summary"):
        cli.main(_args(dumps, out, "--decode-command", "cp -r {dump_dir}/. {out_dir}", "--workers", "1"))
    assert _snapshot(out) == before
    assert (_run_dir(out) / "headline" / "headline.json").is_file()  # the failed run's files are there to look at


def test_motion_cache_entries_linking_into_the_old_results_resolve_during_the_run_and_nothing_is_deleted(
    two_rasters: dict[str, Path], tmp_path: Path
) -> None:
    out, cache = tmp_path / "out", tmp_path / "motion"
    plain_only = ["--arm", f"b={two_rasters['b']}", "--manifest", str(two_rasters["manifest"])]
    assert cli.main([*plain_only, "--out-root", str(out), "--motion-cache", str(cache), "--workers", "1"]) == 0
    entries = sorted(cache.rglob("*.json"))
    assert entries
    store = out / "motion_store"  # the cache's own files now live inside the old results
    store.mkdir()
    contents = [e.read_bytes() for e in entries]
    for i, entry in enumerate(entries):
        kept = store / f"{i}.json"
        entry.rename(kept)
        entry.symlink_to(kept)
    assert cli.main(_args(two_rasters, out, "--motion-cache", str(cache), "--workers", "1")) == 0
    assert _ceiling(out, "a") == _ceiling(out, "b")  # read through the links while the old results were still in place
    # The swap moved the old results, and the files the links named, to previous_results: nothing was deleted. A link
    # names the old path, so after the swap it points into the new run's tree (which has no motion_store).
    moved = out / publish.ARCHIVE / "motion_store"
    assert [(moved / f"{i}.json").read_bytes() for i in range(len(entries))] == contents


def test_a_motion_cache_inside_out_root_is_refused_because_a_cache_miss_writes_into_it(
    dumps: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    before = _snapshot(out)
    for cache in (out / "motion", tmp_path / "alias"):
        if cache.name == "alias":
            cache.symlink_to(out, target_is_directory=True)
        with pytest.raises(SystemExit, match="inside --out-root"):
            cli.main(_args(dumps, out, "--motion-cache", str(cache), "--workers", "1"))
    assert _snapshot(out) == before


def test_an_out_root_this_tool_did_not_make_is_refused_and_left_alone(dumps: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "shared"
    (out / "logs").mkdir(parents=True)
    (out / "logs" / "mine.txt").write_text("keep")
    for extra in ((), ("--dry-run",)):
        with pytest.raises(SystemExit, match="did not create"):
            cli.main(_args(dumps, out, "--workers", "1", *extra))
    assert _snapshot(out) == {"logs": b"", "logs/mine.txt": b"keep"} and not list(tmp_path.glob(".shared.run-*"))
    file_root = tmp_path / "file"
    file_root.write_text("x")
    with pytest.raises(SystemExit, match="not a directory"):
        cli.main(_args(dumps, file_root, "--workers", "1"))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main(_args(dumps, empty, "--workers", "1")) == 0  # nothing in it to lose
    assert (empty / "summary.json").is_file() and not (empty / publish.ARCHIVE).exists()
    assert cli.main(_args(dumps, empty, "--workers", "1")) == 0  # its own earlier run: swapped without any flag


def test_an_out_root_that_is_a_link_is_replaced_behind_the_link(dumps: dict[str, Path], tmp_path: Path) -> None:
    real, link = tmp_path / "real", tmp_path / "link"
    link.symlink_to(real)
    for _ in range(2):
        assert cli.main(_args(dumps, link, "--workers", "1")) == 0
    assert (
        link.is_symlink() and (real / "summary.json").is_file() and (real / publish.ARCHIVE / "summary.json").is_file()
    )


def test_inputs_inside_the_old_results_are_read_before_the_swap_and_move_with_it(
    dumps: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "out"
    _first_run_with_decoded_output(dumps, out)
    dumps["a"] = out / "decoded" / "a"  # staged in the results the next run replaces
    manifest = out / "manifest.json"
    manifest.write_text(dumps["manifest"].read_text())
    dumps["manifest"] = manifest
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    assert (out / publish.ARCHIVE / "decoded" / "a" / "s1_radar_kpi.npz").is_file()
    assert json.loads((out / "summary.json").read_text())["arms"]


def test_a_cluster_run_changes_nothing_at_out_root_until_its_headline_job_publishes(
    dumps: dict[str, Path], tmp_path: Path, scheduler: type[_RecordingScheduler]
) -> None:
    out = tmp_path / "out"
    assert cli.main(_args(dumps, out, "--workers", "1")) == 0
    before = _snapshot(out)
    dumps["a"] = tmp_path / "only-on-the-nodes"  # not visible here: the jobs check it, nothing here depends on it
    dumps["manifest"] = tmp_path / "only-on-the-nodes.json"
    assert cli.main(_args(dumps, out, *CLUSTER, "--no-wait")) == 0
    assert _snapshot(out) == before and len(scheduler.submitted) == 3
    run_dir = _run_dir(out)
    headline = (run_dir / "jobs" / "radar_kpi_score_headline.sbatch").read_text()
    assert f"--out-root {run_dir}" in headline and f"--publish-to {out}" in headline
    # now what the jobs do: score each unit, then the headline job, which publishes
    plan = json.loads((run_dir / "plan.json").read_text())  # the nodes see the folders: point the plan at them
    plan["units"][0]["dump_dir"], plan["units"][1]["dump_dir"] = str(tmp_path / "a"), str(tmp_path / "b")
    (run_dir / "plan.json").write_text(json.dumps(plan))
    dumps["manifest"] = tmp_path / "manifest.json"
    for unit in ("a", "b"):
        phase = ["unit", "--plan", str(run_dir / "plan.json"), "--unit", unit, "--phase", "counts", "--workers", "1"]
        phase.append("--no-sensor-velocity-gate")  # the flag the cluster run put in this unit's job
        assert cli.main([*phase, "--out-root", str(run_dir)]) == 0
        assert _snapshot(out) == before  # still the old results while the chain is running
    head = ["headline", "--plan", str(run_dir / "plan.json"), "--manifest", str(dumps["manifest"])]
    assert cli.main([*head, "--out-root", str(run_dir), "--publish-to", str(out)]) == 0
    assert not run_dir.exists() and (out / "summary.json").is_file()
    assert _snapshot(out / publish.ARCHIVE) == before
