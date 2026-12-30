# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Deployment profile and submission contracts; no training imports or Slurm allocation."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from cosmos_framework.posttrain.utils import launch_multinode as launcher

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
POSTTRAIN = Path(__file__).resolve().parents[1]


@pytest.fixture
def launch_profile(tmp_path: Path) -> Path:
    profile = tmp_path / "launch.json"
    profile.write_text(
        json.dumps(
            {
                "run": "-m application",
                "mode": "torchrun",
                "nodes": 2,
                "gpus_per_node": 4,
                "account": "test-account",
                "partition": "test-partition",
                "submit_only": True,
                "qos": "normal",
                "cpus_per_task": 32,
                "output_root": "outputs/test",
                "env": {"SFT_MODEL_PATH": "/shared/model", "OMP_NUM_THREADS": "1"},
                "container_image": "/<runtime-image>",
                "container_mounts": "/shared:/shared",
                "venv": "/opt/venv/test/bin/activate",
                "no_pip": True,
            }
        )
    )
    return profile


def test_profile_is_self_contained_and_cli_overrides_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch_profile: Path
) -> None:
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    monkeypatch.setenv("OMP_NUM_THREADS", "99")
    launcher.main(
        [
            "--launch-config",
            str(launch_profile),
            "--repo-root",
            str(tmp_path),
            "--job-name",
            "new_experiment",
            "--env",
            "OMP_NUM_THREADS=2",
            "--env",
            "SFT_S3_CREDENTIALS=/shared/my credentials.json",
            "--dry-run",
            "--",
            "rl.optimizer.lr=5e-6",
        ]
    )
    arguments = submit.call_args.kwargs
    assert arguments["repo_root"] == str(tmp_path)
    assert arguments["env"]["OMP_NUM_THREADS"] == "2"
    assert arguments["env"]["SFT_S3_CREDENTIALS"] == "/shared/my credentials.json"
    assert arguments["env"]["SFT_MODEL_PATH"] == "/shared/model"
    assert arguments["env"]["IMAGINAIRE_OUTPUT_ROOT"] == str(tmp_path / "outputs/test")
    assert arguments["log_dir"] == str(tmp_path / "outputs/test/logs/new_experiment")
    assert arguments["job_name"] == "new_experiment"
    assert arguments["qos"] == "normal" and arguments["cpus_per_task"] == 32
    assert arguments["venv"] == "/opt/venv/test/bin/activate"
    assert arguments["submit_only"] and not arguments["pip_install"]
    tokens = shlex.split(submit.call_args.args[0])
    assert tokens[-3:] == ["--", "rl.optimizer.lr=5e-6", "job.name=new_experiment"]
    assert ".ene/scratch" not in str(submit.call_args)


def test_wait_overrides_profile_submit_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch_profile: Path
) -> None:
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    launcher.main(
        [
            "--launch-config",
            str(launch_profile),
            "--wait",
            "--dry-run",
            "--output-root",
            str(tmp_path),
        ]
    )
    assert not submit.call_args.kwargs["submit_only"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--env", "NOT-VALID=x"],
        ["--env", "MISSING_VALUE"],
        ["--job-name", "x", "--", "job.name=y"],
        ["--submit-only", "--until-iter", "2", "--watch-dir", "/shared/watch"],
    ],
)
def test_invalid_cli_never_submits(extra: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    with pytest.raises(SystemExit) as error:
        launcher.main(["--run", "-m application", *extra])
    assert error.value.code == 2
    submit.assert_not_called()


@pytest.mark.parametrize("env", [{"FLAG": True}, ["FLAG=value"], {"BAD=KEY": "value"}])
def test_profile_env_requires_string_mapping(env: object, tmp_path: Path) -> None:
    profile = tmp_path / "invalid.json"
    profile.write_text(json.dumps({"run": "x", "env": env}))
    with pytest.raises(SystemExit) as error:
        launcher.main(["--launch-config", str(profile)])
    assert error.value.code == 2


def test_overrides_extend_existing_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    launcher.main(
        [
            "--run",
            "-m application -- rl.max_steps=2",
            "--log-dir",
            "/shared/logs",
            "--dry-run",
            "--",
            "job.name=two words",
        ]
    )
    assert shlex.split(submit.call_args.args[0]) == ["-m", "application", "--", "rl.max_steps=2", "job.name=two words"]


def test_overrides_extend_a_quoted_separator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bash hands a quoted "--" to the entrypoint as a plain one, so the launcher extends it instead of refusing."""
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    launcher.main(
        ["--run", '-m application "--" rl.max_steps=2', "--log-dir", "/shared/logs", "--dry-run", "--", "x=1"]
    )
    assert shlex.split(submit.call_args.args[0]) == ["-m", "application", "--", "rl.max_steps=2", "x=1"]


@pytest.mark.parametrize("override_location", [None, "payload", "launcher"])
def test_grpo_profile_uses_service_image_and_preserves_explicit_training_overrides(
    override_location: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    run = "python -m cosmos_framework.posttrain.entrypoints.grpo --config recipe.py"
    explicit = "rollout.weight_transfer_backend=null"
    if override_location == "payload":
        run += f" -- {explicit}"
    profile = tmp_path / "grpo.json"
    profile.write_text(
        json.dumps(
            {
                "container_image": "/shared/grpo-serving.sqsh",
                "mode": "ray",
                "training_overrides": ["rollout.weight_transfer_backend=ipc"],
            }
        )
    )
    args = [
        "--launch-config",
        str(profile),
        "--run",
        run,
        "--output-root",
        str(tmp_path),
        "--dry-run",
    ]
    if override_location == "launcher":
        args += ["--", explicit]
    launcher.main(args)
    assert submit.call_args.kwargs["container_image"] == "/shared/grpo-serving.sqsh"
    tokens = shlex.split(submit.call_args.args[0])
    assert tokens.count("--") == 1
    assert tokens[tokens.index("--") + 1 :] == [
        explicit if override_location else "rollout.weight_transfer_backend=ipc"
    ]


def test_overrides_before_an_appended_separator_refuse_before_submission(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The entry reads only the words after a --, so appending one would silently drop the payload's overrides."""
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    entrypoint = "python -m cosmos_framework.posttrain.entrypoints.grpo --config X"
    overrides = "rl.max_steps=10 rollout.weight_transfer_backend=nccl"
    with pytest.raises(SystemExit) as error:
        launcher.main(["--run", f"{entrypoint} {overrides}", "--dry-run", "--job-name", "exp"])
    assert error.value.code == 2
    submit.assert_not_called()
    message = " ".join(capsys.readouterr().err.split())
    assert f"would silently drop {overrides}. Put them after '--' at the end of --run" in message
    assert message.endswith(f"--run '{entrypoint} -- {overrides}'")


def test_shell_syntax_before_appended_overrides_refuses_before_submission(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Overrides appended after a pipe would reach the pipe's reader, not the entrypoint."""
    submit = Mock()
    monkeypatch.setattr(launcher, "submit_multinode", submit)
    with pytest.raises(SystemExit) as error:
        launcher.main(
            ["--run", "python -m entry --config X -- rl.max_steps=10 | tee train.log", "--job-name", "exp", "--dry-run"]
        )
    assert error.value.code == 2
    submit.assert_not_called()
    message = " ".join(capsys.readouterr().err.split())
    assert "appends 'job.name=exp' at the end of --run, after the shell syntax '|' that follows" in message


@pytest.mark.parametrize("overrides", ["rollout.weight_transfer_backend=ipc", [None], ["missing_value"]])
def test_profile_training_overrides_require_dotlist(overrides: object, tmp_path: Path) -> None:
    profile = tmp_path / "invalid.json"
    profile.write_text(json.dumps({"run": "x", "training_overrides": overrides}))
    with pytest.raises(SystemExit) as error:
        launcher.main(["--launch-config", str(profile)])
    assert error.value.code == 2


def test_submit_only_records_acceptance_without_polling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock(
        side_effect=[
            subprocess.CompletedProcess([], 0, "PartitionName=batch MaxTime=04:00:00", ""),
            subprocess.CompletedProcess([], 0, "12345\n", ""),
        ]
    )
    monkeypatch.setattr(subprocess, "run", run)
    result = launcher.submit_multinode(
        "echo training",
        container_image="/image.sqsh",
        container_mounts="/shared:/shared",
        account="test-account",
        partition="batch",
        log_dir=str(tmp_path),
        submit_only=True,
        job_name="experiment",
        qos="normal",
        reservation="allocated-reservation",
        cpus_per_task=32,
    )
    assert result is not None and result.job_id == "12345" and result.state == "SUBMITTED"
    assert not result.ok  # scheduler acceptance is not training completion
    assert [call.args[0][0] for call in run.call_args_list] == ["scontrol", "sbatch"]
    assert run.call_args.args[0][1:-1] == [
        "--parsable",
        "--job-name=experiment",
        "--qos=normal",
        "--reservation=allocated-reservation",
        "--cpus-per-task=32",
    ]
    record = json.loads((tmp_path / "submission.json").read_text())
    assert record["job_id"] == result.job_id and record["log_path"] == result.log_path
    script = Path(record["script"]).read_text()
    assert "#SBATCH --job-name=experiment" in script
    assert "#SBATCH --qos=normal" in script and "#SBATCH --cpus-per-task=32" in script
    assert "#SBATCH --reservation=allocated-reservation" in script


def test_dry_run_by_file_needs_only_stdlib(tmp_path: Path, launch_profile: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            str(POSTTRAIN / "utils/launch_multinode.py"),
            "--launch-config",
            str(launch_profile),
            "--output-root",
            str(tmp_path),
            "--job-name",
            "dry-run",
            "--account",
            "example-account",
            "--partition",
            "batch",
            "--container-mounts",
            f"{tmp_path}:{tmp_path}",
            "--dry-run",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    syntax = subprocess.run(["bash", "-n"], input=result.stdout, text=True, capture_output=True, timeout=30)
    assert syntax.returncode == 0, syntax.stderr
    assert "#SBATCH --job-name=dry-run" in result.stdout
    assert "launch_multinode_torchrun.sh" in result.stdout
    assert "VENV_ACTIVATE=/opt/venv/test/bin/activate" in result.stdout
    assert "pip install" not in result.stdout and "uv sync" not in result.stdout
    assert not (tmp_path / "logs/dry-run/submission.json").exists()


@pytest.mark.parametrize("mode", ["torchrun", "ray", "ray-timed"])
def test_runtime_env_survives_container_and_venv_defaults(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise container command construction with mocked scheduler/executable boundaries."""
    venv = tmp_path / "activate"
    venv.write_text("export EXAMPLE=venv-default\n")
    value = "literal 'quote' $HOME $(touch should-not-exist)\nsecond line"
    script = launcher.build_sbatch_script(
        run="-m training",
        nodes=2,
        gpus_per_node=4,
        account="acct",
        partition="batch",
        time_limit="1:00:00",
        container_image="/image.sqsh",
        container_mounts="/shared:/shared",
        container_name="test",
        repo_root=str(tmp_path),
        ray_port=29500,
        log_path=str(tmp_path / "log_%j.out"),
        env={"EXAMPLE": value},
        pip_install=False,
    )
    # The generated prefix passes exports as literal data, not evaluated shell substitutions.
    prefix = script.split("import_ok=0", 1)[0]
    functions = r"""
scontrol() { printf 'node1\nnode2\n'; }
getent() { printf '127.0.0.1 STREAM node1\n'; }
srun() {
  while [ "$1" != bash ]; do shift; done
  EXAMPLE=image-default "$@"
}
torchrun() { printf '%s' "$EXAMPLE"; test -d "$PYTORCH_KERNEL_CACHE_PATH"; }
timeout() { shift; "$@"; }
export -f scontrol getent srun torchrun timeout
"""
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("RUN_CMD", "-m training")
    monkeypatch.setenv("REPO_ROOT", str(POSTTRAIN.parents[1]))
    monkeypatch.setenv("CONTAINER_WORKDIR", str(tmp_path))
    monkeypatch.setenv("VENV_ACTIVATE", str(venv))
    monkeypatch.setenv("PYTORCH_KERNEL_CACHE_PATH", str(tmp_path / "kernels"))
    if mode == "torchrun":
        payload = f"bash {shlex.quote(str(POSTTRAIN / 'utils/launch_multinode_torchrun.sh'))}"
    else:
        # Load the actual Ray command wrappers, stopping before cluster startup.
        payload = (POSTTRAIN / "utils/launch_multinode.sh").read_text().split('if [ -n "$PREFLIGHT_CMD" ]', 1)[0]
        command = 'run_timed "$head" 10' if mode == "ray-timed" else 'run "$head"'
        payload += command + ' \'printf "%s" "$EXAMPLE"\'\n'
    result = subprocess.run(
        ["bash"],
        input=prefix + functions + payload,
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == value
    assert not (tmp_path / "should-not-exist").exists()
