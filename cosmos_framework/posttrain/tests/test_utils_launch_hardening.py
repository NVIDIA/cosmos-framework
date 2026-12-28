# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local shell contracts; scheduler boundaries are fixtures, not Slurm/Pyxis qualification."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import pytest

from cosmos_framework.posttrain.utils import launch_multinode as launcher

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
ROOT = Path(__file__).resolve().parents[3]
UTILS = ROOT / "cosmos_framework/posttrain/utils"


@pytest.mark.parametrize("startup_timeout", [None, "600"], ids=["default", "configured"])
def test_signal_path_timeout_is_available_before_container_setup(
    startup_timeout: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SIGNAL_PATH_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("CONTAINER_ONLY", raising=False)
    runtime_env = {"CONTAINER_ONLY": "runtime-value"}
    if startup_timeout is not None:
        runtime_env["SIGNAL_PATH_TIMEOUT_SECONDS"] = startup_timeout
    script = launcher.build_sbatch_script(
        run="true",
        nodes=1,
        gpus_per_node=0,
        account="test",
        partition="test",
        time_limit="00:01:00",
        container_image="/image.sqsh",
        container_mounts=f"{tmp_path}:{tmp_path}",
        container_name="test",
        repo_root=str(ROOT),
        ray_port=6379,
        log_path=str(tmp_path / "job.log"),
        pip_install=False,
        container_remap_root=True,
        ray_owns_container=True,
        env=runtime_env,
    )
    # Execute the batch setup, not a text search that could match inside POSTTRAIN_RUNTIME_ENV.
    setup = script.split("export SLURM_LOG_DIR=", 1)[0]
    check = 'printf "%s\\n" "${SIGNAL_PATH_TIMEOUT_SECONDS-}" "${CONTAINER_ONLY-}"\n'
    result = subprocess.run(
        ["bash"],
        input=setup + check + 'eval "$POSTTRAIN_RUNTIME_ENV"\n' + check,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        startup_timeout or "",
        "",
        startup_timeout or "",
        runtime_env["CONTAINER_ONLY"],
    ]


@pytest.mark.parametrize("wrapper", ["run", "run_timed"])
def test_setup_layers_survive_comments_and_preserve_effective_environment(
    wrapper: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("USER", "VENV_ACTIVATE", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("REPO_ROOT", str(ROOT))
    monkeypatch.setenv("CONTAINER_WORKDIR", str(tmp_path))
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node-a")
    monkeypatch.setenv("RUN_CMD", "unused")
    monkeypatch.setenv("RAY_RUNTIME_ENV", "export EXAMPLE=ray # trailing setup comment")
    monkeypatch.setenv("POSTTRAIN_RUNTIME_ENV", "export EXAMPLE=literal POSTTRAIN_NIXL_AUTO=1 # literal comment")
    source = (UTILS / "launch_multinode.sh").read_text().split('if [ -n "$PREFLIGHT_CMD" ]', 1)[0]
    boundaries = r"""
scontrol() { printf 'node-a\n'; }
getent() { printf '127.0.0.1 STREAM node-a\n'; }
srun() { while [ "$1" != bash ]; do shift; done; "$@"; }
timeout() { shift; "$@"; }
python() {
  test "$*" = '-m cosmos_framework.posttrain.utils.ucx_devices' || return 2
  test "$EXAMPLE" = literal || return 3
  printf 'export UCX_NET_DEVICES=mlx5_test:1 # generated trailing comment\n'
}
export -f scontrol getent srun timeout python
"""
    payload = 'printf "%s\\n" "$PWD" "$PYTHONPATH" "$POSTTRAIN_HEAD_IP" "$EXAMPLE" "$UCX_NET_DEVICES" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"'
    command = f'{wrapper} "$head" ' + ("10 " if wrapper == "run_timed" else "") + shlex.quote(payload)
    result = subprocess.run(["bash"], input=boundaries + source + command, text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        str(tmp_path),
        str(tmp_path),
        "127.0.0.1",
        "literal",
        "mlx5_test:1",
        f"/tmp/torchinductor_uid_{os.getuid()}",
        f"/tmp/triton_uid_{os.getuid()}",
        f"/tmp/vllm_uid_{os.getuid()}",
    ]


@pytest.mark.parametrize(
    "ray_env,runtime_env,payload,expected",
    [
        ("false", "", "touch payload", 1),
        ("", "false", "touch payload", 1),
        ("", "", "exit 17", 17),
    ],
    ids=["ray-setup", "literal-setup", "payload"],
)
def test_setup_and_payload_failure_propagate(
    ray_env: str, runtime_env: str, payload: str, expected: int, tmp_path: Path
) -> None:
    result = subprocess.run(
        [
            "bash",
            str(UTILS / "run_container_payload.sh"),
            str(tmp_path),
            "",
            "127.0.0.1",
            ray_env,
            runtime_env,
            payload,
        ],
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == expected, result.stderr
    assert not (tmp_path / "payload").exists()


def test_missing_log_directory_is_rejected_before_scheduler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: calls.append(args))
    with pytest.raises(ValueError, match="log_dir is required"):
        launcher.submit_multinode(
            "true",
            container_image="/image.sqsh",
            container_mounts="/shared:/shared",
            account="test-account",
            partition="batch",
        )
    with pytest.raises(SystemExit) as error:
        launcher.main(["--run", "true", "--container-image", "/image.sqsh"])
    assert error.value.code == 2
    assert not calls


def _scheduler_boundaries(tmp_path: Path) -> Path:
    commands = tmp_path / "bin"
    commands.mkdir()
    fixture = r"""#!/usr/bin/env bash
set -uo pipefail
case "${0##*/}" in
  scontrol) printf 'node-a\nnode-b\n' ;;
  getent) printf '127.0.0.1 STREAM node-a\n' ;;
  timeout) shift; exec "$@" ;;
  srun)
    node=all
    container=host
    while [ "$#" -gt 0 ]; do
      case "$1" in
        -w) node="$2"; shift 2 ;;
        --container-name) container=named; shift 2 ;;
        --container-image) container=created; shift 2 ;;
        --container-mounts|--container-workdir) shift 2 ;;
        --*) shift ;;
        *) break ;;
      esac
    done
    printf '%s:%s\n' "$node" "$container" >>"$TEST_EVENTS"
    [ "$1" = true ] && exit 0
    [ "$1" = sleep ] && exit 0
    # The actual mount table is Pyxis-owned and cannot be simulated by a local shell.
    [[ "$*" == *'/proc/self/mountinfo'* ]] && exit 0
    if [ "$node" = node-b ] && [ "$container" != host ] && [ "$FAIL_VISIBILITY" = 1 ]; then
      printf 'wrong-namespace\n' >"$POSTTRAIN_SIGNAL_PROBE_DIR/batch_$node"
    fi
    if [ "${SLURM_EXPORT_ENV:-ALL}" = NIL ]; then
      slurm_env=()
      while IFS='=' read -r key value; do
        [[ "$key" == SLURM_* ]] && slurm_env+=("$key=$value")
      done < <(env)
      if [ "$container" = host ]; then
        # A host step has no PATH, so slurmstepd cannot resolve a bare command name.
        [[ "$1" == */* ]] || { echo "execve(): $1: No such file or directory" >&2; exit 2; }
        exec env -i "${slurm_env[@]}" "$@"
      fi
      # PATH/HOME model the image defaults; the scheduler forwards only SLURM_* variables.
      exec env -i PATH="$PATH" HOME="$HOME" "${slurm_env[@]}" "$@"
    fi
    exec "$@"
    ;;
  ray)
    # No Ray command may run before every container's acknowledgement is visible to the batch.
    probes=("$SLURM_LOG_DIR"/.visibility_*)
    token=$(cat "${probes[0]}/batch_node-a")
    for node in node-a node-b; do
      test "$(cat "${probes[0]}/container_$node")" = "$token" || exit 5
    done
    printf 'ray\n' >>"$TEST_EVENTS"
    [[ "$*" == *--address=* ]] && touch "$TEST_EVENTS.worker"
    [[ "$*" == *--block* ]] && sleep 2
    exit 0
    ;;
  pip|torchrun) printf '%s\n' "${0##*/}" >>"$TEST_EVENTS" ;;
esac
"""
    for name in ("scontrol", "getent", "timeout", "srun", "ray", "pip", "torchrun"):
        path = commands / name
        path.write_text(fixture)
        path.chmod(0o755)
    return commands


@pytest.mark.parametrize(
    "mode,owned", [("ray", False), ("torchrun", False), ("ray", True)], ids=["ray", "torchrun", "ray-owned"]
)
@pytest.mark.parametrize("fail_visibility", [False, True], ids=["visible", "missing"])
def test_generated_script_checks_actual_namespaces_before_work(
    mode: str, owned: bool, fail_visibility: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = _scheduler_boundaries(tmp_path)
    events = tmp_path / "events"
    monkeypatch.setenv("PATH", f"{commands}:{os.environ['PATH']}")
    monkeypatch.setenv("TEST_EVENTS", str(events))
    monkeypatch.setenv("FAIL_VISIBILITY", str(int(fail_visibility)))
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node-[a,b]")
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.delenv("SIGNAL_PATH_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setenv("RAY_READY_TIMEOUT_SECONDS", "1")
    monkeypatch.setenv("SLURM_EXPORT_ENV", "NIL" if owned else "ALL")
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-reach-role-container")
    venv = ""
    ray_runtime_env = ""
    runtime_env = {"TEST_EVENTS": str(events), "SIGNAL_PATH_TIMEOUT_SECONDS": "2"}
    setup_check = ""
    if owned:
        # Record setup side effects before runtime exports restore TEST_EVENTS under --export=NIL.
        activate = tmp_path / "activate"
        activate.write_text(
            f"""printf 'venv\\n' >>{shlex.quote(str(events))}
export SETUP_ORDER=venv
python() {{
  test "$*" = '-m cosmos_framework.posttrain.utils.ucx_devices' || return 2
  test "$SETUP_ORDER" = venv,ray,runtime || return 3
  printf 'discovery\\n' >>"$TEST_EVENTS"
  printf 'export SETUP_ORDER=venv,ray,runtime,discovery # generated trailing comment\\n'
}}
"""
        )
        venv = str(activate)
        ray_runtime_env = (
            'test "$SETUP_ORDER" = venv || exit 4; '
            f"printf 'ray-setup\\n' >>{shlex.quote(str(events))}; "
            "export SETUP_ORDER=venv,ray # trailing setup comment"
        )
        runtime_env.update(POSTTRAIN_NIXL_AUTO="1", SETUP_ORDER="venv,ray,runtime")
        setup_check = 'test "$SETUP_ORDER" = venv,ray,runtime,discovery || exit 6; '
    script = launcher.build_sbatch_script(
        run=(
            setup_check + 'if [ "$SLURM_EXPORT_ENV" = NIL ]; then test -z "${UNRELATED_SECRET+x}" || exit 9; fi; '
            'until [ -f "$TEST_EVENTS.worker" ]; do sleep 0.1; done; printf "payload\\n" >>"$TEST_EVENTS"'
            if mode == "ray"
            else "-m example"
        ),
        nodes=2,
        gpus_per_node=4,
        account="test",
        partition="test",
        time_limit="00:01:00",
        container_image="/image.sqsh",
        container_mounts=f"{tmp_path}:{tmp_path}",
        container_name="test",
        repo_root=str(ROOT),
        container_workdir=str(tmp_path),
        ray_port=6379,
        log_path=str(tmp_path / "job_%j.out"),
        pip_install=not owned,
        container_remap_root=owned,
        ray_owns_container=owned,
        mode=mode,
        venv=venv,
        ray_runtime_env=ray_runtime_env,
        env=runtime_env,
    )
    syntax = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr
    result = subprocess.run(["bash"], input=script, text=True, capture_output=True, timeout=15)
    history = events.read_text().splitlines()
    if fail_visibility:
        assert result.returncode != 0
        assert "shared, mounted --log-dir" in result.stderr
        assert not set(history) & {"venv", "ray-setup", "discovery", "pip", "ray", "torchrun", "payload"}
    else:
        assert result.returncode == 0, result.stderr
        assert ("payload" if mode == "ray" else "torchrun") in history
        if owned:
            assert history.count("venv") == history.count("ray-setup") == history.count("discovery") == 2
    assert not list((tmp_path / "sig_42").glob(".visibility_*"))
    if owned:
        assert history.count("node-a:created") == history.count("node-b:created") == 1
        assert not any(line.endswith(":named") for line in history)


@pytest.mark.parametrize("failure", ["release", "readiness", "head-exit"])
def test_ray_owned_startup_failure_reaps_step_clients_and_tasks(tmp_path: Path, failure: str) -> None:
    commands = tmp_path / "bin"
    commands.mkdir()
    probe = tmp_path / "probe"
    probe.mkdir()
    for node in ("node-a", "node-b"):
        for owner in ("batch", "host"):
            (probe / f"{owner}_{node}").write_text("nonce\n")
    if failure == "release":
        # Both containers acknowledge successfully, but the batch cannot publish release.
        (probe / "release").mkdir()
    events = tmp_path / "events"
    terminated = tmp_path / "terminated"
    scripts = {
        "scontrol": "#!/usr/bin/env bash\nprintf 'node-a\\nnode-b\\n'\n",
        "getent": "#!/usr/bin/env bash\nprintf '127.0.0.1 STREAM node-a\\n'\n",
        "ray": """#!/usr/bin/env bash
printf 'ray\n' >>"$TEST_EVENTS"
if [ "$STARTUP_FAILURE" = head-exit ]; then exit 17; fi
exec sleep 60
""",
        "srun": f"#!{sys.executable}\n"
        + r"""
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

node = sys.argv[sys.argv.index("-w") + 1]
child: subprocess.Popen[bytes] | None = None
stopping = False

def terminate(signum: int, frame: object) -> None:
    global stopping
    stopping = True
    with Path(os.environ["TEST_TERMINATED"]).open("a") as output:
        output.write(node + "\n")
    if child is not None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

signal.signal(signal.SIGTERM, terminate)
# Model srun as a supervising client, not a tail-exec alias for its task.
child = subprocess.Popen(sys.argv[sys.argv.index("bash"):], start_new_session=True)
receipt = Path(os.environ["TEST_RECEIPTS"]) / (node + ".json")
receipt.write_text(json.dumps({"client": os.getpid(), "task": child.pid}))
if stopping:
    terminate(signal.SIGTERM, None)
sys.exit(child.wait())
""",
    }
    for name, source in scripts.items():
        path = commands / name
        path.write_text(source)
        path.chmod(0o755)
    activate = tmp_path / "activate"
    activate.write_text('printf "activation\\n" >>"$TEST_EVENTS"\n')
    environment = {
        **os.environ,
        "PATH": f"{commands}:{os.environ['PATH']}",
        "REPO_ROOT": str(ROOT),
        "CONTAINER_WORKDIR": str(tmp_path),
        "CONTAINER_IMAGE": "/fixture.sqsh",
        "CONTAINER_MOUNTS": f"{tmp_path}:{tmp_path}",
        "RAY_OWNS_CONTAINER": "1",
        "SLURM_JOB_NODELIST": "node-[a,b]",
        "SLURM_LOG_DIR": str(tmp_path),
        "POSTTRAIN_SIGNAL_PROBE_DIR": str(probe),
        "POSTTRAIN_SIGNAL_PROBE_TOKEN": "nonce",
        "SIGNAL_PATH_TIMEOUT_SECONDS": "60",
        # Only "readiness" must exhaust the poll. "head-exit" returns as soon as the head dies, so a long
        # poll costs nothing there but keeps a slow fake srun/ray startup from reading as a readiness timeout.
        "RAY_READY_ATTEMPTS": "2" if failure == "readiness" else "20",
        "RAY_READY_TIMEOUT_SECONDS": "1",
        "VENV_ACTIVATE": str(activate),
        "PREFLIGHT_CMD": "",
        "RAY_RUNTIME_ENV": 'printf "setup\\n" >>"$TEST_EVENTS"',
        "POSTTRAIN_RUNTIME_ENV": "",
        "POSTTRAIN_NIXL_AUTO": "0",
        "RUN_CMD": 'printf "payload\\n" >>"$TEST_EVENTS"',
        "STARTUP_FAILURE": failure,
        "TEST_EVENTS": str(events),
        "TEST_TERMINATED": str(terminated),
        "TEST_RECEIPTS": str(tmp_path),
    }
    process = subprocess.Popen(
        ["bash", str(UTILS / "launch_multinode.sh")],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, stderr = process.communicate(timeout=30)
        assert process.returncode == (17 if failure == "head-exit" else 1), stderr
        for node in ("node-a", "node-b"):
            assert (probe / f"container_{node}").read_text().strip() == "nonce"
            receipt = json.loads((tmp_path / f"{node}.json").read_text())
            for pid in receipt.values():
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)
        assert set(terminated.read_text().splitlines()) == (
            {"node-b"} if failure == "head-exit" else {"node-a", "node-b"}
        )
        history = events.read_text().splitlines() if events.exists() else []
        assert "payload" not in history
        if failure == "release":
            assert not history, "visibility failure must precede activation and setup"
    finally:
        # Emergency fixture cleanup is outside the lifecycle assertions above.
        for receipt_path in tmp_path.glob("node-*.json"):
            receipt = json.loads(receipt_path.read_text())
            with suppress(ProcessLookupError):
                os.killpg(receipt["task"], signal.SIGKILL)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.communicate(timeout=5)
