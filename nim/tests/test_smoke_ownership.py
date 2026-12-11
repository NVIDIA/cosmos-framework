# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("scenario", ["occupied", "success", "start-failed", "unready"])
def test_smoke_only_uses_its_own_container(tmp_path, scenario):
    """Exercise the real Make recipe with a daemon that records caller-owned IDs."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in {
        "uv": 'echo "$@" >> "$TRACE.uv"; echo workspace/reasoner-nano-bf16',
        "curl": 'if [ "$SCENARIO" = unready ]; then echo 503; else echo 200; fi',
        "docker": """
echo "$@" >> "$TRACE"
if [ "$1" = run ]; then
    shift
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --cidfile) cidfile=$2; shift ;;
            --name) [ "$2" != occupied ] || exit 125; shift ;;
        esac
        shift
    done
    echo own-container-id > "$cidfile"
    [ "$SCENARIO" != start-failed ] || exit 125
elif [ "$1" = inspect ]; then
    echo running
elif [ "$1" = port ]; then
    echo 127.0.0.1:49100
fi""",
    }.items():
        tool = tools / name
        tool.write_text("#!/bin/sh\n" + body + "\n")
        tool.chmod(0o755)
    trace = tmp_path / "docker-calls"
    outputs = tmp_path / "outputs"
    args = ["make", "reasoner-smoke-e2e", "RC=test-image", f"MODEL_ROOT={tmp_path}",
            f"TEST_OUTPUT_ROOT={outputs}", "SMOKE_READY_TIMEOUT=0"]
    if scenario == "unready":
        outputs.mkdir()
        (outputs / "result.json").write_text('{"http_status":200}')
    if scenario == "occupied":
        args.append("CONTAINER=occupied")
    env = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}", TRACE=str(trace), SCENARIO=scenario)
    run = subprocess.run(args, cwd=Path(__file__).resolve().parents[1], env=env, capture_output=True)
    calls = [line.split() for line in trace.read_text().splitlines()]
    assert calls[0][0] == "run"
    if scenario == "occupied":
        assert "--name" in calls[0] and "occupied" in calls[0]
        assert len(calls) == 1 and run.returncode != 0
    else:
        assert "--name" not in calls[0]
        assert calls[-1] == ["rm", "-f", "own-container-id"]
        assert all("own-container-id" in call for call in calls[1:])
        assert (run.returncode == 0) == (scenario == "success")
    if scenario == "success":
        assert "--no-project --python 3.12" in trace.with_suffix(".uv").read_text()
    if scenario == "unready":
        status, = outputs.glob("smoke.*/readiness.http")
        assert status.read_text().strip() == "503"
        assert not (status.parent / "result.json").exists()
