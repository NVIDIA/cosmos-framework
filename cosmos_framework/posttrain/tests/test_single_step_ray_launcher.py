# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Execute the native node supervisor against owned, lightweight fake Ray daemons."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from cosmos_framework.posttrain.utils.launch_multinode import build_sbatch_script

NODE_SCRIPT = Path(__file__).parents[1] / "utils/launch_multinode_node.sh"


@pytest.mark.parametrize("nodes", [1, 2])
def test_single_step_render_owns_all_gpus_without_attach_or_overlap(nodes, tmp_path):
    script = build_sbatch_script(
        run="python -m native.driver --setting 'value with space'",
        nodes=nodes,
        gpus_per_node=4,
        account="test-account",
        partition="configured",
        time_limit="00:15:00",
        container_image="/image with space.sqsh",
        container_mounts="/shared:/shared",
        container_name="native",
        repo_root="/shared/repo",
        ray_port=26379,
        log_path="/shared/logs/%j.out",
        mode="ray-single-step",
        pip_install=False,
        env={"LITERAL": "$(must_not_execute)"},
    )
    path = tmp_path / "job.sh"
    path.write_text(script)
    subprocess.run(["bash", "-n", str(path)], check=True)
    assert f"--nodes={nodes} --ntasks={nodes} --ntasks-per-node=1 --gpus-per-task=4" in script
    assert "--kill-on-bad-exit=1" in script
    assert "--overlap" not in script and "container-keeper" not in script
    assert "launch_multinode_node.sh" in script
    assert "SIGUSR1_RECEIVED" in script and "wait $_lp\nwait $_lp" in script
    assert "mktemp -d" in script and "POSTTRAIN_MOUNT_PROBE=" in script
    assert "CUDA_VISIBLE_DEVICES=" not in script


@pytest.mark.parametrize(("nodes", "failure"), [(1, ""), (2, ""), (2, "preflight"), (2, "driver"), (2, "worker")])
def test_node_supervisor_barrier_lifecycle_and_failures(tmp_path, nodes, failure):
    fake_ray = tmp_path / "fake_ray.py"
    fake_ray.write_text(
        """import os, pathlib, signal, sys, time
root=pathlib.Path(os.environ['NODE_RUN_DIR']); node=os.environ['SLURM_NODEID']
if sys.argv[1]=='status':
    raise SystemExit(0 if (root/'daemon-0').exists() else 1)
assert sys.argv[1]=='start' and '--block' in sys.argv
assert all((root/f'preflight-{i}').exists() for i in range(int(os.environ['NNODES'])))
if os.environ['TEST_FAILURE']=='worker' and node=='1': raise SystemExit(9)
(root/f'daemon-{node}').write_text('owned')
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
while True: time.sleep(.05)
"""
    )
    driver = tmp_path / "driver.py"
    driver.write_text(
        """import json, os, pathlib, time
root=pathlib.Path(os.environ['NODE_RUN_DIR']); deadline=time.monotonic()+10
while not all((root/f'daemon-{i}').exists() for i in range(int(os.environ['NNODES']))):
    assert time.monotonic()<deadline
    time.sleep(.05)
assert os.environ['SLURM_NODEID']=='0'
assert os.environ['OVERRIDE']=='literal value'
(root/'driver.json').write_text(json.dumps({'nodes':int(os.environ['NNODES']),'address':os.environ['RAY_ADDRESS']}))
raise SystemExit(7 if os.environ['TEST_FAILURE']=='driver' else 0)
"""
    )
    env = {
        **os.environ,
        "NODE_RUN_DIR": str(tmp_path),
        "CONTAINER_WORKDIR": str(tmp_path),
        "NNODES": str(nodes),
        "GPUS_PER_NODE": "4",
        "RAY_HEAD_IP": "127.0.0.1",
        "RAY_PORT": "26379",
        "TEST_FAILURE": failure,
        "FAKE_RAY": str(fake_ray),
        "TEST_PYTHON": sys.executable,
        "RAY_RUNTIME_ENV": 'ray() { "$TEST_PYTHON" "$FAKE_RAY" "$@"; }; export OVERRIDE=first',
        "POSTTRAIN_RUNTIME_ENV": "export OVERRIDE='literal value'",
        "RUN_CMD": f'"{sys.executable}" "{driver}"',
        "PREFLIGHT_CMD": 'if [ "$TEST_FAILURE" = preflight ] && [ "$SLURM_NODEID" = 1 ]; then exit 6; fi',
        "PREFLIGHT_TIMEOUT_SECONDS": "5",
        "RAY_READY_TIMEOUT_SECONDS": "2",
        "RAY_READY_ATTEMPTS": "5",
        "POSTTRAIN_INSTALL_RUNTIME": "0",
        "POSTTRAIN_MOUNT_PROBE": "true",
        "VENV_ACTIVATE": "",
    }
    processes, logs = [], []
    try:
        for node in range(nodes):
            log = (tmp_path / f"log-{node}").open("w")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    ["bash", str(NODE_SCRIPT)],
                    env={**env, "SLURM_NODEID": str(node)},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            )
        codes = [p.wait(timeout=20) for p in processes]
        assert all((code == 0) == (not failure) for code in codes), [p.read_text() for p in tmp_path.glob("log-*")]
        assert all((tmp_path / f"exit-{i}").exists() for i in range(nodes))
        if failure == "preflight":
            assert not list(tmp_path.glob("daemon-*")) and not (tmp_path / "driver.json").exists()
        elif failure != "worker":
            result = json.loads((tmp_path / "driver.json").read_text())
            assert result == {"nodes": nodes, "address": "127.0.0.1:26379"}
            assert (tmp_path / "driver-status").read_text().strip() == ("7" if failure == "driver" else "0")
    finally:
        # Only these test-owned process groups; never a global ray stop/pkill.
        for proc in processes:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for log in logs:
            log.close()
