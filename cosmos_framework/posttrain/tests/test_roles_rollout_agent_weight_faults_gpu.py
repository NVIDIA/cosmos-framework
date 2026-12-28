# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A weight publication that fails part-way leaves no engine serving: every lane refuses to resume.

Run in the agentic runtime image on one node (four GPUs: the SFT recipe's Qwen3.6 policy under FSDP and
two TP=2 engines on the same cards), with TMPDIR and RAY_TMPDIR on short scratch paths of this run:
python -m cosmos_framework.posttrain.tests.test_roles_rollout_agent_weight_faults_gpu \\
    --service service.json --data <SFT text/image dir> --output <dir> --fault partial-replica

After a successful initial publication, one fault is injected into replica 1 and the next publication
(seeded noise on the policy, as the weight-sync E2E does) must fail:

- ``wrong-uuid``: one rank names another GPU for its staged bucket, so a TP worker cannot open its handle;
- ``partial-replica``: replica 1 fails on its third bucket while replica 0 receives every bucket;
- ``worker-exit``: one of replica 1's vLLM worker processes is killed.

Then generation does not resume (``resume_generation``, the loop's own step, fails), the Proxy's
admission stays closed and refuses a new session, and a further stream is refused until the service is
relaunched (a relaunch republishes in full). A worker that exits fails the publication at its pause and
then the resume's check that every tensor-parallel worker answers.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json

FAULTS = ("wrong-uuid", "partial-replica", "worker-exit")
FAULTY_REPLICA = 1


def _wrong_uuid(host: Any) -> str | None:
    body = host._bodies["rollout"]
    if body.replica != FAULTY_REPLICA or body.rank != 1:
        return None
    body._gpu_uuid = lambda: "GPU-00000000-0000-0000-0000-000000000000"
    return f"replica {body.replica} rank {body.rank} stages under a foreign GPU UUID"


def _partial_replica(host: Any) -> str | None:
    body = host._bodies["rollout"]
    if body.replica != FAULTY_REPLICA:
        return None
    sink, calls = body._engine_sink, [0]

    def failing_sink(state: dict) -> Any:
        calls[0] += 1
        if calls[0] == 3:
            raise RuntimeError("injected failure on the third bucket")
        return sink(state)

    body._engine_sink = failing_sink
    return f"replica {body.replica} rank {body.rank} fails its third bucket"


def _worker_exit(host: Any) -> str | None:
    import psutil

    body = host._bodies["rollout"]
    if body.replica != FAULTY_REPLICA or body.rank != 0:
        return None
    processes = psutil.Process(body.process.pid).children(recursive=True)
    workers = [p for p in processes if "worker" in " ".join([p.name(), *p.cmdline()]).lower()]
    victim = workers[-1] if workers else processes[-1]
    described = f"{victim.pid} {victim.name()} {' '.join(victim.cmdline())[:120]}"
    victim.kill()
    return f"killed {described}"


def _stream_outcome(host: Any) -> str:
    body = host._bodies["rollout"]
    try:
        body.set_bucket_plan(body._weight_backend.plan(), version=body._weight_version + 1)
    except Exception as error:  # noqa: BLE001 -- the refusal is the observed outcome
        return f"refused: {type(error).__name__}: {error}"
    return "accepted"


def run(service: Path, data: Path, output: Path, fault: str) -> dict:
    import functools

    import ray

    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.posttrain.control.loop.weight_sync import resume_generation
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup
    from cosmos_framework.posttrain.entrypoints.sft import make_setup, validate_config
    from cosmos_framework.posttrain.roles import roles
    from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole, start_serving
    from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
    from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig
    from cosmos_framework.posttrain.roles.rollout.serving.processes import AGENT_ACTOR_ENV
    from cosmos_framework.posttrain.tests.helpers import agent_weight_sync as tools

    inject = {"wrong-uuid": _wrong_uuid, "partial-replica": _partial_replica, "worker-exit": _worker_exit}[fault]
    ray_tmpdir = os.environ.get("RAY_TMPDIR")
    if not ray_tmpdir:
        raise ValueError("set RAY_TMPDIR to a short scratch directory of this run")
    output.mkdir(parents=True, exist_ok=False)
    payload = json.loads(service.read_text())
    payload["proxy"]["output_dir"] = str(output / "serving")
    payload["runtime"].update(replicas=2, tensor_parallel_size=2, weight_updates=True, sleep_level=2)
    runtime = RuntimeConfig(**payload["runtime"])
    resolved = output / "service.json"
    atomic_write_json(str(resolved), payload)
    opts = tools.sft_opts(runtime.model_path, data)
    validate_config(load_config(tools.RECIPE, ["--", *opts]))
    rollout = roles.rollout("rollout", replicas=2, ranks=2)
    policy = roles.trainer("policy", replicas=1, ranks=4, model_parallelism=(1, 4))
    data_env = roles.env("data", replicas=1, ranks=4)
    groups = [
        DeviceGroup(
            (
                ActorGroup(
                    (rollout,),
                    lambda: {"rollout": AgentRolloutRole(str(resolved))},
                    "agent_rollout",
                    env_vars=AGENT_ACTOR_ENV,
                    node_local_replicas=True,
                ),
                ActorGroup((policy, data_env), make_setup(tools.RECIPE, opts), "policy"),
            ),
            "gpu",
            "shared",
        )
    ]
    report: dict = {"fault": fault, "timings": []}
    try:
        tools.bind(groups, ray_tmpdir, weight_sync=True, transport=None)
        cells = sorted(policy._backend.actors)
        connection, _identity = start_serving(rollout, runtime, payload["proxy"]["model"])
        report["initial_version"] = tools.publish(
            rollout, policy, lambda: None, colocated=True, timings=report["timings"]
        )
        report["injected"] = [note for note in tools.on_all(rollout, inject) if note is not None]
        assert report["injected"], f"fault {fault} found no target on replica {FAULTY_REPLICA}"

        def perturb() -> object:
            probe = functools.partial(tools.perturb_and_stamp, iteration=report["initial_version"] + 1)
            return ray.get([policy._backend.actors[cell].run.remote(probe) for cell in cells])

        try:
            tools.publish(rollout, policy, perturb, colocated=True, timings=report["timings"])
        except Exception as error:  # noqa: BLE001 -- the failed publication is the observed outcome
            report["publication_error"] = f"{type(error).__name__}: {str(error)[:600]}"
        try:
            report["resume"] = f"resumed version {resume_generation(rollout)}"
        except Exception as error:  # noqa: BLE001 -- the refusal is the observed outcome
            report["resume"] = f"refused: {type(error).__name__}: {str(error)[:600]}"
        report["new_stream"] = tools.on_all(rollout, _stream_outcome)
        client = SessionClient(connection.proxy_url, connection.admin_token_file)
        report["admission"] = client.admission()
        try:
            client.request(
                "", {"attempt_id": "fault-probe", "agent": "probe", "task_id": "probe", "purpose": "evaluation"}
            )
            report["new_session"] = "created"
        except urllib.error.HTTPError as error:
            report["new_session"] = f"HTTP {error.code}"
    finally:
        atomic_write_json(str(output / "report.json"), report)
        if rollout._backend is not None:
            rollout.close().all()
        ray.shutdown()
    assert "publication_error" in report, "the publication succeeded despite the fault"
    assert report["resume"].startswith("refused"), report["resume"]
    assert all(outcome.startswith("refused") for outcome in report["new_stream"]), report["new_stream"]
    assert report["admission"]["open"] is False and report["new_session"] == "HTTP 503", report
    report["passed"] = True
    atomic_write_json(str(output / "report.json"), report)
    return report


@pytest.mark.L2
@pytest.mark.GPU
@pytest.mark.parametrize("fault", FAULTS)
def test_roles_rollout_agent_weight_faults_gpu(fault: str) -> None:
    names = ("POSTTRAIN_AGENT_SERVICE_CONFIG", "POSTTRAIN_AGENT_SFT_DATA", "POSTTRAIN_AGENT_WEIGHT_FAULT_OUTPUT")
    if not all(os.environ.get(name) for name in names):
        pytest.skip("Requires the agentic runtime image on one 4-GPU node, Qwen3.6 and SFT data")
    service, data, output = (Path(os.environ[name]) for name in names)
    run(service, data, output / fault, fault)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fault", required=True, choices=FAULTS)
    args = parser.parse_args()
    print(json.dumps(run(args.service, args.data, args.output, args.fault), indent=2))
