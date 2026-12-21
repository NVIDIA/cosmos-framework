# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native weight sync from a production trainer into owned agent serving, checked against a fresh engine.

Run in the agentic runtime image, with TMPDIR and RAY_TMPDIR on short scratch paths of this run (vLLM's
ZMQ socket paths must fit 107 bytes); one-node topologies may start a local Ray instance, ``colocated-2node``
runs as the head command of a two-node ``utils.launch_multinode.build_sbatch_script`` Ray launch:
python -m cosmos_framework.posttrain.tests.test_roles_rollout_agent_weight_sync_gpu \\
    --service service.json --data <SFT text/image dir> --output <dir> --topology colocated [--train-steps 1]

The policy is the SFT entrypoint's own setup (``make_setup``: Qwen3.6 HFModel under FSDP, its data source)
on a Ray grid; the rollout is ``AgentRolloutRole`` with TP=2 engines. After the initial sync, the policy
changes either by seeded noise on one parameter per engine-fused category (``--train-steps 0``) or by real
SFT optimizer steps, and syncs again. The test then writes exactly the streamed buckets as a checkpoint,
starts a reference engine on it through the same production serving path and requires every live
parameter on every TP worker of every replica to match it byte for byte, with identical greedy
tokens and logprobs. The engine before the update must differ (reverse control), and Role generations
carry the committed weight version.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path

import pytest

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json

TOPOLOGIES = {
    # One node, one GPU pool: the trainer's FSDP mesh and two TP=2 engines share four GPUs (CUDA IPC); the
    # engines sleep while the trainer owns the card.
    "colocated": {"policy": (1, 4), "rollout": (2, 2), "sleep_level": 2, "transport": None},
    # One node, separate pools of unequal size: one trainer GPU feeds a TP=2 engine over NIXL (routed fan-out).
    "disaggregated": {"policy": (1, 1), "rollout": (1, 2), "sleep_level": None, "transport": "nixl"},
    # Two nodes: a Qwen3.6 optimizer step (fp32 master weights and Adam state) needs eight GPUs; four TP=2
    # engines share them.
    "colocated-2node": {"policy": (1, 8), "rollout": (4, 2), "sleep_level": 2, "transport": None},
}


def _role_generation(rollout: object, tag: str) -> list[dict]:
    from cosmos_framework.posttrain.schema import ObsBundle

    prompts = [ObsBundle(id=f"{tag}-{index}", representations={"prompt": "Say ready."}) for index in range(2)]
    cells = rollout.generate(prompts, group=1, max_tokens=8).all()
    return [
        {"id": trajectory.group_id, "weight_version": trajectory.transitions[0].policy_info["weight_version"]}
        for batch in cells.values()
        for trajectory in batch
    ]


def run(service: Path, data: Path, output: Path, topology: str, train_steps: int) -> dict:
    import ray

    from cosmos_framework.configs.base.config import load_config
    from cosmos_framework.posttrain.control.loop.offload import onload_trainer
    from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup
    from cosmos_framework.posttrain.entrypoints.sft import make_setup, validate_config
    from cosmos_framework.posttrain.roles import roles
    from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole, start_serving
    from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig
    from cosmos_framework.posttrain.roles.rollout.serving.processes import AGENT_ACTOR_ENV
    from cosmos_framework.posttrain.tests.helpers import agent_weight_sync as tools

    shape = TOPOLOGIES[topology]
    colocated = shape["transport"] is None
    ray_tmpdir = os.environ.get("RAY_TMPDIR")
    if not ray_tmpdir:
        raise ValueError("set RAY_TMPDIR to a short scratch directory of this run")
    output.mkdir(parents=True, exist_ok=False)
    payload = json.loads(service.read_text())
    payload["proxy"]["output_dir"] = str(output / "serving")
    payload["runtime"].update(
        replicas=shape["rollout"][0],
        tensor_parallel_size=shape["rollout"][1],
        weight_updates=True,
        sleep_level=shape["sleep_level"],
    )
    runtime = RuntimeConfig(**payload["runtime"])
    model_name = payload["proxy"]["model"]
    resolved = output / "service.json"
    atomic_write_json(str(resolved), payload)
    opts = tools.sft_opts(runtime.model_path, data)
    rl = validate_config(load_config(tools.RECIPE, ["--", *opts]))

    rollout = roles.rollout("rollout", replicas=shape["rollout"][0], ranks=shape["rollout"][1])
    policy = roles.trainer("policy", replicas=1, ranks=shape["policy"][1], model_parallelism=(1, shape["policy"][1]))
    data_env = roles.env("data", replicas=1, ranks=shape["policy"][1])
    rollout_group = ActorGroup(
        (rollout,),
        lambda: {"rollout": AgentRolloutRole(str(resolved))},
        "agent_rollout",
        env_vars=AGENT_ACTOR_ENV,
        node_local_replicas=True,
    )
    policy_group = ActorGroup((policy, data_env), make_setup(tools.RECIPE, opts), "policy")
    groups = (
        [DeviceGroup((rollout_group, policy_group), "gpu", "shared")]
        if colocated
        else [DeviceGroup((rollout_group,), "gpu", "serving"), DeviceGroup((policy_group,), "gpu", "training")]
    )
    policy_cells = [(0, rank) for rank in range(shape["policy"][1])]
    report: dict = {"topology": topology, "train_steps": train_steps, "image": runtime.image, "timings": []}

    def on_policy(fn) -> list:
        return ray.get([policy._backend.actors[cell].run.remote(fn) for cell in policy_cells])

    try:
        tools.bind(groups, ray_tmpdir, weight_sync=True, transport=shape["transport"])
        connection, _identity = start_serving(rollout, runtime, model_name)
        token = (output / "serving/private/backend.token").read_text().strip()
        initial = tools.publish(rollout, policy, lambda: None, colocated=colocated, timings=report["timings"])
        report["initial_version"] = initial
        report["initial_generation"] = _role_generation(rollout, "initial")
        assert {row["weight_version"] for row in report["initial_generation"]} == {initial}
        before = tools.on_leaders(rollout, tools.engine_digests)

        if train_steps:
            update = lambda: report.setdefault(  # noqa: E731
                "train_metrics", on_policy(functools.partial(tools.train_steps, steps=train_steps, rl=rl))
            )
            expected = initial + train_steps
        else:
            update = lambda: on_policy(functools.partial(tools.perturb_and_stamp, iteration=initial + 1))  # noqa: E731
            expected = initial + 1
        updated = tools.publish(rollout, policy, update, colocated=colocated, timings=report["timings"])
        assert updated == expected, (updated, expected)
        report["updated_version"] = updated
        report["updated_generation"] = _role_generation(rollout, "updated")
        assert {row["weight_version"] for row in report["updated_generation"]} == {updated}
        after = tools.on_leaders(rollout, tools.engine_digests)
        generated = tools.on_leaders(
            rollout, functools.partial(tools.leader_generation, role="rollout", token=token, model=model_name)
        )
        rollout.close().all()
        # close() released every rank's staging; the actors themselves are still alive.
        report["rollout_torch_allocated_gib_after_close"] = [
            m["torch_allocated_gib"] for m in tools.on_all(rollout, tools.gpu_memory)
        ]
        assert not any(report["rollout_torch_allocated_gib_after_close"]), report[
            "rollout_torch_allocated_gib_after_close"
        ]

        reference_model = output / "reference-model"
        reference_model.mkdir()
        if colocated:
            onload_trainer(policy)
        exported = on_policy(
            functools.partial(tools.export_stream, directory=str(reference_model), model_path=runtime.model_path)
        )
        report["reference_export"] = next(item for item in exported if item is not None)
    finally:
        if rollout._backend is not None:
            rollout.close().all()
        ray.shutdown()

    expected_digests, expected_generation = tools.reference_engine(payload, reference_model, output, ray_tmpdir)

    report["live_parameters_per_worker"] = [len(worker) for worker in expected_digests]
    report["before_vs_reference"] = tools.differing_parameters(before[0], expected_digests)
    report["after_vs_reference"] = {
        replica: tools.differing_parameters(digests, expected_digests) for replica, digests in enumerate(after)
    }
    report["generation_matches_reference"] = [rows == expected_generation for rows in generated]
    atomic_write_json(str(output / "report.json"), report)
    assert report["before_vs_reference"], "the update changed no live parameter (reverse control)"
    assert all(not differing for differing in report["after_vs_reference"].values()), report["after_vs_reference"]
    assert all(report["generation_matches_reference"]), (generated, expected_generation)
    report["passed"] = True
    atomic_write_json(str(output / "report.json"), report)
    return report


@pytest.mark.L2
@pytest.mark.GPU
@pytest.mark.parametrize("topology", sorted(TOPOLOGIES))
def test_roles_rollout_agent_weight_sync_gpu(topology: str) -> None:
    names = ("POSTTRAIN_AGENT_SERVICE_CONFIG", "POSTTRAIN_AGENT_SFT_DATA", "POSTTRAIN_AGENT_WEIGHT_SYNC_OUTPUT")
    if not all(os.environ.get(name) for name in names) or os.environ.get("POSTTRAIN_AGENT_TOPOLOGY") != topology:
        pytest.skip("Requires the agentic runtime image on the GPUs of POSTTRAIN_AGENT_TOPOLOGY, Qwen3.6, SFT data")
    service, data, output = (Path(os.environ[name]) for name in names)
    steps = int(os.environ.get("POSTTRAIN_AGENT_WEIGHT_SYNC_TRAIN_STEPS", "0"))
    run(service, data, output / topology, topology, steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--topology", required=True, choices=sorted(TOPOLOGIES))
    parser.add_argument("--train-steps", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(args.service, args.data, args.output, args.topology, args.train_steps), indent=2))
