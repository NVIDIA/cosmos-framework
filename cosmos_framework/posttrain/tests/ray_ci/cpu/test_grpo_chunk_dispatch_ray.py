# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise static sample placement, TP workers, bulk routing and group assembly on CPU."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import ray
import torch

from cosmos_framework.posttrain.config.rl import RolloutConfig
from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
from cosmos_framework.posttrain.roles import roles
from cosmos_framework.posttrain.roles.rollout.vllm import VLLMRollout
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.tests.helpers.ray_runtime import kill_ray_resources, module_ray_runtime
from cosmos_framework.posttrain.utils.entry import replica_lead_values
from cosmos_framework.posttrain.workers import grid as grid_module
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Scatter


class _BatchedModel:
    def __init__(self) -> None:
        self.llm_engine = SimpleNamespace(logger_manager=SimpleNamespace(stat_loggers=[]))
        self.calls: list[list[int]] = []

    def generate(self, requests: list[str], params: list[Any]) -> list[Any]:
        self.calls.append([par.n for par in params])
        return [
            SimpleNamespace(
                prompt_token_ids=[1],
                outputs=[
                    SimpleNamespace(index=i, token_ids=[], logprobs=[], text=str(par.seed + i))
                    for i in reversed(range(par.n))
                ],
            )
            for _, par in zip(requests, params, strict=True)
        ]


class _Rollout(VLLMRollout):
    def calls(self) -> list[list[int]]:
        return self.model.calls


class _PromptSource:
    def draw(self, prefix: str) -> list[ObsBundle]:
        marker = torch.tensor([7])  # [1]
        return [ObsBundle(id=f"{prefix}-{i}", representations={"prompt": prefix, "marker": marker}) for i in range(2)]


class _Sink:
    def inspect(self, rows: list[Trajectory]) -> list[str]:
        for row in rows:
            assert row.transitions[0].obs.representations["marker"].tolist() == [7]
            assert row.transitions[0].policy_info["prompt_ids"].tolist() == [1]
        return [row.id for row in rows]


def _setup() -> dict[str, Any]:
    packer = Mock()
    packer.adds_special_tokens.return_value = False
    packer.get_rollout_input.side_effect = lambda obs: obs.representations["prompt"]
    # Install the sampling API for this isolated CPU Ray actor, including per-request sampling parameters.
    patch.dict(
        sys.modules,
        {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=2)),
        },
    ).start()
    rollout = _Rollout(_BatchedModel(), packer=packer, engine_metrics=True)
    return {
        "data": _PromptSource(),
        "rollout": rollout,
        "sink": _Sink(),
    }


@pytest.fixture(scope="module")
def ray_cluster() -> Iterator[None]:
    with module_ray_runtime(num_cpus=4):
        yield


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("tp", [1, 2])
def test_static_batches_route_ragged_groups_to_original_cells(
    ray_cluster: None, tp: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn_grid = grid_module.spawn_grid

    def spawn_with_gloo(*args: Any, **kwargs: Any) -> Any:
        kwargs["init_dist"] = tp > 1
        return spawn_grid(*args, **kwargs)

    monkeypatch.setattr(grid_module, "spawn_grid", spawn_with_gloo)
    rollout = roles.rollout("rollout", replicas=2, ranks=tp)
    data = roles.env("data", replicas=2)
    sink = roles.reward("sink", replicas=2, needs_bulk=True)
    try:
        bind_device_groups(
            [DeviceGroup(actor_groups=(ActorGroup(members=(data, rollout, sink), setup=_setup),), device="cpu")],
            backend="ray",
            threshold=0,
        )
        prompts = data.draw(Scatter(["a", "b"]))
        assert isinstance(prompts, CollectiveHandle)
        result = rollout.generate(prompts, group=5, chunk_size=2, version=0)
        assert replica_lead_values(sink.inspect(result)) == [
            [f"{prefix}-{i}_k{k}" for i in range(2) for k in range(5)] for prefix in ("a", "b")
        ]
        calls = replica_lead_values(rollout.calls())
        assert all(len(lane) == 1 and sum(lane[0]) == 10 for lane in calls)

        prompts = data.draw(Scatter(["c", "d"]))
        assert isinstance(prompts, CollectiveHandle)
        result = rollout.generate(prompts, group=4, chunk_size=RolloutConfig().chunk_size, version=0)
        assert replica_lead_values(sink.inspect(result)) == [
            [f"{prefix}-{i}_k{k}" for i in range(2) for k in range(4)] for prefix in ("c", "d")
        ]
        assert all(lane[1] == [2] * 4 for lane in replica_lead_values(rollout.calls()))
        prompts = data.draw(Scatter(["e", "f"]))
        assert isinstance(prompts, CollectiveHandle)
        failed = rollout.generate(prompts, group=2, chunk_size=None, version=1)
        with pytest.raises(RuntimeError, match="weight version"):
            replica_lead_values(sink.inspect(failed))
    finally:
        kill_ray_resources(data, rollout, sink)


@pytest.mark.L0
@pytest.mark.CPU
def test_sparse_source_assembles_independently_of_unrelated_engines(ray_cluster: None) -> None:
    rollout = None
    try:
        rollout = roles.rollout("rollout", replicas=4)
        actors = ActorGroup(members=(rollout,), setup=lambda: {"rollout": _setup()["rollout"]})
        bind_device_groups([DeviceGroup(actor_groups=(actors,), device="cpu")], backend="ray")
        # Engines 0 and 1 serve source 0. A missing prompt fails generation on engines 2 and 3.
        prompts = CollectiveHandle(
            {
                (0, 0): ray.put([ObsBundle(id="a", representations={"prompt": "a"})]),
                (1, 0): ray.put([ObsBundle(id="b")]),
                (2, 0): ray.put([]),
                (3, 0): ray.put([]),
            },
            (4, 1),
        )
        result = rollout.generate(prompts, group=2, chunk_size=1, version=0)
        assert [row.id for row in ray.get(result.ref_at(0, 0))] == ["a_k0", "a_k1"]
        with pytest.raises(KeyError, match="prompt"):
            ray.get(result.ref_at(1, 0))
    finally:
        kill_ray_resources(rollout)
