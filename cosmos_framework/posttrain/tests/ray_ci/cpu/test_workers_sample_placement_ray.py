# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Pin the rollout generate edge's spread placement to a frozen oracle of the loop-side implementation."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import ray
import torch

from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
from cosmos_framework.posttrain.roles import roles
from cosmos_framework.posttrain.roles.rollout.chunks import SampleChunk
from cosmos_framework.posttrain.roles.rollout.vllm import VLLMRollout
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.tests.helpers.legacy_chunk_dispatch import legacy_generate_draw
from cosmos_framework.posttrain.utils.entry import replica_lead_values
from cosmos_framework.posttrain.workers import grid as grid_module
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle, Scatter, WorkerGroup

_GROUPS = (1, 4, 5)
_CHUNK_SIZES: tuple[int | None, ...] = (0, None, 1, 2)  # plus ``group`` itself, per group


def _chunk_sizes(engines: int, group: int) -> tuple[int | None, ...]:
    """The chunk sizes with a distinct placement outcome for this mesh and group."""
    if engines == 1 or group == 1:
        # Spread declines for every chunk size (one engine, or nothing to split) and the grid strips the
        # placement params before the grouped body call, so positive sizes repeat ``None``'s decline. Keep the
        # explicit opt-out (0, with its explicit-equals-omission check) and ``None`` (a would-spread value).
        return (0, None)
    return (*_CHUNK_SIZES, group)


class _BatchedModel:
    def __init__(self) -> None:
        self.llm_engine = SimpleNamespace(logger_manager=SimpleNamespace(stat_loggers=[]))
        self.calls: list[list[tuple[Any, int, int | None]]] = []

    def generate(self, requests: list[Any], params: Any) -> list[Any]:
        # Grouped generation passes one SamplingParams for every request; spread passes one per request.
        per_request = params if isinstance(params, list) else [params] * len(requests)
        self.calls.append([(request, par.n, getattr(par, "seed", None)) for request, par in zip(requests, per_request)])
        return [
            SimpleNamespace(
                prompt_token_ids=[1],
                outputs=[
                    SimpleNamespace(
                        index=i, token_ids=[], logprobs=[], text=f"{request}:{getattr(par, 'seed', None)}:{i}"
                    )
                    for i in reversed(range(par.n))
                ],
            )
            for request, par in zip(requests, per_request, strict=True)
        ]


class _Rollout(VLLMRollout):
    chunk_calls: list[list[tuple[str, int, int, int]]]

    def generate_chunks(self, group: int, chunks: list[SampleChunk], *prompts: ObsBundle) -> list[Trajectory]:
        self.__dict__.setdefault("chunk_calls", []).append([(c.prompt_id, c.start, c.count, c.version) for c in chunks])
        return super().generate_chunks(group, chunks, *prompts)

    def take_calls(self) -> dict[str, list[Any]]:
        taken = {"model": list(self.model.calls), "chunks": list(self.__dict__.get("chunk_calls", []))}
        self.model.calls.clear()
        self.__dict__["chunk_calls"] = []
        return taken


class _PromptSource:
    def draw(self, spec: tuple[str, int]) -> list[ObsBundle]:
        prefix, count = spec
        marker = torch.tensor([7])  # [1]
        return [
            ObsBundle(id=f"{prefix}-{i}", representations={"prompt": f"{prefix}-{i}", "marker": marker})
            for i in range(count)
        ]


class _Sink:
    def inspect(self, rows: list[Trajectory]) -> list[tuple[str, str | None, str]]:
        for row in rows:
            assert row.transitions[0].obs.representations["marker"].tolist() == [7]
            assert row.transitions[0].policy_info["prompt_ids"].tolist() == [1]
        return [(row.id, row.group_id, row.transitions[0].policy_info["completion_text"]) for row in rows]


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
    return {"data": _PromptSource(), "rollout": rollout, "sink": _Sink()}


@pytest.fixture(scope="module")
def ray_session() -> Iterator[None]:
    # One local Ray runtime serves every mesh in this module; each mesh tears down its own actors.
    ray.init(address="local", num_cpus=4, include_dashboard=False)
    try:
        yield
    finally:
        ray.shutdown()


@pytest.fixture
def mesh(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, ray_session: None
) -> Iterator[tuple[Any, Any, Any]]:
    engines, tp = request.param
    spawn_grid = grid_module.spawn_grid

    def spawn_with_gloo(*args: Any, **kwargs: Any) -> Any:
        kwargs["init_dist"] = tp > 1
        return spawn_grid(*args, **kwargs)

    # Function-scoped: the spawn patch is undone at the end of each test, before the next mesh binds.
    monkeypatch.setattr(grid_module, "spawn_grid", spawn_with_gloo)
    rollout = roles.rollout("rollout", replicas=engines, ranks=tp)
    data = roles.env("data", replicas=engines)
    sink = roles.reward("sink", replicas=engines, needs_bulk=True)
    try:
        bind_device_groups(
            [DeviceGroup(actor_groups=(ActorGroup(members=(data, rollout, sink), setup=_setup),), device="cpu")],
            backend="ray",
            threshold=0,
        )
        yield rollout, data, sink
    finally:
        # Kill this mesh's actors so the next mesh starts from fresh actor processes on the shared runtime.
        actors = {
            id(a): a for wg in (rollout, data, sink) if wg._backend is not None for a in wg._backend.actors.values()
        }
        for actor in actors.values():
            ray.kill(actor, no_restart=True)


def _record(rollout: WorkerGroup, sink: WorkerGroup, result: Any) -> dict[str, Any]:
    """Everything observable about one draw: assembled rows, every lane's engine calls and metric keys."""
    rows = replica_lead_values(sink.inspect(result))
    calls = rollout.take_calls().all()
    metric_keys = {cell: sorted(m) for cell, m in rollout.take_engine_metrics().all().items()}
    return {"rows": rows, "calls": calls, "metric_keys": metric_keys, "shape": result.shape}


def _layouts(engines: int, tag: str) -> dict[str, list[tuple[str, int]]]:
    return {
        "full": [(f"{tag}-full-c{cell}", 2) for cell in range(engines)],
        # Dynamic-sampling refills draw nothing on satisfied cells (grpo.py Scatter refill).
        "idle refill": [(f"{tag}-idle-c{cell}", 0 if cell == 0 else 3) for cell in range(engines)],
    }


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "mesh",
    [(1, 1), (2, 1), (3, 1), (2, 2)],
    ids=["engines1-tp1", "engines2-tp1", "engines3-tp1", "engines2-tp2"],
    indirect=True,
)
def test_spread_placement_matches_legacy_generate_draw(mesh: tuple[Any, Any, Any]) -> None:
    rollout, data, sink = mesh
    engines = rollout.replicas
    for group in _GROUPS:
        for chunk_size in _chunk_sizes(engines, group):
            for layout, specs in _layouts(engines, f"g{group}-s{chunk_size}").items():
                a = data.draw(Scatter(specs))
                b = data.draw(Scatter(specs))
                assert isinstance(a, CollectiveHandle) and isinstance(b, CollectiveHandle)
                legacy = _record(
                    rollout,
                    sink,
                    legacy_generate_draw(
                        rollout, a, group=group, chunk_size=chunk_size, version=0, data_replicas=engines
                    ),
                )
                knobs = {} if chunk_size == 0 else {"chunk_size": chunk_size, "version": 0}
                new = _record(rollout, sink, rollout.generate(b, group=group, **knobs))
                case = (group, chunk_size, layout)
                assert new["calls"] == legacy["calls"], case
                assert new["rows"] == legacy["rows"], case
                assert new["shape"] == legacy["shape"], case
                assert new["metric_keys"] == legacy["metric_keys"], case
                if chunk_size == 0:
                    # An explicit opt-out with the placement kwargs present is the grouped body call.
                    b2 = data.draw(Scatter(specs))
                    explicit = _record(rollout, sink, rollout.generate(b2, group=group, chunk_size=0, version=0))
                    assert explicit == legacy, case


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mesh", [(2, 1)], ids=["engines2-tp1"], indirect=True)
def test_spread_failures_match_legacy(mesh: tuple[Any, Any, Any]) -> None:
    rollout, data, sink = mesh
    specs = [("v-c0", 2), ("v-c1", 2)]
    legacy = legacy_generate_draw(
        rollout, data.draw(Scatter(specs)), group=2, chunk_size=None, version=1, data_replicas=2
    )
    with pytest.raises(RuntimeError, match="weight version"):
        replica_lead_values(sink.inspect(legacy))
    new = rollout.generate(data.draw(Scatter(specs)), group=2, chunk_size=None, version=1)
    with pytest.raises(RuntimeError, match="weight version"):
        replica_lead_values(sink.inspect(new))
    rollout.take_calls().all()

    # The same prefix on both cells produces duplicate prompt ids across sources.
    duplicated = [("dup", 2), ("dup", 2)]
    with pytest.raises(ValueError, match="unique nonempty prompt id"):
        legacy_generate_draw(
            rollout, data.draw(Scatter(duplicated)), group=2, chunk_size=None, version=0, data_replicas=2
        )
    with pytest.raises(ValueError, match="unique nonempty prompt id"):
        rollout.generate(data.draw(Scatter(duplicated)), group=2, chunk_size=None, version=0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mesh", [(2, 1)], ids=["engines2-tp1"], indirect=True)
def test_spread_requires_one_prompt_source_per_engine(mesh: tuple[Any, Any, Any]) -> None:
    rollout, _, _ = mesh
    prompts = CollectiveHandle({(0, 0): ray.put([ObsBundle(id="a", representations={"prompt": "a"})])}, (1, 1))
    with pytest.raises(ValueError, match="prompt source"):
        rollout.generate(prompts, group=2, chunk_size=None, version=0)
