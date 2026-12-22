# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Fixed-version MOPD through the online loop, actor codec and single-turn SSE client, without GPUs."""

from __future__ import annotations

import asyncio
import atexit
import gc
import json
import math
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import ray

from cosmos_framework.posttrain.algorithm.annotators.advantage import GROUP_REWARD_MEAN, group_relative
from cosmos_framework.posttrain.algorithm.reward import resolve_reward_provider_catalog
from cosmos_framework.posttrain.checkpoint.data import restore_replica_states, snapshot_replica_states
from cosmos_framework.posttrain.comm import bulk
from cosmos_framework.posttrain.comm.codec import collect_bulk_refs, materialize_payload
from cosmos_framework.posttrain.comm.transfer.movers import resolve_mover
from cosmos_framework.posttrain.comm.weight_transfer import shared_model_identity
from cosmos_framework.posttrain.config.build import REPLICA_COUNT_ENV, REPLICA_INDEX_ENV
from cosmos_framework.posttrain.control.buffer import ExperienceBuffer
from cosmos_framework.posttrain.control.loop.mopd_single_turn import collect_for_scoring
from cosmos_framework.posttrain.control.loop.weight_sync import resume_generation, suspend_generation, weight_sync
from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
from cosmos_framework.posttrain.entrypoints import grpo
from cosmos_framework.posttrain.roles.env.arithmetic import DeterministicArithmeticDataset
from cosmos_framework.posttrain.roles.env.dataset import DatasetEnv
from cosmos_framework.posttrain.roles.reward import RewardWorker
from cosmos_framework.posttrain.roles.rollout import agent
from cosmos_framework.posttrain.roles.rollout.serving import single_turn
from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
from cosmos_framework.posttrain.roles.rollout.serving.config import ServiceHandle
from cosmos_framework.posttrain.roles.rollout.serving.families import SingleTurn
from cosmos_framework.posttrain.roles.rollout.serving.types import SINGLE_TURN_ENDPOINT, SINGLE_TURN_STREAM_HEADER
from cosmos_framework.posttrain.roles.rollout.serving.weights import ProxyWeightClient
from cosmos_framework.posttrain.roles.teacher.vllm import VLLMTeacher
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.tests.helpers.agent_service import service_config
from cosmos_framework.posttrain.tests.helpers.entry_loop import loop_config, mock_loop_env
from cosmos_framework.posttrain.tests.helpers.sft_packer import local_tokenizer
from cosmos_framework.posttrain.workers.grid import GridBackend
from cosmos_framework.posttrain.workers.ray import _HostImpl
from cosmos_framework.posttrain.workers.worker_group import CollectiveHandle

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SAMPLING = {"temperature": 1.0, "seed": 13}


class _Relay:
    """Hold response zero until the designated fast answer actually has a teacher likelihood."""

    def __init__(self) -> None:
        self.blocked = threading.Event()
        self.scored = threading.Event()
        self.cancelled = threading.Event()
        self.fail_teacher = False

    async def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == SINGLE_TURN_ENDPOINT and request.headers[SINGLE_TURN_STREAM_HEADER] == "stream"
        body = json.loads(request.content)
        version = body["weight_version"]
        index = body["seed"] - _SAMPLING["seed"]
        session = f"{body['rollout_replica']}:{index}"
        async with asyncio.timeout(5):
            if session == "0:0":
                self.blocked.set()
                try:
                    while self.fail_teacher or not self.scored.is_set():
                        await asyncio.sleep(0.005)
                except asyncio.CancelledError:
                    self.cancelled.set()
                    raise
            else:
                while not self.blocked.is_set():
                    await asyncio.sleep(0.005)
        token = body["seed"]
        choice = {
            "token_ids": [token],
            "text": "ok" if index else " ",
            "logprobs": {"content": [{"token": f"token_id:{token}", "logprob": -1 / token}]},
            "finish_reason": "stop" if index else "length",
            "weight_version_spans": [{"start": 0, "end": 1, "weight_version": str(version)}],
        }
        chunk = {"worker_id": "engine", "prompt_token_ids": body["prompt_token_ids"], "choices": [choice]}
        return httpx.Response(
            200,
            headers={
                "x-posttrain-engine-worker-id": "engine",
                "x-posttrain-weight-version": str(version),
                "x-posttrain-request-id": session,
            },
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )


def _likelihoods(prompts: list[dict[str, list[int]]], sampling: Any) -> list[SimpleNamespace]:
    """A tiny forced-token engine: log q(y) = -log(y+1) - log(y+2)."""
    assert sampling.prompt_logprobs == 0 and not sampling.detokenize
    outputs = []
    for prompt in prompts:
        ids = prompt["prompt_token_ids"]
        scores = [{i: {"logprob": -math.log((i + 1) * (i + 2))}} for i in ids[1:]]
        outputs.append(SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=[None, *scores]))
    return outputs


class _ScoringProbe:
    """In-process step boundary. Run the production scoring adapter before opening the slow stream."""

    supports_overlap: bool = True

    def __init__(self, relay: _Relay) -> None:
        self.relay = relay
        self.body = VLLMTeacher(SimpleNamespace(generate=_likelihoods), top_k=1, emit_sampled=True, emit_topk=False)
        self.handles: list[CollectiveHandle] = []
        self.received: dict[str, Trajectory] = {}
        self.ready_refs: set[bulk.BulkRef] = set()
        self.active = False

    @contextmanager
    def step(self, version: int, *, capacity: int) -> Iterator[_ScoringProbe]:
        self.received.clear()
        self.ready_refs.clear()
        self.active = True
        try:
            yield self
            assert len(self.received) == capacity
        finally:
            self.active = False

    def own(self, handle: CollectiveHandle) -> None:
        self.handles.append(handle)

    def check(self) -> None:
        if self.relay.fail_teacher and self.relay.scored.is_set():
            raise RuntimeError("teacher failed during the draw")

    def submit(self, handle: CollectiveHandle) -> None:
        try:
            packed = [row for r in range(2) for row in handle.ref_at(r, 0)]
            self.ready_refs.update(collect_bulk_refs(packed))
            rows = materialize_payload(packed, resolve_mover(relationship="same_process"))
            assert all(row.transitions[0].reward is None for row in rows)
            self.body.score(rows)
            for row in rows:
                assert row.id not in self.received and row.transitions[0].targets is not None
                self.received[row.id] = row
                if row.session == "0:1":
                    self.relay.scored.set()
        finally:
            handle.release()

    def finish(self, selected: CollectiveHandle) -> CollectiveHandle:
        self.own(selected)
        packed = [row for r in range(2) for row in selected.ref_at(r, 0)]
        assert self.ready_refs and self.ready_refs.isdisjoint(collect_bulk_refs(packed))
        rows = materialize_payload(packed, resolve_mover(relationship="same_process"))
        for row in rows:
            scored = self.received[row.id]
            assert row.session == scored.session and row.transitions[0].targets is None
            row.transitions[0].targets = scored.transitions[0].targets
        batch = CollectiveHandle({(0, 0): rows}, (1, 1))
        self.own(batch)
        return batch

    def batch_stats(self) -> dict[str, int]:
        return {"train/mopd_teacher/test/mopd_teacher_rows": len(self.received)}


class _Learner:
    def __init__(self, teacher: _ScoringProbe) -> None:
        self.teacher = teacher
        self.trained: list[list[Trajectory]] = []
        self.published: list[int] = []

    def iteration(self) -> int:
        return len(self.trained)

    def shared_weight_identity(self) -> str:
        return shared_model_identity(None)

    def push_weights(self, rollout: Any) -> None:
        assert not self.teacher.active
        self.published.append(self.iteration())

    def train(self, batch: CollectiveHandle, **kwargs: int) -> dict[str, float]:
        assert not self.teacher.active
        rows = materialize_payload(batch.ref_at(0, 0), resolve_mover(relationship="same_process"))
        self.trained.append(rows)
        return {"train/loss_avg": -sum(float(t.transitions[0].targets.sampled_logprobs[0]) for t in rows) / len(rows)}


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], SimpleNamespace]:
    """Keep GridBackend alignment and real actor ingress/egress. Replace only remote transport and devices."""

    def control_only(value: Any) -> Any:
        assert not isinstance(value, list), "the driver must not resolve prompt or trajectory shards"
        return value

    mock_loop_env(monkeypatch)
    monkeypatch.setattr(ray, "get", control_only)
    monkeypatch.setattr(bulk, "_STORE_REGISTRY", {})
    monkeypatch.setenv(REPLICA_COUNT_ENV, "2")
    path = service_config(tmp_path, replicas=2)
    config = json.loads(path.read_text())
    config["runtime"]["weight_updates"] = True
    config["proxy"].update(
        model_family=f"{SingleTurn.__module__}:SingleTurn", sampling=_SAMPLING, static_replica_placement=True
    )
    path.write_text(json.dumps(config))
    token = str(tmp_path / "serving/private/admin.token")
    connection = ServiceHandle("http://fixture", token, "fixture-model", "")
    monkeypatch.setattr(agent.AgentRolloutRole, "serving_connection", lambda self: connection)
    monkeypatch.setattr(ProxyWeightClient, "call", lambda self, path, **kwargs: {"fence": path})
    monkeypatch.setattr(SessionClient, "backend_identity", lambda self: {"logprobs_mode": "raw_logprobs"})
    monkeypatch.setattr(VLLMTeacher, "_sampling_params", lambda self: SimpleNamespace(**self._sampling_kwargs()))
    relay = _Relay()
    transport = httpx.MockTransport(relay.handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", transport.handle_async_request)
    teacher = _ScoringProbe(relay)
    shape = (2, 1)
    units = grpo.declare_wgs(1, shapes={"rollout": shape, "policy": (1, 1)}, replay_profile="mopd")
    hosts = {}
    for r in range(2):
        monkeypatch.setenv(REPLICA_INDEX_ENV, str(r))
        packer = DecoderOnlyLLMDataPacker()
        packer.tokenizer = local_tokenizer()
        role = agent.AgentRolloutRole(str(path), rollout_packer=packer)
        role.prepare_service("test")
        bodies: dict[str, Any] = {
            "rollout": role,
            "data": DatasetEnv(DeterministicArithmeticDataset(length=8), shard_index=r, shard_count=2),
            "rm": RewardWorker(
                [resolve_reward_provider_catalog("").build("nonempty")],
                annotators=[group_relative(group_size=2)],
                training_group_size=2,
            ),
        }
        if r == 0:
            bodies["replay"] = ExperienceBuffer()
        host = _HostImpl()
        atexit.unregister(host.drain_pending_releases)
        host.run_setup(
            lambda items=bodies: items, codec=True, materialize_names=("rollout",), replicas=2, replica_index=r
        )
        hosts[r, 0] = (str(r), SimpleNamespace(invoke=SimpleNamespace(remote=host.invoke)))
    backend = GridBackend(hosts, shape=shape, wg_shapes={n: (wg.replicas, wg.ranks) for n, wg in units.items()})
    for wg in units.values():
        wg._bind_backend(backend)
    units.update(teacher=teacher, policy=_Learner(teacher))
    cfg = loop_config(max_steps=1, prompts_per_step=2, group_size=2, save_every=0, colocated_offload=False)
    cfg.algorithm = "mopd"
    cfg.grid = SimpleNamespace(backend="ray", rollout_shape=lambda: shape)
    return units, cfg


def test_teacher_scores_before_a_slow_sibling_and_reward_preserves_source_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    units, cfg = _setup(tmp_path, monkeypatch)
    teacher, policy = units["teacher"], units["policy"]
    grpo.loop(units, cfg, str(tmp_path))
    assert policy.published == [0, 1]
    (rows,) = policy.trained
    assert [row.session for row in rows] == ["0:0", "0:1", "1:0", "1:1"]
    for row in rows:
        step = row.transitions[0]
        (token,) = step.action.tolist()
        assert step.algo_extra[GROUP_REWARD_MEAN] == pytest.approx(0.5)
        assert step.targets.sampled_logprobs.tolist() == pytest.approx([-math.log((token + 1) * (token + 2))])
    assert not any(map(len, bulk._STORE_REGISTRY.values()))
    for handle in teacher.handles:
        with pytest.raises(RuntimeError, match="released"):
            handle.ref_at(0, 0)


def test_retained_failure_releases_the_original_draw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    units, cfg = _setup(tmp_path, monkeypatch)
    materialize = single_turn.served_single_turn_trajectory
    original: list[weakref.ReferenceType[Any]] = []

    def drift_after_fast(obs: ObsBundle, sample: dict[str, Any], **kwargs: Any) -> Trajectory:
        if sample["session_id"] == "0:0":
            sample["weight_version"] += 1
        row = materialize(obs, sample, **kwargs)
        if row.session == "0:1":
            original.extend([weakref.ref(row), weakref.ref(obs)])
        return row

    monkeypatch.setattr(single_turn, "served_single_turn_trajectory", drift_after_fast)
    with pytest.raises(ValueError, match="admitted under weight version") as retained:
        grpo.loop(units, cfg, str(tmp_path))
    assert not units["policy"].trained and units["policy"].published == [0]
    assert not any(map(len, bulk._STORE_REGISTRY.values()))
    gc.collect()
    assert len(original) == 2 and all(ref() is None for ref in original)
    assert isinstance(retained.value.__cause__, ValueError)


def test_cancel_then_retry_the_same_draw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    units, cfg = _setup(tmp_path, monkeypatch)
    rollout, teacher = units["rollout"], units["teacher"]
    saved = snapshot_replica_states(units["data"])
    suspend_generation(rollout)
    weight_sync(rollout, units["policy"])
    assert resume_generation(rollout) == 0
    teacher.relay.fail_teacher = True
    prompts = units["data"].get_samples(1)
    try:
        with pytest.raises(RuntimeError, match="teacher failed"), teacher.step(0, capacity=4) as scoring:
            collect_for_scoring(rollout, prompts, group=2, version=0, scoring=scoring)
    finally:
        prompts.release()
    assert teacher.relay.cancelled.is_set()
    assert not any(map(len, bulk._STORE_REGISTRY.values()))
    submitted = set(teacher.received)
    teacher.relay.fail_teacher = False
    teacher.relay.blocked.clear()
    teacher.relay.scored.clear()
    restore_replica_states(units["data"], saved)
    grpo.loop(units, cfg, str(tmp_path))
    (rows,) = units["policy"].trained
    assert submitted and submitted <= {row.id for row in rows}
