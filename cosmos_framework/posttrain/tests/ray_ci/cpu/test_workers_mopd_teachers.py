# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""MOPD's real Ray dispatch: two reward shards, a ranked teacher, a CPU client and one replay."""

from __future__ import annotations

import hashlib
import threading
import time
import weakref
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import ray
import torch
from ray.exceptions import RayError

from cosmos_framework.posttrain.algorithm.mopd.objectives import make_mopd_objective
from cosmos_framework.posttrain.algorithm.mopd.recorded import MOPDRow, make_recorded_mopd_objective, row_trajectory
from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
from cosmos_framework.posttrain.config.mopd import DistillationConfig, MOPDConfig, ObjectiveConfig, RoutingConfig
from cosmos_framework.posttrain.control.buffer import ExperienceBuffer
from cosmos_framework.posttrain.control.loop.mopd import TeacherPool
from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups
from cosmos_framework.posttrain.data.packer.agent_episode import SamplingContract, read_episode
from cosmos_framework.posttrain.data.packer.base import DataPacker
from cosmos_framework.posttrain.entrypoints.mopd import attach_teachers
from cosmos_framework.posttrain.roles import roles
from cosmos_framework.posttrain.roles.teacher.base import TeacherRankStatus, TeacherScoreResult
from cosmos_framework.posttrain.roles.teacher.pool import RoutedTeacher
from cosmos_framework.posttrain.roles.teacher.remote import RemoteVLLMEngine
from cosmos_framework.posttrain.roles.teacher.vllm import VLLMTeacher, _rank_world
from cosmos_framework.posttrain.schema import ObsBundle, Status, Trajectory, Transition
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, write_episode
from cosmos_framework.posttrain.tests.helpers.mopd_fsdp_lifecycle import TokenPacker, ToyLM
from cosmos_framework.posttrain.tests.helpers.ppo_rows import ToyPolicy
from cosmos_framework.posttrain.tests.helpers.ray_runtime import module_ray_runtime
from cosmos_framework.posttrain.tests.helpers.teacher_server import SERVED_MODEL, TeacherServer
from cosmos_framework.posttrain.utils.entry import resolve_all
from cosmos_framework.posttrain.workers import grid
from cosmos_framework.posttrain.workers.worker_group import (
    CollectiveHandle,
    Scatter,
    WorkerGroup,
    release_result_handles,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_SHARDS = [[(3, "b"), (1, "a")], [(4, "a"), (2, "b")]]
_Mesh = tuple[TeacherPool, dict[str, WorkerGroup]]


@ray.remote
class _Rendezvous:
    """Only the two engine leaders participate. Serial scoring cannot complete this barrier."""

    def __init__(self) -> None:
        self.barrier = threading.Barrier(2, timeout=20)

    def meet(self) -> None:
        self.barrier.wait()


class _Engine:
    """A small conditional distribution, with different next-token predictions for the two domains."""

    def __init__(self, name: str) -> None:
        self.shift = 1 if name == "a" else -1
        self.gate: Any = None
        self.truncate = False
        self.calls: list[tuple[float, float]] = []

    def generate(self, prompts: list[dict], sampling_params: Any) -> list[Any]:
        begin = time.monotonic()
        if self.gate is not None and _rank_world()[0] == 0:
            ray.get(self.gate.meet.remote())
        outputs = []
        for request in prompts:
            ids = request["prompt_token_ids"]
            previous = torch.tensor(ids[:-1])[:, None]  # [T-1,1]
            logits = -(torch.arange(8) - previous - self.shift).float().abs()  # [T-1,V]
            entries = [{i: {"logprob": p} for i, p in enumerate(row)} for row in logits.log_softmax(-1).tolist()]
            outputs.append(SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=[None, *entries]))
        self.calls.append((begin, time.monotonic()))
        return outputs[:-1] if self.truncate else outputs


class _Inventory:
    @staticmethod
    def live() -> int:
        from cosmos_framework.posttrain.comm.bulk import _STORE_REGISTRY

        return sum(map(len, _STORE_REGISTRY.values()))


class _Teacher(RoutedTeacher[VLLMTeacher], _Inventory):
    def __init__(self, name: str, router: TeacherRouter) -> None:
        body = VLLMTeacher(_Engine(name), top_k=2, emit_sampled=True, max_attempts=1)
        super().__init__(body, name, router, payload="topk", top_k=2)
        self.inputs: list[str] = []
        self.fault = ""
        self.receipts: Any = None

    def configure(self, fault: str = "", gate: Any = None, *, receipts: Any = None) -> None:
        self.fault = fault
        self.receipts = receipts
        self.inputs.clear()
        self.body.model = _Engine(self.teacher_id)
        self.body.model.gate = gate
        self.body.model.truncate = fault == "engine"

    def serve_externally(self, url: str) -> None:
        self.body.model = RemoteVLLMEngine(url, SERVED_MODEL, "v1", timeout_s=10)

    def observed(self) -> tuple[list[str], list[tuple[float, float]]]:
        return self.inputs, self.body.model.calls

    def score(self, trajectories: list[Trajectory]) -> TeacherScoreResult:
        self.inputs.extend(row.id for row in trajectories)
        with patch.dict("sys.modules", {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}):
            result = super().score(trajectories)
        if isinstance(result, TeacherRankStatus):
            if self.fault == "follower":
                raise RuntimeError("follower failed after scoring")
            if self.fault == "status":
                return replace(result, rank=0)
        elif self.fault == "duplicate":
            return [*result, result[0]]
        elif self.fault == "missing":
            return result[:-1]
        elif self.receipts is not None:
            # A receipt proves that the leader returned a target, even before the FIFO head can join.
            self.receipts.put(
                [
                    (self.teacher_id, row.group_id, row.id, row.transitions[0].policy_info["weight_version"])
                    for row in result
                    if row.transitions[0].targets is not None
                ]
            )
        return result

    def batch_stats(self) -> dict[str, float | int]:
        report = super().batch_stats()
        if self.fault == "divergent" and _rank_world()[0] != 0:
            report["train/mopd_teacher_rows"] += 1
        return report


class _Source(_Inventory):
    @staticmethod
    def draw(spec: list[tuple[int, str]]) -> list[Trajectory]:
        rows = []
        for index, domain in spec:
            obs = ObsBundle(representations={"dataset_row": {"domain": domain}}, id=str(index))
            action = torch.tensor([index, index + 1])  # [T]
            item = Transition(obs=obs, action=action, policy_info={"prompt_ids": [index + 2]})
            rows.append(Trajectory(id=obs.id, transitions=[item]))
        return rows

    @staticmethod
    def ready(spec: list[tuple[int, str]], version: int = 0, *, rewarded: bool = False) -> list[Trajectory]:
        rows = []
        for index, domain in spec:
            prompt = [1, 2 + index % 5]
            action = (torch.arange(1 + index % 4) + index) % 8  # [T]
            obs = ObsBundle(
                representations={"dataset_row": {"domain": domain}, "prompt_ids": prompt}, id=f"p{index // 2}"
            )
            transition = Transition(
                obs=obs,
                action=action,
                policy_info={"prompt_ids": prompt, "completion_token_count": len(action), "weight_version": version},
                reward={"final": float(index)} if rewarded else None,
            )
            rows.append(
                Trajectory(
                    id=str(index),
                    group_id=obs.id,
                    session=f"s{index}",
                    transitions=[transition],
                    status=Status.COMPLETED,
                )
            )
        return rows

    @staticmethod
    def delayed(spec: list[tuple[int, str]], gate: Any) -> list[Trajectory]:
        if spec:
            ray.get(gate.meet.remote())
        return _Source.ready(spec)

    @staticmethod
    def objective(rows: list[Trajectory]) -> tuple[list[tuple], list[float | None], dict[str, tuple[float, str]]]:
        measured = {}
        for config in (ObjectiveConfig(name="sampled_token_pg"), ObjectiveConfig(name="corrected_topk", top_k=2)):
            net: torch.nn.Module
            if rows[0].transitions[0].recorded is not None:
                net = ToyPolicy(seed=11)
                fn = make_recorded_mopd_objective(config.resolved())
                terms = [fn(net, [row]) for row in rows]
                weights = [metrics[OBJECTIVE_WEIGHT_SUM] for _, metrics in terms]
                loss = torch.stack(
                    [value * weight for (value, _), weight in zip(terms, weights, strict=True)]
                ).sum() / sum(weights)
            else:
                net = ToyLM(seed=11)
                fn = make_mopd_objective(cast(DataPacker, TokenPacker()), config.resolved(), temperature=1.0)
                loss, _ = fn(net, rows)
            loss.backward()
            gradient = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
            assert torch.isfinite(gradient).all() and gradient.norm() > 0
            measured[config.name] = float(loss.detach()), hashlib.sha256(gradient.numpy().tobytes()).hexdigest()
        return _Source.read(rows), [row.final_reward for row in rows], measured

    @staticmethod
    def recorded(root: Path, domains: list[str]) -> list[Trajectory]:
        rows = []
        for domain in domains:
            episode = read_episode(
                root / domain, weight_version=0, sampling=SamplingContract(temperature=1.0), max_tokens=32
            )
            (segment,) = episode.segments
            row = MOPDRow(
                f"{domain}/000", domain, domain, 0, segment, tuple(range(2, segment.tokens)), episode.trained_tokens
            )
            rows.append(row_trajectory(row, {"domain": domain.split("-")[0]}))
        return rows

    @staticmethod
    def read(rows: list[Trajectory]) -> list[tuple]:
        values = []
        for row in rows:
            signal = row.transitions[0].targets
            values.append(
                (row.id, signal.sampled_logprobs.tolist(), signal.topk_ids.tolist(), signal.topk_logprobs.tolist())
            )
        return values




def _setup(name: str, router: TeacherRouter) -> dict[str, _Teacher]:
    return {name: _Teacher(name.removeprefix("teacher_"), router)}


@pytest.fixture(scope="module")
def bound() -> Iterator[_Mesh]:
    distill = DistillationConfig(
        teachers={
            "a": {"name_or_path": "/model/a", "vllm": {"tensor_parallel_size": 2}},
            "b": {
                "deployment": "external",
                "base_url": "http://b.example",
                "served_model_name": "b",
                "declared_revision": "v1",
            },
        },
        routing=RoutingConfig(mode="metadata", key="domain", mapping={"a": "a", "b": "b"}),
        objective=ObjectiveConfig(name="corrected_topk", top_k=2),
    )
    distill.validate(metadata_columns=("domain",))
    router = TeacherRouter.from_config(distill)
    wgs = {
        "policy": roles.trainer("policy"),
        "episodes": roles.env("episodes"),
        "source": roles.env("source", replicas=2),
        "replay": roles.buffer("replay", dispatch_profile="mopd"),
    }
    declarations: list[DeviceGroup] = []
    pool = attach_teachers(MOPDConfig(distillation=distill), "", [], wgs, declarations)
    # Keep the real membership, dispatch profiles and TP widths; substitute only CPU engines and Gloo.
    devices = [
        DeviceGroup((ActorGroup((wgs["source"],), lambda: {"source": _Source()}),), "cpu"),
        DeviceGroup(
            (
                ActorGroup(
                    (wgs["replay"], wgs["policy"], wgs["episodes"]),
                    lambda: {"replay": ExperienceBuffer(), "policy": _Source(), "episodes": _Source()},
                ),
            ),
            "cpu",
        ),
    ]
    for declaration in declarations:
        (actor,) = declaration.actor_groups
        devices.append(DeviceGroup((replace(actor, setup=partial(_setup, actor.members[0].name, router)),), "cpu"))
    spawn = grid.spawn_grid

    def cpu_grid(*args: Any, **kwargs: Any) -> Any:
        kwargs["init_dist"] = args[2] > 1
        return spawn(*args, **kwargs)

    with module_ray_runtime(num_cpus=4):
        with patch.object(grid, "spawn_grid", cpu_grid):
            bind_device_groups(devices, backend="ray", threshold=0, parallel_setup=True)
        yield pool, wgs


@pytest.fixture
def mesh(bound: _Mesh) -> _Mesh:
    _, wgs = bound
    for name in ("teacher_a", "teacher_b"):
        resolve_all(wgs[name].configure())
    return bound


def _assert_released(wgs: dict[str, WorkerGroup]) -> None:
    for name in ("source", "teacher_a", "teacher_b", "policy"):
        assert not any(resolve_all(wgs[name].live())), name


def test_concurrent_scoring_matches_serial_and_restores_source_order(mesh: _Mesh) -> None:
    pool, wgs = mesh
    gate = _Rendezvous.options(num_cpus=0, max_concurrency=2).remote()
    serial = _Source.draw(_SHARDS[0] + _SHARDS[1])
    router = TeacherRouter(mode="metadata", key="domain", mapping=(("a", "a"), ("b", "b")))
    for name in ("a", "b"):
        _Teacher(name, router).score(serial)
        resolve_all(wgs[f"teacher_{name}"].configure(gate=gate))
    source = wgs["source"].draw(Scatter(_SHARDS))
    assert all(resolve_all(wgs["source"].live()))
    get = ray.get

    def control_only(ref: Any, **kwargs: Any) -> Any:
        value = get(ref, **kwargs)
        assert isinstance(value, dict), "the driver may resolve counts and reports, not teacher batches"
        return value

    with patch.object(ray, "get", control_only):
        batch = pool.score(source)
        report = pool.batch_stats()
    with pytest.raises(RuntimeError, match="no completed parallel"):
        pool.batch_stats()
    assert sum(v for k, v in report.items() if k.endswith("/mopd_teacher_rows")) == len(serial)
    intervals = []
    for name, ids in (("teacher_a", ["1", "4"]), ("teacher_b", ["3", "2"])):
        observed = resolve_all(wgs[name].observed())
        assert all(received == ids and len(calls) == 1 for received, calls in observed)
        intervals.append(observed[0][1][0])
    assert max(begin for begin, _ in intervals) < min(end for _, end in intervals)
    resolve_all(wgs["replay"].put_samples(batch))
    replayed = wgs["replay"].get_samples(len(serial))
    assert wgs["policy"].read(replayed).result() == _Source.read(serial)
    release_result_handles(replayed, batch, source)
    _assert_released(wgs)


def test_recorded_rows_go_directly_to_policy_in_episode_order(mesh: _Mesh, tmp_path: Path) -> None:
    pool, wgs = mesh
    domains = ["b", "a"]
    for domain in domains:
        write_episode(tmp_path / domain, [SegmentPlan([([1, 2], [3, 4])])], weight_version=0, session_id=domain)
    rows = wgs["episodes"].recorded(tmp_path, domains)
    batch = pool.score(rows)
    stats = pool.batch_stats()
    values = wgs["policy"].read(batch).result()
    release_result_handles(batch, rows)
    assert [row_id for row_id, *_ in values] == [f"{domain}/000" for domain in domains]
    for domain, (_, sampled, ids, logprobs) in zip(domains, values, strict=True):
        assert stats[f"train/mopd_teacher/{domain}/opd_teacher_scored_sequences"] == 1
        assert len(sampled) == len(ids) == len(logprobs) == 2
    _assert_released(wgs)


@ray.remote
def _alias_input(rows: list[Trajectory]) -> list[Trajectory]:
    # Inject a second claimant on another teacher's existing, packed action without losing its own.
    rows[0].transitions[0].policy_info["alias"] = rows[1].transitions[0].action
    return rows


def test_failed_turn_discards_all_bulk_and_recovers(mesh: _Mesh) -> None:
    for fault, message in (
        ("engine", "outputs for 2 scored sequences"),
        ("alias", "aliases a consumable BulkRef"),
        ("follower", "follower failed after scoring"),
        ("status", "invalid TP status"),
        ("divergent", "inconsistent values"),
        ("duplicate", "duplicate row"),
        ("missing", "missing teacher results"),
        ("bad_input", "duplicate teacher input"),
        ("submission", "second submission"),
    ):
        _check_failed_turn(mesh, fault, message)


def _check_failed_turn(mesh: _Mesh, fault: str, message: str) -> None:
    pool, wgs = mesh
    # Drop a row on the single lane so only coverage, not a TP count mismatch, can catch it.
    failing = wgs["teacher_b" if fault in {"missing", "engine"} else "teacher_a"]
    resolve_all(failing.configure(fault))
    shards = [_SHARDS[0], [(4, "a"), (3, "b")]] if fault == "bad_input" else _SHARDS
    source = wgs["source"].draw(Scatter(shards))
    if fault == "alias":
        assert isinstance(source, CollectiveHandle)
        corrupted = CollectiveHandle(
            {(0, 0): _alias_input.remote(source.ref_at(0, 0)), (1, 0): source.ref_at(1, 0)}, (2, 1), getter=ray.get
        )
        source.release()
        source = corrupted
    with pytest.MonkeyPatch.context() as mp:
        if fault == "submission":

            def reject(batch: Any) -> None:
                raise RuntimeError("second submission failed")

            mp.setattr(wgs["teacher_b"], "score", reject)
        with pytest.raises(RuntimeError, match=message) as retained:
            pool.score(source)
    with pytest.raises(RuntimeError, match="no completed parallel"):
        pool.batch_stats()
    release_result_handles(source)
    _assert_released(wgs)
    assert retained.value is not None

    # The TP group is empty on the recovery turn: every lane must skip the engine.
    resolve_all(failing.configure())
    prior = resolve_all(wgs["teacher_a"].observed())
    clean = wgs["source"].draw(Scatter([[(5, "b")], [(6, "b")]]))
    result = pool.score(clean)
    stats = pool.batch_stats()
    values = wgs["policy"].read(result).result()
    release_result_handles(clean, result)
    assert stats["train/mopd_teacher/a/mopd_teacher_rows"] == 0
    assert resolve_all(wgs["teacher_a"].observed()) == prior
    assert [item[0] for item in values] == ["5", "6"]
    _assert_released(wgs)


@pytest.mark.parametrize("single", [False, True])
def test_streamed_microbatches_match_whole_batch_signals_losses_and_gradients(mesh: _Mesh, single: bool) -> None:
    pool, wgs = mesh
    if single:
        pool = TeacherPool([("b", wgs["teacher_b"])], partitioned=False, shared_devices=False)
    spec = [(i, "b" if single or i % 6 else "a") for i in range(41)]
    shards = [spec[:13], spec[13:]]
    whole = wgs["source"].ready(Scatter(shards), rewarded=True)
    baseline = pool.score(whole)
    expected = wgs["policy"].objective(baseline).result()
    old_stats = pool.batch_stats()
    release_result_handles(whole, baseline)
    _assert_released(wgs)
    with pool.step(0, capacity=len(spec)) as step:
        step.submit(wgs["source"].ready(Scatter([spec[25:], []])))
        step.submit(wgs["source"].ready(Scatter([spec[:13], spec[13:25]])))
        rewards = wgs["source"].ready(Scatter(shards), rewarded=True)
        batch = step.finish(rewards)
        stats = pool.batch_stats()
        resolve_all(wgs["replay"].put_samples(batch))
        release_result_handles(rewards, batch)
    replayed = wgs["replay"].get_samples(len(spec))
    observed = wgs["policy"].objective(replayed).result()
    replayed.release()
    assert observed == expected
    assert observed[1] == [float(i) for i, _ in spec]
    for key, value in old_stats.items():
        if "teacher_score_" not in key:
            assert stats[key] == pytest.approx(value), key
    assert 1 < stats["train/mopd_teacher/b/opd_teacher_score_success_count"] < len(spec)
    _assert_released(wgs)


def test_streamed_recorded_rows_drop_unselected_episode_from_signal_and_statistics(mesh: _Mesh, tmp_path: Path) -> None:
    pool, wgs = mesh
    spec = {"a": [1, 3, 5], "b": [6], "a-dropped": [7, 7, 6, 5]}
    for name, ids in spec.items():
        write_episode(tmp_path / name, [SegmentPlan([([1, 2], ids)])], weight_version=0, session_id=name)
    episodes = wgs["episodes"]
    selected = ["b", "a"]
    old = episodes.recorded(tmp_path, selected)
    baseline = pool.score(old)
    expected = wgs["policy"].objective(baseline).result()
    expected_stats = pool.batch_stats()
    release_result_handles(old, baseline)
    with pool.step(0, capacity=len(spec), allow_discard=True) as step:
        step.submit(episodes.recorded(tmp_path, list(spec)))
        rows = episodes.recorded(tmp_path, selected)
        batch = step.finish(rows)
        assert pool.batch_stats() == pytest.approx(expected_stats)
        assert wgs["policy"].objective(batch).result() == expected
        release_result_handles(rows, batch)
    assert all("a-dropped/000" in recorded for recorded, _ in resolve_all(wgs["teacher_a"].observed()))
    _assert_released(wgs)


def test_streamed_step_failure_is_atomic_and_reusable(mesh: _Mesh) -> None:
    for fault, message in (
        ("follower", "follower failed"),
        ("status", "invalid TP status"),
        ("missing", "missing teacher results"),
        ("duplicate", "duplicate row"),
        ("divergent", "inconsistent values"),
        ("engine", "outputs for 2 scored sequences"),
        ("stale", "weight version 0"),
        ("routing", "identity mismatch"),
        ("cancel", "controller interrupted"),
        ("reward", "reward failed"),
        ("duplicate_event", "duplicate trajectory"),
        ("alias", "alias a consumable BulkRef"),
        ("replay", "replay failed"),
        ("over_budget", "more teacher submissions"),
    ):
        _check_failed_step(mesh, fault, message)


def _check_failed_step(mesh: _Mesh, fault: str, message: str) -> None:
    pool, wgs = mesh
    # A missing leader row on a TP group would first fail the follower count check.
    failing = wgs["teacher_b" if fault == "missing" else "teacher_a"]
    resolve_all(failing.configure(fault))
    source = wgs["source"]
    with pytest.raises((RuntimeError, ValueError, InterruptedError, RayError), match=message) as retained:
        with pool.step(1, capacity=1 if fault == "over_budget" else 4) as step:
            draw = source.ready(Scatter(_SHARDS), 0 if fault == "stale" else 1)
            assert isinstance(draw, CollectiveHandle)
            alias = draw.replica_leads() if fault == "alias" else None
            step.submit(draw)
            if fault in ("duplicate_event", "over_budget"):
                step.submit(source.ready(Scatter(_SHARDS), 1))
            if fault == "cancel":
                raise InterruptedError("controller interrupted")
            selection = [[(3, "a"), (1, "a")], _SHARDS[1]] if fault == "routing" else _SHARDS
            rows = alias if alias is not None else source.ready(Scatter(selection), 1, rewarded=True)
            try:
                if fault == "reward":
                    step.own(rows)
                    raise ValueError("reward failed")
                batch = step.finish(rows)
                batch.release()
                if fault == "replay":
                    raise RuntimeError("replay failed")
            finally:
                rows.release()
    _assert_released(wgs)
    assert retained.value is not None
    with pytest.raises(RuntimeError, match="no completed"):
        pool.batch_stats()
    resolve_all(failing.configure())
    with pool.step(2, capacity=1) as step:
        spec = Scatter([[(3, "b")], []])
        step.submit(source.ready(spec, 2))
        accepted = source.ready(spec, 2, rewarded=True)
        recovered = step.finish(accepted)
        assert pool.batch_stats()["train/mopd_teacher/a/mopd_teacher_rows"] == 0
        assert [row[0] for row in wgs["policy"].read(recovered).result()] == ["3"]
        release_result_handles(accepted, recovered)
    _assert_released(wgs)


@ray.remote
class _Hold:
    """A held response or engine call; only the test can release it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.allowed = threading.Event()

    def meet(self) -> None:
        self.started.set()
        if not self.allowed.wait(45):
            raise TimeoutError("the test failed to release a held call")

    def arrived(self) -> bool:
        return self.started.wait(20)

    def resume(self) -> None:
        self.allowed.set()


def test_ready_response_runs_before_sibling_and_slow_teacher_does_not_block_peer(mesh: _Mesh) -> None:
    pool, wgs = mesh
    pending, slow, fast = (_Hold.options(num_cpus=0, max_concurrency=4).remote() for _ in range(3))
    source = wgs["source"]
    resolve_all(wgs["teacher_a"].configure(gate=slow))
    resolve_all(wgs["teacher_b"].configure(gate=fast))
    first = source.ready(Scatter([[(0, "a")], []]))
    sibling = source.delayed(Scatter([[(1, "a")], []]), pending)
    assert isinstance(sibling, CollectiveHandle)
    with pool.step(0, capacity=3) as step:
        try:
            assert ray.get(pending.arrived.remote())
            step.submit(first)
            # A single row must flush by timeout, with its second sibling still in flight.
            assert ray.get(slow.arrived.remote())
            step.submit(wgs["episodes"].ready([(2, "b")]))
            assert ray.get(fast.arrived.remote())
            ray.get(fast.resume.remote())
            ((ids, calls),) = resolve_all(wgs["teacher_b"].observed())
            assert ids == ["2"] and len(calls) == 1
            assert not ray.wait([sibling.ref_at(0, 0)], timeout=0)[0]
            ray.get(pending.resume.remote())
            step.submit(sibling)
            selected = source.ready(Scatter([[(0, "a"), (1, "a")], [(2, "b")]]), rewarded=True)
            with ThreadPoolExecutor(max_workers=1) as executor:
                finishing = executor.submit(step.finish, selected)
                try:
                    with pytest.raises(TimeoutError):
                        finishing.result(timeout=0.2)
                finally:
                    ray.get(slow.resume.remote())
                batch = finishing.result(timeout=30)
            observed = wgs["policy"].read(batch).result()
            assert [item[0] for item in observed] == ["0", "1", "2"]
            release_result_handles(selected, batch)
        finally:
            ray.get([gate.resume.remote() for gate in (pending, slow, fast)])
    _assert_released(wgs)


@pytest.mark.parametrize("mixed", [True, False])
def test_external_teacher_scores_ready_rows_through_http(mesh: _Mesh, mixed: bool) -> None:
    pool, wgs = mesh
    spec = [(1, "b"), (2, "a" if mixed else "b"), (3, "b")]
    if not mixed:
        pool = TeacherPool([("b", wgs["teacher_b"])], partitioned=False, shared_devices=False)
    with TeacherServer() as server, pool.step(0, capacity=len(spec)) as step:
        resolve_all(wgs["teacher_b"].serve_externally(server.url))
        source = wgs["episodes"]
        step.submit(source.ready(list(reversed(spec))))
        accepted = source.ready(spec, rewarded=True)
        batch = step.finish(accepted)
        results = wgs["policy"].read(batch).result()
        assert [item[0] for item in results] == [str(i) for i, _ in spec]
        expected = [
            row for row in _Source.ready(spec) if row.transitions[0].obs.representations["dataset_row"]["domain"] == "b"
        ]
        assert sorted(request["token_ids"] for request in server.requests) == sorted(
            row.transitions[0].policy_info["prompt_ids"] + row.transitions[0].action.tolist() for row in expected
        )
        assert pool.batch_stats()["train/mopd_teacher/b/mopd_teacher_rows"] == len(expected)
        release_result_handles(batch, accepted)
    _assert_released(wgs)


def test_dispatcher_failure_releases_queued_batches(mesh: _Mesh, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keeping the routing exception alive must not pin the failed or the still queued submission."""
    from cosmos_framework.posttrain.workers.teacher_dispatcher import TeacherDispatcher
    from cosmos_framework.posttrain.workers.teacher_pipeline import TeacherStep
    from cosmos_framework.posttrain.workers.teacher_scoring import TeacherPlan

    class Parts(list[ray.ObjectRef]):
        """Weak-referenceable container for the actual Ray references."""

    batches: list[weakref.ReferenceType[Parts]] = []
    submit = TeacherDispatcher.submit

    def watch(dispatcher: TeacherDispatcher, step: TeacherStep, parts: list[ray.ObjectRef] | None) -> None:
        if parts is not None:
            parts = Parts(parts)
            batches.append(weakref.ref(parts))
        submit(dispatcher, step, parts)

    routing, queued = threading.Event(), threading.Event()

    def fail_route(_plan: TeacherPlan) -> None:
        routing.set()
        if not queued.wait(20):
            raise TimeoutError("second batch was never queued")
        raise ValueError("failed to route the first batch")

    pool, wgs = mesh
    monkeypatch.setattr(TeacherDispatcher, "submit", watch)
    with pytest.raises(ValueError, match="failed to route the first batch") as retained:
        with pool.dispatching(), pool.step(0, capacity=1) as first, pool.step(1, capacity=1) as later:
            monkeypatch.setattr(first, "record_plan", fail_route)
            first.submit(wgs["episodes"].ready([(1, "a")], version=0))
            try:
                assert routing.wait(20)
                later.submit(wgs["episodes"].ready([(2, "b")], version=1))
            finally:
                queued.set()
    assert retained.value is not None
    assert len(batches) == 2 and all(ref() is None for ref in batches)
    _assert_released(wgs)


def test_dispatcher_progress_during_join_and_batch_isolation(mesh: _Mesh) -> None:
    pool, wgs = mesh
    slow = _Hold.options(num_cpus=0, max_concurrency=4).remote()
    resolve_all(wgs["teacher_a"].configure(gate=slow))
    episodes = wgs["episodes"]
    with pool.dispatching(), pool.step(0, capacity=1) as first, pool.step(1, capacity=1) as other:
        selected = episodes.ready([(1, "a")], version=0, rewarded=True)
        first.submit(episodes.ready([(1, "a")], version=0))
        ticked = threading.Event()

        def tick() -> None:
            if not ticked.is_set():
                other.submit(episodes.ready([(2, "b")], version=1))
                ticked.set()

        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(first.finish, selected, on_tick=tick)
            try:
                assert ray.get(slow.arrived.remote()) and ticked.wait(5)
                with pool.step(2, capacity=1) as cancelled:
                    cancelled.submit(episodes.ready([(3, "b")], version=2))
                    cancelled.abort()
                # Step 1 may commit independently, while step 0 is still waiting on another TP group.
                rows = episodes.ready([(2, "b")], version=1, rewarded=True)
                batch = other.finish(rows)
                assert not pending.done()
                assert pool.step_stats(other)["train/mopd_teacher/b/mopd_teacher_rows"] == 1
                assert [r[0] for r in wgs["policy"].read(batch).result()] == ["2"]
                release_result_handles(rows, batch)
            finally:
                ray.get(slow.resume.remote())
        batch = pending.result()
        assert pool.step_stats(first)["train/mopd_teacher/a/mopd_teacher_rows"] == 1
        assert [r[0] for r in wgs["policy"].read(batch).result()] == ["1"]
        release_result_handles(selected, batch)
    _assert_released(wgs)


