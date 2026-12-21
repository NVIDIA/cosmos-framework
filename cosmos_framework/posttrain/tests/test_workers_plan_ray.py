# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: Ray actor egress/ingress, GridBackend PerCell pass-through, follower checks, and Plasma lifetime."""

from __future__ import annotations

import gc
import re
import time
from typing import Any

import pytest

ray = pytest.importorskip("ray")
torch = pytest.importorskip("torch")

from cosmos_framework.posttrain.comm.bulk import BulkRef  # noqa: E402
from cosmos_framework.posttrain.control.placement import ActorGroup, DeviceGroup, bind_device_groups  # noqa: E402
from cosmos_framework.posttrain.schema import ObsBundle, Status, Trajectory, Transition  # noqa: E402
from cosmos_framework.posttrain.utils.entry import resolve, resolve_all  # noqa: E402
from cosmos_framework.posttrain.workers.plan import (  # noqa: E402
    SampleRef,
    gather_samples,
    gather_shards,
    plan_train_batches,
    route_samples,
)
from cosmos_framework.posttrain.workers.worker_group import (  # noqa: E402
    CollectiveHandle,
    WorkerGroup,
    release_result_handles,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _plasma_used_mib() -> float:
    from ray._private.internal_api import memory_summary

    address = ray.get_runtime_context().gcs_address
    match = re.search(r"Plasma memory usage ([\d.]+) MiB", memory_summary(address=address, stats_only=True))
    return float(match.group(1)) if match else float("nan")


def _make_obs(prompt_id: str, size_bytes: int = 64) -> ObsBundle:
    n_elems = max(1, size_bytes // 4)
    return ObsBundle(
        id=prompt_id,
        representations={
            "prompt": f"text:{prompt_id}",
            "tensor": torch.arange(n_elems, dtype=torch.float32, requires_grad=True),
        },
    )


def _make_traj(traj_id: str, group_id: str, tokens: int, size_bytes: int = 64) -> Trajectory:
    n_elems = max(1, size_bytes // 4)
    return Trajectory(
        transitions=[
            Transition(
                obs=ObsBundle(
                    id=group_id,
                    representations={
                        "prompt": f"p:{group_id}",
                        "features": torch.linspace(0.0, 1.0, steps=4, dtype=torch.float32, requires_grad=True),
                    },
                ),
                action=torch.arange(n_elems, dtype=torch.int32),
                policy_info={"completion_boundary": {"full_sequence_token_count": tokens}},
            )
        ],
        id=traj_id,
        group_id=group_id,
        status=Status.COMPLETED,
    )


def _setup_isolation_and_pipeline() -> dict[str, Any]:
    """Actor bodies that forbid any BulkStore / codec / select_chunk call."""
    import cosmos_framework.posttrain.comm.bulk as bulk_mod
    import cosmos_framework.posttrain.comm.codec as codec_mod
    import cosmos_framework.posttrain.workers.dispatch as dispatch_mod
    import cosmos_framework.posttrain.workers.ray as ray_mod

    def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("legacy BulkStore/codec/select_chunk path must not run on driver_planned")

    bulk_mod.BulkStore.put = _forbidden  # type: ignore[method-assign]
    codec_mod.pack_payload = _forbidden  # type: ignore[assignment]
    codec_mod.materialize_payload = _forbidden  # type: ignore[assignment]
    ray_mod.pack_payload = _forbidden  # type: ignore[assignment]
    ray_mod.materialize_payload = _forbidden  # type: ignore[assignment]
    dispatch_mod.select_chunk = _forbidden  # type: ignore[assignment]

    class _Data:
        def get_samples(self, count: int) -> list[ObsBundle]:
            return [_make_obs(f"p{i}") for i in range(count)]

        def state_dict(self) -> dict[str, int]:
            return {"cursor": 7}

        def peer_samples(self) -> list[ObsBundle]:
            return [_make_obs("peer0")]

    class _Rollout:
        def generate(self, prompts: list[ObsBundle], group: int = 2) -> list[Trajectory]:
            out: list[Trajectory] = []
            for obs in prompts:
                tensor = obs.representations["tensor"]
                assert isinstance(tensor, torch.Tensor)
                assert not tensor.requires_grad
                assert torch.equal(tensor, torch.arange(tensor.numel(), dtype=torch.float32))
                for k in range(group):
                    out.append(_make_traj(f"{obs.id}_k{k}", obs.id, tokens=10 + k))
            return out

        def bad_bulk_ref(self) -> list[Trajectory]:
            return [
                Trajectory(
                    transitions=[Transition(obs=ObsBundle(id="bad"), action=BulkRef("s", "k", 4, "int32"))],
                    id="bad_k0",
                    group_id="bad",
                )
            ]

    return {"data": _Data(), "rollout": _Rollout()}


def _setup_consumer() -> dict[str, Any]:
    class _Consumer:
        def __init__(self) -> None:
            self.seen: list[list[str]] = []

        def score(self, trajs: list[Trajectory]) -> list[Trajectory]:
            expected_features = torch.linspace(0.0, 1.0, steps=4, dtype=torch.float32)
            for traj in trajs:
                features = traj.transitions[0].obs.representations["features"]
                assert isinstance(features, torch.Tensor) and not features.requires_grad
                assert torch.equal(features, expected_features)
                action = traj.transitions[0].action
                assert torch.equal(action, torch.arange(action.numel(), dtype=torch.int32))
            self.seen.append([t.id for t in trajs])
            return trajs

        def read_remote_peer(self, data_peer: Any) -> list[str]:
            items = data_peer.peer_samples()
            return [obs.id for obs in items]

        def compute_old_logprobs(self, batch: list[Trajectory]) -> None:
            self.seen.append([f"old:{t.id}" for t in batch])

        def train(self, batch: list[Trajectory]) -> dict[str, float]:
            self.seen.append([f"train:{t.id}" for t in batch])
            return {"train/loss_avg": float(len(batch))}

        def save(self, data_state: dict[str, int]) -> dict[str, int]:
            return data_state

        def history(self) -> list[list[str]]:
            return list(self.seen)

    return {"consumer": _Consumer()}


def test_driver_planned_egress_ingress_isolation_and_percell_reuse() -> None:
    ray.init(ignore_reinit_error=True, num_cpus=8, include_dashboard=False, log_to_driver=False, _temp_dir="/tmp/rcray")
    try:
        data = WorkerGroup("data", "env", replicas=1, ranks=1)
        rollout = WorkerGroup("rollout", "rollout", replicas=2, ranks=2)
        consumer = WorkerGroup("consumer", "trainer", replicas=1, ranks=2)

        bind_device_groups(
            [
                DeviceGroup(
                    actor_groups=(
                        ActorGroup(members=(data, rollout), setup=_setup_isolation_and_pipeline, name="exp"),
                        ActorGroup(members=(consumer,), setup=_setup_consumer, name="learn"),
                    ),
                    device="cpu",
                )
            ],
            backend="ray",
            data_plane="driver_planned",
            num_cpus=8,
        )

        # Producer egress wraps each sample into SampleRef.
        prompts = data.get_samples(4)
        prompt_shards = gather_shards(prompts)
        assert len(prompt_shards) == 1 and all(isinstance(s, SampleRef) for s in prompt_shards[0])
        assert [s.id for s in prompt_shards[0]] == ["p0", "p1", "p2", "p3"]

        # Asymmetric fan-out (1, 1) -> (2, 2) via route_samples.
        trajs = rollout.generate(route_samples(prompts, rollout), group=2)
        shards = gather_shards(trajs)
        assert len(shards) == 2
        assert [s.id for s in shards[0]] == ["p0_k0", "p0_k1", "p1_k0", "p1_k1"]
        assert [s.id for s in shards[1]] == ["p2_k0", "p2_k1", "p3_k0", "p3_k1"]
        assert [s.tokens for s in shards[0]] == [10, 11, 10, 11]

        # Empty sample list flows cleanly through route_samples.
        empty_prompts = data.get_samples(0)
        assert gather_shards(empty_prompts) == [[]]
        empty_trajs = rollout.generate(route_samples(empty_prompts, rollout), group=2)
        assert gather_shards(empty_trajs) == [[], []]

        # Control CollectiveHandle (data.state_dict() -> consumer.save) and remote PeerClient work unchanged.
        assert resolve_all(consumer.save(data.state_dict())) == [{"cursor": 7}, {"cursor": 7}]
        assert resolve_all(consumer.read_remote_peer(data)) == [["peer0"], ["peer0"]]

        # Unrouted sample handle fails loud rather than passing SampleRef objects into a body.
        with pytest.raises(Exception, match="unrouted SampleRef handle"):
            resolve_all(consumer.score(prompts))

        # Fan-in (2, 2) -> (1, 2) and repeated PerCell reads across compute_old_logprobs + train.
        scored = consumer.score(route_samples(trajs, consumer))
        batches = plan_train_batches(gather_samples(scored), consumer, n_mini=1, n_micro=1, train_order="canonical")
        assert len(batches) == 1
        resolve_all(consumer.compute_old_logprobs(batches[0]))
        metrics = resolve(consumer.train(batches[0]))
        assert metrics == {"train/loss_avg": 8.0}

        histories = resolve_all(consumer.history())
        for rank_hist in histories:
            assert rank_hist[1] == [f"old:{t_id}" for t_id in rank_hist[0]]
            assert rank_hist[2] == [f"train:{t_id}" for t_id in rank_hist[0]]

        # BulkRef leaf forbidden on driver_planned egress.
        with pytest.raises(Exception, match="forbids BulkRef"):
            resolve_all(rollout.bad_bulk_ref())
    finally:
        ray.shutdown()


def test_driver_planned_follower_failure_and_dp_method_error_propagate() -> None:
    ray.init(ignore_reinit_error=True, num_cpus=6, include_dashboard=False, log_to_driver=False, _temp_dir="/tmp/rcray")
    try:

        def _setup_only_rollout() -> dict[str, Any]:
            class _Rollout:
                def emit_only_leader(self, is_leader: bool) -> list[Trajectory]:
                    if not is_leader:
                        raise RuntimeError("tp follower boom")
                    return [_make_traj("p0_k0", "p0", tokens=12)]

            return {"rollout": _Rollout()}

        def _setup_rm_and_trainer() -> dict[str, Any]:
            import os

            class _RM:
                def __init__(self) -> None:
                    self.ran = 0

                def score(self, trajs: list[Trajectory]) -> list[Trajectory]:
                    self.ran += 1
                    return trajs

                def run_count(self) -> int:
                    return self.ran

            class _Trainer:
                def pid(self) -> int:
                    return os.getpid()

                def train(self, target_pid: int) -> dict[str, float]:
                    if os.getpid() == target_pid:
                        raise RuntimeError("non-zero rank train error")
                    return {"train/loss_avg": 1.0}

            return {"rm": _RM(), "policy": _Trainer()}

        rollout = WorkerGroup("rollout", "rollout", replicas=1, ranks=2)
        rm = WorkerGroup("rm", "reward", replicas=1, ranks=1)
        policy = WorkerGroup("policy", "trainer", replicas=1, ranks=2)

        bind_device_groups(
            [
                DeviceGroup(
                    actor_groups=(
                        ActorGroup(members=(rollout,), setup=_setup_only_rollout, name="r"),
                        ActorGroup(members=(rm, policy), setup=_setup_rm_and_trainer, name="mp"),
                    ),
                    device="cpu",
                )
            ],
            backend="ray",
            data_plane="driver_planned",
            num_cpus=6,
        )

        # Follower error on rollout cell (0, 1) surfaces in route_samples BEFORE rm.score executes.
        actors = rollout._backend.actors
        bad_refs = {
            (0, 0): actors[(0, 0)].invoke.remote("rollout", "emit_only_leader", (True,), {}),
            (0, 1): actors[(0, 1)].invoke.remote("rollout", "emit_only_leader", (False,), {}),
        }
        bad_handle = CollectiveHandle(bad_refs, (1, 2), getter=ray.get)
        with pytest.raises(Exception, match="tp follower boom"):
            route_samples(bad_handle, rm)
        assert resolve_all(rm.run_count()) == [0]

        # Non-zero rank error on dp_method (`policy.train`) surfaces immediately.
        pids = resolve_all(policy.pid())
        assert len(pids) == 2 and pids[0] != pids[1]
        with pytest.raises(Exception, match="non-zero rank train error"):
            resolve(policy.train(pids[1]))
    finally:
        ray.shutdown()


def test_driver_planned_plasma_lifetime_and_busy_owner_read() -> None:
    ray.init(
        ignore_reinit_error=True,
        num_cpus=6,
        object_store_memory=512 * 1024 * 1024,
        include_dashboard=False,
        log_to_driver=False,
        _temp_dir="/tmp/rcray",
    )
    try:

        def _setup_producer() -> dict[str, Any]:
            class _Producer:
                def produce(self, n: int, size_bytes: int) -> list[Trajectory]:
                    return [_make_traj(f"s{i}", "g0", tokens=16, size_bytes=size_bytes) for i in range(n)]

                def sleep_busy(self, seconds: float) -> str:
                    time.sleep(seconds)
                    return "done"

            return {"producer": _Producer()}

        def _setup_reader() -> dict[str, Any]:
            class _Reader:
                def consume(self, items: list[Trajectory]) -> int:
                    return sum(int(t.transitions[0].action.nbytes) for t in items)

            return {"reader": _Reader()}

        producer = WorkerGroup("producer", "rollout", replicas=1, ranks=1)
        reader = WorkerGroup("reader", "trainer", replicas=1, ranks=1)
        bind_device_groups(
            [
                DeviceGroup(
                    actor_groups=(
                        ActorGroup(members=(producer,), setup=_setup_producer, name="prod"),
                        ActorGroup(members=(reader,), setup=_setup_reader, name="cons"),
                    ),
                    device="cpu",
                )
            ],
            backend="ray",
            data_plane="driver_planned",
            num_cpus=6,
        )

        produced = producer.produce(32, 1 << 20)
        per_cell = route_samples(produced, reader)
        live_mib = _plasma_used_mib()
        assert live_mib >= 24.0, f"expected >=24 MiB live in Plasma, got {live_mib}"

        busy_handle = producer.sleep_busy(3.0)
        start = time.monotonic()
        total_bytes = resolve_all(reader.consume(per_cell))
        elapsed = time.monotonic() - start
        assert total_bytes == [32 * (1 << 20)]
        assert elapsed < 2.0, f"consumer should read Plasma objects while producer is busy, took {elapsed:.2f}s"
        assert resolve_all(busy_handle) == ["done"]

        release_result_handles(produced, busy_handle)
        del produced, per_cell, busy_handle
        gc.collect()
        deadline = time.monotonic() + 10.0
        after_mib = _plasma_used_mib()
        while after_mib > 1.0 and time.monotonic() < deadline:
            time.sleep(0.25)
            after_mib = _plasma_used_mib()
        assert after_mib <= 1.0, f"expected Plasma to free objects after ref drop, still {after_mib:.2f} MiB"
    finally:
        ray.shutdown()


def test_to_cpu_skips_plain_scalar_sequences_and_avoids_redundant_copy() -> None:
    from cosmos_framework.posttrain.workers.ray import _to_cpu

    traj = _make_traj("s0", "g0", tokens=32)
    traj.transitions[0].policy_info["rollout_logprobs"] = [-0.1 * i for i in range(512)]
    traj.transitions[0].policy_info["completion_ids"] = list(range(512))
    # _make_traj starts with `features` requires_grad=True: first pass detaches `features` while
    # preserving scalar lists in-place; second pass on the already-CPU trajectory is a zero-copy no-op.
    cpu_traj = _to_cpu(traj)
    assert cpu_traj is not traj
    assert not cpu_traj.transitions[0].obs.representations["features"].requires_grad
    assert traj.transitions[0].obs.representations["features"].requires_grad
    assert (
        cpu_traj.transitions[0].policy_info["rollout_logprobs"] is traj.transitions[0].policy_info["rollout_logprobs"]
    )
    assert cpu_traj.transitions[0].policy_info["completion_ids"] is traj.transitions[0].policy_info["completion_ids"]
    assert _to_cpu(cpu_traj) is cpu_traj
