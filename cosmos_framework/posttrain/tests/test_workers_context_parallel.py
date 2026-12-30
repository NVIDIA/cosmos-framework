# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A context-parallel group is one data coordinate: meshes, dispatch, placement and PPO gathers."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
from torch.multiprocessing.spawn import spawn  # noqa: E402

from cosmos_framework.posttrain.algorithm.ppo.batch import PPOUpdatePlan  # noqa: E402
from cosmos_framework.posttrain.algorithm.ppo.views import (  # noqa: E402
    CriticScore,
    PPOEpisode,
    PPOTrainingEpisode,
    ReferenceScore,
    ScoredPPOEpisode,
    episode_to_trajectory,
)
from cosmos_framework.posttrain.algorithm.ppo.wire import (  # noqa: E402
    batch_digest,
    global_batch_digest,
    prepared_batch_receipt,
)
from cosmos_framework.posttrain.config import build  # noqa: E402
from cosmos_framework.posttrain.model.parallel_dims import ParallelDims, context_parallel_size  # noqa: E402
from cosmos_framework.posttrain.roles.trainer.ppo_runtime import (  # noqa: E402
    model_dp_coordinate,
    run_ppo_batch_update,
)
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory  # noqa: E402
from cosmos_framework.posttrain.utils.dist import context_parallel_groups  # noqa: E402
from cosmos_framework.posttrain.workers.worker_group import (  # noqa: E402
    CollectiveHandle,
    RankAligned,
    WorkerGroup,
    _local_select,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _Mesh:
    """The flattened ``(dp_replicate, dp_shard)`` DeviceMesh view one rank sees."""

    def __init__(self, rank: int, shape: tuple[int, int]) -> None:
        self.rank = rank
        self.shape = shape
        self.ndim = len(shape)

    def size(self, dim: int | None = None) -> int:
        return self.shape[0] * self.shape[1] if dim is None else self.shape[dim]

    def get_local_rank(self, dim: int) -> int:
        return self.rank // self.shape[1] if dim == 0 else self.rank % self.shape[1]


def _dims(rank: int, *, dp: tuple[int, int], cp: int) -> SimpleNamespace:
    return SimpleNamespace(dp_enabled=True, dp_mesh=_Mesh(rank, dp), cp=cp)


def test_parallel_dims_overlays_context_parallel_on_the_data_ranks() -> None:
    dims = ParallelDims(world_size=8, dp_replicate=2, dp_shard=4, cp=2)

    assert (dims.dp_replicate, dims.dp_shard, dims.cp) == (2, 4, 2)
    assert context_parallel_size(dims) == 2
    assert context_parallel_size(None) == 1
    with pytest.raises(ValueError, match="must divide dp_shard=2"):
        ParallelDims(world_size=8, dp_replicate=4, dp_shard=2, cp=4)


@pytest.mark.parametrize(("dp", "cp"), [((1, 8), 2), ((2, 4), 2), ((1, 8), 4), ((1, 4), 4)])
def test_a_context_parallel_group_is_one_data_coordinate(dp: tuple[int, int], cp: int) -> None:
    world = dp[0] * dp[1]
    expected = [(rank // cp, world // cp) for rank in range(world)]

    assert [build._dp_coords(_dims(rank, dp=dp, cp=cp)) for rank in range(world)] == expected
    # A single CP group spanning the role is still one coordinate, not the raw process-group rank.
    assert [model_dp_coordinate(_dims(rank, dp=dp, cp=cp)) for rank in range(world)] == expected


def test_context_parallel_groups_keep_one_agreeing_entry_per_group() -> None:
    assert context_parallel_groups(["a", "a", "b", "b"], 2, "test") == ["a", "b"]
    assert context_parallel_groups(["a", "b"], 1, "test") == ["a", "b"]
    # Members can be whole episode shards, so the error names ranks instead of printing them.
    with pytest.raises(
        RuntimeError, match=r"differs inside context-parallel group 1: ranks \[3\] disagree with rank 2$"
    ):
        context_parallel_groups(["a", "a", "b", "c"], 2, "test")
    with pytest.raises(ValueError, match="do not form context-parallel groups"):
        context_parallel_groups(["a", "a", "b"], 2, "test")


def test_worker_group_context_parallel_needs_a_model_world_it_divides() -> None:
    assert WorkerGroup("critic", "critic", ranks=4, model_parallelism=(1, 4), context_parallel=2).context_parallel == 2
    assert WorkerGroup("data", "env").context_parallel == 1
    with pytest.raises(ValueError, match="requires model_parallelism"):
        WorkerGroup("critic", "critic", ranks=4, context_parallel=2)
    with pytest.raises(ValueError, match="requires model_parallelism"):
        WorkerGroup("critic", "critic", ranks=6, model_parallelism=(1, 6), context_parallel=4)
    with pytest.raises(ValueError, match="positive integer"):
        WorkerGroup("critic", "critic", ranks=4, model_parallelism=(1, 4), context_parallel=True)


def test_local_selection_hands_a_context_parallel_group_one_shard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 3)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)

    args, kw = _local_select("critic", "predict", (["e0", "e1", "e2", "e3"],), {}, context_parallel=2)

    assert args == (["e2", "e3"],) and kw == {}


def _handle(
    shape: tuple[int, int], context_parallel: int = 1, *, follower_bulk_retired: bool = False
) -> CollectiveHandle:
    replicas, ranks = shape
    refs = {(r, k): f"ref_{r}_{k}" for r in range(replicas) for k in range(ranks)}
    return CollectiveHandle(
        refs,
        shape,
        getter=lambda value: value,
        context_parallel=context_parallel,
        follower_bulk_retired=follower_bulk_retired,
    )


def test_dispatch_routes_one_lane_per_producer_group_to_every_consumer_group_rank() -> None:
    pytest.importorskip("ray")
    from cosmos_framework.posttrain.workers.grid import GridBackend

    backend = GridBackend({(0, 0): ("sid0", object())}, shape=(1, 1))
    route = {"kind": "critic", "method": "predict", "param": "trajectories", "select_kw": {}}

    context_parallel = backend._align_one(
        _handle((1, 4), context_parallel=2, follower_bulk_retired=True),
        0,
        1,
        (1, 4),
        consumer_context_parallel=2,
        **route,
    )
    plain = backend._align_one(_handle((1, 4)), 0, 1, (1, 4), **route)

    # A CP2 reference repeats each shard on its group's two lanes; only the leaders are units, and both
    # ranks of a CP2 critic group select (and so pull) each shard.
    assert context_parallel.refs == ["ref_0_0", "ref_0_2"] and context_parallel.readers == 2
    assert plain.refs == ["ref_0_0", "ref_0_1", "ref_0_2", "ref_0_3"] and plain.readers == 1
    # The followers carry no data for the edge, but the consumer awaits them, so their failures reach it.
    assert context_parallel.completions == ["ref_0_1", "ref_0_3"] and plain.completions == []
    # A producer that kept bulk on the lanes this edge skips would leak it, so the edge refuses it.
    with pytest.raises(ValueError, match="CONTEXT_PARALLEL_SHARD_OUTPUTS"):
        backend._align_one(_handle((1, 4), context_parallel=2), 0, 1, (1, 4), consumer_context_parallel=2, **route)


def test_each_consumer_replica_awaits_the_followers_of_the_groups_it_reads() -> None:
    pytest.importorskip("ray")
    from cosmos_framework.posttrain.workers.grid import GridBackend

    handle = _handle((1, 4), context_parallel=2, follower_bulk_retired=True)
    backend = GridBackend({(0, 0): ("sid0", object())}, shape=(1, 1))
    route = {"kind": "critic", "method": "predict", "param": "trajectories", "select_kw": {}}

    replicas = [backend._align_one(handle, r, 0, (2, 2), consumer_context_parallel=2, **route) for r in range(2)]

    assert [(d.refs, d.completions) for d in replicas] == [(["ref_0_0"], ["ref_0_1"]), (["ref_0_2"], ["ref_0_3"])]
    with pytest.raises(ValueError, match="not the first lane"):
        handle.follower_refs(0, 1)


def test_a_retired_follower_lane_cannot_be_routed_but_its_metadata_still_resolves() -> None:
    pytest.importorskip("ray")
    from cosmos_framework.posttrain.workers.grid import GridBackend

    handle = _handle((1, 4), context_parallel=2, follower_bulk_retired=True)
    backend = GridBackend({(0, 0): ("sid0", object())}, shape=(1, 1))

    assert handle.ref_at(0, 2) == "ref_0_2"
    with pytest.raises(RuntimeError, match="dropped its bulk"):
        handle.ref_at(0, 3)
    with pytest.raises(RuntimeError, match="dropped its bulk"):
        backend._align_one(RankAligned(handle), 0, 1, (1, 4))
    # Receipts and failure draining read every lane's metadata, which the retirement leaves intact.
    assert handle.all() == {(0, k): f"ref_0_{k}" for k in range(4)}


class _RecordingActor:
    """Records each ``invoke.remote`` call instead of running it."""

    def __init__(self) -> None:
        self.retired: list[bool] = []
        self.invoke = SimpleNamespace(remote=self._remote)

    def _remote(self, name: str, method: str, args: tuple, kw: dict, retire_output_bulk: bool = False) -> str:
        self.retired.append(retire_output_bulk)
        return f"{name}.{method}"


def test_submit_has_only_the_follower_lanes_of_a_shard_producer_drop_their_bulk() -> None:
    pytest.importorskip("ray")
    from cosmos_framework.posttrain.workers.grid import GridBackend

    actors = {(0, k): _RecordingActor() for k in range(4)}
    backend = GridBackend(
        {cell: (f"sid{cell[1]}", actor) for cell, actor in actors.items()},
        shape=(1, 4),
        wg_context_parallel={"critic": 2},
    )

    predicted = backend.submit("critic", None, "predict", (), {}, kind="critic")
    installed = backend.submit("critic", None, "install_targets", (), {}, kind="critic")
    unsplit = backend.submit("value", None, "predict", (), {}, kind="critic")

    retired = [actors[(0, k)].retired for k in range(4)]
    assert [calls[0] for calls in retired] == [False, True, False, True]
    assert (predicted.context_parallel, predicted.follower_bulk_retired) == (2, True)
    # A method outside CONTEXT_PARALLEL_SHARD_OUTPUTS, or a WG without CP, keeps every lane's bulk.
    assert [calls[1:] for calls in retired] == [[False, False]] * 4
    assert (installed.context_parallel, installed.follower_bulk_retired) == (2, False)
    assert (unsplit.context_parallel, unsplit.follower_bulk_retired) == (1, False)


def test_a_context_parallel_round_leaves_no_bulk_in_either_producer_lane() -> None:
    pytest.importorskip("ray")
    from cosmos_framework.posttrain.comm.codec import pack_payload
    from cosmos_framework.posttrain.comm.transfer.movers import LocalStoreMover
    from cosmos_framework.posttrain.workers.grid import GridBackend
    from cosmos_framework.posttrain.workers.ray import _HostImpl, _resolve_dispatched

    carried: list[Trajectory] = []

    class _Reference:
        def score(self) -> list[Trajectory]:
            return [_trajectory(_episode("episode-0")), _trajectory(_episode("episode-1"))]

        def forward_carried(self) -> list[Trajectory]:
            return carried

    lanes = []
    for lane in range(2):
        host = _HostImpl()
        host.run_setup(lambda: {"reference": _Reference()}, codec=True, store_id=f"cp-topology-lane{lane}")
        lanes.append(host)
    payloads = {
        (0, lane): host.invoke("reference", "score", (), {}, retire_output_bulk=lane == 1)
        for lane, host in enumerate(lanes)
    }

    assert len(lanes[0]._store) > 0 and len(lanes[1]._store) == 0
    handle = CollectiveHandle(payloads, (1, 2), context_parallel=2, follower_bulk_retired=True)
    dispatched = GridBackend({(0, 0): ("sid0", object())}, shape=(1, 1))._align_one(
        handle,
        0,
        0,
        (1, 2),
        kind="critic",
        method="predict",
        param="trajectories",
        select_kw={},
        consumer_context_parallel=2,
    )
    # Both ranks of the consuming CP2 group hold data coordinate (0, 1) and pull the same shard.
    pulled = [_resolve_dispatched(dispatched, LocalStoreMover(), True, dp_rank=0, dp_world=1) for _rank in range(2)]

    assert [[item.id for item in shard] for shard in pulled] == [["episode-0", "episode-1"]] * 2
    assert len(lanes[0]._store) == 0 and len(lanes[1]._store) == 0
    # A follower's result can carry bulk its own store already published; retiring the result keeps it.
    store = lanes[1]._store
    assert store is not None
    carried.extend(pack_payload([_trajectory(_episode("carried"))], store))
    published = len(store)
    lanes[1].invoke("reference", "forward_carried", (), {}, retire_output_bulk=True)
    assert published > 0 and len(store) == published


def test_placement_resolves_the_model_world_context_parallel_degree() -> None:
    from cosmos_framework.posttrain.control.placement.colocate import ActorGroup, _resolve_group_context_parallel

    critic = ActorGroup(
        members=(WorkerGroup("critic", "critic", ranks=4, model_parallelism=(1, 4), context_parallel=4),),
        setup=dict,
    )

    assert _resolve_group_context_parallel(critic, (1, 4)) == 4
    assert _resolve_group_context_parallel(ActorGroup(members=(WorkerGroup("data", "env"),), setup=dict), None) == 1
    with pytest.raises(ValueError, match="must divide the model WG's dp_shard=2"):
        _resolve_group_context_parallel(critic, (2, 2))
    # The actor's one mesh sets every hosted body's data coordinate, so a member at another degree
    # would select with coordinates that disagree with its reader counts.
    with pytest.raises(ValueError, match="must declare its degree 4"):
        _resolve_group_context_parallel(
            ActorGroup(members=(*critic.members, WorkerGroup("data", "env")), setup=dict), (1, 4)
        )


def test_grpo_dispatch_counts_logical_data_ranks() -> None:
    from cosmos_framework.posttrain.entrypoints.grpo import declare_wgs

    groups = declare_wgs(
        4, shapes={"policy": (1, 32), "rollout": (8, 4)}, policy_parallelism=(1, 32), context_parallel=2
    )
    assert groups["policy"].ranks == 32 and groups["policy"].context_parallel == 2
    assert all(group.context_parallel == 1 for name, group in groups.items() if name != "policy")


def test_only_ppo_consumes_a_configured_context_parallel_degree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the opt-out used by DPO under the existing required CPU test ID."""
    spec = SimpleNamespace(parallelism=SimpleNamespace(cp=2))
    monkeypatch.setattr(build, "select_policy_backend", lambda _config: SimpleNamespace(native_spec=spec))

    assert build.resolve_policy_context_parallel(object()) == 2
    with pytest.raises(ValueError, match="DPO does not support context parallelism"):
        build.require_no_context_parallel(object(), "DPO")
    spec.parallelism.cp = 0
    with pytest.raises(ValueError, match="positive integer"):
        build.resolve_policy_context_parallel(object())
    monkeypatch.setattr(build, "select_policy_backend", lambda _config: SimpleNamespace(native_spec=None))
    assert build.resolve_policy_context_parallel(object()) == 1
    build.require_no_context_parallel(object(), "DPO")


def test_hugging_face_backend_rejects_context_parallel() -> None:
    from cosmos_framework.posttrain.model.hf import build_hf_model

    with pytest.raises(ValueError, match="no context parallelism"):
        build_hf_model(SimpleNamespace(), SimpleNamespace(cp=2))


def test_ppo_batch_divisibility_counts_context_parallel_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.config import config_ppo

    monkeypatch.setattr(build, "normalize_model_backend", lambda _backend: "i4")
    monkeypatch.setattr(build, "native_policy_build_spec", lambda _config: SimpleNamespace(value_builder="a.b"))
    monkeypatch.setattr(build, "resolve_policy_parallelism", lambda _config, ranks: (1, ranks))
    monkeypatch.setattr(build, "resolve_policy_context_parallel", lambda _config: 2)
    config: Any = SimpleNamespace(
        model_backend="i4",
        grid=SimpleNamespace(policy_shape=lambda: (1, 8), reference_ranks=4, critic_ranks=4),
    )

    assert config_ppo._model_dp_worlds(config) == (4, 2)
    config.grid.reference_ranks = 3
    with pytest.raises(ValueError, match="reference dp_shard=3"):
        config_ppo._model_dp_worlds(config)


def _episode(episode_id: str) -> PPOEpisode:
    return PPOEpisode(
        episode_id=episode_id,
        policy_version=0,
        rendered_prompt="1 + 1 =",
        prompt_token_ids=(5, 6, 7),
        action_token_ids=(2, 3),
        action_mask=(True, True),
        terminated=True,
        truncated=False,
        old_logprobs=(-1.25, -0.75),
        terminal_reward=1.0,
    )


def _trajectory(episode: PPOEpisode) -> Trajectory:
    inputs = {"input_ids": torch.tensor([episode.prompt_token_ids + episode.action_token_ids])}  # [1,P+T]
    return episode_to_trajectory(
        episode,
        observation=ObsBundle(representations={"prompt": episode.rendered_prompt}, id=episode.episode_id),
        processor_inputs_by_role=dict.fromkeys(("policy", "reference", "critic"), inputs),
        completion_text="2",
    )


def _training_item(episode: PPOEpisode) -> PPOTrainingEpisode:
    common: dict[str, Any] = {
        "episode_id": episode.episode_id,
        "policy_version": episode.policy_version,
        "rendered_prompt": episode.rendered_prompt,
        "prompt_token_ids": episode.prompt_token_ids,
        "action_token_ids": episode.action_token_ids,
        "action_mask": episode.action_mask,
        "media": episode.media,
    }
    reference = ReferenceScore(
        **common,
        action_logprobs=(-1.0, -0.5),
        support_token_ids=((0, 1), (1, 2)),
        support_probabilities=((0.2, 0.3), (0.1, 0.6)),
        residual_probabilities=(0.5, 0.3),
    )
    critic = CriticScore(**common, values=(0.4, 0.5, 0.6))
    return PPOTrainingEpisode(
        scored=ScoredPPOEpisode(episode=episode, reference=reference, critic=critic),
        action_rewards=(0.1, 1.0),
        advantages=(0.6, -0.25),
        returns=(1.0, 0.25),
        value_advantages=(0.6, -0.25),
    )


def _gather_worker(rank: int, world: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        # One world serves both degrees: CP2 forms two groups, CP4 one group spanning the role.
        for context_parallel in (2, 4):
            groups = world // context_parallel
            episodes = [_episode(f"episode-{index}") for index in range(2 * groups)]
            mine = episodes[2 * (rank // context_parallel) : 2 * (rank // context_parallel + 1)]

            batch_id = global_batch_digest(
                [_trajectory(episode) for episode in mine], context_parallel=context_parallel
            )
            receipt = prepared_batch_receipt(
                batch_id, [_training_item(episode) for episode in mine], context_parallel=context_parallel
            )

            assert batch_id == batch_digest([_trajectory(episode) for episode in episodes])
            assert receipt.episode_ids == tuple(episode.episode_id for episode in episodes)

            counter = {"step": 0}

            def update(microbatches: list[list[str]], mine: list[PPOEpisode] = mine) -> dict[str, float | int]:
                assert {episode_id for microbatch in microbatches for episode_id in microbatch} <= {
                    episode.episode_id for episode in mine
                }
                counter["step"] += 1
                return {"critic_optimizer_step": counter["step"], "value_loss": 1.0}

            update_receipt = run_ppo_batch_update(
                role="critic",
                batch_id=batch_id,
                plan=PPOUpdatePlan(epochs=1, num_minibatches=1, microbatch_size=1, seed=0),
                global_episode_ids=receipt.episode_ids,
                cached_episode_ids=tuple(episode.episode_id for episode in mine),
                parallel_dims=_dims(rank, dp=(1, world), cp=context_parallel),
                optimizer_step=lambda: 0,
                update=update,
            )
            assert update_receipt.optimizer_steps == 1
    finally:
        dist.destroy_process_group()


def test_ppo_global_gathers_count_each_context_parallel_group_once(tmp_path: Path) -> None:
    spawn(_gather_worker, args=(4, (tmp_path / "rendezvous").as_uri()), nprocs=4, join=True)


def _mesh_worker(rank: int, world: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        from cosmos_framework.posttrain.roles.trainer.ppo import PPOPolicyTrainer
        from cosmos_framework.posttrain.workers.ray import _HostImpl

        for dp, context_parallel in (((1, 4), 2), ((2, 2), 2), ((1, 4), 4)):
            host = _HostImpl()
            host.run_setup(dict, ranks=world, model_parallelism=dp, context_parallel=context_parallel)
            # The driver reads back a mesh-free clone; the bodies see the live meshes.
            assert host.pdims().cp == context_parallel
            pdims = host._pdims
            coordinate = build._dp_coords(pdims)
            members = tuple(dist.get_process_group_ranks(pdims.cp_mesh.get_group()))
            gathered: list[Any] = [None] * world
            dist.all_gather_object(gathered, (coordinate, members))
            groups = world // context_parallel

            # The actor builds cosmos3's real meshes: every rank of a CP group shares one data
            # coordinate, and the groups enumerate world // cp of them.
            assert model_dp_coordinate(pdims) == coordinate
            assert all(gathered[member][0] == coordinate for member in members)
            assert sorted({entry[0] for entry in gathered}) == [(index, groups) for index in range(groups)]
            # Each CP group holds one shard, so the policy's advantage moments count it once.
            stats = torch.tensor([float(coordinate[0] + 1), 1.0], dtype=torch.float64)
            reduced = PPOPolicyTrainer._reduce_advantage_stats(
                SimpleNamespace(_context_parallel=context_parallel), stats
            )
            assert reduced.tolist() == [groups * (groups + 1) / 2, float(groups)]
    finally:
        dist.destroy_process_group()


def test_actor_meshes_give_each_context_parallel_group_one_data_coordinate(tmp_path: Path) -> None:
    pytest.importorskip("ray")
    spawn(_mesh_worker, args=(4, (tmp_path / "rendezvous").as_uri()), nprocs=4, join=True)


def test_dpo_and_sft_refuse_context_parallel_before_any_model_work(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.entrypoints import dpo, sft

    spec = SimpleNamespace(parallelism=SimpleNamespace(cp=2))
    monkeypatch.setattr(build, "select_policy_backend", lambda _config: SimpleNamespace(native_spec=spec))
    monkeypatch.setattr(sft, "sft_policy_source", lambda _config: ("model", False))
    config = SimpleNamespace(grid=SimpleNamespace(backend="local", grouping="single", gpu_node_domains=None))

    with pytest.raises(ValueError, match="SFT does not support context parallelism"):
        sft.validate_config_structure(config)
    with pytest.raises(ValueError, match="DPO does not support context parallelism"):
        dpo.run(config, "config.py", [], "out")
