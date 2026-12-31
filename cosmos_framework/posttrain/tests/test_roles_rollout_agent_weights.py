# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""AgentRolloutRole weight receiving decided before the engine is touched (CPU; no engine started)."""

from __future__ import annotations

import asyncio
import json
import subprocess
from builtins import BaseExceptionGroup
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
import torch
from safetensors.torch import save_file

from cosmos_framework.posttrain.comm.transfer.mover import MoveHandle
from cosmos_framework.posttrain.comm.transfer.movers import CopyMover
from cosmos_framework.posttrain.comm.weight_transfer import WeightPayload, WeightSync
from cosmos_framework.posttrain.config.build import REPLICA_INDEX_ENV
from cosmos_framework.posttrain.control.loop.weight_sync import suspend_generation
from cosmos_framework.posttrain.roles.rollout import agent
from cosmos_framework.posttrain.roles.rollout.agent import AgentRolloutRole
from cosmos_framework.posttrain.roles.rollout.base import WeightReceiverBase
from cosmos_framework.posttrain.roles.rollout.serving.config import ServiceHandle, ServiceReadiness, ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.publication import WeightPublication
from cosmos_framework.posttrain.roles.rollout.serving.weights import (
    PackedBucket,
    packed_capacity,
    source_manifest,
    validate_source_plan,
    weight_names_digest,
)
from cosmos_framework.posttrain.schema import ObsBundle
from cosmos_framework.posttrain.tests.helpers import agent_service
from cosmos_framework.posttrain.tests.helpers.agent_run_dir import agent_run_dir
from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group, run_spawned_ranks
from cosmos_framework.posttrain.utils.dist import run_rank_converged

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

SERVED = {"lm_head.weight": (8, 4), "model.norm.weight": (4,), "model.layers.0.mlp.experts.gate_up_proj": (2, 6, 4)}
AUDIO = "audio.projector.norm.weight"
AUDIO_PREFIXES = ("audio.",)


def _checkpoint(root: Path, *, extra_weight: str | None = None) -> Path:
    root.mkdir(parents=True)
    tensors = {name: torch.zeros(shape, dtype=torch.bfloat16) for name, shape in SERVED.items()}
    if extra_weight is not None:
        tensors[extra_weight] = torch.zeros(4, dtype=torch.bfloat16)
    save_file(tensors, str(root / "model-00001-of-00002.safetensors"))
    # The speculative-decoding head is not served, so a stream must omit it.
    save_file(
        {"mtp.fc.weight": torch.zeros(4, 8, dtype=torch.bfloat16)}, str(root / "model-00002-of-00002.safetensors")
    )
    weight_map = {name: "model-00001-of-00002.safetensors" for name in tensors}
    weight_map["mtp.fc.weight"] = "model-00002-of-00002.safetensors"
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return root


def _plan(shapes: dict[str, tuple[int, ...]], dtype: str = "torch.float32") -> list[list[tuple]]:
    return [[(name, shape, dtype)] for name, shape in sorted(shapes.items())]


@pytest.fixture
def training_role(monkeypatch: pytest.MonkeyPatch) -> Iterator[AgentRolloutRole]:
    with agent_run_dir() as root:  # serving refuses a TMPDIR and an output directory under /tmp
        (root / "image.sqsh").touch()
        config = root / "service.json"
        runtime = {
            "image": str(root / "image.sqsh"),
            "model_path": str(_checkpoint(root / "model")),
            "weight_updates": True,
        }
        config.write_text(
            json.dumps({"proxy": {"model": "fixture-model", "output_dir": str(root / "serving")}, "runtime": runtime})
        )
        original_popen = subprocess.Popen

        def launch(command: list[str], **kwargs: object) -> subprocess.Popen:
            return original_popen([command[0], "-m", agent_service.__name__, *command[3:]], **kwargs)

        monkeypatch.setenv(REPLICA_INDEX_ENV, "0")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        monkeypatch.setenv("TMPDIR", str(root / "tmp"))
        monkeypatch.setattr(agent.subprocess, "Popen", launch)
        role = AgentRolloutRole(str(config))
        launch_id = uuid4().hex
        try:
            role.prepare_service(launch_id)
            role.start([role.describe_worker()])
            connection = ServiceHandle(
                "http://unused.invalid",
                str(role.output / "private/admin.token"),
                "fixture-model",
                "",
                "http://unused.invalid",
            )
            agent_service.publish_record(role, asdict(ServiceReadiness(launch_id, connection)))
            role.bind_weight_backend(WeightSync(CopyMover()))
            yield role
        finally:
            role.close()


def test_source_manifest_lists_served_tensors_from_safetensors_headers(tmp_path: Path) -> None:
    assert source_manifest(str(_checkpoint(tmp_path / "model"))) == SERVED


@pytest.fixture
def audio_checkpoint(tmp_path: Path) -> str:
    """A synthetic audio branch independent of any particular serving family."""
    return str(_checkpoint(tmp_path / "model", extra_weight=AUDIO))


def test_source_manifest_omits_the_served_familys_unloaded_tensors(audio_checkpoint: str) -> None:
    assert source_manifest(audio_checkpoint, AUDIO_PREFIXES) == SERVED
    assert source_manifest(audio_checkpoint) == {**SERVED, AUDIO: (4,)}


def _assert_served_plan(publication: WeightPublication, monkeypatch: pytest.MonkeyPatch, extra_weight: str) -> None:
    from fastapi import HTTPException

    replica = publication.replicas[0]
    monkeypatch.setattr(replica.engine, "pause", lambda mode: None)

    async def bind() -> None:
        await publication.suspend(None)
        body = {"fence": publication.fence, "weight_version": 1}
        with pytest.raises(HTTPException, match="does not cover the served checkpoint"):
            await publication.bind_plan(replica, {**body, "plan": _plan({**SERVED, extra_weight: (4,)})})
        assert publication.plan is None
        await publication.bind_plan(replica, {**body, "plan": _plan(SERVED)})
        assert replica.plan == _plan(SERVED)

    asyncio.run(bind())


def test_a_serving_stream_covers_the_checkpoint_without_its_audio_branch(
    audio_checkpoint: str, publication: WeightPublication, monkeypatch: pytest.MonkeyPatch
) -> None:
    publication.model_path = audio_checkpoint
    publication.proxy.family = SimpleNamespace(unserved_checkpoint_prefixes=AUDIO_PREFIXES, fp32_buffer_suffixes=())
    _assert_served_plan(publication, monkeypatch, AUDIO)


def test_packed_capacity_is_the_largest_bucket_including_an_oversized_tensor() -> None:
    plan = [
        [("a", (4, 4), "torch.bfloat16"), ("b", (4,), "torch.float32")],  # 32 + 16 bytes
        [("huge", (100,), "torch.float32")],  # one tensor above any bucket cap: 400 bytes
    ]
    assert packed_capacity(plan) == 400
    assert packed_capacity(plan[:1]) == 48


@pytest.mark.parametrize(
    ("shapes", "message"),
    [
        ({k: v for k, v in SERVED.items() if k != "model.norm.weight"}, "does not cover the served checkpoint"),
        ({**SERVED, "mtp.fc.weight": (4, 8)}, "does not cover the served checkpoint"),
        ({**SERVED, "model.norm.weight": (5,)}, "shapes differ from the served checkpoint"),
    ],
)
def test_stream_is_refused_against_the_source_checkpoint_before_the_engine(
    tmp_path: Path, shapes: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_source_plan(str(_checkpoint(tmp_path / "checkpoint")), _plan(shapes))


def test_stream_requires_suspended_generation(training_role: AgentRolloutRole) -> None:
    training_role._suspended = False  # as after a resume
    with pytest.raises(RuntimeError, match="needs a ready, suspended engine"):
        training_role.set_bucket_plan(_plan(SERVED))


@pytest.mark.parametrize("enabled,supported", [(False, True), (True, False), (True, True)])
def test_tp_shards_require_opt_in_and_mover_capability(
    training_role: AgentRolloutRole, monkeypatch: pytest.MonkeyPatch, enabled: bool, supported: bool
) -> None:
    role = training_role
    entries = {name: dict(shape=list(shape), dtype="torch.float32", parts=[]) for name, shape in SERVED.items()}

    assert role._weight_backend.tp_shards is False
    if enabled:
        role._weight_backend.tp_shards = True
    expected = enabled and supported

    command = Mock(return_value=[entries, entries])

    monkeypatch.setattr(role._weight_backend.mover, "supports_weight_shards", supported, raising=False)
    monkeypatch.setattr(role, "runtime", SimpleNamespace(tensor_parallel_size=2))
    monkeypatch.setattr(role, "_staging", None)
    monkeypatch.setattr(role, "_weights", lambda: SimpleNamespace(command=command))
    monkeypatch.setattr(role, "_gpu_uuid", lambda: "gpu-0")
    monkeypatch.setattr(role, "_leader", lambda callback, context: callback())
    monkeypatch.setattr(role, "is_ready", lambda: True)
    assert (role.negotiate_weight_shards(_plan(SERVED)) is not None) is expected
    assert command.call_count == int(expected)


def test_training_serving_refuses_generation_until_committed_weights_resume(training_role: AgentRolloutRole) -> None:
    prompt = [ObsBundle(id="p", representations={"prompt": "hi"})]
    with pytest.raises(RuntimeError, match="until committed weights resume"):
        training_role.generate(prompt)
    with pytest.raises(RuntimeError, match="no committed weights to resume"):
        training_role.resume_engines()
    training_role.engine_invalidated = True  # a stream that started but never finished
    with pytest.raises(RuntimeError, match="relaunch the service"):
        training_role.generate(prompt)


class _RoutedExperts(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w13_weight = torch.nn.Parameter(torch.ones(2, 4))


class _ServedModel(torch.nn.Module):
    """vLLM's layout: routed experts live on a child, but ``load_weights`` reports their container."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(4)
        self.experts = torch.nn.Module()
        self.experts.routed_experts = _RoutedExperts()
        self.lm_head = torch.nn.Module()
        self.lm_head.register_parameter("weight", self.norm.weight)
        self.reported_names: set[str] | None = {"lm_head.weight", "experts.w13_weight"}

    def load_weights(self, weights: list) -> set[str] | None:
        return self.reported_names


def test_worker_extension_replies_are_json_in_live_parameter_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.posttrain.roles.rollout import vllm_weights
    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    monkeypatch.setattr(vllm_weights, "_vllm_routed_expert_owner_names", lambda model: ["experts.routed_experts"])
    model = _ServedModel()
    worker = PosttrainWeightExtension()
    worker.rank = 0
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    live = ["experts.routed_experts.w13_weight", "norm.bias", "norm.weight"]
    # EngineControl.rpc decodes every reply as JSON.
    assert json.loads(worker.posttrain_live_parameters()) == sorted([*live, "lm_head.weight"])
    assert sorted(json.loads(worker.posttrain_parameter_digests())) == live
    # No routed-experts capture here, so the update needs no re-bind (`posttrain_rebind_routed_experts`).
    assert json.loads(worker.posttrain_capture_loads("test-fence")) is False
    assert json.loads(worker.posttrain_capture_loads("test-fence")) is False  # the recorder is installed once
    # A layer under native reload may temporarily expose different parameters before its kernel storage returns.
    with monkeypatch.context() as transient:
        transient.delattr(model.experts.routed_experts, "w13_weight")
        model.load_weights([])
    receipt = json.loads(worker.posttrain_weight_receipt())
    assert receipt["fence"] == "test-fence" and receipt["missing"] == ["norm.bias"]
    assert receipt["buckets"] == [
        [weight_names_digest([]), weight_names_digest(["experts.routed_experts.w13_weight", "norm.weight"])]
    ]
    assert json.loads(worker.posttrain_live_parameters()) == live

    model.experts.register_parameter("w13_weight", torch.nn.Parameter(torch.ones(2, 4)))  # [2,4]
    worker.posttrain_capture_loads("test-fence")
    # Native reload may recreate a tied Parameter around the same inference storage.
    model.lm_head.weight = torch.nn.Parameter(model.norm.weight.detach())  # [4]
    model.load_weights([])
    names = json.loads(worker.posttrain_live_parameters())
    assert "norm.weight" in names and "lm_head.weight" not in names
    # An unreported load must return to the native IPC fence and leave a missing proof.
    model.reported_names = None
    assert model.load_weights([]) is None
    assert json.loads(worker.posttrain_weight_receipt())["buckets"] == [
        [weight_names_digest([]), weight_names_digest(["experts.w13_weight", "norm.weight"])],
        [weight_names_digest([]), None],
    ]
    model.lm_head.weight = torch.nn.Parameter(model.norm.weight.detach().clone())  # [4]
    with pytest.raises(RuntimeError, match="did not restore tied parameter"):
        worker.posttrain_live_parameters()


def test_weight_edge_needs_weight_updates_and_no_replica_broadcast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(REPLICA_INDEX_ENV, "0")
    role = AgentRolloutRole(str(agent_service.service_config(tmp_path)))
    with pytest.raises(ValueError, match="requires runtime.weight_updates=true"):
        role.bind_weight_backend(WeightSync(CopyMover()))
    with pytest.raises(NotImplementedError, match="replica broadcast is unsupported"):
        role.initialize_weight_broadcast()


@pytest.mark.parametrize("stop_fails", [False, True])
def test_queued_staged_bucket_never_reuses_an_unconfirmed_import(
    training_role: AgentRolloutRole, monkeypatch: pytest.MonkeyPatch, stop_fails: bool
) -> None:
    role = training_role
    staging = role._staging
    assert staging is not None
    plan = [[("q", (1,), "torch.float32")], [("v", (1,), "torch.float32")]]
    role._weight_backend.set_bucket_plan(plan)
    role._stream_version = 2
    mover = role._weight_backend.mover
    fetch = Mock(wraps=mover.fetch)
    pack = Mock(return_value=PackedBucket(["q"], ["float32"], [[1]], [4]))
    client = Mock()
    client.update.side_effect = TimeoutError("native load acknowledgement lost")
    monkeypatch.setattr(mover, "fetch", fetch)
    monkeypatch.setattr(staging, "pack", pack)
    monkeypatch.setattr(role, "_weights", lambda: client)
    monkeypatch.setattr(role, "_gpu_uuid", lambda: "local")
    with monkeypatch.context() as fault:
        if stop_fails:
            allocation = torch.empty(4, dtype=torch.uint8)  # [4]
            staging.buffer = allocation  # [4]
            fault.setattr(staging, "_unconfirmed_exports", [])
            fault.setattr(role, "_stop_service", Mock(side_effect=OSError("stop unconfirmed")))
        payload = WeightPayload(2, MoveHandle("copy", {"q": torch.ones(1)}))  # q: [1]
        with pytest.raises(BaseExceptionGroup if stop_fails else RuntimeError):
            role.apply_bucket(payload, 0)
        with pytest.raises(RuntimeError, match="refusing a queued bucket"):
            role.apply_bucket(payload, 1)
        assert fetch.call_count == pack.call_count == client.update.call_count == 1
        if stop_fails:
            assert len(staging._unconfirmed_exports) == 1 and staging._unconfirmed_exports[0] is allocation
            assert staging.buffer is None
        else:
            assert role.process.poll() is not None


def test_close_releases_weight_resources_once_even_when_the_stop_fails(
    training_role: AgentRolloutRole, monkeypatch: pytest.MonkeyPatch
) -> None:
    released: list[str] = []
    client = httpx.Client()
    monkeypatch.setattr(training_role, "_weight_client", client)
    monkeypatch.setattr(training_role._staging, "release", lambda: released.append("staging"))
    monkeypatch.setattr(training_role._weight_backend, "close", lambda: released.append("backend"))
    stop = agent.stop_process_group

    def failing_stop(*args: object, **kwargs: object) -> None:
        raise OSError("serving process did not stop")

    monkeypatch.setattr(agent, "stop_process_group", failing_stop)
    with pytest.raises(OSError, match="did not stop"):
        training_role.close()
    assert released == ["staging", "backend"]
    assert training_role._staging is None and training_role._weight_backend is None
    assert client.is_closed and training_role._weight_client is None
    monkeypatch.setattr(agent, "stop_process_group", stop)
    training_role.close()  # retries the stop; the resources are already released
    training_role.close()
    assert released == ["staging", "backend"]
    assert training_role.process.poll() is not None


class _Cells:
    """A mesh call's per-cell outcomes, settled through ``as_completed`` as a CollectiveHandle is."""

    def __init__(self, outcomes: dict) -> None:
        self.outcomes = outcomes

    def as_completed(self):
        yield from self.outcomes.items()


def test_no_replica_pauses_while_another_refuses_the_update() -> None:
    paused: list[tuple[int, int]] = []

    class Replicas:
        def close_admission(self) -> _Cells:
            # Replica 0 owns the Proxy and finds a live session; replica 1 has nothing to refuse.
            return _Cells({(0, 0): RuntimeError("weight update refused: 1 session(s)"), (1, 0): None})

        def pause_engines(self) -> _Cells:
            paused.extend([(0, 0), (1, 0)])
            return _Cells({(0, 0): None, (1, 0): None})

    with pytest.raises(RuntimeError, match="weight update refused"):
        suspend_generation(Replicas())
    assert not paused


class _FailingFetch(WeightSync):
    """The real ``WeightSync.apply_bucket`` over a fetch that fails on rank 1 only."""

    def __init__(self, rank: int) -> None:
        self.rank, self.mover, self.apply_timings = rank, None, []

    def fetch_bucket_state(self, payload: object, i: int) -> dict:
        if self.rank == 1:
            raise OSError("transport cut on this rank")
        return {"w": torch.zeros(2)}

    def bucket_count(self) -> int:
        return 2


class _StagingReceiver(WeightReceiverBase):
    """The base receive flow whose sink, like ``AgentRolloutRole._engine_sink``, opens with a replica collective."""

    model = None

    def _load_engine_bucket(self, state: dict) -> None:
        run_rank_converged(lambda: None, "agent weight bucket staging")


class _GuardedReceiver(_StagingReceiver):
    _weight_group = None
    _weight_errors = AgentRolloutRole._weight_errors
    _guard_fetch = AgentRolloutRole._guard_fetch


def _fetch_failure_worker(rank: int, world_size: int, rendezvous_path: str, output: object, guarded: bool) -> None:
    import torch.distributed as dist

    init_gloo_process_group(rank, world_size, rendezvous_path, timeout_seconds=5.0)
    # Finish rendezvous on every rank before injecting a fetch failure. Otherwise
    # the failing rank can destroy Gloo while its peer is still connecting.
    dist.barrier()
    receiver = _GuardedReceiver() if guarded else _StagingReceiver()
    if guarded:
        # Exercise a private host group while retaining the default world used by other roles.
        receiver._weight_group = dist.new_group(backend="gloo")
    receiver._weight_backend = _FailingFetch(rank)
    try:
        receiver.apply_bucket(None, 0)
        output.put((rank, {"error": None}))
    except Exception as error:  # noqa: BLE001 -- the reported error is the assertion target
        output.put((rank, {"error": f"{type(error).__name__}: {error}"}))
    finally:
        if guarded:
            dist.destroy_process_group(receiver._weight_group)
            dist.barrier()  # retiring the private group leaves the actor's default group usable
        dist.destroy_process_group()


@pytest.mark.parametrize("guarded", [True, False])
def test_one_rank_fetch_failure_reaches_every_rank_before_staging(tmp_path: Path, guarded: bool) -> None:
    results = run_spawned_ranks(
        _fetch_failure_worker,
        world_size=2,
        rendezvous_path=tmp_path / "rendezvous",
        args=(guarded,),
        timeout_seconds=60.0,
        context="agent weight fetch failure",
    )
    errors = {rank: result["error"] for rank, result in results.items()}
    assert "transport cut on this rank" in errors[1]
    if guarded:
        # The healthy rank learns the peer's fetch failure instead of waiting in the staging collective.
        assert "agent weight bucket fetch failed" in errors[0] and "transport cut on this rank" in errors[0]
    else:
        # Without the guard the healthy rank enters staging alone and only the collective timeout ends it.
        assert errors[0] is not None and "transport cut on this rank" not in errors[0]


@pytest.mark.parametrize("speculative_draft", [False, True])
def test_publication_arms_the_draft_reload_only_for_engines_with_a_draft(speculative_draft: bool) -> None:
    """``ServingConfig.speculative_draft`` decides whether a level-2 sleep makes the next weights wake reload."""
    config = SimpleNamespace(
        tokenizer_path="model",
        tensor_parallel_size=2,
        weight_update_mode="session_drain",
        control_timeout=ServingConfig.control_timeout,
        update_timeout=ServingConfig.update_timeout,
        speculative_draft=speculative_draft,
        speculative_draft_unloaded=speculative_draft,
    )
    proxy = SimpleNamespace(admin_token="admin", config=config, pool=SimpleNamespace(urls=["http://a", "http://b"]))
    with closing(WeightPublication(proxy, "private")) as publication:
        assert [replica.engine.reloads_draft for replica in publication.replicas] == [speculative_draft] * 2
        assert [replica.engine._draft_unloaded for replica in publication.replicas] == [speculative_draft] * 2


@pytest.fixture
def publication() -> Iterator[WeightPublication]:
    sessions: dict[str, SimpleNamespace] = {}
    admission = {"open": False, "weight_version": 1}

    async def close_session_gate() -> list[str]:
        admission["open"] = False
        return list(sessions)

    proxy = SimpleNamespace(
        admin_token="admin",
        config=SimpleNamespace(
            tokenizer_path="model",
            tensor_parallel_size=2,
            weight_update_mode="session_drain",
            control_timeout=ServingConfig.control_timeout,
            update_timeout=ServingConfig.update_timeout,
            speculative_draft=ServingConfig.speculative_draft,
            speculative_draft_unloaded=ServingConfig.speculative_draft_unloaded,
        ),
        pool=SimpleNamespace(urls=["http://engine"]),
        admission=admission,
        sessions=sessions,
        close_session_gate=close_session_gate,
    )
    with closing(WeightPublication(proxy, "private")) as publication:
        yield publication


def test_publication_fences_admission_before_pause_and_requires_all_workers_to_resume(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    proxy = publication.proxy
    replica = publication.replicas[0]
    publication.phase, publication.fence = "serving", "previous"
    replica.phase, replica.version = "published", 1
    proxy.admission["open"] = True
    proxy.sessions["active"] = Mock(metadata={})
    paused: list[bool] = []
    monkeypatch.setattr(replica.engine, "pause", lambda mode: paused.append(proxy.admission["open"]))
    with pytest.raises(HTTPException, match="weight update refused"):
        asyncio.run(publication.suspend("previous"))
    assert not paused and not proxy.admission["open"]

    proxy.sessions.clear()
    asyncio.run(publication.suspend("previous"))
    assert paused == [False]
    monkeypatch.setattr(replica.engine, "rpc", Mock(return_value=[True]))  # Only one of two TP workers answered.
    with pytest.raises(RuntimeError, match="engine resume failed") as error:
        asyncio.run(publication.publish({"fence": publication.fence, "weight_version": 1}))
    assert "1 of 2 engine workers answer" in str(error.value.__cause__)
    assert publication.phase == "failed" and not proxy.admission["open"]


def test_different_tp_bucket_receipts_keep_publication_closed(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = [weight_names_digest([name]) for name in ("q", "k")]
    destinations = [weight_names_digest([name]) for name in ("packed_q", "packed_k")]
    # Both workers report complete coverage, but assign the same destination names to opposite buckets.
    proof = {"fence": "update", "live": weight_names_digest(["packed_q", "packed_k"]), "missing": []}
    reports = [
        dict(proof, rank=rank, buckets=list(zip(sources, order, strict=True)))
        for rank, order in enumerate((destinations, destinations[::-1]))
    ]
    replica = publication.replicas[0]
    publication.fence, publication.phase, publication.target = "update", "suspended", 2
    publication.source_buckets = sources
    replica.phase, replica.expected, replica.applied = "loading", len(sources), len(sources)
    monkeypatch.setattr(replica.engine, "_native", Mock())
    monkeypatch.setattr(replica.engine, "reset_prefix_cache", Mock())
    monkeypatch.setattr(replica.engine, "rpc", Mock(return_value=reports))
    with pytest.raises(ValueError, match="per-bucket loaded names"):
        asyncio.run(publication.apply(0, "finish", {"fence": "update"}))
    assert publication.phase == replica.phase == "failed"
    assert publication.proxy.admission == {"open": False, "weight_version": 1}


@pytest.mark.parametrize("refused", [False, True])
def test_publication_resets_the_prefix_cache_after_installing_weights(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """``rollout.enable_prefix_caching`` relies on this reset: no KV block computed under the previous weights may
    serve a request after a publication, and an engine that refuses the reset keeps the publication closed."""
    sources = [weight_names_digest([name]) for name in ("q", "k")]
    destinations = [weight_names_digest([name]) for name in ("packed_q", "packed_k")]
    report = {
        "fence": "update",
        "live": weight_names_digest(["packed_q", "packed_k"]),
        "missing": [],
        "buckets": list(zip(sources, destinations, strict=True)),
    }
    replica = publication.replicas[0]
    publication.fence, publication.phase, publication.target = "update", "suspended", 2
    publication.source_buckets = sources
    replica.phase, replica.expected, replica.applied = "loading", len(sources), len(sources)
    engine = Mock()  # One parent records the order of the engine calls below.
    engine.rpc.return_value = [dict(report, rank=i) for i in range(2)]
    if refused:
        engine.reset_prefix_cache.side_effect = RuntimeError("engine refused to reset its prefix cache")
    monkeypatch.setattr(replica.engine, "_native", engine.weights)
    monkeypatch.setattr(replica.engine, "reset_prefix_cache", engine.reset_prefix_cache)
    monkeypatch.setattr(replica.engine, "rpc", engine.rpc)
    if refused:
        with pytest.raises(RuntimeError, match="refused to reset its prefix cache"):
            asyncio.run(publication.apply(0, "finish", {"fence": "update"}))
        assert publication.phase == replica.phase == "failed"
        assert publication.proxy.admission == {"open": False, "weight_version": 1}
    else:
        asyncio.run(publication.apply(0, "finish", {"fence": "update"}))
        assert replica.phase == "finished"
    calls = [name for name, _args, _kwargs in engine.mock_calls]
    assert calls.count("reset_prefix_cache") == 1
    assert calls.index("weights.finish_weight_update") < calls.index("reset_prefix_cache")


@pytest.mark.parametrize("corrupt_last_rank", [False, True])
def test_proxy_checks_each_tp_shard_before_any_worker_loads(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch, corrupt_last_rank: bool
) -> None:
    from fastapi import HTTPException

    replica = publication.replicas[0]
    publication.fence, publication.phase = "update", "suspended"
    publication.plan = [[("embedding", (7, 8), "torch.float32")]]
    entries = [
        {"embedding": dict(shape=[7, 8], dtype="torch.float32", parts=[dict(ops=[], shape=[rows, 8])])}
        for rows in (4, 3)
    ]
    rpc = Mock(return_value=entries)
    monkeypatch.setattr(replica.engine, "rpc", rpc)
    monkeypatch.setattr(replica.engine, "start", Mock())
    body = {"fence": "update", "plan": publication.plan, "gpu_uuids": ["gpu-0", "gpu-1"]}
    assert asyncio.run(publication.apply(0, "negotiate", body)) == entries
    with pytest.raises(HTTPException, match="before the first weight plan"):
        asyncio.run(publication.apply(0, "negotiate", body))
    asyncio.run(publication.apply(0, "plan", {"fence": "update", "weight_version": 2}))
    asyncio.run(publication.apply(0, "start", {"fence": "update"}))
    rpc.assert_called_once_with(
        "posttrain_plan_weight_shards",
        timeout=replica.engine.update_timeout,
        args=(publication.plan, ["gpu-0", "gpu-1"], ()),
    )
    updates = [
        dict(
            names=["embedding"],
            shapes=[[rows * 8]],
            dtype_names=["float32"],
            tensor_sizes=[rows * 32],
            ipc_handles_pickled="opaque",
        )
        for rows in (4, 4 if corrupt_last_rank else 3)
    ]
    rpc.reset_mock()
    rpc.return_value = [0, 1]
    replica.engine.update_timeout = 137.25
    body = {"fence": "update", "index": 0, "sharded": True, "update_info": updates}
    if corrupt_last_rank:
        with pytest.raises(ValueError, match="shape, dtype or byte count"):
            asyncio.run(publication.apply(0, "bucket", body))
        rpc.assert_not_called()
        assert replica.phase == publication.phase == "failed" and replica.applied == 0
    else:
        asyncio.run(publication.apply(0, "bucket", body))
        rpc.assert_called_once_with("posttrain_load_shard_bucket", timeout=137.25, args=(updates,))
        assert replica.applied == 1 and replica.phase == "loading"


def test_shard_planning_fences_concurrent_start_and_rpc_failure(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException

    replica = publication.replicas[0]
    publication.phase, publication.fence = "suspended", "update"
    publication.plan = _plan(SERVED)  # source manifest was already validated
    released = Event()
    monkeypatch.setattr(replica.engine, "start", Mock())

    async def exercise() -> None:
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def fail_rpc(*args: object, **kwargs: object) -> None:
            loop.call_soon_threadsafe(started.set)
            assert released.wait(5), "test did not release the planning RPC"
            raise TimeoutError("lost planning receipt")

        monkeypatch.setattr(replica.engine, "rpc", fail_rpc)
        with pytest.raises(HTTPException):
            await publication.apply(0, "plan", {"fence": "update", "weight_version": -1})
        assert not replica.busy and publication.phase == "suspended" and replica.phase == "idle"
        task = asyncio.create_task(
            publication.apply(
                0, "negotiate", {"fence": "update", "plan": _plan(SERVED), "gpu_uuids": ["gpu-0", "gpu-1"]}
            )
        )
        try:
            await asyncio.wait_for(started.wait(), 5)
            with pytest.raises(HTTPException, match="operation in flight"):
                await publication.apply(0, "start", {"fence": "update"})
        finally:
            released.set()
            with pytest.raises(TimeoutError, match="lost planning receipt"):
                await task
        assert not replica.busy and replica.phase == publication.phase == "failed"
        with pytest.raises(HTTPException):
            await publication.apply(0, "start", {"fence": "update"})

    asyncio.run(exercise())


@pytest.mark.parametrize("sharded", [False, True])
def test_live_publication_refuses_eplb_before_first_and_later_update(sharded: bool) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.weight_extension import PosttrainWeightExtension

    model = _ServedModel()
    worker = PosttrainWeightExtension()
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True))
    before = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}  # [*parameter_shape]
    for version in range(2):
        if version:
            # Reassignment changes physical expert slots; a cached plan/full loader cannot follow it.
            with torch.no_grad():
                model.experts.routed_experts.w13_weight.copy_(model.experts.routed_experts.w13_weight.flip(0))  # [E,H]
            before = {name: tensor.detach().clone() for name, tensor in model.named_parameters()}  # [*parameter_shape]
        if sharded:
            with pytest.raises(ValueError, match="does not support enable_eplb"):
                worker.posttrain_plan_weight_shards([], [])
        with pytest.raises(ValueError, match="does not support enable_eplb"):
            worker.posttrain_capture_loads(str(version))
        assert "_posttrain_load_weights" not in vars(model)
        assert all(torch.equal(tensor, before[name]) for name, tensor in model.named_parameters())


@pytest.mark.parametrize("corruption", ["missing", "extra", "wrong_shard"])
def test_source_manifest_requires_exact_index_membership(tmp_path: Path, corruption: str) -> None:
    root = _checkpoint(tmp_path / "model")
    index = root / "model.safetensors.index.json"
    data = json.loads(index.read_text())
    mapping = data["weight_map"]
    if corruption == "missing":
        del mapping["lm_head.weight"]
    elif corruption == "extra":
        mapping["absent"] = mapping["lm_head.weight"]
    else:
        mapping["lm_head.weight"] = mapping["mtp.fc.weight"]
    index.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="index"):
        validate_source_plan(str(root), _plan(SERVED))


@pytest.mark.parametrize("corruption", ["missing_rank", "dtype", "extra_source", "empty_extent"])
def test_invalid_tp_negotiation_cannot_become_a_full_reload(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    replica = publication.replicas[0]
    replica.engine.tensor_parallel_size = 8
    publication.phase, publication.fence = "suspended", "update"
    publication.plan = [[("embedding", (16, 8), "torch.float32")]]
    replies: list[dict] = [
        {"embedding": dict(shape=[16, 8], dtype="torch.float32", parts=[dict(ops=[], shape=[2, 8])])} for _ in range(8)
    ]
    if corruption == "missing_rank":
        replies.pop()
    elif corruption == "dtype":
        replies[-1]["embedding"]["dtype"] = "torch.float16"
    elif corruption == "extra_source":
        replies[-1]["absent"] = replies[-1]["embedding"]
    else:
        replies[-1]["embedding"]["parts"][0]["shape"][0] = 0
    monkeypatch.setattr(replica.engine, "rpc", Mock(return_value=replies))
    start = Mock()
    monkeypatch.setattr(replica.engine, "start", start)
    body = {"fence": "update", "plan": publication.plan, "gpu_uuids": [f"gpu-{rank}" for rank in range(8)]}
    with pytest.raises(ValueError, match="TP shard"):
        asyncio.run(publication.apply(0, "negotiate", body))
    start.assert_not_called()
    assert publication.phase == replica.phase == "failed"
    assert replica.shard_buckets is None and not publication.proxy.admission["open"]


@pytest.mark.parametrize("acks", [list(range(7)), [*range(7), 6]])
def test_incomplete_acks_do_not_release_a_tp8_staging_bucket(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch, acks: list[int]
) -> None:
    engine = publication.replicas[0].engine
    engine.tensor_parallel_size = 8
    monkeypatch.setattr(engine, "rpc", Mock(return_value=acks))
    with pytest.raises(RuntimeError, match="acknowledge"):
        engine.load_bucket([{} for _ in range(8)], sharded=True)


@pytest.mark.parametrize("failure", ["missing", "duplicate", "version", "mode"])
def test_one_tp8_replica_cannot_reopen_a_two_replica_gate(
    publication: WeightPublication, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from fastapi import HTTPException

    from cosmos_framework.posttrain.roles.rollout.serving.publication import Replica
    from cosmos_framework.posttrain.roles.rollout.serving.weights import EngineControl

    first = publication.replicas[0]
    first.engine.tensor_parallel_size = 8
    second = Replica(EngineControl("http://engine2", tensor_parallel_size=8))
    publication.replicas.append(second)
    resume = Mock()
    for replica in publication.replicas:
        monkeypatch.setattr(replica.engine, "resume", resume)
        monkeypatch.setattr(replica.engine, "start", Mock())
        monkeypatch.setattr(replica.engine, "load_bucket", Mock())
    publication.fence, publication.phase = "f", "suspended"
    publication.plan = [[("p", (4,), "torch.bfloat16")]]
    publication.source_buckets = [weight_names_digest(["p"])]
    reply = {
        "fence": "f",
        "buckets": [(publication.source_buckets[0], weight_names_digest(["p"]))],
        "live": weight_names_digest(["p"]),
        "missing": [],
    }
    for i, replica in enumerate(publication.replicas):
        replies = [dict(reply, rank=k) for k in range(8)]
        if i and failure == "missing":
            replies.pop()
        if i and failure == "duplicate":
            replies[-1] = replies[-2]
        monkeypatch.setattr(replica.engine, "rpc", Mock(return_value=replies))
        monkeypatch.setattr(replica.engine, "_native", Mock())
        monkeypatch.setattr(replica.engine, "reset_prefix_cache", Mock())
    body = {"fence": "f", "weight_version": 2, "plan": publication.plan}
    update = {"names": ["p"], "shapes": [[4]], "tensor_sizes": [8], "dtype_names": ["bfloat16"]}

    async def publish() -> None:
        for i in range(2):
            await publication.apply(i, "plan", body)
            await publication.apply(i, "start", body)
            bucket = dict(body, index=0, update_info=update, sharded=i == 1 and failure == "mode")
            if i and failure == "mode":
                with pytest.raises(ValueError, match="same TP shard mode"):
                    await publication.apply(i, "bucket", bucket)
                break
            await publication.apply(i, "bucket", bucket)
            if i and failure in ("missing", "duplicate"):
                with pytest.raises(RuntimeError, match="missing tensor-parallel"):
                    await publication.apply(i, "finish", body)
                break
            await publication.apply(i, "finish", body)
            if i and failure == "version":
                with pytest.raises(HTTPException, match="mismatched"):
                    await publication.apply(i, "ready", dict(body, weight_version=3))
                break
            await publication.apply(i, "ready", body)
        with pytest.raises(HTTPException):
            await publication.publish(body)

    asyncio.run(publish())
    resume.assert_not_called()
    assert first.phase == "ready" and publication.proxy.admission == {"open": False, "weight_version": 1}


