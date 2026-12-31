# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""HTTP serving owned by rollout replicas: direct single-turn sampling and native weight updates."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from builtins import BaseExceptionGroup
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import httpx

from cosmos_framework.posttrain.checkpoint.io import atomic_write_json
from cosmos_framework.posttrain.comm.weight_transfer import WeightPayload, WeightWitnessSpec
from cosmos_framework.posttrain.control.termination import TerminationWatch
from cosmos_framework.posttrain.roles.rollout.base import WeightReceiverBase
from cosmos_framework.posttrain.roles.rollout.chunks import SampleChunk
from cosmos_framework.posttrain.roles.rollout.serving.client import SessionClient
from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig, ServiceHandle, ServingConfig
from cosmos_framework.posttrain.roles.rollout.serving.families import DEFAULT_FAMILY, SingleTurn, load_family
from cosmos_framework.posttrain.roles.rollout.serving.identity import SINGLE_TURN_ENGINE_KEY, STABLE_KEYS
from cosmos_framework.posttrain.roles.rollout.serving.placement import (
    _DISTRIBUTED_ENV,
    AgentWorkerEndpoint,
    _replica_rank,
    serving_nodes,
)
from cosmos_framework.posttrain.roles.rollout.serving.processes import (
    _secret,
    serving_node_id,
    serving_tmpdir,
    stop_process_group,
)
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject
from cosmos_framework.posttrain.roles.rollout.serving.weights import (
    EngineControl,
    PackedBucket,
    PackedStaging,
    ProxyWeightClient,
    packed_capacity,
)
from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.utils.dist import raise_if_any_rank_failed, run_rank_converged

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from cosmos_framework.posttrain.data.packer.base import DataPacker
    from cosmos_framework.posttrain.roles.rollout.serving.single_turn_producer import SingleTurnProducer
    from cosmos_framework.posttrain.roles.rollout.validation import ValidationRolloutContext
    from cosmos_framework.posttrain.workers.worker_group import WorkerGroup

# The checkout this module was imported from (``cosmos_framework/posttrain/roles/rollout/agent.py``).
SOURCE_ROOT = Path(__file__).resolve().parents[4]


class AgentRolloutRole(WeightReceiverBase):
    """The service is independent of this actor's serial RPC thread; no Harbor state.

    One actor per GPU. Each node's first rank owns its local serving process;
    only replica rank zero owns the HTTP endpoint, even for a multi-node engine.
    During weight publication, each rank exports its colocated trainer handle or stages a received
    bucket on its GPU. Rank zero sends these descriptors to the proxy. The proxy fences inference,
    installs weights on the native engines and opens admission after verifying the complete version.
    Local failures converge before replica collectives. An unfinished native reload requires relaunch.
    """

    _weight_group: ProcessGroup | None = None

    def __init__(
        self, config_path: str, *, rollout_packer: DataPacker | None = None, allow_retract: bool = False
    ) -> None:
        """``allow_retract``: the driver closes admission only around the weight sync (disaggregated async GRPO
        with ``max_weight_staleness != 0``), so ``proxy.weight_update_mode=retract`` may serve it."""
        from cosmos_framework.posttrain.config.build import REPLICA_INDEX_ENV

        self.allow_retract = allow_retract
        self.replica = int(os.environ.get(REPLICA_INDEX_ENV, "0"))
        self.config_path = config_path
        self.rollout_packer = rollout_packer
        self._producer: SingleTurnProducer | None = None
        self.connection: ServiceHandle | None = None
        self._launch_id: str | None = None
        self._engine_seed: int | None = None
        self._host: str | None = None
        self.config = json.loads(Path(config_path).read_text())
        self.runtime = RuntimeConfig(**self.config["runtime"])
        self.rank = _replica_rank(self.runtime.tensor_parallel_size)
        local_width = self.runtime.tensor_parallel_size // self.runtime.nodes_per_replica
        self._node_rank, local_rank = divmod(self.rank, local_width)
        self._node_owner = local_rank == 0
        self._record = f"role-{serving_node_id(self.replica, self._node_rank)}"
        self._rendezvous: socket.socket | None = None
        self._bindings: list[tuple[str, str]] = []
        self._bound_uuid: str | None = None
        self.output = Path(self.config["proxy"]["output_dir"])
        self.process: subprocess.Popen | None = None
        self._log = None
        self._closed = False
        self._service_stopped = False
        self.output.mkdir(parents=True, exist_ok=True)
        # The engine lives in the serving subprocess; buckets load through ``_engine_sink``, not a model.
        self.model = None
        self._weight_version = -1  # no committed training weights yet
        self._pending_weight_version: int | None = None
        self._prepared_weight_version: int | None = None
        self._stream_open = False
        self._stream_failed = False
        self._reload_finished: bool = False
        self.engine_invalidated = False
        # Training serving generates only once committed weights are resumed.
        self._suspended = self.runtime.weight_updates
        self._staging: PackedStaging | None = None
        self._weight_client: ProxyWeightClient | None = None
        self._bucket_index: int = 0
        self._stream_version: int | None = None
        self._bucket_version: int | None = None

    def describe_worker(self) -> AgentWorkerEndpoint:
        gpu_ids = tuple(value for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value)
        if len(gpu_ids) != 1:
            raise RuntimeError(f"rollout replica must own exactly one bound GPU, received {gpu_ids}")
        # A bound backend owns the routable address; hostname lookup may resolve to loopback.
        host = socket.getfqdn() if self._host is None else self._host
        port = self.runtime.engine_port + self.replica
        master_port = self._rendezvous.getsockname()[1] if self._rendezvous is not None else None
        uuid = self._gpu_uuid() if self.runtime.nodes_per_replica > 1 and self.runtime.weight_updates else None
        return AgentWorkerEndpoint(self.replica, self.rank, host, gpu_ids, f"http://{host}:{port}", master_port, uuid)

    def prepare_service(self, launch_id: str, hosts: dict[tuple[int, int], str] | None = None) -> None:
        """Bind every replica to one launch before the coordinator prepares shared files; ``hosts`` is the bound
        group's placement map (``hosts()``), None for a local/eager group."""
        import torch.distributed as dist

        if self.config["proxy"].get("weight_update_mode") == "retract" and not (
            self.allow_retract and self.runtime.sleep_level is None
        ):
            # Sync loops (agent GRPO/PPO with max_weight_staleness=0, sync single-turn GRPO, evaluation) close
            # admission for a whole training step or never publish; a retract pause would outlast LLM silence limits.
            raise ValueError(
                "serving.weight_update_mode=retract needs a driver that closes admission only around the weight "
                "sync: disaggregated async GRPO (max_weight_staleness != 0) without engine sleep"
            )
        self._host = socket.getfqdn() if hosts is None else hosts[(self.replica, self.rank)]
        # While rank zero waits for native HTTP, its peers must not spin an NCCL kernel on GPUs
        # shared with the vLLM workers. Other roles keep the actor's original process group.
        if (
            self.runtime.weight_updates
            and self._weight_group is None
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and dist.get_backend() != "gloo"
            and dist.is_gloo_available()
        ):
            proxy = self.config["proxy"]
            control_timeout = proxy.get("control_timeout", ServingConfig.control_timeout)
            timeout = (
                max(*ProxyWeightClient.request_timeouts(proxy), ProxyWeightClient.negotiate_request_timeout(proxy))
                + control_timeout
            )
            self._weight_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=timeout))
        if self.runtime.nodes_per_replica > 1 and self.rank == 0 and self._rendezvous is None:
            # Keep the vLLM store separate from the already running actor group. Hold the
            # port through endpoint exchange, releasing it immediately before head launch.
            self._rendezvous = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._rendezvous.bind((self._host, 0))
        self._launch_id = launch_id
        self.connection = None
        if self.replica == 0 and self.rank == 0:
            (self.output / "service-ready.json").unlink(missing_ok=True)
            for path in (
                self.config["proxy"].get("admin_token_file", str(self.output / "private" / "admin.token")),
                self._backend_token_file(),
            ):
                _secret(Path(path))

    def start(self, workers: list[AgentWorkerEndpoint], engine_seed: int | None = None) -> None:
        """Start one supervisor per assigned node with the replica's engine seed."""
        if self._closed:
            raise RuntimeError("a closed rollout cannot be restarted; construct a new Role")
        if self.process is not None:
            raise RuntimeError("serving startup is already in progress")
        if self._launch_id is None:
            raise RuntimeError("prepare_service must bind a launch before serving startup")
        self._engine_seed = engine_seed
        tp = self.runtime.tensor_parallel_size
        count = self.runtime.nodes_per_replica
        nodes = serving_nodes(workers, replicas=self.runtime.replicas, tp=tp, nodes_per_replica=count)
        own = self.describe_worker()
        if workers[self.replica * tp + self.rank] != own:
            raise ValueError("bound worker endpoint changed before serving startup")
        self._bound_uuid = own.gpu_uuid
        if not self._node_owner:
            return
        members = nodes[self.replica * count + self._node_rank]
        node_args = []
        if count > 1:
            head = workers[self.replica * tp]
            node_args = [
                "--node-rank",
                str(self._node_rank),
                "--master-port",
                str(head.master_port),
                "--node-ip",
                own.hostname,
            ]
            if self.rank == 0 and self.runtime.weight_updates:
                endpoints = workers[self.replica * tp : (self.replica + 1) * tp]
                self._bindings = [(member.hostname, member.gpu_uuid or "") for member in endpoints]
                if any(not uuid for _, uuid in self._bindings) or len({uuid for _, uuid in self._bindings}) != tp:
                    raise ValueError("multi-node weight updates require a unique physical GPU UUID per rollout rank")
        serving_tmpdir(self.replica, self._node_rank)  # refuse an unusable TMPDIR before any process starts
        self._log = (self.output / f"{self._record}.log").open("ab")
        environment = {key: value for key, value in os.environ.items() if key not in _DISTRIBUTED_ENV}
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(gpu for member in members for gpu in member.gpu_ids)
        if self._rendezvous is not None:
            self._rendezvous.close()
            self._rendezvous = None
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "cosmos_framework.posttrain.roles.rollout.serving.processes",
                "--config",
                self.config_path,
                "--hosts",
                json.dumps([workers[replica * tp].hostname for replica in range(self.runtime.replicas)]),
                "--rank",
                str(self.replica),
                "--launch-id",
                self._launch_id,
                *node_args,
                *(["--engine-seed", str(engine_seed)] if engine_seed is not None else []),
            ],
            env=environment,
            # ``python -m`` imports from its working directory first: the source this role runs from, not the
            # worker's (a Lepton deployment's Ray worker starts in the image's workdir, which holds another checkout).
            cwd=SOURCE_ROOT,
            stdin=subprocess.PIPE,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        atomic_write_json(
            str(self.output / f"{self._record}-process.json"),
            {
                **asdict(own),
                "gpu_ids": environment["CUDA_VISIBLE_DEVICES"].split(","),
                **({"gpu_uuids": [m.gpu_uuid for m in members]} if own.gpu_uuid else {}),
                "pid": self.process.pid,
            },
        )

    def _verify_worker_bindings(self) -> None:
        """Prove that each vLLM rank will import the buffer exported by its own local GPU."""
        from cosmos_framework.posttrain.roles.rollout.serving.auth import credential

        engine = EngineControl(
            f"http://127.0.0.1:{self.runtime.engine_port + self.replica}",
            self.runtime.tensor_parallel_size,
            token=credential(self._backend_token_file()),
        )
        try:
            actual = engine.rpc("posttrain_tp_binding")
        finally:
            engine.close()
        expected = [[rank, host, uuid] for rank, (host, uuid) in enumerate(self._bindings)]
        if actual != expected:
            raise RuntimeError(f"rollout replica {self.replica} TP rank/host/GPU mismatch: {actual!r} != {expected!r}")

    def is_ready(self) -> bool:
        if self._closed or self._launch_id is None or (self._node_owner and self.process is None):
            return False
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError(f"owned serving replica {self.replica} exited {self.process.returncode}")
        if self.connection is None:
            ready = self.output / "service-ready.json"
            if not ready.exists():
                return False
            record = json.loads(ready.read_text())
            if record.get("launch_id") != self._launch_id:
                return False
            if self._bindings:
                self._verify_worker_bindings()
            self.connection = ServiceHandle(**record["connection"])
        return True

    def serving_connection(self) -> ServiceHandle:
        if not self.is_ready():
            raise RuntimeError("serving is not ready")
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError(f"owned serving exited with {self.process.returncode}")
        return self.connection

    def validation_semantics_identity(self) -> dict[str, Any]:
        connection = self.serving_connection()
        proxy = self.config["proxy"]
        resource = SessionClient(
            connection.proxy_url, connection.admin_token_file, connection.internal_url
        ).backend_identity()
        identity: dict[str, Any] = {
            "backend": "agent-serving",
            "identity": resource,
            "sampling": proxy.get("sampling", {}),
            "max_tokens": proxy.get("max_tokens", 32768),
            "max_model_len": proxy.get("max_model_len", 65536),
        }
        if self.rollout_packer is None:
            return identity
        from cosmos_framework.posttrain.roles.rollout.validation import rollout_validation_semantics_identity

        # The proxy also reports operational timeouts, absolute installation paths and its runtime image
        # receipt. Validation compares the recipe's model name, loaded content and execution semantics.
        keys = (*STABLE_KEYS, SINGLE_TURN_ENGINE_KEY, "proxy_source_sha256")
        identity["identity"] = {k: resource[k] for k in keys if k not in {"model", "tokenizer"}}
        identity["seed"] = self._engine_seed
        identity["replicas"] = self.runtime.replicas
        return rollout_validation_semantics_identity(
            backend="agent-serving",
            model=self,
            packer=self.rollout_packer,
            sampling=dict(proxy.get("sampling", {})),
            backend_config=identity,
            model_identifier=connection.model,
        )

    def generate(
        self,
        prompts: list[ObsBundle],
        group: int = 1,
        *,
        chunks: list[SampleChunk] | None = None,
        validation: ValidationRolloutContext | None = None,
        **knobs: Any,
    ) -> list[Trajectory]:
        if validation is not None:
            if chunks is not None:
                raise ValueError("validation rollout does not accept chunks")
            self.require_validation_weight_version(validation)
            group = validation.n_generation
            knobs = {
                **knobs,
                "temperature": validation.temperature,
                "top_p": 1.0 if validation.top_p is None else validation.top_p,
                "top_k": -1 if validation.top_k is None else validation.top_k,
                "repetition_penalty": validation.repetition_penalty,
            }
            if validation.max_tokens is not None:
                knobs["max_tokens"] = validation.max_tokens
        draw = self._prepare_draw(prompts, group, knobs, chunks=chunks, validation=validation)
        return [] if draw is None else draw()

    def generate_chunks(self, group: int, chunks: list[SampleChunk], *prompts: ObsBundle) -> list[Trajectory]:
        """Collect this rank's assigned sibling ranges through independently routable sessions."""
        return self.generate(list(prompts), group, chunks=chunks)

    def start_single_turn(
        self, prompts: list[ObsBundle], *, group: int, version: int, chunks: list[SampleChunk] | None = None
    ) -> None:
        """Pin this replica's draw before returning control to the response-scoring loop."""
        from cosmos_framework.posttrain.roles.rollout.serving.single_turn_producer import SingleTurnProducer

        if type(version) is not int or version < 0 or self._weight_version != version:
            raise RuntimeError(f"single-turn draw pinned version {version}, but rollout holds {self._weight_version}")
        proxy = self.config["proxy"]
        if (
            not self.runtime.weight_updates
            or self.rollout_packer is None
            or load_family(proxy.get("model_family", DEFAULT_FAMILY)) is not SingleTurn
            or proxy.get("weight_update_mode", ServingConfig.weight_update_mode) != "session_drain"
        ):
            raise ValueError("response scoring requires synchronous single-turn training serving")
        draw = self._prepare_draw(prompts, group, {}, chunks=chunks)
        if draw is not None:
            if self._producer is None:
                self._producer = SingleTurnProducer(self.config_path, self.rollout_packer)
            self._producer.start_batch(draw)

    def poll_single_turn(self) -> tuple[bool, bool]:
        if self.rank != 0:
            return False, True
        if self._producer is None:
            raise RuntimeError("no active single-turn draw")
        return self._producer.poll_batch()

    def take_ready_single_turn(self) -> list[Trajectory]:
        return [] if self._producer is None else self._producer.take_ready()

    def collect_single_turn(self) -> list[Trajectory]:
        if self.rank != 0:
            return []
        if self._producer is None:
            raise RuntimeError("no active single-turn draw")
        return self._producer.collect_batch()

    def cancel_single_turn(self) -> None:
        if self._producer is not None:
            self._producer.cancel_batch()

    def _prepare_draw(
        self,
        prompts: list[ObsBundle],
        group: int,
        knobs: JsonObject,
        *,
        chunks: list[SampleChunk] | None = None,
        validation: ValidationRolloutContext | None = None,
    ) -> partial[list[Trajectory]] | None:
        from cosmos_framework.posttrain.roles.rollout.serving.single_turn import generate_single_turn

        if chunks is not None:
            if len(prompts) != len(chunks):
                raise ValueError(f"generate received {len(prompts)} prompt(s) for {len(chunks)} chunk(s)")
            knobs = {**knobs, "seed": knobs.get("seed", self._engine_seed or 0)}
        allowed = {
            "seed",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "stop",
        }
        if unknown := set(knobs) - allowed:
            raise ValueError(f"unsupported AgentRolloutRole.generate knobs: {sorted(unknown)}")
        self._require_serving_allowed()
        if self._producer is not None and self._producer.batch_active:
            raise RuntimeError("collect or cancel the active single-turn draw before generating again")
        if self.rank != 0:
            return None  # leader-only output, as VLLMRollout: rank 0 drives the replica's engine
        proxy = self.config["proxy"]
        family = load_family(proxy.get("model_family", DEFAULT_FAMILY))
        # Direct calls to a Harbor serving role historically select their own evaluation sampling
        # even when the role can receive weights. The single-turn recipe owns training sessions.
        pinned_version = (
            self._weight_version
            if self.runtime.weight_updates and (family is SingleTurn or validation is not None)
            else None
        )
        return partial(
            generate_single_turn,
            self.serving_connection(),
            prompts,
            group=group,
            output=self.output / "direct-trajectories",
            sampling={**proxy.get("sampling", {}), **knobs},
            weight_version=pinned_version,
            # Current training, refill and held-out draws finish at the driver's checkpoint
            # boundary. A non-durable validation may still be journaling the latest update.
            watch=None if family is SingleTurn else TerminationWatch(),
            max_concurrent=self.runtime.max_num_seqs or max(1, group * len(prompts)),
            max_model_len=proxy.get("max_model_len", 65536),
            rollout_packer=self.rollout_packer,
            require_media_uuids=self.runtime.tensor_parallel_size > 1,
            # SingleTurn dynamically balances Text and VL across all healthy engines via SharedEngineLoad
            # unless static replica pinning is explicitly requested in the service template.
            replica=(
                self.replica
                if self.runtime.replicas > 1
                and (family is not SingleTurn or proxy.get("static_replica_placement", False))
                else None
            ),
            sampler_top_k=proxy.get("sampler_top_k", 0),
            expected_logprobs_mode=family.training_logprobs_mode,
            chunks=chunks,
            validation=validation,
        )

    def _backend_token_file(self) -> str:
        return str(self.config["proxy"].get("backend_token_file", self.output / "private" / "backend.token"))

    def take_engine_metrics(self) -> dict[str, float]:
        """Read scheduler counters from the physical engine that ran the requests."""
        if self.rank != 0 or not self.runtime.engine_metrics:
            return {}
        from cosmos_framework.posttrain.roles.rollout.serving.auth import credential
        from cosmos_framework.posttrain.roles.rollout.serving.engine_metrics import METRICS_ROUTE

        token = credential(self._backend_token_file())
        response = httpx.post(
            f"http://127.0.0.1:{self.runtime.engine_port + self.replica}" + METRICS_ROUTE,
            headers={"Authorization": f"Bearer {token}"},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def discard_payload(self, trajectories: list[Trajectory]) -> None:
        """Terminal bulk consumer: actor input materialization releases the result's leases."""

    # --- native weight updates (runtime.weight_updates, bound through a WEIGHT edge) ----------------
    def _require_serving_allowed(self) -> None:
        if self.engine_invalidated:
            raise RuntimeError(
                f"rollout replica {self.replica} refuses generation: a weight stream did not finish, so the "
                "engine holds no committed version; relaunch the service"
            )
        if self._stream_open or self._suspended:
            raise RuntimeError(f"rollout replica {self.replica} refuses generation until committed weights resume")

    def _weights(self) -> ProxyWeightClient:
        """Rank 0 sends the replica's lifecycle commands and IPC descriptors to the publication owner."""
        if self.rank != 0:
            raise RuntimeError("only rank 0 controls the replica's engine")
        if self._weight_client is None:
            connection = self.serving_connection()
            self._weight_client = ProxyWeightClient(
                connection.internal_url,
                self._backend_token_file(),
                self.replica,
                self.config["proxy"],
            )
        return self._weight_client

    def _leader(self, action: Callable[[], Any], context: str) -> Any:
        """Run ``action`` on rank 0 and hand its result, or its failure, to every rank of the replica."""
        import torch.distributed as dist

        result, error, failure = None, None, None
        if self.rank == 0:
            try:
                result = action()
            except BaseException as caught:  # noqa: BLE001 -- the replica's other ranks must see it
                failure, error = caught, f"{type(caught).__name__}: {caught}"
        if dist.is_initialized() and dist.get_world_size() > 1:
            box = [(result, error)]
            dist.broadcast_object_list(box, src=0, group=self._weight_group)
            result, error = box[0]
        if error is not None:
            raise RuntimeError(f"{context} failed on rollout replica {self.replica}: {error}") from failure
        return result

    def initialize_weight_receiver(self) -> None:
        """Bind the receiver storage; the native transfer endpoint starts with the serving process."""
        from cosmos_framework.posttrain.comm.vllm_weight_transfer import NativeIpcMover

        if not self.runtime.weight_updates:
            raise ValueError("an AgentRolloutRole WEIGHT edge requires runtime.weight_updates=true")
        if self._staging is None and not isinstance(self._weight_backend.mover, NativeIpcMover):
            self._staging = PackedStaging()

    def _weight_errors(self, error: BaseException | str | None, context: str) -> None:
        raise_if_any_rank_failed(error, context, group=self._weight_group)

    def initialize_weight_broadcast(self) -> None:
        raise NotImplementedError(
            "agent rollout replicas each receive their own stream; replica broadcast is unsupported"
        )

    def close_admission(self) -> None:
        """Join the proxy's rollout-wide drain and pause barrier on every replica."""

        def suspend() -> None:
            if self._producer is not None and self._producer.batch_active:
                raise RuntimeError("collect or cancel the active single-turn draw before suspending generation")
            client = self._weights()
            client.fence = client.call("suspend")["fence"]

        self._suspended = True  # a refused suspend still leaves generation closed
        self._leader(suspend, "admission close")

    def sleep(self) -> None:
        """Release the engine's GPU memory (and this rank's staging) to a colocated trainer."""
        if self.runtime.sleep_level is None:
            raise RuntimeError("runtime.sleep_level is unset: the engine was started without sleep mode")
        if not self._suspended:
            raise RuntimeError("suspend generation before sleeping the engine")
        if self._stream_failed:
            raise RuntimeError("cannot hand off storage after a failed weight stream; close the rollout")
        if self._staging is not None:
            self._staging.release()
        try:
            if self.replica == 0:
                self._leader(lambda: self._weights().call("sleep", level=self.runtime.sleep_level), "engine sleep")
        except Exception:
            self.engine_invalidated = True
            raise

    def wake_up(self, tags: tuple[str, ...] | None = None) -> None:
        if self.runtime.sleep_level is None:
            raise RuntimeError("runtime.sleep_level is unset: the engine was started without sleep mode")
        if self.replica == 0:
            self._leader(lambda: self._weights().call("wake", tags=tags), "engine wake-up")

    def _gpu_uuid(self) -> str:
        import torch

        return str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)

    def negotiate_weight_shards(self, plan: Any, full_sources: tuple[str, ...] = ()) -> Any:
        """One-shot planning for a fixed engine lifetime. A changed multi-node binding is fatal."""
        import torch.distributed as dist

        from cosmos_framework.posttrain.comm.weight_shards import WeightShardPlan

        if not (
            self._weight_backend.tp_shards
            and self.runtime.tensor_parallel_size > 1
            and getattr(self._weight_backend.mover, "supports_weight_shards", False)
        ):
            return None

        def local_uuid() -> str:
            if self.engine_invalidated or self._stream_open or not self._suspended or not self.is_ready():
                raise RuntimeError("TP shard negotiation needs a ready, suspended engine before reload")
            uuid = self._gpu_uuid()
            if self._bound_uuid is not None and uuid != self._bound_uuid:
                raise RuntimeError(f"rollout worker GPU changed since bind: {self._bound_uuid} -> {uuid}")
            return uuid

        uuid = run_rank_converged(local_uuid, "TP shard GPU binding", raise_errors=self._weight_errors)
        gpu_uuids: list[Any] = [uuid]
        if dist.is_initialized() and dist.get_world_size() > 1:
            gpu_uuids = [None] * dist.get_world_size()
            dist.all_gather_object(gpu_uuids, uuid, group=self._weight_group)
        plans: list[dict] | None = None

        def negotiate() -> bool:
            nonlocal plans
            plans = self._weights().command("negotiate", plan=plan, gpu_uuids=gpu_uuids, full_sources=full_sources)
            if plans is not None and len(plans) != self.runtime.tensor_parallel_size:
                raise ValueError("incomplete TP shard plans from proxy")
            return plans is not None

        # Multi-expert plans are large. Broadcast the decision (and any failure) first,
        # then send each worker only the one plan it will return to the producer.
        if not self._leader(negotiate, "TP shard negotiation"):
            return None
        if not dist.is_initialized() or dist.get_world_size() == 1:
            assert plans is not None
            return WeightShardPlan(plans[self.rank])
        local: list[Any] = [None]
        dist.scatter_object_list(local, plans, src=0, group=self._weight_group)
        return WeightShardPlan(local[0])

    def set_bucket_plan(self, plan: Any, version: int | None = None) -> None:
        """Check the stream against the served checkpoint, then open the engine's update session.

        Completeness is decided here, before the engine starts its layerwise reload: vLLM reports a fused
        parameter (q/k/v -> qkv_proj) as loaded even when one part never arrived, and the reload then
        leaves that layer corrupted, so the engine's own record cannot prove a complete stream.
        """

        def prepare() -> None:
            if self.engine_invalidated:
                raise RuntimeError("a weight stream did not finish on this engine; relaunch the service")
            if self._stream_open or not self._suspended or not self.is_ready():
                raise RuntimeError("a weight stream needs a ready, suspended engine with no stream open")
            WeightReceiverBase.set_bucket_plan(self, plan)
            if self._staging is not None:
                self._staging.export(packed_capacity(self._weight_backend.plan()))

        run_rank_converged(prepare, "agent weight stream preparation", raise_errors=self._weight_errors)
        self._leader(lambda: self._weights().bind_plan(version, plan), "weight plan")
        self._stream_version = version
        self._weight_witness_spec = None
        # The direct mover opens its own transaction after every producer allocated its IPC buffer.
        if self._staging is not None:
            self.native_start_weight_update()

    def native_init_weight_transfer(self, init_info: dict[str, Any]) -> None:
        """The proxy initializes the native packed receiver on its first start."""
        if init_info != {"packed": True}:
            raise ValueError("serving requires native packed IPC")

    def native_start_weight_update(self) -> None:
        """Open the native reload after the plan was validated and before the first bucket."""

        def require_suspended() -> None:
            if self._closed or self._stream_open or self.engine_invalidated or not self._suspended:
                raise RuntimeError("a native weight update needs a suspended, usable engine with no stream open")

        run_rank_converged(require_suspended, "native weight update preflight", raise_errors=self._weight_errors)
        self._stream_open = True
        self._reload_finished = False
        self.engine_invalidated = True  # cleared only by a finished stream

        spec = self._weight_witness_spec
        self._leader(
            lambda: self._weights().command("start", witness=asdict(spec) if spec else None),
            "native weight update start",
        )

    def check_plan_coverage(self) -> None:
        """The served checkpoint was matched 1:1 in ``set_bucket_plan``, before the engine started."""

    def set_weight_witness_spec(self, spec: WeightWitnessSpec) -> None:
        """Install the native mapper's witness on each worker before bucket zero."""
        super().set_weight_witness_spec(spec)
        if self._stream_open:
            self._leader(
                lambda: self._weights().command("witness", spec=asdict(spec)),
                "weight witness setup",
            )

    def require_weight_witness_verified(self, spec: WeightWitnessSpec) -> None:
        """Finish native reload and verify every TP worker's final packed Q against its source."""
        if getattr(self, "_weight_witness_spec", None) != spec:
            raise ValueError("agent weight witness changed during publication")
        self._finish_weight_update()

    def _guard_fetch(self, fetch: Callable[[], Any]) -> Any:
        """The sink's staging is a replica collective; a rank whose fetch failed must not leave its peers in it."""
        return run_rank_converged(fetch, "agent weight bucket fetch", raise_errors=self._weight_errors)

    def apply_bucket(self, payload: WeightPayload, i: int) -> None:
        self._bucket_index, self._bucket_version = i, payload.version
        self._bucket_sharded = payload.sharded
        try:
            super().apply_bucket(payload, i)
        except BaseException:
            self._stream_failed = self.engine_invalidated = True
            raise

    def _guard_bucket_fetch(self, i: int, fetch: Callable[[], Any]) -> Any:
        from cosmos_framework.posttrain.comm.vllm_weight_transfer import NativeIpcMover

        def fetch_checked() -> Any:
            if self._stream_failed:
                raise RuntimeError("refusing a queued bucket after a failed weight stream")
            if self._stream_version != self._bucket_version:
                raise ValueError(
                    f"weight bucket version {self._bucket_version} differs from plan {self._stream_version}"
                )
            state = fetch()
            if isinstance(self._weight_backend.mover, NativeIpcMover):
                bucket = PackedBucket(state["names"], state["dtype_names"], state["shapes"], state["tensor_sizes"])
                plan = self._weight_backend.plan()
                # The proxy validates every sharded descriptor before any engine worker loads it.
                if not self._bucket_sharded:
                    bucket.require_plan(plan[i])
            return state

        return self._guard_fetch(fetch_checked)

    def _engine_sink(self, state: dict) -> None:
        import torch.distributed as dist

        def local_bucket() -> tuple[PackedBucket, dict[str, tuple]]:
            uuid = self._gpu_uuid()
            if self._bound_uuid is not None and self._bound_uuid != uuid:
                raise RuntimeError(f"rollout worker GPU changed since bind: {self._bound_uuid} -> {uuid}")
            if self._staging is not None:
                bucket = self._staging.pack(state)
                return bucket, {uuid: self._staging.ipc_args}
            # NativeIpcMover.fetch returns the producer's descriptor without opening its CUDA mapping.
            handles = state["ipc_handles"]
            if set(handles) != {uuid}:
                raise ValueError(f"native IPC expected the colocated producer on GPU {uuid}, got {sorted(handles)}")
            return PackedBucket(state["names"], state["dtype_names"], state["shapes"], state["tensor_sizes"]), handles

        bucket, handles = run_rank_converged(
            local_bucket, "agent weight bucket staging", raise_errors=self._weight_errors
        )
        descriptor: PackedBucket | list[PackedBucket] = bucket
        if dist.is_initialized() and dist.get_world_size() > 1:
            gathered: list[Any] = [None] * dist.get_world_size()
            dist.all_gather_object(
                gathered, (bucket, handles, getattr(self, "_bucket_sharded", False)), group=self._weight_group
            )
            if any(sharded != getattr(self, "_bucket_sharded", False) for _, _, sharded in gathered):
                raise RuntimeError(f"rollout replica {self.replica} ranks disagree on TP shard delivery")
            if not getattr(self, "_bucket_sharded", False) and any(metadata != bucket for metadata, _, _ in gathered):
                raise RuntimeError(f"rollout replica {self.replica} ranks staged different buckets")
            handles = {uuid: args for _, rank_handles, _ in gathered for uuid, args in rank_handles.items()}
            if len(handles) != self.runtime.tensor_parallel_size:
                raise ValueError(f"rollout replica {self.replica} has duplicate GPU UUIDs in its IPC handles")
            if getattr(self, "_bucket_sharded", False):
                descriptor = [metadata for metadata, _, _ in gathered]

        try:
            self._leader(
                lambda: self._weights().update(
                    self._bucket_index,
                    descriptor,
                    handles,
                    **({"sharded": True} if getattr(self, "_bucket_sharded", False) else {}),
                ),
                "native weight update",
            )
        except BaseException as load_error:
            # A lost ACK can leave vLLM reading the single staging buffer shared by queued NIXL buckets.
            # All TP lanes received the failure. Keep their allocations until every node
            # owner confirms its importer is stopped; rank zero cannot stop a remote worker.
            if self._staging is not None:
                try:
                    run_rank_converged(
                        self._stop_service, "failed staged weight update shutdown", raise_errors=self._weight_errors
                    )
                except BaseException as stop_error:
                    self._staging.quarantine()
                    raise BaseExceptionGroup(
                        "unconfirmed staged weight update and engine shutdown", [load_error, stop_error]
                    ) from None
                self._staging.release()
            raise

    def _coverage_check(self, be: Any, i: int) -> None:
        if i == be.bucket_count() - 1:
            # The proxy verifies every live engine parameter and the optional mapped-value witness on finish.
            self._finish_weight_update()

    def native_finish_weight_update(self) -> None:
        """Finish and prove the direct publication before the producer releases its exported storage."""
        self._finish_weight_update()
        if self._weight_witness_spec is not None:
            self.require_weight_witness_verified(self._weight_witness_spec)

    def native_abort_weight_update(self) -> None:
        """Stop the engine and release its IPC mappings before the producer can release its buffer."""
        self.engine_invalidated = True
        self._pending_weight_version = None
        self._prepared_weight_version = None
        # close destroys the private control group; its final shutdown acknowledgement uses the actor group.
        run_rank_converged(self.close, "native weight update abort")

    def _finish_weight_update(self) -> None:
        """Native reload finishes once, before witness verification and readiness."""
        if self._stream_failed:
            raise RuntimeError("cannot finish a failed weight stream")
        if self._reload_finished:
            return

        self._leader(lambda: self._weights().command("finish"), "native weight update finish")
        self._reload_finished = True

    def mark_weight_version_ready(self, version: int) -> None:
        """Finish the engine's reload, drop KV computed under the old weights, then record readiness."""
        import torch

        if self._closed:
            raise RuntimeError("cannot mark weights ready on a closed serving replica")
        self._finish_weight_update()
        if self._staging is not None:
            torch.cuda.ipc_collect()  # vLLM released this stream's import at finish
        self.engine_invalidated = False
        super().mark_weight_version_ready(version)

    def commit_weight_version(self, version: int) -> None:
        run_rank_converged(
            lambda: super(AgentRolloutRole, self).commit_weight_version(version),
            "local weight commit",
            raise_errors=self._weight_errors,
        )
        self._leader(lambda: self._weights().command("ready", weight_version=version), "replica weight-version receipt")
        self._stream_open = False

    def resume_engines(self) -> int:
        """Return the local receipt for the controller's cross-lane version check."""
        if self.engine_invalidated or self._stream_open or self._weight_version < 0:
            raise RuntimeError(f"rollout replica {self.replica} has no committed weights to resume")
        return self._weight_version

    def open_admission(self) -> None:
        """The proxy opens inference once it verifies every native engine and router membership."""
        if self.replica == 0:
            self._leader(
                lambda: self._weights().call("publish", weight_version=self._weight_version), "weight publication"
            )
        self._suspended = False

    def _stop_service(self) -> None:
        if self._rendezvous is not None:
            self._rendezvous.close()
            self._rendezvous = None
        if self.process is not None and not self._service_stopped:
            stop_process_group(self.process, eof_grace=30, term_grace=15)
            self._service_stopped = True
            atomic_write_json(str(self.output / f"{self._record}-exit.json"), {"returncode": self.process.returncode})

    def close(self) -> None:
        """Stop this replica's service, then release this rank's weight resources; repeated calls are no-ops.

        The engine imports this rank's staging over CUDA IPC, so staging is released after the serving
        process; torch keeps an imported block alive until its importer let go. A failed stop still
        releases them, and a later call retries the stop.
        """
        if self._closed:
            return
        errors: list[BaseException] = []
        try:
            self._close_resources()
        except BaseException as error:
            errors.append(error)
        if self._weight_group is not None:
            import torch.distributed as dist

            try:
                if dist.is_initialized():
                    dist.destroy_process_group(self._weight_group)
                self._weight_group = None
            except BaseException as error:
                errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("rollout resource and control group shutdown failed", errors)
        self._closed = True

    def _close_resources(self) -> None:
        # Unwind in LIFO order so the serving subprocess stops before CUDA-IPC staging is released.
        with ExitStack() as stack:
            if self._log is not None:
                log, self._log = self._log, None
                stack.callback(log.close)
            if self._weight_client is not None:
                client, self._weight_client = self._weight_client, None
                stack.callback(client.close)
            backend = getattr(self, "_weight_backend", None)
            if backend is not None:
                self._weight_backend = None
                stack.callback(backend.close)
            if self._staging is not None:
                staging, self._staging = self._staging, None
                # close can run during partial setup, so it cannot rely on every rank
                # entering a collective. Without finish, an importer may still hold a view.
                if self.runtime.nodes_per_replica > 1 and self._stream_open and not self._reload_finished:
                    staging.quarantine()
                stack.callback(staging.release)
            stack.callback(self._stop_service)
            self.cancel_single_turn()


def start_serving(
    rollout: WorkerGroup,
    runtime: RuntimeConfig,
    model: str,
    sentinel: str | None = None,
    engine_seed: int | None = None,
    *,
    evaluation_revision: str | None = None,
) -> tuple[ServiceHandle, JsonObject]:
    """Start a bound ``AgentRolloutRole`` group and return its connection and verified backend identity.

    A training run passes its seed as ``engine_seed``. Harbor offsets it by replica and single-turn GRPO
    uses the same engine seed on each replica as its offline recipe.
    Waiting stops at a termination signal or sentinel and at ``runtime.startup_timeout``. The caller
    owns the Role and closes it in ``finally`` on every outcome, including a raised wait.
    """
    from cosmos_framework.posttrain.roles.rollout.serving.lifecycle import start_rollout

    hosts = rollout.hosts()
    # Local/eager groups have no placement map; bound groups supply every cell's address.
    rollout.prepare_service(uuid4().hex, hosts if hosts else None).all()

    def verify(
        connection: ServiceHandle, deadline: float, stop_reason: Callable[[], str | None]
    ) -> tuple[ServiceHandle, JsonObject]:
        client = SessionClient(connection.proxy_url, connection.admin_token_file, connection.internal_url)
        # Training starts with admission closed until the first weight publication.
        if evaluation_revision is None or runtime.weight_updates:
            identity = client.backend_identity()
        else:
            identity = client.wait_for_admission(model, evaluation_revision, deadline, stop_reason)
        if connection.model != model or identity["proxy_configuration"]["model"] != model:
            raise ValueError("serving published a different model identity")
        return connection, identity

    return start_rollout(rollout, runtime.startup_timeout, sentinel, start_args=(engine_seed,), on_ready=verify)
