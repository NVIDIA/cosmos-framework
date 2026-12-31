# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native vLLM weight updates for one serving replica: packed CUDA-IPC staging and the engine's HTTP API.

Every rank of a replica stages full tensors or the negotiated TP slices on its own GPU in vLLM's packed layout (``unpack_tensor``:
tensors back to back, sized by ``tensor_sizes``); the engine's TP workers each open the handle that
names their GPU UUID, and vLLM's own loader fuses and slices. Rank 0 drives the HTTP calls.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import pickle
import time
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

import httpx

from cosmos_framework.posttrain.comm.weight_transfer import WEIGHT_SYNC_TIMING_ENV
from cosmos_framework.posttrain.roles.rollout.serving.config import ServingConfig
from cosmos_framework.posttrain.utils.log import logger

if TYPE_CHECKING:
    import torch

# Checkpoint tensors the served engine never loads: the speculative-decoding (MTP) head. Serving runs
# without --speculative-config, and vLLM's main model drops these names, so a stream omits them.
UNSERVED_CHECKPOINT_PREFIXES = ("mtp.",)


# The ``proxy`` settings a trainer's publication calls derive their timeouts from (``ProxyWeightClient``).
_PUBLICATION_TIMEOUTS = (
    "weight_update_mode",
    "publication_timeout",
    "request_timeout",
    "control_timeout",
    "update_timeout",
)


def packed_capacity(plan: list[list[tuple[str, tuple[int, ...], str]]]) -> int:
    """Use the producer's native IPC layout when this receiver allocates staging."""
    from cosmos_framework.posttrain.comm.vllm_weight_transfer import packed_capacity as native_capacity

    return native_capacity(plan)


@dataclass(frozen=True)
class PackedBucket:
    """One bucket's metadata in vLLM's ``IPCWeightTransferUpdateInfo`` packed form."""

    names: list[str]
    dtype_names: list[str]
    shapes: list[list[int]]
    tensor_sizes: list[int]

    def require_plan(self, entries: list[tuple[str, tuple[int, ...], str]]) -> None:
        """Check every wire tensor before vLLM fuses multiple checkpoint names into a single loaded name."""
        import torch

        # Native IPC orders tensors by element size for alignment. Bind the rows by name instead.
        actual = {
            name: (tuple(shape), dtype, size)
            for name, shape, dtype, size in zip(
                self.names, self.shapes, self.dtype_names, self.tensor_sizes, strict=True
            )
        }
        if len(actual) != len(self.names) or actual.keys() != {name for name, _, _ in entries}:
            raise ValueError("native IPC tensor names differ from the installed bucket plan or contain duplicates")
        for name, shape, dtype in entries:
            wire_dtype = dtype.removeprefix("torch.")
            size = math.prod(shape) * getattr(torch, wire_dtype).itemsize
            if actual[name] != (tuple(shape), wire_dtype, size):
                raise ValueError(
                    f"native IPC shape, dtype or byte count for {name!r} differs from the installed bucket plan"
                )


class PackedStaging:
    """One reusable CUDA buffer on this actor's GPU, exported once per stream.

    torch pairs each ``reduce_tensor`` export with one importer rebuild/release, and vLLM releases its
    import at ``finish_weight_update``; so a stream exports once (``export``) and every bucket of that
    stream reuses the handle. The buffer itself is kept across streams and freed by ``release``.
    """

    _unconfirmed_exports: ClassVar[list[torch.Tensor]] = []  # each [capacity_bytes], held until worker exit

    def __init__(self) -> None:
        self.buffer: torch.Tensor | None = None  # [capacity_bytes] uint8
        self.ipc_args: tuple | None = None

    def export(self, capacity: int) -> None:
        """Size the buffer for this stream's plan and export a fresh CUDA-IPC handle for it."""
        import torch
        from torch.multiprocessing.reductions import reduce_tensor

        from cosmos_framework.posttrain.utils.residency import classic_cuda_segments

        if capacity <= 0:
            raise ValueError("packed staging needs a positive capacity")
        if self.buffer is None or self.buffer.numel() < capacity:
            self.release()
            # An exported expandable segment cannot be freed on GB200 (see classic_cuda_segments).
            with classic_cuda_segments():
                self.buffer = torch.empty(capacity, dtype=torch.uint8, device="cuda")  # [capacity]
        self.ipc_args = reduce_tensor(self.buffer)[1]

    def pack(self, state: dict[str, torch.Tensor]) -> PackedBucket:
        """Copy one bucket into the buffer, in name order, and wait for the copies to land."""
        import torch

        if self.buffer is None or self.ipc_args is None:
            raise RuntimeError("packed staging was not exported for this stream")
        names, dtype_names, shapes, sizes = [], [], [], []
        offset = 0
        for name in sorted(state):
            tensor = state[name]
            flat = tensor.detach().contiguous().view(torch.uint8).reshape(-1)  # [nbytes]
            if offset + flat.numel() > self.buffer.numel():
                raise ValueError(f"bucket exceeds packed staging capacity at {name!r} ({self.buffer.numel()} bytes)")
            self.buffer[offset : offset + flat.numel()].copy_(flat)
            names.append(name)
            dtype_names.append(str(tensor.dtype).removeprefix("torch."))
            shapes.append(list(tensor.shape))
            sizes.append(flat.numel())
            offset += flat.numel()
        torch.cuda.current_stream().synchronize()
        return PackedBucket(names, dtype_names, shapes, sizes)

    def quarantine(self) -> None:
        """A failed supervisor stop cannot prove the importer has released this mapping."""
        if self.buffer is not None:
            self._unconfirmed_exports.append(self.buffer)
            self.buffer = None
        self.ipc_args = None

    def release(self) -> None:
        """Drop the buffer and its handle; a no-op when nothing is staged."""
        self.ipc_args = None
        if self.buffer is None:
            return
        import torch

        self.buffer = None
        torch.cuda.ipc_collect()
        # A colocated trainer is another process and cannot reuse this actor's cached allocation.
        torch.cuda.empty_cache()


def source_manifest(
    model_path: str,
    unserved: tuple[str, ...] = (),
    *,
    wire_names: Collection[str] = (),
    fp32_buffer_suffixes: tuple[str, ...] = (),
) -> dict[str, tuple[int, ...]]:
    """Checkpoint tensor shapes, including a declared tied LM-head alias when the trainer publishes it.

    ``unserved``: the served family's own unloaded prefixes (``ModelFamily.unserved_checkpoint_prefixes``).
    """
    from safetensors import safe_open

    skipped = UNSERVED_CHECKPOINT_PREFIXES + unserved

    root = Path(model_path)
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"] if index_path.is_file() else None
    shards = sorted(set(index.values())) if index is not None else ["model.safetensors"]
    shapes: dict[str, tuple[int, ...]] = {}
    seen: set[str] = set()
    for shard in shards:
        with safe_open(str(root / shard), "pt") as handle:
            for name in handle.keys():
                if index is not None and (name in seen or index.get(name) != shard):
                    raise ValueError(f"checkpoint index does not uniquely map {name!r} to {shard!r}")
                seen.add(name)
                if not name.startswith(skipped):
                    tensor = handle.get_slice(name)
                    if name.endswith(fp32_buffer_suffixes) and tensor.get_dtype() != "F32":
                        raise ValueError(f"checkpoint buffer {name!r} must be FP32")
                    shapes[name] = tuple(tensor.get_shape())
    if index is not None and seen != index.keys():
        raise ValueError(f"checkpoint index references missing tensors: {sorted(index.keys() - seen)[:5]}")
    # HF state_dict includes both names of the tied parameter. Its safetensors checkpoint
    # stores only the input embedding (e.g. Qwen2.5), and vLLM uses that for both layers.
    if "lm_head.weight" in wire_names and "lm_head.weight" not in shapes:
        config = root / "config.json"
        metadata = json.loads(config.read_text()) if config.is_file() else {}
        tied = metadata.get("text_config", {}).get("tie_word_embeddings", metadata.get("tie_word_embeddings"))
        if tied is True:
            for embedding in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                if embedding in shapes:
                    shapes["lm_head.weight"] = shapes[embedding]
                    break
    return shapes


def weight_names_digest(names: Iterable[str]) -> str:
    """Canonical digest of one bucket's names, independent of vLLM's packed order."""
    return hashlib.sha256(json.dumps(sorted(names), separators=(",", ":")).encode()).hexdigest()


def validate_source_plan(
    model_path: str, plan: list, unserved: tuple[str, ...] = (), *, fp32_buffer_suffixes: tuple[str, ...] = ()
) -> None:
    """Prove unfused names and shapes against the checkpoint before any engine can start a reload."""
    from cosmos_framework.posttrain.comm.weight_validation import check_weight_names

    planned = {name: tuple(shape) for bucket in plan for name, shape, _dtype in bucket}
    if not plan or not all(plan) or len(planned) != sum(len(bucket) for bucket in plan):
        raise ValueError("weight plan contains an empty bucket or duplicate checkpoint name")
    for bucket in plan:
        for name, shape, dtype in bucket:
            if any(type(size) is not int or size <= 0 for size in shape):
                raise ValueError(f"invalid source shape for {name!r}: {shape!r}")
            if name.endswith(fp32_buffer_suffixes) and dtype != "torch.float32":
                raise ValueError(f"weight stream buffer {name!r} must be FP32")
    shapes = source_manifest(model_path, unserved, wire_names=planned, fp32_buffer_suffixes=fp32_buffer_suffixes)
    check_weight_names(set(shapes), set(planned), context="weight stream does not cover the served checkpoint")
    mismatched = sorted(name for name, shape in shapes.items() if planned[name] != shape)
    if mismatched:
        raise ValueError(f"weight stream shapes differ from the served checkpoint: {mismatched[:5]}")


class ProxyWeightClient:
    """One replica leader's authenticated connection to the training proxy. Tensor storage stays on its GPU."""

    def __init__(self, url: str, token_file: str, replica: int, proxy: Mapping[str, Any]) -> None:
        from cosmos_framework.posttrain.roles.rollout.serving.auth import credential

        self.client = httpx.Client(
            base_url=url.rstrip("/") + "/admin/weights/", headers={"Authorization": "Bearer " + credential(token_file)}
        )
        self.replica = replica
        self.timeout, self.drain_timeout = self.request_timeouts(proxy)
        self.negotiate_timeout = self.negotiate_request_timeout(proxy)
        self._initial_publication = True
        self.fence: str | None = None
        self.plan: list | None = None

    @staticmethod
    def request_timeouts(proxy: Mapping[str, Any]) -> tuple[float, float]:
        """Transport limits for an engine transaction and a publication drain, from the service's ``proxy`` section.
        A ``retract`` publication fails at ``publication_timeout``, so worker 0 answers each call within one
        ``control_timeout`` of it."""
        setting = {key: proxy.get(key, getattr(ServingConfig, key)) for key in _PUBLICATION_TIMEOUTS}
        control = setting["control_timeout"]
        if setting["weight_update_mode"] == "retract":
            limit = setting["publication_timeout"] + control
            return limit, limit
        return 2 * setting["update_timeout"] + 4 * control, setting["request_timeout"] + 2 * control

    @staticmethod
    def negotiate_request_timeout(proxy: Mapping[str, Any]) -> float:
        """One-shot initial TP-shard planning runs before live sessions exist and uses ``update_timeout``."""
        setting = {key: proxy.get(key, getattr(ServingConfig, key)) for key in _PUBLICATION_TIMEOUTS}
        return max(
            ProxyWeightClient.request_timeouts(proxy)[0],
            setting["update_timeout"] + setting["control_timeout"],
        )

    @staticmethod
    def routed_fanout_setup_timeout(proxy: Mapping[str, Any]) -> float:
        """Ray-hop timeout for setup, negotiation, and finish fan-out calls on ``RoutedWeightPeerClient``.

        Exceeds ``negotiate_request_timeout(proxy)`` by one ``control_timeout`` so the trainer->rollout
        Ray hop never cuts off a valid rollout->proxy negotiation, initial ``set_bucket_plan``
        (``start(initialize=True)``), or ``finish`` before the proxy answers.
        """
        setting = {key: proxy.get(key, getattr(ServingConfig, key)) for key in _PUBLICATION_TIMEOUTS}
        return max(
            ProxyWeightClient.request_timeouts(proxy)[0],
            ProxyWeightClient.negotiate_request_timeout(proxy),
        ) + float(setting["control_timeout"])

    def close(self) -> None:
        self.client.close()

    def call(self, path: str, **body: Any) -> Any:
        uses_initial_budget = path.endswith("/negotiate") or (
            self._initial_publication and (path.endswith("/start") or path.endswith("/finish"))
        )
        timeout = (
            self.drain_timeout if path == "suspend" else self.negotiate_timeout if uses_initial_budget else self.timeout
        )
        response = self.client.post(path, json={"fence": self.fence, **body}, timeout=timeout)
        if response.is_error:
            raise RuntimeError(f"proxy weight {path} failed ({response.status_code}): {response.text[:2048]}")
        if path.endswith("/ready"):
            self._initial_publication = False
        return response.json()

    def command(self, action: str, **body: Any) -> Any:
        return self.call(f"replicas/{self.replica}/{action}", **body)

    def bind_plan(self, version: int | None, plan: list) -> None:
        # The plan is stable across trainer steps. Only the first or changed one crosses HTTP.
        self.command("plan", weight_version=version, **({"plan": plan} if plan != self.plan else {}))
        self.plan = plan

    def update(
        self,
        index: int,
        bucket: PackedBucket | list[PackedBucket],
        ipc_handles: dict[str, tuple],
        *,
        sharded: bool = False,
    ) -> None:
        # vLLM's native HTTP representation. The proxy forwards this descriptor without unpickling it.
        handles = base64.b64encode(pickle.dumps(ipc_handles)).decode("ascii")
        update = (
            [{**asdict(part), "ipc_handles_pickled": handles} for part in bucket]
            if isinstance(bucket, list)
            else {**asdict(bucket), "ipc_handles_pickled": handles}
        )
        self.command("bucket", index=index, update_info=update, **({"sharded": True} if sharded else {}))


class EngineControl:
    """HTTP control of one local vLLM server's dev routes (weights, pause, sleep, collective RPC)."""

    def __init__(
        self,
        url: str,
        tensor_parallel_size: int = 1,
        token: str | None = None,
        *,
        control_timeout: float = ServingConfig.control_timeout,
        update_timeout: float = ServingConfig.update_timeout,
        reloads_draft: bool = False,
        draft_unloaded: bool = False,
    ) -> None:
        self.url = url.rstrip("/")
        self.tensor_parallel_size: int = tensor_parallel_size
        self.control_timeout = control_timeout
        self.update_timeout = update_timeout
        self._client = httpx.Client(headers={"Authorization": f"Bearer {token}"} if token else {})
        self._native: Any = None
        # The engine runs a speculative draft with its own weights (``ServingConfig.speculative_draft``).
        self.reloads_draft = reloads_draft
        # Set by a level-2 sleep of such an engine, which discards the draft's weights with the target's; cleared
        # only by a successful draft reload, so a weight stream cannot start before the draft is restored.
        self._draft_reload_pending = False
        # The engine was built with ``load_format=dummy`` (``ServingConfig.speculative_draft_unloaded``): its draft
        # holds random weights until it is read from its checkpoint, by the first weights wake or, on an engine
        # that never slept, before the first weight stream.
        self._draft_unloaded = draft_unloaded and reloads_draft
        # Set by ``start``: whether every worker asked to re-bind routed-experts capture at ``finish``.
        self._rebind_routed_experts = False
        self._reload_start_s: float | None = None
        self._bucket_load_s: list[float] = []

    @property
    def weights(self) -> Any:
        if self._native is None:
            from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient

            # Keep the official vLLM request construction and use our authenticated connection pool.
            control = self

            class Client(HTTPVLLMWeightSyncClient):
                def _post(self, path: str, json: dict[str, Any] | None = None) -> None:
                    control._call("POST", "/" + path, body=json, timeout=self.timeout)

            self._native = Client(self.url, timeout=self.update_timeout)
        return self._native

    def close(self) -> None:
        self._client.close()

    def _call(
        self,
        method: str,
        path: str,
        *,
        params: dict | None = None,
        body: Any = None,
        timeout: float | None = None,
    ) -> Any:
        response = self._client.request(
            method, self.url + path, params=params, json=body, timeout=timeout or self.control_timeout
        )
        response.raise_for_status()
        return response.json() if response.content else None

    def rpc(self, method: str, timeout: float | None = None, *, args: tuple = ()) -> list[Any]:
        """Run a ``PosttrainWeightExtension`` method on every TP worker; one decoded JSON reply each."""
        timeout = timeout or self.control_timeout
        reply = self._call(
            "POST", "/collective_rpc", body={"method": method, "args": args, "timeout": timeout}, timeout=timeout
        )
        return [json.loads(item) if isinstance(item, str) else item for item in reply["results"]]

    def start(self, initialize: bool, fence: str, witness: dict | None) -> None:
        if self._draft_reload_pending:
            raise RuntimeError(f"engine {self.url} must wake its weights and reload its draft before a weight stream")
        if self._draft_unloaded:
            self._reload_draft()
        if initialize:
            self.weights.init_weight_transfer_engine({"packed": True})
        captures = self.rpc("posttrain_capture_loads", args=(fence, witness))
        if len(captures) != self.tensor_parallel_size or any(
            type(value) is not bool or value != captures[0] for value in captures
        ):
            raise RuntimeError(f"engine {self.url} has missing or inconsistent load-capture receipts")
        self._rebind_routed_experts = captures[0]
        # Measure only the native calls, excluding initialization, capture, inter-bucket gaps and verification.
        self._bucket_load_s = []
        started = time.perf_counter() if os.environ.get(WEIGHT_SYNC_TIMING_ENV) == "1" else None
        self.weights.start_weight_update()
        self._reload_start_s = time.perf_counter() - started if started is not None else None

    def load_bucket(self, update_info: dict | list[dict], *, sharded: bool = False) -> None:
        # vLLM's IPC update synchronizes each worker's device and awaits all TP workers before returning.
        # That acknowledgement permits buffer reuse. Keep the loader's metadata local until finish.
        started = time.perf_counter() if self._reload_start_s is not None else None
        if sharded:
            replies = self.rpc("posttrain_load_shard_bucket", timeout=self.update_timeout, args=(update_info,))
            if replies != list(range(self.tensor_parallel_size)) or any(type(r) is not int for r in replies):
                raise RuntimeError(f"engine {self.url} did not acknowledge the TP shard bucket on every worker")
        else:
            self.weights.update_weights(update_info)
        if started is not None:
            self._bucket_load_s.append(time.perf_counter() - started)

    def finish(self, version: int, fence: str, sources: list[str], witness: dict | None) -> None:
        from cosmos_framework.posttrain.roles.rollout.vllm_quantization import witness_holds

        started = time.perf_counter() if self._reload_start_s is not None else None
        self.weights.finish_weight_update(str(version))
        finish_s = time.perf_counter() - started if started is not None else None
        # Before any generation: a reload rebuilds online-quantized MoE kernels, which hold the routed-experts capture
        # hook. Unquantized engines keep theirs and skip this call, as on an engine without `rollout.quantization`.
        if self._rebind_routed_experts:
            self.rpc("posttrain_rebind_routed_experts")
        self.reset_prefix_cache()
        reports = self.rpc("posttrain_weight_receipt")
        if len(reports) != self.tensor_parallel_size or any(
            r["fence"] != fence or type(r.get("rank")) is not int or r["rank"] != rank for rank, r in enumerate(reports)
        ):
            raise RuntimeError(f"engine {self.url} has missing tensor-parallel weight receipts for this publication")
        first = reports[0]
        for rank, report in enumerate(reports):
            buckets = report["buckets"]
            if [source for source, _ in buckets] != sources:
                raise ValueError(f"worker {rank} weight bucket count, order or source names differ from the plan")
            if any(not isinstance(loaded, str) or len(loaded) != 64 for _, loaded in buckets):
                raise ValueError(f"worker {rank} returned no loaded-name proof for a weight bucket")
            if buckets != first["buckets"] or report["live"] != first["live"]:
                raise ValueError(f"worker {rank} reports different per-bucket loaded names or live parameters")
            if missing := report["missing"]:
                raise ValueError(f"weight stream missed {len(missing)} live parameters: {missing[:5]}")
            if witness is not None:
                if not witness_holds(report["witness"]):
                    raise ValueError(
                        f"live engine packed-QKV witness does not match {witness['wire_name']!r}: {report['witness']!r}"
                    )

        if finish_s is not None:
            record = {
                "version": version,
                "engine": self.url,
                "tp_size": self.tensor_parallel_size,
                "start_s": self._reload_start_s,
                "bucket_load_s": self._bucket_load_s,
                "load_s": sum(self._bucket_load_s),
                "finish_s": finish_s,
            }
            logger.info("benchmark weight_sync_reload %s", json.dumps(record, sort_keys=True, separators=(",", ":")))
            self._reload_start_s = None

    def pause(self, mode: str) -> None:
        """Stop scheduling. ``session_drain`` aborts every request; ``retract`` keeps each request, frees its KV and
        returns it to the waiting queue (vLLM preempts running requests when it clears the cache), so after
        ``/resume`` it recomputes its prefix under the new weights and continues."""
        params = {"mode": "keep", "clear_cache": "true"} if mode == "retract" else {"mode": "abort"}
        self._call("POST", "/pause", params=params)

    def weight_version(self) -> str | None:
        return self._call("GET", "/weight_info")["weight_version"]

    def resume(self, version: int) -> None:
        """Read back the version installed by native finish and verify all TP workers before serving."""
        answers = self.rpc("posttrain_alive")
        if len(answers) != self.tensor_parallel_size or not all(answers):
            raise RuntimeError(
                f"engine {self.url}: {len(answers)} of {self.tensor_parallel_size} engine workers answer"
            )
        reported = self.weight_version()
        if reported != str(version):
            raise RuntimeError(f"engine {self.url} reports weight version {reported!r}, expected {version}")
        self._call("POST", "/resume")
        # vLLM reports a paused scheduler as sleeping too, so only a resumed, fully awake engine passes.
        if self._call("GET", "/is_sleeping")["is_sleeping"]:
            raise RuntimeError(f"engine {self.url} is still paused or asleep after resume; wake its KV cache first")

    def sleep(self, level: int) -> None:
        """Release GPU residency, recovering a lost HTTP reply only from every worker's completion receipt."""
        deadline = time.monotonic() + self.control_timeout

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError(f"engine {self.url} did not confirm GPU release within {self.control_timeout:g}s")
            return seconds

        operation = uuid4().hex
        expected = [True] * self.tensor_parallel_size
        if self.rpc("posttrain_capture_sleep", timeout=remaining(), args=(operation,)) != expected:
            raise RuntimeError(f"engine {self.url} could not arm GPU release on every tensor-parallel worker")
        # Armed before /sleep: a level-2 request whose reply is lost may still have discarded the draft.
        self._draft_reload_pending = self._draft_reload_pending or (level == 2 and self.reloads_draft)
        try:
            # Reserve the other half of the same deadline to settle an ambiguous response; never repeat /sleep.
            self._call("POST", "/sleep", params={"level": str(level), "mode": "abort"}, timeout=remaining() / 2)
        except httpx.TransportError as error:
            if self.rpc("posttrain_sleep_complete", timeout=remaining(), args=(operation,)) != expected:
                raise RuntimeError(
                    f"engine {self.url} did not confirm GPU release on every tensor-parallel worker"
                ) from error
        remaining()

    def wake_up(self, tags: tuple[str, ...] | None) -> None:
        """Restore GPU residency; a weights wake after a level-2 sleep also reloads the speculative draft.

        The weight sync writes only the target's weights, so every tensor-parallel worker reloads a
        separate draft checkpoint from disk (``posttrain_reload_draft``) before the next weight stream,
        which then restores any target module the draft shares. Only an engine with a draft (``reloads_draft``)
        arms the reload.
        """
        self._call("POST", "/wake_up", params={"tags": list(tags)} if tags else None)
        if not (self._draft_reload_pending or self._draft_unloaded) or (tags and "weights" not in tags):
            return
        self._reload_draft()

    def _reload_draft(self) -> None:
        """Restore the speculative draft on every tensor-parallel worker (weights resident): from the worker's
        host copy, or from the draft's checkpoint where a worker has none yet (its first reload)."""
        # A weight load, so it shares the update timeout that bounds the publication's client calls.
        started = time.perf_counter()
        loaded = self.rpc("posttrain_reload_draft", timeout=self.update_timeout)
        if len(loaded) != self.tensor_parallel_size or len(set(loaded)) != 1:
            raise RuntimeError(
                f"engine {self.url} reloaded different speculative draft tensor counts per worker: {loaded}"
            )
        logger.info(
            "engine %s reloaded its speculative draft on %d workers (%d tensors each) in %.3f s",
            self.url,
            len(loaded),
            loaded[0],
            time.perf_counter() - started,
        )
        self._draft_reload_pending = False
        self._draft_unloaded = False

    def reset_prefix_cache(self) -> None:
        """Drop KV blocks computed under the previous weights; refused while requests still run."""
        if not self._call("POST", "/reset_prefix_cache", params={"reset_external": "true"})["success"]:
            raise RuntimeError(f"engine {self.url} refused to reset its prefix cache")
