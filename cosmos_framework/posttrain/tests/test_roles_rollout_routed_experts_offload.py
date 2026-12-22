# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Unit tests and optional live GPU bitwise verification for RoutedExpertsOffloadingConnector."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest


def _make_connector(
    *,
    num_gpu_blocks: int = 32,
    num_cpu_chunks: int = 16,
    gpu_block_size: int = 16,
    blocks_per_chunk: int = 4,
    num_layers: int = 4,
    top_k: int = 2,
    group_indices: tuple[int, ...] = (0,),
    attn_gid: int = 0,
) -> tuple[Any, Any]:
    pytest.importorskip("vllm")
    from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

    from cosmos_framework.posttrain.roles.rollout.serving.routed_experts_offloading_connector import (
        RoutedExpertsOffloadingConnector,
    )

    conn = object.__new__(RoutedExpertsOffloadingConnector)
    conn._routed_experts_mgr = None
    conn._attn_gid = None
    conn._attn_group_pos = None
    conn._gpu_routed_blocks = None
    conn._blocks_per_chunk = 1
    conn._key_sidecar = {}
    conn._pending_routed_steps = deque()

    mgr = CPUOffloadingManager(num_chunks=num_cpu_chunks, cache_policy="lru")
    gcfgs = tuple(SimpleNamespace(group_idx=g) for g in group_indices)
    conn.connector_scheduler = SimpleNamespace(
        manager=mgr,
        reset_cache=mgr.reset_cache,
        config=SimpleNamespace(
            kv_group_configs=gcfgs,
            blocks_per_chunk=blocks_per_chunk,
        ),
    )

    re_mgr = SimpleNamespace(
        attn_gid=attn_gid,
        block_size=gpu_block_size,
        routed_experts_by_slot=np.zeros(
            (num_gpu_blocks * gpu_block_size, num_layers, top_k),
            dtype=np.uint8,
        ),
    )
    conn.bind_routed_experts_manager(re_mgr)
    return conn, re_mgr


@pytest.mark.L0
@pytest.mark.CPU
def test_store_evict_reload_flush_and_reset() -> None:
    pytest.importorskip("vllm")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec, make_offload_key

    from cosmos_framework.posttrain.roles.rollout.serving.routed_experts_offloading_connector import (
        RoutedExpertsOffloadingConnector,
    )

    rng = np.random.default_rng(42)
    conn, re_mgr = _make_connector(num_cpu_chunks=2)
    mgr = conn.connector_scheduler.manager

    k_a = make_offload_key(b"hash_a___________", 0)
    k_b = make_offload_key(b"hash_b___________", 0)
    k_flush = make_offload_key(b"hash_flush_______", 0)
    out = mgr.prepare_store([k_a, k_b], req_context=None)
    assert out is not None and out.keys_to_store == [k_a, k_b]
    src_gpu_bids = [2, 3, 4, 5, 6, 7, 8, 9]
    store_meta = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            10: TransferJob(
                req_id="r1",
                src_spec=GPULoadStoreSpec(src_gpu_bids, group_sizes=[8], block_indices=[0]),
                dst_spec=out.store_spec,
            )
        },
        jobs_to_flush=set(),
    )
    with patch.object(
        RoutedExpertsOffloadingConnector.__bases__[0],
        "build_connector_meta",
        return_value=store_meta,
    ):
        conn.build_connector_meta(None)  # type: ignore[arg-type]

    expected = rng.integers(0, 128, size=(8, 16, 4, 2), dtype=np.uint8)
    gpu_view = re_mgr.routed_experts_by_slot.reshape(-1, 16, 4, 2)
    gpu_view[src_gpu_bids] = expected
    conn.on_routed_experts_stored()
    mgr.complete_store([k_a, k_b], req_context=None)
    gpu_view[src_gpu_bids] = 255

    new_gpu_bids = [20, 21, 22, 23, 24, 25, 26, 27]
    load_meta = OffloadingConnectorMetadata(
        load_jobs={
            11: TransferJob(
                req_id="r2",
                src_spec=mgr.prepare_load([k_a, k_b], req_context=None),
                dst_spec=GPULoadStoreSpec(new_gpu_bids, group_sizes=[8], block_indices=[0]),
            )
        },
        store_jobs={},
        jobs_to_flush=set(),
    )
    with patch.object(
        RoutedExpertsOffloadingConnector.__bases__[0],
        "build_connector_meta",
        return_value=load_meta,
    ):
        conn.build_connector_meta(None)  # type: ignore[arg-type]

    conn.on_routed_experts_stored()
    # Both CPU chunks are pinned. This store can only be admitted on a later step.
    assert mgr.prepare_store([k_flush], req_context=None) is None
    assert set(conn._key_sidecar) == {k_a, k_b}
    mgr.complete_load([k_a, k_b], req_context=None)
    np.testing.assert_array_equal(gpu_view[new_gpu_bids], expected)

    # Reuse the outgoing request's blocks for an incoming load before this step's store_batch.
    # Loading k_a pins its KV, so the manager must evict k_b even though it was loaded last.
    flush_bids = [12, 13, 14, 15]
    expected_flush = rng.integers(0, 128, size=(4, 16, 4, 2), dtype=np.uint8)
    gpu_view[flush_bids] = expected_flush
    incoming = mgr.prepare_load([k_a], req_context=None)
    admission = mgr.prepare_store([k_flush], req_context=None)
    assert admission is not None and admission.evicted_keys == [k_b]
    assert k_b not in conn._key_sidecar
    flush_meta = OffloadingConnectorMetadata(
        load_jobs={
            13: TransferJob(
                req_id="r_incoming",
                src_spec=incoming,
                dst_spec=GPULoadStoreSpec(flush_bids, group_sizes=[4], block_indices=[0]),
            )
        },
        store_jobs={
            12: TransferJob(
                req_id="r_finished",
                src_spec=GPULoadStoreSpec(flush_bids, group_sizes=[4], block_indices=[0]),
                dst_spec=admission.store_spec,
            )
        },
        jobs_to_flush={12},
    )
    with patch.object(
        RoutedExpertsOffloadingConnector.__bases__[0],
        "build_connector_meta",
        return_value=flush_meta,
    ):
        conn.build_connector_meta(None)  # type: ignore[arg-type]
    np.testing.assert_array_equal(conn._key_sidecar[k_flush], expected_flush)
    conn.on_routed_experts_stored()
    np.testing.assert_array_equal(gpu_view[flush_bids], expected[:4])
    gpu_view[flush_bids] = 254
    np.testing.assert_array_equal(conn._key_sidecar[k_flush], expected_flush)
    assert set(conn._key_sidecar) == {k_a, k_flush}
    mgr.complete_load([k_a], req_context=None)
    mgr.complete_store([k_flush], req_context=None)

    # Recomputing a key does not replace the routing of KV that the manager skipped.
    skipped = mgr.prepare_store([k_flush], req_context=None)
    assert skipped is not None and not skipped.keys_to_store
    np.testing.assert_array_equal(conn._key_sidecar[k_flush], expected_flush)

    assert conn.reset_cache() is True
    assert len(conn._key_sidecar) == 0
    assert len(conn._pending_routed_steps) == 0


@pytest.mark.L0
@pytest.mark.CPU
def test_hybrid_multigroup_and_partial_store_subset() -> None:
    pytest.importorskip("vllm")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec, LookupResult, make_offload_key

    from cosmos_framework.posttrain.roles.rollout.serving.routed_experts_offloading_connector import (
        RoutedExpertsOffloadingConnector,
    )

    rng = np.random.default_rng(7)
    conn, re_mgr = _make_connector(group_indices=(0, 1), attn_gid=1)
    mgr = conn.connector_scheduler.manager

    mamba_k0 = make_offload_key(b"mamba_0__________", 0)
    attn_k0 = make_offload_key(b"attn_0___________", 1)
    attn_k1 = make_offload_key(b"attn_1___________", 1)

    # Pre-populate attn_k0 in CPU manager so prepare_store returns ONLY [mamba_k0, attn_k1]
    pre_out = mgr.prepare_store([attn_k0], req_context=None)
    assert pre_out is not None and pre_out.keys_to_store == [attn_k0]
    assert mgr.lookup(attn_k0, req_context=None) == LookupResult.HIT_PENDING
    mgr.complete_store([attn_k0], req_context=None)
    assert mgr.lookup(attn_k0, req_context=None) == LookupResult.MISS

    out = mgr.prepare_store([mamba_k0, attn_k0, attn_k1], req_context=None)
    assert out is not None
    assert list(out.keys_to_store) == [mamba_k0, attn_k1]
    assert out.store_spec._routed_keys == [mamba_k0, attn_k1]

    # Store only attn_k1 (4 blocks = 1 chunk) alongside mamba_k0 (4 blocks = 1 chunk)
    g1_src_bids = [8, 9, 10, 11]
    store_meta = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            1: TransferJob(
                req_id="r1",
                src_spec=GPULoadStoreSpec([1, 2, 3, 4] + g1_src_bids, group_sizes=[4, 4], block_indices=[0, 4]),
                dst_spec=out.store_spec,
            )
        },
        jobs_to_flush=set(),
    )
    with patch.object(
        RoutedExpertsOffloadingConnector.__bases__[0],
        "build_connector_meta",
        return_value=store_meta,
    ):
        conn.build_connector_meta(None)  # type: ignore[arg-type]

    expected_k1 = rng.integers(0, 128, size=(4, 16, 4, 2), dtype=np.uint8)
    gpu_view = re_mgr.routed_experts_by_slot.reshape(-1, 16, 4, 2)
    gpu_view[g1_src_bids] = expected_k1
    conn.on_routed_experts_stored()
    mgr.complete_store([mamba_k0, attn_k1], req_context=None)
    assert mgr.lookup(mamba_k0, req_context=None) == LookupResult.HIT
    assert mgr.lookup(attn_k1, req_context=None) == LookupResult.HIT
    gpu_view[g1_src_bids] = 0

    g1_dst_bids = [21, 22, 23]
    load_spec = mgr.prepare_load([mamba_k0, attn_k1], req_context=None)
    load_meta = OffloadingConnectorMetadata(
        load_jobs={
            2: TransferJob(
                req_id="r2",
                src_spec=load_spec,
                dst_spec=GPULoadStoreSpec(g1_dst_bids, group_sizes=[0, 3], block_indices=[0, 1]),
            )
        },
        store_jobs={},
        jobs_to_flush=set(),
    )
    with patch.object(
        RoutedExpertsOffloadingConnector.__bases__[0],
        "build_connector_meta",
        return_value=load_meta,
    ):
        conn.build_connector_meta(None)  # type: ignore[arg-type]

    conn.on_routed_experts_stored()
    np.testing.assert_array_equal(gpu_view[g1_dst_bids], expected_k1[1:])
    mgr.complete_load([mamba_k0, attn_k1], req_context=None)


@pytest.mark.L0
@pytest.mark.CPU
def test_async_load_preserves_earlier_queued_store() -> None:
    pytest.importorskip("vllm")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec, make_offload_key

    rng = np.random.default_rng(31)
    conn, re_mgr = _make_connector(blocks_per_chunk=1)
    mgr = conn.connector_scheduler.manager
    a = make_offload_key(b"finished-request", 0)
    b = make_offload_key(b"incoming-request", 0)
    gpu = GPULoadStoreSpec([3], group_sizes=[1], block_indices=[0])
    slot = re_mgr.routed_experts_by_slot.reshape(-1, 16, 4, 2)[3:4]
    outgoing = rng.integers(0, 128, size=slot.shape, dtype=slot.dtype)
    incoming = rng.integers(128, 256, size=slot.shape, dtype=slot.dtype)
    slot[:] = outgoing
    b_store = mgr.prepare_store([b], req_context=None)
    assert b_store is not None and b_store.keys_to_store == [b]
    conn._key_sidecar[b] = incoming.copy()
    mgr.complete_store([b], req_context=None)

    # T retries a finished request's store. T+1 reuses its block while T is still queued.
    a_store = mgr.prepare_store([a], req_context=None)
    assert a_store is not None and a_store.keys_to_store == [a]
    first = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={7: TransferJob(req_id="A", src_spec=gpu, dst_spec=a_store.store_spec)},
    )
    second = OffloadingConnectorMetadata(
        load_jobs={8: TransferJob(req_id="B", src_spec=mgr.prepare_load([b], req_context=None), dst_spec=gpu)},
        store_jobs={},
        jobs_to_flush={7},
    )
    with patch.object(type(conn).__bases__[0], "build_connector_meta", side_effect=[first, second]):
        conn.build_connector_meta(None)
        conn.build_connector_meta(None)
    np.testing.assert_array_equal(slot, outgoing)
    conn.on_routed_experts_stored()
    np.testing.assert_array_equal(conn._key_sidecar[a], outgoing)
    np.testing.assert_array_equal(slot, outgoing)
    conn.on_routed_experts_stored()
    np.testing.assert_array_equal(slot, incoming)
    np.testing.assert_array_equal(conn._key_sidecar[a], outgoing)
    assert not conn._pending_routed_steps
    mgr.complete_store([a], req_context=None)
    mgr.complete_load([b], req_context=None)


@pytest.mark.L0
@pytest.mark.CPU
def test_reset_keeps_queued_outputs_aligned() -> None:
    pytest.importorskip("vllm")
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.v1.kv_offload.base import GPULoadStoreSpec, make_offload_key

    conn, re_mgr = _make_connector(blocks_per_chunk=1)
    mgr = conn.connector_scheduler.manager
    key = make_offload_key(b"same-after-reset", 0)
    gpu = GPULoadStoreSpec([3], group_sizes=[1], block_indices=[0])
    slot = re_mgr.routed_experts_by_slot.reshape(-1, 16, 4, 2)[3:4]
    for job_id in (1, 2):
        store = mgr.prepare_store([key], req_context=None)
        assert store is not None and store.keys_to_store == [key]
        job = TransferJob(req_id=str(job_id), src_spec=gpu, dst_spec=store.store_spec)
        meta = OffloadingConnectorMetadata(load_jobs={}, store_jobs={job_id: job})
        with patch.object(type(conn).__bases__[0], "build_connector_meta", return_value=meta):
            conn.build_connector_meta(None)
        if job_id == 1:
            assert conn.reset_cache() is True

    # An old output arrives after a new store has already been scheduled for the same key.
    conn.on_routed_experts_stored()
    assert key not in conn._key_sidecar
    slot[:] = np.random.default_rng(23).integers(1, 256, size=slot.shape, dtype=slot.dtype)
    conn.on_routed_experts_stored()
    np.testing.assert_array_equal(conn._key_sidecar[key], slot)
    assert not conn._pending_routed_steps
    mgr.complete_store([key], req_context=None)


@pytest.mark.L0
@pytest.mark.CPU
def test_routed_offload_rejects_tiered_kv() -> None:
    pytest.importorskip("vllm")
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

    conn, re_mgr = _make_connector(group_indices=(0, 1), attn_gid=1)
    conn.connector_scheduler.manager = object.__new__(TieringOffloadingManager)
    with pytest.raises(ValueError, match="single-tier CPUOffloadingManager"):
        conn.bind_routed_experts_manager(re_mgr)


@pytest.mark.L0
@pytest.mark.CPU
def test_reset_prefix_cache_resets_external_connector() -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.weights import EngineControl

    seen: list[tuple[str, dict[str, list[str]]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            seen.append((parsed.path, parse_qs(parsed.query)))
            body = json.dumps({"success": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    control = EngineControl(f"http://127.0.0.1:{server.server_port}", tensor_parallel_size=1)
    try:
        control.reset_prefix_cache()
    finally:
        control.close()
        server.shutdown()
        server.server_close()
        thread.join()

    assert seen == [("/reset_prefix_cache", {"reset_external": ["true"]})]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "extra",
    [("--kv-offloading-size", "40"), ("--kv-offloading-size=40",), ("--kv_offloading_size", "40")],
)
def test_runtime_config_rejects_kv_offloading_size_with_routed_experts(tmp_path: Path, extra: tuple[str, ...]) -> None:
    from cosmos_framework.posttrain.roles.rollout.serving.config import RuntimeConfig

    image, model = tmp_path / "image.sqsh", tmp_path / "model"
    image.write_bytes(b"image")
    model.mkdir(exist_ok=True)
    ok = RuntimeConfig(image=str(image), model_path=str(model), return_routed_experts=False, engine_arguments=extra)
    assert ok.engine_arguments == extra
    with pytest.raises(ValueError, match="--kv-offloading-size"):
        RuntimeConfig(image=str(image), model_path=str(model), return_routed_experts=True, engine_arguments=extra)


@pytest.mark.L0
@pytest.mark.CPU
def test_vllm_config_rejects_kv_offloading_size_override() -> None:
    from cosmos_framework.posttrain.tests.helpers.vllm_engine import require_routed_offload_patch

    require_routed_offload_patch()
    from vllm.config import KVTransferConfig
    from vllm.config.vllm import VllmConfig

    # Verify both --kv-offloading-size alone and --kv-transfer-config + --kv-offloading-size fail post-resolution
    for initial_ktc in (
        None,
        KVTransferConfig(kv_connector="RoutedExpertsOffloadingConnector", kv_role="kv_both"),
    ):
        cfg = object.__new__(VllmConfig)
        cfg.cache_config = SimpleNamespace(kv_offloading_size=40, kv_offloading_backend="native")
        cfg.kv_transfer_config = initial_ktc
        cfg.model_config = SimpleNamespace(enable_return_routed_experts=True, enable_cumem_allocator=False)
        VllmConfig._post_init_kv_transfer_config(cfg)
        assert cfg.kv_transfer_config.kv_connector != "RoutedExpertsOffloadingConnector"
        with pytest.raises(ValueError, match="RoutedExpertsOffloadingConnector"):
            VllmConfig._verify_kv_transfer_compat(cfg)

    # Without --kv-offloading-size, RoutedExpertsOffloadingConnector passes post-resolution check
    valid = object.__new__(VllmConfig)
    valid.cache_config = SimpleNamespace(kv_offloading_size=None, kv_offloading_backend="native")
    valid.kv_transfer_config = KVTransferConfig(kv_connector="RoutedExpertsOffloadingConnector", kv_role="kv_both")
    valid.model_config = SimpleNamespace(enable_return_routed_experts=True, enable_cumem_allocator=False)
    VllmConfig._post_init_kv_transfer_config(valid)
    VllmConfig._verify_kv_transfer_compat(valid)


def _run_live_bitwise_evict_reload_check(model_path: str, port: int = 18911) -> dict[str, Any]:
    """Start live MoE vLLM with tight HBM KV, evict & overwrite 100% of HBM slots,
    reload from CPU offload with routed_experts_prompt_start=0, and assert bitwise R3 identity."""
    media_parent = "/var/tmp" if Path("/var/tmp").is_dir() else None
    kv_cfg = {
        "kv_connector": "RoutedExpertsOffloadingConnector",
        "kv_connector_module_path": "cosmos_framework.posttrain.roles.rollout.serving.routed_experts_offloading_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": 40_000_000_000},
    }
    with tempfile.TemporaryDirectory(prefix="r3-media-", dir=media_parent) as media_dir:
        env = {**os.environ, "AGENT_MEDIA_ROOT": media_dir}
        log_path = Path(media_dir) / "r3_bitwise_vllm.log"
        cmd = [
            sys.executable,
            "-m",
            "cosmos_framework.posttrain.roles.rollout.serving.server",
            model_path,
            "--served-model-name",
            "vllm_model",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--tensor-parallel-size",
            "1",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "65536",
            "--gpu-memory-utilization",
            "0.55",
            "--max-num-seqs",
            "16",
            "--enable-return-routed-experts",
            "--logprobs-mode",
            "processed_logprobs",
            "--kv-transfer-config",
            json.dumps(kv_cfg),
        ]
        log_f = log_path.open("w")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{log_path.read_text()[-4000:]}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("vLLM server did not become healthy in 600s")

            def get_ext_hits() -> tuple[float, float]:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
                    mtxt = r.read().decode("utf-8", errors="ignore")
                hits = sum(
                    float(m.group(1))
                    for m in re.finditer(
                        r"^vllm:external_prefix_cache_hits(?:_total)?\{[^}]*\}\s+([\d.eE+-]+)", mtxt, re.M
                    )
                )
                queries = sum(
                    float(m.group(1))
                    for m in re.finditer(
                        r"^vllm:external_prefix_cache_queries(?:_total)?\{[^}]*\}\s+([\d.eE+-]+)", mtxt, re.M
                    )
                )
                return hits, queries

            def generate(
                req_id: str, token_ids: list[int], max_tokens: int = 8
            ) -> tuple[np.ndarray, list[int], list[float]]:
                payload = {
                    "request_id": req_id,
                    "model": "vllm_model",
                    "token_ids": token_ids,
                    "sampling_params": {
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                        "ignore_eos": True,
                        "detokenize": True,
                        "logprobs": 0,
                        "routed_experts_prompt_start": 0,
                    },
                    "stream": False,
                    "return_token_ids": True,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/inference/v1/generate",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    chunk = json.loads(resp.read())
                choice = chunk["choices"][0]
                routed_b64 = choice["routed_experts"]
                routed = np.load(io.BytesIO(base64.b64decode(routed_b64, validate=True)), allow_pickle=False)
                out_ids = list(choice.get("token_ids") or [])
                lp_obj = choice.get("logprobs") or {}
                if lp_obj.get("content"):
                    lps = [float(item["logprob"]) for item in lp_obj["content"] if item.get("logprob") is not None]
                else:
                    lps = [float(x) for x in (lp_obj.get("token_logprobs") or []) if x is not None]
                return routed, out_ids, lps

            srv_log = log_path.read_text(errors="ignore")
            m_sidecar = re.search(r"blocks_per_chunk=(\d+),\s*block_size=(\d+)", srv_log)
            bpc = int(m_sidecar.group(1)) if m_sidecar else 1
            bs = int(m_sidecar.group(2)) if m_sidecar else 1056
            chunk_tokens = bpc * bs
            m_cap = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", srv_log)
            hbm_cap_tokens = int(m_cap.group(1).replace(",", "")) if m_cap else 550_000

            aligned_len = 12 * chunk_tokens
            partial_len = 12 * chunk_tokens + 544
            rng = np.random.default_rng(20261213)
            seed_a = rng.integers(1000, 30000, size=partial_len).tolist()
            seed_b = rng.integers(1000, 30000, size=partial_len).tolist()
            suffix_a = rng.integers(1000, 30000, size=64).tolist()
            suffix_b = rng.integers(1000, 30000, size=64).tolist()

            r_seed_a, _, _ = generate("seed-a", seed_a, max_tokens=8)
            r_seed_b, _, _ = generate("seed-b", seed_b, max_tokens=8)
            r_hbm_ref, out_hbm_ref, lp_hbm_ref = generate("hbm-hit-ref", seed_a[:aligned_len] + suffix_a, max_tokens=8)

            filler_len = partial_len
            n_fillers = max(36, int((hbm_cap_tokens * 1.6) // filler_len) + 4)
            for i in range(n_fillers):
                filler = rng.integers(1000, 45000, size=filler_len).tolist()
                generate(f"filler-{i}", filler, max_tokens=2)

            ext_h0, ext_q0 = get_ext_hits()
            r_rel_aligned, _, _ = generate("reload-aligned", seed_a[:aligned_len] + suffix_b, max_tokens=8)
            ext_h1, ext_q1 = get_ext_hits()

            r_rel_partial, _, _ = generate("reload-partial", seed_b + suffix_b, max_tokens=8)
            ext_h2, ext_q2 = get_ext_hits()

            for i in range(n_fillers):
                filler = rng.integers(45000, 80000, size=filler_len).tolist()
                generate(f"filler2-{i}", filler, max_tokens=2)
            ext_h3, ext_q3 = get_ext_hits()
            r_exact_a, out_exact_a, lp_exact_a = generate(
                "exact-aligned", seed_a[:aligned_len] + suffix_a, max_tokens=8
            )
            ext_h4, ext_q4 = get_ext_hits()

            loaded_aligned_tokens = int(round(ext_h1 - ext_h0))
            loaded_partial_tokens = int(round(ext_h2 - ext_h1))
            loaded_exact_tokens = int(round(ext_h4 - ext_h3))

            mismatch_aligned_offloaded = int(
                np.sum(r_rel_aligned[:loaded_aligned_tokens] != r_seed_a[:loaded_aligned_tokens])
            )
            mismatch_aligned_full = int(np.sum(r_rel_aligned[:aligned_len] != r_seed_a[:aligned_len]))
            mismatch_partial_offloaded = int(
                np.sum(r_rel_partial[:loaded_partial_tokens] != r_seed_b[:loaded_partial_tokens])
            )
            recomputed_partial_tail_diffs = int(
                np.sum(r_rel_partial[loaded_partial_tokens:partial_len] != r_seed_b[loaded_partial_tokens:partial_len])
            )
            mismatch_exact_offloaded = int(np.sum(r_exact_a[:loaded_exact_tokens] != r_hbm_ref[:loaded_exact_tokens]))
            mismatch_exact_entire_seq = int(np.sum(r_exact_a != r_hbm_ref))
            lp_abs_diff = float(np.max(np.abs(np.array(lp_exact_a) - np.array(lp_hbm_ref)))) if lp_exact_a else None

            result = {
                "blocks_per_chunk": bpc,
                "block_size": bs,
                "chunk_tokens": chunk_tokens,
                "hbm_cap_tokens": hbm_cap_tokens,
                "filler_evict_tokens": n_fillers * filler_len,
                "aligned": {
                    "prompt_tokens": aligned_len,
                    "shape": list(r_rel_aligned.shape),
                    "external_cpu_hit_tokens": loaded_aligned_tokens,
                    "external_cpu_query_tokens": int(round(ext_q1 - ext_q0)),
                    "offloaded_uint8_values_checked": int(r_rel_aligned[:loaded_aligned_tokens].size),
                    "offloaded_mismatched_uint8_values": mismatch_aligned_offloaded,
                    "full_prompt_mismatched_uint8_values": mismatch_aligned_full,
                    "bitwise_exact": mismatch_aligned_offloaded == 0 and mismatch_aligned_full == 0,
                },
                "partial_tail": {
                    "prompt_tokens": partial_len,
                    "shape": list(r_rel_partial.shape),
                    "external_cpu_hit_tokens": loaded_partial_tokens,
                    "external_cpu_query_tokens": int(round(ext_q2 - ext_q1)),
                    "offloaded_uint8_values_checked": int(r_rel_partial[:loaded_partial_tokens].size),
                    "offloaded_mismatched_uint8_values": mismatch_partial_offloaded,
                    "recomputed_tail_tokens": partial_len - loaded_partial_tokens,
                    "recomputed_tail_bf16_diffs": recomputed_partial_tail_diffs,
                    "offloaded_bitwise_exact": mismatch_partial_offloaded == 0,
                },
                "exact_reload_vs_hbm_parity": {
                    "external_cpu_hit_tokens": loaded_exact_tokens,
                    "external_cpu_query_tokens": int(round(ext_q4 - ext_q3)),
                    "total_seq_uint8_values_checked": int(r_exact_a.size),
                    "offloaded_mismatched_uint8_values": mismatch_exact_offloaded,
                    "entire_prompt_and_decode_mismatched_uint8_values": mismatch_exact_entire_seq,
                    "greedy_tokens_hbm_ref": out_hbm_ref,
                    "greedy_tokens_after_cpu_reload": out_exact_a,
                    "greedy_tokens_match": out_hbm_ref == out_exact_a,
                    "max_logprob_abs_diff": lp_abs_diff,
                },
            }
            print("R3_BITWISE_LIVE " + json.dumps(result), flush=True)
            assert loaded_aligned_tokens == aligned_len and mismatch_aligned_full == 0, (
                f"Expected full {aligned_len}-token CPU hit with 0 mismatches, "
                f"got hit={loaded_aligned_tokens}, mismatches={mismatch_aligned_full}"
            )
            assert loaded_partial_tokens >= aligned_len and mismatch_partial_offloaded == 0, (
                f"Partial-tail offloaded prefix [:{loaded_partial_tokens}] had "
                f"{mismatch_partial_offloaded} mismatched uint8 entries!"
            )
            assert loaded_exact_tokens == aligned_len and mismatch_exact_offloaded == 0, (
                f"Exact reload offloaded prefix [:{loaded_exact_tokens}] had "
                f"{mismatch_exact_offloaded} mismatched uint8 entries!"
            )
            assert mismatch_exact_entire_seq == 0, (
                f"Exact reload full sequence had {mismatch_exact_entire_seq} mismatched uint8 entries!"
            )
            assert out_hbm_ref == out_exact_a, (
                f"Greedy decode mismatch after CPU reload: {out_exact_a} != {out_hbm_ref}"
            )
            assert len(lp_exact_a) == len(out_exact_a) > 0 and lp_abs_diff is not None and lp_abs_diff <= 1e-4, (
                f"Logprob parity check failed after CPU reload: len={len(lp_exact_a)}, max_abs_diff={lp_abs_diff}"
            )
            return result
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            log_f.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Path to MoE checkpoint for live GPU bitwise verification")
    args = parser.parse_args()

    from cosmos_framework.posttrain.roles.rollout.serving.runtime.patch_vllm import apply_patch

    # Patch before the first vLLM import: imported classes keep their original implementations.
    apply_patch(check=False)
    print("R3_VERIFY_START", flush=True)
    test_store_evict_reload_flush_and_reset()
    test_hybrid_multigroup_and_partial_store_subset()
    test_async_load_preserves_earlier_queued_store()
    test_reset_keeps_queued_outputs_aligned()
    test_routed_offload_rejects_tiered_kv()
    test_vllm_config_rejects_kv_offloading_size_override()
    test_reset_prefix_cache_resets_external_connector()
    print("R3_UNIT_TESTS_PASSED", flush=True)

    _run_live_bitwise_evict_reload_check(args.model_path)
    print("R3_VERIFY_ALL_PASSED", flush=True)


if __name__ == "__main__":
    main()
