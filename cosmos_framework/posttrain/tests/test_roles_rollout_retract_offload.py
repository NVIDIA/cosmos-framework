# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the patched vLLM scheduler and pause RPC with a CPU KV hit and a controlled worker ACK."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def engine(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Any]:
    from cosmos_framework.posttrain.tests.helpers.vllm_engine import require_routed_offload_patch

    require_routed_offload_patch()
    import torch
    from transformers import MixtralConfig
    from vllm.config import CacheConfig, DeviceConfig, KVTransferConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.structured_output import StructuredOutputManager

    from cosmos_framework.posttrain.roles.rollout.serving import routed_experts_offloading_connector as r3

    routed = request.param
    # Only model metadata is needed. No weights, tokenizer, network or CUDA worker.
    block = 16
    MixtralConfig(architectures=["MixtralForCausalLM"], num_hidden_layers=1).save_pretrained(tmp_path)
    cache = CacheConfig(block_size=block, enable_prefix_caching=True)
    cache.num_gpu_blocks = 16
    cache.kv_cache_layout = "LBNHC"
    cfg = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, max_model_len=128, enable_return_routed_experts=routed
        ),
        cache_config=cache,
        device_config=DeviceConfig("cpu"),
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            is_encoder_decoder=False,
            max_num_seqs=2,
            max_num_batched_tokens=128,
            async_scheduling=True,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector=r3.RoutedExpertsOffloadingConnector.__name__ if routed else "OffloadingConnector",
            kv_connector_module_path=r3.__name__ if routed else None,
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
        ),
    )
    register_all_kvcache_specs(cfg)
    spec = FullAttentionSpec(block_size=block, num_kv_heads=1, head_size=64, dtype=torch.float16)
    proc: Any = object.__new__(EngineCoreProc)
    proc.scheduler = AsyncScheduler(
        vllm_config=cfg,
        kv_cache_config=KVCacheConfig(cache.num_gpu_blocks, [], [KVCacheGroupSpec(["layer"], spec)]),
        structured_output_manager=StructuredOutputManager(cfg),
        block_size=block,
    )
    proc.model_executor = Mock()
    proc.mm_receiver_cache = None
    proc.engines_running = False
    proc.batch_queue = None
    proc._idle_state_callbacks = []
    try:
        yield proc
    finally:
        proc.scheduler.shutdown()


@pytest.mark.parametrize("engine", [False, True], indirect=True, ids=["native", "r3"])
@pytest.mark.parametrize("stage", ["pause-first", "ack-first", "promoted", "keep-cache"])
def test_retract_during_cpu_reload(engine: Any, stage: str) -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingWorkerMetadata
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.kv_offload.base import LookupResult, make_offload_key
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
    from vllm.v1.request import Request, RequestStatus

    scheduler = engine.scheduler
    routed = scheduler.enable_return_routed_experts
    conn = scheduler.connector
    pool = scheduler.kv_cache_manager.block_pool
    free = pool.get_num_free_blocks()
    block = scheduler.block_size
    init_none_hash(sha256)
    req = Request(
        request_id="reload",
        prompt_token_ids=list(range(block + 1)),
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block, sha256),
    )
    if stage == "promoted":
        # This request was already decoding when it lost its local prefix.
        req.append_output_token_ids(block + 1)
        req.num_preemptions = 1
        req.status = RequestStatus.PREEMPTED
    tokens = list(req.all_token_ids)
    scheduler.add_request(req)
    key = make_offload_key(req.block_hashes[0], 0)
    offload = conn.connector_scheduler
    manager = offload.manager
    context = offload._req_status[req.request_id].req_context
    store = manager.prepare_store([key], context)
    assert store is not None and store.keys_to_store == [key]
    if routed:
        conn._key_sidecar[key] = conn._gpu_routed_blocks[:1].copy()
    manager.complete_store([key], context)

    step = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert pool.get_num_free_blocks() < free
    (job_id,) = step.kv_connector_metadata.load_jobs
    ack = KVConnectorOutput(
        finished_recving={req.request_id}, kv_connector_worker_meta=OffloadingWorkerMetadata(completed_jobs={job_id: 1})
    )
    output = ModelRunnerOutput(req_ids=[], req_id_to_index={}, kv_connector_output=ack)
    if stage != "pause-first":
        scheduler.update_from_output(step, output)
    if stage == "promoted":
        # The scheduler consumed the ACK but could not yet admit the request.
        assert scheduler._try_promote_blocked_waiting_request(req)
        assert req.status == RequestStatus.PREEMPTED
    pause = engine.pause_scheduler(mode="keep", clear_cache=stage != "keep-cache")
    if stage == "pause-first":
        assert pause is not None and not pause.done() and engine.has_work()
        assert pool.get_num_free_blocks() < free
        scheduler.update_from_output(step, output)
        assert not engine.has_work()
        engine._notify_idle_state_callbacks()
        pause.result(timeout=0)

    assert list(req.all_token_ids) == tokens
    if stage == "keep-cache":
        assert manager.lookup(key, context) == LookupResult.HIT
        engine.resume_scheduler()
        assert scheduler.schedule().num_scheduled_tokens == {req.request_id: len(tokens) - block}
        return

    assert pool.get_num_free_blocks() == free
    assert manager.lookup(key, context) == LookupResult.MISS
    if routed:
        assert key not in conn._key_sidecar
    assert req.num_computed_tokens == 0
    assert req not in scheduler._inflight_prefills
    assert req.request_id not in scheduler.finished_recving_kv_req_ids
    assert req.request_id not in scheduler.failed_recving_kv_req_ids
    engine.resume_scheduler()
    resumed = scheduler.schedule()
    assert resumed.num_scheduled_tokens == {req.request_id: len(tokens)}
    assert not resumed.kv_connector_metadata.load_jobs


@pytest.mark.parametrize("engine", [False], indirect=True, ids=["native"])
def test_retract_reports_reset_failure_to_caller(engine: Any) -> None:
    """A failed idle callback must complete the pause future instead of breaking the engine loop."""
    pool = engine.scheduler.kv_cache_manager.block_pool
    held = pool.get_new_blocks(1)
    engine.batch_queue = [object()]
    try:
        pause = engine.pause_scheduler(mode="keep", clear_cache=True)
        assert pause is not None and not pause.done()
        engine.batch_queue.clear()
        engine._notify_idle_state_callbacks()
        with pytest.raises(RuntimeError, match="Failed to reset KV cache"):
            pause.result(timeout=0)
    finally:
        pool.free_blocks(held)
