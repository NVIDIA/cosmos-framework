# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""vLLM OffloadingConnector subclass that co-offloads MoE routed-expert IDs in plain CPU RAM."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import OffloadingConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import GPULoadStoreSpec, LookupResult, OffloadKey, get_offload_group_idx
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

logger = init_logger(__name__)

_RoutingMapping = tuple[np.ndarray, list[OffloadKey], int]


class RoutedExpertsOffloadingConnector(OffloadingConnector):
    """OffloadingConnector that co-offloads MoE routed-expert IDs alongside KV blocks.

    Only single-tier CPU KV offloading is supported. Each offloaded attention
    key owns a copy of its expert IDs in scheduler RAM until KV eviction or reset.

    - Snapshot newly flushed stores before the current forward can overwrite their slots.
    - Apply ordinary stores and async loads in step order after the native slot write.
      A later schedule may run before an earlier step returns its routing.
    - Reset invalidates queued work and clears the saved copies.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._routed_experts_mgr: Any = None
        self._attn_gid: int | None = None
        self._attn_group_pos: int | None = None
        self._gpu_routed_blocks: np.ndarray | None = None
        self._blocks_per_chunk: int = 1
        self._key_sidecar: dict[OffloadKey, np.ndarray] = {}
        self._pending_routed_steps: deque[tuple[list[_RoutingMapping], list[_RoutingMapping]]] = deque()

    def bind_routed_experts_manager(self, routed_experts_mgr: Any) -> None:
        if self.connector_scheduler is None:
            return
        manager = self.connector_scheduler.manager
        if not isinstance(manager, CPUOffloadingManager):
            raise ValueError(
                "RoutedExpertsOffloadingConnector requires single-tier CPUOffloadingManager. "
                "Secondary KV tiers can retain stale data across weight updates."
            )

        attn_gid = int(routed_experts_mgr.attn_gid)
        attn_pos = None
        for pos, gcfg in enumerate(self.connector_scheduler.config.kv_group_configs):
            if gcfg.group_idx == attn_gid:
                attn_pos = pos
                break
        if attn_pos is None:
            raise ValueError(f"RoutedExpertsManager attention group {attn_gid} is not managed by OffloadingConnector.")

        self._routed_experts_mgr = routed_experts_mgr
        self._attn_gid = attn_gid
        self._attn_group_pos = attn_pos
        self._blocks_per_chunk = int(self.connector_scheduler.config.blocks_per_chunk)
        bs = int(routed_experts_mgr.block_size)
        _, num_layers, top_k = routed_experts_mgr.routed_experts_by_slot.shape
        dtype = routed_experts_mgr.routed_experts_by_slot.dtype
        self._gpu_routed_blocks = routed_experts_mgr.routed_experts_by_slot.reshape(-1, bs, num_layers, top_k)

        orig_lookup = manager.lookup
        orig_prepare_load = manager.prepare_load
        orig_prepare_store = manager.prepare_store

        def _wrapped_lookup(key: OffloadKey, req_context: Any) -> LookupResult:
            status = orig_lookup(key, req_context)
            if status == LookupResult.HIT and get_offload_group_idx(key) == attn_gid and key not in self._key_sidecar:
                return LookupResult.MISS
            return status

        def _wrapped_prepare_load(keys: Any, req_context: Any) -> Any:
            spec = orig_prepare_load(keys, req_context)
            spec._routed_keys = list(keys)
            return spec

        def _wrapped_prepare_store(keys: Any, req_context: Any) -> Any:
            out = orig_prepare_store(keys, req_context)
            if out is None:
                return None
            for key in out.evicted_keys:
                self._key_sidecar.pop(key, None)
            # A skipped duplicate keeps the routing of the original KV.
            for key in out.keys_to_store:
                self._key_sidecar.pop(key, None)
            if out.store_spec is not None:
                out.store_spec._routed_keys = list(out.keys_to_store)
            return out

        manager.lookup = _wrapped_lookup
        manager.prepare_load = _wrapped_prepare_load
        manager.prepare_store = _wrapped_prepare_store

        bytes_per_chunk = self._blocks_per_chunk * bs * num_layers * top_k * dtype.itemsize
        logger.info(
            "RoutedExpertsOffloadingConnector sidecar follows CPU KV eviction, bytes_per_chunk=%d, "
            "blocks_per_chunk=%d, block_size=%d, layers=%d, top_k=%d, dtype=%s, manager=%s",
            bytes_per_chunk,
            self._blocks_per_chunk,
            bs,
            num_layers,
            top_k,
            dtype.name,
            type(manager).__name__,
        )

    def _extract_attn_mapping(self, gpu_spec: GPULoadStoreSpec, cpu_spec: CPULoadStoreSpec) -> _RoutingMapping | None:
        assert self._attn_group_pos is not None and self._attn_gid is not None
        keys: list[OffloadKey] | None = getattr(cpu_spec, "_routed_keys", None)
        if not keys:
            return None

        pos = self._attn_group_pos
        bpc = self._blocks_per_chunk

        n_blocks = int(gpu_spec.group_sizes[pos])
        if n_blocks == 0:
            return None

        gpu_offset = sum(gpu_spec.group_sizes[:pos])
        gpu_bids = gpu_spec.block_ids[gpu_offset : gpu_offset + n_blocks]
        skip_blocks = int(gpu_spec.block_indices[pos]) % bpc

        attn_gid = self._attn_gid
        attn_keys = [k for k in keys if get_offload_group_idx(k) == attn_gid]
        if not attn_keys:
            return None
        return gpu_bids, attn_keys, skip_blocks

    def _restore_routed_blocks(self, gpu_bids: np.ndarray, attn_keys: list[OffloadKey], skip_blocks: int) -> None:
        assert self._gpu_routed_blocks is not None
        bpc = self._blocks_per_chunk
        n = len(gpu_bids)
        pos = 0
        for c_idx, key in enumerate(attn_keys):
            sub_start = skip_blocks if c_idx == 0 else 0
            take = min(bpc - sub_start, n - pos)
            if take <= 0:
                break
            chunk_arr = self._key_sidecar.get(key)
            if chunk_arr is None:
                raise RuntimeError("Missing routed experts after KV load admission")
            self._gpu_routed_blocks[gpu_bids[pos : pos + take]] = chunk_arr[sub_start : sub_start + take]
            pos += take

    def _save_routed_blocks(self, gpu_bids: np.ndarray, attn_keys: list[OffloadKey], skip_blocks: int) -> None:
        assert self._gpu_routed_blocks is not None
        bpc = self._blocks_per_chunk
        n = len(gpu_bids)
        pos = 0
        for c_idx, key in enumerate(attn_keys):
            sub_start = skip_blocks if c_idx == 0 else 0
            take = min(bpc - sub_start, n - pos)
            if take <= 0:
                break
            if sub_start == 0 and take == bpc:
                chunk_arr = self._gpu_routed_blocks[gpu_bids[pos : pos + take]].copy()
            else:
                chunk_arr = self._key_sidecar.get(key)
                if chunk_arr is None:
                    bs, nl, tk = self._gpu_routed_blocks.shape[1:]
                    chunk_arr = np.zeros((bpc, bs, nl, tk), dtype=self._gpu_routed_blocks.dtype)
                chunk_arr[sub_start : sub_start + take] = self._gpu_routed_blocks[gpu_bids[pos : pos + take]]
            self._key_sidecar[key] = chunk_arr
            pos += take

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = super().build_connector_meta(scheduler_output)
        if self._routed_experts_mgr is None:
            return meta
        assert isinstance(meta, OffloadingConnectorMetadata)

        # Only new, immediately flushed jobs need their pre-forward slot contents.
        # Older jobs stay with their original step, whose output may still be in flight.
        flushed = meta.jobs_to_flush or set()
        step_stores: list[_RoutingMapping] = []
        for job_id, job in meta.store_jobs.items():
            if isinstance(job.src_spec, GPULoadStoreSpec) and isinstance(job.dst_spec, CPULoadStoreSpec):
                mapping = self._extract_attn_mapping(job.src_spec, job.dst_spec)
                if mapping is not None:
                    if job_id in flushed:
                        self._save_routed_blocks(*mapping)
                    else:
                        step_stores.append(mapping)

        step_loads: list[_RoutingMapping] = []
        for job in meta.load_jobs.values():
            if isinstance(job.src_spec, CPULoadStoreSpec) and isinstance(job.dst_spec, GPULoadStoreSpec):
                mapping = self._extract_attn_mapping(job.dst_spec, job.src_spec)
                if mapping is not None:
                    step_loads.append(mapping)

        # Include empty and load-only steps. The scheduler calls the hook once per output.
        self._pending_routed_steps.append((step_stores, step_loads))
        return meta

    def on_routed_experts_stored(self) -> None:
        if self._routed_experts_mgr is None or not self._pending_routed_steps:
            return
        stores, loads = self._pending_routed_steps.popleft()
        for mapping in stores:
            self._save_routed_blocks(*mapping)
        # vLLM 0.30 CPU loads are async. Their requests cannot run in this step,
        # and the CPU chunks stay pinned until the scheduler processes the worker ACKs.
        for mapping in loads:
            self._restore_routed_blocks(*mapping)

    def reset_cache(self) -> bool | None:
        ok = super().reset_cache()
        if ok is not False:
            self._key_sidecar.clear()
            # Leave one no-op per outstanding output so a late callback cannot pop new work.
            for stores, loads in self._pending_routed_steps:
                stores.clear()
                loads.clear()
        return ok
