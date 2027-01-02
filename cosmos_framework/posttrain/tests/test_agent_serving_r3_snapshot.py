# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Exercise the vLLM R3 snapshot hooks with a CPU scheduler and deterministic routing rows."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import pytest

from cosmos_framework.posttrain.roles.rollout.serving.runtime import patch_vllm, r3_numa

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_r3_snapshot_async_retract_and_abort(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("vllm")
    try:
        patch_vllm.apply_patch(check=True, require_r3_snapshot=True)
    except RuntimeError as exc:
        if "R3 optimizations require" not in str(exc):
            raise
        pytest.skip(str(exc))

    import numpy as np
    import torch
    from transformers import MixtralConfig
    from vllm.config import CacheConfig, DeviceConfig, ModelConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, SlidingWindowSpec
    from vllm.v1.outputs import ModelRunnerOutput, RoutedExpertsLists
    from vllm.v1.request import Request, RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    block = 16
    MixtralConfig(architectures=["MixtralForCausalLM"], num_hidden_layers=2).save_pretrained(tmp_path)
    cache = CacheConfig(block_size=block, enable_prefix_caching=True)
    cache.num_gpu_blocks = 32
    cfg = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path), skip_tokenizer_init=True, max_model_len=128, enable_return_routed_experts=True
        ),
        cache_config=cache,
        device_config=DeviceConfig("cpu"),
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            is_encoder_decoder=False,
            max_num_seqs=3,
            max_num_batched_tokens=128,
            async_scheduling=True,
        ),
    )
    # The native async scheduler supplies draft placeholders without needing a GPU proposer.
    speculative = replace(
        cfg,
        speculative_config=SpeculativeConfig(
            method="ngram_gpu",
            num_speculative_tokens=2,
            target_model_config=cfg.model_config,
            target_parallel_config=cfg.parallel_config,
        ),
    )
    register_all_kvcache_specs(cfg)
    init_none_hash(sha256)
    spec = dict(block_size=block, num_kv_heads=1, head_size=64, dtype=torch.float16)
    groups = [
        KVCacheGroupSpec(["sliding"], SlidingWindowSpec(**spec, sliding_window=32)),
        KVCacheGroupSpec(["full"], FullAttentionSpec(**spec)),
    ]
    selected = []
    get_ids = KVCacheBlocks.get_block_ids

    def observe(blocks: KVCacheBlocks, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("group_ids") is not None:
            selected.append(kwargs["group_ids"])
        return get_ids(blocks, *args, **kwargs)

    def request(rid: str, first: int) -> Request:
        return Request(
            request_id=rid,
            prompt_token_ids=list(range(first, first + block + 1)),
            sampling_params=SamplingParams(max_tokens=8, routed_experts_prompt_start=2),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block, sha256),
        )

    monkeypatch.setattr(KVCacheBlocks, "get_block_ids", observe)
    monkeypatch.delenv("POSTTRAIN_R3_NUMA", raising=False)
    for target, skip, runtime in product((False, True), (False, True), (cfg, speculative)):
        drafts = runtime.num_speculative_tokens
        skip_active = skip and not drafts
        monkeypatch.setenv("POSTTRAIN_R3_TARGET_GROUP", str(int(target)))
        monkeypatch.setenv("POSTTRAIN_R3_SKIP_DECODE", str(int(skip)))
        scheduler = AsyncScheduler(
            vllm_config=runtime,
            kv_cache_config=KVCacheConfig(cache.num_gpu_blocks, [], groups),
            structured_output_manager=StructuredOutputManager(runtime),
            block_size=block,
        )
        try:
            live = request("live", 0)
            scheduler.add_request(live)
            scheduler.weight_version = "v0"
            stale = scheduler.schedule()
            old_ids = scheduler.kv_cache_manager.get_block_ids("live")[1]
            old_slots = np.asarray([old_ids[i // block] * block + i % block for i in range(block + 1)])
            assert scheduler.reset_prefix_cache(reset_running_requests=True)
            scheduler.weight_version = "v1"
            first = scheduler.schedule()
            # The first prefill's result arrives after the same request has
            # been rescheduled. It must not consume the new prompt snapshot.
            fresh_ids = scheduler.kv_cache_manager.get_block_ids("live")[1]
            assert fresh_ids != old_ids
            dropped = scheduler.update_from_output(
                stale,
                ModelRunnerOutput(
                    req_ids=["live"],
                    req_id_to_index={"live": 0},
                    sampled_token_ids=[[41]],
                    routed_experts=RoutedExpertsLists(np.tile([6, 7], (len(old_slots), 2, 1)), old_slots),
                ),
            )
            assert not any(result.outputs for result in dropped.values())
            assert live.num_output_tokens == 0 and scheduler._re_block_ids["live"] == fresh_ids
            # The async placeholder of the second step is not an accepted output.
            second = scheduler.schedule()
            assert scheduler._re_block_ids["live"] == scheduler.kv_cache_manager.get_block_ids("live")[1]
            ids = scheduler.kv_cache_manager.get_block_ids("live")[1]
            prompt = block + 1
            assert second.num_scheduled_tokens == {"live": 1 + drafts}
            slots = np.asarray([ids[i // block] * block + i % block for i in range(prompt + 1 + drafts)])
            initial = np.arange(len(slots) * 4).reshape(len(slots), 2, 2) % 7
            # Reject every draft. Only the first row of the decode step is accepted.
            for step, span, expected_rows in (
                (first, slice(None, prompt), initial[2:prompt]),
                (second, slice(prompt, None), initial[prompt : prompt + 1]),
            ):
                response = scheduler.update_from_output(
                    step,
                    ModelRunnerOutput(
                        req_ids=["live"],
                        req_id_to_index={"live": 0},
                        sampled_token_ids=[[42]],
                        routed_experts=RoutedExpertsLists(initial[span], slots[span]),
                    ),
                )
                (item,) = response[0].outputs
                np.testing.assert_array_equal(item.routed_experts, expected_rows)
                assert item.new_token_ids == [42]
                assert item.weight_version == "v1"
            assert scheduler.reset_prefix_cache(reset_running_requests=True)
            scheduler.weight_version = "v2"
            scheduler.add_request(request("new", 42))
            selected.clear()
            mixed = scheduler.schedule()
            counts = mixed.num_scheduled_tokens
            assert counts == {"live": block + 3, "new": block + 1}
            expected = {"new"} if skip_active else {"new", "live"}
            assert set(scheduler._re_block_ids) == expected
            assert selected == ([(1,)] * len(expected) if target else [])

            # Reverse worker order relative to the scheduler. The new request
            # returns its prompt suffix, the resumed one only the last row.
            order = list(reversed(counts))
            slots = []
            for rid in order:
                ids = scheduler.kv_cache_manager.get_block_ids(rid)[1]
                slots.extend(ids[i // block] * block + i % block for i in range(counts[rid]))
            routes = np.arange(len(slots) * 4).reshape(len(slots), 2, 2) % 7
            result = scheduler.update_from_output(
                mixed,
                ModelRunnerOutput(
                    req_ids=order,
                    req_id_to_index={rid: i for i, rid in enumerate(order)},
                    sampled_token_ids=[[43], [44]],
                    routed_experts=RoutedExpertsLists(routes, np.asarray(slots)),
                ),
            )
            returned = {item.request_id: item for item in result[0].outputs}
            offset = 0
            for rid in order:
                end = offset + counts[rid]
                start = offset + 2 if rid == "new" else end - 1
                np.testing.assert_array_equal(returned[rid].routed_experts, routes[start:end])
                assert returned[rid].weight_version == "v2"
                offset = end
            scheduler.add_request(request("abort", 84))
            decoding = scheduler.schedule()
            assert len(decoding.scheduled_spec_decode_tokens.get("live", ())) == drafts
            assert set(scheduler._re_block_ids) == ({"abort"} if skip_active else {"abort", "live", "new"})
            scheduler.finish_requests(["abort"], RequestStatus.FINISHED_ABORTED)
            assert "abort" not in scheduler._re_block_ids
        finally:
            scheduler.shutdown()


def test_r3_numa_policy_lifetime_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    original = {0, 1, 2}
    target = {1, 2}
    set_cpu = Mock()
    numa = Mock()
    numa.numa_num_possible_nodes.return_value = 128
    numa.get_mempolicy.return_value = 0
    numa.set_mempolicy.return_value = 0
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t1-2,65\n")
    for node, cpus in ((1, "0"), (2, ""), (65, "1-3")):
        directory = tmp_path / f"node{node}"
        directory.mkdir()
        (directory / "cpulist").write_text(cpus + "\n")
    monkeypatch.setattr(r3_numa, "_NODE_ROOT", tmp_path)
    monkeypatch.setattr(r3_numa, "_THREAD_STATUS", status)
    monkeypatch.setattr(r3_numa.os, "sched_getaffinity", lambda tid: original)
    monkeypatch.setattr(r3_numa.os, "sched_setaffinity", set_cpu)
    monkeypatch.setattr(r3_numa.ctypes, "CDLL", lambda *args, **kwargs: numa)

    numa.sched_getcpu.return_value = 2
    assert r3_numa._placement({0, 2}) == (65, {2})
    with pytest.raises(ValueError, match="allocation failed"), r3_numa.local_block_pool() as cpus:
        assert cpus == target
        mode, mask, _ = numa.set_mempolicy.call_args.args
        assert mode == 2 and list(mask) == [0, 2]
        raise ValueError("allocation failed")
    assert numa.set_mempolicy.call_args == call(0, None, 0)
    assert set_cpu.call_args_list == [call(0, target), call(0, original)]

    set_cpu.reset_mock()
    numa.set_mempolicy.reset_mock()
    with r3_numa.scheduler_affinity(target):
        assert set_cpu.call_args == call(0, target)
    assert set_cpu.call_args == call(0, original)
    numa.set_mempolicy.assert_not_called()
    numa.set_mempolicy.return_value = -1
    with r3_numa.local_block_pool() as cpus:
        assert cpus is None and set_cpu.call_args == call(0, original)

    # A failure to undo a successful bind must never be silently downgraded.
    numa.set_mempolicy.side_effect = [0, -1]
    with pytest.raises(OSError, match="restore set_mempolicy"), r3_numa.local_block_pool():
        pass
    assert set_cpu.call_args == call(0, original)

    # Slurm can pre-bind memory to a strict subset of Mems_allowed_list.
    # Keep the original high word even when its node has no eligible CPUs.
    def read_policy(mode: Any, mask: Any, width: Any, *_: Any) -> int:
        assert width.value >= 128
        mode._obj.value = policy
        mask[:] = prior
        return 0

    numa.get_mempolicy.side_effect = read_policy
    numa.set_mempolicy.side_effect = None
    numa.set_mempolicy.return_value = 0
    for policy, prior, expected in (
        (2, [2, 1 << 63], {0}),  # node 1 is eligible, preserve node 127 outside the cpuset
        (2, [2, 2], target),  # both 1 and 65 permitted, 65 has more CPUs
        (2, [0, 4], None),  # no allowed memory and CPU overlap
        (2 | (1 << 14), [2, 2], None),  # MPOL_F_RELATIVE_NODES
        (1, [2, 0], None),  # MPOL_PREFERRED
    ):
        set_cpu.reset_mock()
        numa.set_mempolicy.reset_mock()
        with r3_numa.local_block_pool() as cpus:
            assert cpus == expected
            if cpus is not None:
                assert list(numa.set_mempolicy.call_args.args[1]) == ([2, 0] if cpus == {0} else [0, 2])
        if expected is None:
            set_cpu.assert_not_called()
            numa.set_mempolicy.assert_not_called()
        else:
            restored, mask, width = numa.set_mempolicy.call_args.args
            assert restored == policy and list(mask) == prior and width.value == 129
            assert set_cpu.call_args_list == [call(0, expected), call(0, original)]
