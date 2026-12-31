# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU checks for managed storage configuration. Integration tests use real TQ clients."""

from __future__ import annotations

import pytest

from cosmos_framework.posttrain.storage import StorageConfig, StorageHandle
from cosmos_framework.posttrain.storage.runtime import _placement
from cosmos_framework.posttrain.storage.sft import SFTBudget

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_global_sft_budget_uses_node_allocations_once_per_launch(tmp_path, monkeypatch):
    monkeypatch.delenv("POSTTRAIN_TQ_SFT_MAX_BYTES", raising=False)
    token = tmp_path / "token"
    config = StorageConfig.for_launch(tmp_path, token, {"shards_per_node": 4})
    restored = StorageConfig.from_dict(config.to_dict())
    allocations = [880000 << 20, 700000 << 20]
    assert restored.sft_limit(allocations) == sum(allocations) // 1000
    assert restored.sft_limit(allocations[:1]) == allocations[0] // 1000
    assert restored.sft_limit([0]) > 0  # No readings must not turn on unlimited writes.
    monkeypatch.setenv("POSTTRAIN_TQ_SFT_MAX_BYTES", "32")
    for manual in (0, 1 << 28):
        override = StorageConfig.for_launch(tmp_path, token, {"sft_max_bytes": manual})
        assert override.sft_limit(allocations) == manual


def test_optional_sft_reservations_cover_pending_writes_and_return_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTRAIN_TQ_SFT_MAX_BYTES", "32")
    token = tmp_path / "token"
    for value in (-1, True, "32"):
        with pytest.raises(ValueError, match="sft_max_bytes"):
            StorageConfig.for_launch(tmp_path, token, {"sft_max_bytes": value})
    config = StorageConfig.for_launch(tmp_path, token, None)
    budget = SFTBudget(StorageConfig.from_dict(config.to_dict()).sft_limit([1 << 30]))
    first = ("sft-alpha", "sft/image", "image-owner", 20)
    snapshot = ("sft-beta", "snapshot/session/digest", "snapshot-owner", 16)
    assert budget.update(*first, "reserve") == "write"
    assert budget.update(*snapshot, "reserve") == "over_budget"
    budget.update(*first, "abort")
    assert budget.update(*snapshot, "reserve") == "write"
    budget.update(*snapshot, "commit")
    assert budget.update(*first, "reserve") == "over_budget"
    budget.retire("sft-beta")
    budget.cleared("sft-beta")
    assert budget.update(*first, "reserve") == "write"
    budget.update(*first, "commit")
    assert budget.stats()["rejected"] == 2 and budget.stats()["failed"] == 1
    assert budget.stats()["live_bytes"] == 20 and not budget.stats()["reserved_bytes"]
    budget.retire("sft-alpha")
    budget.cleared("sft-alpha")
    lost = ("sft-gamma", "snapshot/other/digest", "lost-owner", 32)
    assert budget.update(*lost, "reserve") == "write"
    # The producer has exited with no final acknowledgement. The budget stays charged
    # until every shard has cleared, then a late message cannot reopen the partition.
    budget.retire("sft-gamma", timeout=0)
    assert budget.stats()["reserved_bytes"] == 32 and budget.stats()["abandoned"] == 1
    budget.cleared("sft-gamma")
    assert budget.update(*lost, "commit") == "retired"
    assert not budget.stats()["reserved_bytes"] and not budget.stats()["live_bytes"]


def test_storage_membership_uses_only_bound_hosts():
    nodes = [dict(NodeID=str(i), NodeManagerAddress=f"10.0.0.{i}", Alive=True) for i in range(1, 10)]
    hosts = [(f"10.0.0.{i}", str(i)) for i in range(1, 9)]
    ranks = [node_id for _, node_id in reversed(hosts) for _ in range(4)]
    assert _placement(ranks + ranks, nodes) == hosts
    assert _placement(ranks[8:] + ranks[:8], nodes) == hosts
    nodes[0]["Alive"] = False
    with pytest.raises(RuntimeError, match="Missing live storage nodes"):
        _placement(ranks, nodes)
    nodes[0].update(Alive=True, NodeManagerAddress=nodes[1]["NodeManagerAddress"])
    with pytest.raises(RuntimeError, match="Ambiguous"):
        _placement(ranks, nodes)


@pytest.mark.parametrize(
    "setting",
    [
        {"mooncake_config": {"protocol": "rdma"}},
        {"backend": "SimpleStorage", "mooncake_config": {}},
        {"backend": "SimpleStorage", "token_file": "not-a-runtime-setting"},
        {"backend": "SimpleStorage", "shards_per_node": False},
        {"shared_memory_bytes": 32 << 20},
    ],
)
def test_bad_config_fails_before_launch(tmp_path, setting):
    with pytest.raises(ValueError):
        StorageConfig.for_launch(tmp_path, tmp_path / "token", setting)


@pytest.mark.parametrize("backend", ["Disk", "MooncakeStore", "SharedMemory"])
def test_stale_backend_is_rejected_before_connecting(tmp_path, backend):
    with pytest.raises(ValueError, match="storage.backend"):
        StorageConfig.for_launch(tmp_path, tmp_path / "token", {"backend": backend})
    cfg = StorageConfig.for_launch(tmp_path, tmp_path / "token")
    with pytest.raises(ValueError, match="storage.backend"):
        StorageConfig.from_dict(dict(cfg.to_dict(), backend=backend))
    with pytest.raises(ValueError, match="storage.backend"):
        StorageHandle("http://unused", cfg.token_file, backend, str(tmp_path / "ready"), "old")
