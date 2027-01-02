# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check critical-path accounting independently of Ray and measured kernel speed."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.posttrain.integrations.framework_trainer import performance as perf
from cosmos_framework.posttrain.integrations.framework_trainer.performance_report import publish, summarize
from cosmos_framework.posttrain.model.decoder_layout import DecoderLayout

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _ranks() -> list[dict[str, Any]]:
    # Rank 0 finishes last including compilation. Rank 1 has the longest real update.
    return [
        {
            "rank": rank,
            "step": 3,
            "device": "NVIDIA GB300",
            "phases_s": {"optimizer": wall, "policy_forward": 10 + rank},
            "optimizer_s": wall,
            "optimizer_compile_inner_s": cost,
            "optimizer_compile_calls": 1,
            "input_tokens": 100,
            "scored_tokens": 25,
            "forward_flops": 10**15,
            "cache": {"fxgraph": {"hit": rank + 1, "miss": 1, "bypass": 2}, "triton": None},
            "cache_by_phase": {},
            "cache_setup": {},
            "peak_allocated_bytes": 100 + rank,
            "peak_reserved_bytes": 200,
            "oom_count": 0,
            "alloc_retries": 0,
        }
        for rank, (wall, cost) in enumerate([(19.0, 15.0), (14.0, 2.0), (12.0, 3.0), (3.0, 2.0)])
    ]


def test_cp_once_and_only_optimizer_compile_on_critical_path(tmp_path: Path) -> None:
    records = _ranks()
    stats = publish(str(tmp_path), records, 4, 2, 100.0, 60.0, {"planning": 0.5}, {"tokens": 200, "trained_tokens": 50})
    assert stats["optimizer_s"] == 19
    assert stats["optimizer_keep_s"] == 12
    assert stats["rank_phases"]["optimizer_keep"]["slowest_rank"] == 1
    assert stats["optimizer_compile_deduct_s"] == 7
    assert stats["raw_train_s"] == 100 and stats["train_s"] == 93
    assert stats["raw_policy_s"] == 60 and stats["policy_s"] == 53
    assert stats["raw_train_mfu"] == pytest.approx(0.8)
    assert stats["train_mfu"] == pytest.approx(80 / 93)
    assert stats["policy_mfu"] == pytest.approx(60 / 53)
    assert stats["cache"]["fxgraph"]["hit_rate"] == pytest.approx(10 / 14)
    assert stats["cache"]["triton"]["hit_rate"] is None
    assert stats["rank_phases"]["policy_forward"] == {"ranks": 4, "p50": 11.5, "p95": 13, "max": 13, "slowest_rank": 3}
    path = tmp_path / "step-000003"
    assert json.loads((path / "summary.json").read_text()) == stats
    assert len(list(path.glob("rank-*.json"))) == 4


def test_performance_io_failure_keeps_metrics_after_update(tmp_path: Path) -> None:
    root = tmp_path / "unavailable"
    root.touch()
    stats = publish(str(root), _ranks(), 4, 2, 100.0, 60.0, {}, {"tokens": 200, "trained_tokens": 50})
    assert stats["incomplete_files"] and stats["optimizer_compile_deduct_s"] == 7
    with pytest.raises(ValueError, match="token counts"):
        publish(str(root), _ranks(), 4, 2, 100.0, 60.0, {}, {"tokens": 20, "trained_tokens": 50})


def test_unobserved_or_invalid_counters_are_not_perfect_hits() -> None:
    ranks = _ranks()
    ranks[2]["optimizer_compile_inner_s"] = None
    result = summarize(ranks, 2, 100.0, 60.0, {})
    assert result["train_s"] is result["policy_mfu"] is result["optimizer_keep_s"] is None
    assert result["raw_policy_mfu"] is not None
    assert perf.cache_delta({"triton": Counter(hit=2)}, {"triton": Counter(hit=1)}) == {"triton": None}
    with pytest.raises(ValueError, match="complete trainer"):
        summarize([ranks[0], ranks[0]], 2, 100.0, 60.0, {})


def test_forward_work_excludes_padding_and_includes_real_image_grid() -> None:
    cfg = SimpleNamespace(
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        full_attention_interval=6,
        sliding_window=512,
        mlp_only_layers=[0],
        hidden_size=2048,
        intermediate_size=6912,
        moe_latent_size=1024,
        num_experts=512,
        num_shared_experts=1,
        shared_expert_intermediate_size=768,
        num_experts_per_tok=16,
        moe_intermediate_size=768,
        vocab_size=151936,
    )
    layout = DecoderLayout.from_config(cfg)
    lengths = [77, 2048]
    local = 77 * 78 // 2 + 512 * 513 // 2 + (2048 - 512) * 512
    expected = (
        2 * 3_190_816_768 * sum(lengths)
        + 2 * 4096 * 8 * (77 * 78 + 2048 * 2049)
        + 4 * 4096 * 40 * local
        + 2 * 2048 * 151936 * 16
    )
    assert layout.forward_flops(cfg, lengths, 16) == expected
    tower = SimpleNamespace(
        hidden_size=1152,
        in_channels=3,
        temporal_patch_size=2,
        patch_size=16,
        depth=27,
        intermediate_size=4304,
        out_hidden_size=2048,
        spatial_merge_size=2,
    )
    assert perf.vision_flops(tower, [[1, 22, 38]]) == 790_042_632_192


def test_optimizer_clock_does_not_deduct_previous_compilations(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    update = perf.Update(11)
    recorded = iter(((12.0, 20.0), (12.0, 20.0, 0.5, 1.125)))
    ticks = iter((1.0, 1.1, 3.6, 4.0))
    monkeypatch.setattr(perf, "_compile_intervals", lambda: next(recorded))
    monkeypatch.setattr(perf, "perf_counter", lambda: next(ticks))
    with perf.observe(update), update.optimizer(), perf.phase("optimizer_action"):
        pass
    assert update.phases["optimizer_action"] == 2.5
    assert update.phases["optimizer_wait"] == 0.5
    assert update.calls == 2 and update.compile_s == 1.625 and update.optimizer_s == 3.0
    assert perf.active() is None


def test_triton_lookup_observation_preserves_file_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    triton = pytest.importorskip("triton")
    if not triton.__version__.startswith("3.7."):
        pytest.skip("Triton cache API is pinned to the Agentic image")
    from triton import knobs

    from cosmos_framework.posttrain.integrations.framework_trainer.triton_meter import ObservedFileCache

    log = tmp_path / "lookup"
    log.touch(mode=0o600)
    monkeypatch.setenv("POSTTRAIN_TRITON_LOOKUPS", str(log))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "private"))
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "0")
    store = ObservedFileCache("key")
    assert not store.get_group("meta.json")
    data = {"meta.json": store.put("{}", "meta.json")}
    store.put_group("meta.json", data)
    assert store.get_group("meta.json") == data
    with knobs.compilation.scope():
        knobs.compilation.always_compile = True
        assert store.get_group("meta.json") == data
    assert log.read_bytes() == b"MHB"
