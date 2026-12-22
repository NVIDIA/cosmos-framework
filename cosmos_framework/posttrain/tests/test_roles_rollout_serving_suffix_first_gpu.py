# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The GPU suffix index proposes exactly what a dict-based reference of its documented rule proposes, step by
step: sibling sharing (a prompt inserted once per step), slot reuse, overlapping copies, clearing before a step
that would pass the load limit, and truncating a step that alone passes it. Indexes fed the same steps with rows
in a different order and different insert concurrency, under probe chains longer than 64 slots, hold the same
keys and propose the same drafts (every tensor-parallel worker must). The one-hot draft distribution touches
matched rows only."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.roles.rollout.serving.suffix_first.index import (
    MIN_MATCH,
    NGRAMS,
    SLOT_BITS,
    STAT_CLEARS,
    STAT_INSERT_FAIL,
    STAT_TRUNCATED,
    SuffixIndex,
)

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


class _Reference:
    """The rule of ``SuffixIndex``, with groups keyed by the prompt tokens themselves."""

    def __init__(self, k: int, limit: int) -> None:
        self.k, self.limit = k, limit
        self.table: dict[tuple, int] = {}
        self.upto: dict[int, int] = {}
        self.group: dict[int, tuple[int, ...]] = {}
        self.prompt_len: dict[int, int] = {}
        self.clears = self.truncated = 0

    def reset(self, slot: int, prompt: list[int]) -> None:
        self.upto[slot], self.group[slot], self.prompt_len[slot] = 0, tuple(prompt), len(prompt)

    def step(self, history: dict[int, list[int]], slots: list[int]) -> dict[int, list[int] | None]:
        plan = {}
        for s in slots:
            hi, lo = max(len(history[s]) - 1, 0), self.upto[s]
            if lo == 0 and any(o < s and self.upto[o] == 0 and self.group[o] == self.group[s] for o in slots):
                lo = self.prompt_len[s]  # a lower-slot sibling inserts the shared prompt
            lo = min(lo, hi)
            plan[s] = (lo, hi - lo)
        total = sum(want for _, want in plan.values())
        allowed = total
        if len(self.table) + total * len(NGRAMS) > self.limit:
            self.table.clear()
            self.clears += 1
            allowed = min(total, self.limit // len(NGRAMS))
        for s in slots:
            lo, want = plan[s]
            keep = want * allowed // total if total else 0
            self.truncated += want - keep
            ids = history[s]
            for e in range(lo + want - keep, lo + want):
                for n in NGRAMS:
                    if e - n + 1 >= 0:
                        key = (self.group[s], n, tuple(ids[e - n + 1 : e + 1]))
                        self.table[key] = max(self.table.get(key, 0), ((e + 1) << SLOT_BITS) | s)
        proposals: dict[int, list[int] | None] = {}
        for s in slots:
            ids, total, prompt_len = history[s], len(history[s]), self.prompt_len[s]
            proposal = None
            for n in sorted(NGRAMS, reverse=True):
                if n < MIN_MATCH or total - n < 0:
                    continue
                value = self.table.get((self.group[s], n, tuple(ids[total - n :])))
                if value is None:
                    continue
                e, source = (value >> SLOT_BITS) - 1, value & ((1 << SLOT_BITS) - 1)
                if source == s or e + self.k < prompt_len:
                    if e + 1 < total:
                        period = total - 1 - e
                        proposal = [ids[e + 1 + (t % period)] for t in range(self.k)]
                        break
                    continue
                source_ids = history.get(source)
                if (
                    source_ids is None
                    or self.group.get(source) != self.group[s]
                    or e + self.k >= len(source_ids)
                    or source_ids[e - n + 1 : e + 1] != ids[total - n :]
                ):
                    continue
                proposal = source_ids[e + 1 : e + 1 + self.k]
                break
            proposals[s] = proposal
            self.upto[s] = max(total - 1, 0)
        return proposals


@dataclass
class _Trace:
    proposals: list[dict[int, list[int] | None]] = field(default_factory=list)
    stats: list[int] = field(default_factory=list)
    table: set[tuple[int, int]] = field(default_factory=set)
    longest_probe: int = 0


def _table_contents(index: SuffixIndex) -> tuple[set[tuple[int, int]], int]:
    """(key, value) pairs and the longest distance of a key from its home slot."""
    size = index.table_mask + 1
    keys, vals = index.keys[:size].cpu().tolist(), index.vals[:size].cpu().tolist()
    pairs, longest = set(), 0
    for slot, (key, value) in enumerate(zip(keys, vals, strict=True)):
        if key:
            pairs.add((key, value))
            longest = max(longest, (slot - ((key ^ (key >> 29)) & index.table_mask)) & index.table_mask)
    return pairs, longest


def _run(
    seed: int,
    table_log2: int,
    *,
    k: int = 5,
    steps: int = 40,
    vocab: int = 4,
    reverse_rows: bool = False,
    track_probes: bool = False,
    **index_options: Any,
) -> _Trace:
    """Drive an index and the reference with the same requests; assert equal proposals at every step."""
    rng = random.Random(seed)
    device = torch.device("cuda")
    max_reqs, max_len = 16, 4096
    index = SuffixIndex(max_reqs, k, device, table_log2=table_log2, **index_options)
    reference = _Reference(k, index.limit)
    tokens = torch.zeros(max_reqs, max_len, dtype=torch.int32, device=device)
    total_len = torch.zeros(max_reqs, dtype=torch.int32, device=device)
    history: dict[int, list[int]] = {}
    request: dict[int, str] = {}
    prompts: dict[int, list[int]] = {}
    slot = 0
    for group, siblings in (("a", 3), ("b", 2), ("c", 1)):
        prompt = [rng.randrange(vocab) for _ in range(rng.randrange(40, 160))]
        for sibling in range(siblings):
            history[slot], prompts[slot], request[slot] = list(prompt), list(prompt), f"{group}{sibling}"
            slot += 1
    known: dict[int, str] = {}
    trace = _Trace()
    for step in range(steps):
        if step == steps // 2:  # slot 1 finishes; a request with a new prompt reuses it
            prompt = [rng.randrange(vocab) for _ in range(rng.randrange(40, 160))]
            history[1], prompts[1], request[1] = list(prompt), list(prompt), "d0"
        active = sorted(history, reverse=reverse_rows)
        for s in active:
            tokens[s, : len(history[s])] = torch.tensor(history[s], dtype=torch.int32, device=device)
            total_len[s] = len(history[s])
            if known.get(s) != request[s]:
                known[s] = request[s]
                reference.reset(s, prompts[s])
        index.sync_requests([request[s] for s in active], active, [len(prompts[s]) for s in active], tokens)
        out = torch.full((len(active), k), -7, dtype=torch.int64, device=device)
        num_sampled = torch.ones(len(active), dtype=torch.int32, device=device)
        got = index.propose(tokens, total_len, torch.tensor(active, device=device), num_sampled, out).cpu()
        expected = reference.step(history, active)
        rows = out.cpu()
        for i, s in enumerate(active):
            if expected[s] is None:
                assert int(got[i]) == 0 and (rows[i] == -7).all(), (seed, step, s, rows[i])
            else:
                assert int(got[i]) == 1 and rows[i].tolist() == expected[s], (seed, step, s, rows[i], expected[s])
        trace.proposals.append(expected)
        if track_probes:
            trace.longest_probe = max(trace.longest_probe, _table_contents(index)[1])
        for s in sorted(history):  # accept a random prefix of the proposal, then one fresh token
            accepted = expected[s][: rng.randrange(0, k + 1)] if expected[s] else []
            history[s] = history[s] + accepted + [rng.randrange(vocab)]
    trace.stats = index.stats.cpu().tolist()
    trace.table = _table_contents(index)[0]
    assert trace.stats[STAT_INSERT_FAIL] == 0
    assert trace.stats[STAT_CLEARS] == reference.clears
    assert trace.stats[STAT_TRUNCATED] == reference.truncated
    assert int(index.count) == len(reference.table) == len(trace.table)
    return trace


def test_index_matches_the_reference_rule() -> None:
    checked = matched = 0
    for seed in range(6):
        trace = _run(seed, table_log2=18)
        assert trace.stats[STAT_CLEARS] == 0 and trace.stats[STAT_TRUNCATED] == 0
        checked += sum(len(step) for step in trace.proposals)
        matched += sum(p is not None for step in trace.proposals for p in step.values())
    assert matched > checked // 10


def test_index_clears_and_truncates_full_steps_and_keeps_matching_the_reference() -> None:
    """A 1,024-slot table: steps that would pass the limit clear it first, and the first step alone passes it."""
    clears = truncated = matched = 0
    for seed in range(3):
        trace = _run(seed, table_log2=10)
        clears += trace.stats[STAT_CLEARS]
        truncated += trace.stats[STAT_TRUNCATED]
        matched += sum(p is not None for step in trace.proposals for p in step.values())
    assert clears > 0 and truncated > 0 and matched > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_indexes_built_in_different_orders_agree_under_long_probe_chains(seed: int) -> None:
    """Concurrent inserts claim slots in an order that depends on row order and launch shape; at 95% load
    some keys sit more than 64 slots from home (where the former probe bound dropped them). Two indexes
    differing in both hold the same keys and values and propose the same drafts."""
    near_full: dict[str, Any] = {"load_limit": 0.95, "track_probes": True}
    first = _run(seed, table_log2=10, **near_full)
    second = _run(seed, table_log2=10, reverse_rows=True, insert_programs=1, insert_block=16, **near_full)
    assert max(first.longest_probe, second.longest_probe) > 64
    assert first.proposals == second.proposals
    assert first.table == second.table
    assert first.stats == second.stats


def test_one_hot_draft_distribution_covers_matched_rows_only() -> None:
    device = torch.device("cuda")
    k, vocab = 3, 5000
    index = SuffixIndex(4, k, device, table_log2=16)
    prompt = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4]
    tokens = torch.zeros(4, 64, dtype=torch.int32, device=device)
    tokens[0, : len(prompt)] = torch.tensor(prompt, device=device)
    tokens[2, :3] = torch.tensor([9, 8, 7], device=device)
    total_len = torch.tensor([len(prompt), 0, 3, 0], dtype=torch.int32, device=device)
    slots = [0, 2]
    index.sync_requests(["a", "b"], slots, [len(prompt) - 1, 3], tokens)
    out = torch.full((2, k), -1, dtype=torch.int64, device=device)
    idx = torch.tensor(slots, device=device)
    matched = index.propose(tokens, total_len, idx, torch.ones(2, dtype=torch.int32, device=device), out)
    assert matched.tolist() == [1, 0] and out[0].tolist() == [5, 6, 7]
    logits = torch.randn(4, k, vocab, device=device)
    before = logits.clone()
    index.write_onehot(logits, idx, out)
    expected = torch.full((k, vocab), -1.0e4, device=device)
    expected[torch.arange(k), out[0]] = 0.0
    assert torch.equal(logits[0], expected)
    assert torch.equal(logits[1:], before[1:])
    assert torch.softmax(logits[0], dim=-1)[torch.arange(k), out[0]].eq(1.0).all()
