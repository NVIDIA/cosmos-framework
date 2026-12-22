# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: routed FSDP lanes partition the batch and agree with a full-vocabulary reference."""

from __future__ import annotations

import copy

import pytest
import torch

from cosmos_framework.posttrain.algorithm.mopd.routing import TeacherRouter
from cosmos_framework.posttrain.roles.teacher import pool
from cosmos_framework.posttrain.roles.teacher.fsdp import FSDPTeacher
from cosmos_framework.posttrain.roles.teacher.pool import RoutedTeacher
from cosmos_framework.posttrain.tests.helpers.mopd_fsdp_lifecycle import TokenPacker, ToyLM, rows


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("payload", ["sampled", "topk"])
@torch.random.fork_rng(devices=[])
def test_lanes_partition_the_rows_in_lockstep_with_reference_signals(
    payload: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ToyLM(seed=0)
    batch = rows(["a", "a", "b", "a", "a", "a"])
    batch[-1].transitions[0].action = torch.empty(0, dtype=torch.long)  # [0] empty completion
    router = TeacherRouter(mode="metadata", key="domain", mapping=(("a", "a"), ("b", "b")))
    top_k = 5 if payload == "topk" else None
    shares, forwards = [], []
    for rank in (0, 1):
        monkeypatch.setattr(pool, "_rank_world", lambda rank=rank: (rank, 2))
        body = FSDPTeacher(model, TokenPacker(), payload=payload, top_k=top_k, dp_rank=rank, dp_world=2)
        teacher = RoutedTeacher(body, "a", router, payload=payload, top_k=top_k)
        calls: list[None] = []
        with model.register_forward_pre_hook(lambda *_, calls=calls: calls.append(None)):
            share = teacher.score(copy.deepcopy(batch))  # every lane process holds its own copy
        assert isinstance(share, list)
        shares.append(share)
        forwards.append(len(calls))

    merged = [row for share in shares for row in share]  # what the next consumer concatenates
    assert sorted(row.id for row in merged) == [row.id for row in batch]  # each row exactly once
    assert [row.id for row in shares[0] if router.assign(row) == "b"] == [batch[2].id]
    widths = [sum(router.assign(row) == "a" for row in share) for share in shares]
    assert min(widths) > 0
    assert forwards[0] == forwards[1] == max(widths)  # probes keep the lanes in lockstep
    for row in merged:
        item = row.transitions[0]
        signal = item.targets
        if router.assign(row) == "b" or not len(item.action):  # the empty completion has nothing to score
            assert signal is None
            continue
        ids = torch.cat((torch.tensor(item.obs.representations["prompt_ids"]), item.action))
        logprobs = model(ids[None])[0, -len(item.action) - 1 : -1].double().log_softmax(-1)  # [N,V]
        if top_k is None:
            expected = logprobs.gather(-1, item.action[:, None])[:, 0]
            torch.testing.assert_close(signal.sampled_logprobs.double(), expected, rtol=1e-5, atol=1e-5)
        else:
            top = logprobs.topk(top_k, dim=-1)
            assert torch.equal(signal.topk_ids, top.indices)
            torch.testing.assert_close(signal.topk_logprobs.double(), top.values, rtol=1e-5, atol=1e-5)


