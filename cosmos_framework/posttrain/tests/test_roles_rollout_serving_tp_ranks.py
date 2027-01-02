# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""@L0 @CPU: tensor-parallel ranks take a step's results from rank 0 (``serving.tp_ranks``)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.roles.rollout.serving import tp_ranks
from cosmos_framework.posttrain.roles.rollout.serving.tp_ranks import Exchange, propose_as_rank_0, sample_as_rank_0

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _not_reached(counts: torch.Tensor) -> torch.Tensor:
    raise AssertionError("the ranks do not look at their counts in a test of fewer than CHECK_EVERY steps")


def _pair(mode: str, sent: list[int] | None = None) -> tuple[Exchange, Exchange]:
    """Ranks 0 and 1 of one exchange, called in that order in each step; ``sent`` takes every message's length."""
    wire: dict[str, torch.Tensor] = {}

    def rank(index: int) -> Exchange:
        def broadcast(message: torch.Tensor) -> None:
            if sent is not None:
                sent.append(message.numel())
            if index == 0:
                wire["message"] = message.clone()
            else:
                message.copy_(wire["message"])

        return Exchange(
            "sampled",
            rank=index,
            mode=mode,
            max_rows=4,
            widths=(3, 1, 1),
            device="cpu",
            broadcast=broadcast,
            total=_not_reached,
            valid_by=1,
        )

    return rank(0), rank(1)


class _Group:
    """A stand-in for the tensor-parallel group's NCCL communicator among threads: like NCCL's, both collectives
    return on a rank only once every rank has entered them, so a rank that stopped alone would leave the others
    waiting (here: until the barrier's timeout fails the test)."""

    def __init__(self, ranks: int) -> None:
        self.enter = threading.Barrier(ranks, timeout=20)
        self.leave = threading.Barrier(ranks, timeout=20)
        self.message = torch.zeros(0)
        self.counts: list[torch.Tensor] = [torch.zeros(1, dtype=torch.int64) for _ in range(ranks)]

    def broadcast(self, rank: int) -> Callable[[torch.Tensor], None]:
        def call(message: torch.Tensor) -> None:
            if rank == 0:
                self.message = message.clone()
            self.enter.wait()
            if rank != 0:
                message.copy_(self.message)
            self.leave.wait()

        return call

    def total(self, rank: int) -> Callable[[torch.Tensor], torch.Tensor]:
        def call(counts: torch.Tensor) -> torch.Tensor:
            self.counts[rank] = counts.clone()
            self.enter.wait()
            summed = torch.stack(self.counts).sum(dim=0)
            self.leave.wait()
            return summed

        return call


def test_the_mode_is_the_configurations_or_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The service resolves one mode from ``runtime.engine_environment`` for every engine of every node."""
    assert tp_ranks.resolved_mode({}) == "off"
    assert tp_ranks.resolved_mode({}, "on") == "on"
    assert tp_ranks.resolved_mode({tp_ranks.ENVIRONMENT: "check"}, "on") == "check"
    with pytest.raises(ValueError, match="must be one of"):
        tp_ranks.resolved_mode({tp_ranks.ENVIRONMENT: "yes"})

    # A worker must reject an incompatible release before importing that release's runner.
    monkeypatch.setenv(tp_ranks.ENVIRONMENT, "check")
    monkeypatch.setattr(tp_ranks.importlib.metadata, "version", lambda _: "0.31.0")
    for install in (tp_ranks.install_when_built, tp_ranks.install):
        with pytest.raises(RuntimeError, match="found 0.31.0"):
            install()


def test_tensor_parallel_ranks_take_a_steps_results_from_rank_0() -> None:
    """Two ranks whose samplers disagree: what each holds after the exchange, in each mode, and the counts."""
    tokens_0, kept_0, rejected_0 = torch.tensor([[5, 6, 7], [8, 9, 1]]), torch.tensor([3, 2]), torch.tensor([0, 1])
    for mode, takes in (("on", True), ("check", True), ("observe", False)):
        first, second = _pair(mode)
        for step in range(3):
            # The other rank's sampler parts in the second step only: another token, and one draft fewer kept.
            parts = step == 1
            tokens_1 = tokens_0.clone()
            kept_1 = kept_0.clone()
            # Behind the tokens a sampler counts as sampled (the second request's third) a row holds leftovers:
            # another value there is no parting.
            tokens_1[1, 2] = 77
            if parts:
                tokens_1[1, 1], kept_1[1] = 4, 1
            first((tokens_0.clone(), kept_0.clone(), rejected_0.clone()), 2)
            own = (tokens_1, kept_1, rejected_0.clone())
            second(own, 2)
            assert torch.equal(own[0][:, :2], tokens_0[:, :2]) == (takes or not parts), (mode, step)
            assert torch.equal(own[1], kept_0) == (takes or not parts), (mode, step)
        assert first.report()["parted_steps"] == 0
        assert second.report() == {
            "rank": 1,
            "mode": mode,
            "steps": 3,
            "parted_steps": 0 if mode == "on" else 1,
            "shape_mismatches": 0,
        }
    # A part that the sampler does not return (no drafter: no rejected count) is left alone on every rank.
    first, second = _pair("on")
    first((tokens_0[:, :1].clone(), None, None), 2)
    own_tokens = torch.tensor([[1], [2]])
    second((own_tokens, None, None), 2)
    assert own_tokens.tolist() == [[5], [8]]
    # The sampler's counts are int32 where its tokens are int64: each part keeps its own type.
    first, second = _pair("on")
    first((tokens_0.clone(), kept_0.to(torch.int32), rejected_0.to(torch.int32)), 2)
    own_kept = torch.tensor([1, 1], dtype=torch.int32)
    second((tokens_0.clone(), own_kept, rejected_0.to(torch.int32)), 2)
    assert own_kept.dtype == torch.int32 and own_kept.tolist() == [3, 2]


def test_a_message_has_one_length_whatever_a_rank_holds() -> None:
    """The collective every rank enters in every step has the length fixed when the exchange was built: it does
    not follow the step's requests, a part's width, a part's absence, or a row count a rank computed."""
    sent: list[int] = []
    first, second = _pair("check", sent)
    tokens, kept, rejected = torch.tensor([[5, 6, 7], [8, 9, 1]]), torch.tensor([3, 2]), torch.tensor([0, 1])
    steps: list[tuple[tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...], int]] = [
        ((tokens.clone(), kept.clone(), rejected.clone()), (tokens.clone(), kept.clone(), rejected.clone()), 2),
        # another number of requests, a narrower block, parts the sampler does not return
        ((tokens[:1].clone(), kept[:1].clone(), rejected[:1].clone()),) * 2 + (1,),
        # Both ranks still enter the broadcast for an empty step, including the 1-D counts.
        ((tokens[:0], kept[:0], rejected[:0]),) * 2 + (0,),
        ((tokens[:, :1].clone(), None, None), (tokens[:, :1].clone(), None, None), 2),
        ((torch.zeros(4, 3, dtype=torch.int64), None, None), (torch.zeros(4, 3, dtype=torch.int64), None, None), 4),
        # a rank whose tensors have another row count, width or absence than the scheduler's step and rank 0's
        (
            (tokens.clone(), kept.clone(), rejected.clone()),
            (tokens[:1].clone(), kept[:1].clone(), rejected[:1].clone()),
            2,
        ),
        ((tokens.clone(), kept.clone(), rejected.clone()), (tokens[:, :2].clone(), kept.clone(), rejected.clone()), 2),
        ((tokens.clone(), kept.clone(), rejected.clone()), (tokens.clone(), kept.clone(), None), 2),
        (
            (torch.zeros(2, 5, dtype=torch.int64), kept.clone(), rejected.clone()),
            (tokens.clone(), kept.clone(), rejected.clone()),
            2,
        ),
    ]
    for parts_0, parts_1, rows in steps:
        first(parts_0, rows)
        second(parts_1, rows)
    assert sent == [1 + 4 * (3 + 1 + 1)] * (2 * len(steps))
    # The four steps in which a rank's shapes were not the other's are counted where they happened, not raised
    # by one rank alone: rank 1 in three of them, and rank 0 (a block wider than the message) in the last, which
    # rank 1 counts too because the message did not carry its shapes.
    assert first.report()["shape_mismatches"] == 1 and second.report()["shape_mismatches"] == 4
    # More requests than the engine schedules, or another number of parts, is the same on every rank: raised.
    with pytest.raises(RuntimeError, match="a step of 5 requests with 3 parts does not fit"):
        first((torch.zeros(5, 3, dtype=torch.int64), None, None), 5)
    with pytest.raises(RuntimeError, match="a step of 2 requests with 2 parts does not fit"):
        second((tokens.clone(), kept.clone()), 2)


def test_a_rank_of_another_shape_keeps_its_own_results() -> None:
    """A rank whose block has another shape than rank 0's never takes a block cut to its shape: it keeps its own
    values in that step, the step counts as a shape mismatch and not as a parting, and the next step is taken."""
    tokens_0, kept_0, rejected_0 = torch.tensor([[5, 6, 7], [8, 9, 1]]), torch.tensor([3, 2]), torch.tensor([0, 1])
    for mode in ("on", "check"):
        first, second = _pair(mode)
        narrower = (torch.tensor([[40, 41], [42, 43]]), torch.tensor([2, 2]), torch.tensor([0, 0]))
        first((tokens_0.clone(), kept_0.clone(), rejected_0.clone()), 2)
        second(narrower, 2)
        assert narrower[0].tolist() == [[40, 41], [42, 43]] and narrower[1].tolist() == [2, 2]
        assert narrower[2].tolist() == [0, 0]
        fewer_rows = (torch.tensor([[40, 41, 42]]), torch.tensor([2]), torch.tensor([0]))
        first((tokens_0.clone(), kept_0.clone(), rejected_0.clone()), 2)
        second(fewer_rows, 2)
        assert fewer_rows[0].tolist() == [[40, 41, 42]] and fewer_rows[1].tolist() == [2]
        # Rank 0's own block does not fit the message: the other rank keeps its own although its shapes are fine.
        fine = (torch.tensor([[40, 41, 42], [43, 44, 45]]), torch.tensor([3, 3]), torch.tensor([0, 0]))
        first((torch.zeros(2, 4, dtype=torch.int64), kept_0.clone(), rejected_0.clone()), 2)
        second(fine, 2)
        assert fine[0].tolist() == [[40, 41, 42], [43, 44, 45]] and fine[1].tolist() == [3, 3]
        own = (torch.tensor([[40, 41, 42], [43, 44, 45]]), torch.tensor([3, 3]), torch.tensor([0, 0]))
        first((tokens_0.clone(), kept_0.clone(), rejected_0.clone()), 2)
        second(own, 2)
        assert own[0][:, :2].tolist() == tokens_0[:, :2].tolist() and own[1].tolist() == kept_0.tolist()
        assert second.report() == {
            "rank": 1,
            "mode": mode,
            "steps": 4,
            "parted_steps": 0 if mode == "on" else 1,
            "shape_mismatches": 3,
        }


@pytest.mark.parametrize("faulty", [0, 2])
def test_every_rank_stops_in_the_same_step(monkeypatch: pytest.MonkeyPatch, faulty: int) -> None:
    """One rank whose block had another shape in one step: no rank stops alone (the others would wait in their
    next collective, and vLLM reads a step's reply from rank 0 only); at the next look every rank raises, in the
    same step. Without a mismatch the look passes on every rank."""
    monkeypatch.setattr(tp_ranks, "CHECK_EVERY", 8)
    ranks, steps = 4, 20
    for bad_step in (3, None):
        group = _Group(ranks)
        stopped: dict[int, tuple[int, str]] = {}
        failures: list[BaseException] = []

        def run(rank: int, group: _Group = group, bad_step: int | None = bad_step) -> None:
            exchange = Exchange(
                "drafted",
                rank=rank,
                mode="on",
                max_rows=4,
                widths=(3,),
                device="cpu",
                broadcast=group.broadcast(rank),
                total=group.total(rank),
            )
            try:
                for step in range(steps):
                    block = torch.full((2, 3), 10 * rank + step)
                    if rank == faulty and step == bad_step:
                        block = block[:, :2].clone()
                    try:
                        exchange((block,), 2)
                    except RuntimeError as error:
                        stopped[rank] = (step, str(error))
                        return
            except BaseException as error:  # noqa: BLE001 - a broken barrier: a rank was left waiting
                failures.append(error)

        threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in range(ranks)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert not failures and not any(thread.is_alive() for thread in threads), failures
        if bad_step is None:
            assert stopped == {}
            continue
        # The look after the mismatch is the eighth step (index 7): every rank stops there, none earlier.
        assert {rank: step for rank, (step, _) in stopped.items()} == dict.fromkeys(range(ranks), 7)
        # A narrower block of rank 0 fits its message, so rank 0 counts nothing: each other rank counts the step.
        counted = ranks - 1 if faulty == 0 else 1
        for rank, (_, message) in stopped.items():
            assert f"the ranks counted {counted} steps" in message and "every rank stops here" in message, message


def test_the_rows_of_a_step_are_the_schedulers() -> None:
    """Both wrappers hand the exchange ``input_batch.num_reqs``, whatever rows this rank's tensors have."""
    calls: list[tuple[str, tuple[int, ...], int | None, tuple[Any, ...], int]] = []

    def exchange_of(runner: Any, name: str, widths: tuple[int, ...], valid_by: int | None = None) -> Any:
        def exchange(parts: tuple[Any, ...], rows: int) -> None:
            calls.append((name, widths, valid_by, parts, rows))

        return exchange

    runner = SimpleNamespace(num_speculative_steps=3)
    batch = SimpleNamespace(num_reqs=2)
    drafts = torch.zeros(5, 3, dtype=torch.int64)  # a rank that drafted five rows for a step of two requests
    wrapped: list[Any] = []

    def propose(*args: Any, **kwargs: Any) -> torch.Tensor:
        return drafts

    take = propose_as_rank_0(propose, exchange_of, runner, 3)
    assert take(batch, "attention") is drafts and take(input_batch=batch, dummy_run=True) is drafts
    assert [(name, widths, rows) for name, widths, _, _, rows in calls] == [("drafted", (3,), 2)] * 2
    assert all(parts == (drafts,) for _, _, _, parts, _ in calls)

    calls.clear()
    sampler_output = SimpleNamespace(
        sampled_token_ids=torch.zeros(5, 4, dtype=torch.int64),
        num_sampled=torch.ones(5, dtype=torch.int32),
        num_rejected=None,
    )

    def sample(self: Any, hidden_states: Any, input_batch: Any, grammar_output: Any) -> tuple[Any, ...]:
        return (sampler_output, "logprobs")

    sampled = sample_as_rank_0(sample, exchange_of, wrapped.append)
    assert sampled(runner, "hidden", batch, None) == (sampler_output, "logprobs")
    assert wrapped == [runner]
    assert calls == [("sampled", (4, 1, 1), 1, (sampler_output.sampled_token_ids, sampler_output.num_sampled, None), 2)]
