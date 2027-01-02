# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Agent segment replay, loss normalization and training on sampled tokens only."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.algorithm import agent_grpo
from cosmos_framework.posttrain.algorithm.agent_grpo import make_recorded_objective
from cosmos_framework.posttrain.algorithm.primitives import selected_logprobs
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
from cosmos_framework.posttrain.algorithm.primitives.selected_logprobs import target_logprobs
from cosmos_framework.posttrain.data.packer.agent_episode import EPISODE_TRAINED_TOKENS, UPDATE_ROW_WEIGHT, load_segment
from cosmos_framework.posttrain.data.packer.recorded import pack_recorded_batch
from cosmos_framework.posttrain.roles.trainer import LLMTrainer
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY
from cosmos_framework.posttrain.tests.helpers.agent_grpo import VOCAB, ToyPolicy
from cosmos_framework.posttrain.tests.helpers.agent_grpo import recorded_rows as _rows
from cosmos_framework.posttrain.utils.report import merge_training_metric_window
from cosmos_framework.posttrain.workers.token_batching import token_batch_plan

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

CONFIG = SimpleNamespace(
    loss_type="prompt-mean-token-mean",
    kl_beta=0.0,
    temperature=1.0,
    use_rollout_logprobs_for_loss=True,
    epsilon_low=0.2,
    epsilon_high=0.2,
    lower_bound_ratio=0.0,
)


def _window(model: ToyPolicy, rows: list, temperature: float = 1.0) -> torch.Tensor:
    """The trainer's accumulated window: Σ (loss · weight) / Σ weight, one row per call."""
    objective = make_recorded_objective(SimpleNamespace(**{**vars(CONFIG), "temperature": temperature}))
    numerators, weights = [], []
    for row in rows:
        loss, metrics = objective(model, [row])
        numerators.append(loss * metrics[OBJECTIVE_WEIGHT_SUM])
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
    return torch.stack(numerators).sum() / sum(weights)


def _reference(model: ToyPolicy, rows: list, temperature: float = 1.0) -> torch.Tensor:
    """(1/P) Σ_p Σ_{k,s,t} m ℓ / M_p from full-sequence logits at ``temperature``, written out independently."""
    by_prompt: dict[str, list[torch.Tensor]] = {}
    for row in rows:
        (transition,) = row.transitions
        sequence = load_segment(transition.recorded)
        logp = torch.log_softmax(model.full_logits(sequence.token_ids) / temperature, dim=-1)  # [L,V]
        sampled = sequence.loss_mask.nonzero().squeeze(-1)  # positions of sampled tokens
        current = logp[sampled - 1, sequence.token_ids[sampled]]  # [N]
        ratio = torch.exp(current - sequence.logprobs)
        advantage = transition.advantage
        token_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
        by_prompt.setdefault(row.group_id, []).append(token_loss)
    return sum(torch.cat(losses).mean() for losses in by_prompt.values()) / len(by_prompt)


def test_window_loss_and_gradient_are_prompt_mean_token_mean(tmp_path: Path) -> None:
    # Task A's episodes are segmented differently; task B's are not: prompts still weigh the same.
    rows = _rows(tmp_path, {"A": [(True, 1.0), (False, 0.0)], "B": [(False, 0.0), (False, 1.0)]})
    model = ToyPolicy()
    window = _window(model, rows)
    window.backward()
    replay_grads = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad()
    reference = _reference(model, rows)
    reference.backward()
    assert float(window) == pytest.approx(float(reference), rel=1e-5)
    for replay, direct in zip(replay_grads, (parameter.grad for parameter in model.parameters()), strict=True):
        torch.testing.assert_close(replay, direct, rtol=1e-5, atol=1e-7)
    # Only the predicting positions of sampled tokens reached the head: 3+4 per episode, one forward per segment.
    assert len(model.calls) == len(rows) == 5


def test_segmentation_does_not_change_the_loss(tmp_path: Path) -> None:
    model = ToyPolicy()
    whole = _window(model, _rows(tmp_path / "whole", {"A": [(False, 1.0), (False, 0.0)]}))
    split = _window(model, _rows(tmp_path / "split", {"A": [(True, 1.0), (True, 0.0)]}))
    assert float(whole) == pytest.approx(float(split), rel=1e-6)
    # Reverse control: a per-segment mean would weigh the split episode's 3- and 4-token segments equally.
    rows = _rows(tmp_path / "control", {"A": [(True, 1.0), (True, 0.0)]})
    objective = make_recorded_objective(CONFIG)
    per_segment = []
    for row in rows:
        loss, metrics = objective(model, [row])
        per_segment.append(loss * metrics[OBJECTIVE_WEIGHT_SUM] / metrics["agent_tokens"])
    assert float(torch.stack(per_segment).mean()) != pytest.approx(float(split), rel=1e-3)


def test_a_probe_chunk_forwards_with_zero_weight(tmp_path: Path) -> None:
    model = ToyPolicy()
    loss, metrics = make_recorded_objective(CONFIG)(model, [])
    loss.backward()
    assert float(loss) == 0.0 and metrics[OBJECTIVE_WEIGHT_SUM] == 0.0 and metrics["agent_tokens"] == 0
    assert model.calls == [(1, 2)]
    assert all(float(parameter.grad.abs().sum()) == 0.0 for parameter in model.parameters())


def test_rows_without_their_prompt_weight_are_refused(tmp_path: Path) -> None:
    rows = _rows(tmp_path, {"A": [(False, 1.0), (False, 0.0)]})
    rows[0].transitions[0].algo_extra["agent_prompt_trained_tokens"] = 3
    with pytest.raises(ValueError, match="M_p 3 is below its own trained tokens"):
        make_recorded_objective(CONFIG)(ToyPolicy(), [rows[0]])
    # A KL objective scores its frozen reference, which build_trainer attaches; unattached it refuses to run.
    anchored = make_recorded_objective(SimpleNamespace(**{**vars(CONFIG), "kl_beta": 0.1}))
    assert anchored.reference_scorer is not None and not anchored.reference_scorer.attached
    assert make_recorded_objective(CONFIG).reference_scorer is None
    with pytest.raises(RuntimeError, match="no frozen reference is attached"):
        anchored(ToyPolicy(), [rows[1]])


def test_chunked_target_logprobs_equal_the_whole_log_softmax(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(selected_logprobs, "LOGPROB_CHUNK_POSITIONS", 3)  # 7 positions: chunks of 3, 3, 1
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(7, VOCAB, generator=generator, dtype=torch.bfloat16, requires_grad=True)  # [K,V]
    targets = torch.randint(0, VOCAB, (7,), generator=generator)  # [K]
    weights = torch.randn(7, generator=generator)  # [K]
    chunked = target_logprobs(logits, targets, 1.0)
    (chunked * weights).sum().backward()
    chunked_grad = logits.grad.clone()
    logits.grad = None
    whole = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    (whole * weights).sum().backward()
    assert chunked.dtype == torch.float32
    torch.testing.assert_close(chunked, whole)
    torch.testing.assert_close(chunked_grad, logits.grad)


@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.3])
def test_chunked_target_logprobs_are_the_tempered_log_softmax(
    monkeypatch: pytest.MonkeyPatch, temperature: float
) -> None:
    monkeypatch.setattr(selected_logprobs, "LOGPROB_CHUNK_POSITIONS", 3)  # 7 positions: chunks of 3, 3, 1
    generator = torch.Generator().manual_seed(2)
    logits = torch.randn(7, VOCAB, generator=generator, dtype=torch.bfloat16, requires_grad=True)  # [K,V]
    targets = torch.randint(0, VOCAB, (7,), generator=generator)  # [K]
    weights = torch.randn(7, generator=generator)  # [K]
    chunked = target_logprobs(logits, targets, temperature)  # [K]
    (chunked * weights).sum().backward()
    chunked_grad = logits.grad.clone()
    logits.grad = None
    # float64 reference: log p_T(y) = z_y / T - logsumexp(z / T).
    scaled = logits.double() / temperature  # [K,V]
    reference = scaled.gather(-1, targets[:, None]).squeeze(-1) - torch.logsumexp(scaled, dim=-1)  # [K]
    (reference * weights.double()).sum().backward()
    torch.testing.assert_close(chunked, reference.float(), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(chunked_grad, logits.grad, rtol=1e-2, atol=1e-3)  # bf16 gradients
    if temperature != 1.0:
        assert not torch.allclose(chunked, target_logprobs(logits, targets, 1.0), atol=1e-3)


@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.3])
def test_rows_score_at_their_sampling_temperature(tmp_path: Path, temperature: float) -> None:
    """Rows recorded with the policy's own processed logprobs at T are on-policy at T: no train/rollout gap, ratio
    1, and the window loss and gradient are the tempered reference's."""
    model = ToyPolicy()
    layout = {"A": [(True, 1.0), (False, 0.0)], "B": [(False, 0.0), (False, 1.0)]}
    rows = _rows(tmp_path, layout, temperature=temperature, behavior=model)
    objective = make_recorded_objective(SimpleNamespace(**{**vars(CONFIG), "temperature": temperature}))
    assert objective.identity == {
        "agent_actions": "root_chain_v2",
        "temperature": temperature,
        "logprobs_mode": "processed_logprobs",
    }
    for row in rows:
        _, metrics = objective(model, [row])
        assert metrics["agent_train_rollout_logprob_abs_diff"] < 1e-6 and metrics["agent_ratio_absdev"] < 1e-6
    window = _window(model, rows, temperature)
    window.backward()
    replay_grads = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad()
    reference = _reference(model, rows, temperature)
    reference.backward()
    assert float(window) == pytest.approx(float(reference), rel=1e-5)
    for replay, direct in zip(replay_grads, (parameter.grad for parameter in model.parameters()), strict=True):
        torch.testing.assert_close(replay, direct, rtol=1e-5, atol=1e-7)
    if temperature != 1.0:
        # Scored as raw temperature-1 logprobs, the same on-policy rows show a train/rollout gap.
        _, raw = make_recorded_objective(CONFIG)(model, [rows[0]])
        assert raw["agent_train_rollout_logprob_abs_diff"] > 1e-2


@pytest.mark.parametrize("temperature", [0.0, 0.005, float("nan")])
def test_an_unusable_temperature_is_refused(temperature: float) -> None:
    with pytest.raises(ValueError, match="sampling temperature >= 0.01"):
        make_recorded_objective(SimpleNamespace(**{**vars(CONFIG), "temperature": temperature}))


class PinRecordingPolicy(ToyPolicy):
    """`ToyPolicy` that records the routing each prepared batch carries (None when none) and the batch's keys."""

    def __init__(self) -> None:
        super().__init__()
        self.pins: list[torch.Tensor | None] = []
        self.keys: list[set[str]] = []

    def prepare_policy_batch(self, batch: dict) -> dict:
        self.pins.append(batch.get(FORWARD_REPLAY_BATCH_KEY))
        self.keys.append(set(batch))
        return super().prepare_policy_batch(
            {key: value for key, value in batch.items() if key != FORWARD_REPLAY_BATCH_KEY}
        )


def test_routing_replay_pins_each_row_to_its_recorded_routing(tmp_path: Path) -> None:
    rows = _rows(tmp_path, {"A": [(True, 1.0), (True, 0.0)]}, routing=(2, 3))
    replay = make_recorded_objective(SimpleNamespace(**vars(CONFIG), routing_replay="rollout"))
    plain = make_recorded_objective(CONFIG)
    model = PinRecordingPolicy()
    for row in rows:
        pinned_loss, _ = replay(model, [row])
        pin = model.pins[-1]  # [1,T,blocks,top_k]
        sequence = load_segment(row.transitions[0].recorded, routing=True)
        # Every recorded position [0, T-1) replays (miles' R3): the batch selects no rows.
        assert model.keys[-1] == {"input_ids", "logits_to_keep", "attention_mask", FORWARD_REPLAY_BATCH_KEY}
        assert tuple(pin.shape) == (1, len(sequence.token_ids), 2, 3)
        assert pin[0, :-1].tolist() == sequence.routing.tolist()
        # Context positions (whose forward predicts no sampled token) are pinned too.
        context = (sequence.loss_mask[1:] == 0).nonzero().squeeze(-1)  # [C]
        assert context.numel() > 0
        assert pin[0, context].tolist() == sequence.routing[context].tolist()
        # The last position takes miles' first padding selection, (0 * K + arange(K)) % E.
        experts, top_k = 256, 3
        assert pin[0, -1].tolist() == [[(0 * top_k + k) % experts for k in range(top_k)]] * 2
        plain_loss, _ = plain(model, [row])
        assert model.pins[-1] is None and float(pinned_loss) == float(plain_loss)
    assert "routing_replay_rows" not in replay.identity and "routing_replay_rows" not in plain.identity
    replay(model, [])  # a probe chunk replays nothing
    assert model.pins[-1] is None


# miles (radixark/miles 2beab27e) train/train_rollout_logprob_abs_diff over the agent GRPO window.
ABS_DIFF = "train/train_rollout_logprob_abs_diff"
LAYOUT = {"A": [(True, 1.0), (False, 0.0)], "B": [(True, 0.0), (True, 1.0)]}


def _scored_window(
    config: SimpleNamespace, chunks: list[list], *, staged: bool
) -> tuple[dict[str, float], list[torch.Tensor], list[torch.Tensor]]:
    """One weighted optimizer update, with natural frozen reference and per-document policy replay."""
    model, reference = PinRecordingPolicy(), PinRecordingPolicy()
    with torch.no_grad():
        reference.head.weight.mul_(1.5)
    objective = make_recorded_objective(config, precompute_reference=staged)
    objective.reference_scorer.attach(reference)
    window = objective.reference_window
    if window is not None:
        window.begin()
        for chunk in chunks:
            window.record(chunk)
        window.begin_replay(len(chunks))
    reports, parts, weights = [], [], []
    for chunk in chunks:
        loss, metrics = objective(model, chunk)
        reports.append(objective.adapt_metrics(metrics, "train"))
        parts.append(loss * metrics[OBJECTIVE_WEIGHT_SUM])
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
        if chunk:
            # Each document, including a non-final one, has its own unrecorded last position.
            routes = [load_segment(row.transitions[0].recorded, routing=True).routing for row in chunk]
            pin = model.pins[-1]
            assert pin is not None
            offset = 0
            for route in routes:
                assert route is not None
                torch.testing.assert_close(pin[0, offset : offset + len(route)], route)
                offset += len(route) + 1
                assert pin[0, offset - 1].tolist() == [list(range(route.shape[-1]))] * route.shape[1]
            assert offset == pin.shape[1]
    if window is not None:
        window.finish()
    assert len(model.calls) == len(reference.calls) == len(chunks)
    assert all(pin is None for pin in reference.pins)
    (torch.stack(parts).sum() / sum(weights)).backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    result = merge_training_metric_window(
        reports, max_keys=objective.metric_max_keys("train"), weighted_mean_by=objective.metric_weight_map("train")
    )
    return result, gradients, [p.detach() for p in model.parameters()]


@pytest.mark.parametrize(
    ("level", "loss_type"),
    [
        ("token", "prompt-mean-token-mean"),
        ("sequence", "seq-mean-token-mean"),
        ("token", "token-mean"),
        ("sequence", "token-mean"),
    ],
)
def test_packed_agent_window_matches_recorded_replay(tmp_path: Path, level: str, loss_type: str) -> None:
    """Mix opposite advantages, unequal counts and episode splits, with off-policy ratios and a KL probe."""
    behavior = ToyPolicy()
    with torch.no_grad():
        behavior.head.weight.mul_(0.5)
    rows = _rows(tmp_path, LAYOUT, distinct=True, behavior=behavior, routing=(2, 3))
    for row in rows:
        (transition,) = row.transitions
        # Four retained episodes in a batch of five, with different numbers of segments.
        transition.algo_extra[UPDATE_ROW_WEIGHT] = (
            1.25 * transition.recorded.trained_tokens / transition.algo_extra[EPISODE_TRAINED_TOKENS]
        )
    options = {
        **vars(CONFIG),
        "routing_replay": "rollout",
        "loss_type": loss_type,
        "importance_sampling_level": level,
        "kl_beta": 0.05,
        "epsilon_low": 0.02,
        "epsilon_high": 0.02,
    }
    baseline, grads, params = _scored_window(SimpleNamespace(**options), [[row] for row in rows], staged=False)
    assert baseline["train/ratio_absdev"] > 0 and baseline["train/kl_mean"] > 0
    assert sum(float(g.abs().sum()) for g in grads) > 0
    budget = 23
    packed = SimpleNamespace(**options, train_order="token_pack", sequence_packing=True, train_token_budget=budget)
    for strategy in ("long_short", "ffd"):
        (plan,) = token_batch_plan(rows, 1, 1, budget, strategy=strategy)
        chunks = [micro[0] for micro in plan]
        assert len(chunks) < len(rows)
        for staged in (False, True):
            metrics, gradients, updated = _scored_window(packed, [*chunks, []], staged=staged)
            assert metrics == pytest.approx(baseline, rel=1e-5, abs=1e-7)
            torch.testing.assert_close(gradients, grads, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(updated, params, rtol=1e-5, atol=1e-7)


def test_packed_reference_rejects_wrong_order_and_cross_document_targets(tmp_path: Path) -> None:
    rows = _rows(tmp_path, {"A": [(False, 1.0), (False, 0.0)]}, distinct=True)
    options = {**vars(CONFIG), "kl_beta": 0.1, "train_order": "token_pack", "sequence_packing": True}
    objective = make_recorded_objective(SimpleNamespace(**options, train_token_budget=22), precompute_reference=True)
    objective.reference_scorer.attach(ToyPolicy())
    window = objective.reference_window
    assert window is not None
    window.begin()
    window.record(rows)
    window.begin_replay(1)
    with pytest.raises(RuntimeError, match="reference replay row mismatch"):
        window.take(rows[::-1])
    assert window.take(rows) is not None
    window.finish()
    with pytest.raises(ValueError, match="inside its own document"):
        pack_recorded_batch([torch.tensor([[3, 4]]), torch.tensor([[5, 6]])], [torch.tensor([1]), torch.tensor([0])])
    small = make_recorded_objective(SimpleNamespace(**options, train_token_budget=10))
    small.reference_scorer.attach(ToyPolicy())
    with pytest.raises(ValueError, match="exceeds train_token_budget"):
        small(ToyPolicy(), rows)
    assert torch.isfinite(small(ToyPolicy(), rows[:1])[0])  # An oversized singleton remains intact.


def _instrument(set_attr: Any) -> tuple[list, list]:
    """Wrap the objective's row loading and policy scoring (``set_attr(module, name, value)``): every 2nd of 3 rows
    loses two trained tokens from its loss mask (an excluded span), every 3rd records a nan and a -inf logprob. Returns
    the loaded sequences and the policy's scored log-probabilities, in call order."""
    sequences: list = []
    currents: list = []
    order: dict[int, int] = {}
    real_load, real_kept = agent_grpo.load_segment, agent_grpo._kept_logprobs

    def load(segment: Any, *, routing: bool = False) -> Any:
        sequence = real_load(segment, routing=routing)
        index = order.setdefault(id(segment), len(order))
        mask, logprobs = sequence.loss_mask.clone(), sequence.logprobs.clone()  # [L], [N]
        trained = mask.nonzero().squeeze(-1)  # [N]
        if index % 3 == 1:
            keep = torch.ones(trained.numel(), dtype=torch.bool)  # [N]
            keep[1:3] = False
            mask[trained[~keep]] = False
            logprobs = logprobs[keep]
        elif index % 3 == 2:
            logprobs[0], logprobs[-1] = float("nan"), float("-inf")
        sequences.append(dataclasses.replace(sequence, loss_mask=mask, logprobs=logprobs))
        return sequences[-1]

    def kept(
        model: Any, batch: dict, targets: torch.Tensor, temperature: float, label: str, *, probe: bool
    ) -> torch.Tensor:
        scored = real_kept(model, batch, targets, temperature, label, probe=probe)
        if label == "policy":
            currents.append(scored.detach().clone())
        return scored

    set_attr(agent_grpo, "load_segment", load)
    set_attr(agent_grpo, "_kept_logprobs", kept)
    return sequences, currents


def _miles_reference(micro_batches: list[list[tuple[list[float], list[float]]]]) -> float:
    """miles' value, structured as miles computes it: per micro-batch ``values = [samples, Σ_i Σ_t m·san|Δ| /
    max(Σm, 1)]`` (``get_sum_of_sample_mean``), summed over micro-batches and ranks (``aggregate_train_losses``), then
    ``values[1] / values[0]``. Every scored position is a loss-mask token (m = 1)."""
    total = torch.zeros(2, dtype=torch.float64)  # [2]
    for micro in micro_batches:
        values = torch.zeros(2, dtype=torch.float64)  # [2]
        for current, recorded in micro:
            mask = torch.ones(len(current), dtype=torch.float64)  # [N]
            delta = (torch.tensor(current, dtype=torch.float32) - torch.tensor(recorded, dtype=torch.float32)).abs()
            delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0).double()  # [N]
            values += torch.stack(
                [torch.tensor(1.0, dtype=torch.float64), (mask * delta).sum() / mask.sum().clamp_min(1)]
            )
        total += values
    return float(total[1] / total[0])


def _abs_diff_config(loss_type: str, rows: list) -> SimpleNamespace:
    config = {**vars(CONFIG), "loss_type": loss_type, "use_rollout_logprobs_for_loss": False}
    if loss_type == "seq-mean-token-mean":
        config["trajectory_selection"] = "longest"
        for row in rows:  # three filtered episodes trained no row: B = R + 3
            row.transitions[0].algo_extra[UPDATE_ROW_WEIGHT] = (len(rows) + 3) / len(rows)
    return SimpleNamespace(**config)


@pytest.mark.parametrize("loss_type", ["prompt-mean-token-mean", "seq-mean-token-mean"])
def test_the_train_rollout_gap_is_miles_train_rollout_logprob_abs_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loss_type: str
) -> None:
    """Each trained row's token mean of |train - rollout| (a non-finite difference counts 0 and stays in the count),
    averaged over the trained rows R: not over tokens, and not over the update's B episodes."""
    rows = _rows(tmp_path, LAYOUT, distinct=True)
    objective = make_recorded_objective(_abs_diff_config(loss_type, rows))
    sequences, currents = _instrument(monkeypatch.setattr)
    model = ToyPolicy()
    reports, micro_batches = [], []
    for chunk in [*([row] for row in rows), []]:  # one row per micro-batch, then a probe
        _, metrics = objective(model, chunk)
        reports.append(objective.adapt_metrics(metrics, "train"))
        micro_batches.append([(currents[-1].tolist(), sequences[-1].logprobs.tolist())] if chunk else [])
    merged = merge_training_metric_window(
        reports, max_keys=objective.metric_max_keys("train"), weighted_mean_by=objective.metric_weight_map("train")
    )
    assert not any(key.startswith("train/logprob_gap") for key in merged)
    assert merged[ABS_DIFF] == pytest.approx(_miles_reference(micro_batches), rel=1e-6)
    # The rows carry what the metric must handle: unequal lengths, an excluded span, non-finite recorded logprobs.
    assert len({int(sequence.loss_mask.sum()) for sequence in sequences}) > 2
    assert any(not torch.isfinite(sequence.logprobs).all() for sequence in sequences)


def _abs_diff_rank_worker(
    rank: int, world_size: int, rendezvous_path: str, output_queue: Any, chunks_by_rank: list
) -> None:
    import traceback

    import torch.distributed as dist

    from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group

    try:
        init_gloo_process_group(rank, world_size, rendezvous_path, timeout_seconds=60.0)
        sequences, currents = _instrument(setattr)
        objective = make_recorded_objective(_abs_diff_config("prompt-mean-token-mean", []))
        model = ToyPolicy()
        trainer = LLMTrainer(model, objective, torch.optim.SGD(model.parameters(), lr=0.1))
        reports, pairs = [], []
        for chunk in chunks_by_rank[rank]:
            _, metrics = objective(model, chunk)
            reports.append(trainer._reduce_metrics(metrics))
            if chunk:
                pairs.append((currents[-1].tolist(), sequences[-1].logprobs.tolist()))
        merged = merge_training_metric_window(
            reports,
            max_keys=trainer.training_metric_max_keys(),
            weighted_mean_by=trainer.training_metric_weight_map(),
        )
        output_queue.put((rank, {"value": merged[ABS_DIFF], "pairs": pairs}))
    except BaseException:  # noqa: BLE001 -- the parent must receive a traceback instead of hanging
        output_queue.put((rank, {"worker_error": traceback.format_exc()}))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_the_train_rollout_gap_reduces_across_ranks_as_miles_does(tmp_path: Path) -> None:
    """Two Gloo ranks, each several micro-batches, one of them a probe: the trainer's cross-rank reduction and the
    window merge give miles' value, its per-rank sums all-reduced (SUM over DP) before the division."""
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    rows = _rows(tmp_path, LAYOUT, distinct=True)
    chunks_by_rank = [[[row] for row in rows[:3]], [*([row] for row in rows[3:5]), []]]
    results = run_spawned_ranks(
        _abs_diff_rank_worker,
        world_size=2,
        rendezvous_path=tmp_path / "abs-diff.rendezvous",
        args=(chunks_by_rank,),
        timeout_seconds=180.0,
        context="train/rollout abs diff reduction",
    )
    reference = _miles_reference([[pair] for rank in (0, 1) for pair in results[rank]["pairs"]])
    for rank, result in results.items():
        assert result["value"] == pytest.approx(reference, rel=1e-6), rank


def test_agent_grpo_refuses_a_bound_group_without_row_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = ToyPolicy()
    monkeypatch.setattr(policy, "_cosmos_cp_group", object(), raising=False)
    with pytest.raises(NotImplementedError, match="ContextParallelRowPolicy"):
        make_recorded_objective(CONFIG)(policy, [])
    assert not policy.calls


def _context_parallel_worker(rank: int, world_size: int, rendezvous_path: str, output_queue: Any, rows: str) -> None:
    """Each window twice on every rank: on a toy policy without CP, and on one whose CP group is the world."""
    import traceback

    import torch.distributed as dist

    from cosmos_framework.posttrain.tests.helpers.agent_grpo import ContextParallelToyPolicy
    from cosmos_framework.posttrain.tests.helpers.distributed import init_gloo_process_group

    try:
        torch.set_num_threads(1)
        init_gloo_process_group(rank, world_size, rendezvous_path, timeout_seconds=120.0)
        loaded = torch.load(rows, weights_only=False)
        result: dict[str, Any] = {}
        for loss_type in ("seq-mean-token-mean", "prompt-mean-token-mean", "token-mean"):
            config = SimpleNamespace(
                **{**vars(CONFIG), "loss_type": loss_type, "trajectory_selection": "longest"},
                importance_sampling_level="sequence",
            )
            runs = {}
            for label, group in (("whole", None), ("split", dist.group.WORLD), ("packed", dist.group.WORLD)):
                model = ContextParallelToyPolicy(group)
                chunks = [[row] for row in loaded]
                if label == "packed":
                    config = SimpleNamespace(
                        **vars(config), sequence_packing=True, train_order="token_pack", train_token_budget=24
                    )
                    chunks = [loaded[:2], loaded[2:4], loaded[4:]]
                objective = make_recorded_objective(config)
                numerators, weights, tokens, reported = [], [], 0.0, 0.0
                for chunk in chunks:
                    loss, metrics = objective(model, chunk)
                    numerators.append(loss * metrics[OBJECTIVE_WEIGHT_SUM])
                    weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
                    tokens += metrics["agent_tokens"]
                    reported += metrics["agent_loss"] * metrics[OBJECTIVE_WEIGHT_SUM]  # train/loss's weighted mean
                window = torch.stack(numerators).sum() / sum(weights)  # the trainer's accumulated window
                window.backward()
                gradients = []
                for parameter in model.parameters():
                    gradient = parameter.grad.clone()
                    dist.all_reduce(gradient)
                    gradients.append(gradient / world_size)  # FSDP averages over every rank
                runs[label] = (reported / sum(weights), gradients, tokens)
            whole_loss, whole_grads, whole_tokens = runs["whole"]
            for label in ("split", "packed"):
                split_loss, split_grads, split_tokens = runs[label]
                assert split_loss == pytest.approx(whole_loss, rel=1e-6, abs=1e-7), (loss_type, split_loss, whole_loss)
                for split, whole in zip(split_grads, whole_grads, strict=True):
                    torch.testing.assert_close(split, whole, rtol=1e-5, atol=1e-7)
                assert split_tokens == pytest.approx(whole_tokens / world_size)
            result[loss_type] = whole_loss
        output_queue.put((rank, result))
    except Exception:  # noqa: BLE001 - report the traceback across the process boundary
        output_queue.put((rank, {"worker_error": traceback.format_exc()}))


@pytest.mark.parametrize("world_size", [2, 4])
def test_a_context_parallel_group_applies_each_rows_gradient_once(tmp_path: Path, world_size: int) -> None:
    """The ranks of a CP group score whole rows; counting 1/cp of each row's mass, their averaged gradients are the
    unsplit policy's, across reductions and with GSPO's sequence ratio off its on-policy value."""
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    layout = {"A": [(True, 1.0), (False, 0.0)], "B": [(False, 0.0), (False, 1.0)]}
    behavior = ToyPolicy()
    with torch.no_grad():
        behavior.head.weight.mul_(0.9)  # recorded logprobs off the scored policy's: the sequence ratio is not 1
    rows = _rows(tmp_path, layout, behavior=behavior, distinct=True)
    for row in rows:  # seq-mean-token-mean's B / R: four episodes over the update's rows
        row.transitions[0].algo_extra[UPDATE_ROW_WEIGHT] = 4 / len(rows)
    path = tmp_path / "rows.pt"
    torch.save(rows, path)
    results = run_spawned_ranks(
        _context_parallel_worker,
        world_size=world_size,
        rendezvous_path=tmp_path / "rendezvous",
        args=(str(path),),
        timeout_seconds=120.0,
        context=f"CP{world_size} agent rows",
    )
    assert len({json.dumps(result, sort_keys=True) for result in results.values()}) == 1


def test_the_behavior_weight_truncates_or_masks_pi_old_over_mu() -> None:
    from cosmos_framework.posttrain.algorithm.primitives.policy_gradient import behavior_weight

    old_logprob = torch.zeros(4)
    rollout_logprob = torch.log(torch.tensor([0.25, 1.0, 4.0, 1e-30]))  # r = 4, 1, 0.25, 1e30
    stats: dict = {}
    tis = behavior_weight(old_logprob, rollout_logprob, "tis", tis_clip=2.0, mis_low=0.5, mis_high=2.0, stats=stats)
    torch.testing.assert_close(tis, torch.tensor([2.0, 1.0, 0.25, 2.0]))
    assert stats["behavior_truncated_count"] == 2 and stats["behavior_weight_max"] == 2.0
    mis = behavior_weight(old_logprob, rollout_logprob, "mis", tis_clip=2.0, mis_low=0.5, mis_high=2.0, stats=stats)
    torch.testing.assert_close(mis, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    assert stats["behavior_masked_count"] == 3


@pytest.mark.parametrize("mode", ["tis", "mis"])
def test_behavior_correction_weights_each_token_over_the_same_denominator(tmp_path: Path, mode: str) -> None:
    """Decoupled PPO: pi_old is the current policy (ratio 1), each sampled token's term is multiplied by the truncated
    pi_old / mu, gradients flow through pi_theta only, and the prompt-mean-token-mean denominators do not change."""
    # mu: a stale copy of the policy samples distinct episodes, so ratios spread around 1 and no gradient cancels.
    stale = ToyPolicy()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in stale.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.3)
    rows = _rows(tmp_path, LAYOUT, distinct=True, behavior=stale)
    model = ToyPolicy()
    sequences = [load_segment(row.transitions[0].recorded) for row in rows]
    ratios = []
    for sequence in sequences:
        logp = torch.log_softmax(model.full_logits(sequence.token_ids), dim=-1)
        sampled = sequence.loss_mask.nonzero().squeeze(-1)
        ratios.append(torch.exp(logp[sampled - 1, sequence.token_ids[sampled]].detach() - sequence.logprobs))
    every = torch.cat(ratios)
    clip = float(every.median())  # some tokens on each side of every threshold
    low, high = min(float(every.quantile(0.25)), 1.0), max(float(every.quantile(0.75)), 1.0)

    def weight(ratio: torch.Tensor) -> torch.Tensor:
        if mode == "tis":
            return ratio.clamp(max=clip)
        return torch.where((ratio < low) | (ratio > high), torch.zeros_like(ratio), ratio)

    config = SimpleNamespace(
        **{**vars(CONFIG), "use_rollout_logprobs_for_loss": False},
        behavior_correction=SimpleNamespace(mode=mode, tis_clip=clip, mis_low=low, mis_high=high),
    )
    objective = make_recorded_objective(config)
    numerators, weights, reports = [], [], []
    for row in rows:
        loss, metrics = objective(model, [row])
        numerators.append(loss * metrics[OBJECTIVE_WEIGHT_SUM])
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
        reports.append(objective.adapt_metrics(metrics, "train"))
    window = torch.stack(numerators).sum() / sum(weights)
    window.backward()
    replay_grads = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad()

    by_prompt: dict[str, list[torch.Tensor]] = {}
    for row, sequence, ratio in zip(rows, sequences, ratios, strict=True):
        logp = torch.log_softmax(model.full_logits(sequence.token_ids), dim=-1)
        sampled = sequence.loss_mask.nonzero().squeeze(-1)
        current = logp[sampled - 1, sequence.token_ids[sampled]]
        token_loss = -torch.exp(current - current.detach()) * row.transitions[0].advantage * weight(ratio)
        by_prompt.setdefault(row.group_id, []).append(token_loss)
    reference = sum(torch.cat(losses).mean() for losses in by_prompt.values()) / len(by_prompt)
    reference.backward()
    assert float(window) == pytest.approx(float(reference), rel=1e-5, abs=1e-6)
    for replay, direct in zip(replay_grads, (parameter.grad for parameter in model.parameters()), strict=True):
        torch.testing.assert_close(replay, direct, rtol=1e-5, atol=1e-7)

    merged = merge_training_metric_window(
        reports, max_keys=objective.metric_max_keys("train"), weighted_mean_by=objective.metric_weight_map("train")
    )
    changed = (every > clip) if mode == "tis" else ((every < low) | (every > high))
    assert 0 < int(changed.sum()) < every.numel()
    key = "train/behavior_truncated_frac" if mode == "tis" else "train/behavior_masked_frac"
    assert merged[key] == pytest.approx(float(changed.float().mean()), rel=1e-6)
    assert merged["train/behavior_weight_mean"] == pytest.approx(float(weight(every).mean()), rel=1e-5)
    assert objective.identity["behavior_correction"]["mode"] == mode
    assert "behavior_correction" not in make_recorded_objective(CONFIG).identity
    with pytest.raises(ValueError, match="Choose one"):
        make_recorded_objective(SimpleNamespace(**{**vars(config), "use_rollout_logprobs_for_loss": True}))


def test_optional_score_audit_keeps_packed_gradients_and_global_reductions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offline audit rebuilds ``train/loss`` from the saved diagnostics, with and without a TIS / MIS weight."""
    from cosmos_framework.posttrain.scripts.summarize_agent_gspo import summarize

    # mu: a stale copy of the policy samples the tokens, so pi_old / mu spreads around 1 and every threshold below
    # truncates or masks some tokens and keeps others.
    stale = ToyPolicy()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in stale.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.3)
    rows = _rows(tmp_path, LAYOUT, distinct=True, routing=(2, 3), behavior=stale)
    probe = PinRecordingPolicy()
    ratios = []
    for row in rows:
        sequence = load_segment(row.transitions[0].recorded)
        logp = torch.log_softmax(probe.full_logits(sequence.token_ids), dim=-1)
        sampled = sequence.loss_mask.nonzero().squeeze(-1)
        ratios.append(torch.exp(logp[sampled - 1, sequence.token_ids[sampled]].detach() - sequence.logprobs))
    every = torch.cat(ratios)
    clip = float(every.median())
    low, high = min(float(every.quantile(0.25)), 1.0), max(float(every.quantile(0.75)), 1.0)
    (plan,) = token_batch_plan(rows, 1, 1, 23, strategy="ffd")
    chunks = [micro[0] for micro in plan]
    for mode in ("none", "tis", "mis"):
        config = SimpleNamespace(
            **{
                **vars(CONFIG),
                "use_rollout_logprobs_for_loss": False,
                "kl_beta": 0.001,
                "routing_replay": "rollout",
                "train_order": "token_pack",
                "sequence_packing": True,
                "train_token_budget": 23,
                "kl_value_clamp": 10.0,
            },
            behavior_correction=SimpleNamespace(mode=mode, tis_clip=clip, mis_low=low, mis_high=high),
        )
        monkeypatch.delenv("POSTTRAIN_AGENT_DIAGNOSTICS", raising=False)
        baseline, expected, _ = _scored_window(config, chunks, staged=True)
        directory = tmp_path / f"diagnostics-{mode}"
        monkeypatch.setenv("POSTTRAIN_AGENT_DIAGNOSTICS", str(directory))
        metrics, actual, _ = _scored_window(config, [*chunks, []], staged=True)
        assert metrics == pytest.approx(baseline), mode
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if mode != "none":
            key = "train/behavior_truncated_frac" if mode == "tis" else "train/behavior_masked_frac"
            assert 0 < metrics[key] < 1, (mode, metrics[key])
        step = {
            "step": 1,
            "weight_version": 0,
            "counted": True,
            "groups": 2,
            "informative_groups": 1,
            "truncated_episodes": 0,
            "agent_timeout_rewards": {"raw_mean": 0.5, "train_mean": 0.5, "filtered": {}},
            "publication": {
                "train": {
                    "metrics": metrics,
                    "rows": len(rows),
                    "trained_tokens": sum(row.transitions[0].recorded.trained_tokens for row in rows),
                    "micro_rank_row_ids": [[[row.id for row in chunk]] for chunk in chunks],
                }
            },
        }
        progress = tmp_path / f"progress-{mode}.json"
        progress.write_text(json.dumps({"history": [step]}))
        (report,) = summarize(progress, directory)
        assert report["nonfinite_scores"] == 0
        assert report["policy_gradient_loss"] + report["weighted_kl_loss"] == pytest.approx(
            metrics["train/loss"], abs=1e-6
        ), mode
        assert report["logprob_gap_by_row"] == pytest.approx(metrics[ABS_DIFF])
        assert report["kl_before_value_clamp"]["p99"] <= report["kl_before_value_clamp"]["max"]
    next(directory.glob("*.npz")).rename(tmp_path / "missing.npz")
    with pytest.raises(ValueError, match="missing"):
        summarize(progress, directory)


def test_sampling_support_follows_exclusions_and_packed_targets(tmp_path: Path) -> None:
    import hashlib
    from itertools import accumulate

    from cosmos_framework.posttrain.data.packer.agent_episode import TrainingContractError
    from cosmos_framework.posttrain.schema.trajectory import RecordedSegment

    (tmp_path / "segments").mkdir()
    (tmp_path / "requests/r").mkdir(parents=True)
    (tmp_path / "requests/r/input.json").write_text(json.dumps({"token_ids": [1, 2, 3, 4], "features": None}))

    def pack(support: list[list[int]]) -> tuple[dict, torch.Tensor]:
        segment = {
            "segment_id": "seg",
            "requests": ["r"],
            "token_ids": [1, 2, 3, 4, 5, 6],
            "loss_mask": [0, 0, 1, 0, 1, 1],
            "token_logprobs": [None, None, 0, None, -1, 0],
            "sampling_support_ids": {
                "ids": [i for row in support for i in row],
                "offsets": list(accumulate(map(len, support), initial=0)),
            },
        }
        raw = json.dumps(segment).encode()
        (tmp_path / "segments/000000.json").write_bytes(raw)
        row = RecordedSegment(
            str(tmp_path), 0, hashlib.sha256(raw).hexdigest(), "r", "s", "seg", 6, 2, 0, excluded_spans=((2, 1),)
        )
        _, batch, target = agent_grpo._materialize_pack((("a", row), ("b", row)), routing=False, budget=16)
        return batch, target

    batch, target = pack([[3], [8, 5], [6]])
    assert target.tolist() == [5, 6, 5, 6]
    assert batch["sampling_support_ids"].tolist() == [[8, 5], [6, -1]] * 2
    for bad in ([[3], [8], [6]], [[3], [5, 5], [6]], [[3], [], [6]], [[3], [5]]):
        with pytest.raises(TrainingContractError):
            pack(bad)


def test_cispo_replay_uses_only_sampled_tokens_and_preserves_prompt_weights(tmp_path: Path) -> None:
    behavior = ToyPolicy()
    with torch.no_grad():
        for parameter in behavior.parameters():
            parameter.mul_(2.0)
    rows = _rows(tmp_path, LAYOUT, distinct=True, behavior=behavior)
    model = ToyPolicy()
    from cosmos_framework.posttrain.config.rl import GRPOConfig

    config = GRPOConfig(**vars(CONFIG), grpo_surrogate="cispo")
    objective = make_recorded_objective(config)
    numerators, weights = [], []
    by_prompt: dict[str, list[torch.Tensor]] = {}
    for row in rows:
        loss, metrics = objective(model, [row])
        weights.append(metrics[OBJECTIVE_WEIGHT_SUM])
        numerators.append(loss * weights[-1])
        transition = row.transitions[0]
        segment = load_segment(transition.recorded)
        sampled = segment.loss_mask.nonzero().squeeze(-1)
        logp = model.full_logits(segment.token_ids).log_softmax(dim=-1)
        current = logp[sampled - 1, segment.token_ids[sampled]]
        weight = (current.detach() - segment.logprobs).exp().clamp(0.8, 1.2)
        by_prompt.setdefault(row.group_id, []).append(-transition.advantage * weight * current)
    actual = torch.stack(numerators).sum() / sum(weights)
    expected = torch.stack([torch.cat(terms).mean() for terms in by_prompt.values()]).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, tuple(model.parameters())), torch.autograd.grad(expected, tuple(model.parameters()))
    )
    assert objective.identity != make_recorded_objective(CONFIG).identity
    config.epsilon_high = 5.0
    assert objective.identity != make_recorded_objective(config).identity
    with pytest.raises(ValueError, match="GSPO"):
        make_recorded_objective(config, sampling_support_replay=True)
