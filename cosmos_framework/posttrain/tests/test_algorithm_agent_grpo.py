# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Agent segment replay: every prompt weighs the same however its episodes segment, and only sampled tokens train."""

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
from cosmos_framework.posttrain.data.packer.agent_episode import UPDATE_ROW_WEIGHT, load_segment
from cosmos_framework.posttrain.roles.trainer import LLMTrainer
from cosmos_framework.posttrain.schema.routing import FORWARD_REPLAY_BATCH_KEY
from cosmos_framework.posttrain.tests.helpers.agent_grpo import VOCAB, ToyPolicy
from cosmos_framework.posttrain.tests.helpers.agent_grpo import recorded_rows as _rows
from cosmos_framework.posttrain.utils.report import merge_training_metric_window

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
        for loss_type in ("seq-mean-token-mean", "prompt-mean-token-mean"):
            config = SimpleNamespace(
                **{**vars(CONFIG), "loss_type": loss_type, "trajectory_selection": "longest"},
                importance_sampling_level="sequence",
            )
            runs = {}
            for label, group in (("whole", None), ("split", dist.group.WORLD)):
                model = ContextParallelToyPolicy(group)
                objective = make_recorded_objective(config)
                numerators, weights, tokens, reported = [], [], 0.0, 0.0
                for row in loaded:
                    loss, metrics = objective(model, [row])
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
            split_loss, split_grads, split_tokens = runs["split"]
            assert split_loss == pytest.approx(whole_loss, rel=1e-6), (loss_type, split_loss, whole_loss)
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
    unsplit policy's, at either reduction and with GSPO's sequence ratio off its on-policy value."""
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
