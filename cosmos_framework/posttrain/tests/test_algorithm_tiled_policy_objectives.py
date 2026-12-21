# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Dense versus opt-in tiled comparisons through recorded-agent and language objectives."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from cosmos_framework.posttrain.algorithm.agent_grpo import PROMPT_MEAN_TOKEN_MEAN, make_recorded_objective
from cosmos_framework.posttrain.algorithm.annotators.advantage import group_relative
from cosmos_framework.posttrain.algorithm.annotators.binary_outcome import binary_outcomes
from cosmos_framework.posttrain.algorithm.language_nft import make_objective as make_nft_objective
from cosmos_framework.posttrain.algorithm.ppo.batch import prepare_ppo_row_targets
from cosmos_framework.posttrain.algorithm.ppo.row_objective import (
    PROMPT_MEAN,
    SAMPLE_MEAN,
    TOKEN_MEAN,
    make_ppo_row_policy_objective,
    score_row_logprobs,
)
from cosmos_framework.posttrain.algorithm.ppo.rows import (
    RowAnchorLogprobs,
    RowCriticScore,
    attach_row_overlays,
    row_scores,
)
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM, Objective
from cosmos_framework.posttrain.config.language_nft import LanguageNFTConfig
from cosmos_framework.posttrain.data.packer.agent_episode import (
    SamplingContract,
    episode_trajectory,
    load_segment,
    read_episode,
    segment_rows,
)
from cosmos_framework.posttrain.data.packer.decoder_only_llm import DecoderOnlyLLMDataPacker
from cosmos_framework.posttrain.model import policy_projection
from cosmos_framework.posttrain.model.hf import HFModel
from cosmos_framework.posttrain.roles.reference.ppo import PPOReferenceRole
from cosmos_framework.posttrain.schema import ObsBundle, Status, Trajectory, Transition
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import (
    TRAIN_SAMPLING,
    Image,
    SegmentPlan,
    write_episode,
)
from cosmos_framework.posttrain.tests.helpers.ppo_rows import rows_of, write_tasks

pytestmark = [pytest.mark.L0, pytest.mark.CPU]
ActionRow = tuple[list[int], list[int]]  # predicting positions, selected IDs


@pytest.fixture
def model_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pytest.importorskip("transformers", minversion="5.8.1")
    from transformers import AutoModelForImageTextToText

    from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import tiny_qwen3_5_config

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(310)
        source = AutoModelForImageTextToText.from_config(tiny_qwen3_5_config(tied=True), attn_implementation="eager")
    path = tmp_path / "model"
    source.save_pretrained(path)
    return path


def _policy(model_path: Path) -> HFModel:
    model = HFModel(str(model_path), dtype=torch.float32, attn_implementation="eager")
    model.setup(None)
    model.net.eval()
    assert model.net.get_input_embeddings().weight is model.net.lm_head.weight
    return model


def _assert_provider(calls: list[Any], expected: Sequence[Sequence[ActionRow]], temperature: float) -> None:
    assert len(calls) == len(expected)
    for call, batch in zip(calls, expected, strict=True):
        request = call.args[2]
        assert request.temperature == temperature
        assert request.positions.tolist() == [
            [row, position] for row, (positions, _) in enumerate(batch) for position in positions
        ]
        assert request.ids.tolist() == [[token] for _, targets in batch for token in targets]


def _compare_window(
    model: HFModel,
    objective: Objective,
    batches: list[list[Trajectory]],
    expected: list[list[ActionRow]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    vision_gradient: bool,
    temperature: float = 1.0,
) -> None:
    assert len(batches) == len(expected)
    snapshots = []
    for backend in ("dense", "tiled"):
        if backend == "dense":
            monkeypatch.delenv("POSTTRAIN_POLICY_PROJECTION", raising=False)
        else:
            monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", "tiled")
        model.net.zero_grad(set_to_none=True)
        with (
            patch.object(model.net.lm_head, "forward", wraps=model.net.lm_head.forward) as head,
            patch.object(policy_projection, "tiled_projection", wraps=policy_projection.tiled_projection) as provider,
        ):
            losses, metrics = [], []
            for batch in batches:
                loss, frame = objective(model, batch)
                if not batch:
                    assert loss.item() == frame[OBJECTIVE_WEIGHT_SUM] == 0.0
                    loss.backward()
                    assert all(p.grad is not None and not torch.count_nonzero(p.grad) for p in model.net.parameters())
                    model.net.zero_grad(set_to_none=True)
                    loss = loss.detach()
                losses.append(loss)
                metrics.append(frame)
            weights = [frame[OBJECTIVE_WEIGHT_SUM] for frame in metrics]
            window = sum(loss * weight for loss, weight in zip(losses, weights, strict=True)) / sum(weights)
            window.backward()
        if backend == "dense":
            assert head.call_count == len(batches) and provider.call_count == 0
        else:
            assert head.call_count == 0
            _assert_provider(provider.call_args_list, expected, temperature)
        assert model.net.get_input_embeddings().weight is model.net.lm_head.weight
        grads = {name: p.grad.clone() for name, p in model.net.named_parameters() if p.grad is not None}
        assert torch.count_nonzero(model.net.lm_head.weight.grad)
        if vision_gradient:
            assert any(torch.count_nonzero(grad) for name, grad in grads.items() if ".visual." in name)
        snapshots.append((window.detach(), metrics, grads))

    dense, tiled = snapshots
    torch.testing.assert_close(tiled[0], dense[0], atol=2e-7, rtol=1e-5)
    for actual, reference in zip(tiled[1], dense[1], strict=True):
        assert actual == pytest.approx(reference, abs=2e-6, rel=2e-5)
    assert tiled[2].keys() == dense[2].keys()
    for name, expected_grad in dense[2].items():
        torch.testing.assert_close(tiled[2][name], expected_grad, atol=3e-7, rtol=3e-4, msg=name)


def _media_plans(split: bool) -> list[SegmentPlan]:
    from cosmos_framework.posttrain.tests.helpers.qwen3_5_sft import IMAGE_TOKENS, image_media

    slots = Image(offset=2, length=1, grid=(1, 2, 2), pixels=image_media(seed=42)["pixel_values"])
    prefix = [1, *IMAGE_TOKENS, 2]
    first, followup, last = (prefix, [10, 11, 12]), ([6], [13, 14]), ([7], [15, 16, 17])
    if not split:
        return [SegmentPlan([first, followup, last], images=[slots])]
    return [
        SegmentPlan([first], images=[slots]),
        SegmentPlan([([*prefix, *first[1], *followup[0]], followup[1]), last], images=[slots]),
    ]


def test_agent_grpo_tiled_replays_recorded_media_and_empty_probe(
    model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temperature = 0.73
    sampling = {**TRAIN_SAMPLING, "temperature": temperature}
    episodes = []
    for index, split in enumerate((True, False)):
        directory = write_episode(
            tmp_path / f"grpo-{index}", _media_plans(split), session_id=f"episode-{index}", sampling=sampling
        )
        recorded = read_episode(
            directory, weight_version=3, sampling=SamplingContract(temperature=temperature), max_tokens=64
        )
        episodes.append(episode_trajectory(recorded, reward=float(split), group_id="group", episode_id=str(index)))
    group_relative(group_size=2)(episodes)
    rows = segment_rows(episodes)
    expected = []
    for row in rows:
        sequence = load_segment(row.transitions[0].recorded)
        sampled = sequence.loss_mask.nonzero().flatten()
        assert sequence.media["pixel_values"].numel() > 0
        expected.append([((sampled - 1).tolist(), sequence.token_ids[sampled].tolist())])
    assert sorted(len(batch[0][1]) for batch in expected) == [3, 5, 8]
    objective = make_recorded_objective(
        SimpleNamespace(
            loss_type=PROMPT_MEAN_TOKEN_MEAN,
            kl_beta=0.0,
            temperature=temperature,
            use_rollout_logprobs_for_loss=True,
            epsilon_low=0.2,
            epsilon_high=0.2,
            lower_bound_ratio=0.0,
        )
    )
    _compare_window(
        _policy(model_path),
        objective,
        [[], *[[row] for row in rows]],
        [[], *expected],
        monkeypatch,
        vision_gradient=True,
        temperature=temperature,
    )


@pytest.mark.parametrize(
    ("old_source", "reduction"), [("bypass", TOKEN_MEAN), ("recompute", PROMPT_MEAN), ("recompute", SAMPLE_MEAN)]
)
def test_agent_ppo_tiled_replays_chain_with_frozen_reference(
    model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old_source: str, reduction: str
) -> None:
    shorter = _media_plans(False)
    shorter[0].requests[-1][1].pop()
    temperature = 0.73
    attempts = write_tasks(
        tmp_path / "ppo",
        {"group": [(_media_plans(False), 1.0), (shorter, 0.5)]},
        subagent={"r01"},
        trial=tmp_path / "trial",
        sampling={**TRAIN_SAMPLING, "temperature": temperature},
    )
    rows = rows_of(attempts, temperature=temperature)
    expected = [
        [([4, 5, 6, 11, 12, 13], [10, 11, 12, 15, 16, 17])],
        [([4, 5, 6, 11, 12], [10, 11, 12, 15, 16])],
    ]
    assert len(rows) == 2 and all(row_scores(row)[0].excluded == (9, 10) for row in rows)

    model = _policy(model_path)
    frozen = _policy(model_path)
    with torch.no_grad():
        frozen.net.lm_head.weight[10].mul_(1.15)
    reference = PPOReferenceRole(frozen, recorded_rows=True, temperature=temperature)
    dense_reference: tuple[Trajectory, ...] = ()
    for backend in ("dense", "tiled"):
        monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", backend)
        with (
            patch.object(frozen.net.lm_head, "forward", wraps=frozen.net.lm_head.forward) as head,
            patch.object(policy_projection, "tiled_projection", wraps=policy_projection.tiled_projection) as provider,
        ):
            scored = reference.score(rows)
        if backend == "dense":
            assert head.call_count == len(rows) and provider.call_count == 0
            dense_reference = scored
        else:
            assert head.call_count == 0
            _assert_provider(provider.call_args_list, expected, temperature)
            for actual, dense in zip(scored, dense_reference, strict=True):
                assert actual.id == dense.id
                assert row_scores(actual)[2].action_logprobs == pytest.approx(row_scores(dense)[2].action_logprobs)
    assert all(not p.requires_grad and p.grad is None for p in frozen.net.parameters())

    anchors = []
    for backend in ("dense", "tiled") if old_source == "recompute" else ():
        monkeypatch.setenv("POSTTRAIN_POLICY_PROJECTION", backend)
        with (
            patch.object(model.net.lm_head, "forward", wraps=model.net.lm_head.forward) as head,
            patch.object(policy_projection, "tiled_projection", wraps=policy_projection.tiled_projection) as provider,
        ):
            assert score_row_logprobs(model, None, temperature) is None
            computed = [score_row_logprobs(model, row, temperature) for row in rows]
        assert all(value is not None for value in computed)
        if backend == "dense":
            assert head.call_count == len(rows) + 1 and provider.call_count == 0
            anchors = computed
        else:
            assert head.call_count == 0
            _assert_provider(provider.call_args_list, [[], *expected], temperature)
            for actual, dense in zip(computed, anchors, strict=True):
                assert actual == pytest.approx(dense)
    assert all(p.grad is None for p in model.net.parameters())
    if anchors:
        with torch.no_grad():
            model.net.lm_head.weight[10].mul_(1.1)

    critic_rows = []
    for trajectory in dense_reference:
        row, _, _, _ = row_scores(trajectory)
        critic = RowCriticScore((0.2,) * len(row.positions), (0.15,) * len(row.responses))
        critic_rows.append(attach_row_overlays(trajectory, critic=critic))
    targets = prepare_ppo_row_targets(
        [(row, critic, reference_score) for row, critic, reference_score, _ in map(row_scores, critic_rows)],
        gamma=0.98,
        gae_lambda=0.94,
        reference_kl_coef=0.03,
    )
    training = []
    for index, (row, target) in enumerate(zip(critic_rows, targets, strict=True)):
        overlays: dict[str, Any] = {"targets": target}
        if anchors:
            anchor = anchors[index]
            assert anchor is not None
            overlays["anchor"] = RowAnchorLogprobs(anchor)
        training.append([attach_row_overlays(row, **overlays)])
    assert all(p.grad is None for p in frozen.net.parameters())
    objective = make_ppo_row_policy_objective(
        policy_clip=0.2, loss_reduction=reduction, old_logprob_source=old_source, temperature=temperature, dual_clip=3.0
    )
    _compare_window(
        model, objective, [[], *training], [[], *expected], monkeypatch, vision_gradient=True, temperature=temperature
    )


@pytest.mark.parametrize("micro_batch", [0, 1])
def test_language_nft_tiled_keeps_ragged_binary_group_order(
    model_path: Path, monkeypatch: pytest.MonkeyPatch, micro_batch: int
) -> None:
    specs = [
        ([1, 2, 8], [6, 9], True),
        ([1, 5], [11], False),
        ([1, 2, 7, 10], [12, 15, 16], True),
        ([1, 6], [5, 4, 13, 14], False),
    ]
    rows = [
        Trajectory(
            id=f"sample-{index}",
            group_id="prompt",
            status=Status.COMPLETED,
            transitions=[
                Transition(
                    obs=ObsBundle(representations={"prompt": "question"}, id="prompt"),
                    action=torch.tensor(completion),
                    reward={"final": float(success)},
                    policy_info={
                        "prompt_ids": prompt,
                        "completion_ids": completion,
                        "completion_token_count": len(completion),
                        "completion_text": "done",
                        "rollout_logprobs": [-4.15 - 0.12 * i for i in range(len(completion))],
                        "finish_reason": "stop" if success else "length",
                        "weight_version": 0,
                    },
                )
            ],
        )
        for index, (prompt, completion, success) in enumerate(specs)
    ]
    binary_outcomes(4)(rows)
    config = LanguageNFTConfig(group_size=4, batch_per_replica=4, micro_batch_per_replica=micro_batch)
    packer = DecoderOnlyLLMDataPacker()
    packer.tokenizer = SimpleNamespace(pad_token_id=0)
    expected = [
        (list(range(len(prompt) - 1, len(prompt) - 1 + len(completion))), completion) for prompt, completion, _ in specs
    ]
    reverse = [3, 1, 2, 0]
    rows = [rows[index] for index in reverse]
    ordered = [expected[index] for index in reverse]
    batches, selected = (
        ([[row] for row in rows], [[request] for request in ordered]) if micro_batch else ([rows], [ordered])
    )
    _compare_window(
        _policy(model_path), make_nft_objective(packer, config), batches, selected, monkeypatch, vision_gradient=False
    )
