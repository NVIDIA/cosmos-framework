# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GRPO trains only attributed root actions while retaining the complete recorded context."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.posttrain.algorithm.agent_grpo import make_recorded_objective
from cosmos_framework.posttrain.algorithm.ppo.rows import trajectory_to_row
from cosmos_framework.posttrain.algorithm.ppo.wire import canonical_digest
from cosmos_framework.posttrain.algorithm.primitives.objective import OBJECTIVE_WEIGHT_SUM
from cosmos_framework.posttrain.data.packer.agent_episode import (
    PROMPT_TRAINED_TOKENS,
    SamplingContract,
    load_segment,
)
from cosmos_framework.posttrain.roles.env.agent_episodes import AgentEpisodeRole, AttemptRecord
from cosmos_framework.posttrain.roles.env.agent_ppo_episodes import AgentPPOEpisodeRole
from cosmos_framework.posttrain.roles.rollout.serving.protocols import normalize_request
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject, JsonValue
from cosmos_framework.posttrain.schema import RecordedSegment
from cosmos_framework.posttrain.tests.helpers.agent_episode_trace import SegmentPlan, write_episode
from cosmos_framework.posttrain.tests.helpers.agent_grpo import ToyPolicy
from cosmos_framework.posttrain.utils.log import logger

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _attempts(root: Path, *, delegated: bool = True) -> list[AttemptRecord]:
    plans = [
        SegmentPlan([([5, 6, 7], [11, 12, 13]), ([8], [14, 15])]),
        SegmentPlan([([5, 9], [21, 22, 23])]),
        SegmentPlan([([5, 6, 7, 11, 12, 13, 8, 14, 15, 4], [31, 32, 33, 34])]),
        SegmentPlan([([5, 9], [41, 42])]),
    ]
    attempts = []
    for index, reward in enumerate((0.0, 1.0)):
        directory = write_episode(
            root / f"e{index}",
            plans,
            session_id=f"e{index}",
            subagent={"r01", "r10", "r30"} if delegated else set(),
            trial=root / f"trial{index}",
        )
        attempts.append(AttemptRecord(f"e{index}", "task", "completed", reward, str(directory)))
    return attempts


def test_agent_grpo_mean_only_advantages_reach_every_recorded_row(
    tmp_path: Path,
) -> None:
    from cosmos_framework.posttrain.config.rl import GRPOConfig

    attempts = _attempts(tmp_path)
    for size, filters in ((2, []), (3, []), (2, ["env_setup_failed"])):
        rl = GRPOConfig(unbiased_advantage=True, trajectory_filter=filters)
        sampling = SamplingContract(temperature=1.0)
        roles = [
            AgentEpisodeRole(
                sampling,
                512,
                size,
                trajectory_filter=tuple(rl.trajectory_filter),
                unbiased_advantage=rl.unbiased_advantage,
            )
        ]
        for role in roles:
            role.admit(attempts, 3)
            rows = role.rows(attempts, min_group_size=2)
            assert {row.session for row in rows} == {"e0", "e1"}
            for row in rows:
                assert row.transitions[0].advantage == (-0.5 if row.session == "e0" else 0.5)

    for mean_only, expected in ((False, 1.0 / (1 + 1e-6)), (True, 0.0)):
        role = AgentEpisodeRole(
            SamplingContract(temperature=1.0),
            512,
            2,
            trajectory_filter=("env_setup_failed",),
            unbiased_advantage=mean_only,
        )
        role.admit(attempts[1:], 3)
        rows = role.rows(attempts[1:])
        assert rows and all(row.transitions[0].advantage == pytest.approx(expected) for row in rows)


@pytest.mark.parametrize("delegated,expected_tokens", [(True, 7), (False, 14)])
def test_grpo_and_ppo_select_the_same_actions_without_changing_recordings(
    tmp_path: Path, delegated: bool, expected_tokens: int
) -> None:
    attempts = _attempts(tmp_path, delegated=delegated)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
    grpo = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    ppo = AgentPPOEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    for role in (grpo, ppo):
        verdicts = role.admit(attempts, 3)
        assert all(verdict.admitted for verdict in verdicts)
        assert [verdict.trained_tokens for verdict in verdicts] == [expected_tokens] * 2
    rows = grpo.rows(attempts)
    ppo_rows = [trajectory_to_row(row) for row in ppo.rows(attempts)]
    assert len(rows) == len(ppo_rows) == (4 if delegated else 8)
    for row, ppo_row in zip(rows, ppo_rows, strict=True):
        (transition,) = row.transitions
        sequence = load_segment(transition.recorded)
        original = load_segment(ppo_row.recording)
        assert transition.recorded.segment_id == ppo_row.recording.segment_id
        assert sequence.loss_mask.nonzero().flatten().tolist() == list(ppo_row.positions)
        torch.testing.assert_close(sequence.token_ids, original.token_ids)
        assert sequence.logprobs.tolist() == pytest.approx(ppo_row.old_logprobs)
        assert transition.algo_extra[PROMPT_TRAINED_TOKENS] == ppo_row.prompt_tokens == 2 * expected_tokens
        assert transition.recorded.trained_tokens == len(ppo_row.positions)
        assert transition.advantage == pytest.approx(-1.0 if row.session == "e0" else 1.0, abs=1e-5)
    assert rows[-1].transitions[0].reward == {"final": 1.0}
    assert rows[-1].transitions[0].done
    assert {path: path.read_bytes() for path in before} == before


def test_grpo_and_ppo_admit_a_branch_segment_and_train_only_its_own_generations(tmp_path: Path) -> None:
    # Segment 1 continues r00's reply after r01 moved segment 0 past it: r00's prompt and reply are copied context.
    plans = [
        SegmentPlan([([5, 6, 7], [11, 12, 13]), ([8], [14, 15])]),
        SegmentPlan([([5, 6, 7, 11, 12, 13, 9], [21, 22, 23])]),
    ]
    attempts = []
    for index, reward in enumerate((0.0, 1.0)):
        directory = write_episode(tmp_path / f"e{index}", plans, session_id=f"e{index}", branches={"r10": "r00"})
        assert json.loads((directory / "trace.json").read_text())["requests"][2]["split_reason"] == "branch"
        attempts.append(AttemptRecord(f"e{index}", "task", "completed", reward, str(directory)))
    grpo = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    ppo = AgentPPOEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    for role in (grpo, ppo):
        verdicts = role.admit(attempts, 3)
        assert [(verdict.admitted, verdict.trained_tokens) for verdict in verdicts] == [(True, 8)] * 2
    rows = grpo.rows(attempts)
    assert [load_segment(row.transitions[0].recorded).loss_mask.nonzero().flatten().tolist() for row in rows] == [
        [3, 4, 5, 7, 8],
        [7, 8, 9],
    ] * 2
    assert {row.transitions[0].algo_extra[PROMPT_TRAINED_TOKENS] for row in rows} == {16}
    ppo_rows = [trajectory_to_row(row) for row in ppo.rows(attempts)]
    # One chain across both segments, in time order; the branch's copied history holds no position.
    assert [[response.step for response in row.responses] for row in ppo_rows] == [[0, 1], [2]] * 2
    assert [row.positions for row in ppo_rows] == [(3, 4, 5, 7, 8), (7, 8, 9)] * 2


def test_grpo_root_loss_and_gradient_match_an_independent_token_selection(tmp_path: Path) -> None:
    attempts = _attempts(tmp_path)
    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    assert all(verdict.admitted for verdict in role.admit(attempts, 3))
    rows = role.rows(attempts)
    model = ToyPolicy()
    objective = make_recorded_objective(
        SimpleNamespace(
            loss_type="prompt-mean-token-mean",
            kl_beta=0.0,
            temperature=1.0,
            use_rollout_logprobs_for_loss=True,
            epsilon_low=0.2,
            epsilon_high=0.2,
            lower_bound_ratio=0.0,
        )
    )
    numerators, masses = [], []
    for row in rows:
        loss, metrics = objective(model, [row])
        numerators.append(loss * metrics[OBJECTIVE_WEIGHT_SUM])
        masses.append(metrics[OBJECTIVE_WEIGHT_SUM])
    actual = torch.stack(numerators).sum() / sum(masses)
    actual.backward()
    actual_grads = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad()
    losses = []
    for attempt in attempts:
        # Explicit root positions in the raw files, independent of the emitted rows and masks.
        for index, positions in ((0, (3, 4, 5)), (2, (10, 11, 12, 13))):
            recording = json.loads((Path(attempt.directory) / "segments" / f"{index:06d}.json").read_text())
            ids = torch.tensor(recording["token_ids"])
            sampled = torch.tensor(positions)
            logp = torch.log_softmax(model.full_logits(ids), dim=-1)
            current = logp[sampled - 1, ids[sampled]]
            old = torch.tensor([recording["token_logprobs"][position] for position in positions])
            ratio = torch.exp(current - old)
            advantage = -1.0 if attempt.reward == 0.0 else 1.0
            losses.append(-torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage))
    expected = torch.cat(losses).mean()
    expected.backward()
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    for actual_grad, parameter in zip(actual_grads, model.parameters(), strict=True):
        torch.testing.assert_close(actual_grad, parameter.grad, atol=1e-7, rtol=1e-5)


def test_grpo_refuses_unattributed_generations_and_recovers_after_discard(tmp_path: Path) -> None:
    attempts = _attempts(tmp_path)
    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    trial = tmp_path / "trial0" / "agent" / "trajectory.json"
    original = trial.read_bytes()
    trial.unlink()
    verdicts = role.admit(attempts, 3)
    assert not verdicts[0].admitted and "belongs to no recorded agent" in verdicts[0].reason
    assert verdicts[1].admitted
    with pytest.raises(ValueError, match="were not admitted"):
        role.rows(attempts)
    role.discard()
    trial.write_bytes(original)
    assert all(verdict.admitted for verdict in role.admit(attempts, 3))
    assert len(role.rows(attempts)) == 4


@pytest.mark.parametrize("cut_request,masked", [("r30", 0), ("r20", 1)])
def test_only_a_root_cut_masks_the_episode(tmp_path: Path, cut_request: str, masked: int) -> None:
    attempts = _attempts(tmp_path)
    path = Path(attempts[0].directory) / "trace.json"
    trace = json.loads(path.read_text())
    for request in trace["requests"]:
        if request["request_id"] == cut_request:
            request["finish_reason"] = "length"
    path.write_text(json.dumps(trace))
    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2, mask_truncated=True)
    assert all(verdict.admitted for verdict in role.admit(attempts, 3))
    assert role.masking(attempts) == {
        "truncated_episodes": masked,
        "masked_episodes": masked,
        "masked_tokens": 7 * masked,
        "trained_episodes": 2 - masked,
    }
    rows = role.rows(attempts)
    assert len(rows) == 2 * (2 - masked)
    assert {row.transitions[0].algo_extra[PROMPT_TRAINED_TOKENS] for row in rows} == {7 * (2 - masked)}
    unified = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2, mask_truncated=True, unified_admission=True)
    unified.admit(attempts, 3)
    # A masked cut still contributes its reward to the baseline and tie decision.
    assert unified.masking(attempts)["informative_groups"] == 1
    assert len(unified.rows(attempts)) == len(rows)


@pytest.mark.parametrize("damage", ["context", "overlap", "count"])
def test_replay_rejects_exclusions_outside_the_admitted_sampled_tokens(tmp_path: Path, damage: str) -> None:
    attempts = _attempts(tmp_path)
    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    assert all(verdict.admitted for verdict in role.admit(attempts, 3))
    recording = role.rows(attempts)[0].transitions[0].recorded
    if damage == "context":
        recording = replace(recording, excluded_spans=((1, 2),))
    elif damage == "overlap":
        recording = replace(recording, excluded_spans=recording.excluded_spans * 2)
    elif damage == "count":
        recording = replace(recording, trained_tokens=recording.trained_tokens + 1)
    with pytest.raises(ValueError, match="excluded span|trained_tokens"):
        load_segment(recording)


def test_empty_exclusions_preserve_the_existing_recording_wire_digest() -> None:
    recording = RecordedSegment("d", 0, "0" * 64, "r", "s", "g", 3, 1, 3)
    # The pre-excluded_spans digest includes cosmos_framework.posttrain.schema.trajectory in the type name.
    original = "sha256:3f4251d44b5fcd81644204c09674fbaec058be02bd1cafa5ea2a3c3ef8e61f61"
    assert canonical_digest(recording) == original
    assert canonical_digest(replace(recording, excluded_spans=((2, 1),), trained_tokens=0)) != original


def test_public_admission_keeps_compaction_and_masks_delegated_subagents_via_origin(tmp_path: Path) -> None:
    from cosmos_framework.posttrain.data.packer.agent_episode import EPISODE_TRAINED_TOKENS

    # Segment 0: root turn (3 tokens) + foreground subagent in same segment (2 tokens, masked).
    # Segment 1: standalone delegated subagent (3 tokens, dropped).
    # Segment 2: root auto-compaction (2 tokens, kept).
    # Segment 3: post-compaction root turn (4 tokens, kept).
    plans = [
        SegmentPlan([([5, 6, 7], [11, 12, 13]), ([8], [14, 15])]),
        SegmentPlan([([9, 10], [21, 22, 23])]),
        SegmentPlan([([30, 31], [31, 32])]),
        SegmentPlan([([40, 41], [41, 42, 43, 44])]),
    ]
    origins = {
        "r00": {"kind": "claude-code", "session_id": "s-root"},
        "r01": {"kind": "claude-code", "session_id": "s-root", "agent_id": "sub-fg"},
        "r10": {"kind": "claude-code", "session_id": "s-root", "agent_id": "sub-bg"},
        "r20": {"kind": "claude-code", "session_id": "s-root"},
        "r30": {"kind": "claude-code", "session_id": "s-root"},
    }
    attempts = []
    for index, reward in enumerate((0.0, 1.0)):
        directory = write_episode(
            tmp_path / f"cc-{index}",
            plans,
            session_id=f"cc-{index}",
            agent="claude-code",
            origins={k: {**v, "session_id": f"s-{index}"} for k, v in origins.items()},
            times={
                "r00": (100.0, 104.0),
                "r01": (105.0, 108.0),
                "r10": (109.0, 119.0),
                "r20": (111.0, 115.0),
                "r30": (120.0, 125.0),
            },
        )
        attempts.append(AttemptRecord(f"cc-{index}", "task", "completed", reward, str(directory)))

    grpo = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2, selection="all")
    ppo = AgentPPOEpisodeRole(SamplingContract(temperature=1.0), 512, 2)
    for role in (grpo, ppo):
        verdicts = role.admit(attempts, 3)
        assert [(v.admitted, v.trained_tokens) for v in verdicts] == [(True, 9), (True, 9)]

    grpo_rows = grpo.rows(attempts)
    ppo_rows = [trajectory_to_row(row) for row in ppo.rows(attempts)]
    # 3 kept segments per episode (seg0, seg2 compaction, seg3 post-compaction) x 2 episodes = 6 rows.
    assert len(grpo_rows) == len(ppo_rows) == 6
    assert [row.transitions[0].recorded.segment_id for row in grpo_rows[:3]] == ["seg0", "seg2", "seg3"]
    assert [
        load_segment(row.transitions[0].recorded).loss_mask.nonzero().flatten().tolist() for row in grpo_rows[:3]
    ] == [
        [3, 4, 5],
        [2, 3],
        [2, 3, 4, 5],
    ]
    assert {row.transitions[0].algo_extra[PROMPT_TRAINED_TOKENS] for row in grpo_rows} == {18}
    assert {row.transitions[0].algo_extra[EPISODE_TRAINED_TOKENS] for row in grpo_rows} == {9}
    assert ppo_rows[0].positions == (3, 4, 5) and ppo_rows[0].excluded == (7, 8)
    assert ppo_rows[1].positions == (2, 3) and ppo_rows[2].positions == (2, 3, 4, 5)


def test_codex_repeated_compactions_train_only_root_tokens(tmp_path: Path) -> None:
    # Two root turns each trigger their own compaction. The delegated worker also compacts its history.
    metadata: dict[str, JsonObject] = {
        "r00": {"thread_id": "root", "request_kind": "turn"},
        "r01": {"thread_id": "worker", "source": {"subagent": {"thread_spawn": {"parent_thread_id": "root"}}}},
        "r10": {"thread_id": "c1", "parent_thread_id": "root", "source": "subagent:compact"},
        "r20": {"thread_id": "root", "request_kind": "turn"},
        "r21": {"thread_id": "wc", "parent_thread_id": "worker", "source": "compact"},
        "r30": {"thread_id": "c2", "parent_thread_id": "root", "source": {"subagent": "compaction"}},
        "r40": {"thread_id": "other", "source": {"subagent": {"other": "compact"}}},
    }
    origins = {
        key: normalize_request("responses", {"model": "served", "input": "Go", "client_metadata": meta}).origin
        for key, meta in metadata.items()
    }
    directory = write_episode(
        tmp_path / "codex",
        [
            SegmentPlan([([5], [11, 12]), ([6], [13])]),
            SegmentPlan([([5], [21])]),
            SegmentPlan([([5], [31]), ([6], [32])]),
            SegmentPlan([([5], [41, 42])]),
            SegmentPlan([([5], [51])]),
        ],
        agent="codex",
        origins=origins,
        times={"r21": (140.0, 154.0)},  # The worker compacts concurrently with the second root compaction.
    )
    attempts = [AttemptRecord("e", "task", "completed", 1.0, str(directory))]
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0), 64, 1, selection="all", trajectory_filter=("env_setup_failed",)
    )
    (verdict,) = role.admit(attempts, 3)
    assert verdict.admitted and verdict.filtered is None, verdict.reason
    trained: list[list[int]] = []
    for row in role.rows(attempts):
        recording = row.transitions[0].recorded
        assert recording is not None
        seq = load_segment(recording)
        trained.append(seq.token_ids[seq.loss_mask].tolist())
    assert trained == [[11, 12], [21], [31], [41, 42]]


@pytest.mark.parametrize(
    "invalid",
    [{}, [], None, 1, " ", {" ": {}}, {"thread_spawn": {}, "other": "x"}],
    ids=["object", "array", "null", "number", "blank", "blank-key", "multiple-variants"],
)
def test_malformed_codex_source_filters_only_its_episode(
    tmp_path: Path, invalid: JsonValue, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logger, "propagate", True)
    attempts = []
    for name, subagent in (("bad", invalid), ("good", "compact")):
        metadata: JsonObject = {"thread_id": "c", "parent_thread_id": name, "source": {"subagent": subagent}}
        request = normalize_request("responses", {"model": "served", "input": "Summarize", "client_metadata": metadata})
        directory = write_episode(
            tmp_path / name,
            [SegmentPlan([([5, 6], [11, 12])]), SegmentPlan([([7], [13])])],
            session_id=name,
            agent="codex",
            origins={"r00": {"kind": "codex", "thread_id": name}, "r10": request.origin},
        )
        attempts.append(AttemptRecord(name, "task", "completed", 1.0, str(directory)))

    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 512, 2, trajectory_filter=("env_setup_failed",))
    bad, good = role.admit(attempts, 3)
    assert bad.admitted and bad.filtered == "env_setup_failed" and bad.ineligible_scored
    reason = bad.reason
    assert reason and "request r10 origin.source.subagent" in reason
    assert any(r.levelno == logging.WARNING and reason in r.getMessage() for r in caplog.records)
    assert good.admitted and good.filtered is None
    assert [row.session for row in role.rows(attempts)] == ["good", "good"]


def test_unified_binding_filters_stale_members_and_preserves_integrity_checks(tmp_path: Path) -> None:
    def attempt(name: str, version: int, *, abort: str | None = None) -> AttemptRecord:
        path = write_episode(
            tmp_path / name,
            [SegmentPlan([([5], [11, 12])])],
            weight_version=version,
            weight_update_mode="retract",
            session_id=name,
        )
        trace = json.loads((path / "trace.json").read_text())
        trace["metadata"]["weight_version"] = 1  # An early admission with fresh output is allowed.
        if abort:
            trace.update(state="ABORTED", abort_reason=abort, complete=False)
        (path / "trace.json").write_text(json.dumps(trace))
        return AttemptRecord(name, "A", "failed" if abort else "completed", None if abort else 1.0, str(path))

    attempts = [
        attempt("old", 1),
        attempt("fresh", 3),
        attempt("aborted", 1, abort="staleness_aborted"),
        AttemptRecord("expired", "A", "staleness_aborted", None, None),
    ]
    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 64, len(attempts), unified_admission=True)
    cold = role.bind_weight_version(attempts, 4, exact_version=False, min_weight_version=2)
    assert all(v.admitted for v in cold)
    assert [v.filtered for v in cold] == ["stale", None, "stale", "stale"]
    role.discard()
    for item in attempts:
        role.admit_trial(item, 3, exact_version=False)
        if item.directory:
            # Rebinding must use cached version evidence, even after the trace becomes unavailable.
            (Path(item.directory) / "trace.json").unlink()
    assert role.bind_weight_version(attempts, 4, exact_version=False, min_weight_version=2) == cold
    (row,) = role.rows(attempts)
    assert row.session == "fresh" and row.transitions[0].recorded.weight_version == 4

    # An environment that never started automatically aborts an unused session.
    path = write_episode(tmp_path / "setup", [], weight_version=1, weight_update_mode="retract")
    trace = json.loads((path / "trace.json").read_text())
    trace.update(state="ABORTED", abort_reason=None, complete=False)
    (path / "trace.json").write_text(json.dumps(trace))
    setup = AttemptRecord("setup", "A", "failed", None, str(path), "EnvironmentStartTimeoutError")
    verdict = role.admit_trial(setup, 4, exact_version=False)
    assert verdict.admitted and verdict.filtered == "env_setup_failed" and verdict.trained_rows == 0

    trace["metadata"]["purpose"] = "evaluation"
    (path / "trace.json").write_text(json.dumps(trace))
    rejected = [
        replace(setup, episode_id="wrong-purpose"),
        attempt("future", 5),
        attempt("infra", 3, abort="publication_failed"),
        AttemptRecord("stop", "A", "shutdown", None, None),
    ]
    assert not any(v.admitted for v in role.bind_weight_version(rejected, 4, exact_version=False, min_weight_version=2))


def test_rebinding_filtered_trials_preserves_scored_failures() -> None:
    attempts = [
        AttemptRecord("scored", "initial", "completed", 0.0, None),
        AttemptRecord("unscored", "initial", "failed", None, None),
    ]
    role = AgentEpisodeRole(SamplingContract(temperature=1.0), 64, 2, trajectory_filter=("env_setup_failed",))
    original = [role.admit_trial(a, weight_version=3) for a in attempts]
    assert [(v.ineligible_scored, v.reason) for v in original] == [(True, "no stored trajectory"), (False, "unscored")]
    regrouped = [replace(a, group_id="bound") for a in attempts]
    assert role.bind_weight_version(regrouped, weight_version=4) == [replace(v, group_id="bound") for v in original]


def test_trajectory_filter_separates_unscored_from_scored_ineligible_episodes(tmp_path: Path) -> None:
    good = write_episode(tmp_path / "good", [SegmentPlan([([5, 6], [11, 12])])], session_id="good")
    bad = write_episode(tmp_path / "bad", [SegmentPlan([([5, 6], [11, 12])])], session_id="bad", weight_version=99)
    attempts = [
        AttemptRecord("a0", "g", "completed", 1.0, str(good)),
        AttemptRecord("a1", "g", "failed", None, None, exception_type="SandboxApiException"),
        AttemptRecord("a2", "g", "completed", 0.0, str(bad)),
        AttemptRecord("a3", "g", "failed", None, None, exception_type="AgentTimeoutError"),
        AttemptRecord("a4", "g", "completed", 0.0, None),
        AttemptRecord("a5", "g", "failed", 0.0, str(good), exception_type="MCPTransportError"),
        AttemptRecord("a6", "g", "failed", 0.0, str(good), exception_type="NonZeroAgentExitCodeError"),
        AttemptRecord("a7", "g", "failed", 0.0, str(good), exception_type="StirrupRunnerError"),
    ]
    role = AgentEpisodeRole(
        SamplingContract(temperature=1.0),
        512,
        len(attempts),
        trajectory_filter=("timeout", "env_setup_failed", "invalid_tokens"),
    )
    verdicts = role.admit(attempts, 3)
    assert [(v.admitted, v.filtered, v.ineligible_scored, v.reason) for v in verdicts] == [
        (True, None, False, None),
        (True, "env_setup_failed", False, "unscored"),
        # Out-of-window weights are not a filterable environment or token failure.
        (False, None, False, "session admitted under weight version 99, expected 3"),
        (True, "timeout", False, "no stored trajectory"),
        (True, "env_setup_failed", True, "no stored trajectory"),
        (True, "env_setup_failed", False, "MCPTransportError"),
        (True, None, False, None),
        (True, "env_setup_failed", False, "StirrupRunnerError"),
    ]
    assert verdicts[5].trained_rows == 0 and verdicts[6].trained_rows > 0 and verdicts[7].trained_rows == 0
