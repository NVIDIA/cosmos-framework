# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU contract checks with a local toy policy and tokenizer, not training evidence."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from cosmos_framework.posttrain.data.packer.agent_episode import load_segment, read_sft_episode
from cosmos_framework.posttrain.roles.env.agent_episodes import AgentEpisodeRole, AttemptRecord
from examples.harbor.trajectory import AGENT, SAMPLING, PolicySnapshot

_TEMPLATE = (
    "{% for m in messages %}{{ m.role + ' ' + m.content + ' ' }}{% endfor %}"
    "{% if add_generation_prompt %}assistant{% endif %}"
)
_WORDS = ["unk", "A", "user", "choose", "assistant", "B", "again"]


class _Policy:
    def __init__(self):
        self.net = torch.nn.Embedding(len(_WORDS), len(_WORDS)).eval()
        self.actions = [1, 5]  # non-contiguous IDs in the original vocabulary

    def forward_policy_batch(self, batch):
        logits = self.net(batch["input_ids"][:, batch["logits_to_keep"]])
        masked = torch.full_like(logits, -torch.inf)
        masked[..., self.actions] = logits[..., self.actions]
        return masked


@pytest.fixture
def snapshot(tmp_path):
    base = Tokenizer(WordLevel({w: i for i, w in enumerate(_WORDS)}, unk_token="unk"))
    base.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="unk")
    tokenizer.save_pretrained(tmp_path)
    policy = _Policy()
    return PolicySnapshot(
        policy,
        weight_version=0,
        model_id="unit-test",
        action_ids=policy.actions,
        tokenizer_dir=tmp_path,
        chat_template=_TEMPLATE,
    )


def test_one_session_preserves_two_turns_and_true_behavior_probabilities(snapshot, tmp_path):
    generator = torch.Generator().manual_seed(7)
    expected = {}
    attempts = []
    for name in ("left", "right"):
        episode = snapshot.episode(episode_id=name, group_id="test")
        history = [{"role": "user", "content": "choose"}]
        first = episode.sample([2, 3, 4], messages=history, generator=generator)
        history += [{"role": "assistant", "content": _WORDS[first]}, {"role": "user", "content": "again"}]
        prompt = [2, 3, 4, first, 2, 6, 4]
        last = episode.sample(prompt, messages=history, generator=generator)
        assert first in (1, 5) and last in (1, 5)
        expected[episode.session_id] = prompt + [last]
        folder = tmp_path / name
        episode.seal(folder)
        # This is a toy grading rule over the sampled actions, with no Harbor verifier.
        attempts.append(AttemptRecord(name, "test", "completed", float(first == last), str(folder)))
        trace = json.loads((folder / "trace.json").read_bytes())
        assert trace["metadata"]["agent"] == AGENT
        assert trace["metadata"]["resource_identity"] == snapshot.resource_identity
        assert [r["prompt_tokens"] for r in trace["requests"]] == [3, 7]
        for record in trace["requests"]:
            assert record["weight_version_spans"] == [{"start": 0, "end": 1, "weight_version": 0}]
        receipt = episode.save_sft(tmp_path)
        sft_dir = tmp_path / receipt["directory"]
        for path, entry in receipt["files"].items():
            data = (sft_dir / path).read_bytes()
            assert entry == {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        sft = read_sft_episode(sft_dir, sampling=SAMPLING)
        assert sft.session_id == receipt["session_id"] == episode.session_id
        assert sft.segments[0].messages == [*history, {"role": "assistant", "content": _WORDS[last]}]
        with pytest.raises(FileExistsError):
            episode.save_sft(tmp_path)
    snapshot.check()
    role = AgentEpisodeRole(SAMPLING, max_tokens=32, group_size=2)
    assert all(a.admitted and a.trained_tokens == 2 for a in role.admit(attempts, weight_version=0))
    rows = role.rows(attempts)
    assert len(rows) == 2
    for row in rows:
        sequence = load_segment(row.transitions[0].recorded)
        assert sequence.token_ids.tolist() == expected[row.session]
        assert sequence.loss_mask.nonzero().flatten().tolist() == [3, 7]
        scores = snapshot.policy.net.weight[4, [1, 5]].detach().log_softmax(dim=0)
        choices = [int(expected[row.session][i] == 5) for i in (3, 7)]
        torch.testing.assert_close(sequence.logprobs, scores[choices])
    assert not any(a.admitted for a in role.admit(attempts, weight_version=1))


def test_reject_history_weight_and_support_changes(snapshot, tmp_path):
    generator = torch.Generator().manual_seed(0)
    history = [{"role": "user", "content": "choose"}]
    episode = snapshot.episode(episode_id="train", group_id="test")
    first = episode.sample([2, 3, 4], messages=history, generator=generator)
    with pytest.raises(ValueError, match="history"):
        episode.sample([2, 3, 4], messages=history, generator=generator)
    history += [{"role": "assistant", "content": _WORDS[first]}, {"role": "user", "content": "again"}]
    with pytest.raises(ValueError, match="Prompt IDs"):
        episode.sample([2, 3, 4, 6 - first, 2, 6, 4], messages=history, generator=generator)
    snapshot.policy.actions.append(3)
    with pytest.raises(ValueError, match="fixed action"):
        episode.sample([2, 3, 4, first, 2, 6, 4], messages=history, generator=generator)
    with pytest.raises(ValueError, match="complete"):
        episode.seal(tmp_path / "unfinished")
    with torch.no_grad():
        snapshot.policy.net.weight.add_(1.0)
    with pytest.raises(ValueError, match="unchanged"):
        snapshot.check()


def test_evaluation_cannot_train(snapshot, tmp_path):
    episode = snapshot.episode(episode_id="held-out", group_id="test", purpose="evaluation")
    messages = [{"role": "user", "content": "choose"}]
    token = episode.sample([2, 3, 4], messages=messages, generator=torch.Generator().manual_seed(10))
    directory = tmp_path / "eval"
    episode.seal(directory)
    with pytest.raises(ValueError, match="training"):
        episode.save_sft(tmp_path)
    role = AgentEpisodeRole(SAMPLING, max_tokens=32, group_size=2)
    record = AttemptRecord("held-out", "test", "completed", float(token == 1), str(directory))
    verdict = role.admit_trial(record, weight_version=0)
    assert not verdict.admitted and "purpose" in verdict.reason


def test_local_receipts_reject_partial_or_altered_training(snapshot, tmp_path):
    from dataclasses import replace

    from examples.harbor.collect import collect
    from examples.harbor.train import admitted

    # A controlled policy for exercising admission. No model or training claim.
    with torch.no_grad():
        snapshot.policy.net.weight.zero_()
    snapshot = PolicySnapshot(
        snapshot.policy,
        weight_version=0,
        model_id="uniform",
        action_ids=[1, 5],
        tokenizer_dir=tmp_path,
        chat_template=_TEMPLATE,
    )
    group = collect(tmp_path / "group", snapshot, 12, 3, torch.Generator().manual_seed(21), split="train")
    assert {a.reward for a in group} == {1.0, 0.0}
    assert len(admitted(group, 12)) == 12
    success = next(a for a in group if a.reward)
    with pytest.raises(ValueError):
        admitted(group[:-1], 12)
    with pytest.raises(ValueError):
        admitted([group[0]] * 12, 12)
    with pytest.raises(ValueError):
        admitted([replace(a, reward=0.0) for a in group], 12)
    with pytest.raises(ValueError):
        admitted([replace(a, purpose="evaluation") for a in group], 12)
    with pytest.raises(ValueError):
        admitted([replace(a, version=1) for a in group], 12)
    for path in [
        success.root / "trials" / success.name / "logs/verifier/reward.txt",
        success.root / "trials" / success.name / "logs/input/environment/records.json",
        success.directory / "segments/000000.json",
        success.root / "sft_trajectories" / success.session / "segments/000000.json",
        success.root / "sft_trajectories" / success.session / "trace.json",
        success.root / "state/attempts" / success.name / "result.json",
        success.root / "state/attempts" / success.name / "manifest.json",
    ]:
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        with pytest.raises(ValueError):
            success.verify()
        path.write_bytes(data)
    success.verify()


def test_action_training_replays_each_prompt_and_keeps_gradients():
    from types import SimpleNamespace

    from examples.harbor.policy import Policy

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(2))
            self.calls = []

        def forward(self, input_ids, attention_mask, logits_to_keep=None, use_cache=True):
            self.calls.append((input_ids.tolist(), attention_mask.tolist(), logits_to_keep))
            assert not use_cache
            # A length-dependent operation exposes an accidental full-sequence forward.
            features = torch.nn.functional.one_hot(input_ids, 2).float() * input_ids.shape[1]
            logits = features * self.scale
            if logits_to_keep is not None:
                logits = logits[:, -logits_to_keep:] if isinstance(logits_to_keep, int) else logits[:, logits_to_keep]
            return SimpleNamespace(logits=logits)

    net = Probe()
    policy = SimpleNamespace(net=net, ids=(0, 1))
    ids = torch.tensor([[1, 0, 1, 0, 1, 1, 0]])
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    logits = Policy.forward_policy_batch(policy, {**batch, "logits_to_keep": torch.tensor([1, 5])}).logits
    assert net.calls == [([[1, 0]], [[1, 1]], 1), ([[1, 0, 1, 0, 1, 1]], [[1, 1, 1, 1, 1, 1]], 1)]
    torch.testing.assert_close(logits, torch.tensor([[[2.0, 0.0], [0.0, 6.0]]]))
    logits.sum().backward()
    torch.testing.assert_close(net.scale.grad, torch.tensor([2.0, 6.0]))
    # The ordinary SFT path still uses the entire sequence once.
    assert Policy.forward_policy_batch(policy, batch).logits.shape == (1, 7, 2)
    assert net.calls[-1] == (ids.tolist(), [[1] * 7], None)
    for positions in ([], [-1], [7], [0, 2, 4]):
        with pytest.raises(ValueError):
            Policy.forward_policy_batch(policy, {**batch, "logits_to_keep": torch.tensor(positions, dtype=torch.long)})


@pytest.mark.parametrize("corruption", [0.0011, float("nan")])
def test_replay_rejects_one_bad_action(monkeypatch, corruption):
    from types import SimpleNamespace

    from examples.harbor import train

    seq = SimpleNamespace(
        token_ids=torch.tensor([0, 1, 0, 1]),
        loss_mask=torch.tensor([0, 1, 0, 1]),
        logprobs=torch.zeros(2).log_softmax(0),
    )
    policy = SimpleNamespace(
        eval=lambda: None,
        ids=(0, 1),
        prepare_policy_batch=lambda b: b,
        forward_policy_batch=lambda _: SimpleNamespace(logits=torch.zeros(1, 2, 2)),
    )
    row = SimpleNamespace(transitions=[SimpleNamespace(recorded=object())])
    monkeypatch.setattr(train, "load_segment", lambda _: seq)
    assert train.replay(policy, row) == 0
    seq.logprobs[1] += corruption
    with pytest.raises(RuntimeError, match="absolute gaps by turn"):
        train.replay(policy, row)
