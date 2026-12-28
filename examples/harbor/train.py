# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""One synchronous Harbor GRPO update, replica publication and independent SFT consumption."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from cosmos_framework.posttrain.algorithm import agent_grpo, sft
from cosmos_framework.posttrain.data.datasets.sft import JSONLSFTDataset, normalize_row
from cosmos_framework.posttrain.data.packer.agent_episode import load_segment, read_sft_episode, root_sft_segments
from cosmos_framework.posttrain.data.packer.sft import build_sft_packer
from cosmos_framework.posttrain.roles.env.agent_episodes import AgentEpisodeRole, AttemptRecord
from cosmos_framework.posttrain.roles.env.sft import SFTDatasetEnv
from cosmos_framework.posttrain.roles.trainer.llm import LLMTrainer
from examples.harbor.collect import Attempt, collect, write
from examples.harbor.policy import TEMPLATE, Policy, optimizer, save_step
from examples.harbor.trajectory import SAMPLING, weights_digest


def admitted(attempts: list[Attempt], size: int):
    if (
        len(attempts) != size
        or len({a.session for a in attempts}) != size
        or len({a.root for a in attempts}) != 1
        or {a.name for a in attempts} != {f"slot-{i:03d}" for i in range(size)}
        or len({a.group for a in attempts}) != 1
        or any(a.version != 0 or a.purpose != "training" for a in attempts)
        or {a.reward for a in attempts} != {0.0, 1.0}
    ):
        raise ValueError("Need a complete, same-version training group with both binary scores")
    for attempt in attempts:
        attempt.verify()
    if json.loads((attempts[0].root / "registration.json").read_bytes())["count"] != size:
        raise ValueError("Group length differs from its registration")
    role = AgentEpisodeRole(SAMPLING, max_tokens=1024, group_size=size)
    records = [AttemptRecord(a.session, a.group, "completed", a.reward, str(a.directory)) for a in attempts]
    gates = role.admit(records, 0)
    if len(gates) != size or any(
        not v.admitted
        or v.filtered
        or v.trained_tokens != 2
        or v.untrained_refusals
        or v.oldest_weight_version != 0
        or v.newest_weight_version != 0
        for v in gates
    ):
        raise ValueError(f"Admission failed: {[v.reason for v in gates]}")
    rows = role.rows(records)
    if len(rows) != size or {r.session for r in rows} != {a.session for a in attempts}:
        raise ValueError("Incomplete training rows")
    mean = sum(a.reward for a in attempts) / size
    rewards = {a.session: a.reward for a in attempts}
    for row in rows:
        (step,) = row.transitions
        seq = load_segment(step.recorded)
        expected = (rewards[row.session] - mean) / (math.sqrt(mean * (1 - mean)) + 1e-6)
        if not (
            step.recorded.weight_version == 0
            and int(seq.loss_mask.sum()) == seq.logprobs.numel() == 2
            and torch.isfinite(seq.logprobs).all()
            and math.isclose(float(step.advantage), expected, abs_tol=1e-5)
        ):
            raise ValueError("Invalid masks, log probabilities or advantage")
    return rows


@torch.no_grad()
def replay(policy: Policy, row) -> float:
    """Check the learner at every sampled action before the first optimizer step."""
    seq = load_segment(row.transitions[0].recorded)
    ids = seq.token_ids.long().unsqueeze(0)
    index = seq.loss_mask.nonzero().flatten()
    if index.numel() != 2 or index.min() < 1 or index[-1] != ids.shape[1] - 1:
        raise ValueError("Unexpected positions")
    tokens = ids[0, index]
    if not set(tokens.tolist()).issubset(policy.ids):
        raise ValueError("Off-support action")
    policy.eval()
    batch = policy.prepare_policy_batch(
        dict(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=index - 1)
    )
    logits = policy.forward_policy_batch(batch).logits[0]
    logp = (logits.float() / SAMPLING.temperature).log_softmax(-1)
    errors = (logp.gather(1, tokens[:, None].to(logp.device)).flatten().cpu() - seq.logprobs).abs()
    if not torch.isfinite(errors).all() or errors.max() > 1e-3:
        raise RuntimeError(
            f"Learner does not reproduce sampled action probabilities: "
            f"absolute gaps by turn={errors.tolist()}, tolerance=0.001, "
            f"nonfinite gaps={int((~torch.isfinite(errors)).sum())}, action offsets={index.tolist()}, "
            f"matmul precision={torch.get_float32_matmul_precision()}"
        )
    return float(errors.max())


def rl_step(policy: Policy, rows, out: Path) -> dict:
    gap = max(replay(policy, row) for row in rows)
    cfg = SimpleNamespace(
        loss_type="prompt-mean-token-mean",
        kl_beta=0.0,
        temperature=SAMPLING.temperature,
        use_rollout_logprobs_for_loss=True,
        epsilon_low=0.2,
        epsilon_high=0.2,
        lower_bound_ratio=0.0,
    )
    opt = optimizer(policy)
    initial = policy.net.model.norm.weight.detach().clone()
    trainer = LLMTrainer(policy, agent_grpo.make_recorded_objective(cfg), opt, grad_accum=len(rows))
    metrics = [trainer.train([row]) for row in rows]
    tokens = sum(m["train/trained_tokens"] for m in metrics)
    losses = [float(m["train/loss"]) for m in metrics]
    gaps = [float(m["train/train_rollout_logprob_abs_diff"]) for m in metrics]
    if tokens != 2 * len(rows) or not all(math.isfinite(x) for x in losses + gaps) or max(gaps) > 1e-3:
        raise RuntimeError(f"Train and rollout mismatch ({tokens}, {gaps})")
    return dict(
        **save_step(policy, opt, initial, out / "grpo.pt"),
        loss=sum(losses) / len(losses),
        trained_tokens=tokens,
        max_mean_logprob_gap=max(gaps),
        segments=len(rows),
        max_token_logprob_gap=gap,
    )


def sft_step(policy: Policy, model: Path, attempt: Attempt, row, out: Path) -> dict:
    if attempt.purpose != "training" or attempt.reward != 1.0:
        raise ValueError("Supervision requires a successful training attempt")
    attempt.verify()
    if row.session != attempt.session:
        raise ValueError("Missing corresponding RL trajectory")
    seq = load_segment(row.transitions[0].recorded)
    path = attempt.root / "sft_trajectories" / attempt.session
    trace = json.loads((path / "trace.json").read_bytes())
    metadata = trace["metadata"]
    if (
        metadata["purpose"] != "training"
        or metadata["weight_version"] != 0
        or metadata["group_id"] != attempt.group
        or metadata["episode_id"] != f"{attempt.group}-{attempt.name}"
        or metadata["resource_identity"] != json.loads((attempt.root / "policy.json").read_bytes())
    ):
        raise ValueError("Mismatched supervision identity")
    episode = read_sft_episode(path, sampling=SAMPLING)
    (segment,) = root_sft_segments(episode)
    if (
        episode.session_id != attempt.session
        or episode.truncated
        or len(episode.segments) != 1
        or [m["role"] for m in segment.messages] != ["user", "assistant", "user", "assistant"]
    ):
        raise ValueError("Expected one complete two-action episode")
    # This producer owns exactly one sealed text segment. Reuse the public reader and JSONL normalizer.
    data = out / "train.jsonl"
    write(data, normalize_row({"messages": segment.messages, "tools": segment.tools}, None, label=segment.segment_id))
    dataset = JSONLSFTDataset(str(data))
    env = SFTDatasetEnv(dataset, shuffle=False)
    batch = env.get_samples(1)
    packer = build_sft_packer(str(model), max_length=1024, chat_template=str(TEMPLATE))
    sample = packer.sft_process_sample(batch[0].transitions[0].targets)
    target = [v for v in sample.labels[1:] if v != -100]
    actions = seq.loss_mask.nonzero().flatten().tolist()
    stop = packer.tokenizer.convert_tokens_to_ids("<|im_end|>")
    labels = {i: v for i, v in enumerate(sample.labels) if v != -100}
    expected = {i: int(seq.token_ids[i]) for i in actions}
    expected.update({i + 1: stop for i in actions})
    if (
        len(target) != 4
        or list(sample.input_ids[: len(seq.token_ids)]) != seq.token_ids.tolist()
        or labels != expected
        or any(sample.input_ids[i] != v for i, v in labels.items())
    ):
        raise ValueError("SFT tokens or labels differ from the two recorded actions and stop markers")
    opt = optimizer(policy)
    initial = policy.net.model.norm.weight.detach().clone()
    metrics = LLMTrainer(policy, sft.make_objective(packer), opt).train(batch)
    loss = float(metrics["train/loss_avg"])
    if metrics["train/valid_token_count"] != len(target) or not 0 < loss < float("inf") or env.cursor.consumed != 1:
        raise RuntimeError("Bad SFT update")
    return dict(
        **save_step(policy, opt, initial, out / "sft.pt"),
        loss=loss,
        supervised=len(target),
        tokens=len(sample.input_ids),
        attempt=attempt.name,
        group=attempt.group,
        session=attempt.session,
    )


def run(model: Path, out: Path, device: str, seed: int, size: int, draws: int):
    if not 2 <= size <= 32 or not 1 <= draws <= 8 or not 0 <= seed < 2**63:
        raise ValueError("Expected 2..32 repeats, 1..8 groups and a nonnegative seed")
    out.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator().manual_seed(seed)
    policy = Policy(model, device)
    initial = policy.net.model.norm.weight.detach().clone()
    replica = policy.replica()
    first = policy.publish(replica, 0, model)
    scores = []
    for index in range(draws):
        group = collect(out / f"draw-{index}", first, size, seed + index, generator, split="train")
        scores.append([a.reward for a in group])
        print("Training draw", index, scores[-1], flush=True)
        if set(scores[-1]) == {0.0, 1.0}:
            break
    else:
        raise RuntimeError("No informative group within draw budget. No optimizer step.")
    rows = admitted(group, size)
    rl = rl_step(policy, rows, out)
    second = policy.publish(replica, 1, model)
    if first.resource_identity["weights_sha256"] == second.resource_identity["weights_sha256"]:
        raise RuntimeError("Published parameters did not change")
    (witness,) = collect(out / "after", second, 1, seed, generator, split="eval")
    if witness.version != 1 or witness.purpose != "evaluation":
        raise RuntimeError("Missing post-update request")
    # Reset the only trainable tensor before fitting the independent positive SFT example.
    with torch.no_grad():
        policy.net.model.norm.weight.copy_(initial)
    if weights_digest(policy.net) != first.resource_identity["weights_sha256"]:
        raise RuntimeError("SFT base does not match the behavior policy")
    success = next(a for a in group if a.reward == 1)
    supervised = sft_step(policy, model, success, next(row for row in rows if row.session == success.session), out)
    report = dict(
        device=device,
        seed=seed,
        group_size=size,
        scores=scores,
        selected=group[0].group,
        before=first.resource_identity,
        after=second.resource_identity,
        post_sync=dict(
            purpose=witness.purpose, version=witness.version, session=witness.session, reward=witness.reward
        ),
        grpo=rl,
        sft=supervised,
        trainable="model.norm.weight",
    )
    write(out / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=1089)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-draws", type=int, default=2)
    args = p.parse_args()
    print(
        json.dumps(
            run(
                args.model.resolve(strict=True),
                args.out.absolute(),
                args.device,
                args.seed,
                args.group_size,
                args.max_draws,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
