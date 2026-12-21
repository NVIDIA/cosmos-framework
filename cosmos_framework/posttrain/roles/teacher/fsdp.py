# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""A frozen FSDP teacher in its own process on the student's cards, scoring its DP share of a batch.

The teacher is an HF model built from the teacher's own checkpoint (its architecture is read from
there, never copied from the student), sharded over the teacher process group, ``requires_grad``
off, ``eval()``, with no optimizer. Between turns its shards live on the host (:class:`HostOffload`);
the driver moves it on and off the cards (``onload``/``offload``) so it never overlaps the rollout
engine, the policy or another teacher.

Every lane receives the same rows and scores its ``lpt_assign`` share (cost = scored tokens). All
lanes run the same number of forwards, a short lane running zero-weight probes, because each forward
all-gathers the shards. A lane returns only its share: the shares of all lanes partition the rows,
and the next consumer concatenates them (dispatch profiles ``mopd`` and ``agent_mopd``).

Scored positions come from the objective's own helpers, so a teacher row and the student's loss
index the same tokens: for single-turn rows ``shape_policy_input``, the packer collate and
``_scored_positions``; for recorded Harbor rows ``algorithm/mopd/recorded.py::materialize`` and the
row forward the student trains with (the recorded token ids and processed media, ``logits_to_keep``
at the predicting positions).
"""

from __future__ import annotations

from typing import Any

import torch

from cosmos_framework.posttrain.algorithm.mopd.recorded import converged_forward
from cosmos_framework.posttrain.algorithm.opd import _prepare_forward_inputs, _scored_positions
from cosmos_framework.posttrain.algorithm.ppo.row_objective import row_logits
from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
    forward_policy,
    policy_logits,
    prepare_policy_capability,
)
from cosmos_framework.posttrain.data.packer.decoder_only_llm import shape_policy_input
from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError
from cosmos_framework.posttrain.schema import TeacherSignal, Trajectory
from cosmos_framework.posttrain.utils.dist import run_rank_converged
from cosmos_framework.posttrain.utils.residency import HostOffload
from cosmos_framework.posttrain.workers.train_order import lpt_assign, lpt_rank_share

# Scored rows per fp32 log-softmax block: bounds the transient to ROWS x V x 4 bytes (~0.5 GiB at V=248k).
_LOGSOFTMAX_ROWS = 512


def _policy_input(trajectory: Trajectory, packer: Any) -> Any:
    transition = trajectory.transitions[0]
    return shape_policy_input(transition, packer, int(transition.algo_extra.get("n_ignore_prefix_tokens", 0)))


class FSDPTeacher:
    """Frozen FSDP teacher body; ``score`` returns this lane's share of the rows with signals attached.

    Args:
        model: The built HF model (``model.net`` is the FSDP-sharded module).
        packer: The student's DataPacker, which shapes the student's exact token ids.
        payload: ``"sampled"`` (realized-token logprobs) or ``"topk"`` (a ``top_k``-wide support).
        top_k: The support width for ``"topk"``.
        dp_rank: This lane's data-parallel coordinate in the teacher group.
        dp_world: The teacher group's data-parallel width.
        text_only: Score only recorded agent rows without media (MOPD ``teacher_input='recorded_text_tokens'``);
            any other row fails the batch on every lane.
    """

    partitioned = True

    def __init__(
        self,
        model: Any,
        packer: Any,
        *,
        payload: str,
        top_k: int | None,
        dp_rank: int,
        dp_world: int,
        text_only: bool = False,
    ) -> None:
        if payload not in ("sampled", "topk") or (payload == "topk") != (top_k is not None):
            raise ValueError(f"invalid teacher payload {payload!r} with top_k={top_k!r}")
        self.model = model
        self.packer = packer
        self.payload = payload
        self.top_k = top_k
        self.dp_rank, self.dp_world = int(dp_rank), int(dp_world)
        self.text_only = text_only
        self.net = getattr(model, "net", model)
        self.net.requires_grad_(False)
        self.net.eval()
        self._residency = HostOffload()
        self._last_batch_stats: dict[str, float | int] | None = None

    def onload(self) -> float:
        """Bring the shards back to this lane's card. Returns the MiB moved."""
        return self._residency.onload()

    def offload(self) -> float:
        """Park the shards on the host and release the card. Returns the MiB moved."""
        return self._residency.offload([self.net])

    def offloaded(self) -> bool:
        return self._residency.offloaded

    def score(self, trajectories: list[Trajectory]) -> list[Trajectory]:
        """Attach a signal to every scored row of this lane's share; returns the share."""
        self._last_batch_stats = None
        if self._residency.offloaded:
            raise TeacherContractError("FSDP teacher asked to score while its shards are on the host")
        recorded = {trajectory.transitions[0].recorded is not None for trajectory in trajectories}
        if len(recorded) > 1:
            raise TeacherContractError("FSDP teacher batch mixes recorded and single-turn rows")
        # Every lane receives the same rows, so every lane refuses together.
        if self.text_only and False in recorded:
            raise TeacherContractError("a text-only FSDP teacher scores recorded agent rows only")
        if recorded == {True}:
            return self._score_recorded(trajectories)
        device = next(self.net.parameters()).device
        inputs = run_rank_converged(
            lambda: {trajectory.id: _policy_input(trajectory, self.packer) for trajectory in trajectories},
            "FSDP teacher input shaping",
        )
        widths = {key: sum(value.logprob_masks[:-1]) for key, value in inputs.items()}
        plan = lpt_assign(trajectories, self.dp_world, cost=lambda trajectory: widths[trajectory.id])
        own = plan[self.dp_rank]
        probe = inputs[trajectories[0].id] if trajectories else None
        scored_rows = scored_tokens = 0
        with torch.inference_mode():
            for index in range(max(len(share) for share in plan)):
                trajectory = own[index] if index < len(own) else None
                batch, input_ids, masks = _prepare_forward_inputs(
                    self.packer,
                    [inputs[trajectory.id]] if trajectory is not None and widths[trajectory.id] > 0 else [],
                    probe,
                    device,
                    context="FSDP teacher forward preparation",
                )  # [1,L], [1,L] or None
                batch = run_rank_converged(
                    lambda batch=batch: prepare_policy_capability(self.model, batch),
                    "FSDP teacher policy capability preflight",
                )
                logits = policy_logits(forward_policy(self.model, self.net, batch), input_ids, owner="teacher")
                # Every lane enters this converged step, a probe lane with nothing to compute, so the
                # verdict collective stays in lockstep with the lanes that score a row.
                signal = run_rank_converged(
                    lambda logits=logits, input_ids=input_ids, masks=masks: (
                        self._signal(logits, input_ids, masks) if masks is not None else None
                    ),
                    "FSDP teacher signal",
                )
                if trajectory is None or signal is None:
                    continue
                trajectory.transitions[0].targets = signal
                scored_rows += 1
                scored_tokens += widths[trajectory.id]
        self._report(scored_rows, scored_tokens, device)
        return own

    def _score_recorded(self, rows: list[Trajectory]) -> list[Trajectory]:
        """Recorded Harbor rows: this lane's token-balanced share, scored at each row's root-chain actions."""
        device = next(self.net.parameters()).device
        own, width = lpt_rank_share(rows, dp_rank=self.dp_rank, dp_world=self.dp_world)
        scored_rows = scored_tokens = 0
        with torch.inference_mode():
            for index in range(width):
                trajectory = own[index] if index < len(own) else None
                forward = converged_forward(
                    trajectory, "FSDP teacher recorded row materialization", text_only=self.text_only
                )
                logits = row_logits(self.model, forward)  # [1,N,V], or the probe's [1,1,V]
                signal = run_rank_converged(
                    lambda logits=logits, forward=forward: (
                        self._signal_at(logits[0], forward.actions.to(device)) if forward is not None else None
                    ),
                    "FSDP teacher signal",
                )
                if trajectory is None or forward is None:
                    continue
                trajectory.transitions[0].targets = signal
                scored_rows += 1
                scored_tokens += int(forward.predict.numel())
        self._report(scored_rows, scored_tokens, device)
        return own

    def _report(self, scored_rows: int, scored_tokens: int, device: torch.device) -> None:
        counts = torch.tensor([scored_rows, scored_tokens], dtype=torch.long, device=device)  # [2]
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)  # every lane reports the whole batch, identically
        self._last_batch_stats = {
            "train/opd_teacher_scored_sequences": int(counts[0]),
            "train/opd_teacher_scored_tokens": int(counts[1]),
        }

    def _signal(self, logits: torch.Tensor, input_ids: torch.Tensor, masks: torch.Tensor) -> TeacherSignal:
        """The payload at this row's scored positions, from untempered full-vocabulary logprobs."""
        scored_logits, sampled_ids = _scored_positions(logits, input_ids, masks, 1.0)  # [N,V], [N]
        return self._signal_at(scored_logits, sampled_ids)

    def _signal_at(self, scored_logits: torch.Tensor, sampled_ids: torch.Tensor) -> TeacherSignal:
        """The payload from the logits at the scored positions ([N,V]) and the tokens they predict ([N])."""
        values, ids = [], []
        for start in range(0, scored_logits.shape[0], _LOGSOFTMAX_ROWS):
            block = torch.log_softmax(scored_logits[start : start + _LOGSOFTMAX_ROWS].float(), dim=-1)  # [n,V]
            if self.payload == "sampled":
                values.append(block.gather(-1, sampled_ids[start : start + _LOGSOFTMAX_ROWS, None])[:, 0])  # [n]
            else:
                assert self.top_k is not None  # Validated with the payload at construction.
                top = block.topk(int(self.top_k), dim=-1)
                values.append(top.values)  # [n,K]
                ids.append(top.indices)  # [n,K]
        if self.payload == "sampled":
            return TeacherSignal(sampled_logprobs=torch.cat(values).cpu())  # [N]
        return TeacherSignal(topk_ids=torch.cat(ids).cpu(), topk_logprobs=torch.cat(values).cpu())  # [N,K]

    def batch_stats(self) -> dict[str, float | int]:
        """The whole batch's report of the latest successful :meth:`score`, identical on every lane."""
        if self._last_batch_stats is None:
            raise RuntimeError("no completed teacher report; score must succeed first")
        stats, self._last_batch_stats = self._last_batch_stats, None
        return stats
