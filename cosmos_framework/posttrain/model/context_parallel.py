# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Context-parallel forwards: PPO episodes of a native Qwen3-VL, and agent rows (``gather_owned``).

The framework's shared CP (``cosmos_framework.parallelism.vlm_context_parallel``) owns the
attention exchange, the token slicing and the reassembly of per-position scores (``shard_sequence``,
``SequenceShard.owned``, ``gather_window``, ``gather_rows``). This module finds the CP group a PPO role's
model is bound to, refuses what PPO context parallelism does not support yet, and turns one ``[1,P+T]``
PPO episode into the slice a CP rank forwards.

Every rank of a CP group forwards every episode of its shard, and every rank backpropagates
through its slice even when it holds no response token: the attention all-to-all is a collective
in the backward as well as the forward.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist

from cosmos_framework.parallelism.vlm_context_parallel import SequenceShard, shard_sequence
from cosmos_framework.posttrain.model.parallel_dims import context_parallel_size

_TEXT_INPUT_KEYS = frozenset({"input_ids", "attention_mask"})


def context_parallel_group(model: Any) -> dist.ProcessGroup | None:
    """The CP process group ``apply_cp`` bound to a role model's native root, or None.

    Accepts the model as a PPO role holds it: the native module, a policy adapter (``.net``) or a
    value model wrapping one (``.base_model.net``).
    """
    for candidate in (model, getattr(model, "net", None), getattr(getattr(model, "base_model", None), "net", None)):
        group = getattr(candidate, "_cosmos_cp_group", None)
        if group is not None:
            return group
    return None


def refuse_context_parallel_rows(recorded_rows: bool, parallel_dims: Any) -> None:
    """Refuse recorded agent rows on a context-parallel role.

    Every rank scores and gathers whole rows (``algorithm/ppo/rows.py``): nothing slices them for the
    CP attention exchange or counts a CP group once.
    """
    if recorded_rows and context_parallel_size(parallel_dims) > 1:
        raise NotImplementedError(
            f"recorded PPO rows do not support context parallelism yet (cp={context_parallel_size(parallel_dims)})"
        )


def shard_episode_inputs(inputs: Mapping[str, Any], group: dist.ProcessGroup) -> tuple[dict[str, Any], SequenceShard]:
    """Pad one text episode on the right to a multiple of the CP degree and keep this rank's slice.

    Packer bookkeeping such as ``logprob_masks`` never reaches the model and is dropped; any other
    model input (media, a routing-replay record) is refused rather than forwarded unsliced.

    Returns:
        The slice's ``input_ids``, ``attention_mask`` and global mRoPE ``position_ids``, and where
        the slice sits in the episode.
    """
    # Deferred: the Qwen3-VL module pulls in the weight-transfer stack the objectives never need.
    from cosmos_framework.posttrain.model.qwen3_vl import NON_MODEL_BATCH_KEYS

    unsupported = sorted(set(inputs) - _TEXT_INPUT_KEYS - NON_MODEL_BATCH_KEYS)
    if unsupported:
        raise NotImplementedError(f"context-parallel PPO forwards text-only episodes; got model inputs {unsupported}")
    return shard_sequence(inputs["input_ids"], group, position_axes=3, attention_mask=inputs.get("attention_mask"))


class _GatherOwned(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, values: torch.Tensor, index: torch.Tensor, count: int, group: dist.ProcessGroup
    ) -> torch.Tensor:  # values [M], index [M] -> [count]
        ctx.save_for_backward(index)
        whole = values.new_zeros(count)  # [count]
        whole[index] = values
        dist.all_reduce(whole, group=group)  # one owner per position: adding zeros is exact
        return whole

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:  # [count] -> [M]
        (index,) = ctx.saved_tensors
        return gradient[index], None, None, None


def gather_owned(
    values: torch.Tensor, index: torch.Tensor, count: int, group: dist.ProcessGroup
) -> torch.Tensor:  # values [M], index [M] -> [count]
    """Reassemble ``count`` per-position values from the CP ranks that own them, differentiably.

    Each position has exactly one owner, whose ``values`` hold it at ``index``. Backward hands each rank the gradient
    of its own positions only, with no communication: every rank of the group must compute the same function of the
    result (the whole-row loss), so that the group's gradients add up to the row's once. A rank that owns no position
    passes an empty ``values`` still connected to its forward, whose collectives its backward must enter.
    """
    return _GatherOwned.apply(values, index, count, group)


__all__ = [
    "context_parallel_group",
    "gather_owned",
    "refuse_context_parallel_rows",
    "shard_episode_inputs",
]
