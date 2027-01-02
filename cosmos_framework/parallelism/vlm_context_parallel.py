# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared Ulysses communication and sequence ownership for native VLMs."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from cosmos_framework.model.reasoner.parallel_spec import ContextParallelBatchPolicy

_Row = TypeVar("_Row")


def _all_to_all(tensor: torch.Tensor, group: dist.ProcessGroup, scatter_dim: int, gather_dim: int) -> torch.Tensor:
    size = dist.get_world_size(group)
    if tensor.shape[scatter_dim] % size:
        raise ValueError("Ulysses scatter dimension must be divisible by CP size")
    chunks = tensor.chunk(size, dim=scatter_dim)
    shape = chunks[0].shape
    packed = torch.cat([chunk.contiguous().view(-1) for chunk in chunks])
    received = torch.empty_like(packed)
    dist.all_to_all_single(received, packed, group=group)
    return torch.cat([chunk.view(shape) for chunk in received.chunk(size)], dim=gather_dim).contiguous()


class _SequenceAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, tensor: torch.Tensor, group: dist.ProcessGroup, scatter_dim: int, gather_dim: int
    ) -> torch.Tensor:
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        return _all_to_all(tensor, group, scatter_dim, gather_dim)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        return _all_to_all(gradient, ctx.group, ctx.gather_dim, ctx.scatter_dim), None, None, None


def sequence_all_to_all(
    tensor: torch.Tensor, group: dist.ProcessGroup, *, scatter_dim: int, gather_dim: int
) -> torch.Tensor:
    """Swap sequence shards for head shards; the backward performs the inverse."""
    return _SequenceAllToAll.apply(tensor, group, scatter_dim, gather_dim)


def sequence_all_to_all_dtensor(
    tensor: torch.Tensor, mesh: DeviceMesh, *, scatter_dim: int, gather_dim: int
) -> torch.Tensor:
    """Traceable Ulysses exchange using the same DTensor redistribution as VFM CP.

    The input's gather dimension is sharded across the CP mesh. Redistributing to a
    shard on the scatter dimension gathers the sequence and partitions the heads;
    autograd applies the inverse redistribution in backward.
    """
    distributed = DTensor.from_local(tensor, mesh, [Shard(gather_dim)], run_check=False)  # [B,H,T,D] or [B,T,H,D]
    redistributed = distributed.redistribute(mesh, [Shard(scatter_dim)])  # [B,H_cp,T,D] or [B,T_cp,H,D]
    return redistributed.to_local()  # [B,H_cp,T,D] or [B,T_cp,H,D]




def shard_text_batch(
    data: dict[str, Any], group: dist.ProcessGroup, *, position_axes: int | None = None
) -> dict[str, Any]:
    """Slice replicated text inputs, global positions, and pre-shifted next-token labels.

    The loader must replicate each logical sample across adjacent CP ranks. Shift ordinary
    labels before slicing. A pack plan already supplies the target for each input position.
    Every CP shard keeps the full model; FSDP still averages gradients over WORLD.
    """
    size = dist.get_world_size(group)
    if data.get("context_parallel_size") != size:
        raise ValueError("CP requires a loader that replicates each sample within its CP group")
    packed = data.get("cu_seq_lens_q") is not None
    if data.get("true_packing", False):
        raise ValueError("Prepare global packed positions and boundaries before CP slicing")
    if any(
        data.get(key) is not None
        for key in (
            "pixel_values",
            "pixel_values_videos",
            "image_grid_thw",
            "video_grid_thw",
            "inputs_embeds",
            "past_key_values",
            "cache_position",
            "audio_values",
            "input_features",
        )
    ):
        raise NotImplementedError("Text CP requires token inputs without media or KV cache")
    if not packed and data.get("position_ids") is not None:
        raise ValueError("Unpacked text CP computes its own global positions")
    if packed and data.get("cu_seq_lens_q") is not data.get("cu_seq_lens_k"):
        raise ValueError("Packed CP requires shared global Q/KV boundaries")
    ids, labels, mask = data["input_ids"], data["labels"], data["attention_mask"]
    if ids.ndim != 2 or ids.shape[0] != 1 or labels.shape != ids.shape or mask.shape != ids.shape:
        raise ValueError("Text CP requires aligned [1,T] input_ids, labels and attention_mask")
    if ids.shape[1] % size:
        raise ValueError("Global sequence length must be divisible by CP size")
    if bool(((mask != 0) & (mask != 1)).any()) or bool((mask[:, 1:] > mask[:, :-1]).any()):
        raise ValueError("Text CP accepts right padding only")
    if bool((labels[mask == 0] != -100).any()):
        raise ValueError("Padding labels must be ignored")
    local_length = ids.shape[1] // size
    start = dist.get_rank(group) * local_length
    section = slice(start, start + local_length)
    targets = labels  # [B,T]
    if not data.get("labels_are_next_token_targets", False):
        targets = torch.cat([labels[:, 1:], torch.full_like(labels[:, :1], -100)], dim=1)  # [B,T]
    positions = data.get("position_ids") if packed else (mask.long().cumsum(-1) - 1).clamp(min=0)
    if not packed and position_axes is not None:
        positions = positions.unsqueeze(0).expand(position_axes, -1, -1)
    expected_shape = (1, ids.shape[1]) if position_axes is None else (position_axes, 1, ids.shape[1])
    if not isinstance(positions, torch.Tensor) or positions.shape != expected_shape:
        raise ValueError("Packed CP requires complete native per-conversation positions")
    output = dict(data)
    output.update(
        input_ids=ids[:, section].contiguous(),
        labels=targets[:, section].contiguous(),
        attention_mask=mask[:, section].contiguous(),
        position_ids=positions[..., section].contiguous(),
    )
    return output


def context_parallel_router_mean(
    local_mean: torch.Tensor, local_tokens: torch.Tensor, group: dist.ProcessGroup
) -> torch.Tensor:
    """Scale a shard's router mean so WORLD averaging recovers each full sample mean."""
    sequence_tokens = local_tokens.detach().clone()
    dist.all_reduce(sequence_tokens, group=group)
    return local_mean * (local_tokens * dist.get_world_size(group) / sequence_tokens.clamp_min(1))


def prepare_context_parallel_batch(
    data: dict[str, Any], group: dist.ProcessGroup, *, policy: ContextParallelBatchPolicy
) -> dict[str, Any]:
    """Keep media and full tokens until fusion, but shift/shard labels before CE.

    The caller must supply identical preprocessed media within each CP group.
    This first version does not distribute raw-media decoding or vision encoding.
    """
    if policy.requires_packed and data.get("cu_seq_lens_q") is None:
        raise ValueError("This native CP integration requires true-packed inputs")
    media_keys = ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")
    has_media = any(data.get(key) is not None for key in media_keys)
    if not policy.keep_full_inputs and (not has_media or not policy.allow_multimodal):
        return shard_text_batch(data, group, position_axes=policy.position_axes)
    if data.get("cache_position") is not None:
        raise NotImplementedError("Multimodal CP requires a complete training sequence without cache")
    # Reuse shape, padding, replication, unsupported-input and boundary-target checks.
    local = shard_text_batch(
        {key: value for key, value in data.items() if key not in media_keys}, group, position_axes=policy.position_axes
    )
    output = dict(data)
    output["labels"] = local["labels"]
    output["context_parallel_token_mask"] = local["attention_mask"]
    return output


def local_token_span(length: int, group: dist.ProcessGroup) -> tuple[int, int]:
    """Start and width of the contiguous slice of a ``length``-token row that this CP rank forwards.

    The decoder slice (:func:`shard_decoder_inputs`) and span-local media encoding use the same span.
    """
    local_length = length // dist.get_world_size(group)
    return dist.get_rank(group) * local_length, local_length


def shard_decoder_inputs(
    inputs: dict[str, Any], group: dist.ProcessGroup, *, position_axes: int | None, clone_embeddings: bool = False
) -> dict[str, Any]:
    """Shard after complete media fusion and native global position calculation.

    Visual rows in DeepStack tensors are compressed (text rows are absent), so
    select by global visual-token positions rather than the decoder row slice.
    Empty selections retain their autograd connection to every vision module.
    FSDP WORLD averaging and the CP-scaled objective perform gradient
    aggregation; an additional vision-gradient all-reduce would double count.

    ``clone_embeddings`` remains accepted for caller compatibility. All integrations
    now copy embeddings to normalize storage offsets and view/base metadata before
    compiled decoder blocks, and to protect the fused buffer from in-place changes.
    Global packed boundaries and all nonsequence arguments pass through intact.
    """
    size = dist.get_world_size(group)
    hidden, positions = inputs.get("inputs_embeds"), inputs.get("position_ids")
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[0] != 1:
        raise ValueError("CP requires complete fused embeddings shaped [1,T,H]")
    length = hidden.shape[1]
    expected_shape = (1, length) if position_axes is None else (position_axes, 1, length)
    if length % size or not isinstance(positions, torch.Tensor) or positions.shape != expected_shape:
        raise ValueError("CP requires divisible tokens and complete native positions")
    start, local_length = local_token_span(length, group)
    section = slice(start, start + local_length)
    output = dict(inputs)
    # This eager CP boundary precedes compiled decoder blocks. Contiguous slices
    # can retain nonzero storage offsets, unlike later blocks' fresh outputs;
    # normalize them so shared compiled graphs see one input-offset layout.
    # Copy even zero-offset slices so view/base metadata is uniform across ranks.
    output["inputs_embeds"] = hidden[:, section].clone(memory_format=torch.contiguous_format)
    output["position_ids"] = positions[..., section].contiguous()
    for key in ("attention_mask", "padding_mask", "visual_pos_masks"):
        value = output.get(key)
        if value is not None:
            if not isinstance(value, torch.Tensor) or value.shape != (1, length):
                raise ValueError(f"CP requires a full [1,T] {key}")
            output[key] = value[:, section].contiguous()
    features = inputs.get("deepstack_visual_embeds")
    if features is not None:
        visual = inputs.get("visual_pos_masks")
        if not isinstance(visual, torch.Tensor):
            raise ValueError("Compressed visual features require the full visual token mask")
        visual_positions = visual[0].nonzero(as_tuple=True)[0]
        selected = (visual_positions >= start) & (visual_positions < start + local_length)
        if any(value.shape[0] != visual_positions.numel() for value in features):
            raise ValueError("DeepStack rows must match all global visual tokens")
        output["deepstack_visual_embeds"] = [value[selected].contiguous() for value in features]
    return output


@dataclass(frozen=True)
class SequenceShard:
    """The slice ``[start, start + width)`` of one right-padded sequence that a CP rank forwards."""

    start: int
    width: int
    length: int  # the unpadded sequence length

    def owned(self, first: int, count: int) -> tuple[list[int], list[int]]:
        """Of the global positions ``first ... first+count-1``, the ones this slice holds.

        The window must lie inside the sequence; clipping it would score fewer positions instead.

        Returns:
            ``(local positions, window offsets)``: indices into this slice and into the window.
        """
        if first < 0 or count < 0 or first + count > self.length:
            raise ValueError(f"window [{first}, {first + count}) lies outside the {self.length}-token sequence")
        low = max(first, self.start)
        high = min(first + count, self.start + self.width)
        positions = range(low, high)
        return [position - self.start for position in positions], [position - first for position in positions]


def shard_sequence(
    input_ids: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    position_axes: int | None,
    attention_mask: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], SequenceShard]:
    """Pad one unpadded ``[1,L]`` text sequence on the right to a multiple of the CP degree; keep this rank's slice.

    For a model whose spec declares an ``external_objective``: the caller scores the shard-local outputs
    itself, and ``SequenceShard.owned`` names the positions of a scoring window that this slice holds.

    Returns:
        The slice's ``input_ids``, ``attention_mask`` and global ``position_ids``, and where the slice sits in
        the sequence.
    """
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"CP forwards one [1,L] sequence at a time, got {input_ids!r}")
    if attention_mask is not None and not bool((attention_mask != 0).all()):
        raise ValueError("CP sequences must be unpadded")
    size = dist.get_world_size(group)
    length = int(input_ids.shape[1])
    padded_length = length + (-length) % size
    ids = input_ids.new_zeros((1, padded_length))  # [1,L]
    ids[:, :length] = input_ids
    mask = torch.zeros((1, padded_length), dtype=torch.long, device=input_ids.device)  # [1,L]
    mask[:, :length] = 1
    local = shard_text_batch(
        {"input_ids": ids, "labels": torch.full_like(ids, -100), "attention_mask": mask, "context_parallel_size": size},
        group,
        position_axes=position_axes,
    )
    width = padded_length // size
    shard = SequenceShard(start=dist.get_rank(group) * width, width=width, length=length)
    return {key: local[key] for key in ("input_ids", "attention_mask", "position_ids")}, shard


def gather_window(values: torch.Tensor, offsets: Sequence[int], count: int, group: dist.ProcessGroup) -> torch.Tensor:
    """Reassemble a ``[count]`` per-position window from the CP ranks that own its positions.

    Each position has exactly one owner, so a sum over zero-filled windows is exact.
    """
    if values.shape != (len(offsets),):
        raise ValueError(f"window values {tuple(values.shape)} do not match {len(offsets)} owned positions")
    window = torch.zeros(count, dtype=torch.float64, device=values.device)  # [count]
    if offsets:
        window[torch.tensor(list(offsets), dtype=torch.long, device=values.device)] = values.detach().double()
    dist.all_reduce(window, group=group)
    return window


def gather_rows(rows: Sequence[_Row], offsets: Sequence[int], count: int, group: dist.ProcessGroup) -> list[_Row]:
    """Reassemble ``count`` per-position rows from the CP ranks that own them."""
    if len(rows) != len(offsets):
        raise ValueError(f"{len(rows)} rows do not match {len(offsets)} owned positions")
    gathered: list[Any] = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, (tuple(offsets), tuple(rows)), group=group)
    merged: list[Any] = [None] * count
    owned = [False] * count  # apart from the rows, which may themselves be None
    for owned_offsets, owned_rows in gathered:
        for offset, row in zip(owned_offsets, owned_rows, strict=True):
            if owned[offset]:
                raise RuntimeError(f"context-parallel row gather saw position {offset} on two ranks")
            owned[offset] = True
            merged[offset] = row
    if not all(owned):
        raise RuntimeError("context-parallel row gather left a position without an owner")
    return merged
