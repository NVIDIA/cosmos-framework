# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Causal multiview replay on cuDNN FlexAttention interval plans.

For decomposed replay without a radar visibility table, the three partitions below are
evaluated once per pack over metadata runs rather than a token-pair mask. Radar-aware TF
uses the physical time window and visibility table, including allowed control-to-history
reads. All-views replay applies only the shared role, caption, sample and causality rules.

* same view: the shared replay predicate within a query's own view;
* cross view (decomposed scope only): non-control queries read non-control keys of other views
  at the same camera-anchored instant, or within a past capture-time window;
* captions: the caption keys the replay predicate admits.

Each visible key is counted once. (The removed gapped/maskless implementation merged the
partitions by log-sum-exp and, unless the now-removed ``deduplicate_cross_view`` flag was set,
counted a same-view key that also matched the cross-view rule twice; a single mask cannot express
that.)

Every query run sees a union of key runs, so each query row is a short list of key intervals in
the global ``[UND | GEN | clean memory]`` stream: exactly the cuDNN Flex endpoint format. One
plan is built per pack outside the decoder and shared by every layer. The native forward and
backward are opaque operators, so a new pack is a new plan handle, never a recompile.

cuDNN Flex ships kernels for SM90, SM100 and SM103 only. On other CUDA GPUs (Ada SM89 for
Sim-Auto inference), the same run table is lowered to a Triton FlexAttention block mask instead
(:class:`ReplayFlexPlan`): the visibility, and so the softmax, is the same; only the kernel differs.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, fields

import attrs
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask

from cosmos_framework.configs.base.defaults.multiview_attention import (
    CrossViewAttentionMaskConfig,
    padded_temporal_window,
)
from cosmos_framework.model.attention.flex.block_mask import (
    MaskMod,
    build_block_mask_from_metadata_runs,
)
from cosmos_framework.model.attention.flex.cudnn import (
    FLEX_CUDNN_CAPABILITIES,
    FlexCudnnPlan,
    create_flex_cudnn_plan,
    flex_cudnn_attention,
    flex_cudnn_unavailable_reason,
)
from cosmos_framework.model.attention.flex.torch_backend import FlexBackend, flex_attention
from cosmos_framework.model.mot.attention.multiview_mask import SensorMaskItem
from cosmos_framework.model.mot.causal.flex_attention import (
    _ROLE_PADDING,
    _ROLE_UND,
    TeacherForcingFlexMetadata,
    _key_stream_fields,
    _query_stream_fields,
    _stream_metadata_groups,
    _StreamFields,
    _teacher_forcing_pair_predicate,
)


@dataclass(frozen=True)
class ReplayRunVisibility:
    """Replay visibility between metadata runs, on the CPU.

    Query run ``i`` covers rows ``[q_starts[i], q_starts[i+1])`` and key run ``j`` covers keys
    ``[kv_starts[j], kv_starts[j+1])``; ``visibility[i, j]`` says whether every row of the one
    reads every key of the other.
    """

    visibility: torch.Tensor  # [R_Q,R_KV] bool on CPU
    q_starts: np.ndarray  # [R_Q+1]
    kv_starts: np.ndarray  # [R_KV+1]


@dataclass(frozen=True)
class ReplayCudnnPlan:
    """Layer-independent replay plan in global (post-Ulysses) Q/KV coordinates.

    ``runs`` is the CPU run table the native plan was lowered from, kept for inspection.
    """

    plan: FlexCudnnPlan
    q_len: int
    kv_len: int
    runs: ReplayRunVisibility


@dataclass(frozen=True)
class ReplayFlexPlan:
    """The same replay visibility as a Triton FlexAttention block mask, for GPUs cuDNN Flex has no kernel for.

    The mask covers the Q/KV streams rounded up to the backend's block size; the extra rows and keys
    form a padding run that reads and is read by nothing. ``replay_flex_attention`` pads the streams
    to match and trims the output.
    """

    block_mask: BlockMask
    backend: FlexBackend
    q_len: int
    kv_len: int
    runs: ReplayRunVisibility


# One replay plan per pack: cuDNN intervals where cuDNN Flex has kernels, else a Triton block mask.
ReplayPlan = ReplayCudnnPlan | ReplayFlexPlan


class _ConcatReplayKV(torch.autograd.Function):
    """Keep a queued clean-cache gradient from retaining the full KV gradient."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        *parts: torch.Tensor,  # each [S_part,H,D], last part is clean memory
    ) -> torch.Tensor:  # [S_total,H,D]
        ctx.lengths = tuple(part.shape[0] for part in parts)
        return torch.cat(parts)  # [S_total,H,D]

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        gradient: torch.Tensor,  # [S_total,H,D]
    ) -> tuple[torch.Tensor, ...]:  # each [S_part,H,D]
        parts = gradient.split(ctx.lengths)  # tuple[[S_part,H,D]]
        # Clean replay backpropagates after the noisy pass. Ordinary CatBackward
        # returns views, keeping caption/current-token storage alive at every
        # layer until then. Only the clean-memory slice needs independent storage.
        return (*parts[:-1], parts[-1].clone())  # tuple[[S_part,H,D]]


def cat_replay_kv(parts: list[torch.Tensor]) -> torch.Tensor:  # each [S_part,H,D]; returns [S_total,H,D]
    """Concatenate replay KV with a compact gradient for the final clean-memory part."""
    return _ConcatReplayKV.apply(*parts)  # [S_total,H,D]


def _run_fields(fields_: _StreamFields) -> tuple[_StreamFields, np.ndarray]:  # returns fields, [R+1]
    """Copy one representative per metadata run to the CPU for grouping, with the run start rows."""
    _, representatives = _stream_metadata_groups(fields_, fields_.sample_id.device)  # [S], [R]
    compact = _StreamFields(
        **{
            field.name: value[representatives].cpu()
            for field in fields(fields_)
            if (value := getattr(fields_, field.name)) is not None
        }  # each [R]; absent caption bounds keep their None defaults
    )
    return compact, np.asarray(representatives.tolist() + [fields_.sample_id.numel()])


def _instant_ids(
    fields_: _StreamFields, sensor_items: Sequence[Sequence[SensorMaskItem]]
) -> tuple[torch.Tensor, torch.Tensor]:  # returns [R], [R]
    """Use upstream camera-anchored midpoint buckets, including cached frame ids."""
    instants = torch.full_like(fields_.frame_id, -1)  # [R]
    has_cross_view = torch.zeros_like(fields_.is_control)  # [R]
    for sample, items in enumerate(sensor_items):
        camera = next((item for item in items if item.caption_access == "camera"), None)
        if camera is None:
            raise ValueError("Decomposed multiview replay requires a camera anchor in every sample.")
        view_count = len(
            {view for item in items for view in range(item.view_offset, item.view_offset + item.num_views)}
        )
        has_cross_view |= (fields_.sample_id == sample) & (view_count > 1)  # [R]
        for item in items:
            belongs = (
                (fields_.sample_id == sample)
                & (fields_.view_id >= item.view_offset)
                & (fields_.view_id < item.view_offset + item.num_views)
            )  # [R]
            bucket = torch.floor(
                (fields_.frame_id.double() + 0.5) * item.seconds_per_frame / camera.seconds_per_frame
            ).long()  # [R]
            instants = torch.where(belongs, bucket, instants)  # [R]
    return instants, has_cross_view


def _replay_pair_predicate(
    metadata: TeacherForcingFlexMetadata,
    sensor_items: Sequence[Sequence[SensorMaskItem]],
    q: _StreamFields,
    kv: _StreamFields,
    kv_real: torch.Tensor | None = None,  # [KV] bool, or None when every key is real
) -> MaskMod:
    """The replay predicate over any query/key fields: one representative per run, or one entry per token.

    The run table (cuDNN intervals and block classification) evaluates it on run representatives;
    the PyTorch FlexAttention ``mask_mod`` evaluates it on token fields. Every tensor it captures has
    the length of ``q`` or ``kv``, so under the token fields the kernel sees only stream-length
    buffers -- a table with its own length would be lifted as a dynamic scalar, which
    FlashAttention-4's CuTe kernels reject.
    """
    policy = metadata.teacher_forcing_replay_policy
    if policy.multiview_attention_scope not in ("all_views", "same_view", "decomposed"):
        raise ValueError(f"Unsupported replay scope: {policy.multiview_attention_scope!r}")
    # Full TF uses the shared physical-time predicate, including strict-past control reads.
    # The optional radar table only filters camera pairs. The former maskless decomposition
    # below excludes controls and handles camera-anchored instants.
    window = policy.decomposed_temporal_window_seconds
    full_tf_window = metadata.full_teacher_forcing and window is not None
    decomposed = policy.multiview_attention_scope == "decomposed" and not full_tf_window
    # Spatial scope is applied by the partitions below for that decomposition. Keep every
    # existing role, sample, condition, caption and causal rule in the shared replay predicate.
    role_policy = attrs.evolve(policy, multiview_attention_scope="all_views") if decomposed else policy
    # Run representatives live on CPU, while the token predicate runs on the attention device.
    visibility = metadata.radar_camera_visibility
    if visibility is not None:
        visibility = visibility.to(q.sample_id.device)
    allowed_pair = _teacher_forcing_pair_predicate(q, kv, role_policy, visibility)
    # Branch on a bool: reading the float itself inside the predicate would lift it as a dynamic scalar.
    has_window = window is not None
    if decomposed:
        q_instants, cross_enabled = _instant_ids(q, sensor_items)  # [Q], [Q]
        kv_instants, _ = _instant_ids(kv, sensor_items)  # [KV], [KV]
    if window is not None:
        # Bounds as tensors: a captured Python float becomes a dynamic SymFloat under the compiled kernel.
        lower, upper = (
            torch.tensor(bound, dtype=q.timestamp.dtype, device=q.timestamp.device)
            for bound in padded_temporal_window((0.0, window))
        )  # [], []

    def predicate(
        batch: torch.Tensor, head: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:  # broadcast indexes; returns their broadcast shape
        allowed = allowed_pair(batch, head, q_idx, kv_idx)
        caption = kv.token_role_id[kv_idx] == _ROLE_UND
        # Padding queries read nothing; their outputs are zero and their gradients vanish.
        real = q.token_role_id[q_idx] != _ROLE_PADDING
        if kv_real is not None:
            real = real & kv_real[kv_idx]
        visible = allowed & real
        if decomposed:
            # Captions and the query's own view.
            visible = visible & (caption | (q.view_id[q_idx] == kv.view_id[kv_idx]))
            if not has_window:
                # Match the bidirectional maskless model's camera-anchored instants.
                # All spatial tokens at that instant remain visible, subject to replay roles.
                cross_time = q_instants[q_idx] == kv_instants[kv_idx]
            else:
                # Physical-time windows may cross replay chunks. The shared role
                # predicate still enforces clean/noisy ownership and hides future chunks.
                gap = q.timestamp[q_idx] - kv.timestamp[kv_idx]
                cross_time = (gap >= lower) & (gap <= upper)
            # Control tokens take no part in the cross-view partition, as queries or as keys.
            visible = visible | (
                allowed
                & ~caption
                & real
                & ~q.is_control[q_idx]
                & ~kv.is_control[kv_idx]
                & cross_enabled[q_idx]
                & cross_time
            )
        return visible

    return predicate


def replay_run_visibility(
    metadata: TeacherForcingFlexMetadata,
    sensor_items: Sequence[Sequence[SensorMaskItem]],
) -> ReplayRunVisibility:
    """Intersect replay roles and causality with the decomposed multiview partitions, per metadata run."""
    q, q_starts = _run_fields(_query_stream_fields(metadata))
    kv, kv_starts = _run_fields(_key_stream_fields(metadata))
    q_ids = torch.arange(q.sample_id.numel())[:, None]  # [R_Q,1]
    kv_ids = torch.arange(kv.sample_id.numel())[None, :]  # [1,R_KV]
    unused = torch.tensor(0)  # []
    visible = _replay_pair_predicate(metadata, sensor_items, q, kv)(unused, unused, q_ids, kv_ids)  # [R_Q,R_KV]
    return ReplayRunVisibility(visibility=visible, q_starts=q_starts, kv_starts=kv_starts)


def replay_interval_endpoints(
    runs: ReplayRunVisibility,
    device: torch.device,
) -> torch.Tensor:  # returns [1,F,Q] int32
    """Lower run visibility to cuDNN endpoints ``[0,F0) U [F1,F2) U ...`` per query row.

    A row starts in the visible state at key 0 and must end masked at ``K``. Its endpoints are
    the key-run boundaries where visibility flips, then ``K`` when the last run is visible, so
    every row has an odd count; shorter rows are padded with ``K`` (empty ``[K,K)`` intervals).
    Adjacent visible runs need no flip, so they coalesce into one interval.
    """
    visibility = runs.visibility.numpy()  # [R_Q,R_KV]
    num_query_runs = visibility.shape[0]
    kv_len = int(runs.kv_starts[-1])
    q_len = int(runs.q_starts[-1])
    if q_len == 0 or kv_len == 0:
        raise ValueError("cuDNN replay needs nonempty query and key streams.")
    if kv_len > torch.iinfo(torch.int32).max:
        raise ValueError("cuDNN interval endpoints require key lengths representable as int32.")
    previous = np.concatenate((np.ones((num_query_runs, 1), dtype=bool), visibility[:, :-1]), axis=1)  # [R_Q,R_KV]
    flips = visibility != previous  # [R_Q,R_KV]
    flip_counts = flips.sum(axis=1)  # [R_Q]
    # A visible last run closes at K, which is also the padding value, so it needs no explicit write.
    num_functions = int((flip_counts + visibility[:, -1]).max())  # odd
    rows, key_runs = np.nonzero(flips)  # each [E], row-major
    columns = np.arange(rows.size) - (np.cumsum(flip_counts) - flip_counts)[rows]  # [E]
    run_endpoints = np.full((num_query_runs, num_functions), kv_len, dtype=np.int32)  # [R_Q,F]
    run_endpoints[rows, columns] = runs.kv_starts[key_runs]  # [E]
    query_runs = torch.repeat_interleave(
        torch.arange(num_query_runs, device=device),
        torch.as_tensor(np.diff(runs.q_starts), device=device),
        output_size=q_len,
    )  # [Q]
    endpoints = torch.as_tensor(run_endpoints, device=device).transpose(0, 1).index_select(1, query_runs)  # [F,Q]
    return endpoints.unsqueeze(0).contiguous()  # [1,F,Q]


def build_replay_cudnn_plan(
    metadata: TeacherForcingFlexMetadata,
    sensor_items: Sequence[Sequence[SensorMaskItem]],
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> ReplayCudnnPlan:
    """Build the pack's replay plan once, outside compiled decoder layers.

    Head counts are the per-rank counts each attention call sees after Ulysses all-to-all.
    """
    runs = replay_run_visibility(metadata, sensor_items)
    if int(runs.q_starts[-1]) != metadata.q_len or int(runs.kv_starts[-1]) != metadata.seq_len:
        raise ValueError("Replay run visibility does not cover the global Q/KV streams.")
    endpoints = replay_interval_endpoints(runs, metadata.sample_id.device)  # [1,F,Q]
    plan = create_flex_cudnn_plan(
        endpoints,
        kv_seq_len=metadata.seq_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )
    return ReplayCudnnPlan(plan=plan, q_len=metadata.q_len, kv_len=metadata.seq_len, runs=runs)


def replay_cudnn_attention(
    q: torch.Tensor,  # [1,Q,H,D]
    k: torch.Tensor,  # [1,KV,H_KV,D]
    v: torch.Tensor,  # [1,KV,H_KV,D]
    plan: ReplayCudnnPlan,
) -> torch.Tensor:  # [1,Q,H,D]
    """Run replay attention over the global Q/KV streams with the pack's interval plan."""
    if q.shape[1] != plan.q_len or k.shape[1] != plan.kv_len or v.shape[1] != plan.kv_len:
        raise ValueError("cuDNN replay plan does not match the global Q/KV streams.")
    return flex_cudnn_attention(q, k, v, plan.plan)  # [1,Q,H,D]


def _padded_length(length: int, block: int) -> int:
    return -(-length // block) * block


def _run_of_token(starts: np.ndarray, padded_length: int, device: torch.device) -> torch.Tensor:
    """Each token's run index; tokens past the last run belong to the padding run ``R``."""  # returns [S_padded]
    lengths = torch.as_tensor(np.diff(starts), device=device)  # [R]
    runs = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths)  # [S]
    padding = torch.full((padded_length - runs.numel(),), lengths.numel(), dtype=runs.dtype, device=device)
    return torch.cat((runs, padding))  # [S_padded]


def _padded_token_fields(fields_: _StreamFields, length: int) -> _StreamFields:
    """Token fields extended to ``length`` by repeating the last entry, as fresh zero-offset tensors."""
    extra = length - fields_.sample_id.numel()

    def pad(value: torch.Tensor) -> torch.Tensor:  # [S,...] -> [length,...]
        return torch.cat((value, value[-1:].expand(extra, *value.shape[1:]))).contiguous()

    return _StreamFields(
        **{
            field.name: pad(value) for field in fields(fields_) if (value := getattr(fields_, field.name)) is not None
        }  # each [length,...]; absent caption bounds keep their None defaults
    )


def replay_block_mask(
    metadata: TeacherForcingFlexMetadata,
    sensor_items: Sequence[Sequence[SensorMaskItem]],
    runs: ReplayRunVisibility,
    *,
    block_size: tuple[int, int],
) -> BlockMask:
    """Lower replay visibility to a PyTorch FlexAttention block mask over block-padded Q/KV streams.

    Blocks are classified from the run table, as the cuDNN intervals are; the kernel's ``mask_mod``
    evaluates the same predicate per token. Padding tokens form one extra query run and one extra key
    run that see nothing, so padded query rows return zeros like the cuDNN plan's padding queries.
    """
    device = metadata.sample_id.device
    q_len, kv_len = int(runs.q_starts[-1]), int(runs.kv_starts[-1])
    if q_len == 0 or kv_len == 0:
        raise ValueError("Flex replay needs nonempty query and key streams.")
    padded_q_len = _padded_length(q_len, block_size[0])
    # The fused key stream must be at least as long as the query stream (flex_attention's [UND | GEN]
    # contract). Replay keys always outnumber its queries, but FlashAttention-4 pads queries to 256-row
    # blocks and keys to 128, so the key padding is extended to the query padding where it falls short.
    padded_kv_len = max(_padded_length(kv_len, block_size[1]), padded_q_len)
    num_q_runs, num_kv_runs = runs.visibility.shape
    visibility = torch.zeros(num_q_runs + 1, num_kv_runs + 1, dtype=torch.bool)  # [R_Q+1,R_KV+1]
    visibility[:num_q_runs, :num_kv_runs] = runs.visibility
    visibility = visibility.to(device)  # [R_Q+1,R_KV+1]
    q_run = _run_of_token(runs.q_starts, padded_q_len, device)  # [Q_padded]
    kv_run = _run_of_token(runs.kv_starts, padded_kv_len, device)  # [KV_padded]

    def runs_visible(
        batch: torch.Tensor, head: torch.Tensor, q_runs: torch.Tensor, kv_runs: torch.Tensor
    ) -> torch.Tensor:  # q_runs [GQ,1], kv_runs [1,GKV]; returns [GQ,GKV]
        del batch, head
        return visibility[q_runs, kv_runs]

    # Padded query rows take the padding role; padded keys are excluded explicitly.
    q_tokens = _padded_token_fields(_query_stream_fields(metadata), padded_q_len)  # each [Q_padded]
    q_tokens.token_role_id[q_len:] = _ROLE_PADDING
    kv_tokens = _padded_token_fields(_key_stream_fields(metadata), padded_kv_len)  # each [KV_padded]
    kv_real = torch.arange(padded_kv_len, device=device) < kv_len  # [KV_padded]
    tokens_visible = _replay_pair_predicate(metadata, sensor_items, q_tokens, kv_tokens, kv_real)

    return build_block_mask_from_metadata_runs(
        q_group_id=q_run,
        kv_group_id=kv_run,
        q_representatives=torch.arange(num_q_runs + 1, device=device),  # [R_Q+1]
        kv_representatives=torch.arange(num_kv_runs + 1, device=device),  # [R_KV+1]
        pair_allowed=runs_visible,
        mask_mod=tokens_visible,
        q_len=padded_q_len,
        kv_len=padded_kv_len,
        device=device,
        block_size=block_size,
    )


def build_replay_flex_plan(
    metadata: TeacherForcingFlexMetadata,
    sensor_items: Sequence[Sequence[SensorMaskItem]],
    *,
    backend: FlexBackend,
) -> ReplayFlexPlan:
    """Build the pack's Triton replay plan once, outside the decoder layers, from the same run table as cuDNN."""
    if backend.name == "flex_cudnn":
        raise ValueError("A Triton replay plan needs a PyTorch FlexAttention backend, not flex_cudnn.")
    runs = replay_run_visibility(metadata, sensor_items)
    if int(runs.q_starts[-1]) != metadata.q_len or int(runs.kv_starts[-1]) != metadata.seq_len:
        raise ValueError("Replay run visibility does not cover the global Q/KV streams.")
    block_mask = replay_block_mask(metadata, sensor_items, runs, block_size=backend.block_size)
    return ReplayFlexPlan(
        block_mask=block_mask, backend=backend, q_len=metadata.q_len, kv_len=metadata.seq_len, runs=runs
    )


def replay_flex_attention(
    q: torch.Tensor,  # [1,Q,H,D]
    k: torch.Tensor,  # [1,KV,H_KV,D]
    v: torch.Tensor,  # [1,KV,H_KV,D]
    plan: ReplayFlexPlan,
) -> torch.Tensor:  # [1,Q,H,D]
    """Run replay attention with the pack's Triton block mask, padding the streams to its blocks."""
    if q.shape[1] != plan.q_len or k.shape[1] != plan.kv_len or v.shape[1] != plan.kv_len:
        raise ValueError("Triton replay plan does not match the global Q/KV streams.")
    padded_q_len, padded_kv_len = plan.block_mask.shape[-2:]
    # Cached memory suffixes need not end on a block boundary; zero padding is masked out.
    q = F.pad(q, (0, 0, 0, 0, 0, padded_q_len - plan.q_len))  # [1,Q_padded,H,D]
    k = F.pad(k, (0, 0, 0, 0, 0, padded_kv_len - plan.kv_len))  # [1,KV_padded,H_KV,D]
    v = F.pad(v, (0, 0, 0, 0, 0, padded_kv_len - plan.kv_len))  # [1,KV_padded,H_KV,D]
    output = flex_attention(q, k, v, plan.block_mask, plan.backend)  # [1,Q_padded,H,D]
    return output[:, : plan.q_len]  # [1,Q,H,D]


def replay_attention(
    q: torch.Tensor,  # [1,Q,H,D]
    k: torch.Tensor,  # [1,KV,H_KV,D]
    v: torch.Tensor,  # [1,KV,H_KV,D]
    plan: ReplayPlan,
) -> torch.Tensor:  # [1,Q,H,D]
    """Run replay attention on the kernel the pack's plan was built for."""
    if isinstance(plan, ReplayCudnnPlan):
        return replay_cudnn_attention(q, k, v, plan)  # [1,Q,H,D]
    return replay_flex_attention(q, k, v, plan)  # [1,Q,H,D]


# The multiview attention backends replay runs on: cuDNN Flex intervals, or a PyTorch FlexAttention block mask.
REPLAY_BACKENDS: tuple[str, ...] = ("flex_cudnn", "flex_triton", "flex_flash")


def resolve_replay_backend(preference: str, device: torch.device | None) -> str:
    """The Flex backend multiview replay runs on, given the configured multiview attention ``preference``.

    Replay evaluates one visibility rule on every backend: cuDNN Flex intervals, or a PyTorch FlexAttention
    block mask on Triton or FlashAttention-4. An explicit ``flex_triton`` or ``flex_flash`` is kept, and an
    explicit ``flex_cudnn`` must have kernels on ``device``. Any other preference -- ``auto``, or the
    bidirectional ``maskless`` folds that published configs name -- takes cuDNN Flex where it ships kernels
    (SM90/SM100/SM103) and the optional dependencies are available. Otherwise these preferences use
    Triton on CUDA GPUs from SM80. Errors executing a selected kernel still propagate.

    ``device=None`` is architecture-only construction (weight conversion and export): it runs no attention
    and may have no CUDA device, so it takes the device-independent Triton geometry. Every backend builds
    the same modules.
    """
    if device is None:
        return "flex_triton"
    if preference in ("flex_triton", "flex_flash"):
        return preference
    if preference != "flex_cudnn" and device.type == "cuda" and torch.cuda.is_available() and torch.version.hip is None:
        capability = torch.cuda.get_device_capability(device)
        if capability >= (8, 0) and capability not in FLEX_CUDNN_CAPABILITIES:
            return "flex_triton"
        if preference in ("auto", "maskless") and capability in FLEX_CUDNN_CAPABILITIES:
            reason = flex_cudnn_unavailable_reason(device)
            if reason is None:
                return "flex_cudnn"
            logging.getLogger(__name__).warning("Selecting flex_triton for multiview replay because %s", reason)
            return "flex_triton"
    require_replay_cudnn(device)
    return "flex_cudnn"


def require_replay_cross_view_supported(cross_view: CrossViewAttentionMaskConfig) -> None:
    """Raise when the multiview cross-view mask asks for a rule the replay run table does not apply.

    Replay's cross-view partition is the same camera-anchored instant, or the replay policy's past
    capture-time window (:func:`replay_run_visibility`). It has no first-frame term, so
    ``attends_first_frame=True`` would pass construction and then be silently ignored.
    """
    if cross_view.attends_first_frame:
        raise ValueError(
            "Multiview replay (teacher_forcing_kv_implementation='multiview_flex_kv', formerly "
            "'multiview_maskless_kv') does not implement "
            "cross_view.attends_first_frame: its cross-view partition applies only the replay time window, so "
            "another camera's first frame outside that window would stay hidden. The former maskless replay "
            "did not support it either. Set multiview_attention.mask.cross_view.attends_first_frame=False."
        )


def require_replay_cudnn(device: torch.device) -> None:
    """Raise unless cuDNN Flex replay can run on ``device``."""
    reason = flex_cudnn_unavailable_reason(device)
    if reason is not None:
        raise RuntimeError(f"Multiview replay runs on cuDNN Flex attention, but {reason}.")
