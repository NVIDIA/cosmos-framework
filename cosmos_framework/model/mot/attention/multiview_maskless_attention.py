# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The ``"decomposed"`` multiview attention scope, as dense kernels instead of a mask.

Split out of ``attention.py`` because it is a self-contained alternative to that module's
generation attention rather than another branch of it: it builds no ``BlockMask``, needs no
FlexAttention backend, and the geometry it folds by is described by its own plan. ``attention``
imports it for :func:`~...attention.dispatch_attention` to route to, and nothing here imports
``attention`` back -- which is why :class:`~...merge_bridge.MergeAttentionsBridge` lives in its
own module rather than in either.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from cosmos_framework.configs.base.defaults.multiview_attention import (
    CAPTION_SCOPE_ALL,
    CAPTION_SCOPE_NONE,
    CROSS_VIEW_ACTION_RULES,
    AttentionScope,
    CaptionAccess,
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    padded_temporal_window,
    resolve_caption_scope,
)
from cosmos_framework.model.attention import merge_attentions as _native_merge_attentions

from cosmos_framework.model.mot.causal.merge_attention import merge_attentions_ac_safe
from cosmos_framework.model.attention.activation_marks import mark_next_activation
from cosmos_framework.model.attention.frontend import attention
from cosmos_framework.model.attention.merge_bridge import (
    BridgeFn,
    MergeAttentionsBridge,
)
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    get_causal_seq,
    get_full_only_seq,
    get_num_real_samples,
    get_num_real_tokens,
)

# The scopes these folds express as disjoint attention rectangles, and so can run without a
# mask. ``"same_view"`` is one partition; ``"decomposed"`` also partitions cross-view edges,
# with disjoint query/key rectangles counting every permitted edge once. ``"all_views"`` is
# absent because it is not a partition at all:
# it is one unmasked pass over each whole sample, which these folds do not build.
MASKLESS_ATTENTION_SCOPES: tuple[AttentionScope, ...] = ("decomposed", "same_view")


def merge_attentions(
    outputs: list[torch.Tensor], lse_tensors: list[torch.Tensor], torch_compile: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    # As in causal_attention, the checkpointed training path must unpack saved
    # tensors only once while preserving fused kernels' storage-patching contract.
    # Keep the existing optimized inference path unchanged.
    if torch.is_grad_enabled():
        return merge_attentions_ac_safe(outputs=outputs, lse_tensors=lse_tensors)
    return _native_merge_attentions(outputs=outputs, lse_tensors=lse_tensors, torch_compile=torch_compile)


def maskless_unavailable_reason(config: MultiviewAttentionConfig) -> str | None:
    """Why a config rules these folds out, or ``None`` when it does not.

    Lives beside the folds rather than on the config because every condition is a fact about
    what they express -- which scopes are a partition -- and a config dataclass that answered it
    would be asserting implementation knowledge it does not own.

    A control stream is not a condition. It shares its target's view group, and a control query
    reaches every key of that group -- its view's control tokens and its sensor tokens -- just as
    a sensor query does, so one unmasked pass over the group as a single varlen segment expresses
    both query roles exactly. See :func:`build_multiview_maskless_plan`.

    Config-level only, and deliberately so. Whether a *batch* can be folded is decided per
    forward by ``_multiview_maskless_geometry``, which raises rather than substituting a mask.
    So "auto" reads this to fix one attention for the whole run, and a batch that then turns out
    not to fit is an error rather than a quiet change of what is being trained.

    Phrased as a reason rather than a bool so ``"maskless"`` can fail with the cause, the way
    ``flash_backend_unavailable_reason`` does for FA4.
    Config construction has already validated the temporal bounds themselves.
    """
    if config.mask.radar_visible_cameras is not None:
        # The cross-view partition groups each instant's views together and lets every view of a
        # group reach every other; carving one sensor's pairs out of only some cameras is a mask
        # rule, which the Flex backends (flex_cudnn included) express.
        return (
            f"mask.radar_visible_cameras={config.mask.radar_visible_cameras!r} keeps the radar stream apart "
            "from the cameras outside that list, which the folds' cross-view partition cannot express"
        )
    cross_view = config.mask.cross_view
    if cross_view.attends_first_frame and (
        config.mask.attention_scope != "decomposed" or cross_view.temporal_window_bounds is None
    ):
        return (
            "cross_view.attends_first_frame widens a capture-time window, so it "
            "needs attention_scope='decomposed' and cross_view.temporal_window_bounds; this "
            f"config has attention_scope={config.mask.attention_scope!r} and window "
            f"{cross_view.temporal_window_bounds!r}"
        )
    if config.mask.attention_scope not in MASKLESS_ATTENTION_SCOPES:
        return (
            f"attention_scope={config.mask.attention_scope!r} is not a scope the maskless folds "
            f"express; they cover {MASKLESS_ATTENTION_SCOPES}. 'all_views' is one unmasked pass "
            "over each whole sample rather than a partition of one, so it is a mask rule here "
            "and not a fold"
        )
    for name in CROSS_VIEW_ACTION_RULES:
        if not getattr(config.mask.cross_view, name):
            continue
        flag = f"mask.cross_view.{name}"
        if config.mask.attention_scope != "decomposed":
            return (
                f"{flag} adds action tokens to the capture-time cross-view rectangles, so it needs "
                f"attention_scope='decomposed'; this config has attention_scope={config.mask.attention_scope!r}"
            )
        if config.geometry_position_encoding != "baseline":
            return (
                f"{flag} does not support {config.geometry_position_encoding} geometry, which has no rule for action "
                "tokens; keep geometry_position_encoding='baseline'"
            )
    return None


@dataclass(frozen=True)
class CrossViewPass:
    """One varlen cross-view pass: query runs gathered from the GEN stream and their key runs."""

    gather: torch.Tensor  # [N_query]
    offsets: torch.Tensor  # [R+1]
    max_len: int
    kv_gather: torch.Tensor  # [N_keys]
    kv_offsets: torch.Tensor  # [R+1]
    kv_max_len: int


@dataclass(frozen=True)
class CrossViewPartition:
    """Capture-time rectangles batched as varlen, with unique queries per pass.

    Each hierarchy level keys queries against the opposite half of its camera
    group, excluding their own view. Q/K offsets can describe different lengths.
    """

    query_indices: torch.Tensor  # [Nq]
    key_indices: torch.Tensor  # [Nk]
    query_offsets: torch.Tensor  # [segments+1]
    key_offsets: torch.Tensor  # [segments+1]
    max_query_len: int
    max_key_len: int


@dataclass(frozen=True)
class MultiviewMasklessPlan:
    """How :func:`multiview_maskless_attention` folds one batch's GEN stream.

    The per-sample geometry, plus the index tensors the ragged path needs. Built once per
    forward by :func:`build_multiview_maskless_plan`, outside the compiled and
    activation-checkpointed decoder layers and for the same reasons the multiview block mask
    is: the indices are data-dependent, every layer shares the one answer, and rebuilding
    them per layer would be that index math over again for no new information.

    Every batch is addressed the same way, by varlen ranges over the packed stream. A uniform
    batch could ride the batch axis instead, its groups being all of one length, but that form
    is gone: it made the trim of the pack's padding structural -- a ``view()`` into
    ``[V, F*S, ...]`` only factors on the real token count -- and kept two shapes of every pass
    alive for one case.

    Attributes:
        attention_scope: the scope this plan was folded for. ``"decomposed"`` keeps both sensor
            partitions; ``"same_view"`` builds no cross-instant partition at all, so the pass is
            skipped and a query reaches only its own view. Recorded rather than inferred so a
            plan says which attention it describes.
        num_views: cameras each sample's item covers, which its ``latent_t`` divides into.
        token_shapes: each sample's ``(latent_t, patch_h, patch_w)``, ``latent_t`` counting
            the camera-major latent axis (``num_views * frames_per_view``).
        num_gen_tokens: real GEN tokens the batch contributes.
        padded_gen_tokens: the GEN stream's padded length, which the pack must agree with. The
            partitions below cover all of it: the padding is a group of its own, so a padded
            query only ever meets a padded key and every row the kernels are handed is written.
            Addressing the padded stream rather than trimming to the real one is what keeps this
            plan in the pack's own coordinates, so the pack's offsets and maximum lengths can be
            used as they stand instead of being converted at each use.
        same_view_offsets: cumulative ``(sample, view)`` group boundaries over the GEN stream,
            in packed order.
        same_view_max_len: longest ``(sample, view)`` group, for varlen kernel sizing.
        cross_view: cross-view bounds and first-frame policy. Bounds
            are (start, end) key-time offsets from the query in seconds: (-N, 0)
            is past-only, and None retains instant matching. attends_first_frame
            also admits each sample's earliest capture time for every query time.
        cross_view_partitions: one varlen pass per binary-tree depth. Each directed
            cross-view edge occurs once across all levels; a view's own keys are
            never repeated by any level. Empty when no sample contributes cross-view
            attention: queries whose instant/window contains no other view add no work.
            A configured window may also admit no keys; see :func:`build_multiview_maskless_plan`.
        caption_gather: the caption tokens' indices into the causal stream, one contiguous run
            per same-view group, in that partition's order. ``None`` unless the batch carries
            per-view captions, in which case the gen->und pass keys each sample's GEN tokens
            against that sample's whole causal run and needs no per-group keys.
        caption_offsets: cumulative per-group boundaries into ``caption_gather``.
        caption_max_len: longest run of captions one group reads.
        gen_to_und_gather: the GEN tokens that read their sample's caption, as packed indices
            in packed order, for the sample-level caption layout only. ``None`` -- the usual
            case -- leaves the gen->und pass keying the whole GEN stream, which is what every
            token reading the one caption means. Set only under
            ``lidar_attends_captions=False``, where the LiDAR tokens read no caption and so
            cannot be part of a pass keyed per *sample*: the pass then runs over this subset and
            is scattered back, leaving the LiDAR rows at a log-sum-exp the merge gives no
            weight. The per-view layout needs none of this -- there a LiDAR group simply takes
            an empty run of captions, see :func:`_caption_partition`.
        gen_to_und_max_len: longest run of caption-reading GEN tokens one group owns, the pack's
            trailing pad segment included. The *offsets* are not stored beside it: they have to
            agree in length with the causal stream's, whose segment count is the pack's rather
            than this plan's, so the pass derives them from the pack's own GEN offsets by
            searchsorted -- see :func:`multiview_maskless_attention`.
    """

    attention_scope: str
    num_views: tuple[int, ...]
    token_shapes: tuple[tuple[int, int, int], ...]
    seconds_per_frame: tuple[float, ...]
    items_per_sample: tuple[int, ...]
    is_control: tuple[bool, ...]
    view_axis: tuple[int, ...]
    num_gen_tokens: int
    cross_view: CrossViewAttentionMaskConfig = dataclasses.field(default_factory=CrossViewAttentionMaskConfig)
    cross_view_partitions: tuple[CrossViewPartition, ...] = ()
    padded_gen_tokens: int = 0
    same_view_offsets: torch.Tensor | None = None
    same_view_max_len: int = 0
    same_view_gather: torch.Tensor | None = None
    caption_gather: torch.Tensor | None = None
    caption_offsets: torch.Tensor | None = None
    caption_max_len: int = 0
    caption_q_gather: torch.Tensor | None = None
    caption_q_offsets: torch.Tensor | None = None
    caption_q_max_len: int = 0
    gen_to_und_gather: torch.Tensor | None = None
    gen_to_und_max_len: int = 0

    @property
    def cross_view_empty(self) -> bool:
        """Whether no sample contributes any other-view edges."""
        return len(self.cross_view_partitions) == 0


def cross_view_passes(plan: MultiviewMasklessPlan) -> list[CrossViewPass]:
    """The exact cross-view rectangles, one pass per level of the view tree."""
    return [
        CrossViewPass(
            partition.query_indices,
            partition.query_offsets,
            partition.max_query_len,
            partition.key_indices,
            partition.key_offsets,
            partition.max_key_len,
        )
        for partition in plan.cross_view_partitions
    ]


def _cumulative_offsets(lengths: Sequence[int], device: torch.device) -> torch.Tensor:
    """``[len(lengths)+1]`` int32 cumulative offsets, the layout the varlen kernels take."""
    offsets = torch.zeros(len(lengths) + 1, dtype=torch.int32, device=device)
    offsets[1:] = torch.tensor(lengths, dtype=torch.int32, device=device).cumsum(0)
    return offsets


def _span_indices(spans: Sequence[tuple[int, int]], device: torch.device) -> torch.Tensor:  # [N]
    # Construct indices once per forward on the host, then transfer once per gather.
    return torch.cat([torch.arange(start, end, dtype=torch.int64, device="cpu") for start, end in spans]).to(
        device
    )  # [N]


def _partition(
    group_spans: Sequence[Sequence[tuple[int, int]]], device: torch.device
) -> tuple[torch.Tensor | None, list[int]]:  # gather: [N] or None
    """A partition from each group's packed spans: ``(gather or None, group lengths)``.

    ``None`` means the groups already tile the stream in packed order, so the pass reads the
    stream as it stands and its output needs no reordering -- the case a batch of one
    single-item sample is in for both partitions, and every non-transfer batch is in for the
    same-view one.
    """
    lengths = [length for group in group_spans if (length := sum(end - start for start, end in group))]
    spans = [span for group in group_spans for span in group if span[0] != span[1]]
    position = 0
    for start, end in spans:
        if start != position:
            return _span_indices(spans, device), lengths
        position = end
    return None, lengths


def _cross_view_partitions(
    instant_cells: dict[tuple[int, float], dict[int, list[tuple[int, int]]]],
    device: torch.device,
    cross_view: CrossViewAttentionMaskConfig,
    *,
    key_only_cells: dict[tuple[int, float], dict[int, list[tuple[int, int]]]] | None = None,
    control_query_cells: dict[tuple[int, float], dict[int, list[tuple[int, int]]]] | None = None,
) -> tuple[CrossViewPartition, ...]:
    """Batch capture-time rectangles that exclude same-view keys.

    Config construction validates bounds; the plan builder checks first-frame requirements.

    Split views into halves L/R, attend L->R and R->L, and recurse within each
    half. A directed pair of distinct views occurs exactly at their lowest common
    ancestor; same-view pairs never occur. All rectangles at one depth share one
    varlen call. Thus a query appears at most once per depth, with ceil(log2(V))
    levels rather than V-1 copies of its KV per query time. Queries with no other
    view in their instant/window add no work.

    Cells are host-side packed-token spans derived from layout metadata, not GPU
    boolean selections. One view can have several spans in an instant (e.g. two
    LiDAR sweeps), all of which must stay together to avoid same-view duplicates.

    With a window, cell times are float32 frame-start timestamps, not quantised
    instants. Each query reads keys with capture-time offsets inside (start, end).
    Bounds (-N, 0) give a past-only window. KV can repeat across
    distinct query times, never for the same query. The frame-level time table
    is built on CPU once per forward; no token mask or GPU selection is needed.

    ``cross_view.attends_first_frame`` admits each sample's earliest key time
    for every query time on top of the window. It edits that same boolean table rather than adding a rectangle, so a
    first frame already inside the window is admitted once, and the view split still keeps
    own-view keys out.

    ``key_only_cells`` has the same layout and adds key spans that never query, e.g. action
    tokens on their camera's view group. They join the key side of every rectangle their
    instant or capture time reaches, so the view split keeps a query's own view out of them too.

    ``control_query_cells`` holds action spans that query rectangles of their own, under the same instant
    or window rule. Their keys are the other views' spans in that same table under
    ``cross_view.action_attends_action``, and the other views' sensor spans under
    ``cross_view.action_attends_sensor`` -- with a window, also those at capture time 0 under
    ``attends_first_frame``. They are separate groups from the sensor ones, so a token still queries at
    most once per level.
    """
    # Each view has separate query/key spans: identical for an instant, different
    # for a directed window. Missing views on either side have empty spans.
    groups: list[list[tuple[list[tuple[int, int]], list[tuple[int, int]]]]] = []
    bounds = padded_temporal_window(cross_view.temporal_window_bounds)
    key_only = key_only_cells or {}
    # What an action query keys, by the cross-view config: the other views' action rows, their sensor tokens, or both.
    action_key_sources_by_instant = [
        cells
        for cells, enabled in (
            (control_query_cells or {}, cross_view.action_attends_action),
            (instant_cells, cross_view.action_attends_sensor),
        )
        if enabled
    ]
    if bounds is None:
        for instant, queries in instant_cells.items():
            instant_keys = {view: list(spans) for view, spans in queries.items()}
            for view, spans in key_only.get(instant, {}).items():
                instant_keys.setdefault(view, []).extend(spans)
            views = sorted(instant_keys)
            if len(views) > 1:
                groups.append([(queries.get(view, []), instant_keys[view]) for view in views])
        # Action queries key the other views' action spans and/or their sensor spans at the same instant.
        for instant, queries in (control_query_cells or {}).items():
            action_keys: dict[int, list[tuple[int, int]]] = {}
            for source in action_key_sources_by_instant:
                for view, spans in source.get(instant, {}).items():
                    action_keys.setdefault(view, []).extend(spans)
            views = sorted(queries.keys() | action_keys.keys())
            if len(views) > 1:
                groups.append([(queries.get(view, []), action_keys.get(view, [])) for view in views])
    else:
        start, end = torch.tensor(bounds, dtype=torch.float32, device="cpu").unbind()  # each []

        def _by_sample(
            cells: dict[tuple[int, float], dict[int, list[tuple[int, int]]]],
        ) -> dict[int, dict[float, dict[int, list[tuple[int, int]]]]]:
            samples: dict[int, dict[float, dict[int, list[tuple[int, int]]]]] = {}
            for (sample, timestamp), views in cells.items():
                samples.setdefault(sample, {})[timestamp] = views
            return samples

        sensor_samples = _by_sample(instant_cells)
        key_only_samples = _by_sample(key_only)
        control_samples = _by_sample(control_query_cells or {})
        # Sensor queries key sensor and key-only spans; action queries key what the cross-view config gives them.
        action_key_sources = tuple(_by_sample(cells) for cells in action_key_sources_by_instant)
        for query_samples, key_sources, first_frame_column in (
            (sensor_samples, (sensor_samples, key_only_samples), True),
            (control_samples, action_key_sources, False),
        ):
            if not key_sources:
                continue
            for sample, cells in query_samples.items():
                sample_keys = [source.get(sample, {}) for source in key_sources]
                timestamps = sorted(cells)
                key_timestamps = sorted(set().union(*(source.keys() for source in sample_keys)))
                times = torch.tensor(timestamps, dtype=torch.float32, device="cpu")  # [F_query]
                key_times = torch.tensor(key_timestamps, dtype=torch.float32, device="cpu")  # [F_key]
                offsets = key_times[None, :] - times[:, None]  # [F_query,F_key], key time minus query time
                allowed = (offsets >= start) & (offsets <= end)  # [F_query,F_key]
                if cross_view.attends_first_frame:
                    if first_frame_column:
                        # Column 0 is the sample's earliest capture time across its streams;
                        # without frame offsets, every stream starts at capture time 0.
                        allowed[:, 0] = True  # [F_key]
                    else:
                        # An action query's first-frame keys are the other views' sensor tokens at capture
                        # time 0, under action_attends_sensor; action rows start at video frame 1, so none sits
                        # there to admit.
                        allowed |= (key_times == 0.0)[None, :]  # [F_query,F_key]
                for row, timestamp in enumerate(timestamps):
                    queries = cells[timestamp]
                    keys: dict[int, list[tuple[int, int]]] = {}
                    for column in allowed[row].nonzero(as_tuple=True)[0].tolist():
                        for source in sample_keys:
                            for view, spans in source.get(key_timestamps[column], {}).items():
                                keys.setdefault(view, []).extend(spans)
                    views = sorted(queries.keys() | keys.keys())
                    if len(views) > 1:
                        groups.append([(queries.get(view, []), keys.get(view, [])) for view in views])
    partitions: list[CrossViewPartition] = []

    while groups:
        query_spans: list[tuple[int, int]] = []
        key_spans: list[tuple[int, int]] = []
        query_lengths: list[int] = []
        key_lengths: list[int] = []
        next_groups: list[list[tuple[list[tuple[int, int]], list[tuple[int, int]]]]] = []
        for views in groups:
            middle = len(views) // 2
            left, right = views[:middle], views[middle:]
            for query_half, key_half in ((left, right), (right, left)):
                q_spans = [span for query, _ in query_half for span in query]
                k_spans = [span for _, key in key_half for span in key]
                if q_spans and k_spans:
                    query_spans.extend(q_spans)
                    key_spans.extend(k_spans)
                    query_lengths.append(sum(end - start for start, end in q_spans))
                    key_lengths.append(sum(end - start for start, end in k_spans))
            next_groups.extend(half for half in (left, right) if len(half) > 1)
        if query_lengths:
            partitions.append(
                CrossViewPartition(
                    query_indices=_span_indices(query_spans, device),  # [Nq]
                    key_indices=_span_indices(key_spans, device),  # [Nk]
                    query_offsets=_cumulative_offsets(query_lengths, device),  # [segments+1]
                    key_offsets=_cumulative_offsets(key_lengths, device),  # [segments+1]
                    max_query_len=max(query_lengths),
                    max_key_len=max(key_lengths),
                )
            )
        groups = next_groups
    return tuple(partitions)


def _caption_partition(
    captions: Sequence[Sequence[tuple[int, int]]] | None,
    view_group: dict[tuple[int, int, int], int],
    group_access: dict[int, CaptionAccess],
    device: torch.device,
    pad_group: bool = False,
) -> tuple[torch.Tensor | None, list[int] | None]:
    """Which captions each same-view group reads, as a gather into the causal stream.

    ``(None, None)`` unless some sample packs more than one caption. A batch whose samples
    each pack one caption needs nothing here: every GEN token of a sample reads that caption,
    which the per-sample gen->und pass already gives it without replicating anything.

    The rule is the mask's, and is *taken* from the same place rather than worked out again:
    ``group_access`` carries each same-view group's :data:`CaptionAccess` -- what the caller's
    items say they are -- and :func:`resolve_caption_scope` turns it into the same
    ``CAPTION_SCOPE_*`` the mask puts on every token. A camera reads the caption written for its
    view and a sweep every caption of its sample or none of them. A sample-level caption
    (``view_id`` ``-1``) is read by every group of its sample, which is what makes the
    single-caption case a special case of this one rather than a different rule -- though no
    *pack* brings one here, since the network refuses a pack captioned both ways before it
    builds anything from the captions (``multiview_attention.reject_mixed_caption_layouts``,
    which sits above this module rather than being reachable from it).

    Deriving it here instead -- from the view axis, as this did -- is what let these folds ignore
    ``lidar_attends_captions`` entirely while the mask honoured it: one rule, expressed twice,
    with nothing to keep the two in step.

    ``CAPTION_SCOPE_NONE`` comes out as an empty run, and is the *only* group that may: a view
    meant to read a caption that finds none is a pack whose caption view ids do not cover its
    camera views, which is refused here rather than dropped from the pass. Only the per-view
    layout reaches here; the sample-level one is a subset of the GEN stream instead, since its
    pass is keyed per sample rather than per group -- see
    ``MultiviewMasklessPlan.gen_to_und_gather``.

    The runs come out in same-view group order, so the pass can key its gathered queries
    against them with no further reordering.
    """
    if not captions or all(len(sample_captions) <= 1 for sample_captions in captions):
        return None, None

    # Where each sample's captions start in the causal stream, which the packer lays down
    # sample by sample in the order the caption lists record.
    spans: list[list[tuple[int, int, int]]] = []
    position = 0
    for sample_captions in captions:
        sample_spans: list[tuple[int, int, int]] = []
        for view_id, num_tokens in sample_captions:
            sample_spans.append((view_id, position, num_tokens))
            position += num_tokens
        spans.append(sample_spans)

    runs: list[torch.Tensor] = []
    lengths: list[int] = []
    # Group IDs are assigned in insertion order, matching the same-view partition.
    for (sample, _, view), group in view_group.items():
        # Per-view captions by construction: this function returns early otherwise.
        scope = resolve_caption_scope(group_access[group], per_view_captions=True)
        chosen = (
            []
            if scope == CAPTION_SCOPE_NONE
            else [
                (start, num_tokens)
                for view_id, start, num_tokens in spans[sample]
                if scope == CAPTION_SCOPE_ALL or view_id in (-1, view)
            ]
        )
        if not chosen and scope != CAPTION_SCOPE_NONE:
            # A group that is *meant* to read a caption and found none. Only a
            # ``CAPTION_SCOPE_NONE`` group -- a sweep under ``lidar_attends_captions=False`` --
            # legitimately reads nothing; a camera reads the caption written for its view or the
            # sample-level one, and a sweep reading all of them reads its sample's. Reaching here
            # means the pack's caption view ids do not cover the sample's camera views, which
            # would silently leave this group out of the gen->und pass (see
            # ``_restrict_to_caption_readers``) and train it with no text conditioning. The mask
            # refuses the same layout in ``_build_und_view_ids``; this is the folds' half of that
            # one rule.
            raise ValueError(
                f"Sample {sample}'s view {view} reads no caption at all: the sample packs captions "
                f"for views {[view_id for view_id, _, _ in spans[sample]]}, none of which is view "
                f"{view} or a sample-level caption (view id -1). Per-view captions must cover each "
                "camera view of their sample."
            )
        indices = [torch.arange(start, start + num_tokens, device=device) for start, num_tokens in chosen]
        run = torch.cat(indices) if indices else torch.zeros(0, dtype=torch.long, device=device)
        runs.append(run)
        lengths.append(int(run.shape[0]))
    if pad_group:
        # The same-view partition's pad group, keyed against nothing: padding reads no caption,
        # which is the empty run a ``CAPTION_SCOPE_NONE`` sweep already takes above.
        runs.append(torch.zeros(0, dtype=torch.long, device=device))
        lengths.append(0)
    # The per-group lengths travel with the gather: a group that reads nothing has to leave the
    # pass altogether, on the query side as well as this one, and only the caller has the
    # query-side partition to drop it from. See ``_restrict_to_caption_readers``.
    return torch.cat(runs), lengths


def _restrict_to_caption_readers(
    caption_lens: list[int],
    same_view_gather: torch.Tensor | None,
    same_view_lens: list[int],
    num_gen_tokens: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, int]:
    """Drop the groups that read no caption from *both* sides of the gen->und pass.

    The pass borrows the same-view partition for its queries and keys each group against its own
    run of captions. A group that reads nothing -- a range clip under
    ``lidar_attends_captions=False``, and the pack's trailing pad group always -- would otherwise
    be handed to the kernel as a varlen group with zero keys. That is a degenerate input the pass
    has no reason to create: those rows can simply leave it, the way the cross-instant pass drops
    control tokens, and take the scatter's ``finfo.min`` log-sum-exp that the merge gives no
    weight -- which is the same "reads no caption" the empty group expressed.

    Returns the query gather and offsets over the kept groups, their longest run, and the key
    offsets and longest run to match. The *key* gather needs no filtering: it is the runs
    concatenated, and an empty run contributes nothing to it already.
    """
    keep = [index for index, length in enumerate(caption_lens) if length > 0]
    # Segment boundaries of the same-view partition, which is in group order, as is caption_lens.
    starts, offset = [], 0
    for length in same_view_lens:
        starts.append(offset)
        offset += length
    packed_order = (
        torch.arange(num_gen_tokens, device=device) if same_view_gather is None else same_view_gather
    )  # [N_gen]
    q_gather = torch.cat([packed_order[starts[i] : starts[i] + same_view_lens[i]] for i in keep])
    q_lens = [same_view_lens[i] for i in keep]
    kv_lens = [caption_lens[i] for i in keep]
    return (
        q_gather,
        _cumulative_offsets(q_lens, device),
        max(q_lens, default=0),
        _cumulative_offsets(kv_lens, device),
        max(kv_lens, default=0),
    )


def build_multiview_maskless_plan(
    num_views: Sequence[int],
    token_shapes: Sequence[tuple[int, int, int]],
    *,
    device: torch.device,
    seconds_per_frame: Sequence[float] | None = None,
    frame_offsets: Sequence[int] | None = None,
    frame_timestamps: Sequence[torch.Tensor | None] | None = None,
    items_per_sample: Sequence[int] | None = None,
    is_control: Sequence[bool] | None = None,
    view_axis: Sequence[int] | None = None,
    captions: Sequence[Sequence[tuple[int, int]]] | None = None,
    padded_gen_tokens: int | None = None,
    attention_scope: str = "decomposed",
    caption_access: Sequence[CaptionAccess] | None = None,
    cross_view: CrossViewAttentionMaskConfig | None = None,
    cross_view_key_only: Sequence[bool] | None = None,
    cross_view_control_queries: Sequence[bool] | None = None,
) -> MultiviewMasklessPlan:
    """Describe a batch's GEN stream to :func:`multiview_maskless_attention`.

    Dense attention runs over same-view groups and disjoint cross-view rectangles:

    * **same view**, groups ``(sample, view_axis, view)``. Every item on one view axis takes
      part, so a transfer sample's control item shares its target's groups: a view's tokens are
      its control and its target together, which is what the mask's view rules come to: a
      sensor query reaches its view's control tokens, and a control query its view's sensor ones.
      One item per axis leaves the groups tiling the stream in packed order, so the usual batch
      needs no gather here; a control item costs one, since a view's two runs sit apart.
    * **cross instant**, groups ``(sample, instant)`` over the **sensor tokens alone**,
      partitioned into rectangles between distinct views. Every
      control rule in the mask is a view rule, never an instant one, so a control token is
      absent from this partition as a key and as a query alike. It is sliced out rather than
      masked, so nothing is computed for it and nothing reaches it. The exceptions are a
      ``cross_view_key_only`` item, which joins the sensor rectangles as keys but never queries
      them, and a ``cross_view_control_queries`` item, which queries rectangles of its own keyed
      by the other views' tokens of such items and/or their sensor tokens, as ``cross_view`` says.

    A sample owning a *single* same-view group is sliced out of the cross-instant partition on
    the same terms, and for a sharper reason: its instant groups are then subsets of its one
    view group, so they admit no key that group does not already admit. There is no second
    view to reach and no cross-view rectangle to build: attention at one view degenerates to
    plain attention over the item. That is every LiDAR-only sample, since a range clip is always
    one view, and every single-camera sample. It is emphatically *not* a joint camera + LiDAR
    sample: the range item is one view there too, but its instant group also holds camera
    tokens, which its view group does not.

    Without a temporal window, the instant of a token is its frame's **midpoint**, quantised by the anchor item's frame
    period::

        instant = floor((frame_id + frame_offset + 0.5) * seconds_per_frame / anchor_seconds_per_frame)

    A latent frame is a span rather than a point -- temporal compression folds several pixel
    frames into one -- so the midpoint is what says which anchor frame a frame mostly happened
    *during*. When the two spans differ in length that is provably the anchor frame it overlaps
    most, so this is maximum-overlap assignment computed with one addition rather than a search.
    Taking the frame's start instead would assign a frame to whichever anchor frame it happened
    to begin in, which can be the one it overlaps less: at 10Hz sweeps against a 7.5Hz camera,
    a sweep straddling a camera boundary shares 67ms with the later frame and 33ms with the
    earlier, and starts in the earlier.

    The anchor is the sample's first item, which the caller orders so that a camera item comes
    first: anchoring on the camera keeps a joint sample's camera tokens on exactly the frame
    indices a camera-only sample gives them, so the joint case adds LiDAR connectivity without
    disturbing the camera path. An item anchored on itself lands every token on its own frame
    index, which is what makes a single-sensor batch bit-identical to the frame-index form.

    Samples may differ in views, frames, resolution and rate; nothing here requires them to
    agree.

    Args:
        num_views: cameras per item, flattened over samples. A LiDAR item takes 1.
        token_shapes: ``(latent_t, patch_h, patch_w)`` per item, parallel to ``num_views``.
        device: where the index tensors are built, i.e. where the batch will attend.
        seconds_per_frame: real time between two latent frames of each item. ``None`` gives
            every item 1.0, which makes an instant the frame index -- correct whenever the
            batch carries one rate.
        frame_offsets: first frame of each item on its own clock; ``None`` keeps every
            item starting at zero. Frame-rate robot actions grouped by the VAE factor
            start at latent frame 1, after the initial observation, without null padding.
        frame_timestamps: per item, ``None`` or a ``[frames_per_view]`` tensor of measured frame
            capture times in seconds, which then replace ``(frame + frame_offset) *
            seconds_per_frame`` as the frame's time -- for radar scans placed at their
            measurement time (``SensorMaskItem.frame_timestamps``, which Flex reads the same way).
            The cross-view pass then needs ``cross_view.temporal_window_bounds``: instant matching
            groups frames on a shared grid, which measured times do not sit on. ``None`` keeps
            every item on its grid.
        items_per_sample: how many items each sample owns. ``None`` means one each.
        is_control: whether each item conditions the target that follows it. ``None`` means
            none of them do.
        view_axis: which sensor's view numbering each item is on, so a camera view 0 and a
            range item's only view are told apart. ``None`` puts every item on axis 0, which
            is right whenever the batch carries one sensor.
        captions: per sample, its captions as ``(view_id, num_tokens)`` in packed order, with
            ``view_id`` ``-1`` for a sample-level caption. ``None``, or a batch whose samples
            each pack one caption, leaves the gen->und pass keying the whole causal run per
            sample -- the cheaper form, since no caption is then replicated per view.
        attention_scope: which scope to fold for. ``"decomposed"`` (the default) builds both
            sensor partitions. ``"same_view"`` builds only the first: no instant ids are
            recorded, so the cross-instant pass is skipped and each query reaches its own view
            across all frames and nothing else. That is the whole difference between the two
            here. Both count each permitted key once: the cross-instant rectangles
            exclude own-view keys already covered by the first pass.
            ``"all_views"`` is not accepted: it is one unmasked pass per sample rather than a
            partition of one, which this builder does not express.
        cross_view_key_only: per item, whether a control item also serves as a cross-view
            *key*, never a query: a sensor query then reaches it on the other views at the
            instants or capture times its window admits, the way it reaches their sensor
            tokens. Its frame ``f`` is timed ``(f + frame_offset) * seconds_per_frame``, as a
            sensor item's is. Needs ``attention_scope="decomposed"``.
            ``None`` keeps every control item out of that pass.
        cross_view_control_queries: per item, whether a control item's tokens also *query* the
            cross-view pass, under the same instant or window rule and the same clock as
            ``cross_view_key_only``: keyed by the other views' tokens of the items so marked under
            ``cross_view.action_attends_action``, and by the other views' sensor tokens under
            ``cross_view.action_attends_sensor``; at least one must be set. Same requirements as
            ``cross_view_key_only``. Items marked either way start at frame 1 or later: action rows
            are timed from video frame 1.

    Returns:
        The plan, with its partitions as varlen offsets and the gathers that reach them.

    The instant passes use disjoint cross-view rectangles: same-view edges remain
    solely in the first pass. A non-None
    ``cross_view.temporal_window_bounds`` additionally replaces instant matching
    with Flex's ``start <= key_time - query_time <= end`` rule, using float32
    frame-start times and the same tolerance. Bounds (-N, 0) are past-only.
    Without a window, mixed-rate midpoint grouping can differ from Flex's frame-index
    matching even though every admitted key is counted once.
    ``cross_view.attends_first_frame`` widens the window to each sample's
    first frame as well, and needs a window to widen.

    Raises:
        ValueError: for mismatched lengths, an empty batch, a non-positive rate, a sample whose
            items are all control, a ``latent_t`` its item's view count does not divide, or a
            batch no token of which reads a caption -- every item cut off from the captions by
            ``lidar_attends_captions=False``, which is generation without text conditioning
            rather than an attention this builds.
    """
    if attention_scope not in MASKLESS_ATTENTION_SCOPES:
        raise ValueError(
            f"attention_scope={attention_scope!r} is not one this fold expresses; expected "
            "'decomposed' or 'same_view'. 'all_views' is one unmasked pass per sample rather "
            "than a partition of one, and is not built here."
        )
    # Snapshot the mutable config so the plan retains the settings used to build its partitions.
    cross_view = copy.copy(cross_view) if cross_view is not None else CrossViewAttentionMaskConfig()
    if cross_view.temporal_window_bounds is not None:
        if seconds_per_frame is None:
            raise ValueError("cross_view.temporal_window_bounds requires explicit seconds_per_frame")
    elif cross_view.attends_first_frame:
        raise ValueError("cross_view.attends_first_frame needs cross_view.temporal_window_bounds.")
    num_items = len(num_views)
    if len(token_shapes) != num_items:
        raise ValueError(f"num_views describes {num_items} items but token_shapes describes {len(token_shapes)}.")
    if not num_items:
        raise ValueError("build_multiview_maskless_plan needs at least one item.")
    rates = [1.0] * num_items if seconds_per_frame is None else list(seconds_per_frame)
    offsets = [0] * num_items if frame_offsets is None else list(frame_offsets)
    times: list[torch.Tensor | None] = [None] * num_items if frame_timestamps is None else list(frame_timestamps)
    control = [False] * num_items if is_control is None else list(is_control)
    key_only = [False] * num_items if cross_view_key_only is None else list(cross_view_key_only)
    control_queries = [False] * num_items if cross_view_control_queries is None else list(cross_view_control_queries)
    axes = [0] * num_items if view_axis is None else list(view_axis)
    # ``None`` reproduces what the axis used to decide on its own: the cameras' axis is the one
    # captions are written for, and every other axis is a sensor that reads all of them. Callers
    # that have items -- the network does, the same ones it hands the mask -- pass those instead,
    # so the two backends describe one batch once. See ``CaptionAccess``.
    accesses: list[CaptionAccess] = (
        ["camera" if axis == 0 else "all_captions" for axis in axes] if caption_access is None else list(caption_access)
    )
    for name, values in (
        ("seconds_per_frame", rates),
        ("frame_offsets", offsets),
        ("frame_timestamps", times),
        ("is_control", control),
        ("cross_view_key_only", key_only),
        ("cross_view_control_queries", control_queries),
        ("view_axis", axes),
        ("caption_access", accesses),
    ):
        if len(values) != num_items:
            raise ValueError(f"num_views describes {num_items} items but {name} describes {len(values)}.")
    for name, marks in (("cross_view_key_only", key_only), ("cross_view_control_queries", control_queries)):
        if not any(marks):
            continue
        if any(mark and not is_ctrl for mark, is_ctrl in zip(marks, control)):
            raise ValueError(f"{name} marks a sensor item, which already queries and keys that pass.")
        if attention_scope != "decomposed":
            raise ValueError(
                f"{name} adds control tokens to the cross-view rectangles, so it needs attention_scope='decomposed'."
            )
        # Action rows are timed from video frame 1 (row r is the step into frame r + 1); one at frame 0 would
        # also meet the first-frame rule, which no action row takes.
        early = [index for index, (mark, offset) in enumerate(zip(marks, offsets)) if mark and offset < 1]
        if early:
            raise ValueError(
                f"{name} marks items {early} that start at frame 0; cross-view action rows start at video frame 1."
            )
    if any(control_queries) and not (cross_view.action_attends_action or cross_view.action_attends_sensor):
        raise ValueError(
            "cross_view_control_queries marks an action item, but cross_view sets neither action_attends_action "
            "nor action_attends_sensor, so its queries would key nothing."
        )
    if any(rate <= 0 or not math.isfinite(rate) for rate in rates):
        raise ValueError(f"seconds_per_frame must be positive and finite, got {rates}.")
    for item_index, item_times in enumerate(times):
        if item_times is None:
            continue
        frames_per_view = token_shapes[item_index][0] // num_views[item_index]
        if item_times.ndim != 1 or int(item_times.shape[0]) != frames_per_view:
            raise ValueError(
                f"frame_timestamps[{item_index}] must have shape ({frames_per_view},), got {tuple(item_times.shape)}."
            )
        if not bool(torch.isfinite(item_times).all()):
            raise ValueError(f"frame_timestamps[{item_index}] must be finite.")
        if cross_view.attends_first_frame:
            # The first-frame rule admits the earliest key time, which is the camera's frame 0 only
            # while every frame sits on a grid from zero; a measured time can fall before it.
            raise ValueError("frame_timestamps is not supported with cross_view.attends_first_frame.")
        if attention_scope == "decomposed" and cross_view.temporal_window_bounds is None:
            raise ValueError(
                "frame_timestamps places frames at measured capture times, which only the windowed cross-view "
                "pass compares; set cross_view.temporal_window_bounds."
            )
    if any(not isinstance(offset, int) or offset < 0 for offset in offsets):
        raise ValueError(f"frame_offsets must be nonnegative integers, got {offsets}.")
    counts = [1] * num_items if items_per_sample is None else list(items_per_sample)
    if sum(counts) != num_items:
        raise ValueError(f"items_per_sample sums to {sum(counts)} but the batch holds {num_items} items.")

    frames_per_view: list[int] = []
    spatial_tokens: list[int] = []
    item_lens: list[int] = []
    for views, (latent_t, patch_h, patch_w) in zip(num_views, token_shapes):
        if views < 1 or latent_t % views != 0:
            raise ValueError(f"latent_t={latent_t} is not divisible by num_views={views}.")
        frames_per_view.append(latent_t // views)
        spatial_tokens.append(patch_h * patch_w)
        item_lens.append(latent_t * patch_h * patch_w)

    plan = MultiviewMasklessPlan(
        attention_scope=attention_scope,
        num_views=tuple(num_views),
        token_shapes=tuple(token_shapes),
        seconds_per_frame=tuple(rates),
        items_per_sample=tuple(counts),
        is_control=tuple(control),
        view_axis=tuple(axes),
        num_gen_tokens=sum(item_lens),
        cross_view=cross_view,
        padded_gen_tokens=sum(item_lens) if padded_gen_tokens is None else padded_gen_tokens,
    )
    if plan.padded_gen_tokens < plan.num_gen_tokens:
        raise ValueError(
            f"The GEN stream is padded to {plan.padded_gen_tokens} tokens but the batch's items "
            f"cover {plan.num_gen_tokens}."
        )
    pad_tokens = plan.padded_gen_tokens - plan.num_gen_tokens
    # Packed spans for both partitions: sample by sample, its items in order, each item
    # view-outer / frame-inner / spatial-innermost.
    # A sample owns one same-view group when all its items sit on one view axis and each
    # covers a single view -- the case whose instant groups add nothing its view group lacks.
    single_group_sample: list[bool] = []
    cursor = 0
    for count in counts:
        span = range(cursor, cursor + count)
        single_group_sample.append(len({axes[i] for i in span}) == 1 and all(num_views[i] == 1 for i in span))
        cursor += count

    # Which GEN tokens read their sample's caption, per sample, for the sample-level layout
    # under ``lidar_attends_captions=False``: there the pass is keyed per sample, so a LiDAR
    # token that reads nothing has to leave the pass rather than take an empty key run the way
    # a per-view group does. Collected unconditionally -- they are aranges over spans the loop
    # already walks -- and materialized only when that case is in play.
    per_view_captions = bool(captions) and not all(len(sample_captions) <= 1 for sample_captions in captions)
    subset_gen_to_und = (not per_view_captions) and any(access == "no_captions" for access in accesses)

    view_group: dict[tuple[int, int, int], int] = {}
    group_access: dict[int, CaptionAccess] = {}
    view_spans: list[list[tuple[int, int]]] = []
    instant_cells: dict[tuple[int, float], dict[int, list[tuple[int, int]]]] = {}
    # The same layout for ``cross_view_key_only`` control items, which key those rectangles only.
    key_only_cells: dict[tuple[int, float], dict[int, list[tuple[int, int]]]] = {}
    # And for ``cross_view_control_queries`` items, which query and key their own rectangles.
    control_query_cells: dict[tuple[int, float], dict[int, list[tuple[int, int]]]] = {}
    caption_reader_runs: list[torch.Tensor] = []
    caption_reader_lens: list[int] = []
    item = position = 0
    for sample, count in enumerate(counts):
        if all(control[item + offset] for offset in range(count)):
            raise ValueError(f"Sample {sample} carries only control items and so generates nothing.")
        # The anchor is the sample's first item; the caller puts a camera item there when the
        # sample has one, so a joint sample's camera tokens keep their own frame indices.
        anchor_rate = rates[item]
        sample_reader_tokens = 0
        for _ in range(count):
            views, frames, spatial = num_views[item], frames_per_view[item], spatial_tokens[item]
            # A dict rather than arithmetic packing, so nothing rests on a bound for the view
            # count or the axis count. Two items on one axis of one sample share a view's id,
            # which is what puts a control item into its target's groups.
            for view in range(views):
                key = (sample, axes[item], view)
                group = view_group.setdefault(key, len(view_group))
                if group == len(view_spans):
                    view_spans.append([])
                # A control item shares its target's groups, and the two agree on what they are to
                # the captions -- both cameras, or both the same sweep -- so recording per item is
                # the same answer either way.
                group_access[group] = accesses[item]
                # One run per (item, view): an item is view-outer, so a view's share of it is one
                # contiguous run.
                cell = frames * spatial
                start = position + view * cell
                span = (start, start + cell)
                view_spans[group].append(span)

            if (
                (not control[item] or key_only[item] or control_queries[item])
                and not single_group_sample[sample]
                and attention_scope != "same_view"
            ):
                # A marked control item writes to its own tables, never to the sensor queries'.
                destinations = (
                    [
                        cells
                        for cells, marked in (
                            (key_only_cells, key_only[item]),
                            (control_query_cells, control_queries[item]),
                        )
                        if marked
                    ]
                    if control[item]
                    else [instant_cells]
                )
                # The epsilon nudges a frame whose midpoint lands exactly on an anchor boundary
                # into the later group rather than leaving it to float rounding. Exact landings
                # need commensurate spans; at 10Hz against 7.5Hz the margin is an eighth of a
                # frame.
                # Match Flex's float32 frame-start clock exactly for windows;
                # leave the original midpoint quantisation intact otherwise.
                instants = (
                    (
                        times[item].detach().to(device="cpu", dtype=torch.float32)  # [F], measured
                        if times[item] is not None
                        else (torch.arange(frames, dtype=torch.float32, device="cpu") + offsets[item]) * rates[item]
                    ).tolist()  # [F] -> list
                    if cross_view.temporal_window_bounds is not None
                    else [
                        math.floor((frame + offsets[item] + 0.5) * (rates[item] / anchor_rate) + 1e-6)
                        for frame in range(frames)
                    ]
                )
                for view in range(views):
                    group = view_group[(sample, axes[item], view)]
                    for frame, instant in enumerate(instants):
                        start = position + (view * frames + frame) * spatial
                        for cells in destinations:
                            cells.setdefault((sample, instant), {}).setdefault(group, []).append(
                                (start, start + spatial)
                            )
            # The cameras' axis is the one captions are written for; every other axis is a
            # sensor no caption describes, which is what the flag decides the fate of.
            if subset_gen_to_und and accesses[item] != "no_captions":
                caption_reader_runs.append(torch.arange(position, position + item_lens[item], device=device))
                sample_reader_tokens += item_lens[item]
            position += item_lens[item]
            item += 1
        caption_reader_lens.append(sample_reader_tokens)

    def _gen_to_und_subset() -> tuple[torch.Tensor | None, int]:
        """The sample-level gen->und pass's query subset, or the whole-stream form as ``None``.

        The pack's trailing padding joins the subset rather than being dropped from it, so those
        rows keep pairing with the causal stream's own pad segment exactly as they do without a
        subset. The refusal below therefore counts the *real* readers: a batch of nothing but
        padding and text-free items has a non-empty gather and still no pass to run.
        """
        if not subset_gen_to_und:
            return None, 0
        runs = list(caption_reader_runs)
        if pad_tokens:
            runs.append(torch.arange(plan.num_gen_tokens, plan.padded_gen_tokens, device=device))  # [pad_tokens]
        return torch.cat(runs), max([*caption_reader_lens, pad_tokens], default=0)

    if pad_tokens:
        # One group for the pack's padding, after every real group's spans so it stays
        # at the tail where it already sits. The pass then covers the whole stream: a padded
        # query meets only padded keys, and no row is left for a varlen kernel to skip.
        pad_span = (plan.num_gen_tokens, plan.padded_gen_tokens)
        view_spans.append([pad_span])
    same_view_gather, same_view_lens = _partition(view_spans, device)  # [N_gen] or None, group lengths
    # Every rectangle excludes own-view keys; a batch with no cross-view edges has
    # no partitions and needs no temporal attention kernels.
    partitions = _cross_view_partitions(
        instant_cells,
        device,
        cross_view,
        key_only_cells=key_only_cells,
        control_query_cells=control_query_cells,
    )
    caption_gather, caption_lens = _caption_partition(captions, view_group, group_access, device, bool(pad_tokens))
    caption_q_gather, caption_q_offsets, caption_q_max_len, caption_offsets, caption_max_len = (
        (None, None, 0, None, 0)
        if caption_lens is None
        else _restrict_to_caption_readers(
            caption_lens, same_view_gather, same_view_lens, plan.padded_gen_tokens, device
        )
    )
    gen_to_und_gather, gen_to_und_max_len = _gen_to_und_subset()

    return dataclasses.replace(
        plan,
        cross_view_partitions=partitions,
        caption_gather=caption_gather,
        caption_offsets=caption_offsets,
        caption_max_len=caption_max_len,
        caption_q_gather=caption_q_gather,
        caption_q_offsets=caption_q_offsets,
        caption_q_max_len=caption_q_max_len,
        gen_to_und_gather=gen_to_und_gather,
        gen_to_und_max_len=gen_to_und_max_len,
        same_view_offsets=_cumulative_offsets(same_view_lens, device),
        same_view_max_len=max(same_view_lens),
        same_view_gather=same_view_gather,
    )


def _scatter_to_packed(gather: torch.Tensor, num_gen_tokens: int) -> BridgeFn:
    """Group-major order back to packed order, filling the rows the pass did not cover.

    ``gather`` indexes the packed stream, so scattering by it is the exact inverse of gathering
    by it. When the pass ran over a subset -- the cross-instant one skips control tokens, whose
    every rule in the mask is a view rule -- the rows it never saw are filled with an output of
    zero and a log-sum-exp of the dtype's minimum, which is the weight ``merge_attentions``
    gives a branch that contributes nothing. ``finfo.min`` rather than ``-inf`` so a row with no
    real branch at all cannot produce ``inf - inf``.

    That weight is only nil in a branch that is **not the first one merged**. ``merge_attentions``
    accumulates as ``lse0 - logsigmoid(lse0 - lse1)``, and at ``lse0 = finfo.min`` the difference
    rounds back to ``lse0`` in float32, so ``logsigmoid`` returns it unchanged and the
    subtraction cancels to ``0.0`` -- destroying the real branch rather than out-weighing it.
    Measured on this stack: merging ``[-5, finfo.min, -3]`` gives the right answer (1.8808) and
    ``[finfo.min, -5, -3]`` gives 1.0474, with a log-sum-exp of ``+0.05`` that is then written
    back into every branch's saved LSE and rescales their gradients.

    So every caller of this has to be a branch the first one does not need to carry, and the
    first branch has to cover every row. :func:`multiview_maskless_gen_attention` keeps that
    invariant by construction -- see the comment where it assembles the merge.
    """

    def _forward(out: torch.Tensor, lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out_full = out.new_zeros(1, num_gen_tokens, out.shape[-2], out.shape[-1])
        lse_full = lse.new_full((1, num_gen_tokens, lse.shape[-1]), torch.finfo(lse.dtype).min)
        out_full[0, gather] = out[0]
        lse_full[0, gather] = lse[0]
        return out_full, lse_full

    return _forward


def _gather_from_packed(gather: torch.Tensor) -> BridgeFn:
    """The exact inverse of :func:`_scatter_to_packed`, back into the kernel's own layout."""

    def _inverse(out: torch.Tensor, lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return out.squeeze(0)[gather].unsqueeze(0), lse.squeeze(0)[gather].unsqueeze(0)

    return _inverse


def _check_plan_matches_pack(plan: MultiviewMasklessPlan, packed_query_states: SequencePack) -> None:
    """Refuse a pack whose shape the plan does not describe, before any of the folds run.

    Raises:
        ValueError: when the pack's sample count or padded GEN token count disagrees with it.
    """
    # Eager only: the sample count is a dynamic size of ``sample_offsets``, and comparing it to a
    # Python int specializes the compiled graph on it, recompiling for every count packing draws
    # (see ``attention._use_varlen``). Eager runs of the same plans still exercise the check.
    if not torch.compiler.is_compiling():
        # Real samples only: a pack with a pad segment describes it as one more entry in
        # ``sample_offsets``, and that pseudo-sample is not one the plan has a fold for.
        num_samples = get_num_real_samples(packed_query_states)
        if num_samples != len(plan.items_per_sample):
            raise ValueError(
                f"The plan describes {len(plan.items_per_sample)} samples but the pack holds {num_samples}."
            )

    # A shape, not a value read off a tensor: the latter is an unbacked symbol under
    # torch.compile, and comparing one to a Python int is a data-dependent guard Dynamo refuses.
    full_q, _ = get_full_only_seq(packed_query_states)
    packed_gen_tokens = full_q.shape[0]
    if packed_gen_tokens != plan.padded_gen_tokens:
        raise ValueError(
            f"The plan describes a GEN stream padded to {plan.padded_gen_tokens} tokens but the pack "
            f"holds {packed_gen_tokens}."
        )


def _aligned_cross_view_attention(
    cross_q: torch.Tensor,  # [N_gen,heads,head_dim], from _aligned_cross_view_inputs
    cross_k: torch.Tensor,  # [N_gen,kv_heads,head_dim]
    v: torch.Tensor,  # [N_gen,kv_heads,head_dim]
    cross_pass: CrossViewPass,
    num_gen_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:  # returns [1,N_gen,heads,head_dim], [1,N_gen,heads]
    """Run a cross-instant pass over the already position-encoded Q/K."""
    # ── Pass 2: same frame, every view ────────────────────────────────────────
    # A frame's views are strided through the packed order, so this pass reaches them through
    # a gather. The way back is a copy too, and a copy is what
    # ``merge_attentions``'s backward cannot see through -- it repairs each branch by writing
    # the merged output and LSE into the storage the kernel saved, found by data pointer, and a
    # copy leaves the kernel's own storage unpatched. The bridge re-establishes that link.
    #
    # The scatter back is linear with constant fill -- the control rows the pass skips take an
    # output of zero and a log-sum-exp the merge gives no weight -- which is the class the
    # bridge documents itself as valid for, and it is why the same callable serves as the
    # gradient operator and as the inverse.
    gather, kv_gather = cross_pass.gather, cross_pass.kv_gather
    # Queries and keys are gathered separately because a cross-view window keys each query
    # instant against a run of instants; the position encoding is applied upstream, so each side takes the
    # rotation of the tokens it gathered.
    out, lse = attention(
        cross_q[gather].unsqueeze(0),  # [1,N_query,heads,head_dim], one run per query instant
        cross_k[kv_gather].unsqueeze(0),  # [1,N_keys,kv_heads,head_dim], optionally expanded
        v[kv_gather].unsqueeze(0),  # [1,N_keys,kv_heads,head_dim]
        cumulative_seqlen_Q=cross_pass.offsets,
        cumulative_seqlen_KV=cross_pass.kv_offsets,
        max_seqlen_Q=cross_pass.max_len,
        max_seqlen_KV=cross_pass.kv_max_len,
        return_lse=True,
    )  # out: [1,N_query,heads,head_dim], lse: [1,N_query,heads]

    return MergeAttentionsBridge.apply(
        out,
        lse,
        _scatter_to_packed(gather, num_gen_tokens),
        _gather_from_packed(gather),
    )  # [1,N_gen,heads,head_dim], [1,N_gen,heads]


def multiview_maskless_gen_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    *,
    plan: MultiviewMasklessPlan,
    packed_key_states_normalized: SequencePack | None = None,
) -> torch.Tensor:
    """Multiview attention through disjoint dense kernels and a log-sum-exp merge.

    FlexAttention expresses the decomposed scope as one masked kernel over the fused ``[UND | GEN]``
    stream: a GEN token reaches every GEN token of its own view (at any frame) or of its own
    frame (in any view), plus its permitted captions. This separates the three edge types
    into unmasked attention calls, merged by log-sum-exp, which needs no ``BlockMask`` and no
    Triton/CuTeDSL mask lowering:

    * **same view** -- each camera attends within itself across all its frames. The view axis is
      partitioned into varlen segments, so one kernel does every view at once: attention is
      independent per segment. Camera-major layouts without separate controls already tile
      the stream; separate controls require a gather (see the comment on the call).
    * **cross view** -- sensor queries attend other views at their instant or inside the
      configured capture-time window. A binary hierarchy partitions directed view pairs into
      disjoint rectangles, with one varlen call per hierarchy depth. Own-view keys never enter
      these rectangles, and each permitted cross-view key occurs once for each query.
    * **gen->und** -- each query's permitted captions, per sample or per view.

    A control token is one more member of its view's same-view group: it is keyed against the
    whole group, its view's sensor tokens included, exactly as a sensor token is, so a control
    item needs no extra kernel. Outside the ``cross_view_control_queries`` action rows, a control
    query never enters the cross-view passes, and every key is counted once after the merge.

    ``merge_attentions`` combines the disjoint key sets as if they were concatenated,
    so every permitted key contributes once, with no subtraction. With shared clocks,
    this matches the decomposed mask; explicit temporal windows also match its float32
    timestamp rule. Without a window, mixed-rate sensors retain the plan's midpoint-based
    instant grouping, which can differ from the mask's frame-index grouping.

    Trains as well as it infers. The fold-backs run through :class:`MergeAttentionsBridge`,
    which is what makes the backward correct: ``merge_attentions`` repairs each branch by
    writing the merged output and LSE into the storage the kernel saved, and any autograd node
    between the kernel and the merge -- a copying permute *or* a storage-sharing reshape --
    leaves the kernel's own saved pair unpatched. Measured against a float64 dense reference,
    the unbridged form puts the two sensor branches' gradients ~100% out; bridged, every
    gradient lands within bf16 rounding. This is the same hazard that keeps FlexAttention off
    ``three_way_attention``'s merged path, met with the bridge rather than avoided.

    Any number of samples is folded the same way, with same-view groups and cross-view
    rectangles, and samples free to differ in views, frames and resolution. The calls
    address their groups with varlen offsets and the gathers
    :func:`build_multiview_maskless_plan` prepared. Note that the varlen kernels
    decline cuDNN, so this is a different backend as well as a different launch shape from the
    dense gen->und form a single sample still takes.

    The plan carries camera and additional sensor items, optional control streams, and
    sample-level or per-view captions. Unsupported geometry is rejected by the builder
    rather than silently replaced with a masked pass.

    Args:
        packed_query_states: the pack's queries.
        packed_key_states: the pack's keys; its causal stream is the reasoner's own.
        packed_value_states: the pack's values.
        plan: the batch's geometry and, for a ragged batch, its index tensors.
        packed_key_states_normalized: optional alternative K pack for the gen->und pass, as in
            ``two_way_attention``. ``None`` uses ``packed_key_states`` for both.

    Returns:
        The GEN stream's output, ``[N_full, heads * head_dim]``, in packed order. The UND
        half and the assembly into a pack belong to the caller, which is what lets the
        masked path and this one share them.

    Raises:
        ValueError: when the pack's sample count or GEN token count disagrees with the plan.
    """
    # ── GEN streams, trimmed to their real tokens ─────────────────────────────
    _check_plan_matches_pack(plan, packed_query_states)

    full_q, full_q_offsets = get_full_only_seq(packed_query_states)  # [N_full,heads,head_dim]
    full_k, _ = get_full_only_seq(packed_key_states)  # [N_full,kv_heads,head_dim]
    full_v, _ = get_full_only_seq(packed_value_states)  # [N_full,kv_heads,head_dim]

    num_gen_tokens = plan.padded_gen_tokens
    # A shape, not a value read off a tensor: the latter is an unbacked symbol under
    # torch.compile, and comparing one to a Python int is a data-dependent guard Dynamo refuses.
    # The pack's padding is a group of the plan's own, so the passes address the stream whole:
    # a padded key only ever meets a padded query, which is what trimming used to buy, and the
    # pack's offsets and maximum lengths describe exactly the tensors handed to the kernels.
    q, k, v = full_q, full_k, full_v  # [N_full,*,head_dim]
    # ── Pass 1: same view, every frame ─────────────────────────────────────────
    # Tokens are camera-major (view-outer, frame-inner, spatial-innermost), so one item per view
    # axis leaves a view's tokens already contiguous: the groups tile the stream in packed order
    # and the kernel's own output is that order -- no gather, no bridge. A control item puts a
    # view's tokens in two runs instead, which costs the gather and the bridge back.
    view_gather = plan.same_view_gather
    # Keep this fold's output under selective AC rather than recomputing it: it is
    # ~96% of forward attention time and ~94% of backward, against three other
    # calls running the same kernel that a name-matching policy cannot tell apart.
    # The mark goes on K because it is the smallest operand the call takes -- 32 query
    # heads against 8 KV heads, 2 against 1 per rank under CP16 -- and marking copies
    # what it marks.
    same_view_k = mark_next_activation((k if view_gather is None else k[view_gather]).unsqueeze(0))
    same_view_out, same_view_lse = attention(
        (q if view_gather is None else q[view_gather]).unsqueeze(0),  # [1,N_gen,heads,head_dim]
        same_view_k,  # [1,N_gen,kv_heads,head_dim]
        (v if view_gather is None else v[view_gather]).unsqueeze(0),  # [1,N_gen,kv_heads,head_dim]
        cumulative_seqlen_Q=plan.same_view_offsets,
        cumulative_seqlen_KV=plan.same_view_offsets,
        max_seqlen_Q=plan.same_view_max_len,
        max_seqlen_KV=plan.same_view_max_len,
        return_lse=True,
    )  # out: [1,N_gen,heads,head_dim], lse: [1,N_gen,heads]
    if view_gather is not None:
        same_view_out, same_view_lse = MergeAttentionsBridge.apply(
            same_view_out,
            same_view_lse,
            _scatter_to_packed(view_gather, num_gen_tokens),
            _gather_from_packed(view_gather),
        )  # [1,N_gen,heads,head_dim], [1,N_gen,heads]

    # A batch whose every sample owns one view group has no cross-instant work to do: its
    # instant groups sit inside its view groups, so the pass would only double-weight each
    # query's own instant. Skipped outright rather than merged at zero weight, which saves
    # the kernel as well as the distortion.
    # One branch per cross-view pass, one per view-tree level.
    cross_view_outs: list[torch.Tensor] = []
    cross_view_lses: list[torch.Tensor] = []
    if not plan.cross_view_empty:
        for cross_pass in cross_view_passes(plan):
            cross_view_out, cross_view_lse = _aligned_cross_view_attention(
                q, k, v, cross_pass, num_gen_tokens
            )  # [1,N_gen,heads,head_dim], [1,N_gen,heads]
            cross_view_outs.append(cross_view_out)
            cross_view_lses.append(cross_view_lse)

    # ── Pass 3: gen->und ──────────────────────────────────────────────────────
    # Every sample's GEN tokens against its own captions and nothing else, which the two offset
    # tensors do -- the pack's own, since the stream handed over is the pack's own. The padding
    # pairs with the causal stream's pad segment, so its rows are written like any other.
    packed_key_normalized = (
        packed_key_states_normalized if packed_key_states_normalized is not None else packed_key_states
    )
    causal_k_normalized, causal_k_normalized_offsets = get_causal_seq(packed_key_normalized)
    causal_v_unpadded, _ = get_causal_seq(packed_value_states)  # [N_und,kv_heads,head_dim]

    # The single-sample branch below is load-bearing, not tidiness. With ranges this pass keys
    # the whole GEN stream as one of them, so its ``max_seqlen_Q`` is that stream's
    # length -- and the varlen kernels index a sequence with int32, which overflows once
    # ``max_seqlen * heads * head_dim`` reaches 2**31: 524288 queries at 32 heads of 128. A
    # transfer sample doubles its own GEN stream, which is what first crosses that line. The
    # dense form has no such limit, and one sample with a shared caption never needs the ranges
    # in the first place.
    if plan.caption_gather is not None:
        # Per-view captions: a camera view reads the caption written for it, a range clip reads
        # all of its sample's. That is a key set per *view*, not per sample, so this pass
        # borrows the same-view partition for its queries -- the same gather, so the same
        # scatter back -- and keys each group against its own run of captions.
        assert plan.caption_offsets is not None and plan.caption_q_gather is not None
        # The same-view partition restricted to the groups that read a caption: a group reading
        # none leaves the pass rather than being keyed against nothing (see
        # _restrict_to_caption_readers), so no group the kernel sees has zero keys.
        attend_k = causal_k_normalized[plan.caption_gather].unsqueeze(0)  # [1,N_caption_keys,kv_heads,head_dim]
        attend_v = causal_v_unpadded[plan.caption_gather].unsqueeze(0)  # [1,N_caption_keys,kv_heads,head_dim]
        reader_gather = plan.caption_q_gather
        q_offsets, kv_offsets = plan.caption_q_offsets, plan.caption_offsets
        q_max_len, kv_max_len = plan.caption_q_max_len, plan.caption_max_len
    elif not torch.is_grad_enabled() and len(plan.items_per_sample) == 1:
        # Gate the sample-count comparison to inference, as attention._use_varlen does: training
        # keeps one path as packing changes the count. The plan already carries this topology,
        # so inference need not compare the pack's offsets shape.
        # Without ranges, padded caption keys would become visible to every real query. Trim
        # K/V to the real caption instead; padded queries are independent and zeroed below.
        num_causal_tokens, _ = get_num_real_tokens(packed_key_normalized)
        attend_k = causal_k_normalized[:num_causal_tokens].unsqueeze(0)  # [1,N_und,kv_heads,head_dim]
        attend_v = causal_v_unpadded[:num_causal_tokens].unsqueeze(0)  # [1,N_und,kv_heads,head_dim]
        reader_gather = plan.gen_to_und_gather
        q_offsets = kv_offsets = None
        q_max_len = kv_max_len = None
    else:
        # ``gen_to_und_gather`` is the sample-level layout under
        # ``lidar_attends_captions=False``: the tokens that read their sample's one caption,
        # which is every token unless a LiDAR stream has been cut off from the text. Keyed per
        # sample either way -- the subset just renumbers the query side, so its own offsets come
        # along -- and scattered back through the bridge like pass 2, leaving the tokens it
        # skipped at a log-sum-exp the merge gives no weight, i.e. reading no caption.
        attend_k = causal_k_normalized.unsqueeze(0)  # [1,N_caption_keys,kv_heads,head_dim]
        attend_v = causal_v_unpadded.unsqueeze(0)  # [1,N_caption_keys,kv_heads,head_dim]
        reader_gather = plan.gen_to_und_gather
        q_offsets = (
            full_q_offsets
            if reader_gather is None
            # Where each of the pack's own GEN boundaries lands in the gathered stream, which
            # is the count of gathered tokens before it. Derived rather than stored so it
            # cannot disagree in length with the causal stream's offsets below: the pack
            # decides how many segments there are (its samples, plus its pad segment), not
            # the plan. The gather is built in packed order, so it is sorted, which is what
            # searchsorted needs.
            else torch.searchsorted(reader_gather, full_q_offsets.long()).to(torch.int32)
        )  # [segments+1]
        kv_offsets = causal_k_normalized_offsets  # [segments+1]
        q_max_len = int(packed_query_states["max_full_len"]) if reader_gather is None else plan.gen_to_und_max_len
        kv_max_len = int(packed_key_normalized["max_causal_len"])
    gen_to_und_out, gen_to_und_lse = attention(
        (q if reader_gather is None else q[reader_gather]).unsqueeze(0),  # [1,N_readers,heads,head_dim]
        attend_k,  # [1,N_caption_keys,kv_heads,head_dim]
        attend_v,  # [1,N_caption_keys,kv_heads,head_dim]
        cumulative_seqlen_Q=q_offsets,
        cumulative_seqlen_KV=kv_offsets,
        max_seqlen_Q=q_max_len,
        max_seqlen_KV=kv_max_len,
        return_lse=True,
    )  # out: [1,N_readers,heads,head_dim], lse: [1,N_readers,heads]
    if reader_gather is not None:
        gen_to_und_out, gen_to_und_lse = MergeAttentionsBridge.apply(
            gen_to_und_out,
            gen_to_und_lse,
            _scatter_to_packed(reader_gather, num_gen_tokens),
            _gather_from_packed(reader_gather),
        )  # [1,N_gen,heads,head_dim], [1,N_gen,heads]

    # The same-view pass goes first, and that is an invariant rather than an ordering. It is the
    # only branch that covers every row of the stream -- the cross-instant one skips control
    # tokens, the gen->und one skips whatever reads no caption -- and a first branch that does
    # not cover a row silently destroys the real branches for it, see ``_scatter_to_packed``.
    outputs = [same_view_out, *cross_view_outs]
    lse_tensors = [same_view_lse, *cross_view_lses]
    # The gen->und pass always ran: a plan whose every item is cut off from the captions is
    # refused where it is built, so there is always something for it to read.
    outputs.append(gen_to_und_out)
    lse_tensors.append(gen_to_und_lse)
    full_res, _ = merge_attentions(
        outputs=outputs, lse_tensors=lse_tensors, torch_compile=True
    )  # [1,N_gen,heads,head_dim]
    full_out = full_res.squeeze(0).flatten(-2, -1)  # [N_full,heads*head_dim]

    # Already the pack's own stream length -- the passes covered the padding rather than
    # dropping it, so there is nothing to re-pad -- but the padding's own rows are zeroed. They
    # hold whatever a group of padding attending itself comes to, which is meaningless either
    # way, and zero is what every consumer of this pack has been given until now. Masked rather
    # than assigned in place: ``merge_attentions`` reaches the tensors it merged by data pointer
    # on the way back, and writing through this one would be writing through one of those.
    if plan.padded_gen_tokens > plan.num_gen_tokens:
        rows = torch.arange(full_out.shape[0], device=full_out.device).unsqueeze(-1)  # [N_full,1]
        full_out = torch.where(rows < plan.num_gen_tokens, full_out, full_out.new_zeros(()))

    return full_out
