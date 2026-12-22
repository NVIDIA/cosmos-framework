# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared multiview metadata, visibility rules, and masks for all Flex backends.

``two_way_attention`` (see ``attention.py``) computes the generator's attention over
every token of its own sample -- the UND (understanding / caption) tokens and the GEN
tokens together. Its dense path does that in one kernel because "attend to the whole
sample" is plain block-diagonal, which flash can express. The multiview supertoken
rules restrict the GEN->GEN quadrant only, and the resulting combined mask is no
longer block-diagonal, so the shared mask describes one fused attention call over
the concatenated ``[UND | GEN]`` key/value stream.

One fused call rather than two merged ones is deliberate. Splitting the quadrants into
separate kernels and recombining them with ``merge_attentions`` gives an identical
forward, but NATTEN's merge repairs the backward by writing the merged ``(out, lse)``
back into the buffers the attention kernel saved, and the heads-last conversion in the executor
copies those buffers, so the repair silently misses and the GEN branch backpropagates
against its local softmax normalization. Fusing needs no LSE, no merge, and no such
contract; ``flex_attention_test`` checks the fused gradients against a dense reference.

This runs in three explicit phases:

1. :class:`FlexMetadata` holds the per-token fields (packed ``sample_id``, plus the
   multiview supertoken fields ``frame_id`` / ``view_id`` / ``is_noisy`` /
   ``is_control``), covering the ``[UND | GEN]`` key stream;
   :func:`build_multiview_flex_metadata` derives them from a packed batch.
2. :func:`build_block_mask` derives a PyTorch ``BlockMask``, or
   :func:`build_flex_cudnn_mask` derives cuDNN interval endpoints, from that same
   metadata and visibility predicate. Both run once per forward outside decoder
   layers. GEN tokens are the queries, ``[UND | GEN]`` the keys.
3. The execution adapters in ``model/attention/flex/torch_backend.py`` and ``model/attention/flex/cudnn.py``
   run attention with the backend-specific mask or plan.

The PyTorch path carries a ``BlockMask``; the cuDNN path compiles interval
endpoints into a native plan. The per-token fields define their shared ``mask_mod``.
A PyTorch caller that just wants the mask for a packed multiview batch can use
:func:`build_multiview_block_mask`, which runs phases 1 and 2 and returns the mask.

Which kernels this lowers onto is ``torch_backend.resolve_flex_backend``'s answer, taken once per
forward: FlashAttention-4 where it is installed and supported, FlexAttention's Triton
kernels otherwise (``multiview_attention.backend`` in the model config pins either).
The explicit ``flex_cudnn`` backend uses interval endpoints for cuDNN's native plan.
The FA4 mask has to be built at ``torch_backend.flash_backend_block_size`` and its streams padded to that
coarser query block, so the returned :class:`torch_backend.FlexBackend` carries the block size and the
padding multiple alongside the kernel options rather than leaving the three to be matched
up by hand. ``flex_attention_bench`` times both backends and documents the install.

The PyTorch ``torch_backend.flex_attention`` executor runs as a complete attention with no log-sum-exp request:
it has nothing to merge with another attention term, and the FlashAttention-4 backward
refuses to differentiate through one anyway.

The supertoken rules :func:`build_block_mask` enforces, all within a sample: every non-control
sensor token reaches every non-control sensor token within whatever view footprint
``attention_scope`` admits (every view by default). Control tokens -- a WSM (World Scenario
Map) video or LiDAR control stream, say -- are a separate modality read off ``is_control``:
sensor tokens reach them at their own view only, and control tokens reach each other at their
own view only. A control query also reaches every non-control sensor key of its own view,
across all frames and noise states. Under the decomposed scope, the camera-pose action
rows of other views can optionally join the cross-view pass as keys of sensor queries and as
queries of each other, at the same capture-time rule the maskless folds use. Every GEN token,
conditioning or noisy, attends to every UND token of its own sample, as the dense gen->und pass
does. See
:func:`_multiview_pair_predicate` for the rules themselves; richer patterns mean more metadata
fields and a longer ``mask_mod``, not new varlen bookkeeping.

Encode the shared multiview visibility predicate as cuDNN interval endpoints.

The keys retain their fused ``[UND | GEN]`` order. Endpoint coordinates are global
within that stream, so different packed examples need neither reordered KV tensors
nor a separate attention call. The same predicate that builds PyTorch BlockMasks
sets every interval, including captions, controls, first-frame anchors and padding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Literal, Protocol, cast

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask

from cosmos_framework.configs.base.defaults.multiview_attention import (
    ATTENTION_SCOPES,
    CAPTION_ACCESSES,
    CAPTION_SCOPE_ALL,
    CAPTION_SCOPE_SAME_VIEW,
    AttentionScope,
    CaptionAccess,
    TemporalWindow,
    padded_temporal_window,
    resolve_caption_scope,
    validate_temporal_window_bounds,
)
from cosmos_framework.model.attention.flex.block_mask import (
    MaskMod,
    _check_block_aligned,
    build_block_mask_from_metadata_runs,
    metadata_run_groups,
)

# Upper bound on the [query runs, key runs] elements build_flex_cudnn_mask evaluates per chunk:
# 64 MiB for each int64 predicate intermediate.
_FLEX_CUDNN_MASK_CHUNK_ELEMENTS = 1 << 23


@dataclass
class FlexMetadata:
    """Per-key-token metadata that drives all Flex mask representations.

    Each field is a 1-D ``[seq_len]`` tensor covering the key/value stream the mask
    spans, in packed token order. All are ``int64`` except ``is_noisy`` and ``is_control``,
    which are ``bool``. Padding positions carry the sentinel ``-1`` (``False`` for the two
    bool fields) so real queries never attend to padding and padded queries attend only to
    padding (no empty-softmax NaN).

    The key stream is the concatenation ``[UND | GEN]``: ``num_und`` packed
    understanding tokens followed by the packed GEN tokens. PyTorch BlockMask
    backends require block-aligned streams; cuDNN adds no block alignment. The GEN tokens are
    also the queries, so the mask this drives is rectangular -- ``q_len`` rows,
    ``seq_len`` columns -- and query index ``i`` is key index ``i + num_und``. Leaving
    ``num_und`` at 0 describes a GEN-only stream and yields the square GEN self-attention
    mask, which is what the metadata unit tests exercise.

    All tensor fields are required. They describe the multiview supertoken layout and
    drive the ``mask_mod`` in :func:`build_block_mask`:

    * ``sample_id``: packed sample index per token; yields the block-diagonal
      same-sample constraint every rule requires. UND tokens carry the sample they
      belong to, which is the only field their rule reads.
    * ``frame_id``: per-token frame index; ``-1`` on UND tokens, which have no place in the
      camera grid.
    * ``view_id``: which camera view a token belongs to, and -- on a UND token -- which camera
      view its caption *describes*. The two readings share one column because the streams are
      disjoint: a GEN token is always a token of some view, a UND token is always text about
      one. ``-1`` marks a token no view owns: padding, and a sample-level caption (the single
      caption a batch without ``separate_view_text_tokenization`` packs, describing the whole
      rig). A ``-1`` UND key is reachable from every view, so a stream of them reproduces the
      unrestricted gen->und pass exactly.

      Only the gen->und rule reads the UND half. The sensor rules exclude UND keys outright
      and the control rules require ``is_control``, which no UND token carries -- see
      :func:`_multiview_pair_predicate`, which is where that separation is kept.
    * ``is_noisy``: ``bool`` tensor, ``True`` for noisy sensor tokens and
      ``False`` for conditioning tokens (and for UND tokens).
    * ``is_control``: ``bool`` tensor, ``True`` for tokens of a control item (e.g. a WSM --
      World Scenario Map -- control video), ``False`` for every other token (sensor and UND
      alike). It carries no per-item identity, so control tokens sharing a view read as one
      signal; since the control rules only ever pair within a view, that costs nothing as
      long as a view holds a single control stream, which is the caller's to arrange (see
      ``SensorMaskItem.is_control``). An ordinary T2V/I2V/V2V batch marks no control item, carries
      it all-``False``, and drops every control term out of the predicate on its own.
    * ``timestamp``: ``float`` tensor, the wall-clock instant (in seconds, relative to
      whatever origin the caller's items share) a token's ``(view, frame)`` cell was
      captured at; ``-1.0`` on UND tokens and on padding, matching the other fields'
      sentinel. Read only by the ``"decomposed"`` scope's temporal half, and only when
      ``decomposed_temporal_window_seconds`` is set -- see :func:`_multiview_pair_predicate`.
      A sensor token's timestamp is a function of its ``(view_id, frame_id)`` alone (one view's
      frames tick at one rate), which is what lets :func:`_metadata_groups` keep grouping on
      the integer fields without this one: two tokens sharing a run already share their
      timestamp. Under ``action_pattern`` ``cross_view`` / ``own_view`` an action item
      (``token_role="action"``) carries its own physical clock at its view; it is always a
      control and cross-view action, so its runs split from the view's sensor tokens and the
      grouping still holds.

    * ``caption_scope``: ``int64`` tensor, which of its sample's captions a GEN token reads:
      ``CAPTION_SCOPE_ALL`` (every one of them), ``CAPTION_SCOPE_SAME_VIEW`` (only the one
      written for its own view) or ``CAPTION_SCOPE_NONE`` (none at all). The whole of the
      gen->und rule reads this and nothing else on the query side.

      It is the resolution of :attr:`SensorMaskItem.caption_access` against the batch's caption
      layout, done in :func:`build_multiview_flex_metadata`: a camera is ``SAME_VIEW`` where the
      batch packs one caption per view and ``ALL`` where it packs a single sample-level one,
      since there the one caption describes the whole rig. A LiDAR sweep is ``ALL`` or ``NONE``
      by config, in either layout. Read only on the **query** side, so the UND prefix and the
      padding carry ``ALL``: neither is ever a real query, and the permissive value leaves the
      padding reaching the padding it already reached.

    The mask enforces, within a sample:

    * GEN Q -> UND K: as ``caption_scope`` says -- every UND token of the sample, only the
      one whose ``view_id`` matches the query's, or none at all (the gen->und pass);
    * sensor Q -> sensor K: within whatever ``AttentionScope`` admits (every view, its own
      view, or -- ``"decomposed"`` -- its own view or its own frame, or -- with
      ``decomposed_temporal_window_seconds`` set -- its own view or a key whose capture-time
      offset falls in the configured (start, end) interval),
      regardless of whether either token is conditioning;
    * sensor Q (conditioning or noisy) -> control K: same view, any frame;
    * control Q -> control K: same view, any frame;
    * control Q -> non-control sensor K: same view, any frame and noise state. This applies
      equally to camera and LiDAR streams;
    * sensor Q -> camera-pose action K of *another* view, only when
      ``sensor_attends_cross_view_action`` is enabled, at the capture-time window (or shared
      ``cross_view_instant``) the decomposed temporal half uses;
    * camera-pose action Q -> camera-pose action K of another view, only when
      ``action_attends_cross_view_action`` is enabled, under the same time rule;
    * camera-pose action Q -> non-control sensor K of another view, only when
      ``action_attends_cross_view_sensor`` is enabled, under the same time rule plus the first-frame
      anchor when ``includes_first_frame`` is set.

    The cross-view action rules read ``cross_view_action``, which marks the rows of a
    :attr:`SensorMaskItem.cross_view_action` item, and ``cross_view_instant``, each token's instant
    on its sample's anchor clock -- the item's frame midpoint quantised by the sample's first item's
    frame period, as the maskless folds bucket it. That is what pairs a raw-frame-rate action row
    with the latent frame it falls in when no window is configured. Both default to ``None``, which
    reads as no marked token; a metadata enabling either rule has to carry them.

    The radar camera rule uses the same boolean visibility table in both directions, indexed
    by a token's physical ``radar_id`` and the other token's physical ``camera_id``.
    Tokens outside either stream index a permissive final row or column.

    :func:`_multiview_pair_predicate` is where those rules are actually expressed, so it is
    the one to trust if this list and it ever drift apart.

    ``attention_scope`` is a choice rather than a description of the batch; it rides here
    so that the two places the predicate is built from -- the ``mask_mod`` the kernel
    calls and the block-level collapsing in :func:`build_block_mask` -- cannot be given
    different answers: a block the collapsing calls fully unmasked is one the kernel never
    calls ``mask_mod`` on at all, so the two disagreeing would not raise, it would silently
    attend across views.

    This type is an intermediate: :func:`build_block_mask` folds it into a
    :class:`BlockMask` for the PyTorch executor, while :func:`build_flex_cudnn_mask`
    encodes the same predicate as intervals for cuDNN plan construction. On the
    PyTorch path, the tensors stay reachable through the mask's ``mask_mod``
    closure, which the kernel evaluates on partially-masked blocks, so nothing
    here can be freed early.

    The original fields are required, deliberately: a default here is a
    silently narrower or wider mask, which is the one failure this type cannot surface --
    ``attention_scope`` changes what a token may attend, and ``caption_scope`` decides which
    of its sample's captions a token reads. A new
    construction site has to state each of them rather than inherit an answer, and the two
    that exist (:func:`build_multiview_flex_metadata` and the test builder) both do.
    ``includes_first_frame`` defaults off to preserve the existing visibility when adding
    the optional first-frame anchor. When enabled with a decomposed temporal window, sensor
    queries also reach sensor keys at frame zero of their sample. An item starting at a
    positive frame offset contributes no first-frame anchor.
    """

    seq_len: int
    sample_id: torch.Tensor
    frame_id: torch.Tensor
    view_id: torch.Tensor
    is_noisy: torch.Tensor
    is_control: torch.Tensor
    timestamp: torch.Tensor
    caption_scope: torch.Tensor
    num_und: int
    attention_scope: AttentionScope
    decomposed_temporal_window_seconds: TemporalWindow | None
    includes_first_frame: bool = False
    cross_view_action: torch.Tensor | None = None
    cross_view_instant: torch.Tensor | None = None
    sensor_attends_cross_view_action: bool = False
    action_attends_cross_view_action: bool = False
    action_attends_cross_view_sensor: bool = False
    action_pattern: str = "legacy"
    radar_id: torch.Tensor | None = None
    camera_id: torch.Tensor | None = None
    radar_camera_visibility: torch.Tensor | None = None  # [R+1,V+2], bool

    def __post_init__(self) -> None:
        if self.action_pattern not in ("legacy", "cross_view", "own_view"):
            raise ValueError(f"Unknown action attention pattern {self.action_pattern!r}")
        if self.action_pattern != "legacy" and (
            self.attention_scope != "decomposed" or self.decomposed_temporal_window_seconds is None
        ):
            raise ValueError("Unified action attention requires decomposed scope and an explicit time window")
        # Nothing enforces the Literal at runtime, and an unrecognised scope would not fail:
        # the predicate reads it by equality, so a typo leaves both gates off and masks as
        # "same_view". attrs already validated a scope that arrived via config, but this type
        # is also built directly, and a silently narrower mask is worse than a rejected one.
        if self.attention_scope not in ATTENTION_SCOPES:
            raise ValueError(f"Unknown attention_scope {self.attention_scope!r}; expected one of {ATTENTION_SCOPES}.")
        validate_temporal_window_bounds(self.decomposed_temporal_window_seconds)
        if self.includes_first_frame and (
            self.attention_scope != "decomposed" or self.decomposed_temporal_window_seconds is None
        ):
            raise ValueError("includes_first_frame requires attention_scope='decomposed' and a temporal window.")
        if (
            self.action_pattern == "cross_view"
            or self.sensor_attends_cross_view_action
            or self.action_attends_cross_view_action
            or self.action_attends_cross_view_sensor
        ):
            if self.attention_scope != "decomposed":
                raise ValueError(
                    "The cross-view action rules add camera-pose action tokens to the decomposed "
                    f"cross-view pass, so they need attention_scope='decomposed', got {self.attention_scope!r}."
                )
            if self.cross_view_action is None or self.cross_view_instant is None:
                raise ValueError(
                    "The cross-view action rules read cross_view_action and cross_view_instant, "
                    "which this metadata does not carry."
                )
        if (self.radar_id is None) != (self.radar_camera_visibility is None) or (self.camera_id is None) != (
            self.radar_camera_visibility is None
        ):
            raise ValueError("Radar-camera visibility requires both physical ID fields and their visibility table.")
        for name in ("cross_view_action", "cross_view_instant", "radar_id", "camera_id"):
            value = getattr(self, name)
            if value is not None and value.shape != (self.seq_len,):
                raise ValueError(f"FlexMetadata.{name} has shape {tuple(value.shape)}, expected ({self.seq_len},).")

    @property
    def q_len(self) -> int:
        """Query count: the GEN tail of the key stream."""
        return self.seq_len - self.num_und


def _build_stream_sample_ids(
    offsets: torch.Tensor,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Per-token sample id for one packed stream in packed order.

    ``offsets`` is the cumulative per-sample offset array for the stream (shape
    ``[num_samples + 1]``), so ``searchsorted`` maps every position to its sample. Positions at or
    beyond the last offset land on ``num_samples``, an id no real sample holds, which is what makes
    padding its own pseudo-sample: (a) real queries never attend to it and (b) padded queries
    attend only to each other, avoiding an empty-softmax NaN. Both properties fall out of the
    ``same_sample`` equality in :func:`_multiview_pair_predicate`, so nothing has to test for
    padding explicitly, and it holds whether or not ``offsets`` carries a trailing pad segment.
    Uses only tensor ops (no host sync) so it stays inside a compiled graph.

    Both streams of the fused key layout go through this: the GEN offsets give the
    query-side ids, the UND (causal) offsets the ids of the key prefix. They are held to the same
    sample count, so their padding shares one id and pads attend across the two.

    Returns a ``[seq_len]`` ``int64`` tensor.
    """
    positions = torch.arange(seq_len, device=device)  # [seq_len]
    return torch.searchsorted(offsets[1:].contiguous(), positions, right=True)  # [seq_len]


def _und_flags(metadata: FlexMetadata) -> torch.Tensor:
    """``[seq_len]`` bool marking the UND prefix of the key stream.

    Derived from ``num_und`` rather than stored, so it cannot drift out of step with
    the concatenation the metadata describes. Both the predicate and the run splitting
    in :func:`_metadata_groups` read it: a run that straddled the UND/GEN boundary
    would hold tokens the predicate treats differently, which is exactly what the run
    collapsing assumes cannot happen.
    """
    positions = torch.arange(metadata.seq_len, device=metadata.sample_id.device)  # [seq_len]
    return positions < metadata.num_und  # [seq_len], bool


@dataclass(frozen=True)
class _StreamFields:
    """The metadata one side of the predicate reads, indexed in that side's own coordinates.

    Bundled per side because the two sides of this mask are different streams: the keys
    span ``[UND | GEN]`` and the queries are its GEN tail. Giving the query side its own
    tensors is what lets the predicate index both sides directly, with no offset between
    the two coordinate systems -- see :func:`_multiview_mask_mod` for why that matters to
    the FlashAttention-4 backend.
    """

    sample_id: torch.Tensor
    frame_id: torch.Tensor
    view_id: torch.Tensor
    is_noisy: torch.Tensor
    is_control: torch.Tensor
    is_und: torch.Tensor
    timestamp: torch.Tensor
    caption_scope: torch.Tensor
    # Unstated, these mark no token, which leaves both cross-view action rules inert: they can
    # only add pairs keyed on a marked token, so the default can never widen a mask.
    cross_view_action: torch.Tensor | None = None
    cross_view_instant: torch.Tensor | None = None
    # Empty when the attention mask does not use the radar-by-camera visibility table.
    radar_id: torch.Tensor | None = None
    camera_id: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.cross_view_action is None:
            object.__setattr__(self, "cross_view_action", torch.zeros_like(self.is_control))  # [S], bool
        if self.cross_view_instant is None:
            object.__setattr__(self, "cross_view_instant", torch.full_like(self.frame_id, -1))  # [S]

        if self.radar_id is None and self.camera_id is None:
            empty_ids = self.frame_id.new_empty(0, dtype=torch.int32)  # [0], never indexed
            object.__setattr__(self, "radar_id", empty_ids)
            object.__setattr__(self, "camera_id", empty_ids)

    def tail(self, start: int) -> _StreamFields:
        """The same fields covering the tokens from ``start`` on, re-based to offset zero.

        Copies, not views: a view of ``field[start:]`` carries ``start`` as its storage offset,
        which under dynamic shapes reaches the graph as a symbolic scalar -- rejected by the
        FlashAttention-4 backend for the same reason a captured Python int is, see
        :func:`_multiview_mask_mod`. Cloning leaves the fields' own lengths as the only symbols
        the mask carries, and those the backend accepts. The cost is one copy of every metadata
        row in the GEN stream per step, alongside the mask itself.
        """
        return _StreamFields(**{f.name: getattr(self, f.name)[start:].clone() for f in fields(self)})


def _key_stream_fields(metadata: FlexMetadata) -> _StreamFields:
    """The fields as stored: one entry per token of the ``[UND | GEN]`` key stream.

    A metadata without the optional cross-view action fields reads as one marking no token:
    ``cross_view_action`` all ``False`` and ``cross_view_instant`` at the ``-1`` sentinel, which
    :class:`_StreamFields` fills in.
    """
    return _StreamFields(
        sample_id=metadata.sample_id,
        frame_id=metadata.frame_id,
        view_id=metadata.view_id,
        is_noisy=metadata.is_noisy,
        is_control=metadata.is_control,
        is_und=_und_flags(metadata),
        timestamp=metadata.timestamp,
        caption_scope=metadata.caption_scope,
        cross_view_action=metadata.cross_view_action,
        cross_view_instant=metadata.cross_view_instant,
        radar_id=metadata.radar_id,
        camera_id=metadata.camera_id,
    )


def _query_stream_fields(metadata: FlexMetadata) -> _StreamFields:
    """The same fields for the queries, i.e. the GEN tail of the key stream.

    Each is the ``[num_und:]`` tail of a key-stream field, copied to its own storage
    (:meth:`_StreamFields.tail`), so query ``i`` reads exactly what key ``i + num_und``
    reads. ``is_und`` comes along as an all-``False`` tail rather than being special-cased,
    which keeps one predicate serving both this and the key-key form.
    """
    return _key_stream_fields(metadata).tail(metadata.num_und)


def _multiview_pair_predicate(
    q_fields: _StreamFields,
    kv_fields: _StreamFields,
    attention_scope: AttentionScope,
    decomposed_temporal_window_seconds: TemporalWindow | None = None,
    includes_first_frame: bool = False,
    sensor_attends_cross_view_action: bool = False,
    action_attends_cross_view_action: bool = False,
    action_attends_cross_view_sensor: bool = False,
    radar_camera_visibility: torch.Tensor | None = None,
    action_pattern: str = "legacy",
) -> MaskMod:
    """Return the multiview supertoken predicate, reading each side's own fields.

    Passing the key-stream fields on both sides gives the predicate over **key-stream
    coordinates**, which is what the block-level collapsing in :func:`build_block_mask`
    needs: it evaluates the predicate on group representatives, and those are key-stream
    positions on both sides. Passing the query fields on the left instead gives the
    ``mask_mod`` FlexAttention itself calls -- see :func:`_multiview_mask_mod`.

    All rules are gated on ``same_sample`` (block-diagonal packing). On top of
    that, using the per-token frame/view/modality metadata:

    * a GEN Q attends the UND K of its sample as its ``caption_scope`` says: all of them
      (``CAPTION_SCOPE_ALL``), only the one written for its own view (``SAME_VIEW``, matched
      by ``same_view`` against the key's ``view_id``), or none at all (``NONE``, a LiDAR stream
      under ``lidar_attends_captions=False``) -- the gen->und pass. The key's ``view_id`` is
      consulted in the ``SAME_VIEW`` arm alone; the layout question it used to answer -- that a
      single sample-level caption is reachable from every view -- is settled when the scope is
      resolved, see :func:`build_multiview_flex_metadata`;
    * every sensor Q attends every sensor K within whatever ``attention_scope`` admits
      (every view, its own view, or -- ``"decomposed"`` -- its own view or its own frame /
      temporal window), regardless of whether either token is conditioning;
    * sensor Q (conditioning or noisy alike) attends every control K of its **own view**, any
      frame;
    * control Q attends every control K of its **own view**, any frame;
    * a control Q also attends every non-control sensor K of its **own view**, at any frame and
      noise state. Camera and LiDAR streams use the same rule; their disjoint view offsets
      prevent cross-sensor pairs;
    * when ``sensor_attends_cross_view_action`` is enabled, a sensor Q also attends the
      ``cross_view_action`` K of every **other view** of its sample that the decomposed temporal
      half admits: within the capture-time window when one is configured, at the query's own
      ``cross_view_instant`` otherwise;
    * when ``action_attends_cross_view_action`` is enabled, a ``cross_view_action`` Q attends the
      ``cross_view_action`` K of every other view under that same time rule;
    * when ``action_attends_cross_view_sensor`` is enabled, a ``cross_view_action`` Q attends the
      non-control sensor K of every other view under that same time rule, and also their first
      frame under ``includes_first_frame``;
    * when ``radar_camera_visibility`` is set, the sensor rule checks the physical radar and
      camera IDs in the visibility table, in either direction, first-frame anchor
      included, since it is part of that rule. Radar's own view, its control stream, its captions
      and LiDAR keep the reach the rules above give them. See :func:`_with_radar_camera_rule`.

    Those three are the cross-view exceptions to "every control rule is a view rule": the marked
    rows are camera-pose action controls, which the maskless folds add to their capture-time
    cross-view rectangles, and the three rules reproduce those rectangles exactly. No action row is
    ever a first-frame key: it is timed from video frame 1 -- a
    :attr:`SensorMaskItem.cross_view_action` item carries ``frame_offset`` 1 or later -- so none
    sits at the first frame. An action query reaching sensor keys does take their first frame.

    Every control rule here is a view rule rather than a ``(frame, view)`` rule: every
    scope gives a query its own view at *any* frame, which makes ``"same_view"`` a clip's
    own attention rather than a set of stills. Frames are free at the block level
    because :func:`_metadata_groups` already splits its runs per ``(item, frame, view)``
    cell, so the coarse predicate tells views and frames apart without a finer grouping.

    ``"decomposed"``'s temporal half is, by default, "the query's own frame index" --
    ``same_frame``, which only means the same instant when every sensor shares one clock.
    ``decomposed_temporal_window_seconds`` replaces that with a real-time comparison instead:
    a key is in the query's temporal reach when ``start <= k_timestamp - q_timestamp <= end``
    (both bounds widened by a small float32 tolerance, since
    ``timestamp`` is computed from ``frame_id * seconds_per_frame`` and a pair meant to land
    exactly on a boundary can round a hair past it). Bounds (-N, 0) restrict cross-view keys
    to at or before the query -- what lets a 7.5 Hz camera and a 10 Hz LiDAR sweep register
    against each other by real capture time rather than by a frame index neither shares. Left
    ``None``, the scope keeps its original same-frame-index meaning. A positive
    end bound admits future keys as well; (-N, N) gives a symmetric window. This
    does not change same-view, control, caption, or sample-isolation rules.
    ``includes_first_frame`` additionally admits the sample's sensor keys at frame zero
    for sensor queries, including keys outside the window. It adds no duplicate contribution
    when that first frame already lies inside the window.

    A batch with no control item carries ``is_control`` all-``False``, which drops all
    control terms on its own -- see :class:`FlexMetadata`.

    ``gen_to_und`` is the sole term admitting a UND key, and the other rules say so explicitly:
    ``sensor_to_sensor`` and ``control_to_sensor`` carry ``~k_und``, while ``sensor_to_control``
    and ``control_to_control`` require ``k_control``, which no UND token carries. That is
    load-bearing rather than tidiness. ``view_id`` on a UND token names the view its caption
    describes (see :class:`FlexMetadata`), so ``same_view`` matches a caption against the camera
    it was written for -- which is exactly what ``gen_to_und`` wants and exactly what the other
    rules must not act on. Under ``"all_views"`` ``reaches_every_view`` alone satisfies
    ``in_scope``, so without ``~k_und`` a per-view caption would come in through
    ``sensor_to_sensor`` and reach every view no matter what ``gen_to_und`` says.

    Padding carries ``-1`` in every id field, so real queries never see it and padded queries
    attend only to padding. The packer keeps at least one padded row on each stream once
    either is padded, so a padded query always has a padded key to attend to.
    """
    # The scope enters as tensors rather than as the string/float it arrives as: the closure
    # below is what Inductor traces, and a captured scalar is what the FlashAttention-4 backend
    # refuses to lower -- see :func:`_multiview_mask_mod` and the structural test that pins
    # it. Folding it into the expression rather than branching around it also leaves one path
    # through the predicate, so the element-level and block-level forms cannot come apart.
    # Both gates off leaves the query its own view, which every scope admits.
    device = q_fields.view_id.device
    if action_pattern != "legacy":
        sensor_attends_cross_view_action = action_pattern == "cross_view"
        action_attends_cross_view_action = action_pattern == "cross_view"
        action_attends_cross_view_sensor = action_pattern == "cross_view"
    semantic_actions = torch.tensor(action_pattern != "legacy", device=device)
    reaches_every_view = torch.tensor(attention_scope == "all_views", device=device)
    is_decomposed = torch.tensor(attention_scope == "decomposed", device=device)
    sensor_reaches_action = torch.tensor(sensor_attends_cross_view_action, device=device)  # [], bool
    action_reaches_action = torch.tensor(action_attends_cross_view_action, device=device)  # [], bool
    action_reaches_sensor = torch.tensor(action_attends_cross_view_sensor, device=device)  # [], bool
    # The caption scopes, as tensors for the same reason as the gates above: the closure below
    # is what Inductor traces, and a captured Python int is what FA4 refuses to lower.
    scope_all = torch.tensor(CAPTION_SCOPE_ALL, device=device)  # [], int64
    scope_same_view = torch.tensor(CAPTION_SCOPE_SAME_VIEW, device=device)  # [], int64
    has_temporal_window = torch.tensor(decomposed_temporal_window_seconds is not None, device=device)
    # The value is meaningless while has_temporal_window is False (the same_frame branch runs
    # instead), so 0.0 stands in rather than a sentinel that would need its own guard.
    # timestamp is frame_id * seconds_per_frame in float32 (build_multiview_flex_metadata), so a
    # pair that is mathematically exactly on the window boundary -- the motivating case, aligning
    # sensors at rates like 7.5 Hz and 10 Hz -- can round a hair to either side of it. The shared
    # padded_temporal_window helper widens both edges of the interval by a tolerance above float32
    # rounding noise at realistic frame counts, and well below any window worth configuring in
    # seconds, so it only ever pulls a boundary pair back in, never admits an unrelated one.
    bounds = padded_temporal_window(decomposed_temporal_window_seconds)
    # Separate scalar allocations keep captured storage offsets zero for FA4 lowering.
    temporal_window_start = torch.tensor(0.0 if bounds is None else bounds[0], dtype=torch.float32, device=device)  # []
    temporal_window_end = torch.tensor(0.0 if bounds is None else bounds[1], dtype=torch.float32, device=device)  # []
    if includes_first_frame:
        # Anchor sensor frame zero. Captions, control streams and padding are excluded;
        # an item starting at a positive frame offset has no frame-zero key to admit.
        first_sensor_frame = (~kv_fields.is_und) & (~kv_fields.is_control) & (kv_fields.frame_id == 0)  # [K]
    else:
        first_sensor_frame = torch.zeros_like(kv_fields.is_control)  # [K]

    if action_pattern != "legacy" and includes_first_frame:
        # The anchor is physical t=0, not necessarily the first stored row.
        first_sensor_frame = (~kv_fields.is_und) & (~kv_fields.is_control) & (kv_fields.timestamp == 0)
    first_action_frame = (
        cast(torch.Tensor, kv_fields.cross_view_action) & (kv_fields.timestamp == 0)
        if action_pattern == "cross_view" and includes_first_frame
        else torch.zeros_like(kv_fields.is_control)
    )

    def pair_allowed(
        b: torch.Tensor,
        h: torch.Tensor,
        q_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        same_sample = q_fields.sample_id[q_idx] == kv_fields.sample_id[kv_idx]
        same_frame = q_fields.frame_id[q_idx] == kv_fields.frame_id[kv_idx]
        same_view = q_fields.view_id[q_idx] == kv_fields.view_id[kv_idx]
        q_control = q_fields.is_control[q_idx]
        k_control = kv_fields.is_control[kv_idx]
        k_und = kv_fields.is_und[kv_idx]

        # GEN Q -> UND K: the sample's captions, conditioning and noisy alike, as the query's
        # own scope says. On a UND key view_id is the view the caption *describes* (see
        # FlexMetadata), so same_view reads "this caption is about the querying camera's view" --
        # which is why only the SAME_VIEW arm consults it. NONE admits nothing and ALL everything
        # of the sample, neither needing the key's view at all. Read on the query side only: what
        # a caption *is* does not change, only who may read it.
        caption_scope = q_fields.caption_scope[q_idx]
        gen_to_und = k_und & (
            (caption_scope == scope_all)
            | (
                (caption_scope == scope_same_view)
                & (same_view | (semantic_actions & (kv_fields.view_id[kv_idx] == -1)))
            )
        )
        # The "own instant" half of decomposed: same frame index by default, or a
        # bounded gap in real capture time once a window is configured (past-only by default).
        timestamp_offset = kv_fields.timestamp[kv_idx] - q_fields.timestamp[q_idx]  # broadcast Q/K shape
        within_temporal_window = (timestamp_offset >= temporal_window_start) & (
            timestamp_offset <= temporal_window_end
        )  # broadcast Q/K shape
        reaches_own_instant = is_decomposed & (  # broadcast Q/K shape
            torch.where(has_temporal_window, within_temporal_window, same_frame) | first_sensor_frame[kv_idx]
        )
        # Sensor attention uses the same view/instant footprint for conditioning and noisy
        # tokens, matching the dense base I2V/V2V attention pattern within that scope.
        in_scope = reaches_every_view | same_view | reaches_own_instant
        # ``~k_und`` here and on control_to_sensor below keeps gen_to_und the *only* term that
        # admits a UND key, which is what makes the caption scoping above mean anything. Without
        # it on sensor_to_sensor, a UND key (is_control=False) satisfies the rule under
        # "all_views", where reaches_every_view alone satisfies in_scope, and every per-view
        # caption reaches every view no matter what gen_to_und says. Since view_id on a UND
        # token now names its caption's view, same_view can match a UND key outright, so the
        # exclusion has to be explicit rather than resting on the old -1 sentinel.
        sensor_to_sensor = (~q_control) & (~k_control) & (~k_und) & in_scope
        # Sensor Q (any) -> control K and control Q -> control K: own view, any frame. Neither
        # can reach a UND key: both require k_control, which no UND token carries.
        sensor_to_control = (~q_control) & k_control & same_view
        control_to_control = q_control & k_control & same_view
        # A control Q reaches every non-control sensor K of its own view, at every frame.
        # Camera and LiDAR use disjoint view offsets, so this cannot cross them.
        control_to_sensor = q_control & (~k_control) & (~k_und) & same_view  # [...], bool

        return same_sample & (  # [...], bool
            gen_to_und | sensor_to_sensor | sensor_to_control | control_to_control | control_to_sensor
        )

    if not (sensor_attends_cross_view_action or action_attends_cross_view_action or action_attends_cross_view_sensor):
        # Both rules off admit nothing more, so the traced closure leaves them out entirely rather
        # than gathering and comparing two more fields per element of every partial block.
        return _with_radar_camera_rule(pair_allowed, q_fields, kv_fields, radar_camera_visibility)

    def pair_allowed_with_cross_view_actions(
        b: torch.Tensor,
        h: torch.Tensor,
        q_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        # Cross-view camera-pose actions: another view's marked rows, at the decomposed temporal
        # half's time rule. Without a window that is the shared anchor-clock instant rather than
        # the frame index, since an action row ticks at the raw frame rate, not the latent one.
        # No action row is a first-frame key: none is timed at the first frame. An action query reaching the
        # other views' sensor tokens takes their first frame under the anchor, as a sensor query does. UND
        # and padding keys carry no mark and are excluded from the sensor term, so no term admits them.
        same_sample = q_fields.sample_id[q_idx] == kv_fields.sample_id[kv_idx]
        same_view = q_fields.view_id[q_idx] == kv_fields.view_id[kv_idx]
        timestamp_offset = kv_fields.timestamp[kv_idx] - q_fields.timestamp[q_idx]  # broadcast Q/K shape
        within_temporal_window = (timestamp_offset >= temporal_window_start) & (timestamp_offset <= temporal_window_end)
        same_instant = q_fields.cross_view_instant[q_idx] == kv_fields.cross_view_instant[kv_idx]
        reaches_cross_view_time = torch.where(has_temporal_window, within_temporal_window, same_instant)
        reaches_cross_view_action = (
            is_decomposed
            & (~same_view)
            & cast(torch.Tensor, kv_fields.cross_view_action)[kv_idx]
            & (reaches_cross_view_time | first_action_frame[kv_idx])
        )  # [...], bool
        reaches_cross_view_sensor = (
            is_decomposed
            & (~same_view)
            & (~kv_fields.is_control[kv_idx])
            & (~kv_fields.is_und[kv_idx])
            & (reaches_cross_view_time | first_sensor_frame[kv_idx])
        )  # [...], bool
        sensor_to_cross_view_action = sensor_reaches_action & (~q_fields.is_control[q_idx]) & reaches_cross_view_action
        action_to_cross_view_action = (
            action_reaches_action & q_fields.cross_view_action[q_idx] & reaches_cross_view_action
        )
        action_to_cross_view_sensor = (
            action_reaches_sensor & q_fields.cross_view_action[q_idx] & reaches_cross_view_sensor
        )
        return pair_allowed(b, h, q_idx, kv_idx) | (  # [...], bool
            same_sample & (sensor_to_cross_view_action | action_to_cross_view_action | action_to_cross_view_sensor)
        )

    return _with_radar_camera_rule(pair_allowed_with_cross_view_actions, q_fields, kv_fields, radar_camera_visibility)


class RadarCameraFields(Protocol):
    """Physical IDs shared by bidirectional and causal camera/radar masks."""

    @property
    def radar_id(self) -> torch.Tensor | None: ...

    @property
    def camera_id(self) -> torch.Tensor | None: ...


def _with_radar_camera_rule(
    predicate: MaskMod,
    q_fields: RadarCameraFields,
    kv_fields: RadarCameraFields,
    visible: torch.Tensor | None,
) -> MaskMod:
    """Intersect the existing attention rules with physical radar-camera visibility in both directions.

    The final row and column allow pairs involving other modalities, captions or padding.
    A mask without the rule returns the original predicate and captures no extra tensors.
    """
    if visible is None:
        return predicate
    q_radar, q_camera = q_fields.radar_id, q_fields.camera_id
    k_radar, k_camera = kv_fields.radar_id, kv_fields.camera_id
    assert q_radar is not None and q_camera is not None and k_radar is not None and k_camera is not None

    def pair_allowed_with_radar_camera_rule(
        b: torch.Tensor,
        h: torch.Tensor,
        q_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        radar_to_camera = visible[q_radar[q_idx], k_camera[kv_idx]]  # [...], bool
        camera_to_radar = visible[k_radar[kv_idx], q_camera[q_idx]]  # [...], bool
        return predicate(b, h, q_idx, kv_idx) & radar_to_camera & camera_to_radar  # [...], bool

    return pair_allowed_with_radar_camera_rule


def _multiview_mask_mod(metadata: FlexMetadata) -> MaskMod:
    """The predicate in FlexAttention's own index convention: ``q_idx`` numbers GEN from zero.

    This closure ends up inside the :class:`BlockMask` and is therefore the one Inductor
    traces, so what it captures is a hard constraint: tensors only, and tensors that start at
    offset zero. The obvious alternative -- keep the key-stream predicate and shift the row
    index, ``pair_allowed(q_idx + num_und, kv_idx)`` -- captures ``num_und`` as a Python int,
    and the FlashAttention-4 backend rejects the whole graph for it, because a captured scalar
    goes dynamic as soon as the enclosing region is compiled with dynamic shapes and CuteDSL
    cannot inline a symbolic value into its template. Slicing the fields per side does not get
    rid of that scalar either -- it moves it into the slice's storage offset, which goes
    dynamic just the same, hence the copy in :meth:`_StreamFields.tail`.

    Symbolically *shaped* fields are fine: a training run holds one graph over a hundred
    padded geometries on the flash backend, because the lengths the mask needs are ones the
    surrounding graph already has symbols for, so nothing is lifted into the subgraph. A
    caller without that relation available can still trip the check, as ``attention_test``
    exercises.
    """
    return _metadata_pair_predicate(metadata, _query_stream_fields(metadata), _key_stream_fields(metadata))


def _metadata_pair_predicate(metadata: FlexMetadata, q_fields: _StreamFields, kv_fields: _StreamFields) -> MaskMod:
    """:func:`_multiview_pair_predicate` over ``q_fields`` x ``kv_fields``, under the rules ``metadata`` sets.

    The kernel's ``mask_mod`` and :func:`build_block_mask`'s tile classification both come from
    here, so no rule can reach one and miss the other: the kernel never calls ``mask_mod`` on a
    tile the classification marks fully visible.
    """
    return _multiview_pair_predicate(
        q_fields,
        kv_fields,
        metadata.attention_scope,
        decomposed_temporal_window_seconds=metadata.decomposed_temporal_window_seconds,
        includes_first_frame=metadata.includes_first_frame,
        sensor_attends_cross_view_action=metadata.sensor_attends_cross_view_action,
        action_attends_cross_view_action=metadata.action_attends_cross_view_action,
        action_attends_cross_view_sensor=metadata.action_attends_cross_view_sensor,
        radar_camera_visibility=metadata.radar_camera_visibility,
        action_pattern=metadata.action_pattern,
    )


@dataclass(frozen=True)
class SensorMaskItem:
    """One latent clip of one generation stream, as the multiview mask sees it.

    An item is a camera clip, a LiDAR range clip, or a control stream conditioning one of
    those. It contributes ``latent_t * patch_h * patch_w`` tokens laid out view-outer,
    frame-inner, spatial-innermost -- the camera-major order the multiview dataset
    concatenates its per-camera clips in.

    The per-item invariants are checked here, at construction, rather than by the builder
    that consumes a batch of these: an item whose latent axis does not divide into its
    views, or whose condition mask does not cover that axis, is malformed on its own terms,
    and catching it here names the one item rather than an index into a flattened list.

    The clip's fields are required, for the reason :class:`FlexMetadata`
    states of its own: each one changes what the mask admits, and a silently narrower or wider
    mask is the one failure this type cannot surface. ``num_views`` and ``view_offset`` place
    the item on the view grid every rule compares in, ``is_control`` moves it between two sets
    of rules, ``caption_access`` decides which captions it reads, and ``seconds_per_frame`` is
    what the windowed form of ``"decomposed"`` compares -- a default of ``1.0`` there is a
    sensor silently declared to tick once a second, which is wrong for every real one and only
    harmless while nothing reads it. A caller states the item it means.

    Attributes:
        token_shape: ``(latent_t, patch_h, patch_w)``, where ``latent_t = num_views *
            frames_per_view`` counts the camera-major latent axis.
        condition_mask: ``[latent_t]`` over that same axis, a non-zero entry marking a
            conditioning (clean) frame -- what ``SequencePacker.pack_vision_tokens``
            appends to ``vision.condition_mask``. Any shape whose element count is
            ``latent_t`` will do; the builder reshapes it.
        num_views: cameras this item covers.
        view_offset: where its views start on its sample's view axis. Items on disjoint
            offsets are paired by no rule at all, which is what keeps a second sensor's
            clips off the camera rig's views -- see :func:`build_multiview_flex_metadata`.
        is_control: whether this is a control stream rather than a target conditioning on
            one. The mask confines a control item to its own view and keeps it out of the
            sensor rules entirely -- see :func:`_multiview_pair_predicate`.
        seconds_per_frame: real-world time between two consecutive latent frames of one of
            this item's cameras, i.e. the inverse of that sensor's latent frame rate. Only
            read to build :attr:`FlexMetadata.timestamp`, which only the ``"decomposed"``
            scope's ``decomposed_temporal_window_seconds`` form consults -- every other rule
            and the plain ``"decomposed"`` form compare ``frame_id`` directly.
        caption_access: what this item is to its sample's captions, stated without reference to
            how many of them there are -- see ``CaptionAccess``. ``"camera"`` is one of the
            rig's cameras: it reads the caption written for its view, or the sample's single
            caption where that is all there is, which :func:`build_multiview_flex_metadata`
            resolves against the layout. ``"all_captions"`` is a LiDAR sweep, which fuses the
            whole rig and so reads every caption; a sweep under
            ``lidar_attends_captions=False`` is ``"no_captions"`` and reads none, denoising
            against the other sensors and its control stream alone. This is also what says
            which views a per-view caption layout has to cover: the cameras' and no others,
            see :func:`_camera_views_of_sample`.
        frame_offset: first frame on the item's clock. Clips start at zero by default; a
            ``cross_view_action`` item starts at one, after the initial observation: its row ``r``
            is the step into video frame ``r + 1``.
        cross_view_action: whether this control item is a camera-pose action whose rows join the
            cross-view action rules -- ``sensor_attends_cross_view_action`` and
            ``action_attends_cross_view_action`` in :func:`build_multiview_flex_metadata`. Only a
            control item can carry it: a sensor item already takes part in the cross-view pass.
        frame_timestamps: optional ``[frames_per_view]`` measured capture time of each frame, in
            seconds on the sample's clock. When set it replaces ``(frame + frame_offset) *
            seconds_per_frame`` as the frame's :attr:`FlexMetadata.timestamp` -- for a sensor
            whose frames carry their own times, such as radar scans placed at their measurement
            time. Every other rule still reads the frame index.
        is_radar: whether this is an item of the radar stream, target or control.
        radar_sensor_slot: stable physical sensor ID of a radar item (front by default).
        camera_ids: physical camera IDs in this item's selected view order when radar visibility is enabled.
        token_role: ``"action"`` for an action item described with its own physical timestamps under
            ``mask.action_pattern`` ``cross_view`` / ``own_view`` (each typed action stream bound to its mount camera, or a
            camera-pose action item); ``"sensor"`` otherwise.
    """

    token_shape: tuple[int, ...]
    condition_mask: torch.Tensor
    num_views: int
    view_offset: int
    is_control: bool
    seconds_per_frame: float
    caption_access: CaptionAccess
    frame_offset: int = 0
    cross_view_action: bool = False
    frame_timestamps: torch.Tensor | None = None
    is_radar: bool = False
    camera_ids: torch.Tensor | None = None  # [V]
    radar_sensor_slot: int = 0
    # Token role is independent of conditioning and of the stream sampling rate.
    token_role: Literal["sensor", "action"] = "sensor"

    def __post_init__(self) -> None:
        if self.frame_offset < 0:
            raise ValueError(f"SensorMaskItem.frame_offset must be nonnegative, got {self.frame_offset}.")
        if self.camera_ids is not None:
            if self.is_radar:
                raise ValueError("A radar item cannot carry camera_ids.")
            if self.camera_ids.shape != (self.num_views,):
                raise ValueError(
                    f"Expected one physical camera ID per view ({self.num_views}), got {self.camera_ids.shape}."
                )
        if self.cross_view_action and self.token_role != "action" and self.frame_offset < 1:
            raise ValueError(
                f"SensorMaskItem.cross_view_action rows are timed from video frame 1, got frame_offset={self.frame_offset}."
            )
        if self.cross_view_action and self.token_role != "action" and not self.is_control:
            raise ValueError(
                "SensorMaskItem.cross_view_action marks a camera-pose action control; a sensor item "
                "already queries and keys the cross-view pass."
            )
        if self.token_role not in ("sensor", "action"):
            raise ValueError(f"Unknown token role {self.token_role!r}")
        if self.num_views < 1 or self.latent_t % self.num_views != 0:
            raise ValueError(
                f"SensorMaskItem has latent_t={self.latent_t}, which is not divisible by num_views={self.num_views}."
            )
        if self.condition_mask.numel() != self.latent_t:
            raise ValueError(
                f"SensorMaskItem condition mask covers {self.condition_mask.numel()} frames, expected {self.latent_t}."
            )
        if self.seconds_per_frame <= 0:
            raise ValueError(f"SensorMaskItem.seconds_per_frame must be positive, got {self.seconds_per_frame}.")
        if self.frame_timestamps is not None:
            frames_per_view = self.latent_t // self.num_views
            if self.frame_timestamps.ndim != 1 or int(self.frame_timestamps.shape[0]) != frames_per_view:
                raise ValueError(
                    f"SensorMaskItem.frame_timestamps must have shape ({frames_per_view},), "
                    f"got {tuple(self.frame_timestamps.shape)}."
                )
            # Host timestamps are checked on their values: three tensor ops cost more than the rest
            # of an item's validation, and a large multiview pack validates thousands of items.
            if self.frame_timestamps.device.type == "cpu":
                finite = all(map(math.isfinite, self.frame_timestamps.tolist()))
            else:
                finite = bool(torch.isfinite(self.frame_timestamps).all())
            if not finite:
                raise ValueError("SensorMaskItem.frame_timestamps must be finite.")
        # Nothing enforces the Literal at runtime, and an unrecognised access would not fail
        # loudly: the resolution below reads it by equality, so a typo would silently land on
        # the LiDAR branch and change which captions the item reads.
        if self.caption_access not in CAPTION_ACCESSES:
            raise ValueError(
                f"Unknown SensorMaskItem caption_access {self.caption_access!r}; expected one of {CAPTION_ACCESSES}."
            )

    @property
    def latent_t(self) -> int:
        """Frames on the camera-major latent axis, i.e. ``num_views * frames_per_view``."""
        return self.token_shape[0]

    @property
    def frames_per_view(self) -> int:
        """Latent frames one of this item's cameras contributes."""
        return self.latent_t // self.num_views

    @property
    def spatial_tokens(self) -> int:
        """Tokens one latent frame of one camera contributes."""
        return self.token_shape[1] * self.token_shape[2]

    @property
    def num_tokens(self) -> int:
        """GEN tokens this item owns."""
        return self.latent_t * self.spatial_tokens

    @property
    def view_grid(self) -> tuple[int, int]:
        """``(num_views, frames_per_view)``, the grid its tokens are laid out on."""
        return (self.num_views, self.frames_per_view)


@dataclass(frozen=True)
class CaptionMaskItem:
    """One caption of one sample's UND stream, as the multiview mask sees it.

    A batch without ``separate_view_text_tokenization`` packs a single caption describing the
    whole rig; one with it packs one caption per camera, and this is what tells the mask which
    camera each of them describes.

    Attributes:
        view_id: the camera view this caption describes, on the same view axis
            :attr:`SensorMaskItem.view_offset` numbers -- so a caption's ``view_id`` equals the
            ``view_id`` its camera's tokens carry, which is what the gen->und rule compares.
            ``-1`` marks a sample-level caption, reachable from every view.
        num_tokens: UND tokens this caption owns, framing (BOS / EOS / start-of-generation)
            included, i.e. the caption's own span of the causal stream.
    """

    view_id: int
    num_tokens: int

    def __post_init__(self) -> None:
        if self.num_tokens < 1:
            raise ValueError(f"CaptionMaskItem covers {self.num_tokens} tokens; a caption owns at least one.")
        if self.view_id < -1:
            raise ValueError(
                f"CaptionMaskItem view_id must be a view index or -1 for a sample-level caption, got {self.view_id}."
            )


def _camera_views_of_sample(sample_items: Sequence[SensorMaskItem]) -> set[int]:
    """The view ids of a sample's camera items -- the views a caption may describe.

    Asks the items what they are (``caption_access == "camera"``) rather than inferring it from
    which captions they read: a sweep is excluded because it is not one of the rig's cameras, and
    that stays true whether it reads every caption of its sample or none of them. Control items
    are included, since a control stream sits on the view of the target it conditions and so
    shares that view's caption.
    """
    return {
        item.view_offset + view
        for item in sample_items
        if item.caption_access == "camera" and item.token_role != "action"
        for view in range(item.num_views)
    }


def _build_und_view_ids(
    sensor_mask_items: Sequence[Sequence[SensorMaskItem]],
    caption_mask_items: Sequence[Sequence[CaptionMaskItem]] | None,
    und_seq_len: int,
    device: torch.device,
    action_pattern: str = "legacy",
) -> torch.Tensor:
    """The UND prefix of ``view_id``: the view each caption describes, ``-1`` when sample-level.

    On a UND token ``view_id`` names the view its caption is *about*, which is what lets
    ``same_view`` pair a caption with the camera it was written for -- see
    :class:`FlexMetadata` and :func:`_multiview_pair_predicate`. ``-1`` is the "reachable from
    every view" value, so the default this returns leaves the gen->und pass exactly as
    unrestricted as it was before per-view captions existed.

    Without ``caption_mask_items``, every caption is sample-level. In a per-view pack,
    legacy attention requires exactly one caption for each camera. Only cross_view and
    own_view can also read a single shared caption (view -1) for an entire sample.
    """
    if caption_mask_items is None:
        return torch.full((und_seq_len,), -1, device=device, dtype=torch.long)  # [und_seq_len]

    if len(caption_mask_items) != len(sensor_mask_items):
        raise ValueError(
            f"caption_mask_items describes {len(caption_mask_items)} samples but sensor_mask_items "
            f"describes {len(sensor_mask_items)}; both label the same packed samples."
        )

    caption_view_ids_flat: list[int] = []
    caption_lengths: list[int] = []
    for sample_idx, (caption_items, sensor_items) in enumerate(zip(caption_mask_items, sensor_mask_items)):
        if not caption_items:
            raise ValueError(f"Sample {sample_idx} carries no caption; every sample the mask spans packs at least one.")
        # Legacy gen-to-text attention requires a matching camera id. Accepting -1
        # there would silently hide every caption key from that sample.
        caption_view_ids = sorted(caption_item.view_id for caption_item in caption_items)
        camera_views = sorted(_camera_views_of_sample(sensor_items))
        shared = action_pattern in ("cross_view", "own_view") and caption_view_ids == [-1]
        if caption_view_ids != camera_views and not shared:
            raise ValueError(
                f"Sample {sample_idx} has {len(caption_view_ids)} captions for views {caption_view_ids} "
                f"but {len(camera_views)} camera views {camera_views}; per-view captions must cover "
                "each camera view exactly once."
            )
        for caption_item in caption_items:
            caption_view_ids_flat.append(caption_item.view_id)
            caption_lengths.append(caption_item.num_tokens)

    # Expanded on the host and moved in one asynchronous copy: a fill per caption on the device
    # costs a kernel launch per caption, several per sample.
    caption_view_id = torch.repeat_interleave(
        torch.tensor(caption_view_ids_flat, dtype=torch.long), torch.tensor(caption_lengths, dtype=torch.long)
    )  # [caption_token_count]
    if device.type != "cpu":
        caption_view_id = caption_view_id.pin_memory().to(device, non_blocking=True)
    caption_token_count = caption_view_id.shape[0]
    if caption_token_count > und_seq_len:
        raise ValueError(
            f"The captions cover {caption_token_count} UND tokens, exceeding the UND stream's {und_seq_len}."
        )
    if caption_token_count < und_seq_len:
        # The UND stream's trailing pad, which carries the same -1 every other field pads with.
        caption_view_id = torch.cat(
            (caption_view_id, torch.full((und_seq_len - caption_token_count,), -1, device=device, dtype=torch.long))
        )  # [und_seq_len]
    return caption_view_id  # [und_seq_len]


def _check_view_grids_agree(sensor_mask_items: Sequence[Sequence[SensorMaskItem]]) -> None:
    """Reject a sample whose items disagree on a view offset they share.

    An offset's views and frames are the coordinate system the mask's comparisons live in,
    so two items sharing an offset but dividing it differently would pair up unrelated
    cameras and leave the wider item's extra views outside the grid the others cover. The
    same goes for ``seconds_per_frame``: a shared offset means the items describe the same
    cameras, and :attr:`FlexMetadata.timestamp` is a function of ``(view_id, frame_id)``
    alone (see its docstring), so two items at that offset ticking at different rates would
    give one ``(view_id, frame_id)`` cell two different timestamps depending on which item's
    token landed there. Under ``action_pattern`` ``cross_view`` / ``own_view`` the action items
    (``token_role="action"``, on their own physical clock) are left out of this check.

    Frame counts may differ: frame ids on one clock give a ``(view_id, frame_id)`` cell one
    capture time whichever item's token lands there, so an item may cover other frames of its
    offset's clock than the camera clip does: an action stream bound to a camera's view may
    start after the clip's first frame, and an action chunk may run past the observation it
    is predicted from. Alignment is explicit: frame ``f`` has id ``frame_offset + f``
    and time ``(frame_offset + f) * seconds_per_frame``, or its supplied capture timestamp.
    This is independent of whether action/video lengths are T-1/T. Adapters must express
    actions on the camera's latent clock before building these items; raw action rows are
    not assumed to be latent frames.

    Items on *disjoint* offsets are compared by no rule, so they are free to differ: that is
    what lets a joint camera + LiDAR sample carry a camera grid on one offset beside a range
    grid of another shape (and its own frame rate) on the next.
    """
    for sample_idx, sample_items in enumerate(sensor_mask_items):
        # Views for every item; the clock for non-control items only: an action control item
        # carries one step per raw frame transition rather than per latent frame, and no
        # control rule reads a control's frame.
        num_views_by_view_offset: dict[int, int] = {}
        seconds_per_frame_by_view_offset: dict[int, float] = {}
        for item_idx, item in enumerate(sample_items):
            expected_num_views = num_views_by_view_offset.setdefault(item.view_offset, item.num_views)
            if item.num_views != expected_num_views:
                raise ValueError(
                    "All items of a sample sharing a view offset must share the same "
                    f"(num_views, frames_per_view) grid: item {item_idx} of sample {sample_idx} at view "
                    f"offset {item.view_offset} has {item.view_grid}, expected "
                    f"({expected_num_views}, frames_per_view)."
                )
            if item.is_control:
                continue
            expected_seconds_per_frame = seconds_per_frame_by_view_offset.setdefault(
                item.view_offset, item.seconds_per_frame
            )
            # isclose rather than ==: seconds_per_frame is typically 1/fps, and two items
            # computing the "same" rate from different but equal fractions (e.g. 1/7.5 vs
            # 4/30.0) can otherwise land a ULP apart and trip this check spuriously.
            if not math.isclose(item.seconds_per_frame, expected_seconds_per_frame):
                raise ValueError(
                    "All items of a sample sharing a view offset must share the same "
                    f"seconds_per_frame: item {item_idx} of sample {sample_idx} at view offset "
                    f"{item.view_offset} has {item.seconds_per_frame}, expected {expected_seconds_per_frame}."
                )


def build_multiview_flex_metadata(
    *,
    gen_seq_len: int,
    full_q_offsets: torch.Tensor,
    und_seq_len: int,
    causal_offsets: torch.Tensor | None,
    attention_scope: AttentionScope,
    decomposed_temporal_window_seconds: TemporalWindow | None,
    sensor_mask_items: Sequence[Sequence[SensorMaskItem]],
    caption_mask_items: Sequence[Sequence[CaptionMaskItem]] | None,
    device: torch.device,
    radar_camera_visibility: torch.Tensor | None = None,  # [R,V+1], final column for non-rig cameras
    includes_first_frame: bool = False,
    sensor_attends_cross_view_action: bool = False,
    action_attends_cross_view_action: bool = False,
    action_attends_cross_view_sensor: bool = False,
    action_pattern: str = "legacy",
) -> FlexMetadata:
    """Build key-stream metadata for camera-major multiview transfer items.

    ``sensor_mask_items`` is one list of :class:`SensorMaskItem` per packed sample, in packed
    order, describing every generation stream the sample carries: its camera clips, its
    LiDAR range clips, and whichever of those are control streams. The nesting is the
    grouping, so nothing here has to check that a flat item list and a per-sample count
    agree -- and :class:`SensorMaskItem` has already checked each item on its own terms.

    What is left to check is the one invariant that spans items: those of a sample
    **sharing a view offset** have to agree on their views and their clock, since that is the
    coordinate system the mask compares views and frames in (their frame counts may differ, see
    :func:`_check_view_grids_agree`). Items
    on disjoint offsets are paired by no rule and are free to differ -- a joint camera +
    LiDAR sample carries a 71-latent camera pair on view 0 beside a 94-sweep range pair on
    view 1. See :func:`_check_view_grids_agree`.

    Args:
        gen_seq_len: block-padded GEN sequence length, i.e. the query count. The returned
            fields are ``[und_seq_len + gen_seq_len]``, covering the fused ``[UND | GEN]`` key
            stream.
        full_q_offsets: cumulative per-sample GEN offsets, ``[len(sensor_mask_items) + 1]``;
            ``full_q_offsets[-1]`` is the real (unpadded) GEN token count, which the items'
            own token counts have to add up to.
        und_seq_len: block-padded UND (causal) stream length, which prefixes the key
            stream. 0 leaves the metadata GEN-only, for a square self-attention mask.
        causal_offsets: cumulative per-sample UND offsets, ``[num_samples + 1]``;
            required when ``und_seq_len`` is non-zero, since the UND rule is "same sample"
            and nothing else. ``causal_offsets[-1]`` is the real UND token count, so
            everything past it is padding.
        attention_scope: which same-kind (sensor) tokens of its sample a token reaches --
            those of every view, of its own view, or of its own view or instant. See
            ``AttentionScope``; :class:`FlexMetadata` carries it on to both forms of the
            predicate. Never widens a control token's reach, which is always its own view.
            ``"decomposed"`` is rejected once more than one view offset is in play and
            ``decomposed_temporal_window_seconds`` is ``None``, because that combination pairs
            across views by frame index and a second sensor does not share the camera's frame
            index -- 7.5 Hz camera latents against 10 Hz sweeps. Passing a window lifts that
            restriction: the temporal half then compares real capture time instead, which is
            defined across sensors.
        decomposed_temporal_window_seconds: with ``attention_scope="decomposed"``, replaces
            "the query's own frame index" with inclusive (start, end) key-time offsets from
            the query's capture time -- see
            :func:`_multiview_pair_predicate`. ``None`` (the default) keeps the frame-index
            form, which is also the only form :class:`SensorMaskItem`'s default
            ``seconds_per_frame=1.0`` produces the same answer for. Ignored outside
            ``"decomposed"``.
        sensor_mask_items: the items each sample owns, in packed order. See
            :class:`SensorMaskItem` for what one describes and which of its fields the mask
            rules read.
        caption_mask_items: the captions each sample's UND stream carries, in packed order,
            each naming the camera view it describes -- see :class:`CaptionMaskItem`. ``None`` (the
            default) labels every UND token ``-1``, i.e. one caption for the whole rig,
            reachable from every view, which is the layout a batch without
            ``separate_view_text_tokenization`` packs and leaves the gen->und pass exactly as
            unrestricted as it was. Supplying it requires a UND stream (``und_seq_len`` non-zero),
            and each sample's captions must cover its camera views exactly once; see
            :func:`_build_und_view_ids`.
        device: device for the returned tensors.
        includes_first_frame: with a decomposed temporal window, also admit each sample's sensor
            keys at frame zero for its sensor queries.
        sensor_attends_cross_view_action: let sensor queries also reach the rows of the other
            views' :attr:`SensorMaskItem.cross_view_action` items under the decomposed temporal
            half's time rule -- ``MultiviewAttentionMaskConfig.sensor_attends_cross_view_action``.
        action_attends_cross_view_action: let those rows query the other views' marked rows under
            the same rule -- ``MultiviewAttentionMaskConfig.action_attends_cross_view_action``.
            Either flag requires ``attention_scope="decomposed"``.
        action_pattern: ``"legacy"`` keeps the three cross-view booleans. ``"cross_view"``
            enables sensor/action visibility across mounts; ``"own_view"`` confines
            actions to their own mount. Both semantic patterns use physical action
            timestamps and require a decomposed temporal window.

    Returns:
        :class:`FlexMetadata` whose per-token fields are each ``[und_seq_len + gen_seq_len]``: the
        UND tokens (sample ids only, ``-1`` / ``False`` in every multiview field), then the
        real GEN tokens in packed order, each stream followed by ``-1`` / ``-1.0`` sentinels
        (``False`` for ``is_noisy`` and ``is_control``) across its trailing pad.

    Raises:
        ValueError: if the items of one sample sharing a view offset disagree on
            ``num_views`` or on ``seconds_per_frame``, if the items'
            token counts do not add up to ``full_q_offsets[-1]`` or exceed ``gen_seq_len``, if
            ``und_seq_len`` is non-zero without ``causal_offsets``, or if ``attention_scope`` is
            ``"decomposed"`` with more than one view offset present and
            ``decomposed_temporal_window_seconds`` is ``None``.
    """
    if und_seq_len and causal_offsets is None:
        raise ValueError(
            f"A fused key stream with {und_seq_len} UND tokens needs causal_offsets to label them by "
            "sample; without it every UND key would look like padding to the mask."
        )
    # The two streams label their tokens with sample ids drawn from their own offsets, and the
    # predicate compares those ids across the streams (``same_sample``). That only means anything
    # if both number their samples the same way, which holds because the packer emits exactly one
    # causal and one full split per sample (``pack_text_tokens`` / ``finish_sample``). Nothing here
    # can see that, so check it: a pack that broke the pairing -- an AR no-text pack reaching this
    # path, say -- would pair GEN and UND tokens of unrelated samples with no other symptom.
    if causal_offsets is not None and causal_offsets.shape[0] != full_q_offsets.shape[0]:
        raise ValueError(
            f"The UND and GEN streams disagree on their sample count: causal_offsets describes "
            f"{causal_offsets.shape[0] - 1} samples and full_q_offsets {full_q_offsets.shape[0] - 1}. "
            "The multiview mask labels both streams from their own offsets and compares those "
            "labels, so the two have to number the same samples."
        )
    # Action roles use physical timestamps, not the camera's VAE frame clock.
    _check_view_grids_agree(
        [[item for item in sample if item.token_role != "action"] for sample in sensor_mask_items]
        if action_pattern != "legacy"
        else sensor_mask_items
    )
    items = [item for sample_items in sensor_mask_items for item in sample_items]

    # decomposed is spatial + temporal attention decomposed into two terms: a noisy token
    # reaches its own view at every frame, and every view at its own frame index (or, with a
    # temporal window configured, at its own real capture time). A second sensor on its own
    # view offset does
    # not share the camera's frame index -- 7.5 Hz camera latents vs 10 Hz sweeps -- so the
    # frame-index form of the temporal half would pair unrelated moments; the timestamp form
    # does not have that problem, since it compares real time rather than an index each sensor
    # numbers its own way, which is exactly what a window opts into.
    #
    # The test is how many view ranges are in play, not whether any of them is non-zero: a
    # single range renumbered off zero shifts every view id by a constant, which same_view
    # (an equality) and same_frame (blind to the view) both ignore. Rejecting that would
    # forbid a layout the scope handles correctly.
    view_ranges = {item.view_offset for item in items}
    if attention_scope == "decomposed" and len(view_ranges) > 1 and decomposed_temporal_window_seconds is None:
        raise ValueError(
            "attention_scope='decomposed' is not allowed on a joint camera + "
            "LiDAR pack without decomposed_temporal_window_seconds: camera frames and LiDAR "
            "sweeps do not correspond by index. Use 'all_views', 'same_view', or set "
            "decomposed_temporal_window_seconds to compare by real capture time instead."
        )

    # A camera reads the one caption written for its view where the batch packs one per view,
    # and the sample's single caption where that is all there is -- the same caption either way,
    # described differently. Resolved here because the layout is a property of the batch, which
    # this sees and the items do not; see FlexMetadata.caption_scope.
    per_view_captions = caption_mask_items is not None

    # Each item's sample anchor clock: the period of the sample's first item, which is what the
    # maskless folds quantise every instant by, so the two backends bucket a token alike.
    anchor_seconds_per_frame = [
        sample_items[0].seconds_per_frame for sample_items in sensor_mask_items for _ in sample_items
    ]
    # Purely constructive: every field below is per item, and every invariant an item could
    # violate has been checked already, so this needs no per-sample scope of its own.
    #
    # Every field is constant across the spatial tokens of one latent cell -- one (view, frame)
    # of one item, cells in each item's view-outer order -- so the fields are built per cell on
    # the host, moved to the device together and expanded there by each cell's spatial token
    # count. Built per item on the device instead, a pack of hundreds of short items costs a
    # dozen kernel launches and several blocking host copies per item.
    item_views = torch.tensor([item.view_grid[0] for item in items], dtype=torch.long)  # [I]
    item_frames = torch.tensor([item.view_grid[1] for item in items], dtype=torch.long)  # [I]
    item_cells = item_views * item_frames  # [I]
    cell_item = torch.repeat_interleave(torch.arange(len(items)), item_cells)  # [C]
    cell_in_item = torch.arange(cell_item.shape[0]) - (item_cells.cumsum(0) - item_cells)[cell_item]  # [C]
    # Frame index cycles within each view; view index is constant across a view's
    # whole frame run.
    cell_view = cell_in_item // item_frames[cell_item]  # [C]
    cell_frame = cell_in_item % item_frames[cell_item]  # [C]
    cell_frame_id = cell_frame + torch.tensor([item.frame_offset for item in items], dtype=torch.long)[cell_item]  # [C]
    cell_view_id = cell_view + torch.tensor([item.view_offset for item in items], dtype=torch.long)[cell_item]  # [C]
    # Real capture time of a frame index, at this item's own rate -- see
    # SensorMaskItem.seconds_per_frame and FlexMetadata.timestamp -- or the item's measured
    # frame times where it carries them.
    item_seconds_per_frame = torch.tensor([item.seconds_per_frame for item in items], dtype=torch.float32)  # [I]
    cell_timestamp = cell_frame_id.to(torch.float32) * item_seconds_per_frame[cell_item]  # [C], float
    measured_items = [index for index, item in enumerate(items) if item.frame_timestamps is not None]
    if measured_items:
        measured = torch.cat(
            [items[index].frame_timestamps.to("cpu") for index in measured_items]  # type: ignore[union-attr]
        ).to(torch.float32)  # [sum of their frames_per_view], float
        measured_frames = item_frames[measured_items]  # [M]
        item_measured_start = torch.full((len(items),), -1, dtype=torch.long)  # [I]
        item_measured_start[measured_items] = measured_frames.cumsum(0) - measured_frames
        cell_measured_start = item_measured_start[cell_item]  # [C]
        cell_is_measured = cell_measured_start >= 0  # [C], bool
        cell_timestamp[cell_is_measured] = measured[
            cell_measured_start[cell_is_measured] + cell_frame[cell_is_measured]
        ]
    # The frame midpoint on the sample's anchor clock, in the maskless folds' exact
    # float64 arithmetic (multiview_maskless_attention.build_multiview_maskless_plan), so
    # the no-window cross-view action rules bucket a row with the latent frame it falls in.
    item_rate_ratio = torch.tensor(
        [
            item.seconds_per_frame / anchor_period
            for item, anchor_period in zip(items, anchor_seconds_per_frame, strict=True)
        ],
        dtype=torch.float64,
    )  # [I]
    cell_instant = torch.floor((cell_frame_id.to(torch.float64) + 0.5) * item_rate_ratio[cell_item] + 1e-6).to(
        torch.long
    )  # [C]
    item_caption_scope = torch.tensor(
        [resolve_caption_scope(item.caption_access, per_view_captions=per_view_captions) for item in items],
        dtype=torch.long,
    )  # [I]
    semantic_action = [action_pattern != "legacy" and item.token_role == "action" for item in items]
    item_flags = torch.tensor(
        [
            (item.is_control or semantic, item.cross_view_action or semantic)
            for item, semantic in zip(items, semantic_action, strict=True)
        ],
        dtype=torch.bool,
    )  # [I,2]
    cell_spatial_tokens = torch.tensor([item.spatial_tokens for item in items], dtype=torch.long)[cell_item]  # [C]
    real_token_count = int(cell_spatial_tokens.sum())

    def _to_device(host: torch.Tensor) -> torch.Tensor:
        # Pinned so that the copy is asynchronous: nothing here waits on the device.
        return host if device.type == "cpu" else host.pin_memory().to(device, non_blocking=True)

    cell_ints = _to_device(
        torch.stack(
            (cell_frame_id, cell_view_id, cell_instant, item_caption_scope[cell_item], torch.arange(cell_item.shape[0]))
        )
    )  # [5,C]
    cell_flags = _to_device(item_flags[cell_item].T.contiguous())  # [2,C], bool
    cell_floats = _to_device(cell_timestamp)  # [C], float
    # Each token's cell. Built on the device with its output size given, so expanding the
    # cells to tokens needs no sync either.
    token_cell = torch.repeat_interleave(
        cell_ints[4], _to_device(cell_spatial_tokens), output_size=real_token_count
    )  # [real_token_count]
    frame_id = cell_ints[0][token_cell]  # [real_token_count]
    view_id = cell_ints[1][token_cell]  # [real_token_count]
    cross_view_instant = cell_ints[2][token_cell]  # [real_token_count]
    caption_scope = cell_ints[3][token_cell]  # [real_token_count]
    is_control = cell_flags[0][token_cell]  # [real_token_count], bool
    cross_view_action = cell_flags[1][token_cell]  # [real_token_count], bool
    timestamp = cell_floats[token_cell]  # [real_token_count], float
    # Per-frame flag -> per-token flag, every token of a frame sharing the frame's state. The
    # masks are joined where they already live: a pack moved to the device keeps them there, and
    # reading them back per item would sync once per item.
    condition_masks = [item.condition_mask.reshape(item.latent_t) for item in items]  # each [latent_t]
    if all(mask.device.type == device.type for mask in condition_masks):
        cell_conditioning = torch.cat(condition_masks).to(device=device, dtype=torch.bool)  # [C], bool
    else:
        cell_conditioning = _to_device(torch.cat([mask.to("cpu") for mask in condition_masks]).to(torch.bool))
    is_noisy = ~cell_conditioning[token_cell]  # [real_token_count], bool
    # These counts come from token_shapes while the offsets come from the packer's full splits.
    # If they disagree, _build_stream_sample_ids draws the padding boundary somewhere else than
    # this metadata does, so real tokens read as padding or padding reads as a real conditioning
    # token. Reading one offset costs one device sync per forward, which is affordable because
    # this runs outside the compiled decoder layers.
    #
    # Indexed by sample count rather than from the end, so it reads the last *real* offset whether
    # or not the caller's offsets carry a trailing pad segment. Both forms arrive here: the packer
    # folds the segment into the tower offsets, while the unit cases below build pad-free ones.
    packed_token_count = int(full_q_offsets[len(sensor_mask_items)])
    if real_token_count != packed_token_count:
        raise ValueError(
            f"Multiview metadata covers {real_token_count} GEN tokens but the pack holds "
            f"{packed_token_count}; the items and the packed full-attention splits disagree."
        )
    if real_token_count > gen_seq_len:
        raise ValueError(
            f"Multiview metadata has {real_token_count} tokens, exceeding GEN sequence length {gen_seq_len}."
        )

    pad = gen_seq_len - real_token_count
    if pad:
        sentinel = torch.full((pad,), -1, device=device, dtype=torch.long)  # [pad]
        timestamp_sentinel = torch.full((pad,), -1.0, device=device, dtype=torch.float32)  # [pad]
        frame_id = torch.cat((frame_id, sentinel))  # [gen_seq_len]
        view_id = torch.cat((view_id, sentinel))  # [gen_seq_len]
        timestamp = torch.cat((timestamp, timestamp_sentinel))  # [gen_seq_len]
        is_noisy = torch.cat((is_noisy, torch.zeros(pad, device=device, dtype=torch.bool)))  # [gen_seq_len], bool
        is_control = torch.cat((is_control, torch.zeros(pad, device=device, dtype=torch.bool)))  # [gen_seq_len], bool
        # ALL rather than the -1 / False every other field pads with: this one is read on the
        # query side, where a narrower scope *removes* pairs, so the permissive value is the one
        # that leaves padding reaching the padding it already reached.
        caption_scope = torch.cat(
            (caption_scope, torch.full((pad,), CAPTION_SCOPE_ALL, device=device, dtype=torch.long))
        )  # [gen_seq_len]
        cross_view_action = torch.cat(
            (cross_view_action, torch.zeros(pad, device=device, dtype=torch.bool))
        )  # [gen_seq_len], bool
        cross_view_instant = torch.cat((cross_view_instant, sentinel))  # [gen_seq_len]

    sample_id = _build_stream_sample_ids(full_q_offsets, gen_seq_len, device)  # [gen_seq_len]

    if und_seq_len:
        assert causal_offsets is not None  # guarded above; narrows the type for the checker.
        # UND keys join the front of the stream carrying their sample and, on ``view_id``, the
        # view their caption describes. Every other multiview field is what the GEN rules match
        # on, and holding those at -1 / False is what keeps them from firing on this quadrant.
        und_sentinel = torch.full((und_seq_len,), -1, device=device, dtype=torch.long)  # [und_seq_len]
        und_timestamp_sentinel = torch.full((und_seq_len,), -1.0, device=device, dtype=torch.float32)  # [und_seq_len]
        sample_id = torch.cat((_build_stream_sample_ids(causal_offsets, und_seq_len, device), sample_id))
        frame_id = torch.cat((und_sentinel, frame_id))  # [und_seq_len+gen_seq_len]
        view_id = torch.cat(
            (_build_und_view_ids(sensor_mask_items, caption_mask_items, und_seq_len, device, action_pattern), view_id)
        )  # [und_seq_len+gen_seq_len]
        timestamp = torch.cat((und_timestamp_sentinel, timestamp))  # [und_seq_len+gen_seq_len]
        is_noisy = torch.cat((torch.zeros(und_seq_len, device=device, dtype=torch.bool), is_noisy))  # bool
        is_control = torch.cat((torch.zeros(und_seq_len, device=device, dtype=torch.bool), is_control))  # bool
        caption_scope = torch.cat(
            (torch.full((und_seq_len,), CAPTION_SCOPE_ALL, device=device, dtype=torch.long), caption_scope)
        )
        cross_view_action = torch.cat(
            (torch.zeros(und_seq_len, device=device, dtype=torch.bool), cross_view_action)
        )  # [und_seq_len+gen_seq_len], bool
        cross_view_instant = torch.cat((und_sentinel, cross_view_instant))  # [und_seq_len+gen_seq_len]
    elif caption_mask_items is not None:
        raise ValueError(
            "caption_mask_items describes the UND stream's captions, but this metadata is "
            "GEN-only (und_seq_len=0), so there is no UND stream to label."
        )

    radar_id = camera_id = None
    if radar_camera_visibility is not None:
        # The extra row and column leave non-radar/camera pairs alone in either lookup direction.
        no_radar, no_camera = radar_camera_visibility.shape
        non_rig = no_camera - 1
        radar_camera_visibility = F.pad(radar_camera_visibility.to(device), (0, 1, 0, 1), value=True)  # [R+1,V+2]
        item_radar = torch.tensor(
            [
                item.radar_sensor_slot if item.is_radar and 0 <= item.radar_sensor_slot < no_radar else no_radar
                for item in items
            ],
            dtype=torch.int32,
        )  # [I]
        # The input reserves -1 for non-rig RGB. Use -2 for items without a camera so only
        # genuine camera tokens can restrict radar attention. Remap the whole pack in one pass.
        absent = torch.tensor([-2], dtype=torch.long, device=device)  # [1]
        ids = torch.cat(
            [
                item.camera_ids.to(device=device, non_blocking=True)
                if item.camera_ids is not None
                else absent.expand(item.num_views)
                for item in items
            ]
        )  # [sum of num_views]
        view_camera = torch.where(ids == -2, no_camera, torch.where((ids >= 0) & (ids < non_rig), ids, non_rig)).int()
        view_index = (item_views.cumsum(0) - item_views)[cell_item] + cell_view  # [C]
        camera_id = F.pad(view_camera[_to_device(view_index)][token_cell], (und_seq_len, pad), value=no_camera)  # [S]
        radar_id = F.pad(_to_device(item_radar[cell_item])[token_cell], (und_seq_len, pad), value=no_radar)  # [S]

    return FlexMetadata(
        seq_len=und_seq_len + gen_seq_len,
        sample_id=sample_id,  # [und_seq_len+gen_seq_len]
        frame_id=frame_id,  # [und_seq_len+gen_seq_len]
        view_id=view_id,  # [und_seq_len+gen_seq_len]
        is_noisy=is_noisy,  # [und_seq_len+gen_seq_len], bool
        is_control=is_control,  # [und_seq_len+gen_seq_len], bool
        timestamp=timestamp,  # [und_seq_len+gen_seq_len], float
        num_und=und_seq_len,
        attention_scope=attention_scope,
        decomposed_temporal_window_seconds=decomposed_temporal_window_seconds,
        caption_scope=caption_scope,  # [und_seq_len+gen_seq_len]
        includes_first_frame=includes_first_frame,
        cross_view_action=cross_view_action,  # [und_seq_len+gen_seq_len], bool
        cross_view_instant=cross_view_instant,  # [und_seq_len+gen_seq_len]
        sensor_attends_cross_view_action=sensor_attends_cross_view_action,
        action_attends_cross_view_action=action_attends_cross_view_action,
        action_attends_cross_view_sensor=action_attends_cross_view_sensor,
        radar_id=radar_id,
        camera_id=camera_id,
        radar_camera_visibility=radar_camera_visibility,
        action_pattern=action_pattern,
    )


def _metadata_groups(metadata: FlexMetadata, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the key stream into runs of tokens that agree on every metadata field.

    The predicate reads nothing but those fields, so two tokens carrying the same
    tuple are interchangeable on either side of it. Evaluating it once per run
    therefore reproduces every token pair exactly. Runs rather than unique tuples
    keep this to a single comparison pass; a tuple that reappears in a later run just
    gets a second id, which changes no result.

    The UND flag is one of the fields, so no run spans the UND/GEN boundary. Two
    tokens either side of it can otherwise carry identical tuples -- the trailing pad
    of the UND stream and the trailing pad of the GEN stream both read as all ``-1`` --
    and the predicate does distinguish them.

    Returns ``(group_id [seq_len], representatives [num_groups])``, where
    ``representatives`` holds the first token index of each run.
    """
    # caption_scope joins the tuple because the predicate reads it: without it a run could
    # hold both a camera and a LiDAR token, and evaluating the predicate on a single
    # representative would answer for both. Captions describing different views are already
    # split apart by view_id, which carries the caption's view on a UND token. The cross-view
    # action fields join for the same reason: the predicate reads both, and an instant need not
    # follow from (view_id, frame_id) once an item ticks at a rate other than its anchor's.
    fields_ = _key_stream_fields(metadata)
    assert fields_.cross_view_action is not None and fields_.cross_view_instant is not None
    # Selected views may be reordered between items, so include physical identity when present.
    sensor_ids = (
        (metadata.radar_id, metadata.camera_id)
        if metadata.radar_id is not None and metadata.camera_id is not None
        else ()
    )
    return metadata_run_groups(
        (
            fields_.sample_id,
            fields_.frame_id,
            fields_.view_id,
            fields_.is_noisy,
            fields_.is_control,
            fields_.is_und,
            fields_.caption_scope,
            fields_.cross_view_action,
            fields_.cross_view_instant,
            *sensor_ids,
        ),
        device=device,
    )


def build_block_mask(
    metadata: FlexMetadata,
    device: torch.device,
    block_size: tuple[int, int],
) -> BlockMask:
    """Build the GEN-tower :class:`BlockMask` from precomputed flex metadata.

    Uses the multiview supertoken ``mask_mod``; the multiview fields
    (``frame_id`` / ``view_id`` / ``is_noisy`` / ``is_control``) must be populated on
    ``metadata``.

    ``create_block_mask`` is deliberately not used here. It evaluates the predicate
    into a dense ``[Q_LEN, KV_LEN]`` bool tensor before reducing it to blocks, and
    Inductor does not fuse that intermediate away for this ``mask_mod``, so the build
    costs one byte per token pair: 24 GiB at 162k tokens and 98 GiB at 324k, which is
    where 11 cameras at 720p land.

    Instead the predicate is collapsed onto the ``G`` runs of equal metadata
    (:func:`_metadata_groups`), which for a multiview pack is one run per
    ``(item, frame, view)`` cell -- a few hundred, against hundreds of thousands of
    tokens. ``allowed [G, G]`` is the predicate at that granularity, ``presence
    [num_blocks, G]`` marks which runs each block of tokens touches, and the two
    matmuls below count, for every block pair, the allowed and the blocked run pairs
    it spans. A block pair is fully unmasked when it spans no blocked pair and
    partially masked when it spans at least one of each. Both matmuls accumulate
    non-negative terms and are only ever compared against zero, so the counts do not
    have to be exactly representable for the comparisons to be exact.

    That makes the build ``O(num_q_blocks * num_kv_blocks * G)`` in time and
    ``O(num_q_blocks * num_kv_blocks)`` in memory, versus ``O(seq_len**2)`` for both
    before.

    Call this from outside the decoder layers and hand the returned mask to the
    attention path: the group count is data-dependent, so materializing it syncs with
    the host, which Dynamo cannot trace inside a compiled, activation-checkpointed
    layer. Building it once per forward also avoids rebuilding the identical mask in
    every layer.

    Args:
        metadata: per-key-token fields driving the multiview ``mask_mod``, spanning the
            ``[UND | GEN]`` key stream. Its GEN tail is the query side, so the mask is
            ``metadata.q_len`` by ``metadata.seq_len``.
        device: device for the mask tensors.
        block_size: ``(Q, KV)`` granularity of the mask, which the backend dictates:
            :func:`torch_backend.triton_backend_block_size` for Triton, or
            :func:`torch_backend.flash_backend_block_size` for FlashAttention-4, which iterates a
            coarser Q tile on Blackwell. A coarser mask is always valid, just less
            sparse: the kernel visits whole blocks, and ``mask_mod`` still masks
            individual pairs inside a partial one.

    Raises:
        ValueError: if either stream's length is not a multiple of the block that tiles it.
    """
    q_block_size, kv_block_size = block_size
    # One check per stream, each against the block that tiles it: the GEN stream supplies the
    # mask's rows and answers to the Q block, the UND prefix is keys only and answers to the KV
    # block. Both blocks are multiples of the Triton one, so these subsume the granularity the
    # metadata itself is built at, and the fused key length follows from the two of them.
    _check_block_aligned(metadata.q_len, "GEN", q_block_size)
    _check_block_aligned(metadata.num_und, "UND", kv_block_size)
    key_fields = _key_stream_fields(metadata)
    pair_allowed = _metadata_pair_predicate(metadata, key_fields, key_fields)
    mask_mod = _multiview_mask_mod(metadata)
    group_id, representatives = _metadata_groups(metadata, device)
    # Queries are the GEN tail of the key stream, so their presence comes from that slice.
    query_group_id = group_id if metadata.num_und == 0 else group_id[metadata.num_und :]
    return build_block_mask_from_metadata_runs(
        q_group_id=query_group_id,
        kv_group_id=group_id,
        q_representatives=representatives,
        kv_representatives=representatives,
        pair_allowed=pair_allowed,
        mask_mod=mask_mod,
        q_len=metadata.q_len,
        kv_len=metadata.seq_len,
        device=device,
        block_size=block_size,
    )


def build_multiview_block_mask(
    *,
    gen_seq_len: int,
    full_q_offsets: torch.Tensor,
    und_seq_len: int,
    causal_offsets: torch.Tensor | None,
    attention_scope: AttentionScope,
    decomposed_temporal_window_seconds: TemporalWindow | None,
    sensor_mask_items: Sequence[Sequence[SensorMaskItem]],
    caption_mask_items: Sequence[Sequence[CaptionMaskItem]] | None,
    block_size: tuple[int, int],
    device: torch.device,
    radar_camera_visibility: torch.Tensor | None = None,  # [R,V+1], final column for non-rig cameras
    includes_first_frame: bool = False,
    sensor_attends_cross_view_action: bool = False,
    action_attends_cross_view_action: bool = False,
    action_attends_cross_view_sensor: bool = False,
    action_pattern: str = "legacy",
) -> BlockMask:
    """Build the GEN-tower :class:`BlockMask` for camera-major multiview items.

    The entry point for the packed-batch path: it runs
    :func:`build_multiview_flex_metadata` and :func:`build_block_mask` back to back so
    the caller only handles the mask. See :class:`SensorMaskItem` for what one item describes,
    and those two functions for the token layout the metadata encodes, for why the mask has
    to be built outside the decoder layers, for what ``block_size`` selects, for what
    ``und_seq_len`` / ``causal_offsets`` add, for what ``attention_scope`` lets same-kind
    (sensor) tokens reach, for what ``decomposed_temporal_window_seconds`` changes about the
    ``"decomposed"`` scope's temporal half, and for what ``caption_mask_items`` narrows the
    gen->und pass to.

    The two stages stay separately callable because the metadata layout is checked on
    CPU in the unit tests, independently of the block-mask construction.
    """
    metadata = build_multiview_flex_metadata(
        gen_seq_len=gen_seq_len,
        full_q_offsets=full_q_offsets,
        und_seq_len=und_seq_len,
        causal_offsets=causal_offsets,
        attention_scope=attention_scope,
        decomposed_temporal_window_seconds=decomposed_temporal_window_seconds,
        sensor_mask_items=sensor_mask_items,
        caption_mask_items=caption_mask_items,
        radar_camera_visibility=radar_camera_visibility,
        device=device,
        includes_first_frame=includes_first_frame,
        sensor_attends_cross_view_action=sensor_attends_cross_view_action,
        action_attends_cross_view_action=action_attends_cross_view_action,
        action_attends_cross_view_sensor=action_attends_cross_view_sensor,
        action_pattern=action_pattern,
    )
    return build_block_mask(metadata, device, block_size)


def build_flex_cudnn_mask(
    metadata: FlexMetadata,
    query_chunk_size: int | None = None,
) -> torch.Tensor:  # returns [1,F,Q], int32
    """Build odd-count interval endpoints without a dense token-pair mask.

    For each query, cuDNN interprets the endpoints as ``[0, F0)`` followed by
    ``[F1, F2)``, ``[F3, F4)``, etc. Adjacent visible metadata runs are coalesced;
    rows with fewer intervals are padded with empty ``[K, K)`` intervals.

    Predicate evaluation uses metadata runs rather than ``[Q, K]`` tokens, and pairs each
    query run only with the key runs of its own sample: every rule of
    :func:`_multiview_pair_predicate` requires ``same_sample``, so every other key run is
    masked without being evaluated. A sample's key runs are its UND runs and its GEN runs,
    one contiguous range in each stream, because the packer numbers samples in packed order
    on both (padding included, as the last pseudo-sample). A pack of hundreds of short
    samples therefore costs the sum of its per-sample ``[runs, runs]`` blocks rather than
    the ``[GQ, GK]`` product of the whole pack.

    Query runs are evaluated ``query_chunk_size`` at a time, each row padded to the widest
    sample's key runs, so the predicate intermediates are ``[chunk, W]`` for that width ``W``.
    The default chunk bounds each intermediate to ``_FLEX_CUDNN_MASK_CHUNK_ELEMENTS``
    elements, which is one pass for packs of many short samples; a pack of a few long samples
    can reach thousands of key runs per sample and is then split. Every chunk size gives the
    same endpoints. Only the final contiguous int32 endpoint tensor expands to token
    granularity, occupying ``4 * F * Q`` bytes. Build this outside compiled decoder
    layers: run counts and the maximum endpoint count depend on the batch.

    Raises:
        ValueError: if either stream is empty, the key stream exceeds int32, a stream
            does not number its samples in packed order, or ``query_chunk_size`` is not
            positive.
    """
    if query_chunk_size is not None and query_chunk_size < 1:
        raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}.")
    if metadata.q_len == 0 or metadata.seq_len == 0:
        raise ValueError("cuDNN flex attention needs nonempty query and key streams.")
    if metadata.seq_len > torch.iinfo(torch.int32).max:
        raise ValueError("cuDNN interval endpoints require key lengths representable as int32.")
    device = metadata.sample_id.device
    group_id, representatives = _metadata_groups(metadata, device)  # [K],[GK]
    query_representatives = representatives[representatives >= metadata.num_und] - metadata.num_und  # [GQ]
    query_groups = group_id[metadata.num_und :] - group_id[metadata.num_und]  # [Q]
    mask_mod = _multiview_mask_mod(metadata)
    zero = torch.zeros((), dtype=torch.int64, device=device)  # []
    num_query_runs = query_representatives.numel()
    # Runs never span the UND/GEN boundary, so the UND runs come first and the GEN runs,
    # which are exactly the query runs in the same order, follow them.
    num_und_runs = representatives.numel() - num_query_runs

    # Each query run's own sample: its UND key runs [und_start, und_end) and GEN key runs
    # [gen_start, gen_end), as global run indices. Sorted sample ids per stream are what
    # make each of those one contiguous range.
    run_sample = metadata.sample_id[representatives]  # [GK]
    und_run_sample = run_sample[:num_und_runs]  # [GU]
    query_run_sample = run_sample[num_und_runs:]  # [GQ]
    und_start = torch.searchsorted(und_run_sample, query_run_sample)  # [GQ]
    und_end = torch.searchsorted(und_run_sample, query_run_sample, right=True)  # [GQ]
    gen_start = num_und_runs + torch.searchsorted(query_run_sample, query_run_sample)  # [GQ]
    gen_end = num_und_runs + torch.searchsorted(query_run_sample, query_run_sample, right=True)  # [GQ]
    und_width = und_end - und_start  # [GQ]
    width = und_width + (gen_end - gen_start)  # [GQ], >= 1: a query run is one of its sample's GEN runs
    unsorted = (und_run_sample[1:] < und_run_sample[:-1]).any() | (query_run_sample[1:] < query_run_sample[:-1]).any()
    # One host read for both: the padded row width, and the order check guarding the ranges.
    max_width, any_unsorted = torch.stack((width.max(), unsorted.to(width.dtype))).tolist()
    if any_unsorted:
        raise ValueError("build_flex_cudnn_mask needs sample ids in packed order within the UND and GEN streams.")
    if query_chunk_size is None:
        # One pass unless [query runs, W] would exceed the cap; a pack of a few long samples
        # can reach thousands of key runs per sample.
        query_chunk_size = max(1, _FLEX_CUDNN_MASK_CHUNK_ELEMENTS // max_width)
    local = torch.arange(max_width, device=device)[None, :]  # [1,W]

    chunk_counts: list[torch.Tensor] = []
    chunk_rows: list[torch.Tensor] = []
    chunk_boundary_indices: list[torch.Tensor] = []
    for start in range(0, num_query_runs, query_chunk_size):
        stop = min(start + query_chunk_size, num_query_runs)
        chunk_und_width = und_width[start:stop, None]  # [C,1]
        # Each row's own key runs in ascending global order -- its UND range, then its GEN
        # range -- padded past the row's width, where `valid` is False.
        valid = local < width[start:stop, None]  # [C,W], bool
        key_runs = torch.where(
            local < chunk_und_width,
            und_start[start:stop, None] + local,
            gen_start[start:stop, None] + (local - chunk_und_width),
        )  # [C,W]
        key_runs = torch.where(valid, key_runs, 0)  # [C,W]
        allowed = valid & mask_mod(
            zero, zero, query_representatives[start:stop, None], representatives[key_runs]
        )  # [C,W], bool

        # Begin in the visible state at coordinate zero and finish in the masked state
        # at K. Thus every row has an odd number of transitions, including [0] for a
        # completely masked row and [K] for a completely visible row.
        # Every key run outside the row's sample is masked, so the row's visibility only
        # changes at its own runs: entering run key_runs[i] (from the previous global run)
        # and leaving it (into key_runs[i] + 1). The previous global run is the previous
        # local one when the two are adjacent and a masked foreign run otherwise; before run
        # 0 is the initial visible state. A row whose sample does not own run 0 leaves that
        # visible state at coordinate 0 itself.
        adjacent = valid[:, 1:] & (key_runs[:, 1:] == key_runs[:, :-1] + 1)  # [C,W-1], bool
        no_adjacent = torch.zeros_like(allowed[:, :1])  # [C,1], bool
        previous_allowed = torch.cat((no_adjacent, allowed[:, :-1] & adjacent), dim=1)  # [C,W], bool
        previous_allowed = torch.where(key_runs == 0, True, previous_allowed)  # [C,W], bool
        enters = valid & (allowed != previous_allowed)  # [C,W], bool
        leaves = allowed & ~torch.cat((adjacent, no_adjacent), dim=1)  # [C,W], bool
        leaves_origin = key_runs[:, :1] != 0  # [C,1], bool
        # Interleaved per run, the flips stay in ascending global position: an entry at a
        # run and a departure after it, never both at one position (a departure only falls
        # where the next run is foreign).
        transitions = torch.cat((leaves_origin, torch.stack((enters, leaves), dim=2).flatten(1)), dim=1)  # [C,1+2W]
        positions = torch.cat(
            (torch.zeros_like(key_runs[:, :1]), torch.stack((key_runs, key_runs + 1), dim=2).flatten(1)), dim=1
        )  # [C,1+2W], global run boundary index in [0, GK]
        chunk_counts.append(transitions.sum(dim=1))  # [C]
        rows, flip_columns = transitions.nonzero(as_tuple=True)  # each [E_c], row-major
        chunk_rows.append(rows + start)  # [E_c]
        chunk_boundary_indices.append(positions[rows, flip_columns])  # [E_c]
    counts = torch.cat(chunk_counts)  # [GQ]
    rows = torch.cat(chunk_rows)  # [E], ascending: chunks follow each other
    boundary_indices = torch.cat(chunk_boundary_indices)  # [E]
    num_functions = int(counts.max().item())
    row_offsets = counts.cumsum(dim=0) - counts  # [GQ]
    columns = torch.arange(rows.numel(), device=device) - row_offsets[rows]  # [E]
    boundaries = torch.cat((representatives, representatives.new_tensor([metadata.seq_len])))  # [GK+1]
    run_endpoints = torch.full(
        (query_representatives.numel(), num_functions), metadata.seq_len, dtype=torch.int32, device=device
    )  # [GQ,F]
    run_endpoints[rows, columns] = boundaries[boundary_indices].to(torch.int32)  # [E]
    endpoints = run_endpoints.transpose(0, 1).index_select(1, query_groups)  # [F,Q]
    return endpoints.unsqueeze(0).contiguous()  # [1,F,Q]
