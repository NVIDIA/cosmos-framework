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

"""The multiview attention pathway: its shared UND half, and the GEN half it delegates.

A multiview run's UND self-attention is the same computation whichever GEN attention it pairs
with, per-view caption boundaries included, so it lives here once and both GEN halves are handed
its result. What differs is the GEN pass alone: :mod:`~...model.attention.flex.torch_backend`'s masked
call over the fused ``[UND | GEN]`` stream, or :mod:`~...models.mot.multiview_maskless_attention`'s
maskless folds. Keeping the shared half here is what lets those two modules each implement only
the part that is actually theirs.

The dependency runs one way -- this imports both of them and neither imports this -- which is
also why the GEN halves take and return plain tensors rather than a ``SplitInfo``: that type
lives in ``attention``, which imports this.

This module also owns which of the two a run takes, in ``resolve_multiview_backend``, and the
properties a pack has to have before either is chosen: that its captions state a single layout
(``reject_mixed_caption_layouts``) and that no sample of it is cut off from the captions
entirely (``reject_samples_reading_no_caption``). Both are properties of the pack rather than of
the attention either backend runs, and both would otherwise be answered twice, differently.
The same holds for what a pack's streams and per-item metadata must satisfy before its items
can be described at all (``validate_multiview_pack``), and for whether it holds a single camera
(``is_single_camera_pack``), which decides when a view-scoped mask is needed in the first place.

Its own module because the choice spans them: ``"maskless"`` is
:mod:`~...models.mot.multiview_maskless_attention`'s maskless folds and the ``flex_*`` backends are
:mod:`~...model.attention.flex.torch_backend`'s masked call, so the decision belongs to neither. Keeping
it in ``flex_attention`` made that module the arbiter of a backend it does not implement.

The dependency runs one way -- this imports ``multiview_mask`` for metadata and ``torch_backend``
for backend selection and execution, and neither imports this back. Only their public surfaces
are used, so the modules stay separable.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
from torch.nn.attention.flex_attention import BlockMask

from cosmos_framework.configs.base.defaults.multiview_attention import (
    BACKEND_PREFERENCES,
    CROSS_VIEW_ACTION_RULES,
    MultiviewAttentionConfig,
    ResolvedBackend,
)
from cosmos_framework.contracts.representation import PackedSequencePort as PackedSequence
from cosmos_framework.model.attention.flex.cudnn import FlexCudnnPlan, flex_cudnn_attention
from cosmos_framework.model.attention.flex.torch_backend import (
    FlexBackend,
    flash_backend_unavailable_reason,
    flex_attention,
    resolve_flex_backend,
)
from cosmos_framework.model.attention.frontend import attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.mot.attention.multiview_mask import SensorMaskItem
from cosmos_framework.model.mot.attention.multiview_maskless_attention import (
    MultiviewMasklessPlan,
    maskless_unavailable_reason,
    multiview_maskless_gen_attention,
)
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    from_mode_splits,
    get_caption_seq_offsets,
    get_causal_seq,
    get_full_only_seq,
)


def reject_mixed_caption_layouts(caption_view_ids: Sequence[Sequence[int]]) -> None:
    """Refuse a pack that is captioned per view and per sample at once.

    A caption names the camera view it describes, or ``-1`` for the sample-level caption that
    describes the whole rig -- and those are layouts of a *batch*, not choices a sample makes on
    its own. :func:`resolve_caption_scope` takes one ``per_view_captions`` for the pack, the
    causal stream's per-caption boundaries are built for the pack, and both backends label every
    token from that single decision. A pack carrying both kinds has no one answer to give them:
    the folds would let the ``-1`` caption reach every view while the mask refuses the same
    sample outright, which is the two backends disagreeing about one batch.

    Here rather than in either backend for the same reason the choice between them is here: it
    is a property of the pack, settled before anything is built from the captions, and the
    caller runs it before the mask's items and the folds' plan alike.

    Nothing that packs a sequence produces such a mix -- ``_apply_per_view_caption_plan`` sets
    the layout for every sample of the batch or none of them -- so this states that invariant
    where a pack built by hand or by a future packer would meet it, rather than leaving it to be
    discovered as a backend disagreement.

    Raises:
        ValueError: when one sample carries both kinds, or when the batch carries a sample-level
            sample beside a per-view one.
    """
    sample_level: list[int] = []
    per_view: list[int] = []
    for sample_idx, view_ids in enumerate(caption_view_ids):
        own_sample_level = [view_id for view_id in view_ids if view_id < 0]
        own_per_view = [view_id for view_id in view_ids if view_id >= 0]
        if own_sample_level and own_per_view:
            raise ValueError(
                f"Sample {sample_idx} carries both a sample-level caption (view id -1) and "
                f"captions written for views {own_per_view}. A caption layout is the batch's, so "
                "a sample is described either by one caption covering its whole rig or by one "
                "caption per camera view -- not by both."
            )
        if own_sample_level:
            sample_level.append(sample_idx)
        elif own_per_view:
            # A sample with no caption at all states no layout, so it is neither side of this
            # comparison; the backends refuse it on their own terms.
            per_view.append(sample_idx)
    if sample_level and per_view:
        raise ValueError(
            f"This pack mixes caption layouts: sample(s) {sample_level} carry a sample-level "
            f"caption (view id -1) while sample(s) {per_view} carry captions written for "
            "individual views. The layout decides how every token of the pack is keyed against "
            "the captions, so it has to be the same for every sample: pack the whole batch with "
            "separate_view_text_tokenization, or none of it."
        )


def reject_samples_reading_no_caption(sensor_mask_items: Sequence[Sequence[SensorMaskItem]]) -> None:
    """Refuse a sample whose every item is cut off from the captions.

    ``lidar_attends_captions=False`` withholds from a sweep the text its *cameras* are described
    by. A sample with no camera item has no such text to withhold: every one of its items is
    text-free, so none of its tokens reads a caption and it trains as unconditioned generation --
    a data/config mismatch rather than anything either backend should express.

    Checked before the backend is chosen, because it is a property of the items both backends
    read rather than of the attention either of them runs. The mask would express it by masking
    every gen->und edge of those rows away and the folds by leaving the pass no rows at all; both
    are silent, and silently training without conditioning is the failure worth naming.
    """
    for sample_idx, sample_items in enumerate(sensor_mask_items):
        if sample_items and all(item.caption_access == "no_captions" for item in sample_items):
            raise ValueError(
                f"Sample {sample_idx} of this pack would generate with no text conditioning at "
                "all: every one of its items is cut off from the captions by "
                "lidar_attends_captions=False, so no token of it reads one. That flag withholds "
                "from a LiDAR sweep the captions its cameras are described by, and this sample "
                "carries no camera item for any caption to describe. Either set "
                "model.config.multiview_attention.mask.lidar_attends_captions=true for this "
                "data, or pack the LiDAR stream alongside the camera stream it was captured "
                "with."
            )


def is_single_camera_pack(packed_seq: PackedSequence) -> bool:
    """Whether a pack holds a single camera, so a view-scoped mask would say nothing.

    A pack with no per-camera view counts is single-camera by construction: only a multiview
    dataset writes them, via ``enable_per_camera_vae_encoding``. One that does carry them is
    single-camera only if every item reports exactly one view. A vision item always spans at
    least one view, so a zero count is malformed rather than single-camera: it is left to the
    mask builder, whose ``SensorMaskItem`` refuses ``num_views < 1``, instead of being waved
    through a fallback that would skip that check.

    A LiDAR or radar stream disqualifies a pack whatever the cameras say. Range and BEV clips
    take a view offset of their own precisely so the view rules tell them from a camera
    sharing their frame index, which is scoping a single-camera reading would discard.
    """
    if packed_seq.lidar is not None or packed_seq.radar is not None:
        return False
    view_counts = packed_seq.num_views_per_vision_item
    if view_counts is None:
        return True
    return all(int(count) == 1 for count in view_counts)


class ActionMaskMetadata(NamedTuple):
    """The action stream's per-item metadata, as the mask builder needs it.

    Empty throughout for a pack with no action stream, so the builder walks the same fields
    either way.
    """

    counts_per_sample: list[int]
    views_per_item: list[int]


def radar_sensor_group_counts(sensor_slots: list[int], radar_counts: list[int]) -> list[int]:
    """Per sample, the largest number of radar items one sensor holds (surround radar: 2 = [map, radar])."""
    if len(sensor_slots) != sum(radar_counts):
        raise ValueError(f"{len(sensor_slots)} radar sensor slots for {sum(radar_counts)} radar items")
    groups: list[int] = []
    cursor = 0
    for count in radar_counts:
        sample_slots = sensor_slots[cursor : cursor + count]
        groups.append(max((sample_slots.count(slot) for slot in set(sample_slots)), default=0))
        cursor += count
    return groups


def radar_item_groups(packed_seq: PackedSequence, radar_counts: list[int]) -> tuple[list[bool], list[int]]:
    """Per radar item (packing order): whether it is a control, and its sensor slot.

    Without ``radar_item_sensor_slots`` every item but a sample's last is a control and every item is slot 0 (one
    radar). With it (surround radar), an item is a control when the next item of its sample is the same sensor, i.e.
    the control / target rule applies within each sensor's ``[map, radar]`` group.
    """
    slots = packed_seq.radar_item_sensor_slots
    if slots is not None and len(slots) != sum(radar_counts):
        raise ValueError(f"{len(slots)} radar sensor slots for {sum(radar_counts)} radar items")
    controls: list[bool] = []
    item_slots: list[int] = []
    cursor = 0
    for count in radar_counts:
        for index in range(count):
            if slots is None:
                controls.append(index < count - 1)
                item_slots.append(0)
            else:
                controls.append(index < count - 1 and slots[cursor + index + 1] == slots[cursor + index])
                item_slots.append(int(slots[cursor + index]))
        cursor += count
    return controls, item_slots


def validate_multiview_pack(packed_seq: PackedSequence) -> ActionMaskMetadata:
    """Validate an ordinary multiview pack before any attention backend reads its items.

    Each sample owns at most one target and one preceding control per sensor stream,
    and at least one sensor item overall.

    Also returns resolved action metadata: its optional per-item lists default to the
    one-item-per-sample layout only when the camera metadata allows it. The item builder
    consumes those resolved values so it does not repeat that fallback decision.
    """
    num_samples = len(packed_seq.sample_lens)
    vision = packed_seq.vision
    lidar = packed_seq.lidar
    radar = packed_seq.radar

    if vision is None and lidar is None and radar is None:
        raise ValueError("Multiview attention needs a vision or LiDAR or radar generation stream.")

    sensor_counts: dict[str, list[int]] = {}
    for name, stream, raw_counts in (
        ("vision", vision, packed_seq.num_vision_items_per_sample),
        ("lidar", lidar, packed_seq.num_lidar_items_per_sample),
        ("radar", radar, packed_seq.num_radar_items_per_sample),
    ):
        # None means one item per sample for a present stream; explicit counts also
        # describe samples without that modality. An empty list is not a default.
        counts = list(raw_counts) if raw_counts is not None else [int(stream is not None)] * num_samples
        field = f"num_{name}_items_per_sample"
        if len(counts) != num_samples:
            raise ValueError(
                f"{field} must have one entry per sample: got {len(counts)} entries for {num_samples} sample(s)."
            )
        # A second item makes a control/target pair; three or more is an image-editing
        # layout ordinary multiview attention does not serve, regardless of backend. Surround
        # radar groups its items per sensor (radar_item_sensor_slots): the bound is per sensor.
        group_counts = counts
        if name == "radar" and packed_seq.radar_item_sensor_slots is not None:
            group_counts = radar_sensor_group_counts(packed_seq.radar_item_sensor_slots, counts)
        if any(count < 0 for count in counts) or any(count > 2 for count in group_counts):
            raise ValueError(
                f"Multiview attention per-sample item counts {field} must be 0, 1 or 2 "
                f"(absent, target, or control + target); got {counts}."
            )
        num_items = len(stream.token_shapes) if stream is not None else 0
        if sum(counts) != num_items:
            raise ValueError(
                f"{field} must account for every packed {name} item: "
                f"got counts summing to {sum(counts)} for {num_items} {name} item(s)."
            )
        sensor_counts[name] = counts

    if vision is not None and packed_seq.num_views_per_vision_item is not None:
        # Camera items need per-camera VAE metadata to say where one view's frames end.
        if len(packed_seq.num_views_per_vision_item) != len(vision.token_shapes):
            raise ValueError(
                "num_views_per_vision_item must have one entry per packed vision item: "
                f"got {len(packed_seq.num_views_per_vision_item)} per-item view counts "
                f"for {len(vision.token_shapes)} vision items."
            )

    action_metadata = _validate_multiview_action_metadata(packed_seq, num_samples)
    if any(
        count and vision_count != 1
        for count, vision_count in zip(action_metadata.counts_per_sample, sensor_counts["vision"])
    ):
        # A transfer sample's two camera items already share view groups. An action
        # control beside them would have two targets to condition and only one to give it.
        raise ValueError(
            "Multiview attention: an action control needs exactly one target vision item; "
            f"vision counts are {sensor_counts['vision']} and action counts are {action_metadata.counts_per_sample}."
        )
    # Joint sensors may run at different rates; the item builders retain their capture
    # times for temporal windows and the maskless plan's camera-grid quantisation.
    if any(sum(counts) == 0 for counts in zip(*sensor_counts.values())):
        raise ValueError("Multiview attention per-sample item counts must include at least one sensor item per sample.")
    return action_metadata


def _validate_multiview_action_metadata(packed_seq: PackedSequence, num_samples: int) -> ActionMaskMetadata:
    """Resolve ordinary camera-pose action controls for the shared pack validator."""
    vision, lidar, radar, action = packed_seq.vision, packed_seq.lidar, packed_seq.radar, packed_seq.action
    if action is None:
        return ActionMaskMetadata([0] * num_samples, [])

    if vision is None:
        raise ValueError("Multiview FlexAttention requires vision tokens for action controls.")
    if lidar is not None or radar is not None:
        raise ValueError("Multiview FlexAttention does not support joint LiDAR/radar and action-control batches.")

    num_action_items = len(action.token_shapes)
    if packed_seq.num_views_per_action_item is None:
        # Absent action view counts read as one view only where the cameras say the pack has
        # one. On a pack whose vision items span a rig, the same fallback would put every
        # action item on view 0, pointing a trajectory that describes the whole rig at a
        # single camera -- so that pack fails rather than trains a silent mismatch.
        if not is_single_camera_pack(packed_seq):
            raise ValueError(
                "Multiview FlexAttention action controls require num_views_per_action_item "
                "metadata on a pack carrying more than one camera: without it every action "
                "item would be placed on view 0."
            )
        views_per_item = [1] * num_action_items
    else:
        views_per_item = list(packed_seq.num_views_per_action_item)
    if len(views_per_item) != num_action_items:
        raise ValueError(
            "num_views_per_action_item must have one entry per packed action item: "
            f"got {len(views_per_item)} entries for {num_action_items} action item(s)."
        )

    # A sample owns at most one action item, and may own none: a pose-derived action
    # control is only packed for a row whose camera poses were found, so a multiview
    # batch mixes samples carrying one with samples carrying none. The packer's
    # per-sample counts are the only record of which sample each flattened item
    # belongs to; without them the fallback is the one-each layout every single-view
    # action stream packs.
    counts_per_sample = (
        list(packed_seq.num_action_items_per_sample)
        if packed_seq.num_action_items_per_sample is not None
        else [1] * num_samples
    )
    if len(counts_per_sample) != num_samples:
        raise ValueError(
            "num_action_items_per_sample must have one entry per sample: "
            f"got {len(counts_per_sample)} entries for {num_samples} sample(s)."
        )
    if any(count < 0 or count > 1 for count in counts_per_sample):
        raise ValueError(
            "Multiview FlexAttention describes an action item as the control stream of its "
            f"sample's camera item, so a sample takes at most one; got counts {counts_per_sample}."
        )
    if sum(counts_per_sample) != num_action_items:
        raise ValueError(
            "num_action_items_per_sample must account for every packed action item: "
            f"got counts summing to {sum(counts_per_sample)} for {num_action_items} action item(s)."
        )

    return ActionMaskMetadata(counts_per_sample, views_per_item)


def resolve_multiview_backend(
    device: torch.device,
    preference: str = "auto",
    *,
    config: MultiviewAttentionConfig,
) -> tuple[ResolvedBackend, FlexBackend | None]:
    """Which multiview attention this run takes, and the mask geometry that choice forces.

        ``preference`` is a run's policy, not its outcome:

        * ``"auto"`` prefers maskless when the config supports it, then FA4 where the host
          has it, else Triton. Kernels, padded lengths and rounding can differ between
          backends, so a run that has to stay bit-comparable pins its backend.
        * ``"maskless"`` demands the maskless folds and raises if the config rules them out.
        * ``"flex_triton"`` pins FlexAttention's Triton kernels, ignoring what is installed.
        * ``"flex_flash"`` demands FA4 and raises if it cannot be used, for a benchmark or a test
          that is meaningless on the other backend.
        * ``"flex_cudnn"`` demands cuDNN's interval-mask kernels and imposes no block padding.

    Whether the folds can serve ``config`` at all is asked of them directly, through
        :func:`~...models.mot.multiview_maskless_attention.maskless_unavailable_reason`, which answers with
        its reason rather than a bool so a pinned ``"maskless"`` can fail with the cause.
        Action streams are supported; their per-batch view layout is validated alongside
        the sensor geometry.

        That verdict is a property of the config and not of a batch: the run's backend
        is fixed here, once. A batch that then cannot be expressed without a mask raises in
        ``_multiview_maskless_geometry`` rather than quietly taking the mask.

    ``"maskless"`` comes back with no geometry at all. A ``FlexBackend`` describes the block a
        mask is built at and the padding that block needs, and the folds build no mask: their
        partitions cover whatever padding the pack has, so they impose no alignment of their own.
        Returning one anyway would hand callers a block size that describes nothing they run, and
        would pad the GEN stream to a mask boundary no kernel ever reads. Context-parallel
        divisibility and CUDA-graph bucketing do not come from here -- ``_get_padded_size`` folds
        those in separately -- so dropping it costs the folds nothing they need.

        Returns:
            ``(backend, flex_geometry)`` -- the attention this run takes, and the geometry the
            packer and any mask must agree with, or ``None`` under ``"maskless"``, which has neither.

        Raises:
            ValueError: for an unknown ``preference``; for ``"maskless"`` when the config rules it
                out; or for ``"flex_flash"`` when the backend is unavailable -- each with the
                reason.
    """
    if preference not in BACKEND_PREFERENCES:
        raise ValueError(f"Unknown multiview attention backend {preference!r}; expected one of {BACKEND_PREFERENCES}.")

    maskless_reason = maskless_unavailable_reason(config)
    if preference == "maskless":
        if maskless_reason is not None:
            raise ValueError(f"backend='maskless' asks for the maskless folds, but {maskless_reason}.")
        return "maskless", None
    if preference == "auto" and maskless_reason is None:
        return "maskless", None

    if config.mask.cross_view.attends_first_frame and (
        config.mask.cross_view.temporal_window_bounds is None or config.mask.attention_scope != "decomposed"
    ):
        raise ValueError(
            "cross_view.attends_first_frame requires cross_view.temporal_window_bounds and attention_scope='decomposed'"
        )
    for flag in CROSS_VIEW_ACTION_RULES:
        if getattr(config.mask.cross_view, flag) and config.mask.attention_scope != "decomposed":
            raise ValueError(
                f"mask.cross_view.{flag} adds camera-pose action tokens to the cross-view pass, so it needs "
                f"attention_scope='decomposed'; this config has attention_scope={config.mask.attention_scope!r}"
            )

    # Every geometry below comes from ``resolve_flex_backend``, whose own ``"auto"`` is
    # the FA4-then-Triton rule used after maskless is ruled out. The reason is read separately
    # because the chosen backend's name, not just its geometry, is returned.
    if preference == "flex_triton":
        return "flex_triton", resolve_flex_backend(device, "flex_triton")
    if preference == "flex_flash":
        # Raises with the reason where FA4 is unavailable, which is this preference's contract.
        return "flex_flash", resolve_flex_backend(device, "flex_flash")
    if preference == "flex_cudnn":
        return "flex_cudnn", resolve_flex_backend(device, "flex_cudnn")
    # "auto" reaches the Flex options only when maskless cannot express this config.
    if flash_backend_unavailable_reason(device) is None:
        return "flex_flash", resolve_flex_backend(device, "flex_flash")
    return "flex_triton", resolve_flex_backend(device, "flex_triton")


def und_self_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
) -> torch.Tensor:
    """The UND stream attending causally within itself, shared by both GEN halves.

    A single sample with no per-caption boundaries is one document, so the offsets would be a
    single ``[0, n_und]`` range and the dense API computes the same thing without them. Padding
    is appended after every real token, so a real causal query at ``i`` only ever reaches keys
    ``<= i``, all real. Several samples need the ranges to stay separate documents, and take the
    pad-segment offsets for the reason ``has_pad_segment`` gives: varlen leaves rows outside
    every range unwritten in both directions.

    Per-view captions cut the causal stream finer than one document per sample: each caption is
    its own, so no caption attends another. One tensor is handed to both sides on purpose --
    ``use_dont_care_mask`` is an identity check, and two equal tensors would silently drop the
    pass to ``CausalType.TopLeft``.

    Returns:
        ``[N_und, heads * head_dim]``, in packed order.
    """
    causal_q, causal_q_offsets = get_causal_seq(packed_query_states)
    causal_k, causal_k_offsets = get_causal_seq(packed_key_states)
    causal_v, _ = get_causal_seq(packed_value_states)
    max_causal_len = packed_query_states["max_causal_len"]

    caption_self_offsets = get_caption_seq_offsets(packed_query_states)
    if caption_self_offsets is not None:
        causal_q_offsets, max_causal_len = caption_self_offsets
        causal_k_offsets = causal_q_offsets
    use_dont_care_mask = causal_q_offsets is causal_k_offsets

    causal_varlen_kwargs: dict[str, Any] = dict(
        cumulative_seqlen_Q=causal_q_offsets,
        cumulative_seqlen_KV=causal_k_offsets,
        max_seqlen_Q=max_causal_len,
        max_seqlen_KV=max_causal_len,
    )
    causal_res = attention(
        causal_q.unsqueeze(0),  # [1,N_und,heads,head_dim]
        causal_k.unsqueeze(0),  # [1,N_und,kv_heads,head_dim]
        causal_v.unsqueeze(0),  # [1,N_und,kv_heads,head_dim]
        is_causal=True,
        causal_type=CausalType.DontCare if use_dont_care_mask else CausalType.TopLeft,
        **causal_varlen_kwargs,
    )  # [1,N_und,heads,head_dim]
    return causal_res.squeeze(0).flatten(-2, -1)  # type: ignore  # [N_und,heads*head_dim]


def _masked_gen_attention(
    packed_query_states: SequencePack,
    packed_key_normalized: SequencePack,
    packed_value_states: SequencePack,
    *,
    causal_v: torch.Tensor,
    flex_block_mask: BlockMask | None,
    flex_backend: FlexBackend,
    flex_cudnn_plan: FlexCudnnPlan | None = None,
) -> torch.Tensor:
    """The GEN stream under the multiview mask, as one FlexAttention call.

    The mask keys GEN queries against ``[UND | GEN]``, so the two block-padded streams are
    concatenated in that order rather than gathered back into the interleaved pack order. The
    keys are the normalised ones -- UND normalisation is exactly what the GEN pass wants -- and
    the values the raw ones.

    No varlen offsets and no separate cross-attention term: padding carries the ``-1`` sentinel
    in the mask, so every row is written and only padding attends to padding.
    """
    causal_k_normalized, _ = get_causal_seq(packed_key_normalized)
    full_q, _ = get_full_only_seq(packed_query_states)
    full_k, _ = get_full_only_seq(packed_key_normalized)  # [N_full,heads,head_dim]
    full_v, _ = get_full_only_seq(packed_value_states)  # [N_full,heads,head_dim]
    fused_q = full_q.unsqueeze(0)  # [1,N_full,heads,head_dim]
    fused_k = torch.cat((causal_k_normalized, full_k)).unsqueeze(0)  # [1,N_und+N_full,kv_heads,head_dim]
    fused_v = torch.cat((causal_v, full_v)).unsqueeze(0)  # [1,N_und+N_full,kv_heads,head_dim]
    if flex_cudnn_plan is not None:
        if flex_backend.name != "flex_cudnn":
            raise ValueError("A cuDNN plan requires backend='flex_cudnn'")
        full_res = flex_cudnn_attention(fused_q, fused_k, fused_v, flex_cudnn_plan)  # [1,N_full,heads,head_dim]
    else:
        assert flex_block_mask is not None
        full_res = flex_attention(fused_q, fused_k, fused_v, flex_block_mask, flex_backend)  # [1,N_full,heads,head_dim]
    return full_res.squeeze(0).flatten(-2, -1)  # [N_full,heads*head_dim]


def multiview_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    *,
    maskless_plan: MultiviewMasklessPlan | None = None,
    flex_block_mask: BlockMask | None = None,
    flex_backend: FlexBackend | None = None,
    flex_cudnn_plan: FlexCudnnPlan | None = None,
    packed_key_states_normalized: SequencePack | None = None,
) -> SequencePack:
    """Multiview attention over one pack: the shared UND half, then the GEN half it was given.

    Exactly one of ``maskless_plan``, ``flex_block_mask``, and ``flex_cudnn_plan`` describes
    the GEN pass. Which one arrives was decided once, per run, by
    :func:`resolve_multiview_backend`. Maskless folds and the masked implementations
    retain their respective scope and layout requirements across batches.

    Raises:
        ValueError: when the GEN half has zero or multiple descriptions, or when a mask
            arrives without the backend it was built for.
    """
    if sum(plan is not None for plan in (maskless_plan, flex_block_mask, flex_cudnn_plan)) != 1:
        raise ValueError(
            "Multiview attention takes exactly one description of its GEN pass: a maskless_plan for "
            "the maskless folds, a flex_block_mask, or a flex_cudnn_plan for the masked call."
        )
    # The generator's full attention takes the normed keys when provided, else the standard ones.
    packed_key_normalized = (
        packed_key_states_normalized if packed_key_states_normalized is not None else packed_key_states
    )

    # The GEN half first. The two are independent -- the UND output feeds nothing here -- and
    # this order lets a plan that does not describe this pack be refused by the folds, which own
    # that invariant, rather than surfacing as whatever the UND pass makes of the same mismatch.
    if maskless_plan is not None:
        full_out = multiview_maskless_gen_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            plan=maskless_plan,
            packed_key_states_normalized=packed_key_states_normalized,
        )
    else:
        if flex_backend is None:
            raise ValueError(
                "A masked plan needs the FlexBackend it was built for: which kernels run the "
                "mask is only correct at the block size it was built at, so the two are set "
                "together."
            )
        assert flex_block_mask is not None or flex_cudnn_plan is not None  # narrowed by exclusivity above
        causal_v, _ = get_causal_seq(packed_value_states)
        full_out = _masked_gen_attention(
            packed_query_states,
            packed_key_normalized,
            packed_value_states,
            causal_v=causal_v,
            flex_block_mask=flex_block_mask,
            flex_backend=flex_backend,
            flex_cudnn_plan=flex_cudnn_plan,
        )

    causal_out = und_self_attention(packed_query_states, packed_key_states, packed_value_states)
    return from_mode_splits(causal_out, full_out, packed_query_states)
