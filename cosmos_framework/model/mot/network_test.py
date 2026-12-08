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


import contextlib
import math
from types import SimpleNamespace
from typing import Any, cast

import attrs
import pytest
import torch
from omegaconf import OmegaConf

import cosmos_framework.model.mot.attention.mot_attention as attention
from cosmos_framework.configs.base.defaults.multiview_attention import (
    BackendPreference,
    CrossViewAttentionMaskConfig,
    MultiviewAttentionConfig,
    MultiviewAttentionMaskConfig,
)
from cosmos_framework.data.sequence_packing.common.modality import ModalityData
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence
from cosmos_framework.model.mot.attention.flex_attention_test import (
    _build_metadata,
    _effective_token_mask,
    _mask_mod_to_dense,
    _reference_stream_sample_ids,
)
from cosmos_framework.model.mot.attention.mot_attention import SplitInfo
from cosmos_framework.model.mot.attention.multiview_attention import is_single_camera_pack
from cosmos_framework.model.mot.attention.multiview_mask import (
    CaptionMaskItem,
    SensorMaskItem,
    _key_stream_fields,
    _multiview_pair_predicate,
    _query_stream_fields,
    build_multiview_flex_metadata,
)
from cosmos_framework.model.mot.attention.multiview_maskless_attention import (
    MultiviewMasklessPlan,
    cross_view_passes,
)
from cosmos_framework.model.mot.sequence_pack import SequencePack, get_causal_seq, get_full_only_seq
from cosmos_framework.runtime.manifests.mot import build_packed_sequence


def _multiview_mask_items_for_test(packed_seq: PackedSequence) -> list[list[SensorMaskItem]]:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    return _multiview_sensor_mask_items(packed_seq)


def _mask_items_pack(*, num_views: int, with_lidar: bool, with_view_metadata: bool = True) -> PackedSequence:
    """A one-sample pack of two camera items, optionally beside two LiDAR items."""

    def stream(token_shapes: list[tuple[int, int, int]]) -> ModalityData:
        return ModalityData(
            tokens=[torch.zeros(1) for _ in token_shapes],  # list[[1]]
            token_shapes=token_shapes,
            condition_mask=[torch.ones(shape[0]) for shape in token_shapes],  # list[[T]]
            seconds_per_frame=[1.0 for _ in token_shapes],
        )

    camera_shape = (2 * num_views, 1, 1)
    return PackedSequence(
        sample_lens=[1],
        vision=stream([camera_shape, camera_shape]),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[num_views, num_views] if with_view_metadata else None,
        lidar=stream([(3, 1, 1), (3, 1, 1)]) if with_lidar else None,
        num_lidar_items_per_sample=[2] if with_lidar else None,
    )


def _mask_items_action_pack(
    *,
    num_views: int,
    with_view_metadata: bool = True,
    with_action_view_metadata: bool = True,
) -> PackedSequence:
    """A one-sample pack with one camera item and one camera-pose action item.

    The two metadata flags are separate so a test can drop the action counts while the
    vision counts stay present, which is the only way to reach the action-specific gate:
    the vision one is checked first.
    """
    vision_shape = (2 * num_views, 1, 1)
    action_shape = (3 * num_views,)
    return PackedSequence(
        sample_lens=[vision_shape[0] + action_shape[0]],
        vision=ModalityData(
            tokens=[torch.zeros(1)],  # list[[1]]
            token_shapes=[vision_shape],
            condition_mask=[torch.zeros(vision_shape)],  # list[[T,H,W]]
            seconds_per_frame=[1.0],
        ),
        action=ModalityData(
            tokens=[torch.zeros(1)],  # list[[1]]
            token_shapes=[action_shape],
            condition_mask=[torch.ones(action_shape[0], 1)],  # list[[T_action,1]]
            seconds_per_frame=[1.0],
        ),
        num_views_per_vision_item=[num_views] if with_view_metadata else None,
        num_views_per_action_item=[num_views] if with_view_metadata and with_action_view_metadata else None,
    )


@pytest.mark.L0
def test_mask_items_leave_a_camera_only_pack_on_view_zero() -> None:
    """No LiDAR means every item stays on view 0, which keeps the camera mask untouched."""
    items = _multiview_mask_items_for_test(_mask_items_pack(num_views=2, with_lidar=False))

    assert [len(sample_items) for sample_items in items] == [2]
    assert [item.num_views for item in items[0]] == [2, 2]
    assert [item.view_offset for item in items[0]] == [0, 0]
    assert [item.is_control for item in items[0]] == [True, False]


@pytest.mark.L0
def test_mask_items_place_the_lidar_stream_past_the_widest_camera_item() -> None:
    """A six-camera rig owns views 0-5, so the range clips start at view 6, not view 1."""
    items = _multiview_mask_items_for_test(_mask_items_pack(num_views=6, with_lidar=True))

    # The sample reads [camera, camera, lidar, lidar], the order the packer lays down.
    assert [len(sample_items) for sample_items in items] == [4]
    assert [item.num_views for item in items[0]] == [6, 6, 1, 1]
    assert [item.view_offset for item in items[0]] == [0, 0, 6, 6]
    assert [item.latent_t for item in items[0]] == [12, 12, 3, 3]
    # Per stream: each sensor's first item conditions its second.
    assert [item.is_control for item in items[0]] == [True, False, True, False]


@pytest.mark.L0
def test_mask_items_read_a_joint_pack_without_per_camera_metadata_as_single_camera() -> None:
    """The joint recipe's camera clips skip the per-camera encode path, so they carry no counts."""
    items = _multiview_mask_items_for_test(_mask_items_pack(num_views=1, with_lidar=True, with_view_metadata=False))

    assert [item.num_views for item in items[0]] == [1, 1, 1, 1]
    assert [item.view_offset for item in items[0]] == [0, 0, 1, 1]
    assert [item.is_control for item in items[0]] == [True, False, True, False]


@pytest.mark.L0
def test_mask_items_read_a_camera_only_pack_without_per_camera_metadata_as_single_camera() -> None:
    """A single-view stream carries no per-camera counts, because only a multiview one writes them.

    Absent counts are therefore read as one view per item -- a single-camera grid, whose
    scopes collapse to attention within that view, so no cross-view pair can be drawn wrong.
    """
    items = _multiview_mask_items_for_test(_mask_items_pack(num_views=1, with_lidar=False, with_view_metadata=False))

    assert [item.num_views for item in items[0]] == [1, 1]
    assert [item.view_offset for item in items[0]] == [0, 0]


def _mask_items_partly_posed_action_pack(
    *,
    num_views: int,
    num_action_items_per_sample: tuple[int, ...] = (0, 1),
    action_rows_per_view: int = 3,
) -> PackedSequence:
    """A two-sample pack where only the second sample carries a camera-pose action item.

    What a multiview stream packs when only part of it ships pose sidecars. The counts
    are a parameter so a test can hand over ones that do not describe the pack.
    """
    vision_shape = (2 * num_views, 1, 1)
    action_shape = (action_rows_per_view * num_views,)

    def stream(token_shapes: list[tuple[int, ...]], *, mask_rows: bool) -> ModalityData:
        return ModalityData(
            tokens=[torch.zeros(1) for _ in token_shapes],  # list[[1]]
            token_shapes=token_shapes,
            condition_mask=[
                torch.ones(shape[0], 1) if mask_rows else torch.zeros(shape)  # [T,1] / [T,H,W]
                for shape in token_shapes
            ],
            seconds_per_frame=[1.0 for _ in token_shapes],
        )

    return PackedSequence(
        sample_lens=[vision_shape[0], vision_shape[0] + action_shape[0]],
        vision=stream([vision_shape, vision_shape], mask_rows=False),
        action=stream([action_shape], mask_rows=True),
        num_views_per_vision_item=[num_views, num_views],
        num_views_per_action_item=[num_views],
        num_action_items_per_sample=list(num_action_items_per_sample),
    )


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_supports_optional_camera_pose_actions() -> None:
    """The source mv100 layout may mix rows with and without one dense action control."""
    pack = _mask_items_partly_posed_action_pack(num_views=2)
    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan.num_views == (2, 2, 2)
    assert plan.token_shapes == ((4, 1, 1), (4, 1, 1), (6, 1, 1))
    assert plan.items_per_sample == (1, 2)
    assert plan.is_control == (False, False, True)
    assert plan.view_axis == (0, 0, 0)
    # Control tokens share their target camera view groups and are excluded from the
    # cross-instant pass, exactly the all-frame control rules of the source mask.
    assert torch.diff(plan.same_view_offsets).tolist() == [2, 2, 5, 5]
    (cross_pass,) = cross_view_passes(plan)
    assert len(cross_pass.gather) == 8
    assert torch.diff(cross_pass.offsets).tolist() == [1] * 8


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_action_plan_matches_source_flex_mask() -> None:
    """The folds reproduce the source action-control rules for one representative pack."""
    pack = _mask_items_partly_posed_action_pack(num_views=2)
    plan = _multiview_maskless_geometry_for_test(pack)
    mask_items = _multiview_mask_items_for_test(pack)
    metadata = build_multiview_flex_metadata(
        gen_seq_len=plan.num_gen_tokens,
        full_q_offsets=torch.tensor([0, 4, 14], dtype=torch.int32),
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=None,
        sensor_mask_items=mask_items,
        caption_mask_items=None,
        device=torch.device("cpu"),
    )
    q = torch.arange(plan.num_gen_tokens)
    same = torch.zeros((plan.num_gen_tokens, plan.num_gen_tokens), dtype=torch.bool)
    same_gather = plan.same_view_gather if plan.same_view_gather is not None else q
    for start, end in zip(plan.same_view_offsets[:-1], plan.same_view_offsets[1:]):
        group = same_gather[int(start) : int(end)]
        same[group[:, None], group] = True
    cross = torch.zeros_like(same)
    for cross_pass in cross_view_passes(plan):
        for qs, qe, ks, ke in zip(
            cross_pass.offsets[:-1],
            cross_pass.offsets[1:],
            cross_pass.kv_offsets[:-1],
            cross_pass.kv_offsets[1:],
            strict=True,
        ):
            query = cross_pass.gather[int(qs) : int(qe)]  # [Nq]
            key = cross_pass.kv_gather[int(ks) : int(ke)]  # [Nk]
            cross[query[:, None], key] = True  # [Nq,Nk]
    assert not torch.any(same & cross)
    fold_mask = same | cross
    pair_allowed = _multiview_pair_predicate(
        _query_stream_fields(metadata),
        _key_stream_fields(metadata),
        "decomposed",
    )
    flex_mask = pair_allowed(torch.tensor(0), torch.tensor(0), q[:, None], q[None, :])

    assert torch.equal(fold_mask, flex_mask)


@pytest.mark.L0
def test_multiview_maskless_geometry_rejects_action_without_a_target_vision_item() -> None:
    pack = _mask_items_partly_posed_action_pack(num_views=2, num_action_items_per_sample=(1, 0))
    pack.num_vision_items_per_sample = [0, 2]

    with pytest.raises(ValueError, match="action control needs exactly one target vision item"):
        _multiview_maskless_geometry_for_test(pack)


@pytest.mark.L0
def test_mask_items_give_the_action_control_to_the_sample_that_packed_it() -> None:
    """A pack mixing posed and unposed samples describes each by what it actually owns."""
    items = _multiview_mask_items_for_test(_mask_items_partly_posed_action_pack(num_views=2))

    # The unposed sample reads [vision]; the posed one reads [vision, action].
    assert [len(sample_items) for sample_items in items] == [1, 2]
    assert [item.is_control for item in items[0]] == [False]
    assert [item.is_control for item in items[1]] == [False, True]
    # The action item keeps its own view grid.
    assert items[1][1].num_views == 2


@pytest.mark.L0
def test_mask_items_reject_action_counts_that_do_not_account_for_every_item() -> None:
    """Counts claiming no sample owns the packed action item leave it unattributed."""
    with pytest.raises(ValueError, match="account for every packed action item"):
        _multiview_mask_items_for_test(
            _mask_items_partly_posed_action_pack(num_views=2, num_action_items_per_sample=(0, 0))
        )


@pytest.mark.L0
def test_mask_items_reject_more_than_one_action_item_for_a_sample() -> None:
    """An action item is its sample's camera control, so a second one has no target."""
    with pytest.raises(ValueError, match="a sample takes at most one"):
        _multiview_mask_items_for_test(
            _mask_items_partly_posed_action_pack(num_views=2, num_action_items_per_sample=(0, 2))
        )


@pytest.mark.L0
def test_mask_items_reject_action_counts_that_miss_a_sample() -> None:
    """One entry per sample is what makes the counts readable as a grouping."""
    with pytest.raises(ValueError, match="one entry per sample"):
        _multiview_mask_items_for_test(
            _mask_items_partly_posed_action_pack(num_views=2, num_action_items_per_sample=(1,))
        )


@pytest.mark.L0
def test_mask_items_reject_an_action_pack_without_per_action_view_metadata() -> None:
    """On a pack whose cameras span a rig, the action stream's own view counts stay required."""
    with pytest.raises(ValueError, match="num_views_per_action_item"):
        _multiview_mask_items_for_test(_mask_items_action_pack(num_views=2, with_action_view_metadata=False))


@pytest.mark.L0
def test_mask_items_read_a_single_view_action_pack_as_one_view_per_item() -> None:
    """A single-view Action stream carries one view per item, which its control edges need."""
    items = _multiview_mask_items_for_test(_mask_items_action_pack(num_views=1, with_view_metadata=False))

    # The sample reads [vision, action], the order the packer lays down.
    assert [item.num_views for item in items[0]] == [1, 1]
    # Action items are always control streams for their matching vision item.
    assert [item.is_control for item in items[0]] == [False, True]


@pytest.mark.L0
@pytest.mark.parametrize(
    "pack, expected",
    [
        # No per-camera counts at all: only a multiview dataset writes them, so their
        # absence is what a single-view stream looks like.
        (_mask_items_pack(num_views=1, with_lidar=False, with_view_metadata=False), True),
        (_mask_items_pack(num_views=1, with_lidar=False), True),
        (_mask_items_pack(num_views=2, with_lidar=False), False),
        # A zero-view item is malformed, not single-camera: it has to reach the mask
        # builder's own check rather than a fallback that skips it.
        (_mask_items_pack(num_views=0, with_lidar=False), False),
        # LiDAR takes a view offset of its own, which is scoping worth keeping however
        # many cameras ride with it.
        (_mask_items_pack(num_views=1, with_lidar=True, with_view_metadata=False), False),
        (_mask_items_pack(num_views=1, with_lidar=True), False),
    ],
)
def test_single_camera_packs_are_the_ones_a_view_scoped_mask_would_say_nothing_about(
    pack: PackedSequence, expected: bool
) -> None:
    assert is_single_camera_pack(pack) is expected


@pytest.mark.L0
def test_mask_items_reject_a_vision_item_spanning_no_views() -> None:
    with pytest.raises(ValueError, match="num_views=0"):
        _multiview_mask_items_for_test(_mask_items_pack(num_views=0, with_lidar=False))


@pytest.mark.L0
def test_mask_items_accept_a_lidar_only_pack() -> None:
    """A range-only attention batch has no cameras, so every item stays on view 0."""
    lidar = ModalityData(
        tokens=[torch.zeros(1), torch.zeros(1)],  # list[[1]]
        token_shapes=[(3, 1, 1), (3, 1, 1)],
        condition_mask=[torch.ones(3), torch.ones(3)],  # list[[3]]
        seconds_per_frame=[1.0, 1.0],
    )
    items = _multiview_mask_items_for_test(
        PackedSequence(
            sample_lens=[1],
            vision=None,
            lidar=lidar,
            num_lidar_items_per_sample=[2],
        )
    )

    assert [len(sample_items) for sample_items in items] == [2]
    assert [item.num_views for item in items[0]] == [1, 1]
    assert [item.view_offset for item in items[0]] == [0, 0]
    assert [item.is_control for item in items[0]] == [True, False]
    assert [item.latent_t for item in items[0]] == [3, 3]


@pytest.mark.L0
def test_mask_items_reject_a_pack_with_neither_stream() -> None:
    with pytest.raises(ValueError, match="vision or LiDAR"):
        _multiview_mask_items_for_test(PackedSequence(sample_lens=[1], vision=None, lidar=None))


def _multiview_maskless_geometry_for_test(packed_seq: PackedSequence, **kwargs: Any) -> MultiviewMasklessPlan:
    """``_multiview_maskless_geometry`` over ``packed_seq``, on CPU unless a test says otherwise.

    The GEN length defaults to exactly the tokens the batch's items describe -- a pack with no
    padding -- because these tests are about eligibility rather than about what the partitions
    have to cover. A test that cares passes ``gen_seq_len``.
    """
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import (
        _multiview_caption_mask_items,
        _multiview_maskless_geometry,
        _multiview_sensor_mask_items,
    )

    options: dict = dict(
        device=torch.device("cpu"),
        attention_scope="decomposed",
        # The folds serve either control rule, so this is a description of the attention rather
        # than a condition on the batch. ``True`` keeps a control item in its target's view group
        # as one varlen segment, which is what these eligibility tests were written against; a
        # test about the other rule passes it.
        # Both derived here the way ``forward`` derives them, so these tests describe the same
        # batch the production caller would hand in -- and, for the items, hand to the mask too.
        caption_mask_items=_multiview_caption_mask_items(packed_seq),
        # Shared item validation rejects malformed packs before geometry is constructed,
        # matching the production path for every multiview backend.
        sensor_mask_items=_multiview_sensor_mask_items(packed_seq),
        gen_seq_len=sum(
            math.prod(int(dim) for dim in token_shape)
            for modality in (packed_seq.vision, packed_seq.lidar, packed_seq.radar, packed_seq.action)
            if modality is not None
            for token_shape in modality.token_shapes
        ),
    )
    options.update(kwargs)
    return _multiview_maskless_geometry(packed_seq, **options)


def _multiview_maskless_pack(**overrides) -> PackedSequence:
    """The one pack shape the decomposition accepts: one sample, one camera item, nothing else."""
    fields = dict(
        sample_lens=[1],
        vision=ModalityData(
            tokens=[torch.zeros(1)],  # list[[1]]
            token_shapes=[(6, 2, 3)],
            condition_mask=[torch.ones(6)],  # list[[T]]
            seconds_per_frame=[1.0],
        ),
        num_vision_items_per_sample=[1],
        num_views_per_vision_item=[3],
    )
    fields.update(overrides)
    return PackedSequence(**fields)


def _cross_view_edges(plan: MultiviewMasklessPlan) -> set[tuple[int, int]]:
    """Expand the small test plan's rectangles and reject duplicate directed edges."""
    edges: set[tuple[int, int]] = set()
    for partition in plan.cross_view_partitions:
        for qs, qe, ks, ke in zip(
            partition.query_offsets[:-1],
            partition.query_offsets[1:],
            partition.key_offsets[:-1],
            partition.key_offsets[1:],
            strict=True,
        ):
            for query in partition.query_indices[qs:qe].tolist():
                for key in partition.key_indices[ks:ke].tolist():
                    assert (query, key) not in edges
                    edges.add((query, key))
    return edges


@pytest.mark.L0
@pytest.mark.CPU
@torch.no_grad()
def test_multiview_maskless_geometry_reads_the_single_camera_item_it_accepts() -> None:
    """The accepted pack yields the item's own view count and token shape, unchanged."""
    plan = _multiview_maskless_geometry_for_test(_multiview_maskless_pack())

    assert plan is not None
    assert plan.num_views == (3,)
    assert plan.token_shapes == ((6, 2, 3),)
    assert plan.num_gen_tokens == 6 * 2 * 3
    # One sample of one item still gets varlen ranges, but its same-view groups already tile
    # the packed stream in order, so no gather is needed to reach them.
    assert plan.same_view_offsets is not None
    assert plan.same_view_gather is None
    assert plan.cross_view_partitions


@pytest.mark.L0
@pytest.mark.CPU
@torch.no_grad()
def test_multiview_maskless_geometry_defaults_missing_view_counts_to_one() -> None:
    plan = _multiview_maskless_geometry_for_test(_multiview_maskless_pack(num_views_per_vision_item=None))

    assert plan is not None
    assert plan.num_views == (1,)
    assert plan.token_shapes == ((6, 2, 3),)
    assert not plan.cross_view_partitions


@pytest.mark.L0
def test_multiview_maskless_geometry_accepts_a_training_step() -> None:
    """Grad mode is not a gate: the decomposition's backward is correct, so training takes it too.

    It was a gate while the merged branches' gradients were wrong. Both fold-backs now go
    through ``MergeAttentionsBridge`` and ``attention_test`` pins the gradients against a
    float64 reference, so the only thing left deciding this batch is its shape.
    """
    with torch.enable_grad():
        assert _multiview_maskless_geometry_for_test(_multiview_maskless_pack()) is not None


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize(
    "overrides,reason",
    [
        pytest.param(dict(sample_lens=[1, 1]), "num_vision_items_per_sample", id="two_samples"),
        pytest.param(dict(vision=None, num_views_per_vision_item=None), "vision or LiDAR", id="no_vision"),
    ],
)
def test_multiview_maskless_geometry_refuses_a_pack_it_cannot_express(overrides: dict[str, Any], reason: str) -> None:
    """A pack the decomposition cannot serve raises, rather than quietly taking the mask.

    The two are deliberately different attention, so a fallback would train a distribution the
    config did not ask for -- and per pack, so a run could alternate between them between steps.
    """
    with pytest.raises(ValueError, match=reason):
        _multiview_maskless_geometry_for_test(_multiview_maskless_pack(**overrides))


def _lidar_stream(token_shapes: list[tuple[int, int, int]], seconds_per_frame: float = 1.0) -> ModalityData:
    """A range stream of one item per shape, as the packer records one."""
    return ModalityData(
        tokens=[torch.zeros(1) for _ in token_shapes],  # list[[1]]
        token_shapes=token_shapes,
        condition_mask=[torch.ones(shape[0]) for shape in token_shapes],  # list[[T]]
        seconds_per_frame=[seconds_per_frame for _ in token_shapes],
    )


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_accepts_a_lidar_only_sample() -> None:
    """A sweep is one "view" over its own grid, which the folds take on the same terms as a camera.

    The plan is per-sample and the passes do not read which sensor produced a token, so a range
    item needs nothing of the attention path -- only that the gate stop refusing it. The view
    count is 1, matching what ``_multiview_sensor_mask_items`` gives a range item.
    """
    plan = _multiview_maskless_geometry_for_test(
        _multiview_maskless_pack(
            vision=None,
            num_vision_items_per_sample=None,
            num_views_per_vision_item=None,
            lidar=_lidar_stream([(3, 2, 2)]),
            num_lidar_items_per_sample=[1],
        )
    )

    assert plan is not None
    assert plan.num_views == (1,)
    assert plan.token_shapes == ((3, 2, 2),)
    assert plan.num_gen_tokens == 3 * 2 * 2


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_reads_metadata_free_vision_as_single_view() -> None:
    """The mixed Super streams omit camera counts, which only a multiview dataset writes."""
    pack = _multiview_maskless_pack(num_views_per_vision_item=None)

    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan.num_views == (1,)
    assert plan.items_per_sample == (1,)
    assert plan.token_shapes == ((6, 2, 3),)


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_reads_metadata_free_single_view_action() -> None:
    """The inherited Super Action stream is one camera plus one one-view action control."""
    pack = _mask_items_action_pack(
        num_views=1,
        with_view_metadata=False,
        with_action_view_metadata=False,
    )

    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan.num_views == (1, 1)
    assert plan.items_per_sample == (2,)
    assert plan.is_control == (False, True)
    assert plan.view_axis == (0, 0)


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_refuses_metadata_free_action_on_a_rig() -> None:
    """Without action view counts every action item of a multi-camera pack would land on view 0."""
    pack = _mask_items_action_pack(num_views=2, with_action_view_metadata=False)

    with pytest.raises(ValueError, match="num_views_per_action_item"):
        _multiview_maskless_geometry_for_test(pack)


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_reads_a_mixed_camera_and_lidar_batch() -> None:
    """Camera samples and range samples in one batch, each described on its own terms.

    The packer lays a sample down as its vision items then its LiDAR ones, so walking the two
    streams sample by sample is what pairs each sample with the item it actually owns. Getting
    that walk wrong would silently hand one sample the other's geometry, which the folds would
    carve into cells that do not exist.
    """
    # Two range samples, on deliberately different grids: with one, a walk that ignored the
    # cursor and always read the first item would still pass.
    pack = _multiview_maskless_pack(
        sample_lens=[1, 1, 1],
        num_vision_items_per_sample=[1, 0, 0],
        num_views_per_vision_item=[3],
        lidar=_lidar_stream([(4, 1, 2), (2, 3, 1)]),
        num_lidar_items_per_sample=[0, 1, 1],
    )

    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan is not None
    assert plan.num_views == (3, 1, 1)
    assert plan.token_shapes == ((6, 2, 3), (4, 1, 2), (2, 3, 1))
    assert plan.num_gen_tokens == 6 * 2 * 3 + 4 * 1 * 2 + 2 * 3 * 1


@pytest.mark.L0
@pytest.mark.CPU
@torch.no_grad()
def test_multiview_maskless_geometry_takes_a_joint_camera_and_lidar_sample() -> None:
    """One sample owning both streams is served by quantising capture time onto the camera grid.

    Camera frames and LiDAR sweeps do not correspond by index -- 7.5Hz latent frames against
    10Hz sweeps here -- so the plan carries both rates and the cross-instant partition compares
    real time instead. The camera item comes first, which makes it the anchor, so its tokens
    keep the frame indices a camera-only sample gives them.
    """
    pack = _multiview_maskless_pack(
        vision=ModalityData(
            tokens=[torch.zeros(1)],  # list[[1]]
            token_shapes=[(4, 1, 1)],
            condition_mask=[torch.ones(4)],  # list[[T]]
            seconds_per_frame=[1.0 / 7.5],
        ),
        num_views_per_vision_item=[1],
        lidar=_lidar_stream([(6, 1, 1)], seconds_per_frame=1.0 / 10.0),
        num_lidar_items_per_sample=[1],
    )

    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan is not None
    assert plan.items_per_sample == (2,)
    assert plan.num_views == (1, 1)
    assert plan.token_shapes == ((4, 1, 1), (6, 1, 1))
    # 4 camera frames and 6 sweeps land on instants 0,1,2,3 and 0,1,1,2,3,4: one camera token
    # per instant, joined by 1,2,1,1 sweeps. The trailing sixth sweep falls past the
    # camera clip's end and contributes no cross-view edge.
    camera_to_lidar = {(0, 4), (1, 5), (1, 6), (2, 7), (3, 8)}
    assert _cross_view_edges(plan) == camera_to_lidar | {(key, query) for query, key in camera_to_lidar}


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_takes_a_transfer_sample() -> None:
    """Two items on a stream is a control conditioning the target that follows it.

    That is the convention ``_multiview_sensor_mask_items`` marks ``is_control`` by, and the
    plan carries it so the control item joins its target's view groups while staying out of the
    cross-instant one. A view then spans two runs of the packed stream, which is what costs the
    same-view pass its gather.
    """
    pack = _multiview_maskless_pack(
        vision=ModalityData(
            tokens=[torch.zeros(1), torch.zeros(1)],  # list[[1]]
            token_shapes=[(6, 2, 3), (6, 2, 3)],
            condition_mask=[torch.ones(6), torch.ones(6)],  # list[[T]]
            seconds_per_frame=[1.0, 1.0],
        ),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
    )

    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan is not None
    assert plan.is_control == (True, False), "The first item of a stream conditions the second."
    assert plan.view_axis == (0, 0), "Both are camera items, so they share a view axis."
    assert plan.items_per_sample == (2,)
    assert plan.same_view_gather is not None, "A control item splits a view into two runs."


@pytest.mark.L0
@pytest.mark.CPU
@torch.no_grad()
def test_multiview_maskless_geometry_takes_a_joint_transfer_sample() -> None:
    """WSM control + RGB target beside HD-map control + LiDAR target: four items, two axes."""
    pack = _multiview_maskless_pack(
        vision=ModalityData(
            tokens=[torch.zeros(1), torch.zeros(1)],  # list[[1]]
            token_shapes=[(4, 1, 1), (4, 1, 1)],
            condition_mask=[torch.ones(4), torch.ones(4)],  # list[[T]]
            seconds_per_frame=[1.0 / 7.5, 1.0 / 7.5],
        ),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[2, 2],
        lidar=_lidar_stream([(3, 1, 1), (3, 1, 1)], seconds_per_frame=1.0 / 10.0),
        num_lidar_items_per_sample=[2],
    )

    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan is not None
    assert plan.items_per_sample == (4,)
    assert plan.is_control == (True, False, True, False)
    assert plan.view_axis == (0, 0, 1, 1), "Camera views and the range view are numbered apart."
    # Sensors only: the RGB target's 2 views x 2 frames and the LiDAR target's 3 sweeps, on
    # instants 0,1,0,1 and 0,1,1. Cross-view partitions exclude same-view edges,
    # including the pair of LiDAR sweeps that share instant 1.
    sensor_view = {4: 0, 5: 0, 6: 1, 7: 1, 11: 2, 12: 2, 13: 2}
    expected_edges = {
        (query, key)
        for instant in ({4, 6, 11}, {5, 7, 12, 13})
        for query in instant
        for key in instant
        if sensor_view[query] != sensor_view[key]
    }
    assert _cross_view_edges(plan) == expected_edges
    # Views: each camera view holds its control and its target, and the range axis holds both
    # of its items.
    assert torch.diff(plan.same_view_offsets).tolist() == [4, 4, 6]


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_serves_a_control_item() -> None:
    """A control item shares its target's view groups, which is the transfer layout.

    A control query reaches every key of its view group, as a sensor query does, so the folds
    express the layout with one varlen segment per group and nothing is checked per batch here.
    """
    pack = _multiview_maskless_pack(
        vision=ModalityData(
            tokens=[torch.zeros(1), torch.zeros(1)],  # list[[1]]
            token_shapes=[(6, 2, 3), (6, 2, 3)],
            condition_mask=[torch.ones(6), torch.ones(6)],  # list[[T]]
            seconds_per_frame=[1.0, 1.0],
        ),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
    )

    plan = _multiview_maskless_geometry_for_test(pack)
    assert plan is not None
    assert plan.is_control == (True, False), "The item before the target conditions it."


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_takes_a_single_control_weight() -> None:
    """One control weight is the layout this path serves, not the multi-control one.

    The multiview validation callback records ``[[1.0]]`` on a WSM transfer sample. Only more
    than one control routes a pack to ``multi_control_two_way_attention``, so a single weight is
    never applied by anything -- refusing it would put a run's validation samples on different
    attention from its training steps.
    """
    pack = _multiview_maskless_pack(
        vision=ModalityData(
            tokens=[torch.zeros(1), torch.zeros(1)],  # list[[1]]
            token_shapes=[(6, 2, 3), (6, 2, 3)],
            condition_mask=[torch.ones(6), torch.ones(6)],  # list[[T]]
            seconds_per_frame=[1.0, 1.0],
        ),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[3, 3],
        control_weights=[[1.0]],
    )

    assert _multiview_maskless_geometry_for_test(pack) is not None


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_refuses_a_multi_control_pack() -> None:
    """The multi-control layout is refused by its item count, which is what makes it one.

    N controls beside their target is N+1 vision items, so two controls is three -- past the one
    item per stream beside a control that the folds fold by. There is deliberately no separate
    control_weights check: it could only ever fire on a pack whose weights disagreed with its
    own item count, and it would say less than this does.
    """
    three_items = ModalityData(
        tokens=[torch.zeros(1)] * 3,  # list[[1]]
        token_shapes=[(6, 2, 3)] * 3,
        condition_mask=[torch.ones(6)] * 3,  # list[[T]]
        seconds_per_frame=[1.0] * 3,
    )
    pack = _multiview_maskless_pack(
        vision=three_items,
        num_vision_items_per_sample=[3],
        num_views_per_vision_item=[3, 3, 3],
        control_weights=[[0.6, 0.4]],
    )

    with pytest.raises(ValueError, match="per-sample item counts"):
        _multiview_maskless_geometry_for_test(pack)


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_supports_optional_camera_pose_actions() -> None:
    """A multiview mix may carry rows with and without one camera-pose action control."""
    pack = _mask_items_partly_posed_action_pack(num_views=2)
    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan.num_views == (2, 2, 2)
    assert plan.token_shapes == ((4, 1, 1), (4, 1, 1), (6, 1, 1))
    assert plan.items_per_sample == (1, 2)
    assert plan.is_control == (False, False, True)
    assert plan.view_axis == (0, 0, 0)
    # The action tokens share their target camera's view groups and are left out of the
    # cross-instant pass, which is the mask's own control rule.
    assert plan.same_view_offsets is not None
    assert torch.diff(plan.same_view_offsets).tolist() == [2, 2, 5, 5]
    assert _cross_view_edges(plan) == {(0, 2), (1, 3), (2, 0), (3, 1), (4, 6), (5, 7), (6, 4), (7, 5)}


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_action_plan_matches_the_flex_mask() -> None:
    """The folds admit exactly the pairs the mask admits."""
    pack = _mask_items_partly_posed_action_pack(num_views=2)
    plan = _multiview_maskless_geometry_for_test(pack)
    metadata = build_multiview_flex_metadata(
        gen_seq_len=plan.num_gen_tokens,
        full_q_offsets=torch.tensor([0, 4, 14], dtype=torch.int32),
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=None,
        sensor_mask_items=_multiview_mask_items_for_test(pack),
        caption_mask_items=None,
        device=torch.device("cpu"),
    )
    q = torch.arange(plan.num_gen_tokens)
    same = torch.zeros((plan.num_gen_tokens, plan.num_gen_tokens), dtype=torch.bool)
    assert plan.same_view_offsets is not None
    same_gather = plan.same_view_gather if plan.same_view_gather is not None else q
    for start, end in zip(plan.same_view_offsets[:-1], plan.same_view_offsets[1:]):
        group = same_gather[int(start) : int(end)]
        same[group[:, None], group] = True
    cross = torch.zeros_like(same)  # [N_gen,N_gen]
    for query, key in _cross_view_edges(plan):
        cross[query, key] = True  # []
    pair_allowed = _multiview_pair_predicate(
        _query_stream_fields(metadata),
        _key_stream_fields(metadata),
        "decomposed",
    )
    flex_mask = pair_allowed(torch.tensor(0), torch.tensor(0), q[:, None], q[None, :])

    assert torch.equal(same | cross, flex_mask)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("window", [(-0.67, 0.67), (-1.0, 0.0), (1.0, 1.0)])
@pytest.mark.parametrize("include_first_frame", [False, True])
def test_exact_windowed_cross_view_pass_over_an_action_pack_matches_the_flex_mask(
    window: tuple[float, float], include_first_frame: bool
) -> None:
    """Exact counting over a posed pack keys each cross-view pair the mask admits exactly once.

    The action item is a control, so it takes no part in the windowed cross-view pass as a
    query or a key: its rows reach sensors only through its camera's same-view group. The
    first-frame rule, which the mask does not have, adds every other view's frame 0 to a sensor
    query's keys -- once, even where the window already reaches it.
    """
    pack = _mask_items_partly_posed_action_pack(num_views=2)
    plan = _multiview_maskless_geometry_for_test(
        pack,
        cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=window, attends_first_frame=include_first_frame),
    )
    metadata = build_multiview_flex_metadata(
        gen_seq_len=plan.num_gen_tokens,
        full_q_offsets=torch.tensor([0, 4, 14], dtype=torch.int32),
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=window,
        sensor_mask_items=_multiview_mask_items_for_test(pack),
        caption_mask_items=None,
        device=torch.device("cpu"),
    )
    q = torch.arange(plan.num_gen_tokens)
    pair_allowed = _multiview_pair_predicate(
        _query_stream_fields(metadata),
        _key_stream_fields(metadata),
        "decomposed",
        decomposed_temporal_window_seconds=window,
    )
    flex_mask = pair_allowed(torch.tensor(0), torch.tensor(0), q[:, None], q[None, :])
    same_view = (metadata.sample_id[:, None] == metadata.sample_id[None, :]) & (
        metadata.view_id[:, None] == metadata.view_id[None, :]
    )

    cross = torch.zeros_like(flex_mask, dtype=torch.int64)
    assert plan.cross_view_partitions
    for partition in plan.cross_view_partitions:
        for qs, qe, ks, ke in zip(
            partition.query_offsets[:-1],
            partition.query_offsets[1:],
            partition.key_offsets[:-1],
            partition.key_offsets[1:],
            strict=True,
        ):
            queries = partition.query_indices[int(qs) : int(qe)]
            keys = partition.key_indices[int(ks) : int(ke)]
            cross[queries[:, None], keys] += 1

    expected = flex_mask & ~same_view
    if include_first_frame:
        sensor = ~metadata.is_control
        expected |= (
            (metadata.sample_id[:, None] == metadata.sample_id[None, :])
            & ~same_view
            & sensor[:, None]
            & sensor[None, :]
            & (metadata.timestamp == 0)[None, :]
        )
    assert int(cross.max()) == 1, "Exact counting keys every cross-view pair once."
    assert torch.equal(cross.bool(), expected)
    action_rows = torch.arange(8, 14)
    assert not cross[action_rows].any() and not cross[:, action_rows].any()


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize(
    "backend,num_views,control_stream,layout",
    [
        pytest.param("maskless", 1, "action", "none", id="untagged_sound_action_maskless"),
        pytest.param("maskless", 1, "vision", "none", id="untagged_sound_vision_control"),
        pytest.param("maskless", 1, "none", "none", id="untagged_plain_sound_maskless"),
        pytest.param("maskless", 1, "none", "all", id="tagged_single_camera_sound_is_refused"),
        pytest.param("maskless", 2, "none", "all", id="tagged_multiview_sound_is_refused"),
        pytest.param("maskless", 2, "none", "sound_sample_ordinary", id="ordinary_sound_beside_a_rig"),
    ],
)
def test_multiview_sound_routing_uses_camera_metadata(
    backend: BackendPreference,
    num_views: int,
    control_stream: str,
    layout: str,
) -> None:
    """A standard batch can pack sound and actions from different single-camera samples.

    The sound stream belongs to the first sample and any action stream to the second.
    Every pack takes multiview attention. A sample without sensor layout -- every sample of an
    untagged pack, or one a tagged pack's per-sample flags name -- is one single-view item over
    its GEN split, sound included, which attends as two-way attention does. Sound in a sample
    described by its layout has no place in the mask and is refused. The Flex backends read the
    same items; the real-pack Flex tests check the mask they build from them.
    """
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, _multiview_sensor_mask_items

    if control_stream == "vision":
        pack = _mask_items_pack(num_views=num_views, with_lidar=False)
        pack.sample_lens = [4 * num_views]
    else:
        pack = _mask_items_partly_posed_action_pack(num_views=num_views)
        if control_stream == "none":
            pack.action = None
            pack.num_action_items_per_sample = None
            pack.num_views_per_action_item = None
            pack.sample_lens = [2 * num_views, 2 * num_views]
    if layout == "none":
        # Ordinary single-view streams do not carry per-camera view metadata.
        pack.num_views_per_vision_item = None
        pack.num_views_per_action_item = None
    elif layout == "sound_sample_ordinary":
        # The sound sample brought no layout of its own; the view counts it carries are the pack's.
        pack.sample_has_sensor_layout = [False, True]
    pack.sound = ModalityData(
        tokens=[torch.zeros(1, 3)],  # list[[C,T_sound]]
        token_shapes=[(3, 1, 1)],
        condition_mask=[torch.zeros(3)],  # list[[T_sound]]
        seconds_per_frame=[1.0],
    )
    pack.sample_lens[0] += 3
    pack.modality_sample_ids["sound"] = [0]
    # Each sample is a one-token caption, then its one GEN split. A pack with no text at all keeps
    # two-way attention instead (test_text_free_pack_without_layout_keeps_two_way_attention).
    gen_lens = list(pack.sample_lens)
    pack.split_lens = [length for gen_len in gen_lens for length in (1, gen_len)]
    pack.attn_modes = ["causal", "full"] * len(gen_lens)
    pack.sample_lens = [1 + gen_len for gen_len in gen_lens]
    network = SimpleNamespace(
        multiview_backend=backend,
        _multiview_sensor_mask_items=_multiview_sensor_mask_items,
        natten_parameter_list=None,
        config=SimpleNamespace(
            multiview_attention_config=MultiviewAttentionConfig(
                backend=backend,
                mask=MultiviewAttentionMaskConfig(
                    attention_scope="decomposed",
                ),
            )
        ),
    )
    attention_meta = SimpleNamespace(multiview_maskless=None, flex_block_mask=None)
    full_only_seq = torch.zeros(sum(gen_lens), 1)  # [N_gen,1]
    refused = layout == "all"
    expected = (
        pytest.raises(ValueError, match="sound in samples with camera/LiDAR/radar layout")
        if refused
        else contextlib.nullcontext()
    )

    with expected:
        Cosmos3VFMNetwork._prepare_multiview_attention(
            cast(Cosmos3VFMNetwork, network),
            pack,
            cast(SequencePack, {"full_only_seq": full_only_seq}),
            cast(SplitInfo, attention_meta),
        )

    if refused:
        return
    plan = attention_meta.multiview_maskless
    assert plan is not None
    if layout == "sound_sample_ordinary":
        # The sound sample is one whole-sample item; the rig beside it keeps its camera item.
        assert pack.vision is not None
        assert plan.token_shapes == ((1, gen_lens[0], 1), pack.vision.token_shapes[1])
        assert plan.num_views == (1, num_views)
    else:
        # Without layout metadata each sample is one single-view item spanning its GEN split.
        assert plan.token_shapes == tuple((1, length, 1) for length in gen_lens)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize(
    "num_views,with_action,with_view_metadata",
    [
        # Metadata marks the multiview pathway even when every item has just one view.
        pytest.param(1, False, True, id="single_camera"),
        pytest.param(1, True, True, id="single_camera_action_reads_vision"),
        pytest.param(2, True, True, id="multiview"),
        pytest.param(1, True, False, id="untagged_action_is_single_view_items"),
    ],
)
def test_multiview_routing_uses_camera_metadata(
    num_views: int,
    with_action: bool,
    with_view_metadata: bool,
) -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, _multiview_sensor_mask_items

    pack = _mask_items_partly_posed_action_pack(num_views=num_views)
    if not with_action:
        pack.action = None
        pack.num_views_per_action_item = None
        pack.num_action_items_per_sample = None
        pack.sample_lens = [2 * num_views, 2 * num_views]
    if not with_view_metadata:
        pack.num_views_per_vision_item = None
        pack.num_views_per_action_item = None
    # Each sample is a one-token caption, then its one GEN split. A pack with no text at all keeps
    # two-way attention instead (test_text_free_pack_without_layout_keeps_two_way_attention).
    gen_lens = list(pack.sample_lens)
    pack.split_lens = [length for gen_len in gen_lens for length in (1, gen_len)]
    pack.attn_modes = ["causal", "full"] * len(gen_lens)
    pack.sample_lens = [1 + gen_len for gen_len in gen_lens]
    network = SimpleNamespace(
        multiview_backend="maskless",
        _multiview_sensor_mask_items=_multiview_sensor_mask_items,
        natten_parameter_list=None,
        config=SimpleNamespace(
            multiview_attention_config=MultiviewAttentionConfig(
                backend="maskless",
                mask=MultiviewAttentionMaskConfig(
                    attention_scope="decomposed",
                ),
            )
        ),
    )
    num_gen_tokens = sum(
        math.prod(token_shape)
        for modality in (pack.vision, pack.action)
        if modality is not None
        for token_shape in modality.token_shapes
    )
    attention_meta = SimpleNamespace(multiview_maskless=None, flex_block_mask=None)
    full_only_seq = torch.zeros(num_gen_tokens, 1)  # [N_gen,1]

    Cosmos3VFMNetwork._prepare_multiview_attention(
        cast(Cosmos3VFMNetwork, network),
        pack,
        cast(SequencePack, {"full_only_seq": full_only_seq}),
        cast(SplitInfo, attention_meta),
    )

    # Every pack of a multiview run takes multiview attention.
    plan = attention_meta.multiview_maskless
    assert plan is not None
    if with_view_metadata:
        if with_action:
            assert plan.is_control[-1]
    else:
        # Without layout metadata each sample is one single-view item spanning its GEN split.
        assert plan.token_shapes == tuple((1, length, 1) for length in gen_lens)
        assert not any(plan.is_control)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("flag", ["sensor_attends_action", "action_attends_action", "action_attends_sensor"])
def test_cross_view_action_flags_need_a_known_action_clock(flag: str) -> None:
    pack = _mask_items_partly_posed_action_pack(num_views=2)
    with pytest.raises(ValueError, match="carries no action fps"):
        _multiview_maskless_geometry_for_test(
            pack,
            cross_view=CrossViewAttentionMaskConfig(temporal_window_bounds=(-0.67, 0.67), **{flag: True}),
        )


def _clocked_partly_posed_action_pack(action_rows_per_view: int = 3) -> PackedSequence:
    """``_mask_items_partly_posed_action_pack`` on real clocks: 7.5 Hz latents, a 30 fps action row each."""
    pack = _mask_items_partly_posed_action_pack(num_views=2, action_rows_per_view=action_rows_per_view)
    assert pack.vision is not None and pack.action is not None
    pack.vision.seconds_per_frame = [4 / 30, 4 / 30]
    pack.vision.seconds_per_frame_known = [True, True]
    pack.action.seconds_per_frame = [1 / 30]
    pack.action.seconds_per_frame_known = [True]
    return pack


def _cross_view_action_mask_items(packed_seq: PackedSequence) -> list[list[SensorMaskItem]]:
    """The items the network builds with either cross-view action flag on."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    return _multiview_sensor_mask_items(packed_seq, cross_view_action=True)


@pytest.mark.L0
@torch.no_grad()
def test_cross_view_action_items_are_marked_and_start_at_video_frame_one() -> None:
    items = _cross_view_action_mask_items(_clocked_partly_posed_action_pack())

    assert [[item.cross_view_action for item in sample] for sample in items] == [[False], [False, True]]
    assert [[item.frame_offset for item in sample] for sample in items] == [[0], [0, 1]]


@pytest.mark.L0
@torch.no_grad()
def test_cross_view_action_items_need_a_known_action_clock() -> None:
    with pytest.raises(ValueError, match="carries no action fps"):
        _cross_view_action_mask_items(_mask_items_partly_posed_action_pack(num_views=2))


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize(
    ("window", "include_first_frame"),
    [
        pytest.param(None, False, id="instants"),
        pytest.param((-0.04, 0.04), False, id="one_video_frame"),
        pytest.param((-0.04, 0.04), True, id="one_video_frame_first_frame"),
        pytest.param((-0.2, 0.0), False, id="past_only"),
        pytest.param((-0.67, 0.67), True, id="production_window"),
    ],
)
@pytest.mark.parametrize(
    ("sensor_attends", "action_attends", "action_sensor"),
    [
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_flex_cross_view_action_rules_match_the_maskless_folds(
    window: tuple[float, float] | None,
    include_first_frame: bool,
    sensor_attends: bool,
    action_attends: bool,
    action_sensor: bool,
) -> None:
    """The Flex mask admits exactly the cross-view pairs the maskless folds build, under any action rule.

    Both read the same items: the action item marked and timed from video frame 1. Without a
    window the folds bucket a 30 fps action row into the 7.5 Hz latent instant it falls in, which
    the mask reproduces through ``cross_view_instant``; with one, both compare capture times.
    Six rows per view span both latent instants, and row 3 lands in the second only because it
    is timed from frame 1, so an instant that dropped that offset could not match.
    """
    rows_per_view = 6
    pack = _clocked_partly_posed_action_pack(action_rows_per_view=rows_per_view)
    items = _cross_view_action_mask_items(pack)
    vision = slice(4, 8)  # sample 1's two views of two latent frames
    action_start = vision.stop  # then its action rows, every one to the end of the pack
    plan = _multiview_maskless_geometry_for_test(
        pack,
        sensor_mask_items=items,
        cross_view=CrossViewAttentionMaskConfig(
            temporal_window_bounds=window,
            attends_first_frame=include_first_frame,
            sensor_attends_action=sensor_attends,
            action_attends_action=action_attends,
            action_attends_sensor=action_sensor,
        ),
    )
    metadata = build_multiview_flex_metadata(
        gen_seq_len=plan.num_gen_tokens,
        full_q_offsets=torch.tensor([0, vision.start, action_start + 2 * rows_per_view], dtype=torch.int32),
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=window,
        sensor_mask_items=items,
        caption_mask_items=None,
        device=torch.device("cpu"),
        includes_first_frame=include_first_frame,
        sensor_attends_cross_view_action=sensor_attends,
        action_attends_cross_view_action=action_attends,
        action_attends_cross_view_sensor=action_sensor,
    )
    flex_mask = _mask_mod_to_dense(metadata)  # [N_gen,N_gen]
    same_view = (metadata.sample_id[:, None] == metadata.sample_id[None, :]) & (
        metadata.view_id[:, None] == metadata.view_id[None, :]
    )  # [N_gen,N_gen]
    cross = _cross_view_counts(plan)  # [N_gen,N_gen]

    assert int(cross.max()) <= 1, "A query keys each token at most once per pass."
    assert torch.equal(flex_mask & ~same_view, cross.bool())
    # The flags are what reach sample 1's action rows.
    cross_view_pairs = flex_mask & ~same_view  # [N_gen,N_gen]
    assert bool(cross_view_pairs[vision, action_start:].any()) == sensor_attends
    assert bool(cross_view_pairs[action_start:, action_start:].any()) == action_attends
    # Only action_attends_sensor lets an action query reach another view's vision.
    assert bool(cross_view_pairs[action_start:, vision].any()) == action_sensor
    # With one varlen segment per same-view group, the whole fold is the mask, own view included.
    same = torch.zeros_like(flex_mask)
    assert plan.same_view_offsets is not None
    q = torch.arange(plan.num_gen_tokens)
    same_gather = plan.same_view_gather if plan.same_view_gather is not None else q
    for start, end in zip(plan.same_view_offsets[:-1], plan.same_view_offsets[1:]):
        group = same_gather[int(start) : int(end)]
        same[group[:, None], group] = True
    assert torch.equal(same | cross.bool(), flex_mask)


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("include_first_frame", [False, True])
@pytest.mark.parametrize(("attends_action", "action_attends_action"), [(True, False), (False, True), (True, True)])
def test_cross_view_action_tokens_join_other_views_by_capture_time(
    include_first_frame: bool, attends_action: bool, action_attends_action: bool
) -> None:
    """Action rows join the cross-view pass by capture time, from video frame 1, under either flag.

    ``attends_action`` makes them keys of the other views' camera queries; ``action_attends_action``
    makes them queries keyed by the other views' action rows alone. Neither changes what a camera
    query reads of vision, and an action query never reads vision. No action row sits at capture
    time 0, so the first-frame rule adds the other views' vision frame 0 alone and no action row.
    """
    pack = _mask_items_partly_posed_action_pack(num_views=2)
    # Latent frames 4 video frames apart at 30 fps; one action row per video frame.
    assert pack.vision is not None and pack.action is not None
    pack.vision.seconds_per_frame = [4 / 30, 4 / 30]
    pack.vision.seconds_per_frame_known = [True, True]
    pack.action.seconds_per_frame = [1 / 30]
    pack.action.seconds_per_frame_known = [True]
    # A window just over one video frame: the latent frame at 0 s reaches action row 0 (video
    # frame 1), the one at 4/30 s reaches row 2 (video frame 3), and an action row reaches its
    # neighbouring rows.
    options = dict(
        cross_view=CrossViewAttentionMaskConfig(
            temporal_window_bounds=(-0.04, 0.04), attends_first_frame=include_first_frame
        ),
    )
    baseline = _cross_view_counts(_multiview_maskless_geometry_for_test(pack, **options))
    plan = _multiview_maskless_geometry_for_test(
        pack,
        cross_view=CrossViewAttentionMaskConfig(
            temporal_window_bounds=(-0.04, 0.04),
            attends_first_frame=include_first_frame,
            sensor_attends_action=attends_action,
            action_attends_action=action_attends_action,
        ),
    )
    cross = _cross_view_counts(plan)

    assert plan.is_control == (False, False, True)
    assert int(cross.max()) <= 1, "A query keys each token at most once per pass."
    # Sample 1 packs vision view 0 at 4:6, view 1 at 6:8, then action rows view 0 at 8:11 and
    # view 1 at 11:14.
    assert torch.equal(cross[:, :8], baseline[:, :8]), "Vision keys are unchanged."
    vision_to_action = torch.zeros((8, 6), dtype=torch.int64)
    if attends_action:
        vision_to_action[4, 3] = vision_to_action[5, 5] = vision_to_action[6, 0] = vision_to_action[7, 2] = 1
    assert torch.equal(cross[:8, 8:], vision_to_action)
    rows = torch.arange(3)
    near = ((rows[:, None] - rows[None, :]).abs() <= 1).long()  # [3,3], rows within one video frame
    action_to_action = torch.zeros((6, 6), dtype=torch.int64)
    if action_attends_action:
        action_to_action[:3, 3:] = action_to_action[3:, :3] = near
    assert torch.equal(cross[8:, 8:], action_to_action)
    assert not cross[8:, :8].any(), "Action queries never key vision in the cross-view pass."


def _cross_view_counts(plan) -> torch.Tensor:  # [N_gen,N_gen]
    cross = torch.zeros((plan.num_gen_tokens, plan.num_gen_tokens), dtype=torch.int64)
    for partition in plan.cross_view_partitions:
        for qs, qe, ks, ke in zip(
            partition.query_offsets[:-1],
            partition.query_offsets[1:],
            partition.key_offsets[:-1],
            partition.key_offsets[1:],
            strict=True,
        ):
            queries = partition.query_indices[int(qs) : int(qe)]
            keys = partition.key_indices[int(ks) : int(ke)]
            cross[queries[:, None], keys] += 1
    return cross


@pytest.mark.L0
@torch.no_grad()
@pytest.mark.parametrize("sensor", ["lidar", "radar"])
def test_multiview_routing_uses_range_sensor_metadata_without_camera_metadata(sensor: str) -> None:
    """Either range sensor's item counts opt the pack into multiview attention on their own."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, _multiview_sensor_mask_items

    stream = _lidar_stream([(3, 1, 1)])
    pack = PackedSequence(
        sample_lens=[3],
        lidar=stream if sensor == "lidar" else None,
        radar=stream if sensor == "radar" else None,
        num_lidar_items_per_sample=[1] if sensor == "lidar" else None,
        num_radar_items_per_sample=[1] if sensor == "radar" else None,
    )
    network = SimpleNamespace(
        multiview_backend="maskless",
        _multiview_sensor_mask_items=_multiview_sensor_mask_items,
        natten_parameter_list=None,
        config=SimpleNamespace(
            multiview_attention_config=MultiviewAttentionConfig(
                backend="maskless",
                mask=MultiviewAttentionMaskConfig(attention_scope="decomposed"),
            )
        ),
    )
    attention_meta = SimpleNamespace(multiview_maskless=None)
    full_only_seq = torch.zeros(3, 1)  # [N_gen,1]

    Cosmos3VFMNetwork._prepare_multiview_attention(
        cast(Cosmos3VFMNetwork, network),
        pack,
        cast(SequencePack, {"full_only_seq": full_only_seq}),
        cast(SplitInfo, attention_meta),
    )

    assert attention_meta.multiview_maskless is not None
    assert attention_meta.multiview_maskless.num_views == (1,)
    assert attention_meta.multiview_maskless.token_shapes == ((3, 1, 1),)


@pytest.mark.L0
@torch.no_grad()
def test_maskless_single_camera_transfer_pack_preserves_control_visibility() -> None:
    """A camera item conditioning the next one is a control even without an action stream."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, _multiview_sensor_mask_items

    pack = _multiview_maskless_pack(
        sample_lens=[2],
        vision=ModalityData(
            tokens=[torch.zeros(1), torch.zeros(1)],  # list[[1]]
            token_shapes=[(6, 2, 3), (6, 2, 3)],
            condition_mask=[torch.ones(6), torch.zeros(6)],  # list[[T]]
            seconds_per_frame=[1.0, 1.0],
        ),
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[1, 1],
    )
    network = SimpleNamespace(
        multiview_backend="maskless",
        _multiview_sensor_mask_items=_multiview_sensor_mask_items,
        natten_parameter_list=None,
        config=SimpleNamespace(
            multiview_attention_config=MultiviewAttentionConfig(
                backend="maskless",
                mask=MultiviewAttentionMaskConfig(
                    attention_scope="decomposed",
                ),
            )
        ),
    )
    attention_meta = SimpleNamespace(multiview_maskless=None)
    full_only_seq = torch.zeros(2 * 6 * 2 * 3, 1)  # [N_gen,1]

    Cosmos3VFMNetwork._prepare_multiview_attention(
        cast(Cosmos3VFMNetwork, network),
        pack,
        cast(SequencePack, {"full_only_seq": full_only_seq}),
        cast(SplitInfo, attention_meta),
    )

    assert attention_meta.multiview_maskless is not None
    assert attention_meta.multiview_maskless.is_control == (True, False)


@pytest.mark.L0
def test_multiview_maskless_geometry_rejects_action_without_a_target_vision_item() -> None:
    pack = _mask_items_partly_posed_action_pack(num_views=2, num_action_items_per_sample=(1, 0))
    pack.num_vision_items_per_sample = [0, 2]

    with pytest.raises(ValueError, match="action control needs exactly one target vision item"):
        _multiview_maskless_geometry_for_test(pack)


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_refuses_three_items_on_one_stream() -> None:
    """More than one control on a stream is the weighted multi-control layout, not this path."""
    three = ModalityData(
        tokens=[torch.zeros(1)] * 3,  # list[[1]]
        token_shapes=[(6, 2, 3)] * 3,
        condition_mask=[torch.ones(6)] * 3,  # list[[T]]
        seconds_per_frame=[1.0] * 3,
    )
    pack = _multiview_maskless_pack(vision=three, num_vision_items_per_sample=[3], num_views_per_vision_item=[3, 3, 3])

    with pytest.raises(ValueError, match="per-sample item counts"):
        _multiview_maskless_geometry_for_test(pack)


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_takes_per_view_captions() -> None:
    """A camera view reads its own caption; a range clip reads every caption of its sample.

    The gen->und pass borrows the same-view partition for its queries, so a key set per view is
    expressible where a key set per token would not be. The plan records which captions each
    group reads as one contiguous run, in that partition's order.
    """
    pack = _multiview_maskless_pack(
        vision=ModalityData(
            tokens=[torch.zeros(1)],  # list[[1]]
            token_shapes=[(2, 1, 1)],
            condition_mask=[torch.ones(2)],  # list[[T]]
            seconds_per_frame=[1.0],
        ),
        num_views_per_vision_item=[2],
        lidar=_lidar_stream([(3, 1, 1)]),
        num_lidar_items_per_sample=[1],
    )
    pack.text_caption_lens = [[4, 3]]
    pack.text_caption_view_ids = [[0, 1]]

    plan = _multiview_maskless_geometry_for_test(pack)

    assert plan is not None
    assert plan.caption_gather is not None
    # Camera view 0 reads caption 0 (4 tokens), view 1 reads caption 1 (3), and the range item
    # -- on its own view axis -- reads both (7).
    assert torch.diff(plan.caption_offsets).tolist() == [4, 3, 7]
    assert plan.caption_gather.tolist() == [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6]


@pytest.mark.L0
@torch.no_grad()
def test_multiview_maskless_geometry_leaves_a_single_caption_on_the_per_sample_pass() -> None:
    """One caption per sample needs no per-view keys, so nothing is replicated for it."""
    plan = _multiview_maskless_geometry_for_test(_multiview_maskless_pack())

    assert plan is not None
    assert plan.caption_gather is None


def _multiview_maskless_network(
    *, maskless_attention: bool, multiview: bool = True, radar_visible_cameras: dict[str, list[str]] | None = None
) -> Any:
    """The smallest network that resolves the multiview attention config, and nothing else."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig

    text_config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        num_hidden_layers=1,
    )
    language_model = torch.nn.Module()
    language_model.config = text_config
    config = Cosmos3VFMNetworkConfig(
        vlm_config=text_config,
        latent_channel_size=4,
        latent_patch_size=1,
        max_latent_h=1,
        max_latent_w=1,
        max_latent_t=1,
        joint_attn_implementation="multiview" if multiview else "two_way",
        multiview_attention_config=MultiviewAttentionConfig(
            backend="maskless" if maskless_attention else "flex_triton",
            mask=MultiviewAttentionMaskConfig(
                attention_scope="decomposed", radar_visible_cameras=radar_visible_cameras
            ),
        ),
    )
    return Cosmos3VFMNetwork(language_model, config)


@pytest.mark.L0
@pytest.mark.CPU
def test_network_preserves_configured_radar_visibility_through_meta_initialization() -> None:
    with torch.device("meta"):
        network = _multiview_maskless_network(
            maskless_attention=False, radar_visible_cameras={"front_radar_ars620": ["camera_front_wide_120fov"]}
        )
    network.to_empty(device="cpu")
    visibility = network.radar_camera_visibility
    assert visibility.dtype == torch.bool
    assert visibility[0, [0, 3, -1]].tolist() == [True, False, False]  # front wide, rear tele, non-rig
    assert "radar_camera_visibility" not in network.state_dict()


@pytest.mark.L0
@pytest.mark.parametrize("with_view_metadata", [False, True])
def test_multiview_attention_serves_every_pack_from_pack_metadata(with_view_metadata: bool) -> None:
    """Every pack of a multiview run takes multiview attention; layout metadata says how it is described.

    With metadata the camera item is described as itself; without it the sample is one single-view
    item covering its GEN split, which the folds serve as a single same-view group.
    """
    network = _multiview_maskless_network(maskless_attention=True)
    pack = _multiview_maskless_pack(
        num_vision_items_per_sample=None,
        num_views_per_vision_item=[1] if with_view_metadata else None,
        sample_lens=[3 + 6 * 2 * 3],
        split_lens=[3, 6 * 2 * 3],
        attn_modes=["causal", "full"],
    )
    assert pack.vision is not None
    pack.vision.seconds_per_frame = [0.2]
    attention_meta = SimpleNamespace(multiview_maskless=None)
    full_sequence = torch.zeros(6 * 2 * 3, 1)  # [N_gen,D]

    network._prepare_multiview_attention(
        pack,
        cast(SequencePack, {"full_only_seq": full_sequence}),
        cast(SplitInfo, attention_meta),
    )

    plan = attention_meta.multiview_maskless
    assert plan is not None
    assert plan.num_views == (1,)
    assert plan.token_shapes == (((6, 2, 3),) if with_view_metadata else ((1, 6 * 2 * 3, 1),))


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("maskless_attention", [True, False], ids=["maskless", "flex"])
def test_text_free_pack_without_layout_keeps_two_way_attention(maskless_attention: bool) -> None:
    """The caption-free unconditional pass of ``skip_text_tokens_for_cfg`` keeps two-way attention.

    Its pack has no UND split at all, so the Flex mask would have no UND samples to key the GEN rows
    against; the network leaves the pack to two-way attention, which its single-view items equal.
    """
    network = _multiview_maskless_network(maskless_attention=maskless_attention)
    pack = _multiview_maskless_pack(
        num_vision_items_per_sample=None,
        num_views_per_vision_item=None,
        sample_lens=[6 * 2 * 3],
        split_lens=[6 * 2 * 3],
        attn_modes=["full"],
        text_caption_lens=[],
        text_caption_view_ids=[],
    )
    attention_meta = SimpleNamespace(multiview_maskless=None, flex_block_mask=None)

    network._prepare_multiview_attention(
        pack,
        cast(SequencePack, {"full_only_seq": torch.zeros(6 * 2 * 3, 1)}),  # [N_gen,D]
        cast(SplitInfo, attention_meta),
    )

    assert attention_meta.multiview_maskless is None
    assert attention_meta.flex_block_mask is None


@pytest.mark.L0
@pytest.mark.CPU
def test_maskless_serves_a_pack_without_layout_under_an_exported_config() -> None:
    """An exported checkpoint's multiview config arrives as a ``DictConfig``; a pack without layout still plans.

    The rewrite leaves the pack no action items for the config's cross-view action rules to mark, so the saved
    config is read as it is and left unchanged.
    """
    network = _multiview_maskless_network(maskless_attention=True)
    saved = attrs.asdict(network.config.multiview_attention_config)
    saved["mask"]["cross_view"]["sensor_attends_action"] = True
    network.config.multiview_attention_config = OmegaConf.create(saved)
    pack = _multiview_maskless_pack(
        num_vision_items_per_sample=None,
        num_views_per_vision_item=None,
        sample_lens=[3 + 6 * 2 * 3],
        split_lens=[3, 6 * 2 * 3],
        attn_modes=["causal", "full"],
    )
    assert pack.vision is not None
    pack.vision.seconds_per_frame = [0.2]
    attention_meta = SimpleNamespace(multiview_maskless=None)

    network._prepare_multiview_attention(
        pack,
        cast(SequencePack, {"full_only_seq": torch.zeros(6 * 2 * 3, 1)}),  # [N_gen,D]
        cast(SplitInfo, attention_meta),
    )

    plan = attention_meta.multiview_maskless
    assert plan is not None
    assert plan.token_shapes == ((1, 6 * 2 * 3, 1),)
    assert not any(plan.is_control)
    assert network.config.multiview_attention_config.mask.cross_view.sensor_attends_action is True


@pytest.mark.L0
def test_sound_beside_a_camera_rig_is_refused() -> None:
    """Sound in a sample described by its layout -- here a multi-camera item -- has no place in the mask."""
    network = _multiview_maskless_network(maskless_attention=True)
    pack = _multiview_maskless_pack(
        sound=ModalityData(tokens=[torch.zeros(2)], token_shapes=[(2, 1, 1)]),  # tokens: list[[T]]
        sample_lens=[3 + 6 * 2 * 3 + 2],
        split_lens=[3, 6 * 2 * 3 + 2],
        attn_modes=["causal", "full"],
        modality_sample_ids={"sound": [0]},
    )

    with pytest.raises(ValueError, match="sound in samples with camera/LiDAR/radar layout"):
        network._prepare_multiview_attention(
            pack,
            cast(SequencePack, {"full_only_seq": torch.zeros(6 * 2 * 3 + 2, 1)}),
            cast(SplitInfo, SimpleNamespace(multiview_maskless=None)),
        )


def _camera_sound_flex_pack(
    *,
    und_lens: list[int],
    vision_shapes: list[tuple[int, int, int] | None],
    sound_tokens: list[int],
    num_views_per_vision_item: list[int] | None,
    sample_has_sensor_layout: list[bool] | None = None,
) -> PackedSequence:
    """One vision item per sample, optionally followed by sound tokens in the same GEN split.

    A ``None`` shape is a text-only sample, closed by the packer's empty ``"full"`` split.
    """
    gen_lens = [
        (math.prod(shape) if shape is not None else 0) + sound
        for shape, sound in zip(vision_shapes, sound_tokens, strict=True)
    ]
    sound_owners = [sample for sample, sound in enumerate(sound_tokens) if sound]
    item_shapes = [shape for shape in vision_shapes if shape is not None]
    return PackedSequence(
        sample_lens=[und + gen for und, gen in zip(und_lens, gen_lens, strict=True)],
        split_lens=[length for pair in zip(und_lens, gen_lens, strict=True) for length in pair],
        attn_modes=["causal", "full"] * len(und_lens),
        vision=ModalityData(
            tokens=[torch.zeros(1) for _ in item_shapes],  # list[[1]]
            token_shapes=item_shapes,
            condition_mask=[torch.zeros(shape[0]) for shape in item_shapes],  # list[[T]]
            seconds_per_frame=[0.25] * len(item_shapes),
        ),
        sound=(
            ModalityData(
                tokens=[torch.zeros(sound_tokens[sample]) for sample in sound_owners],  # list[[T]]
                token_shapes=[(sound_tokens[sample], 1, 1) for sample in sound_owners],
            )
            if sound_owners
            else None
        ),
        num_vision_items_per_sample=[int(shape is not None) for shape in vision_shapes],
        num_views_per_vision_item=num_views_per_vision_item,
        text_caption_lens=[[und] for und in und_lens],
        text_caption_view_ids=[[-1] for _ in und_lens],
        modality_sample_ids={"sound": sound_owners},
        sample_has_sensor_layout=sample_has_sensor_layout,
    )


def _network_flex_visibility(packed_seq: PackedSequence) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The token visibility the network's Flex multiview mask encodes for ``packed_seq``.

    Returns ``(mask [N_gen_padded, N_und_padded + N_gen_padded], full_offsets, causal_offsets)``.
    """
    network = _multiview_maskless_network(maskless_attention=False)
    backend = network.flex_backend
    assert backend is not None
    und_indexes: list[int] = []
    gen_indexes: list[int] = []
    start = 0
    for split_len, mode in zip(packed_seq.split_lens, packed_seq.attn_modes, strict=True):
        (und_indexes if mode == "causal" else gen_indexes).extend(range(start, start + split_len))
        start += split_len
    input_pack = build_packed_sequence(
        "two_way",
        packed_sequence=torch.zeros(start, 1, 4),  # [N,H,D]
        attn_modes=packed_seq.attn_modes,
        split_lens=packed_seq.split_lens,
        sample_lens=packed_seq.sample_lens,
        packed_und_token_indexes=cast(torch.LongTensor, torch.tensor(und_indexes, dtype=torch.long)),
        packed_gen_token_indexes=cast(torch.LongTensor, torch.tensor(gen_indexes, dtype=torch.long)),
        num_heads=1,
        head_dim=4,
        num_layers=1,
        full_seq_alignment=backend.full_seq_alignment,
        causal_seq_alignment=backend.causal_seq_alignment,
        text_caption_lens=packed_seq.text_caption_lens,
    )[0]
    attention_meta = SimpleNamespace()
    network._prepare_multiview_attention(packed_seq, input_pack, cast(SplitInfo, attention_meta))
    _, full_offsets = get_full_only_seq(input_pack)
    _, causal_offsets = get_causal_seq(input_pack)
    return _effective_token_mask(attention_meta.flex_block_mask), full_offsets.cpu(), causal_offsets.cpu()


def _two_way_visibility(full_offsets: torch.Tensor, causal_offsets: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Two-way attention's GEN rows: every GEN query reads its own sample's UND and GEN tokens."""
    und_len = shape[1] - shape[0]
    gen_ids = _reference_stream_sample_ids(full_offsets, shape[0])  # [N_gen]
    key_ids = torch.cat((_reference_stream_sample_ids(causal_offsets, und_len), gen_ids))  # [N_und+N_gen]
    return gen_ids[:, None] == key_ids[None, :]  # [N_gen,N_und+N_gen]


def _real_keys(
    full_offsets: torch.Tensor, causal_offsets: torch.Tensor, shape: torch.Size, samples: int
) -> torch.Tensor:
    """Key columns holding real (unpadded) tokens, ``[N_und+N_gen]`` bool."""
    und_len = shape[1] - shape[0]
    keys = torch.zeros(shape[1], dtype=torch.bool)
    keys[: int(causal_offsets[samples])] = True
    keys[und_len : und_len + int(full_offsets[samples])] = True
    return keys


@pytest.mark.L0
def test_flex_multiview_mask_on_a_pack_without_layout_is_two_way_attention() -> None:
    """Ordinary video and video+sound samples in a Flex multiview run see exactly what two-way attention gives them."""
    pack = _camera_sound_flex_pack(
        und_lens=[5, 3, 4],
        vision_shapes=[(2, 2, 3), (3, 2, 2), (1, 2, 2)],
        sound_tokens=[4, 0, 3],
        num_views_per_vision_item=None,
    )

    mask, full_offsets, causal_offsets = _network_flex_visibility(pack)

    rows = int(full_offsets[3])
    keys = _real_keys(full_offsets, causal_offsets, mask.shape, 3)
    expected = _two_way_visibility(full_offsets, causal_offsets, mask.shape)
    assert torch.equal(mask[:rows][:, keys], expected[:rows][:, keys])


@pytest.mark.L0
def test_flex_multiview_mask_keeps_the_rig_rules_beside_a_whole_sound_sample() -> None:
    """A sound sample without layout in a layout pack attends two-way; the camera rig beside it keeps its own mask."""
    rig = dict(und_lens=[4], vision_shapes=[(6, 2, 2)], sound_tokens=[0], num_views_per_vision_item=[3])
    mixed = _camera_sound_flex_pack(
        und_lens=[4, 3],
        vision_shapes=[(6, 2, 2), (2, 2, 2)],
        sound_tokens=[0, 3],
        num_views_per_vision_item=[3, 1],
        sample_has_sensor_layout=[True, False],
    )

    mask, full_offsets, causal_offsets = _network_flex_visibility(mixed)
    rig_mask, rig_full_offsets, rig_causal_offsets = _network_flex_visibility(_camera_sound_flex_pack(**rig))

    und_len = mask.shape[1] - mask.shape[0]
    rig_und_len = rig_mask.shape[1] - rig_mask.shape[0]
    rig_rows, rig_und = int(full_offsets[1]), int(causal_offsets[1])
    assert (rig_rows, rig_und) == (int(rig_full_offsets[1]), int(rig_causal_offsets[1]))

    # The rig sample: identical to its mask in a pack of its own, and nothing of the sound sample.
    rig_keys = torch.cat((torch.arange(rig_und), und_len + torch.arange(rig_rows)))
    alone_keys = torch.cat((torch.arange(rig_und), rig_und_len + torch.arange(rig_rows)))
    assert torch.equal(mask[:rig_rows][:, rig_keys], rig_mask[:rig_rows][:, alone_keys])
    keys = _real_keys(full_offsets, causal_offsets, mask.shape, 2)
    assert int(mask[:rig_rows][:, keys].sum()) == int(mask[:rig_rows][:, rig_keys].sum())
    # The decomposed scope still withholds some cross-view pairs, so the comparison is not vacuous.
    assert not bool(mask[:rig_rows][:, und_len : und_len + rig_rows].all())

    # The sound sample: exactly two-way attention.
    rows = slice(rig_rows, int(full_offsets[2]))
    expected = _two_way_visibility(full_offsets, causal_offsets, mask.shape)
    assert torch.equal(mask[rows][:, keys], expected[rows][:, keys])


def _reference_video_beside_rig_pack(sample_has_sensor_layout: list[bool] | None) -> PackedSequence:
    """A 3-view rig sample, then a reference-to-video sample: two reference images and its target, one view each.

    Per-camera view counts are pack-wide, so the R2V sample's items carry one too.
    """
    shapes = [(6, 2, 2), (1, 2, 2), (1, 2, 2), (2, 2, 2)]
    und_lens = [4, 3]
    gen_lens = [6 * 2 * 2, 2 * 2 + 2 * 2 + 2 * 2 * 2]
    return PackedSequence(
        sample_lens=[und + gen for und, gen in zip(und_lens, gen_lens, strict=True)],
        split_lens=[und_lens[0], gen_lens[0], und_lens[1], gen_lens[1]],
        attn_modes=["causal", "full"] * 2,
        vision=ModalityData(
            tokens=[torch.zeros(1) for _ in shapes],  # list[[1]]
            token_shapes=shapes,
            condition_mask=[torch.zeros(6), torch.ones(1), torch.ones(1), torch.zeros(2)],  # list[[T]]
            seconds_per_frame=[0.25] * len(shapes),
        ),
        num_vision_items_per_sample=[1, 3],
        num_views_per_vision_item=[3, 1, 1, 1],
        text_caption_lens=[[und] for und in und_lens],
        text_caption_view_ids=[[-1] for _ in und_lens],
        modality_sample_ids={"vision": [0, 1, 1, 1]},
        sample_has_sensor_layout=sample_has_sensor_layout,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_reference_video_beside_a_rig_needs_its_sample_layout_flags() -> None:
    """Read item by item, the R2V sample's three vision items are an image-editing layout the rig rules refuse."""
    with pytest.raises(ValueError, match="must be 0, 1 or 2"):
        _network_flex_visibility(_reference_video_beside_rig_pack(None))


@pytest.mark.L0
@pytest.mark.CPU
def test_flex_multiview_mask_keeps_the_rig_rules_beside_a_reference_video_sample() -> None:
    """A sample without sensor layout attends two-way beside a rig, which keeps exactly its own mask."""
    mask, full_offsets, causal_offsets = _network_flex_visibility(_reference_video_beside_rig_pack([True, False]))
    rig_mask, rig_full_offsets, rig_causal_offsets = _network_flex_visibility(
        _camera_sound_flex_pack(
            und_lens=[4], vision_shapes=[(6, 2, 2)], sound_tokens=[0], num_views_per_vision_item=[3]
        )
    )

    und_len = mask.shape[1] - mask.shape[0]
    rig_und_len = rig_mask.shape[1] - rig_mask.shape[0]
    rig_rows, rig_und = int(full_offsets[1]), int(causal_offsets[1])
    assert (rig_rows, rig_und) == (int(rig_full_offsets[1]), int(rig_causal_offsets[1]))

    # The rig sample: identical to its mask in a pack of its own, and nothing of the R2V sample.
    rig_keys = torch.cat((torch.arange(rig_und), und_len + torch.arange(rig_rows)))
    alone_keys = torch.cat((torch.arange(rig_und), rig_und_len + torch.arange(rig_rows)))
    assert torch.equal(mask[:rig_rows][:, rig_keys], rig_mask[:rig_rows][:, alone_keys])
    keys = _real_keys(full_offsets, causal_offsets, mask.shape, 2)
    assert int(mask[:rig_rows][:, keys].sum()) == int(mask[:rig_rows][:, rig_keys].sum())
    # The decomposed scope still withholds some cross-view pairs, so the comparison is not vacuous.
    assert not bool(mask[:rig_rows][:, und_len : und_len + rig_rows].all())

    # The R2V sample: exactly two-way attention, references and target alike.
    rows = slice(rig_rows, int(full_offsets[2]))
    expected = _two_way_visibility(full_offsets, causal_offsets, mask.shape)
    assert torch.equal(mask[rows][:, keys], expected[rows][:, keys])


@pytest.mark.L0
@pytest.mark.CPU
def test_maskless_describes_a_sample_without_layout_as_one_whole_item() -> None:
    """The maskless folds read the same rewritten items: the rig keeps its item, the R2V sample is one item."""
    network = _multiview_maskless_network(maskless_attention=True)
    pack = _reference_video_beside_rig_pack([True, False])
    attention_meta = SimpleNamespace(multiview_maskless=None)

    network._prepare_multiview_attention(
        pack,
        cast(SequencePack, {"full_only_seq": torch.zeros(6 * 2 * 2 + 16, 1)}),  # [N_gen,D]
        cast(SplitInfo, attention_meta),
    )

    plan = attention_meta.multiview_maskless
    assert plan is not None
    assert plan.token_shapes == ((6, 2, 2), (1, 16, 1))
    assert plan.num_views == (3, 1)
    # The pack itself is not rewritten.
    assert pack.num_vision_items_per_sample == [1, 3]


@pytest.mark.L0
@pytest.mark.parametrize(
    ("with_layout", "message"),
    [(False, "Sample 1 is text-only"), (True, "at least one sensor item per sample")],
    ids=["whole_sample_items", "layout"],
)
def test_text_only_sample_in_a_multiview_pack_is_refused(with_layout: bool, message: str) -> None:
    """A text-only sample, closed by the packer's empty "full" split, generates nothing, so the pack is refused.

    Without layout metadata the split reader names it; with it, the layout validation's existing
    rule of one sensor item per sample refuses it first.
    """
    pack = _camera_sound_flex_pack(
        und_lens=[5, 3, 4],
        vision_shapes=[(2, 2, 3), None, (1, 2, 2)],
        sound_tokens=[0, 0, 0] if with_layout else [4, 0, 0],
        num_views_per_vision_item=[1, 1] if with_layout else None,
    )

    with pytest.raises(ValueError, match=message):
        _multiview_maskless_network(maskless_attention=True)._prepare_multiview_attention(
            pack,
            cast(SequencePack, {"full_only_seq": torch.zeros(20, 1)}),  # [N_gen,D]
            cast(SplitInfo, SimpleNamespace(multiview_maskless=None)),
        )


@pytest.mark.L0
def test_network_resolving_to_maskless_carries_no_mask_geometry() -> None:
    """ "maskless" builds no mask, so there is no block size or alignment to carry with it.

    The folds' partitions cover whatever padding the pack has, which is why nothing here
    imposes one -- see resolve_multiview_backend.
    """
    network = _multiview_maskless_network(maskless_attention=True)

    assert network.multiview_backend == "maskless"
    assert network.flex_backend is None


@pytest.mark.L0
def test_the_backend_is_not_read_off_the_ordinary_pathway() -> None:
    """``backend`` describes how multiview attention runs, never whether -- the pathway says that.

    So a config naming "maskless" on ``joint_attn_implementation="two_way"`` resolves no multiview
    attention at all rather than contradicting itself, which is what having one selector instead
    of two buys: there is no pair left to disagree.
    """
    network = _multiview_maskless_network(maskless_attention=True, multiview=False)

    assert network.multiview_backend is None
    assert network.flex_backend is None


@pytest.mark.L0
def test_mask_items_build_action_control_attention_by_view() -> None:
    """Vision tokens attend all vision views, and only same-view action controls."""
    items = _multiview_mask_items_for_test(_mask_items_action_pack(num_views=2))
    assert [item.is_control for item in items[0]] == [False, True]
    assert [item.num_views for item in items[0]] == [2, 2]

    metadata = _build_metadata(
        gen_seq_len=10,
        full_q_offsets=torch.tensor([0, 10], dtype=torch.int32),  # [2]
        sensor_mask_items=items,
        attention_scope="all_views",
        device=torch.device("cpu"),
    )
    m = _mask_mod_to_dense(metadata)  # [seq_len,seq_len]

    vision_v0f0 = 0
    vision_v1f0 = 2
    vision_v1f1 = 3
    action_v0_step0 = 4
    action_v1_step0 = 7
    action_v1_step2 = 9
    assert m[vision_v1f0, vision_v0f0], "all_views should keep cross-view vision attention"
    assert m[vision_v1f1, action_v1_step0], "vision should see same-view action control tokens"
    assert m[vision_v1f0, action_v1_step2], "a view's whole action stream is readable from each of its frames"
    assert not m[vision_v1f1, action_v0_step0], "vision must not see another view's action controls"


def _split_info_for_multi_control_test() -> attention.SplitInfo:
    return attention.SplitInfo(split_lens=[1, 1], attn_modes=["causal", "full"], sample_lens=[2], actual_len=2)


def _annotate_multi_control_ranges_for_test(
    attention_meta: attention.SplitInfo, packed_seq: PackedSequence, *, n_gen: int
) -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _annotate_multi_control_ranges

    _annotate_multi_control_ranges(attention_meta, packed_seq, n_gen=n_gen)


@pytest.mark.L0
def test_multi_control_range_annotation_ignores_single_control_weight() -> None:
    attention_meta = _split_info_for_multi_control_test()
    packed_seq = PackedSequence(vision_item_split_lens=[[3, 4]], control_weights=[[1.0]])

    _annotate_multi_control_ranges_for_test(attention_meta, packed_seq, n_gen=7)

    assert attention_meta.control_stream_token_ranges is None
    assert attention_meta.noisy_token_range is None
    assert attention_meta.control_weights is None


@pytest.mark.L0
def test_multi_control_range_annotation_sets_ranges_for_multiple_controls() -> None:
    attention_meta = _split_info_for_multi_control_test()
    packed_seq = PackedSequence(vision_item_split_lens=[[2, 3, 5]], control_weights=[[0.25, 0.75]])

    _annotate_multi_control_ranges_for_test(attention_meta, packed_seq, n_gen=10)

    assert attention_meta.control_stream_token_ranges == [(0, 2), (2, 5)]
    assert attention_meta.noisy_token_range == (5, 10)
    assert attention_meta.control_weights == [0.25, 0.75]


@pytest.mark.L0
def test_multi_control_range_annotation_rejects_inconsistent_token_count() -> None:
    attention_meta = _split_info_for_multi_control_test()
    packed_seq = PackedSequence(vision_item_split_lens=[[2, 3, 5]], control_weights=[[0.25, 0.75]])

    with pytest.raises(AssertionError, match="packing inconsistency"):
        _annotate_multi_control_ranges_for_test(attention_meta, packed_seq, n_gen=9)


def _multiview_caption_items_for_test(packed_seq: PackedSequence) -> list[list[CaptionMaskItem]] | None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_caption_mask_items

    return _multiview_caption_mask_items(packed_seq)


@pytest.mark.L0
def test_mask_items_mark_lidar_as_reading_every_caption() -> None:
    """A sweep is not one of the rig's cameras, so no caption is written for its view."""
    items = _multiview_mask_items_for_test(_mask_items_pack(num_views=2, with_lidar=True))

    # The sample reads [camera, camera, lidar, lidar], the order the packer lays down.
    assert [item.caption_access for item in items[0]] == ["camera", "camera", "all_captions", "all_captions"]


@pytest.mark.L0
def test_mask_items_cut_lidar_off_from_the_captions_when_asked() -> None:
    """``lidar_attends_captions=False`` marks only the LiDAR items."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    pack = _mask_items_pack(num_views=2, with_lidar=True)
    items = _multiview_sensor_mask_items(pack, lidar_attends_captions=False)[0]

    # The sweeps stop reading captions; the cameras stay cameras, which is what keeps the
    # per-view coverage check asking about their views and not the sweeps'.
    assert [item.caption_access for item in items] == ["camera", "camera", "no_captions", "no_captions"]


def _radar_mask_items_pack(*, with_ids: bool = True) -> PackedSequence:
    """Two samples: a 4-camera rig with a radar pair, then a 3-camera rig with none.

    Sample 0's rig is canonical cameras 0 (front wide), 3 (rear tele), 5 (cross left) and 8 (left
    fisheye); sample 1's is 2 (rear right), 6 (front tele) and 10 (rear fisheye). The pack carries
    the physical camera IDs used to look up radar visibility.
    """

    def stream(token_shapes: list[tuple[int, int, int]]) -> ModalityData:
        return ModalityData(
            tokens=[torch.zeros(1) for _ in token_shapes],  # list[[1]]
            token_shapes=token_shapes,
            condition_mask=[torch.ones(shape[0]) for shape in token_shapes],  # list[[T]]
            seconds_per_frame=[1.0 for _ in token_shapes],
        )

    sample_0_ids, sample_1_ids = torch.tensor([0, 3, 5, 8]), torch.tensor([2, 6, 10])  # [4], [3]
    view_ids = [sample_0_ids, sample_0_ids, sample_1_ids, sample_1_ids]
    return PackedSequence(
        sample_lens=[1, 1],
        vision=stream([(8, 1, 1), (8, 1, 1), (6, 1, 1), (6, 1, 1)]),
        num_vision_items_per_sample=[2, 2],
        num_views_per_vision_item=[4, 4, 3, 3],
        vision_view_ids=view_ids if with_ids else None,
        radar=stream([(5, 1, 1), (5, 1, 1)]),
        num_radar_items_per_sample=[2, 0],
    )


@pytest.mark.L0
def test_mask_items_hide_the_cameras_outside_radar_visible_cameras_per_sample() -> None:
    """Each sample's rig decides which of its views radar may see; samples without radar carry no mask-specific IDs."""
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    items = _multiview_sensor_mask_items(_radar_mask_items_pack(), radar_camera_rule=True)

    # Sample 0: both camera items hide only the rear tele; its radar items are radar.
    assert [item.camera_ids.tolist() if item.camera_ids is not None else None for item in items[0]] == [
        [0, 3, 5, 8]
    ] * 2 + [None] * 2
    assert [item.is_radar for item in items[0]] == [False, False, True, True]
    # Sample 1 carries no radar, so nothing is hidden there.
    assert [item.camera_ids for item in items[1]] == [None, None]
    # Without the rule no item carries mask-specific IDs, which leaves the mask exactly as before.
    unrestricted = _multiview_sensor_mask_items(_radar_mask_items_pack())
    assert all(item.camera_ids is None for sample in unrestricted for item in sample)


@pytest.mark.L0
def test_mask_items_refuse_the_radar_camera_rule_without_camera_ids() -> None:
    pytest.importorskip("transformers", reason="cosmos3_vfm_network requires the Cosmos3 network dependencies.")
    from cosmos_framework.model.mot.network import _multiview_sensor_mask_items

    with pytest.raises(ValueError, match="requires physical vision_view_ids"):
        _multiview_sensor_mask_items(_radar_mask_items_pack(with_ids=False), radar_camera_rule=True)


@pytest.mark.L0
def test_mask_items_let_lidar_attend_the_captions_by_default() -> None:
    """The default is the existing behaviour: every item reads its sample's captions."""
    items = _multiview_mask_items_for_test(_mask_items_pack(num_views=2, with_lidar=True))

    assert all(item.caption_access != "no_captions" for item in items[0])


@pytest.mark.L0
def test_caption_items_are_none_for_the_usual_single_caption_pack() -> None:
    """One caption per sample leaves the mask on its unrestricted gen->und pass."""
    pack = _mask_items_pack(num_views=2, with_lidar=False)
    pack.text_caption_lens = [[7]]
    pack.text_caption_view_ids = [[-1]]

    assert _multiview_caption_items_for_test(pack) is None


@pytest.mark.L0
def test_caption_items_carry_the_packed_caption_layout() -> None:
    """The packer's two parallel lists become the items the mask validates and stamps."""
    pack = _mask_items_pack(num_views=2, with_lidar=False)
    pack.text_caption_lens = [[4, 3]]
    pack.text_caption_view_ids = [[0, 1]]

    caption_items = _multiview_caption_items_for_test(pack)
    assert caption_items == [[CaptionMaskItem(view_id=0, num_tokens=4), CaptionMaskItem(view_id=1, num_tokens=3)]]


@pytest.mark.L0
def test_per_view_captions_end_to_end_from_a_packed_sequence() -> None:
    """Pack -> sensor items -> caption items -> metadata, the chain the network runs.

    Two cameras and a LiDAR sweep, one caption per camera: each camera reads its own caption,
    the sweep reads both, and no camera reads its neighbour's.
    """
    pack = _mask_items_pack(num_views=2, with_lidar=True)
    pack.text_caption_lens = [[4, 3]]
    pack.text_caption_view_ids = [[0, 1]]

    items = _multiview_mask_items_for_test(pack)
    caption_items = _multiview_caption_items_for_test(pack)
    num_gen = sum(item.num_tokens for item in items[0])
    num_und = 8  # 7 caption tokens plus one padding row

    metadata = _build_metadata(
        gen_seq_len=num_gen,
        full_q_offsets=torch.tensor([0, num_gen]),
        sensor_mask_items=items,
        caption_mask_items=caption_items,
        device=torch.device("cpu"),
        und_seq_len=num_und,
        causal_offsets=torch.tensor([0, 7]),
    )
    m = _mask_mod_to_dense(metadata)

    # GEN rows are the camera items (views 0 and 1) then the LiDAR items (view 2).
    view_id = metadata.view_id[num_und:]
    caption_0, caption_1 = slice(0, 4), slice(4, 7)
    for row in range(m.shape[0]):
        if view_id[row] == 0:
            assert m[row, caption_0].all() and not m[row, caption_1].any(), "view 0 keeps its own caption"
        elif view_id[row] == 1:
            assert m[row, caption_1].all() and not m[row, caption_0].any(), "view 1 keeps its own caption"
        elif view_id[row] == 2:
            assert m[row, 0:7].all(), "the LiDAR sweep reads every caption"


@pytest.mark.L0
def test_multi_control_range_annotation_rejects_per_view_captions() -> None:
    """Multi-control routing has no per-caption boundaries, so refuse the pack that needs them.

    Setting the ranges sends the pack to ``multi_control_two_way_attention``, which reads the
    per-sample causal offsets and never the per-caption ones. A per-view pack would run with
    every caption attending every other -- no error, no wrong-looking loss -- which is the
    failure per-view captions exist to prevent.
    """
    attention_meta = _split_info_for_multi_control_test()
    packed_seq = PackedSequence(
        vision_item_split_lens=[[2, 3, 5]],
        control_weights=[[0.25, 0.75]],
        text_caption_lens=[[3, 2]],
        text_caption_view_ids=[[0, 1]],
    )

    with pytest.raises(ValueError, match="per-view captions and multiple control streams"):
        _annotate_multi_control_ranges_for_test(attention_meta, packed_seq, n_gen=10)

    assert attention_meta.control_stream_token_ranges is None, "the pack must not be annotated"


@pytest.mark.L0
def test_multi_control_range_annotation_allows_a_single_caption_per_sample() -> None:
    """The guard keys on the per-view layout, not on the presence of caption bookkeeping."""
    attention_meta = _split_info_for_multi_control_test()
    packed_seq = PackedSequence(
        vision_item_split_lens=[[2, 3, 5]],
        control_weights=[[0.25, 0.75]],
        text_caption_lens=[[5]],
        text_caption_view_ids=[[-1]],
    )

    _annotate_multi_control_ranges_for_test(attention_meta, packed_seq, n_gen=10)

    assert attention_meta.control_stream_token_ranges == [(0, 2), (2, 5)]
