# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import dataclasses

import pytest
import torch

from cosmos_framework.configs.base.defaults.multiview_attention import AttentionScope, CaptionAccess
from cosmos_framework.model.mot.attention.multiview_mask import (
    CaptionMaskItem,
    FlexMetadata,
    SensorMaskItem,
    _multiview_mask_mod,
    build_flex_cudnn_mask,
    build_multiview_flex_metadata,
)


def _item(
    views: int,
    frames: int,
    spatial: int = 1,
    *,
    view_offset: int = 0,
    frame_offset: int = 2,
    seconds_per_frame: float = 1.0,
    control: bool = False,
    captions: CaptionAccess = "camera",
) -> SensorMaskItem:
    return SensorMaskItem(
        token_shape=(views * frames, 1, spatial),
        condition_mask=torch.zeros(views * frames, dtype=torch.bool),  # [V*T]
        num_views=views,
        view_offset=view_offset,
        is_control=control,
        seconds_per_frame=seconds_per_frame,
        caption_access=captions,
        frame_offset=frame_offset,
    )


def _ragged_metadata(
    scope: AttentionScope = "decomposed",
    *,
    anchor: bool = False,
    first_sample_frame_offset: int = 0,
) -> FlexMetadata:
    return build_multiview_flex_metadata(
        gen_seq_len=32,
        full_q_offsets=torch.tensor([0, 18, 27]),  # [3]
        und_seq_len=12,
        causal_offsets=torch.tensor([0, 5, 9]),  # [3]
        attention_scope=scope,
        decomposed_temporal_window_seconds=(-0.25, 0.25),
        sensor_mask_items=[
            [
                _item(2, 3, 2, frame_offset=first_sample_frame_offset),
                _item(2, 3, control=True, frame_offset=0),
            ],
            [
                _item(3, 2),
                _item(1, 3, view_offset=3, frame_offset=1, seconds_per_frame=0.4, captions="no_captions"),
            ],
        ],
        caption_mask_items=[
            [CaptionMaskItem(0, 2), CaptionMaskItem(1, 3)],
            [CaptionMaskItem(0, 1), CaptionMaskItem(1, 2), CaptionMaskItem(2, 1)],
        ],
        device=torch.device("cpu"),
        includes_first_frame=anchor,
    )


def _decode(endpoints: torch.Tensor, key_length: int) -> torch.Tensor:  # [1,F,Q] -> [Q,K]
    keys = torch.arange(key_length)  # [K]
    rows = endpoints[0].transpose(0, 1)  # [Q,F]
    dense = keys[None, :] < rows[:, :1]  # [Q,K]
    for function in range(1, endpoints.shape[1], 2):
        dense |= (keys[None, :] >= rows[:, function : function + 1]) & (
            keys[None, :] < rows[:, function + 1 : function + 2]
        )  # [Q,K]
    return dense


def _dense_predicate(metadata: FlexMetadata) -> torch.Tensor:  # returns [Q,K]
    queries = torch.arange(metadata.q_len)  # [Q]
    keys = torch.arange(metadata.seq_len)  # [K]
    zero = torch.tensor(0)  # []
    return _multiview_mask_mod(metadata)(zero, zero, queries[:, None], keys[None, :])  # [Q,K]


@pytest.mark.L0
@pytest.mark.parametrize(
    ("scope", "anchor"),
    [("all_views", False), ("same_view", False), ("decomposed", False), ("decomposed", True)],
)
def test_intervals_preserve_ragged_visibility(scope: AttentionScope, anchor: bool) -> None:
    metadata = _ragged_metadata(scope, anchor=anchor)
    endpoints = build_flex_cudnn_mask(metadata)  # [1,F,Q]
    assert endpoints.dtype == torch.int32
    assert endpoints.is_contiguous()
    assert endpoints.shape[1] % 2 == 1
    assert bool((endpoints[:, 1:] >= endpoints[:, :-1]).all())
    assert int(endpoints.min()) >= 0
    assert int(endpoints.max()) <= metadata.seq_len
    torch.testing.assert_close(_decode(endpoints, metadata.seq_len), _dense_predicate(metadata))


@pytest.mark.L0
@pytest.mark.parametrize("first_sample_frame_offset", [0, 2])
def test_first_frame_only_admits_sensor_frame_zero(first_sample_frame_offset: int) -> None:
    without_anchor = _ragged_metadata(first_sample_frame_offset=first_sample_frame_offset)
    with_anchor = dataclasses.replace(without_anchor, includes_first_frame=True)
    base = _dense_predicate(without_anchor)  # [Q,K]
    anchored = _dense_predicate(with_anchor)  # [Q,K]
    # Sample 0: camera frames start at 0 or 2, while its controls always start at 0.
    # A late view-0 sensor query gains view-1 frame 0 outside its window, but an
    # offset clip's first available frame is not promoted to the frame-zero anchor.
    assert not base[4, 18]
    assert bool(anchored[4, 18]) == (first_sample_frame_offset == 0)
    assert not anchored[4, 20]
    assert not anchored[4, 27]
    # Sample 1: its LiDAR starts at frame 1 (time 0.4), while its cameras start at
    # frame 2. Neither stream's first available row is a frame-zero anchor.
    assert not anchored[19, 36]
    assert not anchored[19, 32]
    # Control queries, the offset second sample, and padded queries keep exactly
    # their previous visibility. Captions, control keys, and padding are not anchors,
    # and the first sample cannot gain keys from the second sample.
    torch.testing.assert_close(anchored[12:], base[12:])
    torch.testing.assert_close(anchored[:, :12], base[:, :12])
    torch.testing.assert_close(anchored[:, 24:30], base[:, 24:30])
    torch.testing.assert_close(anchored[:, 39:], base[:, 39:])
    torch.testing.assert_close(anchored[:18, 30:39], base[:18, 30:39])


@pytest.mark.L0
def test_adjacent_runs_collapse_to_one_interval() -> None:
    metadata = build_multiview_flex_metadata(
        gen_seq_len=6,
        full_q_offsets=torch.tensor([0, 6]),  # [2]
        und_seq_len=2,
        causal_offsets=torch.tensor([0, 2]),  # [2]
        attention_scope="all_views",
        decomposed_temporal_window_seconds=None,
        sensor_mask_items=[[_item(2, 3)]],
        caption_mask_items=None,
        device=torch.device("cpu"),
    )
    endpoints = build_flex_cudnn_mask(metadata)  # [1,1,6]
    torch.testing.assert_close(endpoints, torch.full((1, 1, 6), 8, dtype=torch.int32))


def _cross_view_action_metadata(
    window: tuple[float, float] | None,
    *,
    sensor_attends: bool,
    action_attends: bool,
) -> FlexMetadata:
    """Two samples of a 3-camera rig at 7.5 Hz, the second with a 30 fps camera-pose action item.

    Per-view captions, a UND prefix and GEN padding ride along, so the intervals have to keep the
    action rows apart from every other kind of key.
    """
    action = SensorMaskItem(
        token_shape=(3 * 5, 1, 1),
        condition_mask=torch.ones(3 * 5, dtype=torch.bool),  # [V*T]
        num_views=3,
        view_offset=0,
        is_control=True,
        seconds_per_frame=1 / 30,
        caption_access="camera",
        frame_offset=1,
        cross_view_action=True,
    )
    return build_multiview_flex_metadata(
        gen_seq_len=48,
        full_q_offsets=torch.tensor([0, 9, 42]),  # [3]
        und_seq_len=8,
        causal_offsets=torch.tensor([0, 3, 6]),  # [3]
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=window,
        sensor_mask_items=[
            [_item(3, 3, frame_offset=0, seconds_per_frame=4 / 30)],
            [_item(3, 2, 3, frame_offset=0, seconds_per_frame=4 / 30), action],
        ],
        caption_mask_items=[
            [CaptionMaskItem(0, 1), CaptionMaskItem(1, 1), CaptionMaskItem(2, 1)],
            [CaptionMaskItem(0, 1), CaptionMaskItem(1, 1), CaptionMaskItem(2, 1)],
        ],
        device=torch.device("cpu"),
        sensor_attends_cross_view_action=sensor_attends,
        action_attends_cross_view_action=action_attends,
    )


@pytest.mark.L0
@pytest.mark.parametrize("window", [None, (-0.04, 0.04), (-0.67, 0.67)])
@pytest.mark.parametrize(
    ("sensor_attends", "action_attends"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_intervals_preserve_cross_view_action_visibility(
    window: tuple[float, float] | None, sensor_attends: bool, action_attends: bool
) -> None:
    metadata = _cross_view_action_metadata(window, sensor_attends=sensor_attends, action_attends=action_attends)
    endpoints = build_flex_cudnn_mask(metadata)  # [1,F,Q]
    dense = _dense_predicate(metadata)  # [Q,K]

    torch.testing.assert_close(_decode(endpoints, metadata.seq_len), dense)
    # Sample 1 packs vision at GEN 9:27 (keys 17:35) and its action rows at GEN 27:42 (keys 35:50).
    other_view = metadata.view_id[metadata.num_und :, None] != metadata.view_id[None, :]  # [Q,K]
    action_keys = torch.zeros(metadata.seq_len, dtype=torch.bool)  # [K]
    action_keys[35:50] = True
    reached = dense & other_view & action_keys[None, :]  # [Q,K]
    assert bool(reached[9:27].any()) == sensor_attends
    assert bool(reached[27:42].any()) == action_attends
    assert not reached[:9].any() and not reached[42:].any(), "Neither sample 0 nor padding reaches the rows."


@pytest.mark.L0
def test_cross_view_action_rules_need_the_decomposed_scope_and_their_fields() -> None:
    metadata = _cross_view_action_metadata((-0.67, 0.67), sensor_attends=True, action_attends=False)
    with pytest.raises(ValueError, match="need attention_scope='decomposed'"):
        dataclasses.replace(metadata, attention_scope="all_views", decomposed_temporal_window_seconds=None)
    with pytest.raises(ValueError, match="does not carry"):
        dataclasses.replace(metadata, cross_view_instant=None)
    with pytest.raises(ValueError, match="cross_view_action marks a camera-pose action control"):
        dataclasses.replace(_item(1, 2), cross_view_action=True)


@pytest.mark.L0
def test_first_frame_requires_decomposed_window() -> None:
    metadata = _ragged_metadata()
    with pytest.raises(ValueError, match="requires attention_scope='decomposed' and a temporal window"):
        dataclasses.replace(metadata, includes_first_frame=True, decomposed_temporal_window_seconds=None)
    with pytest.raises(ValueError, match="requires attention_scope='decomposed' and a temporal window"):
        dataclasses.replace(metadata, includes_first_frame=True, attention_scope="same_view")


def _one_view_metadata(items: list[SensorMaskItem]) -> FlexMetadata:
    tokens = sum(item.num_tokens for item in items)
    return build_multiview_flex_metadata(
        gen_seq_len=tokens,
        full_q_offsets=torch.tensor([0, tokens]),  # [2]
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=(-0.5, 0.0),
        sensor_mask_items=[items],
        caption_mask_items=None,
        device=torch.device("cpu"),
    )


@pytest.mark.L0
def test_metadata_fields_per_token() -> None:
    # Sample 0: a 2-view clip with measured frame times whose first frame conditions, and a
    # 30 Hz-style camera-pose action group from frame 1 on a clock half the clip's period.
    # Sample 1: a one-view clip, two spatial tokens per frame, with an integer condition mask.
    clip = dataclasses.replace(
        _item(2, 2, frame_offset=0, seconds_per_frame=0.5),
        condition_mask=torch.tensor([True, False, True, False]),  # [V*T]
        frame_timestamps=torch.tensor([0.0, 0.25], dtype=torch.float64),  # [T]
    )
    action = SensorMaskItem(
        token_shape=(2 * 3, 1, 1),
        condition_mask=torch.ones(6, dtype=torch.bool),  # [V*T]
        num_views=2,
        view_offset=0,
        is_control=True,
        seconds_per_frame=0.25,
        caption_access="camera",
        frame_offset=1,
        cross_view_action=True,
    )
    second = dataclasses.replace(
        _item(1, 2, 2, frame_offset=0, seconds_per_frame=0.5), condition_mask=torch.tensor([1, 0])
    )
    metadata = build_multiview_flex_metadata(
        gen_seq_len=15,
        full_q_offsets=torch.tensor([0, 10, 14]),  # [3]
        und_seq_len=5,
        causal_offsets=torch.tensor([0, 3, 4]),  # [3]
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=(-0.5, 0.0),
        sensor_mask_items=[[clip, action], [second]],
        caption_mask_items=[[CaptionMaskItem(0, 2), CaptionMaskItem(1, 1)], [CaptionMaskItem(0, 1)]],
        device=torch.device("cpu"),
    )
    und = [-1] * 5
    assert metadata.frame_id.tolist() == und + [0, 1, 0, 1, 1, 2, 3, 1, 2, 3, 0, 0, 1, 1, -1]
    assert metadata.view_id.tolist() == [0, 0, 1, 0, -1] + [0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, -1]
    assert metadata.timestamp.tolist() == [-1.0] * 5 + [
        *(0.0, 0.25, 0.0, 0.25),
        *(0.25, 0.5, 0.75, 0.25, 0.5, 0.75),
        *(0.0, 0.0, 0.5, 0.5),
        -1.0,
    ]
    assert metadata.is_noisy.tolist() == [False] * 5 + [False, True, False, True] + [False] * 6 + [
        False,
        False,
        True,
        True,
        False,
    ]
    assert metadata.is_control.tolist() == [False] * 9 + [True] * 6 + [False] * 5
    assert metadata.cross_view_action is not None and metadata.cross_view_instant is not None
    assert metadata.cross_view_action.tolist() == metadata.is_control.tolist()
    # Frame midpoints on each sample's anchor clock (its first item's period): the action rows
    # tick twice per clip frame, so rows 1, 2 and 3 fall in clip frames 0, 1 and 1.
    assert metadata.cross_view_instant.tolist() == und + [0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, -1]


def _radar_metadata(visible: tuple[bool, ...] | None) -> FlexMetadata:
    """A camera + LiDAR + radar sample beside a camera-only one, under the v1p3-style window.

    Sample 0 packs a 3-view WSM control (GEN 0:6, two frames per view at 7.5 Hz), its camera
    target (GEN 6:12), a LiDAR sweep (GEN 12:15, view 3, 10 Hz), and a radar map control and
    target (GEN 15:19 and 19:23, view 4, 20 Hz). Sample 1 packs a 2-view camera target alone
    (GEN 23:27). ``visible`` lists sample 0's camera visibility values, as the network receives them
    under ``mask.radar_visible_cameras``; ``None`` is the rule off.
    """

    def camera(views: int, *, control: bool = False) -> SensorMaskItem:
        item = _item(views, 2, frame_offset=0, seconds_per_frame=4 / 30, control=control)
        return dataclasses.replace(item, camera_ids=torch.arange(views)) if views == 3 and visible is not None else item

    def radar(*, control: bool) -> SensorMaskItem:
        item = _item(
            1, 4, view_offset=4, frame_offset=0, seconds_per_frame=0.05, control=control, captions="no_captions"
        )
        return dataclasses.replace(item, is_radar=True)

    return build_multiview_flex_metadata(
        radar_camera_visibility=torch.tensor([[*visible, False]]) if visible is not None else None,  # [R,V+1]
        gen_seq_len=32,
        full_q_offsets=torch.tensor([0, 23, 27]),  # [3]
        und_seq_len=8,
        causal_offsets=torch.tensor([0, 3, 5]),  # [3]
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=(-0.4, 0.0),
        sensor_mask_items=[
            [
                camera(3, control=True),
                camera(3),
                _item(1, 3, view_offset=3, frame_offset=0, seconds_per_frame=0.1, captions="all_captions"),
                radar(control=True),
                radar(control=False),
            ],
            [camera(2)],
        ],
        caption_mask_items=[
            [CaptionMaskItem(0, 1), CaptionMaskItem(1, 1), CaptionMaskItem(2, 1)],
            [CaptionMaskItem(0, 1), CaptionMaskItem(1, 1)],
        ],
        device=torch.device("cpu"),
        includes_first_frame=True,
    )


@pytest.mark.L0
def test_items_at_a_view_may_cover_other_frames_of_its_clock() -> None:
    # A camera clip of 2 frames and, on its view and clock, an item at frame 0 alone and an action group from frame 1
    # running past the clip (a chunk predicted from the observation): one capture time per (view, frame) cell.
    camera = _item(1, 2, frame_offset=0, seconds_per_frame=0.25)
    frame_zero = _item(1, 1, frame_offset=0, seconds_per_frame=0.25)
    from_frame_one = _item(1, 3, 4, frame_offset=1, seconds_per_frame=0.25)
    metadata = _one_view_metadata([camera, frame_zero, from_frame_one])
    assert metadata.frame_id.tolist() == [0, 1, 0, *[1] * 4, *[2] * 4, *[3] * 4]
    assert metadata.timestamp.tolist() == [frame * 0.25 for frame in metadata.frame_id.tolist()]
    with pytest.raises(ValueError, match="must share the same seconds_per_frame"):
        _one_view_metadata([camera, _item(1, 3, frame_offset=1, seconds_per_frame=0.5)])


@pytest.mark.L0
def test_radar_camera_rule_removes_only_radar_pairs_with_hidden_cameras() -> None:
    base = _dense_predicate(_radar_metadata(None))  # [Q,K]
    metadata = _radar_metadata((True, False, True))
    restricted = _dense_predicate(metadata)  # [Q,K]
    num_und = metadata.num_und
    assert metadata.radar_id is not None and metadata.camera_id is not None

    # The rule removes exactly the radar <-> hidden-camera pairs the window and the first-frame
    # anchor admitted, in both directions, and nothing else.
    is_radar, hidden = metadata.radar_id == 0, metadata.camera_id == 1  # [K], [K]
    q_radar, q_hidden = is_radar[num_und:], hidden[num_und:]  # [Q], [Q]
    pairs = (q_radar[:, None] & hidden[None, :]) | (q_hidden[:, None] & is_radar[None, :])  # [Q,K]
    assert bool((base & pairs).any()), "The window must admit radar <-> camera pairs for this to test anything."
    torch.testing.assert_close(restricted, base & ~pairs)

    # The camera target occupies GEN 6:12 (view v at 6 + 2v), the radar target GEN 19:23.
    radar_query, latest_radar_key = 22, num_und + 22
    for view, visible in ((0, True), (1, False), (2, True)):
        camera_key = num_und + 6 + 2 * view
        assert bool(restricted[radar_query, camera_key]) == visible, f"radar -> camera view {view}"
        assert bool(restricted[6 + 2 * view + 1, latest_radar_key - 3]) == visible, f"camera view {view} -> radar"
    # LiDAR keeps both the radar and the hidden camera; the camera-only sample is untouched.
    torch.testing.assert_close(restricted[:, num_und + 12 : num_und + 15], base[:, num_und + 12 : num_und + 15])
    torch.testing.assert_close(restricted[23:], base[23:])


@pytest.mark.L0
def test_radar_camera_rule_with_every_camera_visible_matches_the_unrestricted_mask() -> None:
    torch.testing.assert_close(
        _dense_predicate(_radar_metadata((True, True, True))), _dense_predicate(_radar_metadata(None))
    )


@pytest.mark.L0
def test_intervals_preserve_the_radar_camera_rule() -> None:
    metadata = _radar_metadata((True, False, True))
    torch.testing.assert_close(_decode(build_flex_cudnn_mask(metadata), metadata.seq_len), _dense_predicate(metadata))


def _many_sample_metadata(num_samples: int, *, padded: bool, captions: bool) -> FlexMetadata:
    """``num_samples`` alternating 2-view and 3-view samples, each a camera clip and a control clip on its views.

    With ``captions`` each sample carries per-view captions on a UND prefix, otherwise the pack is GEN-only;
    ``padded`` adds a trailing pad to every stream present.
    """
    items = [
        [_item(2 + s % 2, 2, 2, frame_offset=0), _item(2 + s % 2, 2, control=True, frame_offset=0)]
        for s in range(num_samples)
    ]
    gen_offsets = torch.tensor(
        [0, *torch.tensor([sum(i.num_tokens for i in sample) for sample in items]).cumsum(0).tolist()]
    )  # [S+1]
    caption_items = [[CaptionMaskItem(view, 1 + view) for view in range(2 + s % 2)] for s in range(num_samples)]
    und_offsets = torch.tensor(
        [0, *torch.tensor([sum(c.num_tokens for c in sample) for sample in caption_items]).cumsum(0).tolist()]
    )  # [S+1]
    return build_multiview_flex_metadata(
        gen_seq_len=int(gen_offsets[-1]) + 3 * padded,
        full_q_offsets=gen_offsets,
        und_seq_len=(int(und_offsets[-1]) + 2 * padded) if captions else 0,
        causal_offsets=und_offsets if captions else None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=(-1.0, 0.0),
        sensor_mask_items=items,
        caption_mask_items=caption_items if captions else None,
        device=torch.device("cpu"),
        includes_first_frame=True,
    )


@pytest.mark.L0
@pytest.mark.parametrize(
    ("num_samples", "padded", "captions"),
    [(9, True, True), (9, False, False), (1, False, True)],
    ids=["many_samples", "gen_only", "one_unpadded_sample"],
)
def test_sample_local_intervals_match_the_dense_predicate(num_samples: int, padded: bool, captions: bool) -> None:
    # Each query run is evaluated against its own sample's key runs only. The one-sample pack
    # without padding puts its UND runs directly before its GEN runs, the one layout where a
    # sample's two key ranges touch.
    metadata = _many_sample_metadata(num_samples, padded=padded, captions=captions)
    torch.testing.assert_close(_decode(build_flex_cudnn_mask(metadata), metadata.seq_len), _dense_predicate(metadata))


@pytest.mark.L0
@pytest.mark.parametrize("query_chunk_size", [1, 2, 5])
@pytest.mark.parametrize(
    "metadata",
    [
        _ragged_metadata(),
        _ragged_metadata(anchor=True),
        _cross_view_action_metadata((-0.67, 0.67), sensor_attends=True, action_attends=True),
        _radar_metadata((True, False, True)),
        _many_sample_metadata(9, padded=True, captions=True),
    ],
    ids=["ragged", "ragged_anchor", "cross_view_action", "radar", "many_samples"],
)
def test_query_chunks_build_identical_intervals(metadata: FlexMetadata, query_chunk_size: int) -> None:
    # Chunking bounds the [query runs, W] intermediates of a pack whose samples each split into
    # thousands of key runs; every chunk size must give the one-pass endpoints.
    unchunked = build_flex_cudnn_mask(metadata, query_chunk_size=metadata.seq_len)  # [1,F,Q]
    chunked = build_flex_cudnn_mask(metadata, query_chunk_size=query_chunk_size)  # [1,F,Q]
    assert torch.equal(chunked, unchunked)
    assert torch.equal(build_flex_cudnn_mask(metadata), unchunked)


@pytest.mark.L0
def test_query_chunk_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="query_chunk_size must be positive"):
        build_flex_cudnn_mask(_ragged_metadata(), query_chunk_size=0)


@pytest.mark.L0
def test_cudnn_intervals_need_samples_in_packed_order() -> None:
    metadata = _many_sample_metadata(3, padded=False, captions=False)
    reordered = metadata.sample_id.clone()  # [K]
    reordered[metadata.sample_id == 0], reordered[metadata.sample_id == 1] = 1, 0
    with pytest.raises(ValueError, match="sample ids in packed order"):
        build_flex_cudnn_mask(dataclasses.replace(metadata, sample_id=reordered))


@pytest.mark.L0
def test_radar_camera_rule_fields_are_checked() -> None:
    with pytest.raises(ValueError, match="one physical camera ID per view"):
        dataclasses.replace(_item(3, 2), camera_ids=torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="radar item cannot carry camera_ids"):
        dataclasses.replace(_item(1, 2), is_radar=True, camera_ids=torch.tensor([0]))
    with pytest.raises(ValueError, match="both physical ID fields"):
        dataclasses.replace(_radar_metadata((True, False, True)), radar_id=None)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.GPU)])
def test_sensor_item_frame_timestamps_must_be_finite(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    item = _item(views=1, frames=3)
    dataclasses.replace(item, frame_timestamps=torch.tensor([0.0, 0.1, 0.2], device=device))
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="frame_timestamps must be finite"):
            dataclasses.replace(item, frame_timestamps=torch.tensor([0.0, bad, 0.2], device=device))


@pytest.mark.L0
@pytest.mark.parametrize("missing", ["cross_view_action", "cross_view_instant"])
def test_semantic_cross_view_requires_fields_without_legacy_flags(missing: str) -> None:
    metadata = _cross_view_action_metadata((-0.67, 0.67), sensor_attends=False, action_attends=False)
    with pytest.raises(ValueError, match="does not carry"):
        dataclasses.replace(metadata, action_pattern="cross_view", **{missing: None})


@pytest.mark.L0
@pytest.mark.parametrize("pattern", ["legacy", "cross_view", "own_view"])
def test_public_block_mask_preserves_action_pattern(monkeypatch, pattern: str) -> None:
    from cosmos_framework.model.mot.attention import multiview_mask as masks

    # Inspect the real metadata and dense predicate without compiling a GPU mask.
    monkeypatch.setattr(masks, "build_block_mask", lambda metadata, device, block_size: metadata)
    kwargs = dict(
        gen_seq_len=8,
        full_q_offsets=torch.tensor([0, 8]),
        und_seq_len=0,
        causal_offsets=None,
        attention_scope="decomposed",
        decomposed_temporal_window_seconds=(-0.5, 0.5),
        sensor_mask_items=[[_item(2, 2), _item(2, 2, control=True)]],
        caption_mask_items=None,
        device=torch.device("cpu"),
        action_pattern=pattern,
    )
    actual = masks.build_multiview_block_mask(**kwargs, block_size=(128, 128))
    expected = masks.build_multiview_flex_metadata(**kwargs)
    assert actual.action_pattern == pattern
    torch.testing.assert_close(_dense_predicate(actual), _dense_predicate(expected))
