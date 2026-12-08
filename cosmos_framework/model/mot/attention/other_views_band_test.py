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

"""Cross-view window partitions: each other-view key counted once, over a tree of cross-view passes."""

import math
from collections import Counter

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from cosmos_framework.configs.base.defaults.multiview_attention import CrossViewAttentionMaskConfig
from cosmos_framework.model.mot.attention import multiview_maskless_attention as dense
from cosmos_framework.model.mot.attention.multiview_attention_test_utils import (
    _reference_attention,
    _reference_merge,
)
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    get_causal_seq,
    get_full_only_seq,
)
from cosmos_framework.runtime.manifests.mot import sequence_pack_from_packed_sequence

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_HEAD_DIM = 32
_FRAMES, _SPATIAL, _TEXT = 4, 2, 2
# (views, view axis, is control) per item.
_Item = tuple[int, int, bool]
# (sample, (view axis, view), frame, is control) per GEN token.
_Token = tuple[int, tuple[int, int], int, bool]


def _band(frame: int, radius: int, frame_zero: bool) -> set[int]:
    return {frame + offset for offset in range(-radius, radius + 1)} | ({0} if frame_zero else set())


def _layout(samples: list[list[_Item]]) -> list[_Token]:
    """Packed order: sample, item, view, frame, then spatial."""
    return [
        (sample, (axis, view), frame, control)
        for sample, items in enumerate(samples)
        for views, axis, control in items
        for view in range(views)
        for frame in range(_FRAMES)
        for _ in range(_SPATIAL)
    ]


def _build_plan(
    samples: list[list[_Item]],
    *,
    radius: int,
    frame_zero: bool,
    padded_gen_tokens: int | None = None,
) -> dense.MultiviewMasklessPlan:
    """The cross-view window ``radius`` frames of one second either side, plus frame zero if asked."""
    items = [item for sample_items in samples for item in sample_items]
    return dense.build_multiview_maskless_plan(
        [views for views, _, _ in items],
        [(views * _FRAMES, 1, _SPATIAL) for views, _, _ in items],
        device=torch.device("cpu"),
        seconds_per_frame=[1.0] * len(items),
        items_per_sample=[len(sample_items) for sample_items in samples],
        is_control=[control for _, _, control in items],
        view_axis=[axis for _, axis, _ in items],
        cross_view=CrossViewAttentionMaskConfig(
            temporal_window_bounds=(-float(radius), float(radius)), attends_first_frame=frame_zero
        ),
        padded_gen_tokens=padded_gen_tokens,
    )


def _build_deduplicated_plan(
    samples: list[list[_Item]],
    *,
    radius: int,
    padded_gen_tokens: int | None = None,
) -> dense.MultiviewMasklessPlan:
    """The default exact partition, windowed to ``radius`` frames of one second."""
    items = [item for sample_items in samples for item in sample_items]
    return dense.build_multiview_maskless_plan(
        [views for views, _, _ in items],
        [(views * _FRAMES, 1, _SPATIAL) for views, _, _ in items],
        device=torch.device("cpu"),
        seconds_per_frame=[1.0] * len(items),
        items_per_sample=[len(sample_items) for sample_items in samples],
        is_control=[control for _, _, control in items],
        view_axis=[axis for _, axis, _ in items],
        cross_view=CrossViewAttentionMaskConfig(
            temporal_window_bounds=(-float(radius), float(radius)) if radius else None
        ),
        padded_gen_tokens=padded_gen_tokens,
    )


def _cross_pairs(plan: dense.MultiviewMasklessPlan) -> Counter[tuple[int, int]]:
    """How many times the cross passes together key each (query, key) pair."""
    pairs: Counter[tuple[int, int]] = Counter()
    for cross_pass in dense.cross_view_passes(plan):
        gather, kv_gather = cross_pass.gather.tolist(), cross_pass.kv_gather.tolist()
        # The scatter back writes each query's row once per pass.
        assert len(set(gather)) == len(gather)
        offsets, kv_offsets = cross_pass.offsets.tolist(), cross_pass.kv_offsets.tolist()
        assert len(offsets) == len(kv_offsets)
        assert max(torch.diff(cross_pass.offsets).tolist()) == cross_pass.max_len
        assert max(torch.diff(cross_pass.kv_offsets).tolist()) == cross_pass.kv_max_len
        for run in range(len(offsets) - 1):
            assert offsets[run + 1] > offsets[run] and kv_offsets[run + 1] > kv_offsets[run]
            for query in gather[offsets[run] : offsets[run + 1]]:
                for key in kv_gather[kv_offsets[run] : kv_offsets[run + 1]]:
                    pairs[(query, key)] += 1
    return pairs


def _expected_pairs(layout: list[_Token], radius: int, frame_zero: bool) -> Counter[tuple[int, int]]:
    """Every sensor key of another view group in the query's band, once; nothing for one-group samples."""
    groups: dict[int, set[tuple[int, int]]] = {}
    for sample, group, _, _ in layout:
        groups.setdefault(sample, set()).add(group)
    pairs: Counter[tuple[int, int]] = Counter()
    for query, (sample, group, frame, control) in enumerate(layout):
        if control or len(groups[sample]) < 2:
            continue
        band = _band(frame, radius, frame_zero)
        for key, (key_sample, key_group, key_frame, key_control) in enumerate(layout):
            if key_sample == sample and not key_control and key_group != group and key_frame in band:
                pairs[(query, key)] += 1
    return pairs


@pytest.mark.parametrize(
    "samples",
    [
        [[(2, 0, False)]],
        [[(3, 0, False)]],
        [[(1, 0, False)], [(4, 0, False)]],
        [[(5, 0, False)], [(1, 0, False)], [(3, 0, False)]],
        [[(7, 0, False)]],
        # A transfer sample's control tokens sit in its view groups but never in the cross pass.
        [[(3, 0, True), (3, 0, False)], [(1, 0, True), (1, 0, False)]],
        # A joint sample's range clip is a view group of its own.
        [[(2, 0, False), (1, 1, False)]],
    ],
)
@pytest.mark.parametrize(("radius", "frame_zero"), [(0, False), (1, True), (2, False), (5, True)])
def test_partition_keys_each_other_view_in_the_band_exactly_once(
    samples: list[list[_Item]], radius: int, frame_zero: bool
) -> None:
    plan = _build_plan(samples, radius=radius, frame_zero=frame_zero)
    layout = _layout(samples)
    expected = _expected_pairs(layout, radius, frame_zero)
    assert _cross_pairs(plan) == expected
    groups = max(len({group for s, group, _, _ in layout if s == sample}) for sample in range(len(samples)))
    assert len(dense.cross_view_passes(plan)) == math.ceil(math.log2(groups))


@pytest.mark.parametrize(
    "samples",
    [
        [[(3, 0, False)]],
        [[(1, 0, False)], [(4, 0, False)]],
        [[(5, 0, False)], [(1, 0, False)], [(3, 0, False)]],
        [[(3, 0, True), (3, 0, False)], [(1, 0, True), (1, 0, False)]],
    ],
)
@pytest.mark.parametrize("radius", [0, 1, 2])
def test_deduplicated_partition_keys_what_the_other_views_band_keys(samples: list[list[_Item]], radius: int) -> None:
    """The default exact partition (windowed to ``radius`` frames) is the ``"other_views"`` band's key set."""
    plan = _build_deduplicated_plan(samples, radius=radius)
    assert plan.cross_view_partitions
    assert _cross_pairs(plan) == _expected_pairs(_layout(samples), radius, False)


def test_tree_passes_gather_each_key_once_per_level_not_per_query_view() -> None:
    plan = _build_plan([[(7, 0, False)]], radius=1, frame_zero=False)
    keys = sum(cross_pass.kv_gather.numel() for cross_pass in dense.cross_view_passes(plan))
    # Three levels over seven views, each gathering every key at most once per band instant.
    aligned_keys = sum(len(_band(frame, 1, False) & set(range(_FRAMES))) for frame in range(_FRAMES)) * 7 * _SPATIAL
    assert keys <= 3 * aligned_keys


def test_all_single_view_batch_skips_the_cross_pass() -> None:
    plan = _build_plan([[(1, 0, False)], [(1, 0, True), (1, 0, False)]], radius=5, frame_zero=True)
    assert plan.cross_view_empty
    assert plan.cross_view_partitions == ()
    assert dense.cross_view_passes(plan) == []


def test_two_groups_that_never_share_a_band_skip_the_cross_pass() -> None:
    # Range sweeps ten camera frames apart land on instants 5, 15, 25 and 35, past the camera's
    # 0..3, so at radius zero no instant holds both groups.
    plan = dense.build_multiview_maskless_plan(
        [1, 1],
        [(_FRAMES, 1, _SPATIAL), (_FRAMES, 1, _SPATIAL)],
        device=torch.device("cpu"),
        seconds_per_frame=[1.0, 10.0],
        items_per_sample=[2],
        view_axis=[0, 1],
    )
    # The query's own view is never re-keyed when no other view shares its instant.
    assert plan.cross_view_empty


def _packs(tensors: list[torch.Tensor], gen_lens: list[int]) -> list[SequencePack]:
    """One caption segment then one GEN segment per sample."""
    lengths = [_TEXT + gen_len for gen_len in gen_lens]
    starts = [sum(lengths[:sample]) for sample in range(len(lengths))]
    text = [start + index for start in starts for index in range(_TEXT)]
    gen = [start + _TEXT + index for start, gen_len in zip(starts, gen_lens) for index in range(gen_len)]
    return [
        sequence_pack_from_packed_sequence(
            tensor,
            attn_modes=["causal", "full"] * len(gen_lens),
            split_lens=[length for gen_len in gen_lens for length in (_TEXT, gen_len)],
            sample_lens=lengths,
            packed_und_token_indexes=torch.tensor(text),  # [N_text]
            packed_gen_token_indexes=torch.tensor(gen),  # [N_gen]
        )
        for tensor in tensors
    ]


def _inputs(
    views: tuple[int, ...], heads: int, kv_heads: int, *, requires_grad: bool = False
) -> tuple[list[torch.Tensor], list[SequencePack]]:
    gen_lens = [count * _FRAMES * _SPATIAL for count in views]
    length = sum(gen_lens) + _TEXT * len(views)
    tensors = [
        torch.randn(length, count, _HEAD_DIM, dtype=torch.float64, requires_grad=requires_grad)
        for count in (heads, kv_heads, kv_heads)
    ]  # each [N,H,D]
    return tensors, _packs(tensors, gen_lens)


def _reference(
    packs: list[SequencePack],
    views: tuple[int, ...],
    *,
    radius: int,
    frame_zero: bool,
) -> torch.Tensor:  # [N_real,H*D]
    """One softmax per (query, head) over its own view at every frame, every other view of its
    sample in the band, and its captions -- each key once -- from the layout alone."""
    raw_q, raw_k, v = [get_full_only_seq(pack)[0] for pack in packs]  # [N_gen,H,D], [N_gen,H_kv,D]x2
    text_k, text_v = [get_causal_seq(pack)[0] for pack in packs[1:]]  # each [N_text,H_kv,D]
    mrope_q, mrope_k = raw_q, raw_k
    heads, kv_heads = raw_q.shape[1], raw_k.shape[1]
    group = heads // kv_heads
    layout = _layout([[(count, 0, False)] for count in views])
    rows = []
    for query, (sample, view, frame, _) in enumerate(layout):
        band = _band(frame, radius, frame_zero)
        same_view = [key for key, (s, w, _f, _c) in enumerate(layout) if s == sample and w == view]
        cross_view = [
            key
            for key, (s, w, f, _c) in enumerate(layout)
            if views[sample] > 1 and s == sample and w != view and f in band
        ]
        text = list(range(sample * _TEXT, (sample + 1) * _TEXT))
        head_rows = []
        for head in range(heads):
            kv = head // group
            cross_scores, cross_values = mrope_k[cross_view, kv] @ mrope_q[query, head], v[cross_view, kv]
            scores = torch.cat(
                [mrope_k[same_view, kv] @ mrope_q[query, head], cross_scores, text_k[text, kv] @ mrope_q[query, head]]
            ) / math.sqrt(_HEAD_DIM)  # [N_keys]
            values = torch.cat([v[same_view, kv], cross_values, text_v[text, kv]])  # [N_keys,D]
            head_rows.append(scores.softmax(0) @ values)  # [D]
        rows.append(torch.cat(head_rows))  # [H*D]
    return torch.stack(rows)  # [N_real,H*D]


@pytest.mark.parametrize("views", [(1, 3, 5), (4, 2)])
@pytest.mark.parametrize(("radius", "frame_zero"), [(1, True), (0, False)])
def test_tree_passes_match_one_softmax_forward_and_backward(
    monkeypatch: pytest.MonkeyPatch,
    views: tuple[int, ...],
    radius: int,
    frame_zero: bool,
) -> None:
    monkeypatch.setattr(dense, "attention", _reference_attention)
    monkeypatch.setattr(dense, "merge_attentions", _reference_merge)
    torch.manual_seed(31)
    heads, kv_heads = 4, 2
    tensors, packs = _inputs(views, heads, kv_heads, requires_grad=True)
    plan = _build_plan(
        [[(count, 0, False)] for count in views],
        radius=radius,
        frame_zero=frame_zero,
        padded_gen_tokens=get_full_only_seq(packs[0])[0].shape[0],
    )
    assert len(dense.cross_view_passes(plan)) == math.ceil(math.log2(max(views)))

    actual = dense.multiview_maskless_gen_attention(*packs, plan=plan)  # [N_gen,H*D]
    expected = _reference(packs, views, radius=radius, frame_zero=frame_zero)
    actual = actual[: expected.shape[0]]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    weight = torch.randn_like(actual)  # [N_real,H*D]
    actual_grads = torch.autograd.grad((actual * weight).sum(), tensors, retain_graph=True)
    expected_grads = torch.autograd.grad((expected * weight).sum(), tensors)
    tolerance = 1e-9
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("radius", [0, 1])
def test_deduplicated_partitions_match_one_softmax_forward_and_backward(
    monkeypatch: pytest.MonkeyPatch, radius: int
) -> None:
    """Cross-view attention runs over the exact, disjoint cross-view partitions."""
    monkeypatch.setattr(dense, "attention", _reference_attention)
    monkeypatch.setattr(dense, "merge_attentions", _reference_merge)
    torch.manual_seed(35)
    views = (1, 3, 5)
    heads, kv_heads = 4, 2
    tensors, packs = _inputs(views, heads, kv_heads, requires_grad=True)
    plan = _build_deduplicated_plan(
        [[(count, 0, False)] for count in views],
        radius=radius,
        padded_gen_tokens=get_full_only_seq(packs[0])[0].shape[0],
    )

    actual = dense.multiview_maskless_gen_attention(*packs, plan=plan)  # [N_gen,H*D]
    expected = _reference(packs, views, radius=radius, frame_zero=False)
    actual = actual[: expected.shape[0]]
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    weight = torch.randn_like(actual)  # [N_real,H*D]
    actual_grads = torch.autograd.grad((actual * weight).sum(), tensors, retain_graph=True)
    expected_grads = torch.autograd.grad((expected * weight).sum(), tensors)
    tolerance = 1e-9
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


def _pretrained(packs: list[SequencePack], sample: int, gen_start: int, gen_len: int) -> torch.Tensor:  # [gen_len,H*D]
    """Plain full attention of one sample's GEN tokens over its captions and all its GEN tokens,
    with Q/K already rotated upstream: the pretrained single-view attention."""
    raw_q, raw_k, v = [get_full_only_seq(pack)[0] for pack in packs]  # [N_gen,H,D], [N_gen,H_kv,D]x2
    text_k, text_v = [get_causal_seq(pack)[0] for pack in packs[1:]]  # each [N_text,H_kv,D]
    rows, text = slice(gen_start, gen_start + gen_len), slice(sample * _TEXT, (sample + 1) * _TEXT)
    group = raw_q.shape[1] // raw_k.shape[1]
    keys = torch.cat([text_k[text], raw_k[rows]]).repeat_interleave(group, dim=1)  # [N_keys,H,D]
    values = torch.cat([text_v[text], v[rows]]).repeat_interleave(group, dim=1)  # [N_keys,H,D]
    out = torch.nn.functional.scaled_dot_product_attention(
        raw_q[rows].transpose(0, 1), keys.transpose(0, 1), values.transpose(0, 1)
    )  # [H,gen_len,D]
    return out.transpose(0, 1).reshape(gen_len, -1)  # [gen_len,H*D]


def test_single_view_sample_in_a_mixed_batch_is_pretrained_mrope_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dense, "attention", _reference_attention)
    monkeypatch.setattr(dense, "merge_attentions", _reference_merge)
    torch.manual_seed(32)
    views = (3, 1, 2)
    _, packs = _inputs(views, 4, 2)
    plan = _build_plan(
        [[(count, 0, False)] for count in views],
        radius=5,
        frame_zero=True,
        padded_gen_tokens=get_full_only_seq(packs[0])[0].shape[0],
    )
    actual = dense.multiview_maskless_gen_attention(*packs, plan=plan)  # [N_gen,H*D]
    start, length = 3 * _FRAMES * _SPATIAL, _FRAMES * _SPATIAL
    expected = _pretrained(packs, 1, start, length)  # [F*S,H*D]
    torch.testing.assert_close(actual[start : start + length], expected, atol=1e-12, rtol=1e-12)


def test_compiled_attention_does_not_recompile_on_the_sample_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packing puts a different number of samples on a rank every step; one graph must serve them all."""
    monkeypatch.setattr(dense, "attention", _reference_attention)
    monkeypatch.setattr(dense, "merge_attentions", _reference_merge)
    # The toy packs hold as many caption tokens as ``sample_offsets`` entries, which duck sizing
    # would tie into one symbol; real packs carry far more caption tokens than samples.
    monkeypatch.setattr(torch.fx.experimental._config, "use_duck_shape", False)
    torch.manual_seed(34)
    counter = CompileCounter()
    compiled = torch.compile(dense.multiview_maskless_gen_attention, backend=counter, dynamic=True, fullgraph=True)
    # Same largest view count, hence the same number of tree passes, at every sample count.
    for views in [(3, 2), (3, 2, 2), (2, 3, 2, 2)]:
        _, packs = _inputs(views, 4, 2)
        plan = _build_plan(
            [[(count, 0, False)] for count in views],
            radius=1,
            frame_zero=True,
            padded_gen_tokens=get_full_only_seq(packs[0])[0].shape[0],
        )
        expected = dense.multiview_maskless_gen_attention(*packs, plan=plan)  # [N_gen,H*D]
        torch.testing.assert_close(compiled(*packs, plan=plan), expected, atol=1e-12, rtol=1e-12)
    assert counter.frame_count == 1


def test_eager_attention_still_refuses_a_plan_for_another_sample_count() -> None:
    _, packs = _inputs((3, 2), 4, 2)
    plan = _build_plan([[(3, 0, False)], [(2, 0, False)], [(2, 0, False)]], radius=1, frame_zero=True)
    with pytest.raises(ValueError, match="samples but the pack holds"):
        dense.multiview_maskless_gen_attention(*packs, plan=plan)


def test_all_single_view_batch_is_pretrained_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no cross pass the network leaves mRoPE upstream, so Q/K arrive rotated, as in pretraining."""
    monkeypatch.setattr(dense, "attention", _reference_attention)
    monkeypatch.setattr(dense, "merge_attentions", _reference_merge)
    torch.manual_seed(33)
    views = (1, 1)
    _, packs = _inputs(views, 4, 2)
    plan = _build_plan(
        [[(count, 0, False)] for count in views],
        radius=5,
        frame_zero=True,
        padded_gen_tokens=get_full_only_seq(packs[0])[0].shape[0],
    )
    assert plan.cross_view_empty
    actual = dense.multiview_maskless_gen_attention(*packs, plan=plan)  # [N_gen,H*D]
    length = _FRAMES * _SPATIAL
    for sample in range(len(views)):
        expected = _pretrained(packs, sample, sample * length, length)  # [F*S,H*D]
        torch.testing.assert_close(actual[sample * length : (sample + 1) * length], expected, atol=1e-12, rtol=1e-12)
