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

"""Behavioral checks for caption visibility, camera routing and ROI-weighted FM gradients."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from cosmos_framework.configs.base.defaults.reasoner import create_qwen2_tokenizer_with_download
from cosmos_framework.data.generator.caption_roi import (
    _crop_caption_objects,
    _parse_decomposed_caption,
    _ParsedCaptionObject,
    build_caption_roi_candidates,
    prepare_caption_roi_metadata,
)
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.reasoner.processors.tokenization_qwen2 import bytes_to_unicode
from cosmos_framework.data.sequence_packing.common.sequence import PackedSequence, SequencePlan
from cosmos_framework.data.sequence_packing.generator.packers import pack_input_sequence
from cosmos_framework.datasets.generator.augmentors.structured_caption import (
    FinalizeCaptionAuxiliary,
    format_structured_caption,
)
from cosmos_framework.datasets.generator.multiview.wsm_spatial_config import (
    make_wsm_spatial_loss_config,
)
from cosmos_framework.generation.diffusion.process import RectifiedFlow
from cosmos_framework.trainer.pipelines.mot.caption_auxiliary import (
    build_roi_loss_components,
    prepare_multiview_caption_auxiliary,
)
from cosmos_framework.trainer.pipelines.mot.config import CaptionAuxiliaryConfig
from cosmos_framework.trainer.pipelines.mot.losses import compute_flow_matching_loss
from cosmos_framework.trainer.pipelines.mot.spatial_loss import build_spatial_loss_components

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class CharacterTokenizer:
    def __call__(self, text: str, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": list(map(ord, text)), "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, token_ids: list[int], **kwargs: Any) -> str:
        return "".join(chr(token) for token in token_ids)


@pytest.mark.parametrize(
    "description",
    ["A white van", "A café", "A 車", "A 🦭"],
)
def test_recipe_slow_tokenizer_aligns_caption_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, description: str
) -> None:
    vocab = {character: index for index, character in enumerate(bytes_to_unicode().values())}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    tokenizer = create_qwen2_tokenizer_with_download(str(tmp_path), "hf").tokenizer
    caption = json.loads(caption_body(time_s=2.0))
    caption["dynamic_objects"][0]["description"] = description
    body = json.dumps(caption, ensure_ascii=False)
    tokens = tokenizer.encode("Rig prefix: " + body, add_special_tokens=False)
    assert not tokenizer.is_fast
    decoded_tokens: list[int] = []
    decode = tokenizer.decode

    def counted_decode(ids: list[int], **kwargs: Any) -> str:
        decoded_tokens.extend(ids)
        return decode(ids, **kwargs)

    monkeypatch.setattr(tokenizer, "decode", counted_decode)
    objects = build_caption_roi_candidates(
        caption=body,
        annotations=prepare_caption_roi_metadata(body, (720, 1280), (720, 1280)),
        input_token_ids=tokens,
        packed_text_ids=torch.tensor(tokens),  # [L]
        tokenizer=tokenizer,
        include_static_objects=True,
        vision_fps=10.0,
        temporal_compression_factor=4,
        num_latent_frames=26,
    )
    assert decoded_tokens == tokens  # One full decode, with no growing-prefix work.
    assert [obj.latent_frame_index for obj in objects] == [5, 5]
    assert [obj.object_type for obj in objects] == ["dynamic", "static"]


def caption_body(time_s: float = 10.0) -> str:
    return json.dumps(
        {
            "environment": {"weather": "clear"},
            "dynamic_objects": [{"time_s": time_s, "description": "A white van", "bbox_2d": [0, 0, 250, 250]}],
            "static_objects": [{"time_s": time_s, "description": "A stop sign", "bbox_2d": [500, 500, 750, 750]}],
        }
    )


def test_window_offset_truncation_and_prefix_alignment() -> None:
    body = caption_body(time_s=2.0)
    prompt = "Rig: six cameras. Front wide. " + body + " Duration: 10.1 seconds. FPS: 10."
    tokens = list(map(ord, prompt))
    kwargs = dict(
        caption=body,
        annotations=prepare_caption_roi_metadata(body, (720, 1280), (720, 1280)),
        input_token_ids=tokens,
        packed_text_ids=torch.tensor(tokens),
        tokenizer=CharacterTokenizer(),
        include_static_objects=True,
        vision_fps=10.0,
        temporal_compression_factor=4,
        num_latent_frames=26,
    )
    candidates = build_caption_roi_candidates(**kwargs, time_offset_s=2.0)
    assert [c.latent_frame_index for c in candidates] == [0, 0]
    assert build_caption_roi_candidates(**kwargs, time_offset_s=3.0) == []
    kwargs.update(
        input_token_ids=list(map(ord, "Rig only")),
        packed_text_ids=torch.tensor(list(map(ord, "Rig only"))),
    )  # [8]
    assert build_caption_roi_candidates(**kwargs) == []


@pytest.mark.parametrize("box_end", [None, 0, 8])
def test_truncated_box_is_excluded_even_when_time_survives(box_end: int | None) -> None:
    body = caption_body(time_s=2.0)
    prompt = body if box_end is None else body[: body.index("[0, 0, 250, 250]") + box_end]
    tokens = list(map(ord, prompt))
    candidates = build_caption_roi_candidates(
        caption=body,
        annotations=prepare_caption_roi_metadata(body, (720, 1280), (720, 1280)),
        input_token_ids=tokens,
        packed_text_ids=torch.tensor(tokens),  # [L]
        tokenizer=CharacterTokenizer(),
        include_static_objects=True,
        vision_fps=10.0,
        temporal_compression_factor=4,
        num_latent_frames=26,
    )
    if box_end is not None:
        assert candidates == []
    else:
        assert len(candidates) == 2


def test_center_crop_maps_boxes_and_discards_invisible_objects() -> None:
    candidate = _ParsedCaptionObject("dynamic", (0, 0, 250, 250), 0, (0, 1), (2, 3))
    assert _crop_caption_objects([candidate], (100, 200), (100, 100)) == []
    centered = _ParsedCaptionObject("dynamic", (250, 0, 750, 500), 0, (0, 1), (2, 3))
    result = _crop_caption_objects([centered], (100, 200), (100, 100))
    assert result[0].bbox_xyxy == (0, 0, 1000, 500)
    # Pure resize preserves normalized coordinates. Near-16:9 inputs still lose
    # a small border: 1924x1084 -> 1280x722 -> 1280x720, with one row off each end.
    near_top = _ParsedCaptionObject("dynamic", (100, 100, 250, 250), 0, (0, 1), (2, 3))
    assert _crop_caption_objects([near_top], (1080, 1920), (720, 1280))[0].bbox_xyxy == near_top.bbox_xyxy
    transformed = _crop_caption_objects([near_top], (1084, 1924), (720, 1280))[0]
    assert transformed.bbox_xyxy == pytest.approx((100, 98.888888889, 250, 249.305555556))


def test_disabled_losses_need_no_caption_or_vision_metadata() -> None:
    assert prepare_multiview_caption_auxiliary(
        packed=PackedSequence(),
        clean=GenerationDataClean(batch_size=1, is_image_batch=False),
        input_tokens=[],
        metadata=[],
        tokenizer=None,
        temporal_compression=4,
        iteration=0,
        config=CaptionAuxiliaryConfig(),
    ) == (None, {})


def test_ordinary_batch_skips_auxiliary_preparation() -> None:
    # An ordinary T2V/I2V stream has no bbox metadata or per-camera layout.
    assert prepare_multiview_caption_auxiliary(
        packed=PackedSequence(),
        clean=GenerationDataClean(batch_size=1, is_image_batch=False),
        input_tokens=[],
        metadata=None,
        tokenizer=None,
        temporal_compression=4,
        iteration=60000,
        config=CaptionAuxiliaryConfig(roi_weighting_enabled=True),
    ) == (None, {})


@pytest.mark.parametrize(
    ("num_items", "drop_view", "latent_hw", "annotations"),
    [
        (2, False, (8, 8), "all"),
        (2, True, (45, 80), "all"),
        (1, False, (8, 8), "all"),
        (2, False, (8, 8), "partial"),
        (2, False, (8, 8), "none"),
        (2, False, (8, 8), "empty"),
        (2, False, (8, 8), "malformed"),
        (2, False, (8, 8), "partial_malformed"),
    ],
)
def test_real_packing_keeps_each_view_with_its_caption_and_roi(
    drop_view: bool, latent_hw: tuple[int, int], num_items: int, annotations: str
) -> None:
    views, frames = 3, 26
    prose = "CAPTION: A white van passes."
    body = prose + "\nSTRUCTURED_JSON: " + caption_body()
    bodies = [body for _ in range(views)]
    if annotations == "partial":
        bodies[1] = prose
    elif annotations == "none":
        bodies = [prose for _ in range(views)]
    elif annotations == "empty":
        bodies = [prose + '\nSTRUCTURED_JSON: {"dynamic_objects":[],"static_objects":[]}' for _ in range(views)]
    elif annotations == "malformed":
        bodies = [body[:-1] for _ in range(views)]
    elif annotations == "partial_malformed":
        bodies[1] = body[:-1]
    bodies = [format_structured_caption(caption) for caption in bodies]
    captions = ["Rig prefix: " + caption for caption in bodies]
    if drop_view:
        captions[1] = "Rig prefix only"
    tokens = [list(map(ord, prompt)) for prompt in captions]
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 1, views * frames, *latent_hw) for _ in range(num_items)],  # list[[1,C,T,H,W]]
        fps_vision=torch.tensor([10.0]),  # [B]
        num_vision_items_per_sample=[num_items],
        num_views_per_vision_item=[views] * num_items,
    )
    packed = pack_input_sequence(
        [
            SequencePlan(
                has_text=True, has_vision=True, text_view_ids=list(range(views)), share_vision_temporal_positions=True
            )
        ],
        tokens,
        clean,
        torch.tensor([[0.5]]),  # [B,1]
        special_tokens={"eos_token_id": 1, "start_of_generation": 2, "end_of_generation": 3},
        latent_patch_size=2,
    )
    config = CaptionAuxiliaryConfig(
        roi_weighting_enabled=True,
        max_objects_per_camera=2,
        roi_spatial_dilation=0,
    )
    metadata = [
        json.dumps(
            dict(
                sample_id="same-text-different-cameras",
                views=[
                    dict(
                        camera=f"camera_{i}",
                        caption_field="decomposed",
                        caption=bodies[i],
                        time_offset_s=0.0,
                        source_frame_start=0,
                        source_fps=30.0,
                        original_hw=[720, 1280],
                        target_hw=[720, 1280],
                    )
                    for i in range(views)
                ],
            )
        )
    ]
    metadata = [
        FinalizeCaptionAuxiliary()({"frame_indices": [0], "caption_auxiliary": record})["caption_auxiliary"]
        for record in metadata
    ]
    components, _ = prepare_multiview_caption_auxiliary(
        packed=packed,
        clean=clean,
        input_tokens=tokens,
        metadata=metadata,
        tokenizer=CharacterTokenizer(),
        temporal_compression=4,
        iteration=0,
        config=config,
    )
    if annotations in ("none", "empty", "malformed"):
        assert components is None
        if annotations == "none":
            assert bodies == [prose] * views
        # Missing or malformed annotations retain supervision on every target-video location.
        pred = torch.ones_like(clean.x0_tokens_vision[-1], requires_grad=True)  # [1,C,T,H,W]
        loss, _ = compute_flow_matching_loss(
            pred=[pred],
            target=[torch.zeros_like(pred)],  # list[[1,C,T,H,W]]
            condition_mask=[torch.zeros(views * frames, 1, 1)],  # list[[T,1,1]]
            timesteps=torch.tensor([[0.5]]),  # [B,1]
            has_valid_tokens=True,
            rectified_flow=RectifiedFlow(velocity_field=torch.nn.Identity()),
            tensor_kwargs_fp32=dict(dtype=torch.float32),
            spatial_components=components,
        )  # [], [B]
        loss.backward()
        assert pred.grad is not None and bool((pred.grad > 0).all())
        return
    assert components is not None
    if num_items == 2:
        assert components[0] is None
    weights = components[-1]
    assert weights is not None
    weights = weights[0]  # [T,H,W]
    # The box at the final latent frame dilates backward, never into the next camera.
    assert torch.equal(weights[frames], torch.ones_like(weights[frames]))
    assert not torch.equal(weights[frames - 1], torch.ones_like(weights[frames - 1]))
    if drop_view or annotations in ("partial", "partial_malformed"):
        assert torch.equal(weights[frames : 2 * frames], torch.ones_like(weights[frames : 2 * frames]))
    assert not torch.equal(weights[3 * frames - 1], torch.ones_like(weights[3 * frames - 1]))


class TimeWeightedFlow:
    def train_time_weight(self, t: torch.Tensor, kwargs: dict[str, Any]) -> torch.Tensor:  # [T] -> [T]
        return t.to(**kwargs)  # [T]


@pytest.mark.parametrize("batch_axis", [False, True])
@pytest.mark.parametrize("mode", ["roi", "wsm", "both"])
@pytest.mark.parametrize("active", [False, True])
def test_composed_spatial_loss_gradients_and_per_instance_metrics(batch_axis: bool, mode: str, active: bool) -> None:
    roi = torch.zeros(3, 10, 10, dtype=torch.bool)  # [T,H,W]
    roi[0, :2, :2] = roi[2, :2, :2] = True  # [2,2]
    base = torch.full((2, 3, 10, 10), 0.25)  # [G,T,H,W]
    base[1].zero_()  # [T,H,W]
    for y, x in [(0, 0), (5, 5), (6, 6)]:
        base[0, :, y, x], base[1, :, y, x] = 0.0, 4.0  # [T], [T]
    components = (
        base
        if mode == "wsm"
        else build_roi_loss_components(roi, base if mode == "both" else None, target_share=0.2, max_multiplier=32.0)
    )  # [G,T,H,W]
    # Independent expected weights: ROI-only has 4 of 100 cells; with WSM the
    # ROI contains weight 4.75 and the rest of the frame contains weight 31.5.
    expected_weights = torch.ones_like(roi, dtype=torch.float32) if mode == "roi" else base.sum(dim=0)  # [T,H,W]
    if mode != "wsm":
        expected_weights[roi] *= 6.0 if mode == "roi" else 31.5 / 19.0  # [N_ROI]
        fraction = (components[:, 2] * roi[2]).sum() / components[:, 2].sum()  # []
        assert float(fraction) == pytest.approx(0.2)
    if mode == "both":
        torch.testing.assert_close(components[:, 1], base[:, 1], rtol=0, atol=0)
    expected_weights /= expected_weights.mean(dim=(-2, -1), keepdim=True)  # [T,H,W]
    # The network's unpacker retains a leading singleton batch dimension.
    # Exercise that production layout as well as the unbatched loss API.
    shape = (1, 3, 3, 10, 10) if batch_axis else (3, 3, 10, 10)
    pred = torch.linspace(0.1, 2.0, 900).reshape(shape).requires_grad_()  # [1,C,T,H,W] or [C,T,H,W]
    masks = torch.tensor([1.0, 0.0, 0.0]).reshape(3, 1, 1)  # [T,1,1]
    times = torch.tensor([[0.3, 0.7, 1.3]])  # [B,T]
    kwargs = dict(
        pred=[pred],
        target=[torch.zeros_like(pred)],  # list[[1,C,T,H,W] or [C,T,H,W]]
        condition_mask=[masks],
        timesteps=times,
        has_valid_tokens=True,
        rectified_flow=TimeWeightedFlow(),
        tensor_kwargs_fp32=dict(dtype=torch.float32),
        normalize_by_active=active,
    )
    baseline, baseline_raw = compute_flow_matching_loss(**kwargs)  # [], [1]
    metrics: dict[str, torch.Tensor] = {}
    loss, raw = compute_flow_matching_loss(
        **kwargs, spatial_components=[components], unweighted_per_instance=mode != "wsm", spatial_metrics=metrics
    )  # [], [1]
    error = pred.reshape(3, 3, 10, 10).square().mean(dim=0)  # [T,H,W]
    frame_error = (error * expected_weights).mean(dim=(-2, -1))  # [T]
    expected = (frame_error * (1 - masks[:, 0, 0]) * times[0]).sum() / (2 if active else 3)  # []
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics["flow_matching_loss_vision_uniform"], baseline)
    if mode != "wsm":
        torch.testing.assert_close(raw, baseline_raw)
    else:
        expected_raw = (frame_error * (1 - masks[:, 0, 0])).sum() / (2 if active else 3)  # []
        torch.testing.assert_close(raw[0], expected_raw)
    actual_grad = torch.autograd.grad(loss, pred, retain_graph=True)[0]  # [1,C,T,H,W] or [C,T,H,W]
    expected_grad = torch.autograd.grad(expected, pred)[0]  # [1,C,T,H,W] or [C,T,H,W]
    torch.testing.assert_close(actual_grad, expected_grad)


def test_single_camera_wsm_among_other_transfer_controls() -> None:
    # Two [control, RGB] samples packed together. Only the second provides WSM supervision.
    caption = caption_body(time_s=0.0)
    tokens = [list(map(ord, text)) for text in ("Depth control", caption)]
    latents = [torch.zeros(1, 1, 3, 24, 24) for _ in range(4)]  # list[[1,C,T,H,W]]
    presence = torch.zeros(6, 9, 24, 24, dtype=torch.bool)  # [G,T,H,W]
    presence[2, :, -1, -1] = True  # a specific sign outside the caption ROI
    config = make_wsm_spatial_loss_config()
    config.allow_unweighted_batches = True
    counts, views = [2, 2], [1] * 4
    weights = build_spatial_loss_components(latents, counts, views, config, [None, presence])
    clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=latents,
        fps_vision=torch.tensor([10.0, 10.0]),
        num_vision_items_per_sample=counts,
        num_views_per_vision_item=views,
        vision_spatial_components=weights,
    )
    packed = pack_input_sequence(
        [SequencePlan(has_text=True, has_vision=True, text_view_ids=ids) for ids in (None, [0])],
        tokens,
        clean,
        torch.full((2, 1), 0.5),
        special_tokens={"eos_token_id": 1, "start_of_generation": 2, "end_of_generation": 3},
    )
    view = dict(
        camera="front",
        caption_field="caption_structured",
        caption=caption,
        time_offset_s=0.0,
        roi_annotations=prepare_caption_roi_metadata(caption, (384, 384), (384, 384)),
    )
    result, stats = prepare_multiview_caption_auxiliary(
        packed=packed,
        clean=clean,
        input_tokens=tokens,
        metadata=[None, json.dumps(dict(sample_id="wsm", views=[view]))],
        tokenizer=CharacterTokenizer(),
        temporal_compression=4,
        iteration=0,
        config=CaptionAuxiliaryConfig(roi_weighting_enabled=True),
    )
    assert stats["caption_roi_loss_target_fraction"] > 0
    assert result is not None and result[:3] == [None, None, None]
    target, base = result[3], weights[3]
    assert target is not None and base is not None and (target[0] > base[0]).any()
    torch.testing.assert_close(target[2, :, -1, -1], torch.full((3,), 4.0))


def test_no_caption_annotations_preserve_existing_wsm_components() -> None:
    components = [torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)]  # list[[G,T,H,W]]
    clean = GenerationDataClean(batch_size=1, is_image_batch=False, vision_spatial_components=components)
    result, stats = prepare_multiview_caption_auxiliary(
        packed=PackedSequence(),
        clean=clean,
        input_tokens=[],
        metadata=None,
        tokenizer=None,
        temporal_compression=4,
        iteration=60000,
        config=CaptionAuxiliaryConfig(roi_weighting_enabled=True),
    )
    assert result is components and stats == {}


@pytest.mark.parametrize("nested_first", [False, True])
@pytest.mark.parametrize("tracked", [False, True])
def test_nested_fields_do_not_replace_object_supervision(nested_first: bool, tracked: bool) -> None:
    observation = {"time_s": 2.0, "bbox_2d": [0, 0, 500, 500]}
    fields = {"description": 'A red "van"', **({"track": [observation]} if tracked else observation)}
    nested = {
        "states": [{"description": "Turning left.", "observed_at_s": [2.0]}],
        "actions": [{"description": "Moving.", "start": 0.0, "end": 3.0}],
    }
    obj = {**nested, **fields} if nested_first else {**fields, **nested}
    body = json.dumps({"dynamic_objects": [obj]}, indent=2)
    parsed = _parse_decomposed_caption(body)
    assert parsed is not None
    (result,) = parsed.dynamic_objects
    start, end = result.description_char_span
    assert json.loads('"' + body[start:end] + '"') == fields["description"]
    assert result.bbox_xyxy == (0, 0, 500, 500)
    assert json.loads(body[slice(*result.bbox_char_span)]) == observation["bbox_2d"]
    assert result.bbox_reference_time_s == 2.0


def test_nested_object_lists_are_not_top_level_annotations() -> None:
    body = json.dumps(
        {"metadata": {"dynamic_objects": [{"description": "Not an annotation", "bbox_2d": [0, 0, 500, 500]}]}}
    )
    parsed = _parse_decomposed_caption(body)
    assert parsed is not None
    assert parsed.dynamic_objects == []
