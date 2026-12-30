# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Multiview items of ``MoTPipelineExecutor.generate_latents`` (RF-032-MV MV3, the ``multiview=`` hooks).

On the sibling tests' tiny composition (causal fake VAE with temporal stride 4, recording denoiser, fake chat tokenizer)
these CPU tests pin what the original multiview Transfer batch did (``_get_multiview_sample_data``, inference.py:1904-2142;
omni_mot_model.py:5069-5135, :5204-5329, :2869-2943, :5871-5879):

* every item -- the camera-major uint8 control and target ``[3,V*F,H,W]`` -- is encoded per camera, each view normalized
  on its own to fp32 ``/127.5 - 1`` (the exact tensors the VAE receives), in item order; the latents are camera-major
  with ``V`` times the per-view latent frames; the generated target has that shape;
* the pack carries ``num_views_per_vision_item = [V, V]`` (T2's), the rig view ids per item, ``text_view_ids = range(V)``
  and one caption per camera, the unconditional side one empty (or the negative) caption per camera; the per-view
  captions reach the network as separate documents (text id count = the sum of the captions' framed lengths);
* the refusals: per-view captions off the multiview pathway (the original's message), a multiview sample without its
  control entry (D23), mismatched view counts / caption counts / frame counts, missing camera ids on a rig model.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot import generate_latents_action_test as action_fixtures
from cosmos_framework.trainer.pipelines.mot import multiview_generation as mg
from cosmos_framework.trainer.pipelines.mot.editing_items_regression_test import (
    _encode_shapes,
    _record_packs,
)
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor
from cosmos_framework.trainer.pipelines.mot.video_prefix_conditioning_regression_test import (
    COMMON,
    HEIGHT,
    T2V_REQUEST,
    WIDTH,
    _build_executor,
    _TextTokenizer,
    _VideoTokenizer,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

V, F = 2, 5  # two cameras, five frames per view: the fake VAE's stride 4 gives 2 latent frames per view, 4 per item
CAMERA_IDS = [5, 0]  # cross_left, front_wide: non-canonical request order, as the eval bundle lists them
NUM_VIEW_EMBEDDINGS = 12
REQUEST: dict[str, Any] = dict(T2V_REQUEST, prompts=["merged prompt"], num_frames=F)


def _executor(
    path: Path, *, joint: str = "multiview", num_view_embeddings: int = NUM_VIEW_EMBEDDINGS
) -> MoTPipelineExecutor:
    executor = _build_executor(path)
    executor.pipeline.config.joint_attn_implementation = joint
    executor.pipeline.config.diffusion_expert_config.num_view_embeddings = num_view_embeddings
    return executor


def _camera_major(seed: int, *, frames: int = F) -> torch.Tensor:  # [3,V*frames,H,W] uint8
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (3, V * frames, HEIGHT, WIDTH), generator=generator, dtype=torch.uint8)


def _control(*, cg: float = 1.0, frames: int = F, views: list[int] | None = None) -> dict[str, Any]:
    """The control entry the multiview driver hands over: one uint8 camera-major control item and target."""
    return {
        "items": [_camera_major(1, frames=frames)],
        "weights": [1.0],
        "target": _camera_major(2, frames=frames),
        "condition_frame_indexes": [],
        "share_vision_temporal_positions": True,
        "num_views_per_vision_item": [V, V] if views is None else views,
        "control_guidance": cg,
        "control_guidance_interval": None,
    }


def _multiview(**overrides: Any) -> dict[str, Any]:
    entry = {
        "num_views": V,
        "frames_per_view": F,
        "camera_ids": CAMERA_IDS,
        "captions": ["the left camera", "the front camera"],
        "negative_caption": None,
    }
    return entry | overrides


def _generate(executor: MoTPipelineExecutor, **overrides: Any) -> list[torch.Tensor]:
    options = COMMON | REQUEST | overrides
    prompts = options.pop("prompts")
    executor.pipeline.net.calls.clear()
    executor.pipeline.video_tokenizer.encode_shapes.clear()
    executor.pipeline.video_tokenizer.encode_inputs.clear()
    return executor.generate_latents(prompts, **options)


def _uncond_text(packs: list[Any], cond: list[list[int]]) -> list[list[int]]:
    """The token lists of the first pack that is not the conditional one (the unconditional branch of a guided step)."""
    texts = {tuple(map(tuple, pack.text)) for pack in packs}
    assert len(texts) == 2, "expected exactly the conditional and the unconditional token lists"
    return next(pack.text for pack in packs if pack.text != cond)


def _normalized_view(item: torch.Tensor, view: int) -> torch.Tensor:  # [1,3,F,H,W] fp32
    """The original per-view normalization (sensor_encoder.normalize_uint8_item): fp32 levels ``/127.5 - 1``."""
    return (item[:, view * F : (view + 1) * F].to(torch.float32) / 127.5 - 1.0)[None]


def test_items_are_encoded_per_camera_in_item_order_and_the_target_is_camera_major(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    control = _control()
    (latent,) = _generate(executor, control=[control], multiview=[_multiview()])
    tokenizer = executor.pipeline.video_tokenizer
    # 2 items x 2 views, one encode per view at the per-view length, control first.
    assert _encode_shapes(executor) == [(1, 3, F, HEIGHT, WIDTH)] * (2 * V)
    expected = [_normalized_view(control["items"][0], 0), _normalized_view(control["items"][0], 1)]
    expected += [_normalized_view(control["target"], 0), _normalized_view(control["target"], 1)]
    for received, wanted in zip(tokenizer.encode_inputs, expected, strict=True):
        assert received.dtype == torch.float32
        torch.testing.assert_close(received, wanted, rtol=0, atol=0)
    assert latent.shape == (1, 2, V * tokenizer.get_latent_num_frames(F), HEIGHT // 16, WIDTH // 16)
    data = packs[0].data
    assert data.num_vision_items_per_sample == [2]
    assert data.num_views_per_vision_item == [V, V]
    assert data.control_weights == [[1.0]]
    assert [ids.tolist() for ids in data.vision_view_ids] == [CAMERA_IDS, CAMERA_IDS]
    assert [tuple(x.shape) for x in data.x0_tokens_vision] == [(1, 2, 2 * V, HEIGHT // 16, WIDTH // 16)] * 2
    assert packs[0].plans[0].text_view_ids == [0, 1]
    assert packs[0].plans[0].share_vision_temporal_positions is True


def test_uint8_items_reach_the_per_view_encode_on_the_host_and_floating_items_on_the_device() -> None:
    # A host-resident uint8 item (multiview.optimize_raw_pixel_memory) is moved one camera at a time by the per-view
    # normalization, so encode_items must not move the whole item first; floating items still move to the device whole.
    tokenizer = SimpleNamespace(
        spatial_compression_factor=16, latent_ch=2, get_latent_num_frames=lambda n: (n - 1) // 4 + 1
    )
    received: list[torch.device] = []

    def encode(state: torch.Tensor, *, num_views: int) -> torch.Tensor:  # state: [1,3,V*F,H,W]
        received.append(state.device)
        return torch.zeros(1, 2, num_views * tokenizer.get_latent_num_frames(F), HEIGHT // 16, WIDTH // 16)

    pipeline: Any = SimpleNamespace(device=torch.device("meta"), video_tokenizer=tokenizer, _encode_vision_item=encode)
    request = mg.MultiviewRequest(num_views=V, frames_per_view=F, camera_ids=None, captions=None, negative_caption=None)
    mg.encode_items(
        pipeline, request, [_camera_major(1), _camera_major(2).float()], sample_height=HEIGHT, sample_width=WIDTH
    )
    assert received == [torch.device("cpu"), torch.device("meta")]


def test_per_view_captions_pack_one_caption_per_camera_and_empty_negatives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    tokenize = executor.pipeline.tokenize_caption
    _generate(executor, control=[_control()], multiview=[_multiview()])
    cond = packs[0].text
    assert cond == [tokenize("the left camera"), tokenize("the front camera")]
    # guidance 1.5: the unconditional branch packs the same plans against the negative captions.
    assert _uncond_text(packs, cond) == [tokenize(""), tokenize("")]
    assert tokenize("merged prompt") not in cond  # the sample prompt is not tokenized on the per-view path
    # The network sees the captions as separate documents: its text id count is the sum of the framed captions.
    single_executor = _executor(tmp_path)
    _generate(single_executor, control=[_control()], multiview=[_multiview(captions=None)])
    framing = single_executor.pipeline.net.calls[0][0] - len(tokenize("merged prompt"))
    assert framing > 0
    assert executor.pipeline.net.calls[0][0] == (
        len(tokenize("the left camera")) + len(tokenize("the front camera")) + V * framing
    )


def test_negative_caption_is_repeated_per_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    tokenize = executor.pipeline.tokenize_caption
    _generate(executor, control=[_control()], multiview=[_multiview(negative_caption="blurry")])
    assert _uncond_text(packs, packs[0].text) == [tokenize("blurry"), tokenize("blurry")]


def test_without_captions_the_sample_prompt_packs_once_and_text_view_ids_stay_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path, joint="two_way")  # single-caption multiview needs no multiview attention
    packs = _record_packs(monkeypatch, executor)
    _generate(executor, control=[_control()], multiview=[_multiview(captions=None)])
    assert packs[0].text == [executor.pipeline.tokenize_caption("merged prompt")]
    assert packs[0].plans[0].text_view_ids is None
    assert packs[0].data.num_views_per_vision_item == [V, V]


def test_rig_view_ids_are_skipped_on_a_model_without_view_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _executor(tmp_path, num_view_embeddings=0)
    packs = _record_packs(monkeypatch, executor)
    _generate(executor, control=[_control()], multiview=[_multiview(camera_ids=None)])
    assert packs[0].data.vision_view_ids is None


def test_a_vision_only_call_is_untouched(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    plain = _generate(executor)
    with_none = _generate(executor, multiview=None)
    with_all_none = _generate(executor, multiview=[None])
    torch.testing.assert_close(plain, with_none, rtol=0, atol=0)
    torch.testing.assert_close(plain, with_all_none, rtol=0, atol=0)


def test_a_hint_less_sample_encodes_its_target_as_the_one_camera_major_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G1 (RF-032-MV D23 lifted): without a control entry the multiview request's ``target`` is the sample's one vision
    item (inference.py:1960-1962), encoded per camera; the pack carries ``num_views_per_vision_item = [V]`` (legacy derives it
    from sample_n_views), no control weights, the rig ids once, and the merged prompt packs once."""
    executor = _executor(tmp_path, joint="two_way")
    packs = _record_packs(monkeypatch, executor)
    target = _camera_major(2)
    (latent,) = _generate(executor, multiview=[_hintless(_multiview(captions=None, target=target), indexes=[0])])
    tokenizer = executor.pipeline.video_tokenizer
    assert _encode_shapes(executor) == [(1, 3, F, HEIGHT, WIDTH)] * V
    for received, wanted in zip(
        tokenizer.encode_inputs, [_normalized_view(target, 0), _normalized_view(target, 1)], strict=True
    ):
        torch.testing.assert_close(received, wanted, rtol=0, atol=0)
    assert latent.shape == (1, 2, V * tokenizer.get_latent_num_frames(F), HEIGHT // 16, WIDTH // 16)
    data = packs[0].data
    assert data.num_vision_items_per_sample is None and data.control_weights is None
    assert data.num_views_per_vision_item == [V]
    assert [ids.tolist() for ids in data.vision_view_ids] == [CAMERA_IDS]
    assert [tuple(x.shape) for x in data.x0_tokens_vision] == [(1, 2, 2 * V, HEIGHT // 16, WIDTH // 16)]
    assert packs[0].text == [executor.pipeline.tokenize_caption("merged prompt")]
    assert packs[0].plans[0].text_view_ids is None
    # the plan facts of the hint-less entry (legacy SequencePlan :1996-2003; control_plans on the hinted path)
    assert packs[0].plans[0].condition_frame_indexes_vision == [0]
    assert packs[0].plans[0].share_vision_temporal_positions is True


def test_a_uint8_item_reaches_the_per_view_seam_where_the_request_staged_it() -> None:
    """tracked change follow-up 3f: ``encode_items`` hands a uint8 camera-major item to the per-view seam as the original took its
    batch item -- the seam moves one camera at a time (``_encode_vision_item``), so an item the request kept on the host
    (``multiview.optimize_raw_pixel_memory``, inference.py:2200-2201) is never on the device whole; a floating item is
    tokenizer-native, the seam encodes it as it is, and it goes to the device first."""

    class _Tokenizer:
        spatial_compression_factor = 16
        latent_ch = 2

        @staticmethod
        def get_latent_num_frames(count: int) -> int:
            return 1 + (count - 1) // 4

    class _Pipeline:
        video_tokenizer = _Tokenizer()

        def __init__(self) -> None:
            self.device_reads = 0
            self.states: list[torch.Tensor] = []

        @property
        def device(self) -> torch.device:
            self.device_reads += 1
            return torch.device("cpu")

        def _encode_vision_item(self, state: torch.Tensor, *, num_views: int) -> torch.Tensor:
            self.states.append(state)
            return torch.zeros(1, 2, num_views * 2, HEIGHT // 16, WIDTH // 16)

    request = mg.MultiviewRequest(num_views=V, frames_per_view=F, camera_ids=None, captions=None, negative_caption=None)
    pipeline, item = _Pipeline(), _camera_major(3)
    (latent,) = mg.encode_items(pipeline, request, [item], sample_height=HEIGHT, sample_width=WIDTH)
    (state,) = pipeline.states
    assert pipeline.device_reads == 0 and state.dtype is torch.uint8 and state.data_ptr() == item.data_ptr()
    assert tuple(state.shape) == (1, 3, V * F, HEIGHT, WIDTH) and latent.dtype is torch.float32
    mg.encode_items(pipeline, request, [item.float() / 127.5 - 1.0], sample_height=HEIGHT, sample_width=WIDTH)
    assert pipeline.device_reads == 1 and pipeline.states[1].is_floating_point()


def _hintless(entry: dict[str, Any], *, indexes: list[int] | None = None, share: bool = True) -> dict[str, Any]:
    """The hint-less multiview entry: the target item plus the plan facts the control entry otherwise carries (G1)."""
    return entry | {
        "condition_frame_indexes": [] if indexes is None else indexes,
        "share_vision_temporal_positions": share,
    }


def test_refusals(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    # G1: the D23 refusal of this node became the target requirement of a hint-less request, and its converse
    with pytest.raises(ValueError, match="needs its camera-major target item"):
        _generate(executor, multiview=[_multiview()])
    with pytest.raises(ValueError, match="needs its camera-major target item"):  # the plan facts travel with the target
        _generate(executor, multiview=[_multiview(captions=None, target=_camera_major(2))])
    with pytest.raises(ValueError, match="must not carry"):
        _generate(executor, control=[_control()], multiview=[_hintless(_multiview(target=_camera_major(2)))])
    with pytest.raises(ValueError, match="must hold num_views"):
        _generate(executor, multiview=[_hintless(_multiview(captions=None, target=_camera_major(2, frames=F + 1)))])
    with pytest.raises(ValueError, match="must be a uint8 tensor"):  # the original's target item is uint8
        _generate(executor, multiview=[_hintless(_multiview(captions=None, target=_camera_major(2).float() / 255.0))])
    with pytest.raises(ValueError, match="must index the per-view frames"):
        _generate(executor, multiview=[_hintless(_multiview(captions=None, target=_camera_major(2)), indexes=[F])])
    with pytest.raises(ValueError, match="matching lengths"):
        _generate(executor, control=[_control()], multiview=[_multiview(), _multiview()])
    with pytest.raises(ValueError, match="exact keys"):
        _generate(executor, control=[_control()], multiview=[_multiview(extra=1)])
    with pytest.raises(ValueError, match="received 1 captions for 2 camera views"):
        _generate(executor, control=[_control()], multiview=[_multiview(captions=["one"])])
    with pytest.raises(ValueError, match="one physical camera id per view"):
        _generate(executor, control=[_control()], multiview=[_multiview(camera_ids=[0])])
    with pytest.raises(ValueError, match="negative caption needs per-view captions"):
        _generate(executor, control=[_control()], multiview=[_multiview(captions=None, negative_caption="x")])
    with pytest.raises(ValueError, match="num_views_per_vision_item must equal the multiview request's num_views"):
        _generate(executor, control=[_control(views=[1, 1])], multiview=[_multiview()])
    # T != V * F: the item carries one frame too many per the declared geometry.
    with pytest.raises(ValueError, match=r"Multiview vision length must equal num_views \* frames_per_view"):
        _generate(executor, control=[_control(frames=F + 1)], multiview=[_multiview()])
    # The original's rig rule: a model with view embeddings needs the camera ids of every RGB sample.
    with pytest.raises(
        ValueError,
        match=r"Physical camera ids \(rig view embeddings, mask.radar_visible_cameras\) require view_indices_selection",
    ):
        _generate(executor, control=[_control()], multiview=[_multiview(camera_ids=None)])
    # Per-view captions off the multiview pathway (omni_mot_model.py:2321-2340).
    two_way = _executor(tmp_path, joint="two_way")
    with pytest.raises(ValueError, match="attend view-scoped only on the multiview pathway"):
        _generate(two_way, control=[_control()], multiview=[_multiview()])
    assert _encode_shapes(two_way) == []  # refused before any encode


def test_a_view_completion_request_marks_the_known_cameras_in_the_plan_and_the_other_plans_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1 (RF-032-MV D3 lifted): ``condition_view_indexes`` on the multiview entry becomes the plan's
    ``condition_view_indexes_vision`` (legacy inference.py:1996-2003; the packer twin unions the known view's latent frames,
    packers.py:146-200, :767-785); an entry without the key leaves the plan objects untouched."""
    executor = _executor(tmp_path)
    packs = _record_packs(monkeypatch, executor)
    _generate(executor, control=[_control()], multiview=[_multiview(condition_view_indexes=[1])])
    plan = packs[0].plans[0]
    assert plan.condition_view_indexes_vision == [1] and plan.condition_frame_indexes_vision == []
    assert plan.share_vision_temporal_positions is True and plan.text_view_ids == [0, 1]
    assert packs[0].data.num_views_per_vision_item == [V, V]
    # helper level: the key is optional and the plan objects of a request without it are the same objects
    plans = [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])]
    request = mg._request(_multiview(captions=None))
    assert request.condition_view_indexes is None
    assert mg.multiview_plans([request], plans, joint_attn_implementation="two_way")[0] is plans[0]
    completed = mg._request(_multiview(captions=None, condition_view_indexes=[0]))
    assert completed.condition_view_indexes == (0,)
    (completed_plan,) = mg.multiview_plans([completed], plans, joint_attn_implementation="two_way")
    assert completed_plan.condition_view_indexes_vision == [0] and completed_plan.condition_frame_indexes_vision == [0]


# --- batched CFG on a camera-pose sample (tracked change follow-up) ------------------------------------------------------------------

POSE_ROWS, POSE_DIM, POSE_RAW_DIM, POSE_DOMAIN = V * (F - 1), action_fixtures.MAX_ACTION_DIM, 9, 2


def _pose_executor(path: Path) -> MoTPipelineExecutor:
    """The sibling action tests' ``action_gen`` composition (a denoiser that records the packed action tokens) on this
    module's video tokenizer."""
    executor = build_mot_inference_executor(
        action_fixtures._TokenRecordingDenoiser(), _VideoTokenizer(), _TextTokenizer(), action_fixtures._snapshot(path)
    )
    executor.pipeline.config.diffusion_expert_config.num_view_embeddings = NUM_VIEW_EMBEDDINGS
    return executor


def _pose(seed: int = 11, *, rows: int = POSE_ROWS) -> dict[str, Any]:
    """The ``camera_action`` entry the request layer builds (``camera_pose.action_metadata``)."""
    generator = torch.Generator().manual_seed(seed)
    action = torch.zeros(rows, POSE_DIM)
    action[:, :POSE_RAW_DIM] = torch.randn(rows, POSE_RAW_DIM, generator=generator)
    mask = torch.zeros(POSE_DIM, dtype=torch.bool)
    mask[:POSE_RAW_DIM] = True
    return {"action": action, "raw_action_dim": POSE_RAW_DIM, "action_valid_mask": mask, "domain_id": POSE_DOMAIN}


def _pose_entry(pose: dict[str, Any] | None, **overrides: Any) -> dict[str, Any]:
    entry = _multiview(captions=None, target=_camera_major(2), **overrides)
    if pose is not None:
        entry["camera_action"] = pose
    return _hintless(entry, indexes=[0])


def test_batched_cfg_repeats_the_view_and_pose_fields_on_the_doubled_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """legacy ``_duplicate_gen_data_clean`` (omni_mot_model.py 2cb149ac10a :4033-4067) repeats EVERY per-item list of the
    batch for the one doubled forward of ``use_batched_cfg``; a hint-less multiview sample takes that fast path (no control
    postprocess), so the doubled data keeps its view counts, rig view ids and the pose action's view count, and the result
    is the sequential one."""
    pose = {**_pose(), "action_stream_view_index": [1, 1]}
    (sequential,) = _generate(_pose_executor(tmp_path), multiview=[_pose_entry(pose)])
    (tmp_path / "batched").mkdir()
    executor = _pose_executor(tmp_path / "batched")
    velocity = executor.pipeline._velocity
    forwards: list[tuple[list[SequencePlan], GenerationDataClean]] = []

    def recording(items: Any, timestep: Any, tokens: Any, plans: Any, data: Any, *args: Any, **kwargs: Any) -> Any:
        forwards.append((list(plans), data))
        return velocity(items, timestep, tokens, plans, data, *args, **kwargs)

    monkeypatch.setattr(executor.pipeline, "_velocity", recording)
    (batched,) = _generate(executor, multiview=[_pose_entry(pose)], use_batched_cfg=True)
    assert len(forwards) == COMMON["num_steps"]  # every guided step is one doubled forward
    for plans, data in forwards:
        assert data.batch_size == 2 and [plan.has_action for plan in plans] == [True, True]
        assert data.num_views_per_vision_item == [V, V]
        assert [ids.tolist() for ids in data.vision_view_ids] == [CAMERA_IDS, CAMERA_IDS]
        assert data.num_views_per_action_item == [V, V]
        assert data.action_stream_views == [(1, 1), (1, 1)]
    assert torch.equal(batched, sequential)
    # helper level: the lists repeat (also the rotary CaPE poses of a sensor-rig sample), an absent one stays absent
    assert mg.doubled_multiview_data_fields(forwards[0][1])["num_views_per_action_item"] == [V] * 4
    poses = torch.eye(4).expand(V, 4, 4)  # [V,4,4]
    rig = GenerationDataClean(batch_size=1, is_image_batch=False, rotary_cape_poses_per_sample=[poses])
    doubled = mg.doubled_multiview_data_fields(rig)["rotary_cape_poses_per_sample"]
    assert len(doubled) == 2 and all(item is poses for item in doubled)
    mixed = GenerationDataClean(batch_size=2, is_image_batch=False, sample_has_sensor_layout=[True, False])
    assert mg.doubled_multiview_data_fields(mixed)["sample_has_sensor_layout"] == [True, False, True, False]
    plain = mg.doubled_multiview_data_fields(GenerationDataClean(batch_size=1, is_image_batch=False))
    assert plain == {
        "num_views_per_vision_item": None,
        "vision_view_ids": None,
        "num_views_per_action_item": None,
        "action_stream_views": None,
        "rotary_cape_poses_per_sample": None,
        "camera_pose_sets": None,
        "sample_has_sensor_layout": None,
    }


def test_view_completion_refusals(tmp_path: Path) -> None:
    executor = _executor(tmp_path)
    # legacy inference.py:1985-1986: completion is a transfer sample -- the key never rides on a hint-less request
    with pytest.raises(ValueError, match="rides with a control request"):
        _generate(
            executor,
            multiview=[_hintless(_multiview(captions=None, target=_camera_major(2)) | {"condition_view_indexes": [0]})],
        )
    with pytest.raises(ValueError, match=r"must be unique camera indexes in \[0, 2\)"):
        _generate(executor, control=[_control()], multiview=[_multiview(condition_view_indexes=[2])])
    with pytest.raises(ValueError, match=r"must be unique camera indexes in \[0, 2\)"):
        _generate(executor, control=[_control()], multiview=[_multiview(condition_view_indexes=[0, 0])])
    assert _encode_shapes(executor) == []  # refused before any encode


def test_latent_frames_and_request_helpers() -> None:
    class _Tokenizer:
        @staticmethod
        def get_latent_num_frames(count: int) -> int:
            return 1 + (count - 1) // 4

    request = mg.MultiviewRequest(
        num_views=11, frames_per_view=93, camera_ids=None, captions=None, negative_caption=None
    )
    assert mg.latent_frames([request], [24], _Tokenizer()) == [11 * 24]
    assert mg.latent_frames(None, [24], _Tokenizer()) == [24]
    assert mg.multiview_requests(None, count=1, controls=None) is None
    assert mg.multiview_requests([None], count=1, controls=None) is None
    with pytest.raises(ValueError, match="mixed batches are refused"):
        mg.multiview_requests([_multiview(), None], count=2, controls=None)
    with pytest.raises(ValueError, match="must be positive"):
        mg.multiview_requests([_multiview(num_views=0)], count=1, controls=None)


def test_stream_count_and_mount_order_survive_cfg_with_ordinary_camera_actions() -> None:
    wrist = {**_pose(rows=3 * (F - 1)), "action_stream_view_index": [0, 1, 1]}
    requests = [mg._request(_pose_entry(pose)) for pose in (wrist, _pose())]
    data = GenerationDataClean(
        batch_size=2, is_image_batch=False, fps_vision=[24.0, 24.0], x0_tokens_vision=[torch.zeros(1), torch.zeros(1)]
    )
    data = mg.with_multiview_data(data, requests, num_view_embeddings=0)
    fields = mg.doubled_multiview_data_fields(data)
    assert fields["num_views_per_action_item"] == [3, 2, 3, 2]
    assert fields["action_stream_views"] == [(0, 1, 1), (), (0, 1, 1), ()]


@pytest.mark.parametrize("mounts", [None, (1, 0, 1)])
def test_pose_cape_survives_generate_latents_and_batched_cfg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mounts: tuple[int, ...] | None
) -> None:
    from cosmos_framework.data.generator.conditioning.camera_pose_sets import CameraPoseConfig

    executor = _pose_executor(tmp_path)
    executor.pipeline.config.camera_pose = CameraPoseConfig(method="rotary_cape")
    poses = torch.eye(4).repeat(V, 1, 1)
    poses[1, 0, 3] = 1.75
    blocks = V if mounts is None else len(mounts)
    rows = blocks * (F - 1)
    action = _pose(rows=rows)
    if mounts is not None:
        action["action_stream_view_index"] = mounts
    entry = _pose_entry(action, camera_geometry={"camera_keys": ["front", "wrist"], "sample_cape_poses": poses})
    velocity = executor.pipeline._velocity
    forwards = []

    def recording(items: Any, timestep: Any, tokens: Any, plans: Any, data: Any, *args: Any, **kwargs: Any) -> Any:
        assert data.num_views_per_action_item == [blocks, blocks]
        assert all(plan.condition_frame_indexes_action == list(range(rows)) for plan in plans)
        forwards.append(data.camera_pose_sets)
        return velocity(items, timestep, tokens, plans, data, *args, **kwargs)

    monkeypatch.setattr(executor.pipeline, "_velocity", recording)
    _generate(executor, multiview=[entry], use_batched_cfg=True)
    assert len(forwards) == COMMON["num_steps"]
    for pair in forwards:
        assert len(pair) == 2
        for pose in pair:
            torch.testing.assert_close(pose.views, poses)
            torch.testing.assert_close(pose.streams, poses if mounts is None else poses[list(mounts)])
    if mounts is not None:
        action["action"] = _pose()["action"]
        with pytest.raises(ValueError, match=f"need {rows}"):
            _generate(executor, multiview=[entry], use_batched_cfg=True)
    with pytest.raises(ValueError, match="require camera_geometry"):
        _generate(executor, multiview=[_pose_entry(_pose())], use_batched_cfg=True)
