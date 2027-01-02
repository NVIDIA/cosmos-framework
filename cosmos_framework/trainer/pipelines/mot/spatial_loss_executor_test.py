# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The actual MoT loss entry consumes masks and leaves LiDAR supervision unchanged."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist

from cosmos_framework.configs.base.defaults.spatial_loss import SpatialLossConfig
from cosmos_framework.data.generator.conditioning.data_and_condition import (
    SPATIAL_PRESENCE_KEY,
    GenerationDataClean,
)
from cosmos_framework.data.sequence_packing.common.sequence import SequencePlan
from cosmos_framework.datasets.generator.multiview.wsm_spatial_config import WSM_GROUPS
from cosmos_framework.trainer.pipelines.mot.batch_transport import (
    broadcast_prepared_batch,
    prepare_batch_transport,
)
from cosmos_framework.trainer.pipelines.mot.caption_auxiliary import build_roi_loss_components
from cosmos_framework.trainer.pipelines.mot.config import CaptionAuxiliaryConfig
from cosmos_framework.trainer.pipelines.mot.executor import MoTPipelineExecutor

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class UnitFlow:
    def train_time_weight(self, time: torch.Tensor, kwargs: dict[str, Any]) -> torch.Tensor:  # [B,T] -> [B,T]
        return torch.ones_like(time, **kwargs)  # [B,T]


@pytest.mark.parametrize("roi_enabled", [False, True])
def test_executor_applies_rgb_weights_without_reweighting_lidar(roi_enabled: bool) -> None:
    weights = torch.zeros(2, 1, 1, 2)  # [G,T,H,W]
    weights[1, 0, 0, 0], weights[0, 0, 0, 1] = 4, 0.25  # [], []
    if roi_enabled:
        roi = torch.tensor([[[False, True]]])  # [T,H,W]
        weights = build_roi_loss_components(roi, weights, target_share=0.2, max_multiplier=32)  # [G,T,H,W]
    clean = GenerationDataClean(batch_size=1, is_image_batch=False, vision_spatial_components=[weights])
    payload = MoTPipelineExecutor._pack_training_payload([], [], clean, {}, None, [])
    restored = MoTPipelineExecutor._unpack_training_payload(payload)[2]
    torch.testing.assert_close(restored.vision_spatial_components[0], weights)
    config = SimpleNamespace(
        spatial_loss=SpatialLossConfig(("base", "detail"), {"base": 0.25, "detail": 4.0}, {"detail": 0}),
        causal_training_strategy="none",
        vision_gen=True,
        lidar_state_ch=128,
        radar_state_ch=None,
        action_gen=False,
        sound_gen=False,
        rectified_flow_training_config=SimpleNamespace(
            normalize_loss_by_active=False,
            exclude_fully_conditioned_items=False,
            image_loss_scale=None,
            loss_scale=1.0,
            lidar_loss_scale=2.0,
            loss_reduction_mode="local_item_mean",
        ),
    )
    model = SimpleNamespace(
        config=config,
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
        rectified_flow_image=UnitFlow(),
        rectified_flow_video=UnitFlow(),
        _get_load_balancing_loss_meshes=lambda: (None, None),
        _loss_averaging_group=lambda: (None, 1),
        _record_optimizer_window_modality_activity=lambda *_: None,
    )
    model.pipeline = model
    vision = torch.tensor([[[[2.0, 3.0]]]], requires_grad=True)  # [C,T,H,W]
    lidar = torch.full((1, 1, 1, 1), 4.0, requires_grad=True)  # [C,T,H,W]
    stream = SimpleNamespace(
        condition_mask=[torch.zeros(1, 1, 1)], tokens=torch.zeros(1), mse_loss_indexes=torch.arange(1)
    )
    packed = SimpleNamespace(vision=stream, lidar=stream, action=None, sound=None)
    noised = SimpleNamespace(
        vt_target_vision=[torch.zeros_like(vision)],
        vt_target_lidar=[torch.zeros_like(lidar)],
        vision_spatial_components=restored.vision_spatial_components,
    )
    loss, metrics = MoTPipelineExecutor._compute_losses(
        model,
        {"preds_vision": [vision], "preds_lidar": [lidar]},
        packed,
        noised,
        torch.ones(1, 1),
        False,
        timesteps_lidar=torch.ones(1, 1),
        unweighted_vision_metrics=roi_enabled,
    )  # [], dict[str,Tensor]
    loss.backward()
    expected_rgb = 5.0 if roi_enabled else (4 * 4 + 9 * 0.25) / 4.25
    torch.testing.assert_close(loss, torch.tensor(expected_rgb + 2 * 16))
    torch.testing.assert_close(lidar.grad, torch.full_like(lidar, 16))
    assert "spatial_loss_share/detail" in metrics
    torch.testing.assert_close(metrics["flow_matching_loss_vision_uniform"], torch.tensor(6.5))
    noised.vision_spatial_components = None
    with pytest.raises(ValueError, match="spatial components are missing"):
        MoTPipelineExecutor._compute_losses(
            model, {"preds_vision": [vision], "preds_lidar": [lidar]}, packed, noised, torch.ones(1, 1), False
        )

    # Hybrid editing/short-radar batches explicitly keep the uniform objective.
    config.spatial_loss.allow_unweighted_batches = True
    compute_losses: Any = MoTPipelineExecutor._compute_losses
    uniform, uniform_metrics = compute_losses(
        model,
        {"preds_vision": [vision], "preds_lidar": [lidar]},
        packed,
        noised,
        torch.ones(1, 1),
        False,
        timesteps_lidar=torch.ones(1, 1),
    )  # [], dict[str,Tensor]
    torch.testing.assert_close(uniform, torch.tensor(6.5 + 2 * 16))
    assert not any(name.startswith("spatial_loss_") for name in uniform_metrics)

    if roi_enabled:
        # A caption-only batch in the same hybrid job has one ROI component and no WSM class shares.
        roi_mask = torch.tensor([[[False, True]]])  # [T,H,W]
        weights = build_roi_loss_components(roi_mask, None, target_share=0.8, max_multiplier=32)  # [1,T,H,W]
        noised.vision_spatial_components = [weights]
        roi_loss, roi_metrics = compute_losses(
            model,
            {"preds_vision": [vision], "preds_lidar": [lidar]},
            packed,
            noised,
            torch.ones(1, 1),
            False,
            timesteps_lidar=torch.ones(1, 1),
            unweighted_vision_metrics=True,
            roi_only_components=True,
        )  # [], dict[str,Tensor]
        torch.testing.assert_close(roi_loss, torch.tensor(0.2 * 4 + 0.8 * 9 + 2 * 16))
        assert not any(name.startswith("spatial_loss_") for name in roi_metrics)


def test_cp_transport_preserves_mixed_spatial_payload(tmp_path: Path) -> None:
    weights = torch.ones(6, 4, 8, 8)  # [G,V*LT,H,W], exceeds the small-tensor header threshold
    clean = GenerationDataClean(batch_size=2, is_image_batch=False, vision_spatial_components=[None, weights, None])
    payload = MoTPipelineExecutor._pack_training_payload([], [], clean, {}, None, [])
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        assert dist.group.WORLD is not None
        received = broadcast_prepared_batch(prepare_batch_transport(payload), dist.group.WORLD, 0)
        restored = MoTPipelineExecutor._unpack_training_payload(received)[2].vision_spatial_components
        assert restored is not None and restored[0] is None and restored[2] is None
        torch.testing.assert_close(restored[1], weights)
    finally:
        dist.destroy_process_group()


def _make_prepare_executor(
    *,
    spatial_loss: SpatialLossConfig | dict[str, Any] | None,
    roi_weighting_enabled: bool,
    gen_data_clean: GenerationDataClean,
) -> SimpleNamespace:
    config = SimpleNamespace(
        spatial_loss=spatial_loss,
        caption_auxiliary=CaptionAuxiliaryConfig(roi_weighting_enabled=roi_weighting_enabled),
        causal_training_strategy="none",
        vision_gen=True,
        lidar_state_ch=None,
        radar_state_ch=None,
        action_gen=False,
        sound_gen=False,
        rectified_flow_training_config=SimpleNamespace(
            hr_sr_loss_scale=1.0,
            normalize_loss_by_active=False,
            exclude_fully_conditioned_items=False,
            image_loss_scale=None,
            loss_scale=1.0,
            loss_reduction_mode="local_item_mean",
        ),
    )
    pipeline = SimpleNamespace(
        input_video_key="video",
        input_image_key="images",
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
        _apply_per_view_caption_plan=lambda _batch, _plans: None,
        get_data_and_condition=lambda _batch, **_kwargs: gen_data_clean,
    )
    executor = SimpleNamespace(
        config=config,
        pipeline=pipeline,
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
        rectified_flow_image=UnitFlow(),
        rectified_flow_video=UnitFlow(),
        _load_and_tokenize_text_data=lambda _batch, _iter: [[]],
        _prepare_high_resolution_training_batch=lambda _batch, _plans: None,
        memory_init_training=lambda clean, _batch, _tokens: (clean, {}),
        _get_load_balancing_loss_meshes=lambda: (None, None),
        _loss_averaging_group=lambda: (None, 1),
        _record_optimizer_window_modality_activity=lambda *_: None,
    )
    executor._spatial_loss_config = lambda: MoTPipelineExecutor._spatial_loss_config(executor)
    executor._target_spatial_components = lambda clean, presence: MoTPipelineExecutor._target_spatial_components(
        executor, clean, presence
    )
    return executor


def test_executor_coexists_multi_ref_face_and_wsm_spatial_loss(tmp_path: Path) -> None:
    face_config = SpatialLossConfig(
        group_names=("background", "face"),
        group_weights={"background": 1.0, "face": 11.0},
        group_priority={"face": 0},
        allow_unweighted_batches=True,
    )

    # 1. Multi-reference face-box batch (SPATIAL_PRESENCE_KEY without caption_auxiliary):
    # Sample 0 has 3 vision items of mismatched shapes (2 refs + 1 target [1,1,1,1,2]); sample 1 has None presence.
    face_latents = [
        torch.zeros(1, 1, 1, 3, 5),
        torch.zeros(1, 1, 1, 2, 4),
        torch.zeros(1, 1, 1, 1, 2),
        torch.zeros(1, 1, 1, 1, 2),
    ]
    face_clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=True,
        x0_tokens_vision=face_latents,
        num_vision_items_per_sample=[3, 1],
        num_views_per_vision_item=[1, 1, 1, 1],
    )
    face_presence = torch.tensor([[[[True, False]]], [[[False, True]]]], dtype=torch.bool)  # [2,1,1,2]
    face_executor = _make_prepare_executor(
        spatial_loss=face_config,
        roi_weighting_enabled=True,
        gen_data_clean=face_clean,
    )
    _, _, prepared_face, face_mem, _, _ = MoTPipelineExecutor._prepare_training_data(
        face_executor,
        {
            "sequence_plan": [
                SequencePlan(has_text=True, has_vision=True),
                SequencePlan(has_text=True, has_vision=True),
            ],
            SPATIAL_PRESENCE_KEY: [face_presence, None],
        },
        iteration=0,
    )
    assert face_mem["spatial_loss_group_names"] == ("background", "face")
    assert prepared_face.vision_spatial_components is not None
    assert prepared_face.vision_spatial_components[:2] == [None, None]
    assert prepared_face.vision_spatial_components[3] is None
    face_target_comp = prepared_face.vision_spatial_components[2]
    assert face_target_comp is not None and face_target_comp.shape == (2, 1, 1, 2)
    torch.testing.assert_close(face_target_comp[0, 0, 0], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(face_target_comp[1, 0, 0], torch.tensor([0.0, 11.0]))

    # Compute loss on the face target and confirm 11x face weighting and ("background", "face") metrics.
    pred = torch.tensor([[[[2.0, 3.0]]]], requires_grad=True)  # errors: [4.0, 9.0]
    stream = SimpleNamespace(
        condition_mask=[torch.zeros(1, 1, 1)], tokens=torch.zeros(1), mse_loss_indexes=torch.arange(1)
    )
    packed = SimpleNamespace(vision=stream, lidar=None, action=None, sound=None)
    noised = SimpleNamespace(vt_target_vision=[torch.zeros_like(pred)], vision_spatial_components=[face_target_comp])
    compute_losses: Any = MoTPipelineExecutor._compute_losses
    face_loss, face_metrics = compute_losses(
        face_executor,
        {"preds_vision": [pred]},
        packed,
        noised,
        torch.ones(1, 1),
        True,
        vision_spatial_group_names=face_mem["spatial_loss_group_names"],
    )
    torch.testing.assert_close(face_loss, torch.tensor((1.0 * 4.0 + 11.0 * 9.0) / 12.0))
    assert "spatial_loss_share/face" in face_metrics
    assert "spatial_loss_share/background" in face_metrics

    # 2. WSM batch on the SAME executor (with face_config still set as config.spatial_loss!):
    # Carries both SPATIAL_PRESENCE_KEY (6 WSM groups) and caption_auxiliary ([None, json] mixed VET batch).
    wsm_latents = [torch.zeros(1, 1, 1, 1, 2) for _ in range(4)]
    wsm_clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=wsm_latents,
        num_vision_items_per_sample=[2, 2],
        num_views_per_vision_item=[1, 1, 1, 1],
    )
    wsm_presence = torch.zeros(len(WSM_GROUPS), 1, 1, 2, dtype=torch.bool)
    wsm_presence[0, 0, 0, 0] = True  # background (0.25)
    wsm_presence[2, 0, 0, 1] = True  # specific_sign (4.0)
    wsm_executor = _make_prepare_executor(
        spatial_loss=face_config,
        roi_weighting_enabled=True,
        gen_data_clean=wsm_clean,
    )
    _, _, prepared_wsm, wsm_mem, _, _ = MoTPipelineExecutor._prepare_training_data(
        wsm_executor,
        {
            "sequence_plan": [
                SequencePlan(has_text=True, has_vision=True),
                SequencePlan(has_text=True, has_vision=True),
            ],
            SPATIAL_PRESENCE_KEY: [None, wsm_presence],
            "caption_auxiliary": [None, '{"sample_id": "wsm", "views": []}'],
        },
        iteration=0,
    )
    assert wsm_mem["spatial_loss_group_names"] == WSM_GROUPS
    assert wsm_mem["caption_auxiliary"] == [None, '{"sample_id": "wsm", "views": []}']
    assert prepared_wsm.vision_spatial_components is not None
    assert prepared_wsm.vision_spatial_components[:3] == [None, None, None]
    wsm_target_comp = prepared_wsm.vision_spatial_components[3]
    assert wsm_target_comp is not None and wsm_target_comp.shape == (len(WSM_GROUPS), 1, 1, 2)

    # Verify WSM spatial_loss_group_names survives CP payload broadcast intact.
    payload = MoTPipelineExecutor._pack_training_payload([], [], prepared_wsm, wsm_mem, None, [])
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous_wsm", rank=0, world_size=1)
    try:
        assert dist.group.WORLD is not None
        received = broadcast_prepared_batch(prepare_batch_transport(payload), dist.group.WORLD, 0)
        _, _, _, restored_mem, _, _ = MoTPipelineExecutor._unpack_training_payload(received)
        assert restored_mem["spatial_loss_group_names"] == WSM_GROUPS
    finally:
        dist.destroy_process_group()

    # _compute_losses logs all 6 WSM group metrics (NOT 2-group face names) even though config.spatial_loss is face.
    wsm_noised = SimpleNamespace(vt_target_vision=[torch.zeros_like(pred)], vision_spatial_components=[wsm_target_comp])
    wsm_loss, wsm_metrics = compute_losses(
        wsm_executor,
        {"preds_vision": [pred]},
        packed,
        wsm_noised,
        torch.ones(1, 1),
        False,
        vision_spatial_group_names=wsm_mem["spatial_loss_group_names"],
    )
    torch.testing.assert_close(wsm_loss, torch.tensor((0.25 * 4.0 + 4.0 * 9.0) / 4.25))
    for group in WSM_GROUPS:
        assert f"spatial_loss_share/{group}" in wsm_metrics
    assert "spatial_loss_share/face" not in wsm_metrics


def test_executor_prepare_spatial_loss_unset_and_unweighted_guards() -> None:
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=True,
        x0_tokens_vision=[torch.zeros(1, 1, 1, 1, 2)],
        num_vision_items_per_sample=[1],
        num_views_per_vision_item=[1],
    )
    presence = torch.tensor([[[[True, False]]], [[[False, True]]]], dtype=torch.bool)

    plan = SequencePlan(has_text=True, has_vision=True)

    # Presence without caption_auxiliary when config.spatial_loss is None raises clearly.
    unset_executor = _make_prepare_executor(spatial_loss=None, roi_weighting_enabled=False, gen_data_clean=clean)
    with pytest.raises(ValueError, match="model.config.spatial_loss is unset"):
        MoTPipelineExecutor._prepare_training_data(
            unset_executor,
            {"sequence_plan": [plan], SPATIAL_PRESENCE_KEY: [presence]},
            iteration=0,
        )

    # WSM batch (with caption_auxiliary) works even when config.spatial_loss is None.
    wsm_presence = torch.zeros(len(WSM_GROUPS), 1, 1, 2, dtype=torch.bool)
    wsm_presence[0, 0, 0, 0] = True  # background (0.25)
    wsm_presence[2, 0, 0, 1] = True  # specific_sign (4.0)
    _, _, prepared_wsm, wsm_mem, _, _ = MoTPipelineExecutor._prepare_training_data(
        unset_executor,
        {
            "sequence_plan": [plan],
            SPATIAL_PRESENCE_KEY: [wsm_presence],
            "caption_auxiliary": ['{"sample_id": "wsm", "views": []}'],
        },
        iteration=0,
    )
    assert wsm_mem["spatial_loss_group_names"] == WSM_GROUPS
    assert prepared_wsm.vision_spatial_components is not None
    assert prepared_wsm.vision_spatial_components[0] is not None
    assert prepared_wsm.vision_spatial_components[0].shape == (len(WSM_GROUPS), 1, 1, 2)

    # _compute_losses applies batch vision_spatial_group_names even when config.spatial_loss is None.
    pred = torch.tensor([[[[2.0, 3.0]]]], requires_grad=True)  # errors: [4.0, 9.0]
    stream = SimpleNamespace(
        condition_mask=[torch.zeros(1, 1, 1)], tokens=torch.zeros(1), mse_loss_indexes=torch.arange(1)
    )
    packed = SimpleNamespace(vision=stream, lidar=None, action=None, sound=None)
    wsm_noised = SimpleNamespace(
        vt_target_vision=[torch.zeros_like(pred)],
        vision_spatial_components=prepared_wsm.vision_spatial_components,
    )
    compute_losses: Any = MoTPipelineExecutor._compute_losses
    wsm_loss, wsm_metrics = compute_losses(
        unset_executor,
        {"preds_vision": [pred]},
        packed,
        wsm_noised,
        torch.ones(1, 1),
        False,
        vision_spatial_group_names=wsm_mem["spatial_loss_group_names"],
    )
    torch.testing.assert_close(wsm_loss, torch.tensor((0.25 * 4.0 + 4.0 * 9.0) / 4.25))
    for group in WSM_GROUPS:
        assert f"spatial_loss_share/{group}" in wsm_metrics
        assert f"spatial_loss_weight_share/{group}" in wsm_metrics

    # Ordinary batch without SPATIAL_PRESENCE_KEY: raises when allow_unweighted_batches=False, uniform when True.
    strict_cfg = SpatialLossConfig(("background", "face"), {"background": 1.0, "face": 11.0}, {"face": 0})
    strict_executor = _make_prepare_executor(spatial_loss=strict_cfg, roi_weighting_enabled=False, gen_data_clean=clean)
    with pytest.raises(ValueError, match="target-aligned dataloader masks"):
        MoTPipelineExecutor._prepare_training_data(strict_executor, {"sequence_plan": [plan]}, iteration=0)

    relaxed_cfg = SpatialLossConfig(
        ("background", "face"), {"background": 1.0, "face": 11.0}, {"face": 0}, allow_unweighted_batches=True
    )
    relaxed_clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=True,
        x0_tokens_vision=[torch.zeros(1, 1, 1, 1, 2)],
        num_vision_items_per_sample=[1],
        num_views_per_vision_item=[1],
    )
    relaxed_executor = _make_prepare_executor(
        spatial_loss=relaxed_cfg, roi_weighting_enabled=False, gen_data_clean=relaxed_clean
    )
    _, _, prepared_uniform, uniform_mem, _, _ = MoTPipelineExecutor._prepare_training_data(
        relaxed_executor, {"sequence_plan": [plan]}, iteration=0
    )
    assert prepared_uniform.vision_spatial_components is None
    assert "spatial_loss_group_names" not in uniform_mem


@pytest.mark.parametrize("mode", ["face", "wsm"])
def test_training_step_forwards_batch_spatial_group_names_for_face_and_wsm(mode: str) -> None:
    face_config = SpatialLossConfig(
        group_names=("background", "face"),
        group_weights={"background": 1.0, "face": 11.0},
        group_priority={"face": 0},
        allow_unweighted_batches=True,
    )
    plan = SequencePlan(has_text=True, has_vision=True)
    pred = torch.tensor([[[[2.0, 3.0]]]], requires_grad=True)  # errors: [4.0, 9.0]

    if mode == "face":
        clean = GenerationDataClean(
            batch_size=1,
            is_image_batch=True,
            x0_tokens_vision=[torch.zeros(1, 1, 1, 3, 5), torch.zeros(1, 1, 1, 1, 2)],
            num_vision_items_per_sample=[2],
            num_views_per_vision_item=[1, 1],
        )
        face_presence = torch.tensor([[[[True, False]]], [[[False, True]]]], dtype=torch.bool)
        data_batch: dict[str, Any] = {"sequence_plan": [plan], SPATIAL_PRESENCE_KEY: [face_presence]}
        preds_vision = [torch.zeros(1, 1, 3, 5), pred]
        targets_vision = [torch.zeros(1, 1, 3, 5), torch.zeros_like(pred)]
        cond_masks = [torch.ones(1, 1, 1), torch.zeros(1, 1, 1)]
        expected_group_names: tuple[str, ...] = ("background", "face")
        expected_loss = (1.0 * 4.0 + 11.0 * 9.0) / 12.0
    else:
        clean = GenerationDataClean(
            batch_size=1,
            is_image_batch=False,
            x0_tokens_vision=[torch.zeros(1, 1, 1, 1, 2)],
            fps_vision=torch.tensor([10.0]),
            num_vision_items_per_sample=[1],
            num_views_per_vision_item=[1],
        )
        wsm_presence = torch.zeros(len(WSM_GROUPS), 1, 1, 2, dtype=torch.bool)
        wsm_presence[0, 0, 0, 0] = True  # background (0.25)
        wsm_presence[2, 0, 0, 1] = True  # specific_sign (4.0)
        data_batch = {
            "sequence_plan": [plan],
            SPATIAL_PRESENCE_KEY: [wsm_presence],
            "caption_auxiliary": ['{"sample_id": "wsm", "views": []}'],
        }
        preds_vision = [pred]
        targets_vision = [torch.zeros_like(pred)]
        cond_masks = [torch.zeros(1, 1, 1)]
        expected_group_names = WSM_GROUPS
        expected_loss = (0.25 * 4.0 + 4.0 * 9.0) / 4.25

    executor = _make_prepare_executor(
        spatial_loss=face_config,
        roi_weighting_enabled=False,
        gen_data_clean=clean,
    )
    executor.config.rectified_flow_training_config.independent_action_schedule = False
    executor.config.rectified_flow_training_config.independent_sound_schedule = False
    executor.config.rectified_flow_training_config.exclude_fully_conditioned_items = True
    executor.inference_mode = False
    executor.pipeline.parallel_dims = None
    executor.pipeline.vlm_tokenizer = None
    executor.pipeline.tokenizer_vision_gen = SimpleNamespace(temporal_compression_factor=4)

    def _get_training_inputs(batch: dict[str, Any], iteration: int, **_kwargs: Any) -> Any:
        text_idx, plans, prepared, mem_info, resolutions, pixel_shapes = MoTPipelineExecutor._prepare_training_data(
            executor, batch, iteration
        )
        mem_info.setdefault("skip_text", False)
        mem_info.setdefault("initial_temporal_offset", 0)
        return text_idx, plans, prepared, mem_info, resolutions, pixel_shapes

    packed_stream = SimpleNamespace(
        condition_mask=cond_masks,
        tokens=torch.zeros(1),
        mse_loss_indexes=torch.arange(1),
        sequence_indexes=[0],
    )
    packed = SimpleNamespace(
        vision=packed_stream,
        lidar=None,
        action=None,
        sound=None,
        text_indexes=torch.zeros(1, dtype=torch.long),
        sequence_length=2,
        split_lens=[2],
        attn_modes=["causal"],
        to_cuda=lambda: None,
    )

    forwarded_group_names: list[tuple[str, ...] | None] = []

    def _compute_losses_spy(**kwargs: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        forwarded_group_names.append(kwargs.get("vision_spatial_group_names"))
        compute_losses: Any = MoTPipelineExecutor._compute_losses
        return compute_losses(executor, **kwargs)

    executor._get_training_inputs = _get_training_inputs
    executor._get_train_noise_level_vision = lambda **kwargs: (
        torch.ones(kwargs["batch_size"], 1),
        torch.full((kwargs["batch_size"], 1), 0.5),
    )
    executor.pipeline.pack_input_sequence = lambda *_args, **_kwargs: packed
    executor.pre_noise_memory_hook = lambda _packed, _clean, mem: mem
    executor._add_noise_to_input = lambda prepared, *_args, **_kwargs: SimpleNamespace(
        xt_tokens_vision=prepared.x0_tokens_vision,
        vt_target_vision=targets_vision,
        vision_spatial_components=prepared.vision_spatial_components,
    )
    executor._replace_clean_with_noised = lambda _packed, _noised: None
    executor.build_memory_state = lambda _packed, _mem: None
    executor.pipeline.denoise = lambda **_kwargs: {"preds_vision": preds_vision}
    executor._compute_losses = _compute_losses_spy

    training_step: Any = MoTPipelineExecutor.training_step
    output_batch, loss = training_step(executor, data_batch, iteration=0)
    assert forwarded_group_names == [expected_group_names]
    torch.testing.assert_close(loss, torch.tensor(expected_loss))
    for group in expected_group_names:
        assert f"spatial_loss_share/{group}" in output_batch
    if mode == "wsm":
        assert "spatial_loss_share/face" not in output_batch


def test_prepare_training_data_preserves_explicit_wsm_spatial_loss_settings() -> None:
    custom_wsm = SpatialLossConfig(
        group_names=WSM_GROUPS,
        group_weights={**dict.fromkeys(WSM_GROUPS, 1.0), "background": 0.5, "specific_sign": 9.0},
        group_priority={name: idx for idx, name in enumerate(WSM_GROUPS[1:])},
        allow_unweighted_batches=False,
    )
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.zeros(1, 4, 1, 1, 2)],
        fps_vision=torch.tensor([10.0]),
        num_vision_items_per_sample=[1],
        num_views_per_vision_item=[1],
    )
    wsm_presence = torch.zeros(len(WSM_GROUPS), 1, 1, 2, dtype=torch.bool)
    wsm_presence[0, 0, 0, 0] = True  # background -> 0.5
    wsm_presence[2, 0, 0, 1] = True  # specific_sign -> 9.0
    plan = SequencePlan(has_text=True, has_vision=True)
    executor = _make_prepare_executor(spatial_loss=custom_wsm, roi_weighting_enabled=False, gen_data_clean=clean)
    data_batch = {
        "sequence_plan": [plan],
        SPATIAL_PRESENCE_KEY: [wsm_presence],
        "caption_auxiliary": ['{"sample_id": "wsm", "views": []}'],
    }
    _, _, prepared, mem_info, _, _ = MoTPipelineExecutor._prepare_training_data(executor, data_batch, iteration=0)
    assert mem_info["spatial_loss_group_names"] == WSM_GROUPS
    assert prepared.vision_spatial_components is not None
    comp = prepared.vision_spatial_components[0]
    assert comp is not None
    torch.testing.assert_close(comp[0, 0, 0, 0], torch.tensor(0.5))
    torch.testing.assert_close(comp[2, 0, 0, 1], torch.tensor(9.0))

    # Strict allow_unweighted_batches=False from explicit WSM config is preserved too.
    strict_batch = {
        "sequence_plan": [plan],
        SPATIAL_PRESENCE_KEY: [None],
        "caption_auxiliary": ['{"sample_id": "wsm", "views": []}'],
    }
    with pytest.raises(ValueError, match="mask for every supervised sample"):
        MoTPipelineExecutor._prepare_training_data(executor, strict_batch, iteration=0)
