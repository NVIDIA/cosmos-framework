# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import inspect
from pathlib import Path

import huggingface_hub.constants as hf_constants
import pytest
import torch
import torchvision.transforms.v2 as T

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_fd_droid_posttrain import (
    action_fd_droid_posttrain,
)
from cosmos_framework.configs.base.experiment.action.posttrain_config.action_policy_droid_nano import (
    action_policy_droid_nano,
)
from cosmos_framework.data.generator.action.datasets import (
    action_sft_dataset,
    cosmos3_action_lerobot,
    droid_lerobot_dataset_config,
)
from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
    ActionSFTDataset,
    get_action_droid_merged_lerobot_sft_dataset,
    get_action_droid_sft_dataset,
)
from cosmos_framework.data.generator.action.datasets.droid_lerobot_dataset import DROIDLeRobotDataset
from cosmos_framework.data.generator.action.datasets.droid_merged_lerobot_dataset import DROIDMergedLeRobotDataset
from cosmos_framework.utils.lazy_config.registry import convert_target_to_string, locate

_IMAGE_FEATURES = {"wrist": "wrist_key", "left": "left_key", "right": "right_key"}


def _dataset(use_image_augmentation: bool, jitter_after_compose: bool = False) -> DROIDLeRobotDataset:
    """Build a bare instance exercising only ``_compose_multi_view``.

    ``__init__`` opens LeRobot datasets from disk, which this test does not need:
    the method under test reads three tensors out of ``sample`` and the
    augmentation attributes, and touches nothing else.
    """
    dataset = object.__new__(DROIDLeRobotDataset)
    dataset._image_features = _IMAGE_FEATURES
    dataset._use_image_augmentation = use_image_augmentation
    dataset._jitter_after_compose = jitter_after_compose
    dataset._image_augmentor = None
    dataset._color_augmentor = None
    return dataset


def _sample(wrist: float, left: float, right: float, t: int = 2, h: int = 16, w: int = 32) -> dict:
    return {
        "wrist_key": torch.full((t, 3, h, w), wrist),
        "left_key": torch.full((t, 3, h, w), left),
        "right_key": torch.full((t, 3, h, w), right),
    }


@pytest.mark.L0
def test_compose_multi_view_tiles_wrist_over_left_and_right() -> None:
    """Wrist spans the top, left and right tile the bottom at half scale."""
    composite = _dataset(use_image_augmentation=False)._compose_multi_view(_sample(0.1, 0.5, 0.9))

    assert composite.shape == (2, 3, 24, 32)  # [T,C,3H/2,W]
    torch.testing.assert_close(composite[:, :, :16, :], torch.full((2, 3, 16, 32), 0.1))
    torch.testing.assert_close(composite[:, :, 16:, :16], torch.full((2, 3, 8, 16), 0.5))
    torch.testing.assert_close(composite[:, :, 16:, 16:], torch.full((2, 3, 8, 16), 0.9))


@pytest.mark.L0
@pytest.mark.parametrize("jitter_after_compose", [False, True])
def test_compose_multi_view_keeps_layout_under_augmentation(jitter_after_compose: bool) -> None:
    """Augmentation must not change the composite's shape or tiling."""
    torch.manual_seed(0)
    dataset = _dataset(use_image_augmentation=True, jitter_after_compose=jitter_after_compose)
    composite = dataset._compose_multi_view(_sample(0.1, 0.5, 0.9))

    assert composite.shape == (2, 3, 24, 32)
    # Each region is still uniform, so the tiles did not bleed into each other.
    for region in (composite[:, :, :16, :], composite[:, :, 16:, :16], composite[:, :, 16:, 16:]):
        assert torch.allclose(region, region.flatten()[0].expand_as(region), atol=1e-5)


@pytest.mark.L0
@pytest.mark.parametrize("jitter_after_compose", [False, True])
def test_color_jitter_is_shared_across_the_three_views(jitter_after_compose: bool) -> None:
    """One colour draw covers the whole composite.

    Jittering the views independently would cut colour diversity across the
    frame and make the three cameras disagree on lighting, so identical input
    views have to stay identical after augmentation.
    """
    torch.manual_seed(0)
    dataset = _dataset(use_image_augmentation=True, jitter_after_compose=jitter_after_compose)
    composite = dataset._compose_multi_view(_sample(0.4, 0.4, 0.4))

    wrist_px = composite[:, :, :16, :].flatten()[0]
    torch.testing.assert_close(composite[:, :, 16:, :16], torch.full((2, 3, 8, 16), wrist_px))
    torch.testing.assert_close(composite[:, :, 16:, 16:], torch.full((2, 3, 8, 16), wrist_px))


@pytest.mark.L0
@pytest.mark.parametrize("jitter_after_compose", [False, True])
def test_augmentation_actually_changes_the_composite(jitter_after_compose: bool) -> None:
    """Guards against the augmentor silently becoming a no-op."""
    sample = _sample(0.4, 0.6, 0.8)
    plain = _dataset(use_image_augmentation=False)._compose_multi_view(sample)
    torch.manual_seed(0)
    dataset = _dataset(use_image_augmentation=True, jitter_after_compose=jitter_after_compose)
    augmented = dataset._compose_multi_view(sample)

    assert not torch.allclose(plain, augmented)


@pytest.mark.L0
def test_default_keeps_jitter_inside_the_per_view_pipeline() -> None:
    """``jitter_after_compose`` defaults to the original ordering.

    Off: ColorJitter stays bundled in the per-view Compose and nothing runs on
    the composite, byte-identical to the pre-flag pipeline. On: ColorJitter
    leaves the per-view Compose and runs on the composite instead.
    """
    default = _dataset(use_image_augmentation=True)
    default._compose_multi_view(_sample(0.1, 0.5, 0.9))
    assert default._color_augmentor is None
    assert any(isinstance(t, T.ColorJitter) for t in default._image_augmentor.transforms)

    reordered = _dataset(use_image_augmentation=True, jitter_after_compose=True)
    reordered._compose_multi_view(_sample(0.1, 0.5, 0.9))
    assert isinstance(reordered._color_augmentor, T.ColorJitter)
    assert not any(isinstance(t, T.ColorJitter) for t in reordered._image_augmentor.transforms)


@pytest.mark.L0
@pytest.mark.CPU
def test_dataset_requires_explicit_root() -> None:
    with pytest.raises(TypeError, match="root"):
        DROIDLeRobotDataset()


@pytest.mark.L0
@pytest.mark.CPU
def test_dataset_rejects_empty_root() -> None:
    with pytest.raises(ValueError, match="root must be"):
        DROIDLeRobotDataset(root="")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("filter_dict_path", [None, ""])
def test_filter_requires_explicit_path(filter_dict_path: str | None) -> None:
    # Reject incomplete configuration before touching the dataset directory.
    with pytest.raises(ValueError, match="filter_dict_path is required"):
        DROIDLeRobotDataset(root="/nonexistent/droid", use_filter_dict=True, filter_dict_path=filter_dict_path)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("use_filter_dict", [False, True])
def test_dataset_filter_is_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_filter_dict: bool) -> None:
    # Keep offline-mode environment and cached flags local to this test.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(cosmos3_action_lerobot, "_hf_offline_applied", True)
    # Source registration needs downloaded episodes; exercise configuration and
    # real JSON loading without opening video datasets.
    monkeypatch.setattr(DROIDLeRobotDataset, "_register_sources", lambda self: None)
    filter_path = tmp_path / "ranges.json"
    filter_path.write_text('{"episode": [[0, 32]]}')
    dataset = DROIDLeRobotDataset(
        root=str(tmp_path / "droid_plus_lerobot_640x360_20260412"),
        use_filter_dict=use_filter_dict,
        filter_dict_path=str(filter_path) if use_filter_dict else None,
    )
    if use_filter_dict:
        assert dataset._filter_dict == {"episode": [[0, 32]]}
    else:
        assert dataset._filter_dict_path is None
        assert not hasattr(dataset, "_filter_dict")


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("use_filter_dict", [False, True])
def test_sft_builders_forward_filter_dict_source_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_filter_dict: bool
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(cosmos3_action_lerobot, "_hf_offline_applied", True)
    monkeypatch.setattr(DROIDLeRobotDataset, "_register_sources", lambda self: None)
    monkeypatch.setattr(action_sft_dataset, "ActionTransformPipeline", lambda **kwargs: object())

    filter_path = tmp_path / "uri_ranges.json"
    filter_path.write_text('{"s3://bucket/droid/AUTOLab+ep01/recordings/MP4--cam.mp4": [[0, 32]]}')
    droid_root = tmp_path / "droid_plus_lerobot_640x360_20260412"

    sft_ds = get_action_droid_sft_dataset(
        root=str(droid_root),
        use_filter_dict=use_filter_dict,
        filter_dict_path=str(filter_path) if use_filter_dict else None,
        filter_dict_source_prefix="s3://bucket/droid" if use_filter_dict else "",
    )
    assert isinstance(sft_ds, ActionSFTDataset)
    if use_filter_dict:
        assert sft_ds._dataset._filter_dict == {"AUTOLab+ep01": [[0, 32]]}
        with pytest.raises(ValueError, match="filter_dict_source_prefix is required"):
            get_action_droid_sft_dataset(
                root=str(droid_root),
                use_filter_dict=True,
                filter_dict_path=str(filter_path),
            )
    else:
        assert not hasattr(sft_ds._dataset, "_filter_dict")

    merged_name = f"Cosmos3-DROID-{tmp_path.name}"
    merged_root = tmp_path / merged_name
    (merged_root / "success" / "meta").mkdir(parents=True)
    (merged_root / "success" / "meta" / "info.json").write_text("{}")
    registry_dicts = (
        droid_lerobot_dataset_config.LEROBOT_ROOTS,
        droid_lerobot_dataset_config.IMAGE_FEATURES,
        droid_lerobot_dataset_config.STATE_FEATURES,
        droid_lerobot_dataset_config.ACTION_FEATURES,
        droid_lerobot_dataset_config.IS_FLAT_ACTION,
        droid_lerobot_dataset_config.HAS_MULTI_LANGUAGE_ANNOTATIONS,
        droid_lerobot_dataset_config.IS_GRIPPER_ACTION_FLIPPED,
    )
    try:
        merged_ds = get_action_droid_merged_lerobot_sft_dataset(
            root=str(merged_root),
            use_filter_dict=use_filter_dict,
            filter_dict_path=str(filter_path) if use_filter_dict else None,
            filter_dict_source_prefix="s3://bucket/droid" if use_filter_dict else "",
        )
        assert isinstance(merged_ds, ActionSFTDataset)
        assert isinstance(merged_ds._dataset, DROIDMergedLeRobotDataset)
        if use_filter_dict:
            assert merged_ds._dataset._filter_dict == {"AUTOLab+ep01": [[0, 32]]}
            with pytest.raises(ValueError, match="filter_dict_source_prefix is required"):
                get_action_droid_merged_lerobot_sft_dataset(
                    root=str(merged_root),
                    use_filter_dict=True,
                    filter_dict_path=str(filter_path),
                )
        else:
            assert not hasattr(merged_ds._dataset, "_filter_dict")
    finally:
        for reg in registry_dicts:
            reg.pop(merged_name, None)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("exp_cfg", "expected_target"),
    [
        (action_policy_droid_nano, get_action_droid_sft_dataset),
        (action_fd_droid_posttrain, get_action_droid_merged_lerobot_sft_dataset),
    ],
)
def test_droid_experiment_configs_match_sft_builder_signatures(exp_cfg: object, expected_target: object) -> None:
    ds_cfg = exp_cfg["dataloader_train"]["dataloader"]["datasets"]["droid"]["dataset"]
    target = ds_cfg["_target_"]
    resolved_target = locate(target) if isinstance(target, str) else target
    assert resolved_target is expected_target
    assert locate(convert_target_to_string(expected_target)) is expected_target
    cfg_kwargs = {k for k in ds_cfg.keys() if k != "_target_"}
    assert "filter_dict_source_prefix" in cfg_kwargs
    accepted_params = set(inspect.signature(expected_target).parameters.keys())
    unknown_kwargs = cfg_kwargs - accepted_params
    assert not unknown_kwargs, f"Unknown kwargs in {expected_target.__name__} LazyCall: {sorted(unknown_kwargs)}"
