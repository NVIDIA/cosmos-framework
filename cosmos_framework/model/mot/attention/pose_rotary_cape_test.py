# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import math
import types
from collections.abc import Sequence
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.camera_pose_sets import (
    CameraPoseConfig,
    sample_camera_poses_from_batch,
)
from cosmos_framework.model.mot.attention.pose_rotary_cape import (
    _block_poses_per_token,
    camera_pose_per_token,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _pose(x: float) -> torch.Tensor:
    pose = torch.eye(4)  # [4,4]
    pose[0, 3] = x
    return pose


def _packed() -> types.SimpleNamespace:
    """One sample: caption tokens 0..1, two views of 2 tokens each (2..5), one stream of 3 rows (6..8), EOG token 9."""
    return types.SimpleNamespace(
        sequence_length=10,
        text_indexes=torch.tensor([0, 1, 9]),
        sample_lens=[10],
        text_caption_lens=[],
        text_caption_view_ids=[],
        vision=types.SimpleNamespace(token_shapes=[(2, 2, 1)], sequence_indexes=torch.tensor([2, 3, 4, 5])),
        num_views_per_vision_item=[2],
        lidar=None,
        radar=None,
        action=types.SimpleNamespace(token_shapes=[(3, 1, 1)], sequence_indexes=torch.tensor([6, 7, 8])),
        num_views_per_action_item=[1],
        modality_sample_ids={"vision": [0], "action": [0]},
    )


def _batch(**extra: object) -> dict:
    batch = {
        "caption_pose_se3": [_pose(1.0)],
        "camera_start_pose_se3": [torch.stack([_pose(2.0), _pose(3.0)])],
        "action_stream_camera_pose_se3": [_pose(4.0)[None]],
        "sequence_plan": [types.SimpleNamespace(has_action=True)],
    }
    batch.update(extra)
    return batch


def test_every_token_takes_its_cameras_pose() -> None:
    poses = camera_pose_per_token(_packed(), sample_camera_poses_from_batch(_batch(), 1))  # [10,4,4]
    assert poses[:, 0, 3].tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0, 1.0]


def test_per_view_captions_take_their_views_pose() -> None:
    packed = _packed()
    packed.text_caption_lens, packed.text_caption_view_ids = [[1, 1]], [[1, -1]]
    poses = camera_pose_per_token(packed, sample_camera_poses_from_batch(_batch(), 1))
    assert poses[:2, 0, 3].tolist() == [3.0, 1.0]  # a per-view caption, then shared text


def test_missing_poses_fall_back_to_the_identity_only_when_marked() -> None:
    with pytest.warns(RuntimeWarning, match="pose information is missing"):
        sets = sample_camera_poses_from_batch(_batch(camera_pose_available=[False]), 1)
    assert sets == [None]
    assert torch.equal(camera_pose_per_token(_packed(), sets), torch.eye(4).repeat(10, 1, 1))
    with pytest.raises(ValueError, match="incomplete camera pose inputs"):
        sample_camera_poses_from_batch(_batch(action_stream_camera_pose_se3=[None]), 1)


def test_a_single_view_sample_takes_the_identity_under_single_view_mrope() -> None:
    batch = _batch(camera_start_pose_se3=[_pose(2.0)[None]])
    packed = _packed()
    packed.vision = types.SimpleNamespace(token_shapes=[(1, 4, 1)], sequence_indexes=torch.tensor([2, 3, 4, 5]))
    packed.num_views_per_vision_item = [1]
    sets = sample_camera_poses_from_batch(batch, 1, single_view_mrope=True)
    assert torch.equal(camera_pose_per_token(packed, sets), torch.eye(4).repeat(10, 1, 1))


def test_a_batch_without_pose_keys_is_identity_and_the_method_is_validated() -> None:
    assert sample_camera_poses_from_batch({"video": [None, None]}, 2) == [None, None]
    assert CameraPoseConfig().method == "none"
    with pytest.raises(ValueError):
        CameraPoseConfig(method="cape_last_half")


def test_canonical_rejection_disables_cape_even_with_older_pose_fields() -> None:
    record = {"camera_keys": ["left", "right"], "camera_pose_available": False, "sample_cape_poses": None}
    with pytest.warns(RuntimeWarning, match="pose information is missing"):
        assert sample_camera_poses_from_batch(_batch(camera_geometry=[record]), 1) == [None]


def test_canonical_radar_control_and_target_share_their_sensors_pose() -> None:
    record = {
        "camera_keys": ["front"],
        "radar_sensor_names": ["rear", "side"],
        "sample_cape_poses": torch.stack([_pose(1), _pose(2), _pose(3)]),
    }
    (poses,) = sample_camera_poses_from_batch({"camera_geometry": [record]}, 1, radar_counts=[4])
    assert poses is not None and poses.radar is not None
    assert poses.radar[:, 0, 3].tolist() == [2, 2, 3, 3]


def _reference_block_poses_per_token(
    name: str,
    modality: Any,
    views_per_item: Sequence[int] | None,
    sample_ids: Sequence[int],
    poses: Sequence[torch.Tensor | None],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Pre-optimization per-item reference for verifying exact numerical parity of ``_block_poses_per_token``."""
    cursor = [0] * len(poses)
    rows: list[torch.Tensor] = []
    for item, (shape, sample) in enumerate(zip(modality.token_shapes, sample_ids, strict=True)):
        views = views_per_item[item] if views_per_item is not None else 1
        tokens = math.prod(shape)
        sample_poses = poses[sample]
        if sample_poses is None:
            rows.append(torch.eye(4, device=device).expand(tokens, 4, 4))
            continue
        if name != "action" and cursor[sample] == len(sample_poses):
            cursor[sample] = 0
        block = sample_poses[cursor[sample] : cursor[sample] + views]
        if block.shape[0] != views or tokens % views:
            raise ValueError(f"{name} item {item}: {views} blocks for {tokens} tokens and {block.shape[0]} poses left")
        rows.append(block.repeat_interleave(tokens // views, dim=0))
        cursor[sample] += views
    if any(pose is not None and spent != pose.shape[0] for spent, pose in zip(cursor, poses, strict=True)):
        raise ValueError(
            f"{name}: poses per sample {[None if p is None else p.shape[0] for p in poses]} do not match the packed "
            f"blocks {cursor}"
        )
    return torch.cat(rows) if rows else torch.zeros(0, 4, 4, device=device)


def _se3_stack(count: int, seed: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    mats = torch.eye(4, dtype=dtype).repeat(count, 1, 1)
    mats[:, :3, 3] = torch.randn(count, 3, generator=gen, dtype=dtype)
    mats[:, :3, :3] = torch.randn(count, 3, 3, generator=gen, dtype=dtype)
    return mats


@pytest.mark.parametrize(
    "name,token_shapes,views_per_item,sample_ids,pose_counts",
    [
        # Multi-sample vision with control + target wrap, interleaved out-of-order samples, and an unposed sample.
        (
            "vision",
            [(2, 3, 1), (3, 2, 1), (1, 5, 1), (2, 2, 1), (3, 4, 1)],
            [2, 3, 1, 2, 3],
            [2, 0, 1, 2, 0],
            [3, None, 2],
        ),
        # Action modality with multiple non-repeating items across posed and unposed samples.
        (
            "action",
            [(4, 1, 1), (6, 1, 1), (9, 1, 1), (2, 1, 1)],
            [2, 3, 3, 1],
            [0, 1, 2, 0],
            [3, None, 3],
        ),
        # LiDAR/radar with views_per_item=None and multiple items wrapping per sample.
        (
            "lidar",
            [(4, 1, 1), (3, 1, 1), (5, 1, 1), (2, 1, 1)],
            None,
            [1, 0, 1, 0],
            [1, 2],
        ),
        # All samples unposed (read == []).
        (
            "vision",
            [(2, 2, 1), (1, 3, 1)],
            [2, 1],
            [0, 1],
            [None, None],
        ),
        # Empty modality plan.
        (
            "vision",
            [],
            [],
            [],
            [None, None],
        ),
        # Zero-token item alongside normal items.
        (
            "vision",
            [(0, 2, 1), (2, 2, 1)],
            [2, 2],
            [0, 1],
            [2, 2],
        ),
    ],
)
def test_block_poses_per_token_matches_reference_across_layouts(
    name: str,
    token_shapes: list[tuple[int, int, int]],
    views_per_item: list[int] | None,
    sample_ids: list[int],
    pose_counts: list[int | None],
) -> None:
    modality = types.SimpleNamespace(token_shapes=token_shapes)
    poses: list[torch.Tensor | None] = [
        None if count is None else _se3_stack(count, seed=100 + idx) for idx, count in enumerate(pose_counts)
    ]
    device = torch.device("cpu")
    actual = _block_poses_per_token(name, modality, views_per_item, sample_ids, poses, device=device)
    expected = _reference_block_poses_per_token(name, modality, views_per_item, sample_ids, poses, device=device)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert torch.equal(actual, expected)


def test_block_poses_per_token_mixed_dtype_fallback_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    modality = types.SimpleNamespace(token_shapes=[(2, 3, 1), (1, 4, 1), (3, 2, 1)])
    poses: list[torch.Tensor | None] = [
        _se3_stack(2, seed=1, dtype=torch.float64),
        None,
        _se3_stack(3, seed=2, dtype=torch.float32),
    ]
    device = torch.device("cpu")
    expected = _reference_block_poses_per_token("vision", modality, [2, 1, 3], [0, 1, 2], poses, device=device)

    from_numpy_calls = 0
    repeat_interleave_calls = 0
    real_from_numpy = torch.from_numpy
    real_repeat_interleave = torch.Tensor.repeat_interleave

    def _spy_from_numpy(arr: Any) -> torch.Tensor:
        nonlocal from_numpy_calls
        from_numpy_calls += 1
        return real_from_numpy(arr)

    def _spy_repeat_interleave(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal repeat_interleave_calls
        repeat_interleave_calls += 1
        return real_repeat_interleave(self, *args, **kwargs)

    monkeypatch.setattr(torch, "from_numpy", _spy_from_numpy)
    monkeypatch.setattr(torch.Tensor, "repeat_interleave", _spy_repeat_interleave)
    actual = _block_poses_per_token("vision", modality, [2, 1, 3], [0, 1, 2], poses, device=device)

    # Confirm the per-item fallback ran (one repeat_interleave per posed item) and bypassed single-gather planning.
    assert from_numpy_calls == 0
    assert repeat_interleave_calls == 2
    assert actual.dtype == torch.float64
    assert torch.equal(actual, expected)


def test_block_poses_per_token_mixed_device_triggers_fallback_before_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mixed devices with identical dtypes must take the fallback branch instead of single-gather planning."""
    modality = types.SimpleNamespace(token_shapes=[(2, 2, 1), (2, 2, 1)])
    poses: list[torch.Tensor | None] = [
        _se3_stack(2, seed=1, dtype=torch.float32).to("meta"),
        _se3_stack(2, seed=2, dtype=torch.float32),
    ]
    from_numpy_calls = 0
    repeat_interleave_calls = 0
    real_from_numpy = torch.from_numpy
    real_repeat_interleave = torch.Tensor.repeat_interleave

    def _spy_from_numpy(arr: Any) -> torch.Tensor:
        nonlocal from_numpy_calls
        from_numpy_calls += 1
        return real_from_numpy(arr)

    def _spy_repeat_interleave(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal repeat_interleave_calls
        repeat_interleave_calls += 1
        return real_repeat_interleave(self, *args, **kwargs)

    monkeypatch.setattr(torch, "from_numpy", _spy_from_numpy)
    monkeypatch.setattr(torch.Tensor, "repeat_interleave", _spy_repeat_interleave)
    with pytest.raises(RuntimeError):
        _block_poses_per_token("vision", modality, [2, 2], [0, 1], poses, device=torch.device("cpu"))

    assert from_numpy_calls == 0
    assert repeat_interleave_calls == 2


def test_block_poses_per_token_validation_errors() -> None:
    device = torch.device("cpu")

    # 1) Insufficient poses left for requested views.
    with pytest.raises(ValueError, match="vision item 0: 3 blocks for 6 tokens and 2 poses left"):
        _block_poses_per_token(
            "vision",
            types.SimpleNamespace(token_shapes=[(6, 1, 1)]),
            [3],
            [0],
            [_se3_stack(2, seed=1)],
            device=device,
        )

    # 2) Token count not divisible by views.
    with pytest.raises(ValueError, match="vision item 0: 2 blocks for 5 tokens and 2 poses left"):
        _block_poses_per_token(
            "vision",
            types.SimpleNamespace(token_shapes=[(5, 1, 1)]),
            [2],
            [0],
            [_se3_stack(2, seed=1)],
            device=device,
        )

    # 3) Unspent poses remaining after walking all items.
    with pytest.raises(ValueError, match="do not match the packed blocks"):
        _block_poses_per_token(
            "vision",
            types.SimpleNamespace(token_shapes=[(4, 1, 1)]),
            [1],
            [0],
            [_se3_stack(2, seed=1)],
            device=device,
        )

    # 4) Action modality does not wrap cursor when poses are exhausted (unlike vision/lidar/radar).
    with pytest.raises(ValueError, match="action item 1: 1 blocks for 2 tokens and 0 poses left"):
        _block_poses_per_token(
            "action",
            types.SimpleNamespace(token_shapes=[(2, 1, 1), (2, 1, 1)]),
            [1, 1],
            [0, 0],
            [_se3_stack(1, seed=1)],
            device=device,
        )


def test_block_poses_per_token_cuda_pin_memory_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify host index pinning and non-blocking transfer run when table is on CUDA and not on CPU."""
    modality = types.SimpleNamespace(token_shapes=[(2, 2, 1), (1, 3, 1)])
    poses: list[torch.Tensor | None] = [_se3_stack(2, seed=7), None]
    events: list[tuple[str, Any]] = []

    orig_pin_memory = torch.Tensor.pin_memory
    orig_to = torch.Tensor.to

    def _spy_pin(self: torch.Tensor, device: Any = None) -> torch.Tensor:
        events.append(("pin_memory", self.shape))
        return self

    def _spy_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("non_blocking") is True:
            events.append(("to_non_blocking", args[0]))
            return self
        return orig_to(self, *args, **kwargs)

    # CPU path: pin_memory must NOT be called.
    monkeypatch.setattr(torch.Tensor, "pin_memory", _spy_pin)
    monkeypatch.setattr(torch.Tensor, "to", _spy_to)
    cpu_out = _block_poses_per_token("vision", modality, [2, 1], [0, 1], poses, device=torch.device("cpu"))
    assert [e[0] for e in events] == ["to_non_blocking"]

    # Simulated CUDA table path: pin_memory MUST be called before non_blocking transfer.
    events.clear()
    real_cat = torch.cat

    class _FakeCudaTable:
        def __init__(self, backing: torch.Tensor) -> None:
            self._backing = backing
            self.device = types.SimpleNamespace(type="cuda")

        def __getitem__(self, idx: torch.Tensor) -> torch.Tensor:
            return self._backing[idx]

    monkeypatch.setattr(torch, "cat", lambda tensors, *a, **kw: _FakeCudaTable(real_cat(tensors, *a, **kw)))
    cuda_sim_out = _block_poses_per_token("vision", modality, [2, 1], [0, 1], poses, device=torch.device("cpu"))
    assert [e[0] for e in events] == ["pin_memory", "to_non_blocking"]
    assert torch.equal(cuda_sim_out, cpu_out)
    monkeypatch.setattr(torch.Tensor, "pin_memory", orig_pin_memory)
    monkeypatch.setattr(torch.Tensor, "to", orig_to)
