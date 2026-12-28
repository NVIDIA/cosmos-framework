# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    DEFAULT_RANGE_PROJECTION,
    MAX_RANGE_METERS,
    MIN_RANGE_METERS,
    RANGE_DOWNSAMPLED_WIDTH,
    RANGE_HEIGHT,
    RANGE_RAW_WIDTH,
    TOKENIZER_SAMPLE_FRAMES,
    TOKENIZER_WIDTH,
    RangeMapDownsampler,
    apply_model_width_transform,
    circular_pad_range_video_3ch,
    crop_range_video_width,
    find_lidar_samples,
    load_lidar_sample,
    load_prepared_lidar_video_3ch,
    load_prepared_range_video,
    normalize_intensity_values,
    prepare_lidar_video,
    prepare_lidar_video_3ch,
    rasterize_sparse_range_frame,
    undo_model_width_transform,
    unnormalize_range_map,
    validate_lidar_layout,
)
from cosmos_framework.data.tokenizer.lidar.range_projection import (
    V0_TRANSFER_RANGE_PROJECTION,
    LidarRangeProjectionConfig,
)
from cosmos_framework.model.tokenizer.lidar.normalization import metric_lidar_to_network
from cosmos_framework.runtime.io.tokenizer.lidar_paths import (
    DEFAULT_CREDENTIAL_PATH,
    DEFAULT_DATA_ROOT,
    is_remote_uri,
    s3_backend_args,
)


def _npz_bytes(array: np.ndarray) -> bytes:
    output = io.BytesIO()
    np.savez(output, array)
    return output.getvalue()


def _rangemap_tar_bytes(
    clip_key: str,
    frame_ids: list[int],
    *,
    omit: tuple[int, str] | None = None,
    metadata: dict[str, object] | None = None,
) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        if metadata is not None:
            payload = json.dumps(metadata).encode()
            member = tarfile.TarInfo(f"{clip_key}.lidar_metadata.json")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
        for frame_id in frame_ids:
            arrays = {
                "row": np.asarray([0, 0], dtype=np.uint8),
                "col": np.asarray([0, 1], dtype=np.uint16),
                "range": np.asarray([10.0 + frame_id, 20.0 + frame_id], dtype=np.float32),
                "intensity": np.asarray([0.25, 0.75], dtype=np.float32),
            }
            for kind, array in arrays.items():
                if omit == (frame_id, kind):
                    continue
                payload = _npz_bytes(array)
                member = tarfile.TarInfo(f"{clip_key}.{frame_id:06d}.lidar_{kind}.npz")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
    return output.getvalue()


@pytest.mark.L0
@pytest.mark.CPU
def test_unnormalize_range_map_applies_validity() -> None:
    normalized = torch.tensor([-1.0, 0.0, 1.0])  # [3]
    valid = torch.tensor([False, True, False])  # [3]
    metric, returned_valid = unnormalize_range_map(normalized, valid_mask=valid)
    torch.testing.assert_close(metric, torch.tensor([0.0, 52.5, 0.0]))  # [3]
    torch.testing.assert_close(returned_valid, valid)  # [3]


@pytest.mark.L0
@pytest.mark.CPU
def test_downsampler_keeps_nearest_nonzero_return() -> None:
    range_map = np.asarray([[[0.0, 8.0, 6.0, 0.0, 0.0, 9.0]]], dtype=np.float32)
    downsampled = RangeMapDownsampler(col_factor=3)(range_map)
    np.testing.assert_array_equal(downsampled, np.asarray([[[6.0, 9.0]]], dtype=np.float32))


@pytest.mark.L0
@pytest.mark.CPU
def test_downsampler_keeps_value_from_nearest_return() -> None:
    ranges = np.asarray([[[0.0, 8.0, 6.0, 0.0, 0.0, 9.0]]], dtype=np.float32)
    intensities = np.asarray([[[0.0, 0.25, 0.75, 0.0, 0.0, 0.5]]], dtype=np.float32)
    downsampled_range, downsampled_intensity = RangeMapDownsampler(col_factor=3).downsample_with_values(
        ranges, intensities
    )
    np.testing.assert_array_equal(downsampled_range, [[[6.0, 9.0]]])
    np.testing.assert_array_equal(downsampled_intensity, [[[0.75, 0.5]]])


@pytest.mark.L0
@pytest.mark.CPU
def test_prepare_lidar_video_shape_and_prepend() -> None:
    metric = np.zeros((2, RANGE_HEIGHT, RANGE_RAW_WIDTH), dtype=np.float32)
    metric[0, 0, 0] = 10.0
    metric[1, 0, 0] = 20.0
    video = prepare_lidar_video(metric)  # [1,3,128,1024]
    assert video.shape == (1, 3, 128, 1024)
    torch.testing.assert_close(video[:, 0], video[:, 1])  # [1,128,1024]
    assert not torch.equal(video[:, 1], video[:, 2])


@pytest.mark.L0
@pytest.mark.CPU
def test_prepare_lidar_video_3ch_shape_channels_and_range() -> None:
    metric = np.zeros((2, RANGE_HEIGHT, RANGE_RAW_WIDTH), dtype=np.float32)
    intensity = np.zeros_like(metric)
    metric[0, 0, 0] = 50.0
    metric[1, 0, 2] = 150.0
    intensity[0, 0, 0] = 0.25
    intensity[1, 0, 2] = 0.75
    video = prepare_lidar_video_3ch(metric, intensity)  # [3,3,128,3600]
    assert video.shape == (3, 3, RANGE_HEIGHT, DEFAULT_RANGE_PROJECTION.semantic_width)
    torch.testing.assert_close(video[:, 0], video[:, 1])  # prepended frame 0
    assert not torch.equal(video[0, 1], video[0, 2])
    # External V1 layout: metric range, unit intensity, sensor mask.
    assert float(video[2].min()) >= 0.0 and float(video[2].max()) <= 1.0
    assert float(video[0].min()) >= 0.0
    assert float(video[1].min()) >= 0.0 and float(video[1].max()) <= 1.0
    # Invalid rays use zero externally.
    invalid = video[2] < 0.5
    assert invalid.any()
    torch.testing.assert_close(video[0][invalid], torch.zeros_like(video[0][invalid]))
    torch.testing.assert_close(video[1][invalid], torch.zeros_like(video[1][invalid]))
    assert torch.isclose(video[1, 1, 0, 0], torch.tensor(0.25))


@pytest.mark.L0
@pytest.mark.CPU
def test_prepare_lidar_video_3ch_without_intensity_fills_occupied_rays_with_one() -> None:
    """HD-map controls carry no return intensity, so occupied rays take unit intensity.

    Zero would normalize onto -1, the same value the invalid fill uses, hiding the
    control's populated rays on the intensity channel.
    """
    metric = np.zeros((1, RANGE_HEIGHT, RANGE_RAW_WIDTH), dtype=np.float32)
    metric[0, 0, :4] = [20.0, 10.0, 40.0, 30.0]

    video = prepare_lidar_video_3ch(
        metric,
        None,
        prepend_first_frame=False,
        range_projection=LidarRangeProjectionConfig(semantic_width=1800, model_width=1800),
    )

    assert video.shape == (3, 1, RANGE_HEIGHT, 1800)
    torch.testing.assert_close(video[0, 0, 0, :2], torch.tensor([10.0, 30.0]))
    torch.testing.assert_close(video[1], video[2])
    assert set(video[1].unique().tolist()) == {0.0, 1.0}

    normalized, valid = metric_lidar_to_network(
        video.unsqueeze(0),
        min_range=MIN_RANGE_METERS,
        max_range=MAX_RANGE_METERS,
    )
    occupied = valid.squeeze(0).squeeze(0) > 0.5
    assert occupied.any()
    torch.testing.assert_close(normalized[0, 1][occupied], torch.ones_like(normalized[0, 1][occupied]))


@pytest.mark.L0
@pytest.mark.CPU
def test_prepare_lidar_video_3ch_reduces_to_1800_with_matched_values() -> None:
    metric = np.zeros((1, RANGE_HEIGHT, RANGE_RAW_WIDTH), dtype=np.float32)
    intensity = np.zeros_like(metric)
    metric[0, 0, :4] = [20.0, 10.0, 40.0, 30.0]
    intensity[0, 0, :4] = [0.2, 0.1, 0.4, 0.3]

    video = prepare_lidar_video_3ch(
        metric,
        intensity,
        prepend_first_frame=False,
        range_projection=LidarRangeProjectionConfig(semantic_width=1800, model_width=1808),
    )
    semantic = crop_range_video_width(video, semantic_width=1800)

    assert video.shape == (3, 1, RANGE_HEIGHT, 1808)
    assert semantic.shape == (3, 1, RANGE_HEIGHT, 1800)
    torch.testing.assert_close(semantic[0, 0, 0, :2], torch.tensor([10.0, 30.0]))
    torch.testing.assert_close(semantic[1, 0, 0, :2], torch.tensor([0.1, 0.3]))
    torch.testing.assert_close(semantic[2, 0, 0, :2], torch.ones(2))


@pytest.mark.L0
@pytest.mark.CPU
def test_lidar_circular_padding_and_central_crop_round_trip() -> None:
    semantic = torch.arange(1800, dtype=torch.float32).reshape(1, 1, 1, 1800)

    padded = circular_pad_range_video_3ch(semantic, model_width=1808)

    assert padded.shape[-1] == 1808
    torch.testing.assert_close(padded[..., :4], semantic[..., -4:])
    torch.testing.assert_close(padded[..., -4:], semantic[..., :4])
    torch.testing.assert_close(crop_range_video_width(padded, semantic_width=1800), semantic)


@pytest.mark.L0
@pytest.mark.CPU
def test_undo_model_width_transform_restores_v0_semantic_width() -> None:
    semantic = torch.arange(1200, dtype=torch.float32).reshape(1, 1, 1, 1200)  # [C,T,H,W]
    packed = apply_model_width_transform(semantic, range_projection=V0_TRANSFER_RANGE_PROJECTION)  # [C,T,H,W]
    restored = undo_model_width_transform(packed, range_projection=V0_TRANSFER_RANGE_PROJECTION)  # [C,T,H,W]

    assert packed.shape[-1] == V0_TRANSFER_RANGE_PROJECTION.model_width
    assert restored.shape[-1] == V0_TRANSFER_RANGE_PROJECTION.semantic_width
    with pytest.raises(ValueError, match="Expected model width"):
        undo_model_width_transform(semantic, range_projection=V0_TRANSFER_RANGE_PROJECTION)


@pytest.mark.L0
@pytest.mark.CPU
def test_prepare_lidar_video_3ch_invalidates_out_of_range_returns() -> None:
    metric = np.zeros((1, RANGE_HEIGHT, RANGE_RAW_WIDTH), dtype=np.float32)
    intensity = np.zeros_like(metric)
    metric[0, 0, :4] = [0.5, 1.0, 100.0, 101.0]
    intensity[0, 0, :4] = 0.5

    video = prepare_lidar_video_3ch(metric, intensity, prepend_first_frame=False)
    normalized, valid = metric_lidar_to_network(video.unsqueeze(0), min_range=1.0, max_range=100.0)

    torch.testing.assert_close(valid[0, 0, 0, 0, :4], torch.tensor([0.0, 1.0, 1.0, 0.0]))
    torch.testing.assert_close(normalized[0, 0, 0, 0, :4], torch.tensor([-1.0, -1.0, 1.0, -1.0]))
    torch.testing.assert_close(normalized[0, 1, 0, 0, :4], torch.tensor([-1.0, 0.0, 0.0, -1.0]))


@pytest.mark.L0
@pytest.mark.CPU
def test_lidar_range_normalization_differs_between_100m_and_300m() -> None:
    metric = np.zeros((1, RANGE_HEIGHT, RANGE_RAW_WIDTH), dtype=np.float32)
    intensity = np.zeros_like(metric)
    metric[0, 0, 0] = 50.0

    video = prepare_lidar_video_3ch(metric, intensity, prepend_first_frame=False).unsqueeze(0)
    video_100, _ = metric_lidar_to_network(video, min_range=1.0, max_range=100.0)
    video_300, _ = metric_lidar_to_network(video, min_range=1.0, max_range=300.0)

    assert video_100[0, 0, 0, 0, 0] > video_300[0, 0, 0, 0, 0]
    assert video_100[0, 2, 0, 0, 0] == video_300[0, 2, 0, 0, 0] == 1.0


@pytest.mark.L0
@pytest.mark.CPU
def test_validate_lidar_layout_rejects_asymmetric_or_non_divisor_widths() -> None:
    assert validate_lidar_layout(semantic_width=1800, model_width=1808) == (1800, 1808)
    with pytest.raises(ValueError, match="positive divisor"):
        validate_lidar_layout(semantic_width=1799, model_width=1808)
    with pytest.raises(ValueError, match="must be even"):
        validate_lidar_layout(semantic_width=1800, model_width=1807)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("with_intensity", [True, False], ids=["target", "control"])
def test_cylindrical_reader_rejects_nonperiodic_azimuth(with_intensity: bool) -> None:
    payload = _rangemap_tar_bytes(
        "clip-0", [0], metadata={"format_version": 2, "n_rows": 128, "n_columns": 3600, "azimuth_periodic": False}
    )
    with pytest.raises(ValueError, match="requires a periodic azimuth axis"):
        load_prepared_lidar_video_3ch(
            payload, min_source_frame_id=0, max_source_frame_id=0, with_intensity=with_intensity
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_lidar_video_3ch_selects_source_frame_interval() -> None:
    payload = _rangemap_tar_bytes("clip-0", [0, 3, 6, 9, 12])
    video, frame_ids = load_prepared_lidar_video_3ch(
        payload,
        min_source_frame_id=2,
        max_source_frame_id=9,
        expected_clip_key="clip-0",
    )
    assert frame_ids == [3, 6, 9]
    assert video.shape == (3, 3, RANGE_HEIGHT, DEFAULT_RANGE_PROJECTION.semantic_width)
    assert video.dtype == torch.float32
    assert torch.isfinite(video).all()
    torch.testing.assert_close(video[0, :, 0, 0], torch.tensor([13.0, 16.0, 19.0]))
    torch.testing.assert_close(video[0, :, 0, 1], torch.tensor([23.0, 26.0, 29.0]))
    torch.testing.assert_close(video[1, :, 0, 0], torch.full((3,), 0.25))
    torch.testing.assert_close(video[1, :, 0, 1], torch.full((3,), 0.75))
    assert set(video[2].unique().tolist()) == {0.0, 1.0}


@pytest.mark.L0
@pytest.mark.CPU
def test_frame_count_and_compression_math_lidar() -> None:
    assert DEFAULT_RANGE_PROJECTION.semantic_width == DEFAULT_RANGE_PROJECTION.model_width == 3600
    assert (RANGE_HEIGHT // 8, DEFAULT_RANGE_PROJECTION.model_width // 16) == (16, 225)
    assert MIN_RANGE_METERS == 5.0 and MAX_RANGE_METERS == 100.0
    assert (DEFAULT_RANGE_PROJECTION.min_range_m, DEFAULT_RANGE_PROJECTION.max_range_m) == (
        MIN_RANGE_METERS,
        MAX_RANGE_METERS,
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_range_video_selects_source_frame_interval_from_bytes() -> None:
    payload = _rangemap_tar_bytes("clip-0", [0, 3, 6, 9, 12])

    video, intensity, frame_ids = load_prepared_range_video(
        payload,
        min_source_frame_id=2,
        max_source_frame_id=9,
        expected_clip_key="clip-0",
        with_intensity=True,
    )

    assert frame_ids == [3, 6, 9]
    assert video.shape == (1, 3, RANGE_HEIGHT, TOKENIZER_WIDTH)
    assert video.dtype == torch.float32
    assert torch.isfinite(video).all()
    assert float(video.min()) >= -1.0 and float(video.max()) <= 1.0
    assert not torch.equal(video[:, 0], video[:, 1])
    assert intensity.shape == video.shape
    assert intensity.dtype == torch.float32
    assert float(intensity.min()) >= 0.0 and float(intensity.max()) <= 1.0


@pytest.mark.L0
@pytest.mark.CPU
def test_normalize_intensity_values_accepts_unit_float_and_uint8() -> None:
    np.testing.assert_allclose(normalize_intensity_values(np.asarray([0.25, 1.0], dtype=np.float16)), [0.25, 1.0])
    np.testing.assert_allclose(normalize_intensity_values(np.asarray([0, 255], dtype=np.uint8)), [0.0, 1.0])


@pytest.mark.L0
@pytest.mark.CPU
def test_normalize_intensity_values_clips_small_float_roundoff_without_rescaling() -> None:
    values = normalize_intensity_values(np.asarray([-1e-4, 0.5, 1.0001], dtype=np.float32))
    np.testing.assert_allclose(values, [0.0, 0.5, 1.0])


@pytest.mark.L0
@pytest.mark.CPU
def test_normalize_intensity_values_rejects_unscaled_float_values() -> None:
    with pytest.raises(ValueError, match="floating-point intensity values must lie in \\[0,1\\]"):
        normalize_intensity_values(np.asarray([0.0, 2.0], dtype=np.float32))


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_range_video_rejects_clip_mismatch() -> None:
    payload = _rangemap_tar_bytes("clip-0", [0])
    with pytest.raises(ValueError, match="do not match WebDataset key"):
        load_prepared_range_video(
            io.BytesIO(payload),
            min_source_frame_id=0,
            max_source_frame_id=0,
            expected_clip_key="other-clip",
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_range_video_rejects_incomplete_selected_frame() -> None:
    payload = _rangemap_tar_bytes("clip-0", [0, 3], omit=(3, "range"))
    with pytest.raises(ValueError, match="Incomplete sparse LiDAR frame 3"):
        load_prepared_range_video(payload, min_source_frame_id=3, max_source_frame_id=3)


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_range_video_ignores_incomplete_out_of_interval_frame() -> None:
    payload = _rangemap_tar_bytes("clip-0", [0, 3], omit=(3, "range"))
    video, intensity, frame_ids = load_prepared_range_video(
        payload, min_source_frame_id=0, max_source_frame_id=0, with_intensity=True
    )
    assert frame_ids == [0]
    assert video.shape == (1, 1, RANGE_HEIGHT, TOKENIZER_WIDTH)
    assert intensity.shape == video.shape


@pytest.mark.L0
@pytest.mark.CPU
def test_frame_count_and_compression_math() -> None:
    # Training clips use 8 source sweeps + prepended frame 0; temporal compression is 1x.
    assert TOKENIZER_SAMPLE_FRAMES + 1 == 9
    assert (RANGE_HEIGHT // 16, TOKENIZER_WIDTH // 16) == (8, 64)


@pytest.mark.L0
@pytest.mark.CPU
def test_rasterize_sparse_range_frame_scatters_returns() -> None:
    rows = np.asarray([0, 1, 127], dtype=np.uint8)
    cols = np.asarray([0, 10, 3599], dtype=np.uint16)
    ranges = np.asarray([7.5, 20.0, 99.0], dtype=np.float16)
    dense = rasterize_sparse_range_frame(rows, cols, ranges)  # [128,3600]
    assert dense.shape == (RANGE_HEIGHT, RANGE_RAW_WIDTH)
    assert dense.dtype == np.float32
    np.testing.assert_allclose([dense[0, 0], dense[1, 10], dense[127, 3599]], [7.5, 20.0, 99.0])
    assert int((dense > 0).sum()) == 3


@pytest.mark.L0
@pytest.mark.CPU
def test_rasterize_sparse_range_frame_rejects_out_of_range_indices() -> None:
    ranges = np.asarray([10.0], dtype=np.float32)
    with pytest.raises(ValueError, match="rows"):
        rasterize_sparse_range_frame(np.asarray([128]), np.asarray([0]), ranges)
    with pytest.raises(ValueError, match="columns"):
        rasterize_sparse_range_frame(np.asarray([0]), np.asarray([3600]), ranges)
    with pytest.raises(ValueError, match="one length"):
        rasterize_sparse_range_frame(np.asarray([0, 1]), np.asarray([0]), ranges)


LOCAL_TEST_DATA = Path(__file__).resolve().parent / "test_data" / "local"


def _backend_args() -> dict[str, Any] | None:
    return s3_backend_args(os.environ.get("LIDAR_TOKENIZER_CREDENTIAL_PATH") or DEFAULT_CREDENTIAL_PATH)


def _resolve_data_root() -> str | None:
    """Resolve a LiDAR data root holding clip tars or loose sparse frames."""
    env_data = os.environ.get("LIDAR_TOKENIZER_DATA_ROOT")
    backend_args = _backend_args()
    candidates: list[str] = []
    if env_data:
        candidates.append(env_data)
    # Prefer the published S3 layout whenever credentials are available.
    if backend_args is not None:
        candidates.append(DEFAULT_DATA_ROOT)
    if (LOCAL_TEST_DATA / "lidar").is_dir() or any(LOCAL_TEST_DATA.glob("*.tar")):
        candidates.append(str(LOCAL_TEST_DATA))
    for root in candidates:
        if find_lidar_samples(root, backend_args=backend_args if is_remote_uri(root) else None):
            return root
    return None


@pytest.mark.L0
@pytest.mark.CPU
def test_load_real_lidar_sample_and_preprocessing() -> None:
    """Load real sparse sweeps and validate the full tokenizer input pipeline."""
    data_root = _resolve_data_root()
    if data_root is None:
        pytest.skip(f"LiDAR samples are absent; looked under {DEFAULT_DATA_ROOT}")
    backend_args = _backend_args() if is_remote_uri(data_root) else None
    if is_remote_uri(data_root) and backend_args is None:
        pytest.skip(f"S3 credentials missing for {data_root}; expected {DEFAULT_CREDENTIAL_PATH}")
    sample_path = find_lidar_samples(data_root, backend_args=backend_args)[0]

    raw_frames = load_lidar_sample(sample_path, backend_args=backend_args)  # [8,128,3600]
    assert raw_frames.shape == (TOKENIZER_SAMPLE_FRAMES, RANGE_HEIGHT, RANGE_RAW_WIDTH)
    assert raw_frames.dtype == np.float32
    assert np.isfinite(raw_frames).all()
    # Sparse returns scatter into a dense map, so most pixels carry a real range.
    returns = raw_frames > 0  # [8,128,3600]
    assert returns.mean() > 0.2
    assert float(raw_frames[returns].min()) > 0.0
    assert float(raw_frames.max()) < 2.0 * MAX_RANGE_METERS
    # Consecutive sweeps must differ; an off-by-one loader would repeat frame 0.
    assert not np.array_equal(raw_frames[0], raw_frames[1])

    downsampled = RangeMapDownsampler()(raw_frames)  # [8,128,1200]
    assert downsampled.shape == (TOKENIZER_SAMPLE_FRAMES, RANGE_HEIGHT, RANGE_DOWNSAMPLED_WIDTH)
    # scatter_min keeps the nearest return per column group, never inventing range.
    grouped = raw_frames.reshape(TOKENIZER_SAMPLE_FRAMES, RANGE_HEIGHT, RANGE_DOWNSAMPLED_WIDTH, 3)
    assert (downsampled <= grouped.max(axis=3) + 1e-6).all()
    occupied = downsampled > 0  # [8,128,1200]
    np.testing.assert_allclose(
        downsampled[occupied],
        np.where(grouped == 0, np.inf, grouped).min(axis=3)[occupied],
        rtol=0,
        atol=1e-6,
    )

    video = prepare_lidar_video(raw_frames)  # [1,9,128,1024]
    assert video.shape == (1, TOKENIZER_SAMPLE_FRAMES + 1, RANGE_HEIGHT, TOKENIZER_WIDTH)
    assert video.dtype == torch.float32
    assert torch.isfinite(video).all()
    assert float(video.min()) >= -1.0 and float(video.max()) <= 1.0
    torch.testing.assert_close(video[:, 0], video[:, 1])  # [1,128,1024]
    # Rays dropped by the sensor and returns nearer than min_range both read -1.
    valid = video > -1.0  # [1,9,128,1024]
    assert valid.any() and not valid.all()

    metric, _ = unnormalize_range_map(video, valid_mask=valid)  # [1,9,128,1024]
    assert float(metric[valid].min()) >= MIN_RANGE_METERS
    assert float(metric[valid].max()) <= MAX_RANGE_METERS
