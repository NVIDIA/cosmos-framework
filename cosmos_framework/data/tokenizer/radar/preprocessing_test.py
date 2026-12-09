# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

from __future__ import annotations  # noqa: I001

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from cosmos_framework.data.tokenizer.radar.grid import (
    COS_PHASE,
    DEFAULT_INPUT_RESOLUTION,
    GRID,
    MASK,
    NUM_CHANNELS,
    SENSOR_KEY,
    SIN_PHASE,
    unpack_occupied,
)
from cosmos_framework.data.tokenizer.radar.preprocessing import (
    TOKENIZER_SAMPLE_FRAMES,
    count_scans,
    decode_scan_grids,
    enforce_tokenizer_clip_length,
    find_radar_bev_samples,
    list_scans,
    load_prepared_radar_video,
    pad_to_resolution,
    prepare_radar_video,
    prepend_first_frame,
    unpack_scan_npz,
)
from cosmos_framework.model.tokenizer.radar.normalization import data_and_mask, network_to_radar_clip
from cosmos_framework.model.tokenizer.radar.radar_tokenizer import (
    DEFAULT_NETWORK_CONFIG,
    infer_radar_compression,
)


def _packed_values(n: int = 1) -> np.ndarray:
    values = np.zeros((n, NUM_CHANNELS), dtype=np.float32)
    values[:, 0] = 0.25
    values[:, 1] = -0.5
    values[:, 2] = 0.75
    values[:, 3] = 0.1
    values[:, 4] = -0.2
    values[:, MASK] = 1.0
    return values


def _scan_npz_bytes(*, range_bins: int = 8, azimuth_cols: int = 16) -> bytes:
    output = io.BytesIO()
    packed = _packed_values()
    np.savez(
        output,
        range_bins=np.asarray(range_bins, dtype=np.int32),
        azimuth_cols=np.asarray(azimuth_cols, dtype=np.int32),
        radar_row=np.asarray([0], dtype=np.int32),
        radar_col=np.asarray([1], dtype=np.int32),
        radar_values=packed,
        map_row=np.asarray([0], dtype=np.int32),
        map_col=np.asarray([1], dtype=np.int32),
        map_values=packed,
    )
    return output.getvalue()


def _radar_bev_tar_bytes(
    n_scans: int = 3,
    *,
    shape: tuple[int, int] = (8, 16),
    sensor_key: str = SENSOR_KEY,
) -> bytes:
    output = io.BytesIO()
    scans: list[dict[str, object]] = []
    with tarfile.open(fileobj=output, mode="w") as archive:
        height, width = shape
        for scan_id in range(n_scans):
            name = f"scan_{scan_id:06d}.npz"
            payload = _scan_npz_bytes(range_bins=height, azimuth_cols=width)
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
            scans.append(
                {
                    "file": name,
                    "scan_index": scan_id,
                    "doppler_ambiguity": 20.0 + scan_id,
                }
            )
        manifest = json.dumps({"sensor": sensor_key, "scans": scans}).encode("utf-8")
        member = tarfile.TarInfo("manifest.json")
        member.size = len(manifest)
        archive.addfile(member, io.BytesIO(manifest))
    return output.getvalue()


@pytest.mark.L0
@pytest.mark.CPU
def test_ars620_grid_is_native_training_shape() -> None:
    assert (GRID.range_bins, GRID.azimuth_cols) == DEFAULT_INPUT_RESOLUTION == (1024, 1024)
    assert (GRID.range_bins // 16, GRID.azimuth_cols // 16) == (64, 64)


@pytest.mark.L0
@pytest.mark.CPU
def test_unpack_occupied_scatters_packed_cells() -> None:
    grid = unpack_occupied(
        np.asarray([1]),
        np.asarray([2]),
        _packed_values(),
        range_bins=4,
        azimuth_cols=8,
    )
    assert grid.shape == (6, 4, 8)
    np.testing.assert_allclose(grid[:, 1, 2], _packed_values()[0])
    assert grid[:, 0, 0].tolist() == [0.0] * 6


@pytest.mark.L0
@pytest.mark.CPU
def test_unpack_occupied_rejects_malformed_indices() -> None:
    with pytest.raises(ValueError, match="outside grid"):
        unpack_occupied(np.asarray([-1]), np.asarray([0]), _packed_values(), range_bins=4, azimuth_cols=8)
    with pytest.raises(ValueError, match="lengths differ"):
        unpack_occupied(np.asarray([0, 1]), np.asarray([0]), _packed_values(2), range_bins=4, azimuth_cols=8)


@pytest.mark.L0
@pytest.mark.CPU
def test_float16_packed_phase_preserves_radial_velocity() -> None:
    ambiguity = 20.0
    velocity = np.linspace(-9.99, 9.99, 101, dtype=np.float32)
    values = np.zeros((velocity.size, NUM_CHANNELS), dtype=np.float32)
    values[:, SIN_PHASE] = np.sin(2.0 * np.pi * velocity / ambiguity)
    values[:, COS_PHASE] = np.cos(2.0 * np.pi * velocity / ambiguity)
    values[:, MASK] = 1.0
    row = np.arange(velocity.size, dtype=np.int64)
    col = np.zeros(velocity.size, dtype=np.int64)
    grid = unpack_occupied(
        row,
        col,
        values.astype(np.float16),
        range_bins=velocity.size,
        azimuth_cols=1,
    )
    decoded = np.arctan2(grid[SIN_PHASE, :, 0], grid[COS_PHASE, :, 0]) / np.pi * (ambiguity / 2.0)
    np.testing.assert_allclose(decoded, velocity, atol=0.0015)


@pytest.mark.L0
@pytest.mark.CPU
def test_unpack_scan_npz_rebuilds_radar_and_map() -> None:
    radar = unpack_scan_npz(_scan_npz_bytes(), modality="radar")
    mapped = unpack_scan_npz(_scan_npz_bytes(), modality="map")
    assert radar.shape == mapped.shape == (6, 8, 16)
    assert radar[MASK, 0, 1] == 1.0
    assert mapped[MASK, 0, 1] == 1.0


@pytest.mark.L0
@pytest.mark.CPU
def test_pad_to_resolution_pastes_top_left() -> None:
    grid = np.ones((6, 2, 4), dtype=np.float32)
    canvas = pad_to_resolution(grid, (4, 8))
    assert canvas.shape == (6, 4, 8)
    np.testing.assert_array_equal(canvas[:, :2, :4], grid)
    assert canvas[:, 3, 7].tolist() == [0.0] * 6


@pytest.mark.L0
@pytest.mark.CPU
def test_enforce_tokenizer_clip_length_pads_to_eight_plus_one() -> None:
    video = prepend_first_frame(torch.arange(6 * 3 * 2 * 2, dtype=torch.float32).reshape(6, 3, 2, 2))
    padded, frame_ids = enforce_tokenizer_clip_length(video, [0, 1, 2], num_source_frames=TOKENIZER_SAMPLE_FRAMES)
    assert padded.shape == (6, 9, 2, 2)
    torch.testing.assert_close(padded[:, 0], video[:, 0])
    torch.testing.assert_close(padded[:, -1], video[:, -1])
    assert len(frame_ids) == TOKENIZER_SAMPLE_FRAMES


@pytest.mark.L0
@pytest.mark.CPU
def test_prepend_first_frame_duplicates_t0() -> None:
    video = torch.arange(6 * 2 * 1 * 1, dtype=torch.float32).reshape(6, 2, 1, 1)
    prepended = prepend_first_frame(video)
    assert prepended.shape == (6, 3, 1, 1)
    torch.testing.assert_close(prepended[:, 0], video[:, 0])
    torch.testing.assert_close(prepended[:, 1], video[:, 0])


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_radar_video_mixes_window_and_canvas() -> None:
    tar_bytes = _radar_bev_tar_bytes(n_scans=5)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as archive:
        assert archive.getnames() == [
            "scan_000000.npz",
            "scan_000001.npz",
            "scan_000002.npz",
            "scan_000003.npz",
            "scan_000004.npz",
            "manifest.json",
        ]
    assert count_scans(tar_bytes) == 5
    video, scan_ids, ambiguity = load_prepared_radar_video(
        tar_bytes,
        modality="radar",
        num_source_frames=4,
        start_index=1,
        resolution=(16, 32),
    )
    assert video.shape == (6, 5, 16, 32)
    assert scan_ids == [1, 2, 3, 4]
    torch.testing.assert_close(ambiguity, torch.tensor([21.0, 21.0, 22.0, 23.0, 24.0]))
    assert video[MASK, 0, 0, 1] == 1.0


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_radar_video_opens_a_whole_clip_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest and the scans come from one open of the clip: a whole-clip tar is indexed (and, compressed,
    decompressed) once per sample, not once for the manifest and again for the scans."""
    from cosmos_framework.data.tokenizer.radar import preprocessing

    clip = _radar_bev_tar_bytes(n_scans=5)
    opened: list[int] = []
    real_open = preprocessing.tarfile.open

    def counting_open(*args: object, **kwargs: object) -> tarfile.TarFile:
        opened.append(1)
        return real_open(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(preprocessing.tarfile, "open", counting_open)
    video, scan_ids, _ = load_prepared_radar_video(clip, num_source_frames=2, start_index=1)
    assert scan_ids == [1, 2] and len(opened) == 1


@pytest.mark.L0
@pytest.mark.CPU
def test_find_radar_bev_samples_lists_local_tars(tmp_path: Path) -> None:
    (tmp_path / "clip_a.tar").write_bytes(_radar_bev_tar_bytes())
    (tmp_path / "clip_b.tar").write_bytes(_radar_bev_tar_bytes())
    samples = find_radar_bev_samples(tmp_path)
    assert [Path(path).name for path in samples] == ["clip_a.tar", "clip_b.tar"]


@pytest.mark.L0
@pytest.mark.CPU
def test_data_and_mask_splits_batched_and_unbatched() -> None:
    video = torch.zeros(2, 6, 1, 2, 2)
    video[:, MASK] = 1.0
    data, mask = data_and_mask(video)
    assert data.shape == (2, 5, 1, 2, 2)
    assert mask.shape == (2, 1, 1, 2, 2)
    clip = video[0]
    clip_data, clip_mask = data_and_mask(clip)
    assert clip_data.shape == (5, 1, 2, 2)
    assert clip_mask.shape == (1, 1, 2, 2)


@pytest.mark.L0
@pytest.mark.CPU
def test_network_to_radar_clip_zeros_rejected_cells() -> None:
    reconstruction = torch.ones(1, 6, 1, 1, 2)
    validity = torch.tensor([[[[[0.9, 0.1]]]]])
    clip = network_to_radar_clip(reconstruction, validity, apply_validity_mask=True, validity_threshold=0.5)
    assert clip[0, :MASK, 0, 0, 0].tolist() == [1.0] * 5
    assert clip[0, :MASK, 0, 0, 1].tolist() == [0.0] * 5
    assert clip[0, MASK, 0, 0].tolist() == [1.0, 0.0]


@pytest.mark.L0
@pytest.mark.CPU
def test_radar_compression_is_sixteen_by_sixteen() -> None:
    spatial, temporal = infer_radar_compression(DEFAULT_NETWORK_CONFIG)
    assert spatial == (16, 16)
    assert temporal == 1
    height, width = DEFAULT_NETWORK_CONFIG["resolution"]
    assert (height // spatial[0], width // spatial[1]) == (64, 64)
    assert DEFAULT_NETWORK_CONFIG["in_channels"] == DEFAULT_NETWORK_CONFIG["out_channels"] == 6


@pytest.mark.L0
@pytest.mark.CPU
def test_count_scans_is_zero_when_ars620_sensor_is_absent() -> None:
    tar_bytes = _radar_bev_tar_bytes(sensor_key="some_other_sensor")
    assert count_scans(tar_bytes) == 0
    with pytest.raises(FileNotFoundError, match=rf"no {SENSOR_KEY} scans"):
        load_prepared_radar_video(tar_bytes, num_source_frames=2)


@pytest.mark.L0
@pytest.mark.CPU
def test_list_scans_accepts_legacy_nested_manifest() -> None:
    scan = {"file": f"{SENSOR_KEY}/scan_000000.npz", "scan_index": 0}
    manifest = {"sensors": {SENSOR_KEY: {"scans": [scan]}}}
    assert list_scans(manifest) == [scan]


@pytest.mark.L0
@pytest.mark.CPU
def test_load_prepared_radar_video_keeps_native_shape() -> None:
    tar_bytes = _radar_bev_tar_bytes(
        n_scans=3,
        shape=(16, 8),
    )
    video, scan_ids, ambiguity = load_prepared_radar_video(
        tar_bytes,
        modality="map",
        num_source_frames=2,
        prepend=True,
    )
    assert video.shape == (6, 3, 16, 8)
    assert scan_ids == [0, 1]
    torch.testing.assert_close(ambiguity, torch.tensor([20.0, 20.0, 21.0]))


@pytest.mark.L0
def test_decode_scan_grids_matches_stacking_each_modality() -> None:
    """Writing scans straight into the video gives what stacking them and preparing the stack gives."""
    rng = np.random.default_rng(0)
    payloads: dict[str, bytes] = {}
    for index in range(4):
        cells = rng.permutation(8 * 16)[:5]  # distinct cells per scan
        values = {modality: rng.normal(size=(5, NUM_CHANNELS)).astype(np.float32) for modality in ("radar", "map")}
        for modality_values in values.values():
            modality_values[:, MASK] = rng.uniform(-0.5, 1.0, size=5)  # binarized on decode
        output = io.BytesIO()
        np.savez(
            output,
            range_bins=np.asarray(8, dtype=np.int32),
            azimuth_cols=np.asarray(16, dtype=np.int32),
            **{f"{modality}_row": (cells // 16).astype(np.int32) for modality in values},
            **{f"{modality}_col": (cells % 16).astype(np.int32) for modality in values},
            **{f"{modality}_values": values[modality] for modality in values},
        )
        payloads[f"scan_{index:06d}.npz"] = output.getvalue()
    tar_output = io.BytesIO()
    with tarfile.open(fileobj=tar_output, mode="w") as archive:
        for name, payload in payloads.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    names = list(payloads)[1:]  # a run that does not start at the first scan

    for resolution in (None, (16, 32)):
        videos = decode_scan_grids(tar_output.getvalue(), names, modalities=("map", "radar"), resolution=resolution)
        # A bf16 decode is the fp32 decode cast to bf16, as an encoder that casts its input would see it.
        bf16_videos = decode_scan_grids(
            tar_output.getvalue(), names, modalities=("map", "radar"), resolution=resolution, dtype=torch.bfloat16
        )
        for video, bf16_video in zip(videos, bf16_videos, strict=True):
            assert bf16_video.dtype == torch.bfloat16
            assert torch.equal(bf16_video, video.to(torch.bfloat16))
        for modality, video in zip(("map", "radar"), videos, strict=True):
            frames = np.stack([unpack_scan_npz(payloads[name], modality=modality) for name in names])  # [T,6,H,W]
            expected = prepare_radar_video(frames, prepend=False, resolution=resolution)  # [6,T,H,W]
            assert video.is_contiguous() and video.dtype == expected.dtype
            torch.testing.assert_close(video, expected, rtol=0, atol=0)
