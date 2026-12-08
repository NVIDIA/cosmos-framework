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

"""Generated radar clips in RadarBench's VRAD clip layout, paired with the real scans of a radar_bev archive."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_framework.data.tokenizer.radar.grid import (
    COS_PHASE,
    ELEVATION,
    MASK,
    NUM_CHANNELS,
    RADIOMETRIC_A,
    RADIOMETRIC_B,
    SIN_PHASE,
)
from cosmos_framework.evaluation.tokenizer.radar.sensor_noise import cell_centres
from cosmos_framework.inference.postprocessing import radar_bench_clips as clips

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

H = W = 1024
A = 24.56  # Doppler ambiguity of the highway clip the GPU smoke ran on (m/s)


def _phase(velocity: float, ambiguity: float = A) -> tuple[float, float]:
    """The grid's Doppler phase: ``u = v / (A/2)`` as ``(sin(pi u), cos(pi u))``."""
    u = velocity / (ambiguity / 2.0)
    return float(np.sin(np.pi * u)), float(np.cos(np.pi * u))


def _scan(cells: list[tuple[int, int, float]], *, undefined: tuple[int, int] | None = None) -> np.ndarray:
    """A ``[6,H,W]`` scan with one occupied cell per ``(row, col, wrapped Doppler)``."""
    grid = np.zeros((NUM_CHANNELS, H, W), np.float32)
    for row, col, velocity in cells:
        grid[MASK, row, col] = 1.0
        grid[SIN_PHASE, row, col], grid[COS_PHASE, row, col] = _phase(velocity)
        grid[ELEVATION, row, col] = 0.0  # 0 deg
        grid[RADIOMETRIC_A, row, col] = 0.0  # SNR midpoint 15.5 dB
        grid[RADIOMETRIC_B, row, col] = 0.0  # RCS midpoint -7.6 dBsm
    if undefined is not None:
        grid[MASK, undefined[0], undefined[1]] = 1.0
    return grid


def test_doppler_relative_unwraps_to_the_alias_nearest_the_static_world() -> None:
    speed = 35.43  # the smoke clip's first scan: well beyond A/2, so the sensor value is folded
    azimuth = np.array([0.0, 30.0, -45.0])
    elevation = np.zeros(3)
    static = clips.static_doppler(azimuth, elevation, speed)
    np.testing.assert_allclose(static, -speed * np.cos(np.radians(azimuth)))
    wrapped = np.mod(static + A / 2, A) - A / 2  # what the sensor reports for a static return
    np.testing.assert_allclose(clips.doppler_relative(wrapped, azimuth, elevation, A, speed), static, atol=1e-9)
    # an oncoming car closing 8 m/s faster than the static world keeps its own speed
    np.testing.assert_allclose(
        clips.doppler_relative(np.mod(static - 8.0 + A / 2, A) - A / 2, azimuth, elevation, A, speed),
        static - 8.0,
        atol=1e-9,
    )


def test_scan_points_decode_occupied_cells_and_drop_undefined_phases() -> None:
    ranges, azimuths = cell_centres()
    grid = _scan([(100, 512, 3.0), (400, 200, -5.0)], undefined=(10, 10))
    cloud, dropped = clips.scan_points(grid, A, ego_speed_mps=0.0)
    assert dropped == 1
    assert set(cloud) == {"xyz", "rcs", "snr", "doppler", "doppler_relative", "doppler_absolute"}
    assert cloud["xyz"].shape == (2, 3) and all(value.dtype == np.float32 for value in cloud.values())
    for index, (row, col) in enumerate([(100, 512), (400, 200)]):
        r, az = ranges[row], np.radians(azimuths[col])
        np.testing.assert_allclose(cloud["xyz"][index], [r * np.cos(az), r * np.sin(az), 0.0], rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(cloud["doppler"], [3.0, -5.0], atol=1e-4)
    np.testing.assert_allclose(cloud["doppler_relative"], [3.0, -5.0], atol=1e-4)  # ego at rest: nothing to unwrap
    np.testing.assert_allclose(cloud["doppler_absolute"], [3.0, -5.0], atol=1e-4)  # nor to compensate
    np.testing.assert_allclose(cloud["rcs"], [-7.6, -7.6], atol=1e-4)
    np.testing.assert_allclose(cloud["snr"], [15.5, 15.5], atol=1e-4)


def _archive(path: Path, scans: list[tuple[int, np.ndarray, float]]) -> None:
    """A radar_bev tar: ``manifest.json`` + one flat ``scan_*.npz`` per ``(camera_frame_id, radar grid, ego speed)``."""
    records = []
    with tarfile.open(path, "w") as tar:

        def add(name: str, payload: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

        for index, (frame_id, grid, speed) in enumerate(scans):
            row, col = np.nonzero(grid[MASK] > 0)
            buffer = io.BytesIO()
            np.savez(
                buffer,
                range_bins=np.int16(H),
                azimuth_cols=np.int16(W),
                radar_row=row.astype(np.int16),
                radar_col=col.astype(np.int16),
                radar_values=grid[:, row, col].T.astype(np.float16),
                map_row=np.zeros(0, np.int16),
                map_col=np.zeros(0, np.int16),
                map_values=np.zeros((0, NUM_CHANNELS), np.float16),
            )
            name = f"scan_{index:06d}.npz"
            add(name, buffer.getvalue())
            records.append({"file": name, "camera_frame_id": frame_id, "doppler_ambiguity": A, "ego_speed_mps": speed})
        add("manifest.json", json.dumps({"sensor": "front_radar_ars620", "scans": records}).encode())


def test_a_generated_clip_is_written_beside_the_real_scans_in_the_vrad_layout(tmp_path: Path) -> None:
    speed = 20.0
    _, azimuths = cell_centres()
    static = -speed * np.cos(np.radians(azimuths[512]))
    real = [_scan([(100, 512, float(np.mod(static + A / 2, A) - A / 2))]), _scan([(120, 512, 0.0), (130, 600, 1.0)])]
    _archive(tmp_path / "radar_bev.tar", [(0, real[0], speed), (2, real[1], speed), (3, _scan([]), speed)])
    generated = torch.from_numpy(np.stack([real[0], _scan([])], axis=1))[None]  # [1,6,2,H,W]
    path = clips.write_generated_radar_clip(
        generated,
        control_path=tmp_path / "radar_bev.tar",
        camera_frame_ids=[0, 2],
        clip_id="drive_0_1",
        output_dir=tmp_path / "out",
        metadata={"seed": 0},
    )
    assert path == tmp_path / "out" / clips.RADAR_BENCH_CLIP_FILE
    with np.load(path, allow_pickle=False) as data:
        assert str(data["clip_id"]) == "drive_0_1"
        assert int(data["num_gen_frames"]) == int(data["num_gt_frames"]) == 2
        assert data["gen_0_xyz"].shape == (1, 3) and data["gen_1_xyz"].shape == (0, 3)
        assert data["gt_1_xyz"].shape == (2, 3)
        np.testing.assert_allclose(data["gen_0_doppler_relative"], [static], atol=2e-2)  # float16 archive values
        np.testing.assert_allclose(data["gt_0_doppler_relative"], [static], atol=2e-2)
        np.testing.assert_allclose(data["gt_0_doppler_absolute"], [0.0], atol=2e-2)  # a static return: zero
        metadata = json.loads(str(data["metadata_json"]))
    assert metadata["scan_files"] == ["scan_000000.npz", "scan_000001.npz"] and metadata["seed"] == 0
    assert metadata["ego_speed_mps"] == [speed, speed] and metadata["doppler_ambiguity_mps"] == pytest.approx([A, A])
    with pytest.raises(ValueError, match="expected one scan on camera frame 1"):
        clips.load_reference_scans(tmp_path / "radar_bev.tar", [1])
    # a scan without its ego speed cannot give doppler_relative; a frame with two scans is ambiguous
    _archive(tmp_path / "no_ego.tar", [(0, real[0], speed)])
    manifest_free = tmp_path / "no_ego_speed.tar"
    with tarfile.open(tmp_path / "no_ego.tar") as source, tarfile.open(manifest_free, "w") as target:
        for member in source.getmembers():
            payload = source.extractfile(member).read()  # type: ignore[union-attr]
            if member.name == "manifest.json":
                manifest = json.loads(payload)
                del manifest["scans"][0]["ego_speed_mps"]
                payload = json.dumps(manifest).encode()
                member.size = len(payload)
            target.addfile(member, io.BytesIO(payload))
    with pytest.raises(ValueError, match="carries no ego_speed_mps"):
        clips.load_reference_scans(manifest_free, [0])
    _archive(tmp_path / "twice.tar", [(0, real[0], speed), (0, real[1], speed)])
    with pytest.raises(ValueError, match="expected one scan on camera frame 0, found 2"):
        clips.load_reference_scans(tmp_path / "twice.tar", [0])
    with pytest.raises(ValueError, match="2 camera frame ids for 1 generated scans"):
        clips.write_generated_radar_clip(
            generated[:, :, :1],
            control_path=tmp_path / "radar_bev.tar",
            camera_frame_ids=[0, 2],
            clip_id="x",
            output_dir=tmp_path / "out",
        )


def test_radar_bench_reads_the_clip_when_its_package_is_installed(tmp_path: Path) -> None:
    clip_io = pytest.importorskip("radar_bench.clip_io")
    cloud = {
        "xyz": np.ones((3, 3), np.float32),
        "rcs": np.zeros(3, np.float32),
        "doppler_relative": np.full(3, -2.0, np.float32),
    }
    path = clips.save_radar_bench_clip(tmp_path / "clip.npz", "c", [cloud], [cloud], {"k": 1})
    loaded = clip_io.load_clip_npz(path)
    assert loaded["clip_id"] == "c" and loaded["metadata"] == {"k": 1}
    np.testing.assert_array_equal(loaded["gen_pointclouds"][0]["doppler_relative"], cloud["doppler_relative"])


def test_unequal_frame_counts_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="equal frame counts"):
        clips.save_radar_bench_clip(tmp_path / "c.npz", "c", [], [{"xyz": np.zeros((0, 3), np.float32)}])
