# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from torch.utils.data import DataLoader

from cosmos_framework.data.tokenizer.lidar.native_grid import NativeLidarDataset
from cosmos_framework.data.tokenizer.lidar.pandar128 import beam_angles_mdeg, packet_slots


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("sensor", "codec", "echoes"),
    [
        ("lidar:hesai:roof:et30x", "lidar/hesai_et30x/2542", ["first", "strongest"]),
        ("lidar:hesai:ftx180:srnd:right", "lidar/hesai/ftx180", ["single"]),
        (
            "lidar:robosense:em4:top:front",
            "lidar/robosense_em4/compressed",
            ["first_compressed_echo", "second_compressed_echo"],
        ),
    ],
)
def test_native_training_batch_preserves_firings(tmp_path: Path, sensor: str, codec: str, echoes: list[str]) -> None:
    et30x = sensor == "lidar:hesai:roof:et30x"
    h, w = 360 if et30x else 4, 12
    # Alternating ET30X banks are two columns apart. Interior poles must coincide,
    # and the two unmatched edge columns carry real, independently valued echoes.
    az = np.broadcast_to(8 - np.arange(w), (h, w)).copy()
    if et30x:
        az += 2 * ((np.arange(h) // 45) % 2)[:, None]
    az = np.deg2rad(az)
    el = np.deg2rad(np.linspace(-8, 8, h))[:, None]
    rays = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.broadcast_to(np.sin(el), az.shape)), axis=-1)
    if not et30x:
        rays[0, 0] = 0
    time = np.arange(h * w, dtype=np.int64).reshape(h, w) + 1000
    ranges = np.stack([time.astype(np.float32) + k * h * w for k in range(len(echoes))])
    ranges[0, 0, :2] = 0
    raw = (ranges + 32_768).astype(np.uint16)
    wsm = time.astype(np.float32) + 0.5
    buf = io.BytesIO()
    np.savez(
        buf,
        range_m=ranges,
        reflectivity_raw=raw,
        ray_xyz=rays,
        map_range_m=wsm,
        pixel_sensor_time_us=time,
    )
    meta = {
        "format": "h10_firing_lattice_v1",
        "sensor": sensor,
        "codec": codec,
        "clip_key": "clip",
        "sweeps": [{"file": "sweep.npz", "sensor_time_us": 1234, "camera_frame_id": 12, "returns": echoes}],
    }
    path = tmp_path / "head.tar"
    with tarfile.open(path, "w") as tar:
        for name, data in [("sweep.npz", buf.getvalue()), ("manifest.json", json.dumps(meta).encode())]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    dataset = NativeLidarDataset(path)
    batch = next(iter(DataLoader(dataset, batch_size=1)))
    assert batch["sensor"] == [sensor] and batch["clip_id"] == ["clip"]
    assert batch["sensor_time_us"].item() == 1234 and batch["camera_frame_id"].item() == 12
    assert not batch["azimuth_periodic"].item()
    assert dataset.returns == tuple(echoes)
    columns = batch["source_columns"][0].numpy()
    width = batch["aligned_width"].item()
    if et30x:
        assert width == w - 2
        expected = np.arange(1, w - 1)
        # The shared reference is halfway between banks. Each side needs a different source column.
        np.testing.assert_array_equal(columns[0, :width], expected - 1)
        np.testing.assert_array_equal(columns[1, :width], expected + 1)
        for bank in columns:
            np.testing.assert_array_equal(np.sort(bank), np.arange(w))
        inv_cols = np.argsort(columns, axis=1).repeat(45, axis=0)
        inv_rows = np.arange(h)[:, None]
    else:
        assert width == w
        np.testing.assert_array_equal(columns, np.arange(w)[None, :])
        inv_cols = np.arange(w)
        inv_rows = np.arange(h - 1, -1, -1)[:, None]
    for key, source in (
        ("range_m", ranges),
        ("reflectivity_raw", raw),
        ("map_range_m", wsm),
        ("ray_xyz", rays),
        ("pixel_sensor_time_us", time),
        ("firing_mask", np.any(rays != 0, axis=-1)),
    ):
        output = batch[key][0].numpy()
        restored = (
            output[:, inv_rows, inv_cols] if key in ("range_m", "reflectivity_raw") else output[inv_rows, inv_cols]
        )
        np.testing.assert_array_equal(restored, source, strict=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_p128_ring_offsets_wrap_and_keep_every_collision() -> None:
    angles = np.zeros((2, 128), dtype="<f4")
    angles[1, 1] = -0.2
    encoder = np.array([0, 1, 9, 19, 20, 35999], dtype=np.uint16)
    fired = np.zeros((128, len(encoder)), dtype=bool)
    fired[:2] = True
    slots = packet_slots(encoder, beam_angles_mdeg(angles.tobytes())[1], fired)
    np.testing.assert_array_equal(slots[0, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(slots[1, -1], [0, 1, 2, 3])
    assert slots[0, 1, 0] == slots[1, 0, 0] == 4
    assert np.count_nonzero(slots >= 0) == fired.sum()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("angles", "message"), [([0, 0, 10], "P128 encoder angles"), ([0, 4, 8, 12, 16], "cell contains 5 firings")]
)
def test_p128_packing_rejects_corrupt_archive_firings(angles: list[int], message: str) -> None:
    encoder = np.array(angles, dtype=np.uint16)
    with pytest.raises(ValueError, match=message):
        packet_slots(encoder, np.zeros(128), np.ones((128, len(angles)), dtype=bool))
