# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Lossless native-grid training pairs and their separate sensor-frame ray lookup."""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from cosmos_framework.data.tokenizer.lidar.pandar128 import beam_angles_mdeg, packet_slots

_ET30X = "lidar:hesai:roof:et30x"
_P128 = "lidar:top:center"
_POSITIONS = ("front", "left", "right", "rear")
_LAYOUTS: dict[str, tuple[str, tuple[str, ...]]] = {
    _ET30X: ("lidar/hesai_et30x/2542", ("first", "strongest")),
    _P128: ("lidar/hesai/p128", ("wire_block_1", "wire_block_2")),
    **{f"lidar:hesai:ftx180:srnd:{pos}": ("lidar/hesai/ftx180", ("single",)) for pos in _POSITIONS},
    **{
        f"lidar:robosense:em4:top:{pos}": (
            "lidar/robosense_em4/compressed",
            ("first_compressed_echo", "second_compressed_echo"),
        )
        for pos in _POSITIONS
    },
}


def _et30x_columns(rays: np.ndarray, fired: np.ndarray) -> tuple[np.ndarray, int]:
    """Map output columns to packet columns per bank. Keep unused firings in a trailing strip."""
    height, width = fired.shape
    if height != 8 * 45:
        raise ValueError("Expected eight 45-channel banks for ET30X")
    azimuth = np.arctan2(rays[..., 1].astype(np.float64), rays[..., 0])  # [H,W]
    banks = np.ma.median(np.ma.array(azimuth, mask=~fired).reshape(8, 45, width), axis=1)  # [8,W]
    reference = np.ma.median(banks, axis=0).compressed()  # [N]
    reference = np.sort(reference)[::-1]  # left to right
    packet_columns = np.arange(width)
    nearest = np.empty((8, len(reference)), dtype=np.intp)
    common = np.ones(len(reference), dtype=bool)
    for bank, angles in enumerate(banks):
        columns = packet_columns[~np.ma.getmaskarray(angles)]
        if not columns.size:
            # There is no jointly aligned region when an entire bank has no directions.
            return np.tile(packet_columns, (8, 1)), 0
        order = columns[np.argsort(angles.data[columns], kind="stable")]
        sorted_angles = angles.data[order]
        # Allow double-precision roundoff where a median lies on the common aperture boundary.
        eps = np.finfo(np.float64).eps
        common &= (reference >= sorted_angles[0] - eps) & (reference <= sorted_angles[-1] + eps)
        high = np.searchsorted(sorted_angles, reference).clip(0, len(order) - 1)
        low = np.maximum(high - 1, 0)
        # In this left-positive frame, choose the larger angle on a tie.
        nearer_high = abs(sorted_angles[high] - reference) <= abs(reference - sorted_angles[low])
        nearest[bank] = order[np.where(nearer_high, high, low)]

    # Accept a column only if all eight banks can contribute an unused packet column.
    used = np.zeros((8, width), dtype=bool)
    bank_ids = np.arange(8)
    aligned = []
    for index in np.flatnonzero(common):
        source = nearest[:, index]
        if not used[bank_ids, source].any():
            aligned.append(index)
            used[bank_ids, source] = True
    remainder = np.stack([packet_columns[~bank_used] for bank_used in used])
    return np.concatenate((nearest[:, aligned], remainder), axis=1), len(aligned)


class NativeLidarDataset(Dataset):
    """One sweep per item, with native echo planes, WSM depth and calibrated ray directions."""

    def __init__(self, archive: str | Path) -> None:
        self.archive: Path = Path(archive)
        self.sweeps: list[tuple[int, int, int, int]] = []
        self.sweep_calibrations: list[bytes] = []
        with tarfile.open(self.archive, "r:") as tar:
            manifest = tar.extractfile("manifest.json")
            if manifest is None:
                raise ValueError("Missing firing-lattice archive manifest")
            meta = json.load(manifest)
            self.sensor: str = meta["sensor"]
            self.clip_id: str = meta["clip_key"]
            layout = _LAYOUTS.get(self.sensor)
            self.azimuth_periodic: bool = self.sensor == _P128
            if (
                meta["format"] != "h10_firing_lattice_v1"
                or layout is None
                or meta["codec"] != layout[0]
                or meta.get("azimuth_periodic", False) is not self.azimuth_periodic
            ):
                raise ValueError(f"Unexpected firing-lattice format, codec or azimuth periodicity for {self.sensor}")
            self.returns: tuple[str, ...] = layout[1]
            calibrations: dict[str, bytes] = {}
            for sweep in meta["sweeps"]:
                if tuple(sweep["returns"]) != self.returns:
                    raise ValueError(f"Expected {self.returns} return order for {self.sensor}")
                member = tar.getmember(sweep["file"])
                self.sweeps.append((member.offset_data, member.size, sweep["sensor_time_us"], sweep["camera_frame_id"]))
                if self.azimuth_periodic:
                    digest = sweep["calibration_sha256"]
                    if digest not in calibrations:
                        member_stream = tar.extractfile(f"calibration/{digest}.bin")
                        if member_stream is None:
                            raise ValueError("Missing P128 ring calibration")
                        calibrations[digest] = member_stream.read()
                    self.sweep_calibrations.append(calibrations[digest])

    def __len__(self) -> int:
        return len(self.sweeps)

    def __getitem__(self, index: int) -> dict[str, np.ndarray | int | str]:
        offset, size, time_us, frame_id = self.sweeps[index]
        # Open per read so DataLoader workers never share a tar cursor.
        with self.archive.open("rb") as stream:
            stream.seek(offset)
            with np.load(io.BytesIO(stream.read(size)), allow_pickle=False) as sweep:
                pair = self._read_grid(sweep, self.sweep_calibrations[index] if self.azimuth_periodic else b"")
        return {**pair, "clip_id": self.clip_id, "sensor_time_us": time_us, "camera_frame_id": frame_id}

    def _read_grid(self, sweep: Mapping[str, np.ndarray], calibration: bytes) -> dict[str, np.ndarray | int | str]:
        rays = sweep["ray_xyz"]  # [H,W,3]
        ranges = sweep["range_m"]  # [E,H,W]
        attributes = sweep["reflectivity_raw"]  # [E,H,W]
        control = sweep["map_range_m"]  # [H,W]
        times = sweep["pixel_sensor_time_us"]  # [H,W]
        if (
            control.ndim != 2
            or rays.shape != (*control.shape, 3)
            or ranges.shape != (len(self.returns), *control.shape)
            or attributes.shape != ranges.shape
            or times.shape != control.shape
        ):
            raise ValueError(f"Expected aligned native echoes, control, timestamps and rays for {self.sensor}")
        height, width = control.shape
        fired = np.any(rays != 0, axis=-1)  # [H,W]
        if self.azimuth_periodic:
            encoder = sweep["encoder_centidegrees"]
            packets = packet_slots(encoder, beam_angles_mdeg(calibration)[1], fired)  # [H,1800,S]
            ring = np.arange(height)[:, None, None]  # [H,1,1]
            packet = np.maximum(packets, 0)  # [H,1800,S]
            valid = packets >= 0  # [H,1800,S]
            return {
                "range_m": np.where(valid, ranges[:, ring, packet], 0),  # [E,H,1800,S]
                "reflectivity_raw": np.where(valid, attributes[:, ring, packet], 0),  # [E,H,1800,S]
                "map_range_m": np.where(valid, control[ring, packet], 0),  # [H,1800,S]
                "ray_xyz": np.where(valid[..., None], rays[ring, packet], 0),  # [H,1800,S,3]
                "pixel_sensor_time_us": np.where(valid, times[ring, packet], 0),  # [H,1800,S]
                "firing_mask": valid,
                "source_columns": packets,
                "encoder_centidegrees": encoder,
                "aligned_width": 1800,
                "azimuth_periodic": True,
                "sensor": self.sensor,
            }
        if self.sensor == _ET30X:
            source_columns, aligned_width = _et30x_columns(rays, fired)  # [8,W]
            rows = np.arange(height)[:, None]  # [H,1]
            cols = np.repeat(source_columns, 45, axis=0)  # [H,W]
        else:
            # The native FTX180 and EM4 row zero points down. Return an elevation-up image.
            rows = np.arange(height - 1, -1, -1)[:, None]  # [H,1]
            source_columns = np.arange(width)[None, :]  # [1,W]
            cols = source_columns
            aligned_width = width
        return {
            "range_m": ranges[:, rows, cols],  # [E,H,W]
            "reflectivity_raw": attributes[:, rows, cols],  # [E,H,W]
            "map_range_m": control[rows, cols],  # [H,W]
            "ray_xyz": rays[rows, cols],  # [H,W,3]
            "pixel_sensor_time_us": times[rows, cols],  # [H,W]
            "firing_mask": fired[rows, cols],  # [H,W]
            "source_columns": source_columns,  # [banks,W]
            "aligned_width": aligned_width,
            "azimuth_periodic": self.azimuth_periodic,
            "sensor": self.sensor,
        }
