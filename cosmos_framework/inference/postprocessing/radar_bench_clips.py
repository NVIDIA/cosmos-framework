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

"""Write a generated radar clip in RadarBench's clip format, beside the real scans of the same window.

RadarBench (``packages/cosmos-benchmarks/benchmarks/radar-bench``) scores one ``.npz`` per clip in the VRAD
``save_clip_npz`` layout: ``clip_id``, ``num_gen_frames`` / ``num_gt_frames`` (equal), and per scan ``t`` the arrays
``gen_{t}_{key}`` / ``gt_{t}_{key}`` with ``key`` in ``xyz`` (float32 ``[N,3]``, metres, sensor frame), ``rcs`` (dBsm),
``doppler`` / ``doppler_relative`` (m/s) and ``snr`` (dB), plus an optional ``metadata_json``. RadarBench's own writer
(``radar_bench.clip_io``) lives in a separate package whose import pulls in the benchmark runtime, so the route writes the
same layout here; ``radar_bench_clips_test.py`` reads it back with RadarBench's reader when that package is importable.

Points: every occupied cell of a scan (``mask >= 0.5``; a decoded scan's mask is already resolved by the codec's validity
threshold) becomes one return at the cell centre's range / azimuth, with the decoded elevation, RCS and SNR and the
Doppler of its phase channels wrapped into ``[-A/2, A/2)`` by the scan's true ambiguity ``A``
(``evaluation.tokenizer.radar.sensor_noise.points_from_cells``, the radar KPI's own decoder). A cell whose phase is
undefined (``|(sin, cos)| <= 1e-6``) has no Doppler and is dropped; the count is recorded in the metadata.

``doppler_relative``: RadarBench scores the de-aliased radial velocity relative to the sensor and rejects the raw wrapped
sensor Doppler. It is recovered by unwrapping the measured value to the alias nearest the static world's,
``s + wrap(d - s, A)`` with ``s = -|v| cos(el) cos(az)``: the radial rate of a static point seen from a sensor moving
forward at the scan's ego speed ``|v|`` (``ego_speed_mps`` of the radar_bev manifest: the speed of the sensor origin, not
the rear axle). This is the radar team's VRAD-compatible ``doppler_relative`` (RSS / noise-robust KPI study, 2026-11-10),
in the sign convention of the ARS 620 grid (a static world ahead of a forward-moving sensor is negative). RadarBench's
checked-in real fixture carries the same quantity: its static returns sit at ``±|v| cos(az)``, not at zero. The
ego-compensated residual (the target's own radial velocity, zero for the static world) is written beside it as
``doppler_absolute`` = ``wrap(d - s, A)``; RadarBench does not score it. The motion model is forward translation along
the sensor's boresight, which holds for the front radar this writer serves; a turning vehicle's lateral sensor velocity
is not modelled, which only matters for a residual beyond ``A/2`` (~11 m/s).

Scope: this writer delivers the LEGACY RadarBench clip format only -- point clouds plus ``metadata_json`` -- which
RadarBench scores with its legacy metrics (EMD, MMD^2, return precision / recall / F1, ...). The updated radar KPIs
(Strict F1 and the ceiling v2 normalisation) need clip fields that this file does not provide in the form RadarBench's
updated reader takes (the radar-bench MR tracked change; an older RadarBench reader does not read them at all): the per-frame
``doppler_ambiguity_mps`` and ``ego_speed_mps`` arrays, ``radar_history_scans``, ``ceiling_v2_counts`` and a
density-matched cutoff declaration. (``metadata_json`` here does record the ambiguity and ego speed, but as diagnostics,
not as those reader fields.) A clip from this writer therefore reads back with ``None`` for them and gets no Strict F1 /
ceiling headline. Those inputs are to come from an evaluation-side adapter in RadarBench that reads this route's
``radar.safetensors``, frame IDs and the input archive and calls the framework's own KPI scorer; it is a follow-up and is
not part of this module.
"""

from __future__ import annotations

import dataclasses
import io
import json
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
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
from cosmos_framework.data.tokenizer.radar.preprocessing import (
    list_scans,
    load_radar_bev_bytes,
    load_radar_bev_manifest,
    unpack_scan_npz,
)
from cosmos_framework.evaluation.tokenizer.radar.sensor_noise import points_from_cells, wrap

RADAR_BENCH_CLIP_FILE = "radar_bench_clip.npz"
OCCUPIED_THRESHOLD = 0.5
_UNDEFINED_PHASE = 1e-6

PointCloud = dict[str, np.ndarray]


@dataclass(frozen=True)
class ReferenceScans:
    """The real scans of a generated window, read from the request's radar_bev archive."""

    grids: list[np.ndarray]  # T x [6,H,W] radar modality
    doppler_ambiguity: np.ndarray  # [T] m/s
    ego_speed_mps: np.ndarray  # [T] m/s, sensor origin
    scan_files: list[str]
    clip_key: str | None = None  # the archive manifest's MADS clip key


def static_doppler(azimuth_deg: np.ndarray, elevation_deg: np.ndarray, ego_speed_mps: float) -> np.ndarray:
    """Radial rate (m/s, positive receding) of a static point seen from a sensor moving forward at ``ego_speed_mps``."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    return -float(ego_speed_mps) * np.cos(el) * np.cos(az)


def doppler_relative(
    doppler_mps: np.ndarray, azimuth_deg: np.ndarray, elevation_deg: np.ndarray, ambiguity: float, ego_speed_mps: float
) -> np.ndarray:
    """Wrapped sensor Doppler unwrapped to the alias nearest the static world's value (VRAD ``doppler_relative``)."""
    static = static_doppler(azimuth_deg, elevation_deg, ego_speed_mps)
    return static + wrap(np.asarray(doppler_mps, np.float64) - static, ambiguity)


def scan_points(grid: np.ndarray, ambiguity: float, ego_speed_mps: float) -> tuple[PointCloud, int]:
    """One ``[6,H,W]`` scan -> a RadarBench point cloud and the number of occupied cells dropped for lacking a phase."""
    if grid.ndim != 3 or grid.shape[0] != NUM_CHANNELS:
        raise ValueError(f"Expected one radar scan [{NUM_CHANNELS},H,W], got {tuple(grid.shape)}")
    rows, cols = np.nonzero(grid[MASK] >= OCCUPIED_THRESHOLD)
    sin, cos = grid[SIN_PHASE, rows, cols], grid[COS_PHASE, rows, cols]
    keep = np.hypot(sin, cos) > _UNDEFINED_PHASE
    rows, cols = rows[keep], cols[keep]
    points = points_from_cells(
        rows,
        cols,
        grid[ELEVATION, rows, cols],
        grid[RADIOMETRIC_B, rows, cols],
        grid[SIN_PHASE, rows, cols],
        grid[COS_PHASE, rows, cols],
        ambiguity,
        snr_norm=grid[RADIOMETRIC_A, rows, cols],
    )
    r = points["range_m"]
    az, el = np.radians(points["azimuth_deg"]), np.radians(points["elevation_deg"])
    xyz = np.stack([r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)], axis=1)  # [N,3]
    relative = doppler_relative(
        points["doppler_mps"], points["azimuth_deg"], points["elevation_deg"], ambiguity, ego_speed_mps
    )
    static = static_doppler(points["azimuth_deg"], points["elevation_deg"], ego_speed_mps)
    cloud = {
        "xyz": xyz.reshape(-1, 3).astype(np.float32),
        "rcs": points["rcs_dbsm"].astype(np.float32),
        "snr": points["snr_db"].astype(np.float32),
        "doppler": points["doppler_mps"].astype(np.float32),
        "doppler_relative": relative.astype(np.float32),
        "doppler_absolute": (relative - static).astype(np.float32),
    }
    return cloud, int((~keep).sum())


def load_reference_scans(control_path: str | Path, camera_frame_ids: Sequence[int]) -> ReferenceScans:
    """The real radar scans (``modality="radar"``) of a radar_bev archive at the given camera-clock ids, in order.

    These are the scans the joint route read its HD-map control from (``load_radar_transfer_control``, read the same
    way: a local path or an object-store URI with the radar data credentials), so the generated and real scan ``t``
    describe the same ARS 620 cycle.
    """
    from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

    tar_bytes = load_radar_bev_bytes(str(control_path), backend_args=s3_backend_args())
    manifest = load_radar_bev_manifest(tar_bytes)
    scans = list_scans(manifest)
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for scan in scans:
        if scan.get("camera_frame_id") is not None:
            by_frame.setdefault(int(scan["camera_frame_id"]), []).append(scan)
    chosen: list[dict[str, Any]] = []
    # Two cycles can round to one camera frame (ids like [8, 8, 9]): a frame listed k times must hold exactly k scans, taken in
    # manifest order, as the window reader orders them.
    wanted: dict[int, int] = {}
    for frame_id in camera_frame_ids:
        wanted[int(frame_id)] = wanted.get(int(frame_id), 0) + 1
    taken: dict[int, int] = {}
    for frame_id in camera_frame_ids:
        candidates = by_frame.get(int(frame_id), [])
        if len(candidates) != wanted[int(frame_id)]:
            expected = "one scan" if wanted[int(frame_id)] == 1 else f"{wanted[int(frame_id)]} scans"
            raise ValueError(f"{control_path}: expected {expected} on camera frame {frame_id}, found {len(candidates)}")
        index = taken.get(int(frame_id), 0)
        taken[int(frame_id)] = index + 1
        chosen.append(candidates[index])
    for scan in chosen:
        if scan.get("ego_speed_mps") is None:
            raise ValueError(f"{control_path}: scan {scan['file']} carries no ego_speed_mps")
    grids: list[np.ndarray] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*") as tar:
        for scan in chosen:
            member = tar.extractfile(str(scan["file"]))
            if member is None:
                raise FileNotFoundError(f"{control_path}: missing {scan['file']}")
            grid = unpack_scan_npz(member.read(), modality="radar")  # [6,H,W]
            grid[MASK] = (grid[MASK] > 0.0).astype(grid.dtype)
            grids.append(grid)
    return ReferenceScans(
        grids=grids,
        doppler_ambiguity=np.asarray([float(scan["doppler_ambiguity"]) for scan in chosen], np.float64),
        ego_speed_mps=np.asarray([float(scan["ego_speed_mps"]) for scan in chosen], np.float64),
        scan_files=[str(scan["file"]) for scan in chosen],
        clip_key=manifest.get("clip_key"),
    )


def _write_points(arrays: dict[str, np.ndarray], prefix: str, frame_index: int, cloud: PointCloud) -> None:
    for key, value in cloud.items():
        arrays[f"{prefix}_{frame_index}_{key}"] = np.asarray(value, dtype=np.float32)


def save_radar_bench_clip(
    path: Path,
    clip_id: str,
    generated: Sequence[PointCloud],
    real: Sequence[PointCloud],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write the RadarBench / VRAD ``save_clip_npz`` layout; generated and real frame counts must match."""
    if len(generated) != len(real):
        raise ValueError(f"RadarBench needs equal frame counts, got {len(generated)} generated and {len(real)} real")
    arrays: dict[str, np.ndarray] = {
        "clip_id": np.array(clip_id),
        "num_gen_frames": np.array(len(generated)),
        "num_gt_frames": np.array(len(real)),
    }
    for index, cloud in enumerate(generated):
        _write_points(arrays, "gen", index, cloud)
    for index, cloud in enumerate(real):
        _write_points(arrays, "gt", index, cloud)
    if metadata is not None:
        arrays["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (path.stem + ".tmp.npz")
    np.savez(str(temporary), **arrays)
    temporary.rename(path)
    return path


def write_generated_radar_clip(
    output_radar: torch.Tensor,  # [1,6,T,H,W] decoded
    *,
    control_path: str | Path,
    camera_frame_ids: Sequence[int],
    clip_id: str,
    output_dir: Path,
    metadata: dict[str, Any] | None = None,
    upright: bool = False,
) -> Path:
    """``<output_dir>/radar_bench_clip.npz`` from a decoded generated clip and the real scans of its window.

    Legacy RadarBench format only (see the module docstring): the file scores with RadarBench's legacy metrics. It carries
    no Strict F1 / ceiling v2 inputs and no density-matched cutoff declaration; an evaluation-side adapter in RadarBench
    supplies those in a follow-up.
    """
    if output_radar.ndim != 5 or output_radar.shape[0] != 1 or output_radar.shape[1] != NUM_CHANNELS:
        raise ValueError(f"Expected decoded radar [1,{NUM_CHANNELS},T,H,W], got {tuple(output_radar.shape)}")
    generated_grid = output_radar[0].detach().float().cpu().numpy()  # [6,T,H,W]
    num_scans = int(generated_grid.shape[1])
    if len(camera_frame_ids) != num_scans:
        raise ValueError(f"{len(camera_frame_ids)} camera frame ids for {num_scans} generated scans")
    reference = load_reference_scans(control_path, camera_frame_ids)
    if upright:
        # The generation is upright (an upside-down front mount is rolled upright as training reads it): so is the reference.
        from cosmos_framework.data.tokenizer.radar.mount import undo_upside_down_mount

        reference = dataclasses.replace(
            reference, grids=[undo_upside_down_mount(torch.from_numpy(grid)).numpy() for grid in reference.grids]
        )
    generated: list[PointCloud] = []
    real: list[PointCloud] = []
    dropped = [0, 0]
    for t in range(num_scans):
        a, speed = float(reference.doppler_ambiguity[t]), float(reference.ego_speed_mps[t])
        cloud, lost = scan_points(generated_grid[:, t], a, speed)
        generated.append(cloud)
        dropped[0] += lost
        cloud, lost = scan_points(reference.grids[t], a, speed)
        real.append(cloud)
        dropped[1] += lost
    record = {
        "source": "cosmos_framework.inference (joint camera + radar transfer)",
        "radar_control": str(control_path),
        "camera_frame_ids": [int(value) for value in camera_frame_ids],
        "scan_files": reference.scan_files,
        "doppler_ambiguity_mps": reference.doppler_ambiguity.tolist(),
        "ego_speed_mps": reference.ego_speed_mps.tolist(),
        "doppler_relative": "s + wrap(d - s, A), s = -ego_speed cos(el) cos(az) (static world, forward motion)",
        "doppler_absolute": "wrap(d - s, A): ego-compensated, zero for the static world (not scored by RadarBench)",
        "occupied_threshold": OCCUPIED_THRESHOLD,
        "dropped_undefined_phase": {"generated": dropped[0], "real": dropped[1]},
        "frame": "sensor (x forward, y left, z up)",
        **(metadata or {}),
    }
    return save_radar_bench_clip(output_dir / RADAR_BENCH_CLIP_FILE, clip_id, generated, real, record)
