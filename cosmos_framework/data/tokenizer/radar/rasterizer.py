# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Rasterize ARS 620 detections and the world scenario map onto the shared grid.

Implements the representation in `projects/cosmos3/cosmos3/docs/radar_preprocessing.md`:
a polar range x azimuth grid, six channels with identical slot meanings for both
modalities, Doppler carried as wrapped phase, and RCS/SNR kept in decibels under
shared piecewise-linear normalization.

The reusable API writes packed ``radar_bev`` tars. The module CLI can also
round-trip one cycle and create diagnostic renders.
"""

import argparse  # noqa: I001
import io
import json
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from cosmos_framework.data.tokenizer.radar import alignment as radar_alignment
from cosmos_framework.data.tokenizer.radar import labels
from cosmos_framework.data.tokenizer.radar.ars620 import (
    Ars620Clip,
    TimeSource,
    load_ars620,
    load_ars620_from_bytes,
    validate_ars620_rig,
)
from cosmos_framework.data.tokenizer.radar.grid import (
    AZIMUTH_MAX_DEG,
    CHANNEL_NAMES,
    COS_PHASE,
    ELEVATION,
    GRID,
    GRID_ALIGN,
    MASK,
    RADIOMETRIC_A,
    RADIOMETRIC_B,
    RANGE_MAX_M,
    SENSOR_KEY,
    SIN_PHASE,
    Grid,
    azimuth_column,
    cell_centres,
    cell_of,
    empty_grid,
)
from cosmos_framework.data.tokenizer.radar.mads import (
    load_front_camera_timestamps,
    load_front_camera_timestamps_from_bytes,
)
from scipy.ndimage import grey_dilation  # pyrefly: ignore [missing-module-attribute]
from scipy.spatial.transform import Rotation, Slerp
from cosmos_framework.data.tokenizer.radar.ars620 import DEFAULT_TIME_SOURCE
from cosmos_framework.data.tokenizer.radar.ars620 import TIME_SOURCES
from cosmos_framework.data.tokenizer.radar.mads import check_output_prefix_matches_time_source

# Cross-cycle threads rarely help (GIL / memory bandwidth); default serial cycles.
# Override with RADAR_BEV_WORKERS when experimenting on large machines.
DEFAULT_WORKERS = max(1, min(int(os.environ.get("RADAR_BEV_WORKERS", "1")), 32))

# Detections reported at exactly the range bound are saturation codes, not
# measurements, so they are dropped rather than binned at maximum range. The
# ARS 620 shows no pile-up at any single distance (49267 distinct values, max
# 250.55 m), so unlike the old radar's 100.381/199.802 m overflow codes this is
# now only a guard.
RANGE_OVERFLOW_TOL_M = 0.01

# Colour span for decoded Doppler in the animation. A decoded velocity cannot
# leave +/-ambiguity/2 by construction; the ambiguity is reported per detection
# and is a continuum from 18.59 to 25.98 m/s, so this span covers the widest
# half-ambiguity and stays comparable across frames.
VELOCITY_SPAN_MPS = 13.0

# Owner id for every cell whose Doppler is the static field: vacant cells, all
# static map geometry, and objects flagged not moving. Movers take ids from 1.
STATIC_OWNER = 0

# Polyline densification step, chosen below the smallest cell dimension (0.25 m
# radially) so a rasterized line has no gaps.
POLYLINE_STEP_M = 0.09
FOOTPRINT_DILATION_M = 0.5
# This is a multi-level interchange; features tens of metres above or below the
# ego deck pass close by in plan view but cannot be seen by the radar.
DECK_WINDOW_M = 6.0
# Which block of `class_codes.json` supplies the (R, G) class codes. Combining
# crosswalk and road-marking semantics that radar cannot distinguish leaves 28
# classes, including the four reserved radar phenomena. The smaller lattice has
# minimum code separation 56/255, up from 46 in the former 36-class table.
CODE_TABLE = "codes_28"

# Products rendered from a single point rather than a line or a filled region.
# Their one cell is stamped into a plus by `_plus_stamp`.
VERTICAL_PRODUCTS = frozenset({"poles", "traffic_lights", "traffic_signs"})
# Products that arrive as `surface` geometry: a closed vertex ring bounding a
# patch of paint. Tracing the ring as a polyline would leave a hollow outline
# with the closing edge missing, so these are filled instead.
SURFACE_PRODUCTS = frozenset({"crosswalks", "road_markings"})
# `load_class_geometry` flattens away the geometry type, so a surface product
# carrying a plain polyline would otherwise be filled as if it enclosed area.
# Anything below this encloses no meaningful region and stays a polyline.
MIN_SURFACE_AREA_M2 = 0.1

# Painted markings are laid down intermittently, so these products are rasterized
# as stripes instead of a continuous line, as (stripe, gap) in metres.
# `road_boundaries` is deliberately absent: a curb, wall, or barrier is one
# unbroken structure.
#
# The stripes are synthesized rather than read from the labels. `3d_lanelines`
# does carry a per-vertex `styles` attribute (across the probe clip: 363
# LONG_DASHED_SINGLE, 314 SOLID_SINGLE, 32 SHORT_DASHED_SINGLE, 21 OTHER), so a
# style-faithful render is possible and would leave the solid lines continuous.
# Dashing every lane line uniformly is the chosen behaviour anyway, and
# `3d_wait_lines` declares no style at all, so nothing is recoverable there.
DASH_PATTERN_M: dict[str, tuple[float, float]] = {
    # The LONG_DASHED stripe geometry.
    "lanelines": (3.0, 6.0),
    # Stop bars measure 2.5-7.2 m in the probe clip, so they are shorter than a
    # single lane-line period and that pattern would truncate them to their
    # first stripe rather than dash them. This one fits several stripes into
    # even the shortest bar.
    "wait_lines": (0.5, 0.5),
}
# Arm length of the plus stamp, in cells. A pole is 0.2-0.3 m across, so a single
# cell is the physically honest footprint, but a lone cell does not survive the
# tokenizer's 16x downsampling. Arms are counted in cells rather than metres so
# the stamp is the same size at 5 m and at 250 m, where a cell is 20x wider.
PLUS_STAMP_ARM_CELLS = 1

# The label products spell their subtypes differently from the class-code table,
# so raw `product:subtype` keys are translated before lookup. Keys absent here
# fall through unchanged, which is correct for `lanelines`, `wait_lines`, and
# `poles:*`.
CLASS_KEY_ALIASES: dict[str, str] = {
    "road_boundaries:barrier": "boundary:barrier",
    "road_boundaries:fence": "boundary:fence",
    "road_boundaries:obstacle_bars": "boundary:obstacle_bars",
    "road_boundaries:road_boundary": "boundary:road_boundary",
    "road_boundaries:tall_curb": "boundary:tall_curb",
    "road_boundaries:wall": "boundary:wall",
    # A trunk and canopy scatter diffusely across many cells and heights, unlike
    # the compact verticals the other `poles:*` subtypes describe, so trees take
    # the reserved `vegetation` code instead of a pole code.
    "poles:TREE": "vegetation",
}


def class_key(raw: str) -> str:
    """Translate a raw `product:subtype` label key to a class-code table key."""
    # Preserve each feature's geometry while merging every present and future
    # paint subtype into one radiometric class.
    if raw.split(":", 1)[0] in SURFACE_PRODUCTS:
        return "painted_marking"
    return CLASS_KEY_ALIASES.get(raw, raw)


DEFAULT_CONSTANTS_DIR = Path(__file__).with_name("constants")


@dataclass(frozen=True, slots=True)
class Normalization:
    """Piecewise-linear channel bounds."""

    lo: float
    mid: float
    hi: float

    def forward(self, x: np.ndarray) -> np.ndarray:
        below = (x - self.mid) / (self.mid - self.lo)
        above = (x - self.mid) / (self.hi - self.mid)
        return np.clip(np.where(x < self.mid, below, above), -1.0, 1.0)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        return np.where(y < 0.0, self.mid + y * (self.mid - self.lo), self.mid + y * (self.hi - self.mid))


_CONSTANTS_CACHE: dict[str, tuple[dict[str, Normalization], dict[str, tuple[int, int]], dict[str, float]]] = {}


def load_constants(path: Path) -> tuple[dict[str, Normalization], dict[str, tuple[int, int]]]:
    """Read the frozen normalization constants and the 32 class codes."""
    norms, codes, _ = _load_raster_constants(path)
    return norms, codes


def load_returnability(path: Path) -> dict[str, float]:
    """Read per-class return rates, cached per worker."""
    _, _, returnability = _load_raster_constants(path)
    return returnability


def _check_grid_matches_spec(grid_spec: dict, path: Path) -> None:
    """Fail loudly if the frozen grid spec and the module constants disagree.

    The spec file is what the docs and the tokenizer are written against, while
    `GRID` is what actually bins detections. Silently diverging would produce
    tars whose contents contradict their own manifest.
    """
    if not grid_spec:
        return
    expected = {
        "range_bins": GRID.range_bins,
        "azimuth_cols": GRID.azimuth_cols,
    }
    for field, value in expected.items():
        if field in grid_spec and int(grid_spec[field]) != value:
            raise ValueError(f"{path / 'normalization.json'}: grid.{field}={grid_spec[field]} but code uses {value}")
    if "range_m" in grid_spec and float(grid_spec["range_m"][1]) != RANGE_MAX_M:
        raise ValueError(
            f"{path / 'normalization.json'}: grid.range_m={grid_spec['range_m']} but code uses {RANGE_MAX_M}"
        )
    if "azimuth_deg" in grid_spec and float(grid_spec["azimuth_deg"][1]) != AZIMUTH_MAX_DEG:
        raise ValueError(
            f"{path / 'normalization.json'}: grid.azimuth_deg={grid_spec['azimuth_deg']} but code uses "
            f"+/-{AZIMUTH_MAX_DEG}"
        )


def _load_raster_constants(
    path: Path,
) -> tuple[dict[str, Normalization], dict[str, tuple[int, int]], dict[str, float]]:
    cache_key = str(path.resolve())
    cached = _CONSTANTS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    spec = json.loads((path / "normalization.json").read_text())
    _check_grid_matches_spec(spec.get("grid", {}), path)
    norm_raw = spec["constants"]
    norms = {k: Normalization(v["lo"], v["mid"], v["hi"]) for k, v in norm_raw.items()}
    codes_raw = json.loads((path / "class_codes.json").read_text())[CODE_TABLE]["classes"]
    codes = {k: (int(v["R"]), int(v["G"])) for k, v in codes_raw.items()}
    returnability = {key: value["return_rate"] for key, value in codes_raw.items()}
    packed = (norms, codes, returnability)
    _CONSTANTS_CACHE[cache_key] = packed
    return packed


def _save_npz_bytes(**arrays: np.ndarray) -> bytes:
    """Pack sparse scan arrays into an uncompressed npz (faster than zlib)."""
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _write_npz(path: Path, **arrays: np.ndarray) -> None:
    np.savez(path, **arrays)


def _write_npz_from_payload(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)


def _resolve_object_boxes_tar(label_src: Path) -> Path | None:
    """Return the dynamic-object tar, preferring curated ``all_object_info``."""
    for name in ("all_object_info.tar", "objects.tar"):
        candidate = label_src / name
        if candidate.exists():
            return candidate
    return None


def phase_of(radial_velocity: np.ndarray, doppler_ambiguity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wrapped Doppler as (sin, cos) of pi * u, where u = v / (ambiguity / 2)."""
    u = radial_velocity / (doppler_ambiguity / 2.0)
    return np.sin(np.pi * u), np.cos(np.pi * u)


def velocity_of(sin_phase: np.ndarray, cos_phase: np.ndarray, doppler_ambiguity: float) -> np.ndarray:
    """Invert `phase_of`; needs the cycle's ambiguity, which is not a channel."""
    return np.arctan2(sin_phase, cos_phase) / np.pi * (doppler_ambiguity / 2.0)


def rasterize_radar(
    clip: Ars620Clip, scan_index: int, norms: dict[str, Normalization]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render one decoded ARS 620 cycle on the MADS canvas."""
    selected = clip.scan_index == scan_index
    return rasterize_detections(
        distance=clip.distance[selected],
        azimuth=clip.azimuth[selected],
        elevation=clip.elevation[selected],
        radial_velocity=clip.radial_velocity[selected],
        doppler_ambiguity=clip.doppler_ambiguity[selected],
        snr=clip.snr[selected],
        rcs=clip.rcs[selected],
        norms=norms,
    )


def rasterize_detections(
    *,
    distance: np.ndarray,
    azimuth: np.ndarray,
    elevation: np.ndarray,
    radial_velocity: np.ndarray,
    doppler_ambiguity: np.ndarray,
    snr: np.ndarray,
    rcs: np.ndarray,
    norms: dict[str, Normalization],
    shape: Grid = GRID,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One radar cycle's detections on the grid, normalized to [-1, 1].

    Where two detections share a cell the stronger RCS wins; at 1024 x 1024 this
    affects 0.25% of detections, which is why the finer grid was chosen.

    Returns the dense grid plus occupied ``(row, col)`` indices for packing.
    """
    grid = empty_grid(shape)
    row, col, inside = cell_of(distance, np.degrees(azimuth), shape)
    inside &= distance < shape.range_span_m - RANGE_OVERFLOW_TOL_M
    row, col = row[inside], col[inside]
    rcs, snr = rcs[inside], snr[inside]
    elevation = np.degrees(elevation[inside])
    sin_phase, cos_phase = phase_of(radial_velocity[inside], doppler_ambiguity[inside])

    # Resolve collisions by writing in ascending RCS so the strongest lands last.
    order = np.argsort(rcs, kind="stable")
    row, col = row[order], col[order]
    grid[ELEVATION, row, col] = norms["elevation"].forward(elevation[order])
    grid[RADIOMETRIC_A, row, col] = norms["snr"].forward(snr[order])
    grid[RADIOMETRIC_B, row, col] = norms["rcs"].forward(rcs[order])
    grid[SIN_PHASE, row, col] = sin_phase[order]
    grid[COS_PHASE, row, col] = cos_phase[order]
    grid[MASK, row, col] = 1.0
    packed = row * shape.azimuth_cols + col
    _, first_in_rev = np.unique(packed[::-1], return_index=True)
    keep = len(packed) - 1 - first_in_rev
    return grid, row[keep], col[keep]


def decode_radar(grid: np.ndarray, doppler_ambiguity: float, norms: dict[str, Normalization]) -> dict:
    """Read a radar grid back to detections, for round-trip verification."""
    row, col = np.nonzero(grid[MASK] > 0.0)
    ranges, azimuths = cell_centres()
    return {
        "distance": ranges[row],
        "azimuth": azimuths[col],
        "elevation": np.radians(norms["elevation"].inverse(grid[ELEVATION, row, col])),
        "snr": norms["snr"].inverse(grid[RADIOMETRIC_A, row, col]),
        "rcs": norms["rcs"].inverse(grid[RADIOMETRIC_B, row, col]),
        "radial_velocity": velocity_of(grid[SIN_PHASE, row, col], grid[COS_PHASE, row, col], doppler_ambiguity),
    }


def roundtrip_errors(
    clip: Ars620Clip, sel: np.ndarray, grid: np.ndarray, norms: dict[str, Normalization]
) -> dict[str, np.ndarray]:
    """Per-detection encode/decode error, read back at each detection's own cell.

    Comparing at the cell rather than pairing sorted lists is what isolates
    quantization error from mismatches between detections at similar range.
    """
    keep = clip.distance[sel] < RANGE_MAX_M - RANGE_OVERFLOW_TOL_M
    distance = clip.distance[sel][keep]
    row, col, inside = cell_of(distance, np.degrees(clip.azimuth[sel][keep]))
    row, col = row[inside], col[inside]
    ranges, azimuths = cell_centres()
    ambiguity = clip.doppler_ambiguity[sel][keep][inside]
    return {
        "range": np.abs(ranges[row] - distance[inside]),
        "azimuth_deg": np.abs(np.degrees(azimuths[col] - clip.azimuth[sel][keep][inside])),
        "snr": np.abs(norms["snr"].inverse(grid[RADIOMETRIC_A, row, col]) - clip.snr[sel][keep][inside]),
        "rcs": np.abs(norms["rcs"].inverse(grid[RADIOMETRIC_B, row, col]) - clip.rcs[sel][keep][inside]),
        "radial_velocity": np.abs(
            velocity_of(grid[SIN_PHASE, row, col], grid[COS_PHASE, row, col], ambiguity)
            - clip.radial_velocity[sel][keep][inside]
        ),
    }


# A single entry that holds the pose array alongside its Slerp. Keying a dict on
# ``id(poses)`` is not sound here: each clip loads its own pose array and frees it
# when ``process_clip`` returns, so a later clip's array can land on the same
# address and be handed the earlier clip's rotations while its translations stay
# correct. Keeping the reference makes the identity test below meaningful and
# bounds the cache to one clip.
_SLERP_CACHE: tuple[np.ndarray, Slerp] | None = None


def _cached_slerp(poses: np.ndarray) -> Slerp:
    """Reuse one Slerp per pose array across many fractional-frame queries."""
    global _SLERP_CACHE

    cached = _SLERP_CACHE
    if cached is not None and cached[0] is poses:
        return cached[1]
    slerp = Slerp(np.arange(len(poses)), Rotation.from_matrix(poses[:, :3, :3]))
    _SLERP_CACHE = (poses, slerp)
    return slerp


def interpolate_poses_at(poses: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Interpolate rig poses at fractional frames, caching the Slerp object."""
    clamped = np.clip(frames, 0.0, len(poses) - 1.0)
    rotations = _cached_slerp(poses)(clamped)
    lower = np.clip(np.floor(clamped).astype(int), 0, len(poses) - 2)
    weight = (clamped - lower)[:, None]
    translations = poses[lower, :3, 3] * (1.0 - weight) + poses[lower + 1, :3, 3] * weight
    out = np.zeros((len(frames), 4, 4))
    out[:, :3, :3] = rotations.as_matrix()
    out[:, :3, 3] = translations
    out[:, 3, 3] = 1.0
    return out


def sensor_velocity(poses: np.ndarray, frame: float, sensor_to_rig: np.ndarray, framerate: float) -> np.ndarray:
    """Sensor-frame velocity of the sensor origin at a fractional frame."""
    delta = 0.5
    transforms = interpolate_poses_at(poses, np.array([frame - delta, frame, frame + delta], dtype=np.float64))
    return sensor_velocity_from_transforms(transforms, sensor_to_rig, framerate, delta=delta)


def sensor_velocity_from_transforms(
    transforms: np.ndarray, sensor_to_rig: np.ndarray, framerate: float, *, delta: float = 0.5
) -> np.ndarray:
    """Sensor-frame velocity from pre-interpolated poses at ``[f-d, f, f+d]``."""
    origin = sensor_to_rig[:3, 3]
    world = np.einsum("nij,j->ni", transforms[:, :3, :3], origin) + transforms[:, :3, 3]
    velocity_world = (world[2] - world[0]) / (2.0 * delta / framerate)
    velocity_rig = transforms[1, :3, :3].T @ velocity_world
    return sensor_to_rig[:3, :3].T @ velocity_rig


def sensor_from_world_at_frac(sensor_to_rig: np.ndarray, poses: np.ndarray, frame: float) -> np.ndarray:
    """`labels.sensor_from_world_at` at a fractional frame.

    Cycles arrive every 74 ms against a 33 ms frame grid, so snapping to the
    nearest frame would make the map jerk backwards and forwards under a
    smoothly moving radar.
    """
    rig_to_world = interpolate_poses_at(poses, np.array([frame], dtype=np.float64))[0]
    return np.linalg.inv(sensor_to_rig) @ np.linalg.inv(rig_to_world)


def line_of_sight_at_cells(
    row: np.ndarray, col: np.ndarray, elevation_deg: np.ndarray, shape: Grid = GRID
) -> np.ndarray:
    """Unit vector from the sensor to occupied cells, shape ``(N, 3)``."""
    _, azimuths = cell_centres(shape)
    azimuth = azimuths[col]
    elevation = np.radians(elevation_deg)
    horizontal = np.cos(elevation)
    return np.stack([horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), np.sin(elevation)], axis=-1)


def line_of_sight_field(elevation_deg: np.ndarray) -> np.ndarray:
    """Unit vector from the sensor to every cell, as (range, azimuth, 3).

    Azimuth comes from the cell centre and elevation from the grid's own
    elevation channel, so the direction used to build Doppler is exactly the
    direction a decoder would recover. Vacant cells hold elevation 0 and reduce
    to the horizontal direction.
    """
    _, azimuths = cell_centres()
    azimuth = np.broadcast_to(azimuths, elevation_deg.shape)
    elevation = np.radians(elevation_deg)
    horizontal = np.cos(elevation)
    return np.stack([horizontal * np.cos(azimuth), horizontal * np.sin(azimuth), np.sin(elevation)], axis=-1)


def _fill_map_phase_channels(
    grid: np.ndarray,
    owner: np.ndarray,
    *,
    velocity: np.ndarray,
    doppler_ambiguity: float,
    movers: list[np.ndarray],
    sensor_from_world: np.ndarray,
    norms: dict[str, Normalization],
    occupied_row: np.ndarray,
    occupied_col: np.ndarray,
    shape: Grid = GRID,
) -> None:
    """Write sin/cos Doppler phase on occupied map cells only."""
    if occupied_row.size == 0:
        return
    row, col = occupied_row, occupied_col
    elevation_deg = norms["elevation"].inverse(grid[ELEVATION, row, col])
    line_of_sight = line_of_sight_at_cells(row, col, elevation_deg, shape)
    rate = range_rate(line_of_sight, velocity, np.zeros(3, dtype=np.float64))
    owner_at_cell = owner[row, col]
    rotation = sensor_from_world[:3, :3]
    for index, world_velocity in enumerate(movers, start=1):
        cells = owner_at_cell == index
        if cells.any():
            rate[cells] = range_rate(line_of_sight[cells], velocity, rotation @ world_velocity)
    sin_phase, cos_phase = phase_of(rate, np.full(len(row), doppler_ambiguity, dtype=np.float32))
    grid[SIN_PHASE, row, col] = sin_phase
    grid[COS_PHASE, row, col] = cos_phase


def range_rate(line_of_sight: np.ndarray, sensor_velocity: np.ndarray, target_velocity: np.ndarray) -> np.ndarray:
    """Radial rate along `line_of_sight` for a target moving at `target_velocity`.

    Both velocities are in the sensor frame. A sensor translating at `v` closes
    on a static target at `-u . v`, which is the sensor's negative-is-closing
    sign, and a moving target is the same expression with its own velocity added.
    """
    return line_of_sight @ (target_velocity - sensor_velocity)


def object_velocities(boxes: list[list[labels.ObjectBox]], frame_index: int, framerate: float) -> dict[str, np.ndarray]:
    """World-frame velocity of every object present at `frame_index`.

    Central differences use both neighbouring annotated frames where possible.
    A one-sided difference keeps newly appearing or disappearing tracks from
    silently falling back to static motion. `all_object_info` carries a pose and
    an `object_is_moving` flag but no velocity or timestamp, so frames are
    assumed uniformly spaced at `framerate`.
    """
    if not boxes or not 0 <= frame_index < len(boxes):
        return {}
    current = {box.object_id: box.object_to_world[:3, 3] for box in boxes[frame_index]}
    before = {box.object_id: box.object_to_world[:3, 3] for box in boxes[frame_index - 1]} if frame_index > 0 else {}
    after = (
        {box.object_id: box.object_to_world[:3, 3] for box in boxes[frame_index + 1]}
        if frame_index + 1 < len(boxes)
        else {}
    )
    velocity: dict[str, np.ndarray] = {}
    for object_id, position in current.items():
        if object_id in before and object_id in after:
            velocity[object_id] = (after[object_id] - before[object_id]) * (framerate / 2.0)
        elif object_id in after:
            velocity[object_id] = (after[object_id] - position) * framerate
        elif object_id in before:
            velocity[object_id] = (position - before[object_id]) * framerate
    return velocity


def polyline_samples(vertices: np.ndarray, step: float = POLYLINE_STEP_M) -> np.ndarray:
    """Resample a polyline so consecutive samples cannot skip a cell."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(vertices) < 2:
        return vertices
    pieces: list[np.ndarray] = []
    for start, end in zip(vertices[:-1], vertices[1:]):
        count = max(int(np.linalg.norm(end - start) / step), 1)
        pieces.append(start + np.linspace(0.0, 1.0, count, endpoint=False)[:, None] * (end - start))
    pieces.append(vertices[-1:])
    return np.concatenate(pieces)


def dashed_polyline_samples(
    vertices: np.ndarray,
    stripe: float,
    gap: float,
    step: float = POLYLINE_STEP_M,
) -> np.ndarray:
    """Resample a polyline, keeping only the samples that land on a stripe.

    The label geometry runs continuously through a dashed marking, so the stripes
    are cut on arc length. Phase starts at the polyline's first vertex, because
    the labels do not record where a real stripe begins and so no true phase is
    recoverable. Cutting here rather than per cycle is safe: the world -> sensor
    transform is rigid, so it preserves arc length and cannot move a stripe.

    A polyline shorter than one stripe survives whole rather than vanishing, so
    the caller is responsible for choosing a period the product can fit: a
    pattern coarser than the feature truncates it instead of dashing it.
    """
    samples = polyline_samples(vertices, step)
    if len(samples) < 2:
        return samples
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))])
    return samples[(arc % (stripe + gap)) < stripe]


def points_in_polygon_xy(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Ray-casting point-in-polygon test for ``(N, 2)`` points against a closed ring."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return np.zeros(len(points), dtype=bool)
    if not np.allclose(poly[0], poly[-1]):
        poly = np.concatenate([poly, poly[:1]], axis=0)
    x = points[:, 0][:, None]
    y = points[:, 1][:, None]
    x1, y1 = poly[:-1, 0], poly[:-1, 1]
    x2, y2 = poly[1:, 0], poly[1:, 1]
    denom = y2 - y1
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / denom + x1)
    return np.bitwise_xor.reduce(cond, axis=1)


def ring_area(ring: np.ndarray) -> float:
    """Plan-view area enclosed by a vertex ring, by the shoelace formula."""
    plan = np.asarray(ring, dtype=np.float64)[:, :2]
    x = plan[:, 0]
    y = plan[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def surface_boundary(vertices: np.ndarray, step: float = POLYLINE_STEP_M) -> np.ndarray:
    """The closed boundary of a surface ring, densified in world frame.

    Emitted alongside the polar fill because a patch narrower than one grid cell
    contains no cell centre, so the fill would miss it entirely; the boundary at
    least paints it as a line. Closing the ring also supplies the final edge,
    which treating the ring as an open polyline would drop.
    """
    ring = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(ring) < 3:
        return polyline_samples(ring, step)
    return polyline_samples(np.concatenate([ring, ring[:1]]), step)


def plane_through(points: np.ndarray) -> tuple[float, float, float]:
    """Least-squares plane `z = a*x + b*y + c` through sensor-frame points.

    A ring whose plan view is nearly a line gives an ill-conditioned fit that
    could extrapolate to an absurd height, so a ring that is flat enough to not
    need a slope is reduced to a constant instead.
    """
    points = np.asarray(points, dtype=np.float64)
    if float(np.ptp(points[:, 2])) < 0.05:
        return 0.0, 0.0, float(points[:, 2].mean())
    design = np.column_stack([points[:, 0], points[:, 1], np.ones(len(points))])
    fit, *_ = np.linalg.lstsq(design, points[:, 2], rcond=None)
    return float(fit[0]), float(fit[1]), float(fit[2])


def polar_polygon_fill(ring: np.ndarray, plane: tuple[float, float, float], shape: Grid = GRID) -> np.ndarray:
    """Fill a sensor-frame polygon densely in grid space: one sample per cell.

    A lattice in metres cannot fill the grid, because a feature a few metres
    away spans hundreds of azimuth columns whose arc length is millimetres, so
    any fixed spacing leaves gaps that the panel dilation then hides. Instead
    the polygon's polar window is enumerated cell by cell and each cell centre
    is tested against the polygon, which fills exactly the covered cells at any
    range and cannot write one twice.

    `plane` gives height as `z = a*x + b*y + c`. Since `_paint` bins by 3D
    distance, a cell at distance d holds a sample at horizontal radius
    sqrt(d^2 - z^2), and z depends on that radius when the surface is sloped, so
    the radius is refined by a short fixed-point iteration. Two passes suffice:
    road camber keeps the height gradient far below 1.

    The interior test is point-in-polygon rather than a fan of triangles from
    the centroid, because direction-arrow paint is non-convex and a fan would
    spill outside it.
    """
    plan = np.asarray(ring, dtype=np.float64)[:, :2]
    closed = np.concatenate([plan, plan[:1]]) if not np.allclose(plan[0], plan[-1]) else plan
    azimuth_max = shape.azimuth_span_deg

    # Azimuth sweeps monotonically along a straight segment seen from outside,
    # so the angular extremes of any polygon lie at its vertices. Only the near
    # range needs the edge distance, where the foot of the perpendicular wins.
    spans_origin = bool(points_in_polygon_xy(np.array([[0.0, 0.0]]), closed)[0])
    corner_azimuth = np.degrees(np.arctan2(closed[:, 1], closed[:, 0]))
    height_at_ring = plane[0] * closed[:, 0] + plane[1] * closed[:, 1] + plane[2]
    low_range = 0.0 if spans_origin else _min_distance_to_ring(closed)
    high_range = float(np.hypot(np.linalg.norm(closed, axis=1).max(), np.abs(height_at_ring).max()))
    if spans_origin or corner_azimuth.max() - corner_azimuth.min() > 180.0:
        low_azimuth, high_azimuth = -azimuth_max, azimuth_max
    else:
        low_azimuth, high_azimuth = float(corner_azimuth.min()), float(corner_azimuth.max())

    row_lo = max(int(np.floor(low_range / shape.range_span_m * shape.range_bins)), 0)
    row_hi = min(int(np.ceil(high_range / shape.range_span_m * shape.range_bins)) + 1, shape.range_bins)
    # Taken as min/max of the mapped endpoints rather than mapped in order, so
    # the window does not depend on whether columns rise or fall with azimuth.
    edges = azimuth_column(np.array([low_azimuth, high_azimuth]), shape)
    col_lo = max(int(np.floor(edges.min())), 0)
    col_hi = min(int(np.ceil(edges.max())) + 1, shape.azimuth_cols)
    if row_hi <= row_lo or col_hi <= col_lo:
        return np.zeros((0, 3))

    ranges, azimuths = cell_centres(shape)
    distance = ranges[row_lo:row_hi][:, None]
    cosine, sine = np.cos(azimuths[col_lo:col_hi])[None, :], np.sin(azimuths[col_lo:col_hi])[None, :]
    radius = np.broadcast_to(distance, (row_hi - row_lo, col_hi - col_lo)).astype(np.float64)
    for _ in range(2):
        height = plane[0] * radius * cosine + plane[1] * radius * sine + plane[2]
        radius = np.sqrt(np.maximum(distance**2 - height**2, 0.0))
    x, y = radius * cosine, radius * sine
    candidates = np.stack([x.ravel(), y.ravel()], axis=-1)
    inside = points_in_polygon_xy(candidates, closed)
    if not inside.any():
        return np.zeros((0, 3))
    height = (plane[0] * x + plane[1] * y + plane[2]).ravel()
    return np.column_stack([candidates[inside], height[inside]])


def surface_fill(local: np.ndarray, shape: Grid = GRID) -> np.ndarray:
    """Dense grid-space fill for a surface ring already in the sensor frame.

    Falls back to nothing when the ring encloses no meaningful area: the
    boundary job emitted beside it already covers that case.
    """
    if len(local) < 3 or ring_area(local) < MIN_SURFACE_AREA_M2:
        return np.zeros((0, 3))
    return polar_polygon_fill(local, plane_through(local), shape)


def _min_distance_to_ring(ring: np.ndarray) -> float:
    """Shortest distance from the sensor origin to a closed polygon boundary.

    Needed exactly rather than from the corners: the nearest point of a rotated
    rectangle is usually the perpendicular foot on an edge, and starting the
    range window a corner too far would leave the object's leading cells empty.
    """
    start, end = ring[:-1], ring[1:]
    edge = end - start
    length = np.maximum((edge**2).sum(axis=1), 1e-12)
    step = np.clip(-(start * edge).sum(axis=1) / length, 0.0, 1.0)
    return float(np.linalg.norm(start + step[:, None] * edge, axis=1).min())


def footprint_samples(box: labels.ObjectBox, sensor_from_world: np.ndarray, shape: Grid = GRID) -> np.ndarray:
    """Fill an object footprint densely in grid space: one sample per cell.

    A cuboid is the flat special case of `polar_polygon_fill`, taking the box
    centre height as a constant plane.

    Returns are dilated by half a metre because they cluster just outside the
    annotated box: with no dilation no box in the probe clip collected even
    three returns.
    """
    poly, _ = labels.box_footprint(box, sensor_from_world)
    poly = poly[:4]
    centre = poly.mean(axis=0)
    radii = np.maximum(np.linalg.norm(poly - centre, axis=1, keepdims=True), 1e-6)
    poly = centre + (poly - centre) * (1.0 + FOOTPRINT_DILATION_M / radii)
    height = float(labels.transform_points(box.object_to_world[:3, 3][None], sensor_from_world)[0, 2])
    return polar_polygon_fill(poly, (0.0, 0.0, height), shape)


def _sample_cells(points: np.ndarray, shape: Grid = GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Project sensor-frame samples to in-bounds grid indices and elevation degrees."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return None
    horizontal = np.hypot(points[:, 0], points[:, 1])
    distance = np.hypot(horizontal, points[:, 2])
    keep = (distance > 1e-6) & (np.abs(points[:, 2]) <= DECK_WINDOW_M)
    if not keep.any():
        return None
    points = points[keep]
    horizontal = horizontal[keep]
    distance = distance[keep]
    row, col, inside = cell_of(distance, np.degrees(np.arctan2(points[:, 1], points[:, 0])), shape)
    row, col = row[inside], col[inside]
    if len(row) == 0:
        return None
    elevation = np.degrees(np.arctan2(points[inside, 2], np.maximum(horizontal[inside], 1e-6)))
    return row, col, elevation


def _plus_stamp(
    row: np.ndarray, col: np.ndarray, elevation: np.ndarray, shape: Grid = GRID
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Grow single-cell samples into a plus of cells, dropping arms off the grid.

    The arms inherit the centre's elevation, which belongs to the feature rather
    than to the cell. Arms that fall outside the grid are dropped rather than
    clipped onto the edge, so a pole at the azimuth limit does not smear a
    column of paint down the border.
    """
    offsets = [(0, 0)]
    for arm in range(1, PLUS_STAMP_ARM_CELLS + 1):
        offsets += [(-arm, 0), (arm, 0), (0, -arm), (0, arm)]
    rows = np.concatenate([row + row_offset for row_offset, _ in offsets])
    cols = np.concatenate([col + col_offset for _, col_offset in offsets])
    elevations = np.tile(elevation, len(offsets))
    keep = (rows >= 0) & (rows < shape.range_bins) & (cols >= 0) & (cols < shape.azimuth_cols)
    return rows[keep], cols[keep], elevations[keep]


def _paint(
    grid: np.ndarray,
    owner: np.ndarray,
    owner_id: int,
    points: np.ndarray,
    code: tuple[int, int],
    norms: dict[str, Normalization],
    *,
    stamp: bool = False,
    count_cells: bool = True,
) -> int:
    """Write one feature's samples into the class, elevation, and mask channels.

    `owner` records which feature last wrote each cell. Because features are
    painted in ascending returnability, the surviving owner is the strongest
    reflector in that cell, and the phase channels are derived from it later so
    that all six channels describe the same feature.
    """
    sampled = _sample_cells(points)
    if sampled is None:
        return 0
    row, col, elevation = sampled
    if stamp:
        row, col, elevation = _plus_stamp(row, col, elevation)
    grid[ELEVATION, row, col] = norms["elevation"].forward(elevation)
    grid[RADIOMETRIC_A, row, col] = code[0] / 127.5 - 1.0
    grid[RADIOMETRIC_B, row, col] = code[1] / 127.5 - 1.0
    grid[MASK, row, col] = 1.0
    owner[row, col] = owner_id
    if not count_cells:
        return 0
    shape = GRID
    return len(np.unique(row * shape.azimuth_cols + col))


def _paint_jobs_batched(
    grid: np.ndarray,
    owner: np.ndarray,
    jobs: list[tuple[float, str, int, np.ndarray, bool]],
    codes: dict[str, tuple[int, int]],
    norms: dict[str, Normalization],
    *,
    track_painted: bool = False,
    shape: Grid = GRID,
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Paint all map jobs in one vectorized pass, preserving returnability order."""
    azimuth_cols = shape.azimuth_cols
    rows_parts: list[np.ndarray] = []
    cols_parts: list[np.ndarray] = []
    rank_parts: list[np.ndarray] = []
    owner_parts: list[np.ndarray] = []
    elev_parts: list[np.ndarray] = []
    code_a_parts: list[np.ndarray] = []
    code_b_parts: list[np.ndarray] = []
    job_parts: list[np.ndarray] = []

    for job_index, (rank, key, owner_id, samples, stamp) in enumerate(jobs):
        sampled = _sample_cells(samples, shape)
        if sampled is None:
            continue
        row, col, elevation = sampled
        if stamp:
            row, col, elevation = _plus_stamp(row, col, elevation, shape)
        count = len(row)
        rows_parts.append(row)
        cols_parts.append(col)
        rank_parts.append(np.full(count, rank, dtype=np.float64))
        owner_parts.append(np.full(count, owner_id, dtype=np.int32))
        elev_parts.append(elevation)
        code = codes[key]
        code_a_parts.append(np.full(count, code[0] / 127.5 - 1.0, dtype=np.float32))
        code_b_parts.append(np.full(count, code[1] / 127.5 - 1.0, dtype=np.float32))
        job_parts.append(np.full(count, job_index, dtype=np.int32))

    painted: dict[str, int] = {}
    if not rows_parts:
        empty = np.empty(0, dtype=np.int64)
        return painted, empty, empty

    rows = np.concatenate(rows_parts)
    cols = np.concatenate(cols_parts)
    ranks = np.concatenate(rank_parts)
    owners = np.concatenate(owner_parts)
    elevations = np.concatenate(elev_parts)
    code_a = np.concatenate(code_a_parts)
    code_b = np.concatenate(code_b_parts)
    job_index = np.concatenate(job_parts)
    packed = rows * azimuth_cols + cols
    # Last sample wins within a job, matching sequential ``_paint`` overwrites.
    sample_index = np.arange(len(rows), dtype=np.int64)
    order = np.lexsort((-sample_index, -job_index, -ranks, packed))
    _, winners = np.unique(packed[order], return_index=True)
    selected = order[winners]

    rows = rows[selected]
    cols = cols[selected]
    grid[ELEVATION, rows, cols] = norms["elevation"].forward(elevations[selected])
    grid[RADIOMETRIC_A, rows, cols] = code_a[selected]
    grid[RADIOMETRIC_B, rows, cols] = code_b[selected]
    grid[MASK, rows, cols] = 1.0
    owner[rows, cols] = owners[selected]

    if track_painted:
        # Bound to its own name: reusing `job_index` as the loop variable
        # rebinds the array to a scalar on the first iteration.
        winning_jobs = job_index[selected]
        for index in np.unique(winning_jobs):
            key = jobs[int(index)][1]
            painted[key] = painted.get(key, 0) + int(np.sum(winning_jobs == index))

    return painted, rows, cols


def prepare_static_samples(
    geometry: dict[str, list[np.ndarray]],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
) -> list[tuple[float, str, str, np.ndarray]]:
    """Prepare the static map once, in world frame, sorted by returnability.

    Densification commutes with the world -> sensor transform because that
    transform is rigid, so sample spacing is identical either way. Doing it once
    is what makes rasterizing every cycle affordable.

    Surfaces are the exception. Filling them densely means filling grid cells,
    and which cells a polygon covers depends on where the sensor is, so only
    their ring is carried here and the fill happens per cycle. Each surface also
    emits its densified boundary, which can be precomputed.

    Jobs are tagged `points` (already sample positions), `cross` (one sample
    position, stamped into a plus once its cell is known), or `surface` (a ring
    to be filled against the grid).
    """
    jobs: list[tuple[float, str, str, np.ndarray]] = []
    for raw, shapes in geometry.items():
        key = class_key(raw)
        if key not in codes:
            continue
        rank = returnability.get(key, 0.0)
        product = raw.split(":")[0]
        for verts in shapes:
            world = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
            if product in VERTICAL_PRODUCTS:
                jobs.append((rank, key, "cross", world.mean(axis=0, keepdims=True)))
            elif product in SURFACE_PRODUCTS:
                jobs.append((rank, key, "points", surface_boundary(world)))
                jobs.append((rank, key, "surface", world))
            elif product in DASH_PATTERN_M:
                stripe, gap = DASH_PATTERN_M[product]
                jobs.append((rank, key, "points", dashed_polyline_samples(world, stripe, gap)))
            else:
                jobs.append((rank, key, "points", polyline_samples(world)))
    return sorted(jobs, key=lambda job: job[0])


def rasterize_map(
    static_jobs: list[tuple[float, str, str, np.ndarray]],
    boxes: list[labels.ObjectBox],
    sensor_from_world: np.ndarray,
    velocity: np.ndarray,
    doppler_ambiguity: float,
    norms: dict[str, Normalization],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
    object_velocity: dict[str, np.ndarray],
    *,
    track_painted: bool = False,
    shape: Grid = GRID,
) -> tuple[np.ndarray, dict[str, int], np.ndarray, np.ndarray]:
    """The world scenario map on the same grid, same channels, same bounds.

    Features are painted in ascending returnability so that where two share a
    cell the stronger reflector wins, which is what the radar would see. Each
    cell then has exactly one owner, and the phase channels are derived from
    that owner: the static field where static geometry or a parked object owns
    the cell, the object's own Doppler where a mover does. Deriving rather than
    overriding is what keeps the class code and the Doppler in a cell describing
    the same thing.
    """
    grid = empty_grid(shape)
    owner = np.full((shape.range_bins, shape.azimuth_cols), STATIC_OWNER, dtype=np.int32)

    world_to_sensor_rotation = sensor_from_world[:3, :3]
    world_to_sensor_translation = sensor_from_world[:3, 3]
    jobs: list[tuple[float, str, int, np.ndarray, bool]] = []
    for rank, key, kind, data in static_jobs:
        local = data @ world_to_sensor_rotation.T + world_to_sensor_translation
        samples = surface_fill(local, shape) if kind == "surface" else local
        jobs.append((rank, key, STATIC_OWNER, samples, kind == "cross"))
    # One velocity per moving object is enough: median in-box Doppler spread is
    # 0.10 m/s. Objects flagged static keep the static owner, which is correct:
    # a parked car reports the same range rate as the road under it.
    movers: list[np.ndarray] = []
    for box in boxes:
        key = f"object:{box.object_type}"
        if key not in codes:
            continue
        world_velocity = object_velocity.get(box.object_id)
        if box.is_moving and world_velocity is not None:
            movers.append(world_velocity)
            owner_id = len(movers)
        else:
            owner_id = STATIC_OWNER
        jobs.append(
            (returnability.get(key, 0.0), key, owner_id, footprint_samples(box, sensor_from_world, shape), False)
        )

    jobs.sort(key=lambda job: job[0])
    painted, occupied_row, occupied_col = _paint_jobs_batched(
        grid,
        owner,
        jobs,
        codes,
        norms,
        track_painted=track_painted,
        shape=shape,
    )

    # Phase is derived only on occupied cells; vacant grid slots stay at zero.
    _fill_map_phase_channels(
        grid,
        owner,
        velocity=velocity,
        doppler_ambiguity=doppler_ambiguity,
        movers=movers,
        sensor_from_world=sensor_from_world,
        norms=norms,
        occupied_row=occupied_row,
        occupied_col=occupied_col,
        shape=shape,
    )

    return grid, painted, occupied_row, occupied_col


def channel_panels(grid: np.ndarray, title: str, out: Path, dilate: int = 3) -> None:
    """Render all six channels. Sparse channels are dilated for visibility only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    occupied = grid[MASK] > 0.0
    vacant = ~occupied
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.0), constrained_layout=True)
    for idx, ax in enumerate(axes.ravel()):
        frame = grid[idx].astype(np.float64)
        # The phase channels are dense for the map and sparse for radar, so
        # decide per channel rather than per slot: anything carrying values
        # outside the occupied set is shown whole, the rest is masked. The mask
        # itself is excluded because its vacant cells hold -1, which would
        # class it as dense and hide the very cells it exists to show.
        dense = idx != MASK and bool(vacant.any()) and np.count_nonzero(frame[vacant]) > 0.5 * vacant.sum()
        if dense:
            shown = frame
        else:
            shown = np.where(occupied, frame, np.nan)
            if dilate > 1:
                grown = grey_dilation(np.nan_to_num(shown, nan=-1.0), size=(dilate, dilate * 2))
                reach = grey_dilation(occupied.astype(np.uint8), size=(dilate, dilate * 2)) > 0
                shown = np.where(reach, grown, np.nan)
        image = ax.imshow(
            shown, origin="lower", aspect="auto", cmap="turbo", vmin=-1.0, vmax=1.0, interpolation="nearest"
        )
        ax.set_title(f"{CHANNEL_NAMES[idx]}   {'dense' if dense else 'sparse'}", fontsize=9)
        ax.set_xlabel("azimuth column")
        ax.set_ylabel("range bin")
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.suptitle(title, fontsize=12)
    fig.savefig(out, dpi=105)
    plt.close(fig)


def bev_panels(radar: np.ndarray, condition: np.ndarray, title: str, out: Path) -> None:
    """Project both grids back to Cartesian, to check the geometry is right.

    Reading the polar grid alone cannot reveal a range or azimuth indexing
    error; a familiar top-down view can.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 7.6), constrained_layout=True)
    for ax, (grid, channel, name, cmap) in zip(
        axes,
        (
            (radar, RADIOMETRIC_B, "radar: rcs", "turbo"),
            (condition, RADIOMETRIC_A, "map: class channel 1", "viridis"),
            (condition, SIN_PHASE, "map: sin_phase at labelled cells", "coolwarm"),
        ),
    ):
        forward, left, value = bev_scatter(grid, channel)
        handle = ax.scatter(left, forward, c=value, s=3.0, cmap=cmap, vmin=-1.0, vmax=1.0, linewidths=0)
        ax.set_title(f"{name}   {len(value)} cells", fontsize=10)
        ax.set_xlabel("y, left (m)")
        ax.set_ylabel("x, forward (m)")
        ax.set_aspect("equal")
        ax.invert_xaxis()
        ax.grid(alpha=0.25)
        fig.colorbar(handle, ax=ax, shrink=0.8)
    fig.suptitle(title, fontsize=12)
    fig.savefig(out, dpi=105)
    plt.close(fig)


def channel_view(grid: np.ndarray, channel: int, dilate: int = 3) -> np.ndarray:
    """One channel ready to `imshow`, with unshown cells left as NaN.

    The phase channels are dense for the map and sparse for radar, so the
    decision is made per channel rather than per slot, as in `channel_panels`.
    NaN rather than a fill value is what lets two of these stack as layers.
    """
    occupied = grid[MASK] > 0.0
    vacant = ~occupied
    frame = grid[channel].astype(np.float64)
    dense = channel != MASK and bool(vacant.any()) and np.count_nonzero(frame[vacant]) > 0.5 * vacant.sum()
    return frame if dense else sparse_view(grid, channel, dilate)


def overlay_channel(ax, radar: np.ndarray, condition: np.ndarray, channel: int, dilate: int = 3) -> None:
    """Draw one channel of the map, then the same channel of radar over it.

    Both layers share the [-1,1] normalized span, so the only difference is the
    colour map: the map stays grey, as it is in the BEV panels, and radar keeps
    the `turbo` ramp it has elsewhere.
    """
    ax.set_facecolor("#121212")
    for grid, cmap in ((condition, "bone"), (radar, "turbo")):
        ax.imshow(
            channel_view(grid, channel, dilate),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=-1.0,
            vmax=1.0,
            interpolation="nearest",
        )


def overlay_panels(radar: np.ndarray, condition: np.ndarray, title: str, out: Path) -> None:
    """All six channels of one look, radar drawn over the map on each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.0), constrained_layout=True)
    for channel, ax in enumerate(axes.ravel()):
        overlay_channel(ax, radar, condition, channel)
        ax.set_title(CHANNEL_NAMES[channel], fontsize=9)
        ax.set_xlabel("azimuth column")
        ax.set_ylabel("range bin")
    for column, (cmap, label) in enumerate(
        (
            ("bone", "world scenario map (normalized)"),
            ("turbo", "radar (normalized)"),
        )
    ):
        mappable = ScalarMappable(norm=Normalize(-1.0, 1.0), cmap=cmap)
        fig.colorbar(mappable, ax=axes[:, column * 2].tolist(), shrink=0.6, location="bottom", pad=0.02, label=label)
    fig.suptitle(title, fontsize=12)
    fig.savefig(out, dpi=105)
    plt.close(fig)


def sparse_view(grid: np.ndarray, channel: int, dilate: int = 3) -> np.ndarray:
    """One channel at occupied cells only, dilated so lone cells stay visible.

    Dilation is presentation only: at 512 x 1024 rendered into a ~500 px panel
    an isolated detection would otherwise fall between output pixels.
    """
    occupied = grid[MASK] > 0.0
    frame = np.where(occupied, grid[channel].astype(np.float64), -1.0)
    grown = grey_dilation(frame, size=(dilate, dilate * 2))
    reach = grey_dilation(occupied.astype(np.uint8), size=(dilate, dilate * 2)) > 0
    return np.where(reach, grown, np.nan)


def bev_scatter(grid: np.ndarray, channel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Occupied cells of a grid as sensor-frame (x forward, y left, value).

    Callers plot y horizontally and x vertically, with the horizontal axis
    reversed. That combination is what makes a bird's eye view: forward points
    up and the vehicle's left stays on the left. The reversal is required
    because the frame is y-left, so drawing y rightward would mirror the scene
    and turn a left bend into a right one.
    """
    ranges, azimuths = cell_centres()
    row, col = np.nonzero(grid[MASK] > 0.0)
    radius, angle = ranges[row], azimuths[col]
    return radius * np.cos(angle), radius * np.sin(angle), grid[channel, row, col]


def median_frame_by_cycle(
    clip: Ars620Clip,
    frame_axis: np.ndarray,
    scan_frame_axis: np.ndarray | None = None,
) -> dict[int, float]:
    """Video frame per ``scan_index``, including zero-return scans."""
    if scan_frame_axis is not None:
        if scan_frame_axis.shape != clip.scans.scan_index.shape:
            raise ValueError(
                f"scan frame axis shape {scan_frame_axis.shape} does not match scans {clip.scans.scan_index.shape}"
            )
        return {int(cycle): float(frame) for cycle, frame in zip(clip.scans.scan_index, scan_frame_axis, strict=True)}

    # Compatibility path for callers that only built a detection-level frame
    # axis. Empty cycles are interpolated by timestamp so they are not dropped.
    order = np.argsort(clip.scan_index, kind="stable")
    sorted_cycles = clip.scan_index[order]
    sorted_frames = frame_axis[order]
    unique_cycles, starts = np.unique(sorted_cycles, return_index=True)
    ends = np.append(starts[1:], len(sorted_cycles))
    frame_of = {
        int(cycle): float(np.median(sorted_frames[start:end])) for cycle, start, end in zip(unique_cycles, starts, ends)
    }
    if frame_axis.size:
        timestamp_order = np.argsort(clip.timestamp_us, kind="stable")
        missing = ~np.isin(clip.scans.scan_index, unique_cycles)
        inferred = np.interp(
            clip.scans.timestamp_us[missing],
            clip.timestamp_us[timestamp_order],
            frame_axis[timestamp_order],
        )
        frame_of.update(
            {int(cycle): float(frame) for cycle, frame in zip(clip.scans.scan_index[missing], inferred, strict=True)}
        )
    return frame_of


def cycles_in_pose_window(
    clip: Ars620Clip,
    frame_axis: np.ndarray,
    n_poses: int,
    scan_frame_axis: np.ndarray | None = None,
) -> list[int]:
    """Scan indices whose median timestamp falls inside the interpolatable pose range."""
    frame_of = median_frame_by_cycle(clip, frame_axis, scan_frame_axis)
    return sorted(cycle for cycle, frame in frame_of.items() if 1.0 <= frame <= n_poses - 2.0)


def pack_occupied(
    grid: np.ndarray,
    row: np.ndarray | None = None,
    col: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Occupied cells of a 6-channel grid as (row, col, values).

    The raster is ~2% occupied, so storing only those cells is what makes an
    offline dump of a whole clip cheap to write and to keep. Pass ``row`` and
    ``col`` when the caller already knows the occupied set to skip a full-grid
    ``nonzero`` scan.
    """
    if row is None or col is None:
        row, col = np.nonzero(grid[MASK] > 0.0)
    values = grid[:, row, col].T
    return row.astype(np.int16), col.astype(np.int16), values.astype(np.float16)


@dataclass(frozen=True, slots=True)
class CyclePoseContext:
    """Pose and label context for one radar cycle."""

    frame_index: int
    velocity: np.ndarray
    sensor_from_world: np.ndarray
    object_velocity: dict[str, np.ndarray]


def build_cycle_pose_context(
    boxes: list[list[labels.ObjectBox]],
    poses: np.ndarray,
    frame: float,
    sensor_to_rig: np.ndarray,
    framerate: float,
) -> CyclePoseContext:
    """Interpolate the rig pose once per cycle."""
    frame_index = int(np.clip(round(frame), 0, min(len(poses), len(boxes)) - 1))
    delta = 0.5
    transforms = interpolate_poses_at(poses, np.array([frame - delta, frame, frame + delta], dtype=np.float64))
    return CyclePoseContext(
        frame_index=frame_index,
        velocity=sensor_velocity_from_transforms(transforms, sensor_to_rig, framerate, delta=delta),
        sensor_from_world=np.linalg.inv(sensor_to_rig) @ np.linalg.inv(transforms[1]),
        object_velocity=object_velocities(boxes, frame_index, framerate),
    )


def _scan_row(clip: Ars620Clip, cycle: int) -> int:
    rows = np.flatnonzero(clip.scans.scan_index == cycle)
    if rows.size != 1:
        raise ValueError(f"expected exactly one scan metadata row for cycle {cycle}, found {rows.size}")
    return int(rows[0])


def _cycle_ambiguity(clip: Ars620Clip, cycle: int) -> float:
    return float(clip.scans.doppler_ambiguity[_scan_row(clip, cycle)])


def _cycle_timestamp_us(clip: Ars620Clip, cycle: int) -> int:
    return int(clip.scans.timestamp_us[_scan_row(clip, cycle)])


def _cycle_clock_metadata(clip: Ars620Clip, cycle: int) -> dict[str, int | None]:
    """Both raw clocks of one cycle, so a manifest records what ``timestamp_us`` was chosen from."""
    row = _scan_row(clip, cycle)
    host = clip.scans.host_timestamp_us
    sensor = clip.scans.sensor_timestamp_us
    return {
        "host_timestamp_us": None if host is None else int(host[row]),
        "sensor_timestamp_us": None if sensor is None else int(sensor[row]),
    }


def rasterize_cycle(
    clip: Ars620Clip,
    cycle: int,
    frame: float,
    static_jobs: list[tuple[float, str, str, np.ndarray]],
    boxes: list[list[labels.ObjectBox]],
    poses: np.ndarray,
    sensor_to_rig: np.ndarray,
    norms: dict[str, Normalization],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
    framerate: float,
    *,
    pose: CyclePoseContext | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Radar and map grids for one cycle, plus ambiguity and ego speed."""
    ambiguity = _cycle_ambiguity(clip, cycle)
    radar, radar_row, radar_col = rasterize_radar(clip, cycle, norms)  # [6,H,W]
    if pose is None:
        pose = build_cycle_pose_context(boxes, poses, frame, sensor_to_rig, framerate)
    condition, _, map_row, map_col = rasterize_map(
        static_jobs,
        boxes[pose.frame_index],
        pose.sensor_from_world,
        pose.velocity,
        ambiguity,
        norms,
        codes,
        returnability,
        pose.object_velocity,
    )  # [6,H,W]
    return radar, radar_row, radar_col, condition, map_row, map_col, ambiguity, float(np.linalg.norm(pose.velocity))


def _process_cycle(
    cycle: int,
    frame: float,
    clip: Ars620Clip,
    static_jobs: list[tuple[float, str, str, np.ndarray]],
    boxes: list[list[labels.ObjectBox]],
    poses: np.ndarray,
    sensor_to_rig: np.ndarray,
    norms: dict[str, Normalization],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
    framerate: float,
    pose: CyclePoseContext,
) -> tuple[str, str, bytes, dict]:
    """Rasterize one cycle into a tar member."""
    radar, radar_row, radar_col, condition, map_row, map_col, ambiguity, speed = rasterize_cycle(
        clip,
        int(cycle),
        frame,
        static_jobs,
        boxes,
        poses,
        sensor_to_rig,
        norms,
        codes,
        returnability,
        framerate,
        pose=pose,
    )
    radar_row, radar_col, radar_values = pack_occupied(radar, radar_row, radar_col)
    map_row, map_col, map_values = pack_occupied(condition, map_row, map_col)
    shape = GRID
    filename = f"scan_{int(cycle):06d}.npz"
    npz_payload = _save_npz_bytes(
        range_bins=np.int16(shape.range_bins),
        azimuth_cols=np.int16(shape.azimuth_cols),
        radar_row=radar_row,
        radar_col=radar_col,
        radar_values=radar_values,
        map_row=map_row,
        map_col=map_col,
        map_values=map_values,
    )
    return (
        SENSOR_KEY,
        filename,
        npz_payload,
        {
            "scan_index": int(cycle),
            "camera_frame_id": int(round(frame)),
            "file": filename,
            # The time this scan is placed at (manifest ``time_source``); every
            # pose, velocity, map and box lookup for the scan used this time.
            "timestamp_us": _cycle_timestamp_us(clip, cycle),
            **_cycle_clock_metadata(clip, cycle),
            "video_frame": frame,
            "doppler_ambiguity": ambiguity,
            "ego_speed_mps": speed,
            "radar_cells": int(radar_row.shape[0]),
            "map_cells": int(map_row.shape[0]),
        },
    )


def _process_cycle_scans(
    cycle: int,
    frame: float,
    clip: Ars620Clip,
    static_jobs: list[tuple[float, str, str, np.ndarray]],
    boxes: list[list[labels.ObjectBox]],
    poses: np.ndarray,
    sensor_to_rig: np.ndarray,
    norms: dict[str, Normalization],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
    framerate: float,
) -> list[tuple[str, str, bytes, dict]]:
    """Rasterize one cycle; returns its tar entry and scan metadata.

    A cycle whose scan row carries zero detections is still written, as an empty
    radar grid: the map channels still fill, and skipping it would leave holes in
    the scan sequence that the tokenizer's frame stacking cannot bridge.
    """
    pose = build_cycle_pose_context(boxes, poses, frame, sensor_to_rig, framerate)
    return [
        _process_cycle(
            cycle,
            frame,
            clip,
            static_jobs,
            boxes,
            poses,
            sensor_to_rig,
            norms,
            codes,
            returnability,
            framerate,
            pose,
        )
    ]


def scans_in_camera_window(manifest: dict, sensor: str, start_frame: int, end_frame: int) -> list[dict]:
    """Scans of one radar sensor whose snapped camera frame lies in `[start, end)`.

    After time-sync, each scan is labeled with `camera_frame_id = round(video_frame)`,
    the same join lidar rangemaps use.
    """
    if manifest.get("sensor") == sensor:
        scans = manifest.get("scans", [])
    else:
        scans = manifest.get("sensors", {}).get(sensor, {}).get("scans", [])
    return [scan for scan in scans if start_frame <= int(scan["camera_frame_id"]) < end_frame]


def empty_object_boxes(num_frames: int) -> list[list[labels.ObjectBox]]:
    """Placeholder per-frame object lists when ``objects.tar`` is unavailable."""
    return [[] for _ in range(num_frames)]


def process_clip(
    *,
    radar_tar: Path | bytes,
    vehicle_pose_tar: Path | bytes,
    rig_json: dict,
    clip_key: str,
    num_frames: int,
    framerate: float,
    constants_dir: Path,
    label_src: Path | None = None,
    timestamp_tar: Path | bytes | None = None,
    alignment: radar_alignment.AlignmentMode = "auto",
    stride: int = 1,
    verbose: bool = False,
    workers: int = DEFAULT_WORKERS,
    time_source: TimeSource = DEFAULT_TIME_SOURCE,
) -> bytes:
    """Rasterize one clip and return the inner tar bytes for webdataset repackaging.

    ``time_source`` places every scan in time (see `ars620.TimeSource`): the
    fractional video frame, ``camera_frame_id``, the ego pose and velocity used
    for ego-motion compensation and the map Doppler, the map raster pose and the
    object boxes all follow from it. ``"host"`` reproduces pre-fix data.
    """
    validate_ars620_rig(rig_json, clip_key=clip_key)
    norms, codes = load_constants(constants_dir)
    returnability = load_returnability(constants_dir)

    if isinstance(radar_tar, bytes):
        clip = load_ars620_from_bytes(
            radar_tar, framerate=framerate, num_frames=num_frames, clip_key=clip_key, time_source=time_source
        )
    else:
        clip = load_ars620(
            radar_tar, framerate=framerate, num_frames=num_frames, clip_key=clip_key, time_source=time_source
        )

    if isinstance(vehicle_pose_tar, bytes):
        poses = labels.load_vehicle_poses_from_bytes(vehicle_pose_tar)
    else:
        poses = labels.load_vehicle_poses(vehicle_pose_tar)

    sensor_to_rig = labels.load_sensor_to_rig_from_rig_json(rig_json)

    object_tar = _resolve_object_boxes_tar(label_src) if label_src is not None else None
    if object_tar is not None:
        boxes = labels.load_object_boxes(object_tar)
        geometry = labels.load_class_geometry(label_src)
    else:
        boxes = empty_object_boxes(len(poses))
        geometry = {}

    camera_start_us: np.ndarray | None = None
    camera_end_us: np.ndarray | None = None
    if timestamp_tar is not None:
        # The loader rejects a non-contiguous frame id set, which would otherwise
        # shift every later frame's bounds by one position.
        if isinstance(timestamp_tar, bytes):
            _, camera_start_us, camera_end_us = load_front_camera_timestamps_from_bytes(timestamp_tar)
        else:
            _, camera_start_us, camera_end_us = load_front_camera_timestamps(timestamp_tar)
        camera_start_us = np.asarray(camera_start_us, dtype=np.float64)
        camera_end_us = np.asarray(camera_end_us, dtype=np.float64)

    frames, alignment_label = radar_alignment.build_fractional_frame(
        clip,
        clip_key,
        framerate=framerate,
        num_frames=num_frames,
        camera_start_us=camera_start_us,
        camera_end_us=camera_end_us,
        mode=alignment,
    )
    scan_frames, scan_alignment_label = radar_alignment.build_fractional_scan_frame(
        clip,
        clip_key,
        framerate=framerate,
        num_frames=num_frames,
        camera_start_us=camera_start_us,
        camera_end_us=camera_end_us,
        mode=alignment,
    )
    if scan_alignment_label != alignment_label:
        raise RuntimeError("detection and scan timestamps used different alignment modes")
    static_jobs = prepare_static_samples(geometry, codes, returnability)

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        dump_clip(
            clip,
            frames,
            static_jobs,
            boxes,
            poses,
            sensor_to_rig,
            norms,
            codes,
            returnability,
            output_tar=tar,
            clip_key=clip_key,
            framerate=framerate,
            num_frames=num_frames,
            stride=stride,
            alignment=alignment_label,
            scan_frame_axis=scan_frames,
            verbose=verbose,
            workers=workers,
        )
    return buffer.getvalue()


def _add_tar_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    tarinfo = tarfile.TarInfo(name=arcname)
    tarinfo.size = len(payload)
    tar.addfile(tarinfo, io.BytesIO(payload))


def dump_clip(
    clip: Ars620Clip,
    frame_axis: np.ndarray,
    static_jobs: list[tuple[float, str, str, np.ndarray]],
    boxes: list[list[labels.ObjectBox]],
    poses: np.ndarray,
    sensor_to_rig: np.ndarray,
    norms: dict[str, Normalization],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
    out: Path | None = None,
    *,
    output_tar: tarfile.TarFile | None = None,
    clip_key: str,
    framerate: float,
    num_frames: int,
    stride: int,
    alignment: str = radar_alignment.SYMMETRIC_ALIGNMENT,
    scan_frame_axis: np.ndarray | None = None,
    verbose: bool = False,
    workers: int = DEFAULT_WORKERS,
) -> None:
    """Rasterize every usable ARS 620 scan into one native-grid npz member.

    Training should load these files rather than calling `rasterize_map` online:
    map fill is expensive and deterministic for a fixed pose and label set.

    Write to a directory (`out`), an in-memory tar (`output_tar`), or both.
    """
    if out is None and output_tar is None:
        raise ValueError("dump_clip requires out and/or output_tar")

    all_usable = cycles_in_pose_window(clip, frame_axis, len(poses), scan_frame_axis)
    usable = all_usable[::stride]
    dropped = len(clip.scans.scan_index) - len(all_usable)
    if dropped and verbose:
        print(f"  dropped {dropped} parquet scan_index values outside the pose range")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    frame_of = median_frame_by_cycle(clip, frame_axis, scan_frame_axis)
    cycle_frames = [frame_of[int(cycle)] for cycle in usable]

    def run_cycle(cycle_and_frame: tuple[int, float]) -> list[tuple[str, str, bytes, dict]]:
        cycle, frame = cycle_and_frame
        return _process_cycle_scans(
            cycle,
            frame,
            clip,
            static_jobs,
            boxes,
            poses,
            sensor_to_rig,
            norms,
            codes,
            returnability,
            framerate,
        )

    cycle_outputs: list[list[tuple[str, str, bytes, dict]]]
    if workers <= 1 or len(usable) <= 1:
        cycle_outputs = [run_cycle(item) for item in zip(usable, cycle_frames)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            cycle_outputs = list(pool.map(run_cycle, zip(usable, cycle_frames)))

    total_npz_bytes = 0
    scans: list[dict] = []
    for cycle_index, outputs in enumerate(cycle_outputs):
        for _sensor_name, arcname, npz_payload, scan_meta in outputs:
            total_npz_bytes += len(npz_payload)
            if out is not None:
                _write_npz_from_payload(out / Path(arcname).name, npz_payload)
            if output_tar is not None:
                _add_tar_bytes(output_tar, arcname, npz_payload)
            scans.append(scan_meta)
            if verbose and (cycle_index % 20 == 0 or cycle_index == len(usable) - 1):
                print(f"    {SENSOR_KEY} scan_index {scan_meta['scan_index']} ({cycle_index + 1}/{len(usable)})")
    scans.sort(key=lambda scan: scan["scan_index"])
    manifest = {
        "format_version": 2,
        "clip_key": clip_key,
        "sensor": SENSOR_KEY,
        "alignment": alignment,
        # "sensor": scans placed at the ARS 620 PTP measurement time; "host":
        # Ethernet arrival time (pre-fix data). Absent in pre-fix manifests.
        "time_source": clip.scans.time_source,
        "num_frames": num_frames,
        "framerate": framerate,
        "grid_align": GRID_ALIGN,
        "range_max_m": RANGE_MAX_M,
        "azimuth_max_deg": AZIMUTH_MAX_DEG,
        "range_bins": GRID.range_bins,
        "azimuth_cols": GRID.azimuth_cols,
        "range_span_m": GRID.range_span_m,
        "azimuth_span_deg": GRID.azimuth_span_deg,
        "n_scans": len(scans),
        "scans": scans,
        "channels": list(CHANNEL_NAMES),
        # Name the module: vacant cells are 0 in every channel, and a reader who
        # reconstructs the grid some other way gets a different tensor than the
        # trainer does.
        "dtype": (
            "float16 occupied cells; unpack with "
            "radar_tokenizer.grid.unpack_occupied(row, col, values, range_bins=, azimuth_cols=)"
        ),
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode()
    if out is not None:
        (out / "manifest.json").write_bytes(manifest_bytes)
    if output_tar is not None:
        _add_tar_bytes(output_tar, "manifest.json", manifest_bytes)
    if verbose:
        destination = str(out) if out is not None else "tar"
        print(
            f"  wrote {SENSOR_KEY} {len(scans)} to {destination} ({total_npz_bytes / 1e6:.1f} MB npz) + manifest.json"
        )


def animate_cycles(
    clip: Ars620Clip,
    frame_axis: np.ndarray,
    static_jobs: list[tuple[float, str, str, np.ndarray]],
    boxes: list[list[labels.ObjectBox]],
    poses: np.ndarray,
    sensor_to_rig: np.ndarray,
    norms: dict[str, Normalization],
    codes: dict[str, tuple[int, int]],
    returnability: dict[str, float],
    out: Path,
    *,
    framerate: float,
    fps: float,
    stride: int,
    dpi: int,
    scan_frame_axis: np.ndarray | None = None,
) -> None:
    """Rasterize every scan cycle into `grid_cycles_front_radar_ars620.gif`.

    Every frame holds all six channels of the cycle, with radar drawn over the
    map so a disagreement between the two is visible per channel.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    # Radar cycles run slightly past both ends of the annotated video window.
    # There `interpolate_poses` clamps, the ego-motion finite difference
    # collapses to zero, and the conditioning phase field would be a fiction,
    # so those cycles are dropped rather than rendered as stationary.
    frame_of = median_frame_by_cycle(clip, frame_axis, scan_frame_axis)
    all_usable = cycles_in_pose_window(clip, frame_axis, len(poses), scan_frame_axis)
    if len(all_usable) < len(clip.scans.scan_index):
        print(f"    dropped {len(clip.scans.scan_index) - len(all_usable)} cycles outside the pose range")
    cycles = np.array(all_usable)[::stride]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.6), dpi=dpi, constrained_layout=True)
    # One colorbar per layer, anchored to opposite columns so the two sit
    # side by side along the bottom instead of eating the panel space.
    for column, (cmap, label) in enumerate(
        (
            ("bone", "world scenario map (normalized)"),
            ("turbo", "radar (normalized)"),
        )
    ):
        mappable = ScalarMappable(norm=Normalize(-1.0, 1.0), cmap=cmap)
        fig.colorbar(mappable, ax=axes[:, column * 2].tolist(), shrink=0.7, location="bottom", pad=0.02, label=label)
    rendered: list[np.ndarray] = []

    for position, cycle in enumerate(cycles):
        sel = clip.scan_index == cycle
        frame = frame_of[int(cycle)]
        ambiguity = _cycle_ambiguity(clip, int(cycle))

        radar, _, _ = rasterize_radar(clip, int(cycle), norms)
        velocity = sensor_velocity(poses, frame, sensor_to_rig, framerate)
        sensor_from_world = sensor_from_world_at_frac(sensor_to_rig, poses, frame)
        frame_index = int(np.clip(round(frame), 0, min(len(poses), len(boxes)) - 1))
        condition, _, _, _ = rasterize_map(
            static_jobs,
            boxes[frame_index],
            sensor_from_world,
            velocity,
            ambiguity,
            norms,
            codes,
            returnability,
            object_velocities(boxes, frame_index, framerate),
        )

        for channel in range(6):
            ax = axes[channel // 3, channel % 3]
            overlay_channel(ax, radar, condition, channel)
            ax.set_title(CHANNEL_NAMES[channel], fontsize=9)
            ax.set_xlabel("azimuth column", fontsize=8)
            ax.set_ylabel("range bin", fontsize=8)
            ax.tick_params(labelsize=7)

        speed = float(np.linalg.norm(velocity))
        seconds = (_cycle_timestamp_us(clip, int(cycle)) - int(clip.scans.timestamp_us.min())) / 1e6
        fig.suptitle(
            f"scan {int(cycle)}   t = {seconds:5.2f} s   video frame {frame:6.2f}   "
            f"radar {int((radar[MASK] > 0).sum())} / map {int((condition[MASK] > 0).sum())} cells   "
            f"ego speed {speed:5.2f} m/s   half-ambiguity {ambiguity / 2:4.1f} m/s",
            fontsize=11,
        )

        fig.canvas.draw()
        rendered.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        for ax in axes.ravel():
            ax.clear()
        if position % 20 == 0 or position == len(cycles) - 1:
            print(f"    scan {int(cycle)} ({position + 1}/{len(cycles)})")

    plt.close(fig)
    gif = out / f"grid_cycles_{SENSOR_KEY}.gif"
    imageio.mimsave(gif, rendered, duration=1.0 / fps, loop=0)
    height, width = rendered[0].shape[:2]
    print(f"  wrote {gif} : {len(rendered)} frames, {width}x{height}, {gif.stat().st_size / 1e6:.1f} MB")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radar-tar", type=Path, required=True)
    parser.add_argument(
        "--clip-key",
        default=None,
        help="defaults to fixture.json beside --radar-tar",
    )
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("radar_bev_out"))
    parser.add_argument("--constants-dir", type=Path, default=DEFAULT_CONSTANTS_DIR)
    parser.add_argument(
        "--num-frames",
        type=int,
        default=None,
        help="defaults to the vehicle_pose frame count",
    )
    parser.add_argument("--framerate", type=float, default=30.0)
    parser.add_argument(
        "--time-source",
        choices=TIME_SOURCES,
        default=DEFAULT_TIME_SOURCE,
        help="per-scan clock: sensor (PTP measurement time) or host (Ethernet arrival, pre-fix data)",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help=f"rasterize every cycle and write grid_cycles_{SENSOR_KEY}.gif",
    )
    parser.add_argument(
        "--dump",
        action="store_true",
        help="rasterize every usable cycle and write sparse grids (offline cache)",
    )
    parser.add_argument(
        "--dump-dir",
        type=Path,
        default=None,
        help="directory for --dump; defaults to <out>/grids/<clip-key>",
    )
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth cycle in the animation")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--dpi", type=int, default=64)
    args = parser.parse_args(argv)
    # Every destination holds one clock (as process_shard / process_curated), checked before any write.
    for destination in (args.out, args.dump_dir if args.dump else None):
        if destination is not None:
            check_output_prefix_matches_time_source(str(destination), args.time_source)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.clip_key is None:
        fixture = args.radar_tar.parent / "fixture.json"
        if not fixture.exists():
            parser.error(f"--clip-key not given and no fixture.json beside {args.radar_tar}")
        args.clip_key = json.loads(fixture.read_text())["clip_key"]

    norms, codes = load_constants(args.constants_dir)
    returnability = load_returnability(args.constants_dir)
    poses = labels.load_vehicle_poses(args.src / "vehicle_pose.tar")
    if args.num_frames is None:
        args.num_frames = len(poses)
    clip = load_ars620(
        args.radar_tar,
        framerate=args.framerate,
        num_frames=args.num_frames,
        clip_key=args.clip_key,
        time_source=args.time_source,
    )
    sensor_to_rig = labels.load_sensor_to_rig(args.src / "rig.json")
    boxes = labels.load_object_boxes(args.src / "objects.tar")
    geometry = labels.load_class_geometry(args.src)
    frames = labels.fractional_frame(clip, args.clip_key, framerate=args.framerate, num_frames=args.num_frames)
    scan_frames = radar_alignment.fractional_frame_symmetric(
        clip.scans.timestamp_us,
        args.clip_key,
        framerate=args.framerate,
        num_frames=args.num_frames,
    )

    print(f"clip {args.clip_key}")
    print(f"  {len(clip)} detections, {len(clip.scans.scan_index)} cycles")
    print(
        f"  {SENSOR_KEY} grid {GRID.range_bins} x {GRID.azimuth_cols} "
        f"({GRID.range_span_m:.1f} m, +/-{GRID.azimuth_span_deg:.2f} deg), align {GRID_ALIGN}"
    )
    print(f"  map products: {sorted(geometry)}")
    resolved = sorted(k for k in geometry if class_key(k) in codes)
    print(f"  resolvable against {CODE_TABLE} ({len(codes)} classes): {len(resolved)} of {len(geometry)}")
    for key in sorted(geometry):
        if class_key(key) not in codes:
            print(f"    UNMAPPED {key}")
    ambiguities = np.unique(clip.scans.doppler_ambiguity)
    print(f"  doppler ambiguity values: {np.round(ambiguities, 3)} (half: {np.round(ambiguities / 2, 2)})")

    static_jobs = prepare_static_samples(geometry, codes, returnability)
    surfaces = sum(1 for job in static_jobs if job[2] == "surface")
    crosses = sum(1 for job in static_jobs if job[2] == "cross")
    points = sum(len(job[3]) for job in static_jobs if job[2] != "surface")
    print(
        f"  static map: {len(static_jobs)} jobs, {points} densified samples, "
        f"{surfaces} surfaces filled per cycle, {crosses} plus stamps"
    )

    # Pick the busiest cycle that still lies inside the pose window. Outside it
    # `interpolate_poses` clamps and the ego-motion finite difference collapses
    # to zero, which would silently zero the conditioning phase field.
    frame_of = median_frame_by_cycle(clip, frames, scan_frames)
    in_window = cycles_in_pose_window(clip, frames, len(poses), scan_frames)
    if not in_window:
        raise SystemExit(f"{args.clip_key}: no radar cycle falls inside the {len(poses)}-frame pose window")
    counts = {int(s): int((clip.scan_index == s).sum()) for s in in_window}
    cycle = max(counts, key=counts.get)
    print(
        f"\nrasterizing cycle {cycle} "
        f"({counts[cycle]} detections, {len(in_window)} of {len(clip.scans.scan_index)} cycles in the pose window)"
    )

    sel = clip.scan_index == cycle
    ambiguity = _cycle_ambiguity(clip, cycle)
    frame = frame_of[cycle]

    radar, radar_row, radar_col = rasterize_radar(clip, cycle, norms)
    occupied = len(radar_row)
    usable = int((sel & (clip.distance < RANGE_MAX_M - RANGE_OVERFLOW_TOL_M)).sum())
    cells = GRID.range_bins * GRID.azimuth_cols
    print(
        f"\n  {GRID.range_bins} x {GRID.azimuth_cols} grid, "
        f"{int(sel.sum())} detections, {usable} after dropping the overflow bin"
    )
    print(f"    occupied cells {occupied} ({occupied / cells * 100:.4f}%), {usable - occupied} lost to collisions")

    errors = roundtrip_errors(clip, sel, radar, norms)
    print("    round trip (median |error|, p99, max):")
    for field, unit in (
        ("range", "m"),
        ("azimuth_deg", "deg"),
        ("snr", "dB"),
        ("rcs", "dBsm"),
        ("radial_velocity", "m/s"),
    ):
        err = errors[field]
        print(f"      {field:<16} {np.median(err):9.5f} {np.percentile(err, 99):9.5f} {err.max():9.5f}  {unit}")

    velocity = sensor_velocity(poses, frame, sensor_to_rig, args.framerate)
    frame_index = int(np.clip(round(frame), 0, min(len(poses), len(boxes)) - 1))
    sensor_from_world = sensor_from_world_at_frac(sensor_to_rig, poses, frame)
    condition, painted, _, _ = rasterize_map(
        static_jobs,
        boxes[frame_index],
        sensor_from_world,
        velocity,
        ambiguity,
        norms,
        codes,
        returnability,
        object_velocities(boxes, frame_index, args.framerate),
        track_painted=True,
    )
    print(f"    ego velocity in sensor frame {np.round(velocity, 3)} m/s (speed {np.linalg.norm(velocity):.2f})")
    print(f"    map occupied cells {int((condition[MASK] > 0).sum())} ({(condition[MASK] > 0).mean() * 100:.4f}%)")
    for key, count in sorted(painted.items(), key=lambda kv: -kv[1]):
        print(f"      {key:<32} {count:>6} cells   code {codes[key]}")

    channel_panels(radar, f"radar, cycle {cycle}", args.out / "grid_radar.png")
    channel_panels(condition, f"world scenario map, cycle {cycle}", args.out / "grid_map.png")
    overlay_panels(
        radar,
        condition,
        f"radar over world scenario map, cycle {cycle}",
        args.out / "grid_overlay.png",
    )
    bev_panels(
        radar,
        condition,
        f"cycle {cycle}, back-projected to BEV",
        args.out / "grid_bev.png",
    )
    np.savez_compressed(args.out / "grid.npz", radar=radar, condition=condition)

    print(f"\nwrote grid_radar.png, grid_map.png, grid_overlay.png, grid_bev.png, grid.npz to {args.out}")

    if args.dump:
        dump_dir = args.dump_dir or args.out / "grids" / args.clip_key
        print(f"\ndumping every {args.stride} of {len(clip.scans.scan_index)} cycles to {dump_dir}")
        dump_clip(
            clip,
            frames,
            static_jobs,
            boxes,
            poses,
            sensor_to_rig,
            norms,
            codes,
            returnability,
            dump_dir,
            clip_key=args.clip_key,
            framerate=args.framerate,
            num_frames=args.num_frames,
            stride=args.stride,
            scan_frame_axis=scan_frames,
        )

    if args.animate:
        print(f"\nanimating every {args.stride} of {len(clip.scans.scan_index)} cycles")
        animate_cycles(
            clip,
            frames,
            static_jobs,
            boxes,
            poses,
            sensor_to_rig,
            norms,
            codes,
            returnability,
            args.out,
            framerate=args.framerate,
            fps=args.fps,
            stride=args.stride,
            dpi=args.dpi,
            scan_frame_axis=scan_frames,
        )


if __name__ == "__main__":
    main()
