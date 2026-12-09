# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""BEV visualization of the MADS ARS 620 front radar.

Renders detections top-down with doppler driving colour and RCS driving marker
size, in three views:

  1. per-cycle, sensor/rig frame  -- what one radar cycle actually sees
  2. cycle contact sheet          -- how the pattern evolves
  3. clip accumulation            -- ego-motion compensated into the clip-0 frame

Radial velocity is shown both as stored and ego-compensated. The stored channel
is Doppler-wrapped into +/- doppler_ambiguity/2, so on its own it is not a
velocity at all: at 18 m/s of ego speed the static world aliases across the
whole interval. Unwrapping against the ego-induced range rate and subtracting it
collapses the static scene to zero and leaves only genuine target motion.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as path_effects  # noqa: I001
import matplotlib.pyplot as plt
import numpy as np
from cosmos_framework.data.tokenizer.radar import alignment
from cosmos_framework.data.tokenizer.radar.ars620 import Ars620Clip, load_ars620
from cosmos_framework.data.tokenizer.radar.labels import (
    ObjectBox,
    apply_transforms,
    box_footprint,
    fractional_frame,
    interpolate_poses,
    load_object_boxes,
    load_sensor_to_rig,
    load_vehicle_poses,
    resolve_doppler,
    sensor_from_world_at,
    static_range_rate,
    transform_points,
)
from cosmos_framework.data.tokenizer.radar.mads import load_front_camera_timestamps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

# Doppler colour scale, m/s. Symmetric so that zero sits at the colormap centre.
# The stored channel spans the full wrapped interval; once compensated, the
# static world sits at zero and only movers stray far from it.
DOPPLER_LIMIT_STORED_MPS = 27.0
DOPPLER_LIMIT_COMPENSATED_MPS = 12.0
DOPPLER_CMAP = "coolwarm_r"
# RCS -> marker area. The sensor saturates at -55/+65 dBsm but the measured bulk
# sits between roughly -45 and +27 dBsm (median +3.5), so clamp to keep the
# sizes legible.
RCS_SIZE_RANGE_DBSM = (-15.0, 25.0)
MARKER_AREA_RANGE = (2.0, 30.0)
# Detection marker; colour stays free for doppler.
DETECTION_MARKER = "o"
# BEV extent as (lateral half-width, forward reach) in metres. The lateral crop
# sits well inside the sensor's azimuth reach -- at 256 m and +/-60 deg the wedge
# is 222 m wide -- because plotting the whole wedge leaves the roadway an
# unreadable sliver. The coverage wedge from draw_fov is clipped as a result,
# which is the trade.
BEV_VIEW = (60.0, 256.0)
# Coverage wedge: the ARS 620 datasheet field of view and its declared range.
FOV_HALF_ANGLE_DEG = 60.0
FOV_REACH_M = 256.0
# Index -> camera for the curated `mads-large/rgb/<clip>_c<N>.mp4` layout, whose
# filenames carry a bare positional index and no camera name. This is the order
# enforced by MadsDataSetSample.CAMERA_ORDER in packages/cosmos-benchmarks; it
# is deliberately NOT alphabetical, so the index must never be guessed from a
# sorted camera list (that mistake reads the rear right camera as front wide).
MADS_LARGE_CAMERA_ORDER = (
    "camera_front_wide_120fov",
    "camera_cross_left_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_right_70fov",
    "camera_rear_tele_30fov",
    "camera_front_tele_30fov",
    "camera_front_fisheye_200fov",
    "camera_left_fisheye_200fov",
    "camera_rear_fisheye_200fov",
    "camera_right_fisheye_200fov",
)
FRONT_WIDE_CAMERA_INDEX = MADS_LARGE_CAMERA_ORDER.index("camera_front_wide_120fov")
# Ground-truth overlay styling. Both are drawn above the detections but below the
# ego path, and in hues the red/blue doppler colormap does not use.
GT_OBJECT_COLOUR = "#111111"
# Half-window on height used to keep only the ego's own roadway deck.
GT_DECK_HEIGHT_WINDOW_M = 6.0
# One entry per static map product, as (legend text, colour, linewidth, style).
# Hues avoid the red/blue the doppler colormap spends, and the dark green the
# ego path uses. Poles are near-vertical two-vertex lines that collapse to a
# point in plan view, so they are drawn as markers instead.
MAP_LAYER_STYLE: dict[str, tuple[str, str, float, object]] = {
    # `3d_lanes` is deliberately absent: each lane label is exactly two polylines
    # whose left/right_boundary_component_line_ids reference `3d_lanelines`
    # features, so it re-draws the lane lines and duplicates every edge shared by
    # two adjacent lanes.
    "3d_road_boundaries": ("road boundary", "#6a3d9a", 1.2, "-"),
    "3d_lanelines": ("lane line", "#e7298a", 1.0, (0, (4, 2))),
    "3d_wait_lines": ("wait line", "#d95f02", 1.5, "-"),
    "3d_road_markings": ("road marking", "#a6761d", 0.9, "-"),
    "3d_crosswalks": ("crosswalk", "#66a61e", 0.9, "-"),
    "3d_poles": ("pole", "#8c564b", 1.2, "-"),
}
VERTICAL_LAYERS = frozenset({"3d_poles"})
SURFACE_LAYERS = frozenset({"3d_road_markings", "3d_crosswalks"})


def marker_areas(rcs: np.ndarray) -> np.ndarray:
    """Map RCS in dBsm onto scatter marker areas."""
    low, high = RCS_SIZE_RANGE_DBSM
    unit = np.clip((rcs - low) / (high - low), 0.0, 1.0)
    small, large = MARKER_AREA_RANGE
    return small + unit * (large - small)


def bev_scatter(
    ax: plt.Axes,
    y: np.ndarray,
    x: np.ndarray,
    doppler: np.ndarray,
    rcs: np.ndarray,
    *,
    limit: float = DOPPLER_LIMIT_COMPENSATED_MPS,
    alpha: float = 0.9,
    edge: float = 0.3,
    marker: str | None = None,
):
    """Scatter detections top-down: forward up, vehicle left on the left."""
    handle = None
    if len(y):
        handle = ax.scatter(
            y,
            x,
            c=doppler,
            s=marker_areas(rcs),
            marker=marker or DETECTION_MARKER,
            cmap=DOPPLER_CMAP,
            vmin=-limit,
            vmax=limit,
            alpha=alpha,
            linewidths=edge,
            edgecolors="k" if edge > 0.0 else "none",
        )
    ax.set_aspect("equal")
    ax.invert_xaxis()  # +y is left in FLU, so flip to put left on the left
    ax.grid(alpha=0.15, linewidth=0.5)
    return handle


def draw_ego(ax: plt.Axes, rig_to_sensor: np.ndarray, length: float = 4.8, width: float = 2.0):
    """Sketch the ego footprint, which no longer sits at the plot origin.

    In the sensor frame the rig origin is 3.8 m behind the radar, so the box is
    built around the rig origin and transformed in rather than drawn at (0, 0).
    """
    corners = np.array(
        [
            [length / 2.0, width / 2.0, 0.0],
            [length / 2.0, -width / 2.0, 0.0],
            [-length / 2.0, -width / 2.0, 0.0],
            [-length / 2.0, width / 2.0, 0.0],
            [length / 2.0, width / 2.0, 0.0],
        ]
    )
    local = transform_points(corners, rig_to_sensor)
    ax.plot(local[:, 1], local[:, 0], "-", color="0.35", linewidth=1.0, zorder=5)
    origin = rig_to_sensor[:3, 3]
    ax.plot([origin[1]], [origin[0]], marker="+", color="0.35", markersize=7, zorder=5)


def draw_fov(ax: plt.Axes):
    """Outline the sensor's coverage wedge.

    The wedge apex is the plot origin, which is only correct now that the panels
    are drawn in the sensor frame; in the rig frame it was 3.8 m too far back.
    """
    half_angle, reach, style = FOV_HALF_ANGLE_DEG, FOV_REACH_M, "--"
    angles = np.radians(np.linspace(-half_angle, half_angle, 128))
    ax.plot(
        reach * np.sin(angles),
        reach * np.cos(angles),
        style,
        color="0.55",
        linewidth=0.8,
        zorder=1,
    )
    for sign in (-1.0, 1.0):
        a = np.radians(sign * half_angle)
        ax.plot([0, reach * np.sin(a)], [0, reach * np.cos(a)], style, color="0.55", linewidth=0.8, zorder=1)


def ego_trajectory_in_rig(poses: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray]:
    """Express the whole ego path in the rig frame at fractional frame `now`.

    Returns the driven path and the path still to come, split at `now`, so the
    animation can distinguish where the vehicle has been from where it is going.
    The current position lands exactly on the rig origin by construction.
    """
    current = interpolate_poses(poses, np.asarray([now]))[0]
    relative = (poses[:, :3, 3] - current[:3, 3]) @ current[:3, :3]
    frame_ids = np.arange(len(poses))
    return relative[frame_ids <= now], relative[frame_ids >= now]


def draw_trajectory(ax: plt.Axes, poses: np.ndarray, now: float, rig_to_sensor: np.ndarray, *, label: bool = False):
    """Overlay the ego trajectory, past behind and future ahead.

    The path runs straight through the densest part of the return cloud, so it
    is stroked in white to stay legible on top of the detections.
    """
    past, future = (transform_points(p, rig_to_sensor) for p in ego_trajectory_in_rig(poses, now))
    for points, colour, width, text in (
        (past, "0.35", 1.4, "ego path, driven"),
        (future, "#0f7b3d", 2.2, "ego path, upcoming"),
    ):
        ax.plot(
            points[:, 1],
            points[:, 0],
            "-",
            color=colour,
            linewidth=width,
            zorder=10,
            label=text if label else None,
            path_effects=[path_effects.withStroke(linewidth=width + 2.0, foreground="white")],
        )


def overlay_legend_handles(layers: list[MapLayer] | None, *, objects: bool) -> list[Line2D]:
    """Proxy handles for the overlays, so the legend can be drawn once.

    The animation clears its axes every frame, so building the legend from the
    real artists would rebuild it 157 times and let its size drift.
    """
    handles = [
        Line2D([], [], color="0.35", linewidth=1.4, label="ego path, driven"),
        Line2D([], [], color="#0f7b3d", linewidth=2.2, label="ego path, upcoming"),
    ]
    if objects:
        handles.append(Line2D([], [], color=GT_OBJECT_COLOUR, linewidth=1.3, label="labelled object"))
    for layer in layers or []:
        if layer.name in VERTICAL_LAYERS:
            handles.append(Line2D([], [], color=layer.colour, marker="x", linestyle="none", label=layer.label))
        else:
            handles.append(
                Line2D(
                    [],
                    [],
                    color=layer.colour,
                    linewidth=layer.linewidth,
                    linestyle=layer.linestyle,
                    label=layer.label,
                )
            )
    return handles


def size_legend(ax: plt.Axes):
    """Legend tying marker size to RCS."""
    entries: list[Line2D] = []
    for rcs in (-15.0, 5.0, 25.0):
        entries.append(
            Line2D(
                [],
                [],
                marker="o",
                color="none",
                markerfacecolor="0.6",
                markeredgecolor="k",
                markersize=np.sqrt(marker_areas(np.array([rcs]))[0]),
                label=f"RCS {rcs:+.0f} dBsm",
            )
        )
    ax.legend(handles=entries, loc="upper left", fontsize=7, framealpha=0.9, labelspacing=0.9, borderpad=0.8)


def figure_single_cycle(
    clip: Ars620Clip, rig_to_sensor: np.ndarray, doppler_stored, doppler_ego, out: Path, cycle: int
):
    """One radar cycle, stored vs ego-compensated doppler side by side."""
    mask = clip.scan_index == cycle
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 8.5), constrained_layout=True)
    for ax, doppler, limit, title in (
        (axes[0], doppler_stored, DOPPLER_LIMIT_STORED_MPS, "doppler as stored (wrapped, ego motion included)"),
        (axes[1], doppler_ego, DOPPLER_LIMIT_COMPENSATED_MPS, "doppler unwrapped + ego-compensated (static -> 0)"),
    ):
        handle = bev_scatter(ax, clip.xyz[mask, 1], clip.xyz[mask, 0], doppler[mask], clip.rcs[mask], limit=limit)
        draw_ego(ax, rig_to_sensor)
        draw_fov(ax)
        ax.set_xlim(110, -110)
        ax.set_ylim(-15, 205)
        ax.set_xlabel("y, radar sensor frame (m)   +y = left")
        ax.set_ylabel("x, radar boresight (m)")
        ax.set_title(title, fontsize=10)
        fig.colorbar(handle, ax=ax, shrink=0.55, label="radial velocity (m/s), - = closing")
    size_legend(axes[0])
    fig.suptitle(
        f"ARS 620 front radar, BEV, single cycle (scan_index {cycle}) -- {int(mask.sum())} detections",
        fontsize=12,
    )
    fig.savefig(out, dpi=130)
    plt.close(fig)


def figure_cycle_sheet(
    clip: Ars620Clip, rig_to_sensor: np.ndarray, doppler_ego: np.ndarray, out: Path, cycles: list[int]
):
    """Contact sheet of consecutive cycles, ego-compensated doppler."""
    cols = 4
    rows = int(np.ceil(len(cycles) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 5.0 * rows), constrained_layout=True)
    handle = None
    for ax, cycle in zip(np.ravel(axes), cycles):
        mask = clip.scan_index == cycle
        handle = bev_scatter(ax, clip.xyz[mask, 1], clip.xyz[mask, 0], doppler_ego[mask], clip.rcs[mask], edge=0.2)
        draw_ego(ax, rig_to_sensor)
        draw_fov(ax)
        ax.set_xlim(110, -110)
        ax.set_ylim(-15, 205)
        ax.set_title(f"scan_index {cycle}  ({int(mask.sum())} det)", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in np.ravel(axes)[len(cycles) :]:
        ax.axis("off")
    if handle is not None:
        fig.colorbar(handle, ax=axes, shrink=0.35, label="ego-compensated radial velocity (m/s)")
    fig.suptitle("ARS 620 front radar, BEV, consecutive cycles", fontsize=13)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def figure_accumulated(clip: Ars620Clip, xyz_world: np.ndarray, doppler_ego: np.ndarray, poses: np.ndarray, out: Path):
    """Whole clip accumulated into the clip-origin frame."""
    fig, ax = plt.subplots(figsize=(13, 11), constrained_layout=True)
    handle = bev_scatter(ax, xyz_world[:, 1], xyz_world[:, 0], doppler_ego, clip.rcs, alpha=0.55, edge=0.15)
    ax.plot(poses[:, 1, 3], poses[:, 0, 3], "-", color="0.2", linewidth=1.6, zorder=6, label="ego trajectory")
    ax.set_xlabel("y, clip-origin frame (m)")
    ax.set_ylabel("x, clip-origin frame (m)")
    fig.colorbar(handle, ax=ax, shrink=0.6, label="ego-compensated radial velocity (m/s)")
    ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(
        f"ARS 620 front radar, BEV, {len(np.unique(clip.scan_index))} cycles accumulated "
        f"with ego-motion compensation ({len(clip):,} detections)",
        fontsize=13,
    )
    fig.savefig(out, dpi=130)
    plt.close(fig)


@dataclass(frozen=True, slots=True)
class MapLayer:
    """One static map product's geometry, in the clip-origin world frame."""

    name: str
    label: str
    colour: str
    linewidth: float
    linestyle: object
    geometries: list[np.ndarray]


def _shape_vertices(payload: dict) -> list[np.ndarray]:
    """Pull vertex arrays out of a SHAPE3D payload, whichever geometry it uses.

    The products are not uniform: most carry a single `polyline3d`, lanes nest a
    list under `polylines3d`, and markings and crosswalks use `surface`.
    """
    vertices: list[np.ndarray] = []
    if "polyline3d" in payload:
        vertices.append(np.asarray(payload["polyline3d"]["vertices"], dtype=np.float64))
    if "polylines3d" in payload:
        vertices.extend(np.asarray(line["vertices"], dtype=np.float64) for line in payload["polylines3d"]["polylines"])
    if "surface" in payload:
        vertices.append(np.asarray(payload["surface"]["vertices"], dtype=np.float64))
    return [v for v in vertices if len(v) >= 2]


def load_map_labels(src: Path, stems: tuple[str, ...] | None = None) -> list[MapLayer]:
    """Load every available static map product into one styled layer each.

    All of these declare `coordinate_frame: rig` at the clip's start timestamp,
    which is the clip-origin frame because `vehicle_pose` is identity at frame 0.
    Products with nothing labelled in the clip carry an `emptyLabel` marker and
    are skipped, so the returned list only holds layers that have geometry.
    """
    layers: list[MapLayer] = []
    for name in stems or tuple(MAP_LAYER_STYLE):
        tar_path = src / f"{name}.tar"
        if not tar_path.exists():
            continue
        with tarfile.open(tar_path) as tar:
            payload = tar.extractfile(tar.getmembers()[0])
            assert payload is not None
            raw = json.loads(payload.read())

        geometries: list[np.ndarray] = []
        for label in raw.get("labels", []):
            for shape in label["labelData"].values():
                if isinstance(shape, dict):
                    geometries.extend(_shape_vertices(shape))
        if not geometries:
            continue
        label_text, colour, linewidth, linestyle = MAP_LAYER_STYLE[name]
        layers.append(MapLayer(name, label_text, colour, linewidth, linestyle, geometries))
    return layers


def draw_map_labels(
    ax: plt.Axes, layers: list[MapLayer], sensor_from_world: np.ndarray, *, label: bool = False
) -> dict[str, int]:
    """Overlay every static map layer, keeping only the ego's own roadway deck.

    This is a multi-level interchange, so features belonging to other decks pass
    close by in plan view while sitting tens of metres above or below. A feature
    is kept when any part of it comes within the deck window of the radar's own
    height, which is the condition for the radar plausibly seeing it.
    """
    drawn: dict[str, int] = {}
    for layer in layers:
        count = 0
        for vertices in layer.geometries:
            local = transform_points(vertices, sensor_from_world)
            if float(np.abs(local[:, 2]).min()) > GT_DECK_HEIGHT_WINDOW_M:
                continue
            if layer.name in VERTICAL_LAYERS:
                centre = local[:, :2].mean(axis=0)
                ax.plot(
                    [centre[1]],
                    [centre[0]],
                    marker="x",
                    color=layer.colour,
                    markersize=4,
                    markeredgewidth=1.1,
                    zorder=8,
                    label=layer.label if label and count == 0 else None,
                )
            else:
                closed = np.vstack([local, local[:1]]) if layer.name in SURFACE_LAYERS else local
                ax.plot(
                    closed[:, 1],
                    closed[:, 0],
                    linestyle=layer.linestyle,
                    color=layer.colour,
                    linewidth=layer.linewidth,
                    alpha=0.9,
                    zorder=8,
                    label=layer.label if label and count == 0 else None,
                )
            count += 1
        drawn[layer.name] = count
    return drawn


def draw_object_boxes(
    ax: plt.Axes, boxes: list[ObjectBox], sensor_from_world: np.ndarray, *, label: bool = False
) -> int:
    """Overlay annotated object footprints; returns how many were drawn."""
    for index, box in enumerate(boxes):
        footprint, heading = box_footprint(box, sensor_from_world)
        ax.plot(
            footprint[:, 1],
            footprint[:, 0],
            "-",
            color=GT_OBJECT_COLOUR,
            linewidth=1.3,
            zorder=9,
            label="labelled object" if label and index == 0 else None,
            path_effects=[path_effects.withStroke(linewidth=2.6, foreground="white")],
        )
        ax.plot(heading[:, 1], heading[:, 0], "-", color=GT_OBJECT_COLOUR, linewidth=1.0, zorder=9)
    return len(boxes)


def ego_speed(poses: np.ndarray, now: float, *, framerate: float) -> float:
    """Ego speed in m/s at fractional frame `now`, from the rig trajectory.

    A handful of radar cycles at each end of the clip fall outside the pose
    window, and `interpolate_poses` clamps there. Without clamping the centre
    too, both samples of the central difference collapse onto the same endpoint
    pose and the speed reads 0 m/s for a car doing 18. The centre is therefore
    held far enough inside the window for the difference to straddle real poses,
    which reports the speed at the nearest covered instant instead.
    """
    span = 0.5
    centre = float(np.clip(now, span, len(poses) - 1 - span))
    samples = interpolate_poses(poses, np.asarray([centre - span, centre + span]))[:, :3, 3]
    return float(np.linalg.norm(samples[1] - samples[0]) / (2.0 * span / framerate))


def load_camera_frames(path: Path, needed: set[int], *, scale: float = 0.5) -> dict[int, np.ndarray]:
    """Decode just the camera frames the animation asks for, downscaled.

    The reader is walked once in order rather than seeked per frame, which is
    far cheaper than random access on a long-GOP stream.
    """
    import imageio.v2 as imageio
    from PIL import Image

    outstanding = set(needed)
    decoded: dict[int, np.ndarray] = {}
    reader = imageio.get_reader(str(path), "ffmpeg")
    try:
        for index, frame in enumerate(reader):
            if index in outstanding:
                image = Image.fromarray(frame)
                decoded[index] = np.asarray(
                    image.resize((int(image.width * scale), int(image.height * scale)), Image.BILINEAR)
                )
                outstanding.discard(index)
                if not outstanding:
                    break
    finally:
        reader.close()
    return decoded


def animate_bev_gif(
    clip: Ars620Clip,
    sensor_to_rig: np.ndarray,
    out: Path,
    *,
    poses: np.ndarray,
    detection_frames: np.ndarray,
    framerate: float,
    camera_frames: dict[int, np.ndarray] | None = None,
    camera_label: str = "",
    object_boxes: list[list[ObjectBox]] | None = None,
    map_layers: list[MapLayer] | None = None,
    fps: float = 13.0,
    palette_colors: int = 128,
):
    """Write a GIF of the whole clip: camera alongside one BEV panel.

    Panels are drawn in the radar sensor frame, the frame the detections are
    already in and the one range/azimuth is measured from, so the labels are
    transformed in to meet them.

    Doppler is shown exactly as stored, on a colour scale at the clip's typical
    wrap limit (+/- doppler_ambiguity/2). The wrap limit drifts from scan to
    scan, so the value actually in force is printed on the panel instead of only
    in the colourbar label.
    """
    from PIL import Image

    cycles = np.unique(clip.scan_index)
    rig_to_sensor = np.linalg.inv(sensor_to_rig)
    limit = float(np.median(clip.doppler_ambiguity)) / 2.0
    start_us = int(clip.timestamp_us.min())

    if camera_frames:
        fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), width_ratios=[1.4, 1.3], constrained_layout=True)
        camera_ax, bev_ax = axes[0], axes[1]
    else:
        fig, bev_ax = plt.subplots(figsize=(8.0, 5.8), constrained_layout=True)
        camera_ax = None

    mappable = ScalarMappable(norm=Normalize(-limit, limit), cmap=DOPPLER_CMAP)
    fig.colorbar(mappable, ax=bev_ax, shrink=0.85, label="radial velocity as stored (m/s)")

    # Cropping the panel laterally frees an empty strip at high |y|, which is
    # where the legend now lives instead of under the axis labels.
    handles = overlay_legend_handles(map_layers, objects=bool(object_boxes))

    frames: list[Image.Image] = []
    for position, cycle in enumerate(cycles):
        cycle_mask = clip.scan_index == cycle
        now = float(np.median(detection_frames[cycle_mask]))
        speed = ego_speed(poses, now, framerate=framerate)
        # Labels only exist on integer video frames, so the boxes and the pose
        # used to place them are both taken at the nearest frame. That is at
        # most half a frame (17 ms) away from the radar cycle.
        frame_index = int(np.clip(round(now), 0, len(poses) - 1))
        sensor_from_world = sensor_from_world_at(sensor_to_rig, poses, frame_index)
        boxes = object_boxes[frame_index] if object_boxes else []

        if camera_ax is not None:
            camera_ax.clear()
            camera_ax.axis("off")
            image = camera_frames.get(frame_index)
            if image is not None:
                camera_ax.imshow(image)
            camera_ax.set_title(f"{camera_label}   frame {frame_index}/{len(poses) - 1}", fontsize=10)

        mask = cycle_mask
        bev_ax.clear()
        draw_trajectory(bev_ax, poses, now, rig_to_sensor)
        bev_scatter(
            bev_ax,
            clip.xyz[mask, 1],
            clip.xyz[mask, 0],
            clip.radial_velocity[mask],
            clip.rcs[mask],
            limit=limit,
            marker="o",
            edge=0.0,
        )
        if map_layers:
            draw_map_labels(bev_ax, map_layers, sensor_from_world)
        if boxes:
            draw_object_boxes(bev_ax, boxes, sensor_from_world)
        draw_ego(bev_ax, rig_to_sensor)
        draw_fov(bev_ax)
        lateral, forward = BEV_VIEW
        bev_ax.set_xlim(lateral, -lateral)
        bev_ax.set_ylim(-8.0, forward)
        bev_ax.set_xlabel("y, radar sensor frame (m)   +y = left", fontsize=9)
        bev_ax.set_ylabel("x, radar boresight (m)", fontsize=9)
        bev_ax.tick_params(labelsize=8)
        bev_ax.legend(handles=handles, loc="upper left", fontsize=5.5, framealpha=0.85, labelspacing=0.35)
        wrap = float(clip.doppler_ambiguity[mask].max()) / 2.0 if mask.any() else float("nan")
        bev_ax.set_title(
            f"{int(mask.sum())} detections\ndoppler wraps at +/-{wrap:.2f} m/s",
            fontsize=9,
        )

        elapsed_s = (int(clip.timestamp_us[cycle_mask].min()) - start_us) / 1e6
        fig.suptitle(
            f"ARS 620 front radar   |   cycle {position + 1}/{len(cycles)} (scan_index {int(cycle)})   "
            f"t = {elapsed_s:6.3f} s   |   ego speed {speed:5.2f} m/s ({speed * 3.6:5.1f} km/h)   |   "
            f"{len(boxes)} labelled objects   |   colour = doppler as stored, size = RCS",
            fontsize=11,
        )
        if position == 0:
            # Freeze the layout after the first solve so panels do not jitter.
            fig.canvas.draw()
            fig.set_layout_engine("none")
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        frames.append(Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=palette_colors))
    plt.close(fig)

    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=int(round(1000.0 / fps)),
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(
        f"  wrote {out.name}  ({len(frames)} cycles, {frames[0].size[0]}x{frames[0].size[1]}, "
        f"{fps:g} fps, {out.stat().st_size / 1e6:.1f} MB)"
    )


def animate_cycles(
    clip: Ars620Clip, rig_to_sensor: np.ndarray, doppler_ego: np.ndarray, out: Path, *, fps: float, max_cycles: int
):
    """Write an mp4 stepping through radar cycles in the radar sensor frame."""
    try:
        import imageio.v2 as imageio
    except ImportError:
        print("  (imageio unavailable, skipping animation)")
        return

    cycles = np.unique(clip.scan_index)[:max_cycles]
    frames = []
    fig, ax = plt.subplots(figsize=(7.5, 8.0), constrained_layout=True)
    for cycle in cycles:
        ax.clear()
        mask = clip.scan_index == cycle
        bev_scatter(ax, clip.xyz[mask, 1], clip.xyz[mask, 0], doppler_ego[mask], clip.rcs[mask])
        draw_ego(ax, rig_to_sensor)
        draw_fov(ax)
        ax.set_xlim(110, -110)
        ax.set_ylim(-15, 205)
        ax.set_xlabel("y, rig FLU (m)   +y = left")
        ax.set_ylabel("x, forward (m)")
        ax.set_title(f"scan_index {cycle}   {int(mask.sum())} detections", fontsize=10)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    imageio.mimwrite(out, frames, fps=fps, macro_block_size=1)
    print(f"  wrote {out.name}  ({len(frames)} cycles @ {fps:g} fps)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radar-tar", type=Path, required=True)
    parser.add_argument("--rig", type=Path, required=True)
    parser.add_argument("--vehicle-pose", type=Path, required=True)
    parser.add_argument(
        "--camera-timestamp-tar",
        type=Path,
        default=None,
        help="front_camera_timestamp clip tar; enables per-frame system-time alignment",
    )
    parser.add_argument(
        "--clip-key",
        default=None,
        help="defaults to the clip key recorded in the fixture's fixture.json",
    )
    parser.add_argument("--framerate", type=float, default=30.0)
    parser.add_argument("--out", type=Path, default=Path("radar_bev_visualization"))
    parser.add_argument("--gif", action="store_true", help="write a whole-clip BEV GIF and skip the static figures")
    parser.add_argument("--gif-fps", type=float, default=13.0, help="GIF playback rate; 13 is roughly real time")
    parser.add_argument(
        "--camera-index",
        type=int,
        default=FRONT_WIDE_CAMERA_INDEX,
        help="index into MADS_LARGE_CAMERA_ORDER; the rgb filenames only carry this index",
    )
    parser.add_argument(
        "--camera",
        type=Path,
        default=None,
        help="camera mp4 to show alongside the BEV panel; defaults to <fixture>/src/cam_c<index>.mp4",
    )
    parser.add_argument("--objects", type=Path, default=None)
    parser.add_argument("--label-src", type=Path, required=True)
    parser.add_argument(
        "--layers",
        nargs="*",
        default=None,
        choices=sorted(MAP_LAYER_STYLE),
        help="static map products to overlay; defaults to every one that has geometry",
    )
    parser.add_argument("--no-gt", action="store_true", help="skip the ground-truth label overlays")
    parser.add_argument("--animate", action="store_true", help="also write an mp4 over cycles")
    parser.add_argument("--max-animation-cycles", type=int, default=156)
    args = parser.parse_args()
    if args.objects is None:
        args.objects = args.label_src / "objects.tar"

    if args.clip_key is None:
        fixture = args.radar_tar.parent / "fixture.json"
        if not fixture.exists():
            parser.error(f"--clip-key not given and no fixture.json beside {args.radar_tar}")
        args.clip_key = json.loads(fixture.read_text())["clip_key"]
    print(f"clip {args.clip_key}")

    args.out.mkdir(parents=True, exist_ok=True)
    poses = load_vehicle_poses(args.vehicle_pose)
    num_frames = len(poses)
    print(f"vehicle_pose frames: {num_frames}  (identity at 0: {np.allclose(poses[0], np.eye(4), atol=1e-6)})")

    clip = load_ars620(args.radar_tar, framerate=args.framerate, num_frames=num_frames, clip_key=args.clip_key)
    print(f"detections: {len(clip):,}  cycles: {len(np.unique(clip.scan_index))}")
    print(f"  elevation valid {clip.elevation_valid.mean() * 100:.1f}%  of {len(clip):,} detections")

    sensor_to_rig = load_sensor_to_rig(args.rig)
    print(f"sensor->rig translation: {np.round(sensor_to_rig[:3, 3], 4).tolist()}")

    camera_start_us: np.ndarray | None = None
    camera_end_us: np.ndarray | None = None
    if args.camera_timestamp_tar is not None:
        _, start_us, end_us = load_front_camera_timestamps(args.camera_timestamp_tar)
        if len(start_us) != num_frames:
            print(
                f"warning: camera timestamps cover {len(start_us)} frames, vehicle_pose has {num_frames}; "
                "using the shared prefix"
            )
        camera_start_us = np.asarray(start_us[:num_frames])
        camera_end_us = np.asarray(end_us[:num_frames])

    symmetric_frames = fractional_frame(clip, args.clip_key, framerate=args.framerate, num_frames=num_frames)
    mode: alignment.AlignmentMode = "camera_timestamp" if args.camera_timestamp_tar is not None else "auto"
    frames, alignment_label = alignment.build_fractional_frame(
        clip,
        args.clip_key,
        framerate=args.framerate,
        num_frames=num_frames,
        camera_start_us=camera_start_us,
        camera_end_us=camera_end_us,
        mode=mode,
    )
    print(f"alignment: {alignment_label}")
    if camera_start_us is not None:
        delta = frames - symmetric_frames
        print(
            f"  median shift vs symmetric centreing {np.median(delta):+.3f} frames, "
            f"max |shift| {np.max(np.abs(delta)):.3f}"
        )
    inside = (frames >= 0.0) & (frames <= num_frames - 1.0)
    print(f"detections inside the video window: {inside.sum():,}/{len(clip):,} ({inside.mean() * 100:.1f}%)")

    # BEV panels are drawn in the sensor frame; only the world accumulation
    # below needs the detections lifted through the rig.
    rig_to_sensor = np.linalg.inv(sensor_to_rig)
    xyz_rig = transform_points(clip.xyz, sensor_to_rig)

    if args.gif:
        camera_name = MADS_LARGE_CAMERA_ORDER[args.camera_index]
        camera_path = args.camera or args.label_src / f"cam_c{args.camera_index}.mp4"
        camera_label = f"{camera_name} (c{args.camera_index})"
        print(f"camera: c{args.camera_index} = {camera_name}")
        camera_frames = None
        if camera_path.exists():
            needed = {
                int(np.clip(round(np.median(frames[clip.scan_index == cycle])), 0, num_frames - 1))
                for cycle in np.unique(clip.scan_index)
            }
            camera_frames = load_camera_frames(camera_path, needed)
            print(f"decoded {len(camera_frames)}/{len(needed)} camera frames from {camera_path.name}")
        else:
            print(f"no camera at {camera_path}, rendering BEV panels only")

        object_boxes = map_layers = None
        if not args.no_gt:
            if args.objects.exists():
                object_boxes = load_object_boxes(args.objects)
                total = sum(len(f) for f in object_boxes)
                kinds = sorted({b.object_type for f in object_boxes for b in f})
                print(
                    f"objects: {total:,} boxes over {len(object_boxes)} frames "
                    f"(median {int(np.median([len(f) for f in object_boxes]))}/frame), types {kinds}"
                )
            map_layers = load_map_labels(args.label_src, tuple(args.layers) if args.layers else None)
            for layer in map_layers:
                print(f"  {layer.name:<22} {len(layer.geometries):4d} geometries")
            empty = sorted(set(args.layers or MAP_LAYER_STYLE) - {layer.name for layer in map_layers})
            if empty:
                print(f"  no geometry in this clip: {', '.join(empty)}")

        animate_bev_gif(
            clip,
            sensor_to_rig,
            args.out / "bev.gif",
            poses=poses,
            detection_frames=frames,
            framerate=args.framerate,
            camera_frames=camera_frames,
            camera_label=camera_label,
            object_boxes=object_boxes,
            map_layers=map_layers,
            fps=args.gif_fps,
        )
        return

    static = static_range_rate(clip, sensor_to_rig, poses, frames, framerate=args.framerate)
    doppler_absolute, doppler_ego = resolve_doppler(clip, static)
    xyz_world = apply_transforms(interpolate_poses(poses, frames), xyz_rig)

    for name, values in (
        ("stored (wrapped)", clip.radial_velocity),
        ("unwrapped", doppler_absolute),
        ("ego-compensated", doppler_ego),
    ):
        print(
            f"doppler {name:>18}: median {np.median(values):+6.2f}  "
            f"p5 {np.percentile(values, 5):+6.2f}  p95 {np.percentile(values, 95):+6.2f}  m/s"
        )
    print(
        f"  static-world check: {np.mean(np.abs(doppler_ego) < 1.0) * 100:.1f}% of returns "
        f"within 1 m/s of zero after compensation"
    )
    print(
        f"rcs: p1 {np.percentile(clip.rcs, 1):+.1f}  median {np.median(clip.rcs):+.1f}  "
        f"p99 {np.percentile(clip.rcs, 99):+.1f} dBsm"
    )

    # Pick the busiest cycle so the single-cycle view is representative.
    cycles, counts = np.unique(clip.scan_index, return_counts=True)
    busiest = int(cycles[np.argmax(counts)])

    figure_single_cycle(
        clip, rig_to_sensor, clip.radial_velocity, doppler_ego, args.out / "bev_single_cycle.png", busiest
    )
    print(f"  wrote bev_single_cycle.png (scan_index {busiest})")

    start = max(0, busiest - 4)
    figure_cycle_sheet(clip, rig_to_sensor, doppler_ego, args.out / "bev_cycles.png", list(range(start, start + 8)))
    print("  wrote bev_cycles.png")

    figure_accumulated(
        clip.select(inside), xyz_world[inside], doppler_ego[inside], poses, args.out / "bev_accumulated.png"
    )
    print("  wrote bev_accumulated.png")

    if args.animate:
        animate_cycles(
            clip,
            rig_to_sensor,
            doppler_ego,
            args.out / "bev_cycles.mp4",
            fps=13.0,
            max_cycles=args.max_animation_cycles,
        )


if __name__ == "__main__":
    main()
