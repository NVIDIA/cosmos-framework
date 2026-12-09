# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

"""Render radar/map tokenizer clips as polar and BEV panels.

Training reconstructions still carry mask logits; this module resolves occupancy
the same way decode does, then colorizes already-cut cells. Empty cells are
black. Polar panels stack input → recon → abs error. BEV is a top-down scatter
of occupied cells (forward up, left on the left, ego on the bottom edge), with
Doppler phase on colour and RCS on marker size.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from cosmos_framework.data.tokenizer.lidar.postprocessing import (
    DEFAULT_VALIDITY_THRESHOLD,
    validity_from_mask_logits,
    validity_mask,
)
from cosmos_framework.data.tokenizer.radar.grid import (
    COS_PHASE,
    ELEVATION,
    GRID,
    MASK,
    NUM_CHANNELS,
    RADIOMETRIC_A,
    RADIOMETRIC_B,
    SIN_PHASE,
    cell_centres,
)

try:
    from matplotlib import colormaps as _matplotlib_colormaps
except Exception:
    _matplotlib_colormaps = None

_SEPARATOR = 4
_DEFAULT_BEV_SIZE_PX = 512
_DILATE_KERNEL = (3, 5)  # (H,W); azimuth is wider so lone cells survive GIF downsample
# BEV marker radius in pixels at ``_DEFAULT_BEV_SIZE_PX``, scaled with the canvas so a
# preview and a 4K board show the same marker size relative to the scene.
#
# Every marker is a filled dot, and the floor is one pixel rather than zero: a weak
# return has to stay visible or most of a scan disappears and the few strong returns
# read as the whole scene.
#
# The span has to stay wide enough to hold several sizes, because the radius is rounded
# to whole pixels, and that rounding -- not the formula -- is what decides how many sizes
# the picture can hold. An earlier 1.5-3.7 px span left only three reachable radii and,
# on measured clips, used just two: 70% of returns drew at 2 px and the rest at 3 px, so
# size carried almost no RCS. At 1-4 px every integer radius is reachable and the
# strongest return is about 1.5 m across on the default canvas. A wider 1-6 px span read
# as blobs at preview scale, where the strongest returns merged into their neighbours and
# hid the scene structure that the BEV is there to show.
_BEV_MARKER_MIN_RADIUS_PX = 1.0
_BEV_MARKER_MAX_RADIUS_PX = 4.0
# Radius grows with the square root of a quantity that is itself quadratic in RCS, so
# the *area* of the dot is what rises quadratically. Area is what the eye judges, and
# taking it linear in RCS instead spends most of the size range on the mid returns,
# where the differences carry the least.
_BEV_MARKER_AREA_EXPONENT = 2.0
# The RCS window the marker size spans, in the normalized units the grid carries.
#
# Not the channel's full [-1, 1]: that is the *encodable* range, -50 to +50 dBsm, and
# real returns use a small part of it. Pooled over 271875 occupied cells from 23
# generated clips the distribution runs p2 = -23.8 dBsm to p98 = +22.6 dBsm about a
# median of +1.7, so the nominal window spent more than half its span on RCS values
# that never occur and squeezed every real return into the middle of the size range.
#
# Fixed rather than per-clip: autoscaling each clip to its own extremes would make a
# quiet scene's strongest return draw the same as a busy scene's, and these renders get
# read side by side. The bound is the rounded pooled p2/p98, in dBsm because that is
# the unit the number means something in; the normalized values below are that window
# through the frozen piecewise-linear RCS normalization (lo -50, mid -7.6, hi +50 dBsm,
# in ``data/constants/normalization.json``), which is why they are not symmetric.
_RCS_SIZE_WINDOW_DBSM = (-25.0, 25.0)
_RCS_SIZE_MIN = -0.410377  # (-25.0 - -7.6) / (-7.6 - -50.0)
_RCS_SIZE_MAX = 0.565972  # (25.0 - -7.6) / (50.0 - -7.6)
# Detection floor the BEV draws above, in the same normalized units the grid carries.
#
# A generated grid is continuous where a real one is a detection list, so the decoder
# can mark a cell occupied and then give it a return weaker than the sensor could have
# reported. This drops those cells, and it is deliberately a guard rather than a
# denoiser: 10 dBsm SNR is the bottom of the encodable range, so on a rasterized clip
# the SNR floor is a no-op by construction and on a generated one it only removes what
# fell below what the format can represent.
#
# Measured over 6 clips of cosmos3_av_2cam_radar_dense_decomp_mrope_16b at iter 8606,
# the pair keeps 99.9% of generated occupied cells and 96.7% of real ones. It is not a
# cleanup: generated radar here is not speckly but sparse, occupying 0.04% of the grid
# against the control's 2.84%. The 3.3% it takes off a real clip is the cluster pinned
# at exactly -50 dBsm, the bottom of the encodable RCS range, so any floor above -50
# removes the same cells and lowering this one to -45 would change nothing.
#
# Both floors are the sensor's own, and both renders get them, so generated and
# measured stay comparable, which is the point of rendering them the same way.
_BEV_MIN_SNR_DB = 10.0
_BEV_MIN_RCS_DBSM = -40.0
_BEV_MIN_SNR = -1.0  # (10.0 - 15.5) / (15.5 - 10.0)
_BEV_MIN_RCS = -0.764151  # (-40.0 - -7.6) / (-7.6 - -50.0)
# Radial velocity the colour ramp spans, in m/s, once the phase is resolved against the
# cycle's Doppler ambiguity. Sized to the widest interval the sensor reports rather than
# to the data: the ambiguity is the hard bound on what a phase can decode to, measured
# at 25.98 m/s over 38 clips, so half of it is the fastest velocity that can appear.
# Fixed for the same reason the RCS window is -- these renders get read side by side,
# and a colour has to mean one speed across all of them.
_DOPPLER_COLOR_WINDOW_MPS = 13.0
# Named rather than left implicit as a zero-filled canvas, because "no return here" and
# "a return whose colour happens to be dark" are different things, and the renders and
# their tests both need to tell them apart.
_BEV_BACKGROUND_RGB = (0, 0, 0)
# Training BEV matches ``tools/visualize_bev.py``: forward-only, ±60 m lateral.
# The polar canvas is a 256 m × ±60° wedge; a square ±256 m plot leaves the
# roadway a sliver and fills the bottom half with empty space behind the ego.
BEV_LATERAL_M = 60.0
# Forward extent of the plot, not of the grid: the ARS 620 stores returns out to
# ``GRID.range_span_m`` (256 m), but beyond ~100 m they are sparse enough that
# plotting them only shrinks the near field, where the scene actually is.
BEV_FORWARD_M = 100.0

POLAR_CHANNELS: tuple[tuple[str, int, str], ...] = (
    ("elevation", ELEVATION, "turbo"),
    ("radiometric_a", RADIOMETRIC_A, "turbo"),
    ("radiometric_b", RADIOMETRIC_B, "turbo"),
    ("sin_phase", SIN_PHASE, "coolwarm"),
    ("cos_phase", COS_PHASE, "coolwarm"),
)


def _colormap_lut(name: str = "turbo") -> np.ndarray:
    """Return a ``[256,3]`` uint8 colormap, falling back to grayscale."""
    if _matplotlib_colormaps is not None:
        try:
            lut = _matplotlib_colormaps[name](np.linspace(0.0, 1.0, 256))[:, :3]  # [256,3]
            return (lut * 255.0 + 0.5).astype(np.uint8)  # [256,3]
        except Exception:
            pass
    ramp = np.linspace(0, 255, 256).astype(np.uint8)  # [256]
    return np.stack([ramp, ramp, ramp], axis=1)  # [256,3]


def _colorize(values: np.ndarray, valid: np.ndarray, *, vmin: float, vmax: float, colormap: str) -> np.ndarray:
    """Colorize ``[H,W]`` values to RGB ``[H,W,3]`` uint8. Invalid cells are black."""
    lut = _colormap_lut(colormap)  # [256,3]
    span = max(float(vmax - vmin), 1e-6)
    unit = np.clip((values - vmin) / span, 0.0, 1.0)  # [H,W]
    index = (unit * 255.0 + 0.5).astype(np.int64)  # [H,W]
    rgb = lut[index]  # [H,W,3]
    rgb[~valid] = 0  # [H,W,3]
    return rgb


def _colorize_error(error: np.ndarray, valid: np.ndarray, *, max_error: float) -> np.ndarray:
    """Colorize absolute error ``[H,W]`` with magma; invalid cells are black."""
    return _colorize(error, valid, vmin=0.0, vmax=max(float(max_error), 1e-6), colormap="magma")


def _vstack_with_gap(rows: list[np.ndarray]) -> np.ndarray:
    """Concatenate RGB rows vertically with white separators."""
    width = rows[0].shape[1]
    gap = np.full((_SEPARATOR, width, 3), 255, dtype=np.uint8)  # [gap,W,3]
    pieces: list[np.ndarray] = []
    for i, row in enumerate(rows):
        pieces.append(row)
        if i != len(rows) - 1:
            pieces.append(gap)
    return np.concatenate(pieces, axis=0)  # [H_total,W,3]


def _hstack_with_gap(cols: list[np.ndarray]) -> np.ndarray:
    """Concatenate RGB columns horizontally with white separators."""
    height = cols[0].shape[0]
    gap = np.full((height, _SEPARATOR, 3), 255, dtype=np.uint8)  # [H,gap,3]
    pieces: list[np.ndarray] = []
    for i, col in enumerate(cols):
        pieces.append(col)
        if i != len(cols) - 1:
            pieces.append(gap)
    return np.concatenate(pieces, axis=1)  # [H,W_total,3]


def _drop_prepend(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Drop the duplicated first frame from each ``[1,C,T,H,W]`` tensor."""
    return tuple(tensor[:, :, 1:] if tensor.shape[2] > 1 else tensor for tensor in tensors)


def _dilate(
    values: np.ndarray, valid: np.ndarray, *, kernel: tuple[int, int] = _DILATE_KERNEL
) -> tuple[np.ndarray, np.ndarray]:
    """Spread occupied cells so a GIF viewer cannot drop isolated detections."""
    kh, kw = kernel
    if kh < 1 or kw < 1:
        raise ValueError(f"dilation kernel must be positive, got {kernel}")
    filled = np.where(valid, values, -2.0).astype(np.float32)  # [H,W]
    tensor = torch.from_numpy(filled)[None, None]  # [1,1,H,W]
    pooled = F.max_pool2d(tensor, kernel_size=(kh, kw), stride=1, padding=(kh // 2, kw // 2))  # [1,1,H,W]
    grown = pooled[0, 0].numpy()  # [H,W]
    reach = grown > -1.5  # [H,W]
    return grown, reach


def _polar_rgb(
    values: np.ndarray, valid: np.ndarray, *, colormap: str, vmin: float = -1.0, vmax: float = 1.0
) -> np.ndarray:
    """Colorize one polar frame with near-range at the bottom of the image."""
    dilated_values, dilated_valid = _dilate(values, valid)
    rgb = _colorize(dilated_values, dilated_valid, vmin=vmin, vmax=vmax, colormap=colormap)  # [H,W,3]
    return np.flipud(rgb)  # [H,W,3]


def _as_sample(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim != 5 or tensor.shape[0] != 1:
        raise ValueError(f"Expected {name} [1,C,T,H,W], got {tuple(tensor.shape)}")
    if tensor.shape[1] < NUM_CHANNELS:
        raise ValueError(f"Expected {name} with >=6 channels, got {tuple(tensor.shape)}")
    return tensor


def _single_radar_clip(clip: torch.Tensor, name: str) -> torch.Tensor:
    """Accept ``[C,T,H,W]`` or ``[1,C,T,H,W]`` and return a batch-1 clip."""
    if clip.ndim == 4:
        clip = clip.unsqueeze(0)  # [1,C,T,H,W]
    return _as_sample(clip, name)


def _occupancy(
    video: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    validity_threshold: float = DEFAULT_VALIDITY_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Boolean keep-masks for a dataloader clip and a training reconstruction."""
    input_valid = validity_mask(video[:, MASK : MASK + 1], threshold=validity_threshold)  # [1,1,T,H,W]
    recon_valid = validity_from_mask_logits(
        reconstruction[:, MASK : MASK + 1],
        threshold=validity_threshold,
    )  # [1,1,T,H,W]
    return input_valid, recon_valid


def _phase(video: torch.Tensor) -> torch.Tensor:
    """Wrapped Doppler / expected-phase coordinate ``u`` in ``[-1, 1]``, computed in fp32.

    A raw radar clip may be bf16 (the pipeline keeps the loader's dtype); only the two phase channels are upcast, so
    the angle is the fp32 one an upcast clip gives, without an fp32 copy of the whole clip.
    """
    sine = video[:, SIN_PHASE : SIN_PHASE + 1].float()  # [1,1,T,H,W]
    cosine = video[:, COS_PHASE : COS_PHASE + 1].float()  # [1,1,T,H,W]
    return torch.atan2(sine, cosine) / np.pi  # [1,1,T,H,W]


def _radial_velocity(video: torch.Tensor, doppler_ambiguity: torch.Tensor) -> torch.Tensor:
    """Radial velocity in m/s from the phase pair and the cycle's ambiguity ``[T]``.

    The inverse of the rasterizer's ``phase_of``, and the reason the ambiguity has to
    travel with the clip: the grid stores Doppler as a phase, and the interval that
    phase spans is a property of the cycle rather than of any channel. A full turn of
    phase is one ambiguity interval, so ``u`` in ``[-1, 1]`` maps to
    ``±doppler_ambiguity / 2`` m/s.

    Without it a render can only show phase, and phase is not comparable between
    cycles: measured over 38 generated clips the ambiguity ranges 18.00 to 25.98 m/s,
    so the same colour would mean 9.00 m/s in one frame and 12.99 m/s in another.
    """
    frames = video.shape[2]
    ambiguity = doppler_ambiguity.detach().float().reshape(-1)  # [T]
    if ambiguity.numel() != frames:
        raise ValueError(f"doppler_ambiguity has {ambiguity.numel()} entries for {frames} frames")
    half = ambiguity.to(video.device).view(1, 1, frames, 1, 1) / 2.0  # [1,1,T,1,1]
    return _phase(video) * half  # [1,1,T,H,W]


def _numpy_hw(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()[0, 0]  # [T,H,W]


def build_reconstruction_channel_videos(
    video: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    drop_prepended_frame: bool = False,
    validity_threshold: float = DEFAULT_VALIDITY_THRESHOLD,
) -> dict[str, list[np.ndarray]]:
    """Build polar input/recon/error GIFs per channel.

    ``video`` is a dataloader clip ``[1,6,T,H,W]`` with mask in ``{0, 1}``.
    ``reconstruction`` is the raw network output (mask logits). Each returned
    frame stacks input → recon → abs error. Near range is at the bottom.
    """
    video = _as_sample(video, "video")
    reconstruction = _as_sample(reconstruction, "reconstruction")
    if video.shape[2:] != reconstruction.shape[2:]:
        raise ValueError(
            f"Temporal/spatial mismatch: video {tuple(video.shape)} vs recon {tuple(reconstruction.shape)}"
        )
    input_valid, recon_valid = _occupancy(video, reconstruction, validity_threshold=validity_threshold)
    if drop_prepended_frame:
        video, reconstruction, input_valid, recon_valid = _drop_prepend(video, reconstruction, input_valid, recon_valid)

    input_valid_np = _numpy_hw(input_valid).astype(bool)  # [T,H,W]
    recon_valid_np = _numpy_hw(recon_valid).astype(bool)  # [T,H,W]
    videos: dict[str, list[np.ndarray]] = {}
    for name, channel, colormap in POLAR_CHANNELS:
        metric_in = _numpy_hw(video[:, channel : channel + 1])  # [T,H,W]
        metric_recon = _numpy_hw(reconstruction[:, channel : channel + 1])  # [T,H,W]
        videos[name] = _channel_panels(
            metric_in,
            metric_recon,
            input_valid_np,
            recon_valid_np,
            colormap=colormap,
        )
    videos["mask"] = _channel_panels(
        input_valid_np.astype(np.float32),
        recon_valid_np.astype(np.float32),
        np.ones_like(input_valid_np),
        np.ones_like(recon_valid_np),
        colormap="gray",
        vmin=0.0,
        vmax=1.0,
        error_on="union",
    )
    return videos


def _channel_panels(
    metric_input: np.ndarray,
    metric_recon: np.ndarray,
    input_valid: np.ndarray,
    recon_valid: np.ndarray,
    *,
    colormap: str,
    vmin: float = -1.0,
    vmax: float = 1.0,
    error_on: str = "input",
) -> list[np.ndarray]:
    """Stack input / recon / abs-error RGB rows for one polar channel."""
    error = np.abs(metric_recon - metric_input)  # [T,H,W]
    if error_on == "union":
        error_valid = input_valid | recon_valid
    else:
        error_valid = input_valid
    occupied_error = error[error_valid]
    max_error = max(float(occupied_error.max()) if occupied_error.size else 1.0, 1e-6)
    panels: list[np.ndarray] = []
    for frame in range(metric_input.shape[0]):
        input_rgb = _polar_rgb(metric_input[frame], input_valid[frame], colormap=colormap, vmin=vmin, vmax=vmax)
        recon_rgb = _polar_rgb(metric_recon[frame], recon_valid[frame], colormap=colormap, vmin=vmin, vmax=vmax)
        error_rgb = np.flipud(_colorize_error(error[frame], error_valid[frame], max_error=max_error))
        panels.append(_vstack_with_gap([input_rgb, recon_rgb, error_rgb]))
    return panels


def bev_canvas_hw(size_px: int) -> tuple[int, int]:
    """Pixel ``(height, width)`` of the forward-only BEV crop.

    ``size_px`` is the forward axis (image height). Width follows the 120 m
    lateral span at the same metres-per-pixel so the roadway is not a sliver.
    """
    if size_px < 8:
        raise ValueError(f"size_px must be >= 8, got {size_px}")
    height = size_px
    width = max(1, int(round(size_px * (2.0 * BEV_LATERAL_M) / BEV_FORWARD_M)))
    return height, width


_MARKER_OFFSET_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _marker_offsets(radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel ``(dv, du)`` offsets of one filled dot of this radius.

    Always filled. A large filled disc does paint over weaker returns behind it, which
    is what ``_BEV_MARKER_MAX_RADIUS_PX`` is kept small for, and what the back-to-front
    paint order in :func:`_paint_markers` limits: the nearer return is drawn last and so
    survives the overlap.
    """
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    cached = _MARKER_OFFSET_CACHE.get(radius)
    if cached is not None:
        return cached
    span = np.arange(-radius, radius + 1)
    dv, du = np.meshgrid(span, span, indexing="ij")
    distance = np.hypot(dv, du)  # [k,k]
    packed = (dv[distance <= radius], du[distance <= radius])
    _MARKER_OFFSET_CACHE[radius] = packed
    return packed


def _marker_radii(
    sizes: np.ndarray,
    *,
    size_px: int,
    size_min: float,
    size_max: float,
) -> np.ndarray:
    """Map normalized magnitudes ``[N]`` to integer marker radii in pixels.

    Interpolated in area rather than in radius: the endpoints are squared, mixed with
    a quadratic weight, and square-rooted back. Mixing the radii directly would make a
    mid-strength return look closer to the strongest one than it is, because area grows
    as the square of what is being interpolated.
    """
    unit = np.clip((sizes - size_min) / max(size_max - size_min, 1e-6), 0.0, 1.0)  # [N]
    low = _BEV_MARKER_MIN_RADIUS_PX**2
    high = _BEV_MARKER_MAX_RADIUS_PX**2
    radius = np.sqrt(low + (high - low) * unit**_BEV_MARKER_AREA_EXPONENT)  # [N]
    radius = radius * (size_px / _DEFAULT_BEV_SIZE_PX)  # [N]
    return np.maximum(np.rint(radius), 0.0).astype(np.int64)  # [N]


def _paint_markers(
    canvas: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    rgb: np.ndarray,
    radii: np.ndarray,
    depth: np.ndarray,
) -> None:
    """Paint one filled dot per return, largest first and farthest first within a size."""
    height_px, width_px = canvas.shape[0], canvas.shape[1]
    # Large markers go down first so a small return landing on a big one stays
    # visible, and within one size the farther return goes down first so the
    # nearer one still wins the pixel.
    order = np.lexsort((-depth, -radii))
    v, u, rgb, radii = v[order], u[order], rgb[order], radii[order]
    for radius in np.unique(radii)[::-1]:
        selected = radii == radius  # [N]
        rows, cols, colors = v[selected], u[selected], rgb[selected]
        for dv, du in zip(*_marker_offsets(int(radius)), strict=True):
            shifted_rows = rows + int(dv)  # [n]
            shifted_cols = cols + int(du)  # [n]
            inside = (
                (shifted_rows >= 0) & (shifted_rows < height_px) & (shifted_cols >= 0) & (shifted_cols < width_px)
            )  # [n]
            canvas[shifted_rows[inside], shifted_cols[inside]] = colors[inside]


def render_bev(
    valid: np.ndarray,
    color_values: np.ndarray,
    *,
    size_values: np.ndarray | None = None,
    size_px: int = _DEFAULT_BEV_SIZE_PX,
    colormap: str = "seismic",
    color_min: float = -1.0,
    color_max: float = 1.0,
    size_min: float = _RCS_SIZE_MIN,
    size_max: float = _RCS_SIZE_MAX,
) -> np.ndarray:
    """Rasterize occupied polar cells to a top-down RGB image.

    Image convention: forward (+x) is up, left (+y) is left, ego sits on the
    bottom edge. The crop is x in ``[0, 100]`` m and y in ``[-60, +60]`` m —
    nothing behind the ego, left +60 m / right -60 m — matching the probe BEV.
    When two cells fall in one pixel, the nearer return wins.

    ``size_values`` scales each marker, and is the normalized RCS plane for
    radar: a strong reflector reads as a larger dot rather than a brighter one,
    which keeps colour free to carry Doppler alone. Without it every occupied
    cell is a single pixel. ``size_min`` / ``size_max`` default to the window real
    RCS actually occupies rather than the channel's full encodable range, so the
    size steps land where the returns are; see ``_RCS_SIZE_WINDOW_DBSM``.
    """
    height_px, width_px = bev_canvas_hw(size_px)
    canvas = np.full((height_px, width_px, 3), _BEV_BACKGROUND_RGB, dtype=np.uint8)  # [H,W,3]
    height = min(GRID.range_bins, valid.shape[0])
    width = min(GRID.azimuth_cols, valid.shape[1])
    occupied = np.asarray(valid[:height, :width], dtype=bool)  # [h,w]
    row, col = np.nonzero(occupied)
    if row.size == 0:
        return canvas
    ranges, azimuths = cell_centres()
    radius = ranges[row]
    angle = azimuths[col]
    x = radius * np.cos(angle)  # [N] forward
    y = radius * np.sin(angle)  # [N] left
    values = np.asarray(color_values[:height, :width], dtype=np.float64)[row, col]  # [N]
    sizes = (
        np.asarray(size_values[:height, :width], dtype=np.float64)[row, col] if size_values is not None else None
    )  # [N]
    in_crop = (x >= 0.0) & (x <= BEV_FORWARD_M) & (y >= -BEV_LATERAL_M) & (y <= BEV_LATERAL_M)
    x, y, values = x[in_crop], y[in_crop], values[in_crop]
    if sizes is not None:
        sizes = sizes[in_crop]  # [N]
    if x.size == 0:
        return canvas
    # x=0 is the bottom row; x=forward_m is the top. Clip so the ego line stays in-frame.
    v = np.clip(((BEV_FORWARD_M - x) / BEV_FORWARD_M * height_px).astype(np.int64), 0, height_px - 1)  # [N]
    u = np.clip(((BEV_LATERAL_M - y) / (2.0 * BEV_LATERAL_M) * width_px).astype(np.int64), 0, width_px - 1)  # [N]
    cell = v * width_px + u
    order = np.lexsort((np.hypot(x, y), cell))
    cell_sorted = cell[order]
    first = np.concatenate(([True], cell_sorted[1:] != cell_sorted[:-1]))
    keep = order[first]
    lut = _colormap_lut(colormap)
    unit = np.clip((values[keep] - color_min) / max(color_max - color_min, 1e-6), 0.0, 1.0)
    rgb = lut[(unit * 255.0 + 0.5).astype(np.int64)]  # [K,3]
    if sizes is None:
        canvas[v[keep], u[keep]] = rgb
        return canvas
    _paint_markers(
        canvas,
        v[keep],
        u[keep],
        rgb,
        _marker_radii(sizes[keep], size_px=size_px, size_min=size_min, size_max=size_max),
        np.hypot(x, y)[keep],
    )
    return canvas


def build_bev_reconstruction_video(
    video: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    drop_prepended_frame: bool = False,
    bev_size_px: int = _DEFAULT_BEV_SIZE_PX,
    colormap: str = "coolwarm",
    validity_threshold: float = DEFAULT_VALIDITY_THRESHOLD,
) -> list[np.ndarray]:
    """Build BEV GIFs with input | recon side-by-side, colored by Doppler phase and sized by RCS."""
    video = _as_sample(video, "video")
    reconstruction = _as_sample(reconstruction, "reconstruction")
    input_valid, recon_valid = _occupancy(video, reconstruction, validity_threshold=validity_threshold)
    phase_in = _phase(video)
    phase_recon = _phase(reconstruction)
    rcs_in = video[:, RADIOMETRIC_B : RADIOMETRIC_B + 1]  # [1,1,T,H,W]
    rcs_recon = reconstruction[:, RADIOMETRIC_B : RADIOMETRIC_B + 1]  # [1,1,T,H,W]
    if drop_prepended_frame:
        input_valid, recon_valid, phase_in, phase_recon, rcs_in, rcs_recon = _drop_prepend(
            input_valid, recon_valid, phase_in, phase_recon, rcs_in, rcs_recon
        )
    input_valid_np = _numpy_hw(input_valid).astype(bool)  # [T,H,W]
    recon_valid_np = _numpy_hw(recon_valid).astype(bool)  # [T,H,W]
    phase_in_np = _numpy_hw(phase_in)  # [T,H,W]
    phase_recon_np = _numpy_hw(phase_recon)  # [T,H,W]
    rcs_in_np = _numpy_hw(rcs_in)  # [T,H,W]
    rcs_recon_np = _numpy_hw(rcs_recon)  # [T,H,W]
    panels: list[np.ndarray] = []
    for frame in range(input_valid_np.shape[0]):
        bev_in = render_bev(
            input_valid_np[frame],
            phase_in_np[frame],
            size_values=rcs_in_np[frame],
            size_px=bev_size_px,
            colormap=colormap,
        )
        bev_rec = render_bev(
            recon_valid_np[frame],
            phase_recon_np[frame],
            size_values=rcs_recon_np[frame],
            size_px=bev_size_px,
            colormap=colormap,
        )
        panels.append(_hstack_with_gap([bev_in, bev_rec]))
    return panels


def wandb_video_array(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Stack RGB frames ``[H,W,3]`` into the ``[T,3,H,W]`` layout W&B expects."""
    stacked = np.stack(list(frames), axis=0)  # [T,H,W,3]
    if stacked.dtype != np.uint8:
        stacked = np.clip(stacked, 0, 255).astype(np.uint8)
    return stacked.transpose(0, 3, 1, 2)  # [T,3,H,W]


def _polar_clip_video(
    values: torch.Tensor,
    valid: torch.Tensor,
    *,
    colormap: str,
    vmin: float,
    vmax: float,
) -> np.ndarray:
    values_np = _numpy_hw(values)  # [T,H,W]
    valid_np = _numpy_hw(valid.to(dtype=torch.float32)).astype(bool)  # [T,H,W]
    frames = [
        _polar_rgb(values_np[frame], valid_np[frame], colormap=colormap, vmin=vmin, vmax=vmax)
        for frame in range(values_np.shape[0])
    ]
    return wandb_video_array(frames)


def render_radar_occupancy_video(clip: torch.Tensor) -> np.ndarray:
    """Colorize occupancy as uint8 polar ``[T,3,H,W]``. Near range is at the bottom."""
    clip = _single_radar_clip(clip, "radar occupancy")
    valid = validity_mask(clip[:, MASK : MASK + 1])  # [1,1,T,H,W]
    return _polar_clip_video(valid.to(dtype=clip.dtype), valid, colormap="gray", vmin=0.0, vmax=1.0)


def render_radar_phase_video(clip: torch.Tensor) -> np.ndarray:
    """Colorize Doppler phase of occupied cells as uint8 polar ``[T,3,H,W]``."""
    clip = _single_radar_clip(clip, "radar phase")
    valid = validity_mask(clip[:, MASK : MASK + 1])  # [1,1,T,H,W]
    return _polar_clip_video(_phase(clip), valid, colormap="coolwarm", vmin=-1.0, vmax=1.0)


def render_radar_bev_video(
    clip: torch.Tensor,
    *,
    doppler_ambiguity: torch.Tensor | None = None,
    size_px: int = _DEFAULT_BEV_SIZE_PX,
    min_snr: float = _BEV_MIN_SNR,
    min_rcs: float = _BEV_MIN_RCS,
) -> np.ndarray:
    """Colorize occupied cells as a forward-only top-down uint8 ``[T,3,H,W]``.

    Colour is radial velocity and marker size is RCS, so the two radiometric facts
    a reader wants from a BEV are on separate visual channels.

    Given ``doppler_ambiguity`` the colour is metric: the phase pair is resolved to
    m/s and mapped over a fixed ``±_DOPPLER_COLOR_WINDOW_MPS``, so a colour means the
    same speed in every frame and every clip. Without it the colour falls back to raw
    phase, which is ordered correctly within a cycle but not comparable across cycles
    whose ambiguity differs; callers that have the ambiguity should pass it.

    A cell is drawn only if the occupancy channel marks it *and* its return clears
    ``min_snr`` and ``min_rcs``, both in normalized units. Occupancy alone is what a
    generated grid is least reliable about: see ``_BEV_MIN_SNR``. Pass ``-1.0`` for
    either to disable that floor and draw everything the mask marks.
    """
    clip = _single_radar_clip(clip, "radar bev")
    valid_np = _numpy_hw(validity_mask(clip[:, MASK : MASK + 1])).astype(bool)  # [T,H,W]
    snr_np = _numpy_hw(clip[:, RADIOMETRIC_A : RADIOMETRIC_A + 1])  # [T,H,W]
    rcs_np = _numpy_hw(clip[:, RADIOMETRIC_B : RADIOMETRIC_B + 1])  # [T,H,W]
    valid_np &= (snr_np >= min_snr) & (rcs_np >= min_rcs)
    if doppler_ambiguity is None:
        color_np = _numpy_hw(_phase(clip))  # [T,H,W]
        color_min, color_max = -1.0, 1.0
    else:
        color_np = _numpy_hw(_radial_velocity(clip, doppler_ambiguity))  # [T,H,W] m/s
        color_min, color_max = -_DOPPLER_COLOR_WINDOW_MPS, _DOPPLER_COLOR_WINDOW_MPS
    frames = [
        render_bev(
            valid_np[frame],
            color_np[frame],
            size_values=rcs_np[frame],
            size_px=size_px,
            color_min=color_min,
            color_max=color_max,
        )
        for frame in range(valid_np.shape[0])
    ]
    return wandb_video_array(frames)
