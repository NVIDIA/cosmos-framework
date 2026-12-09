# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# -----------------------------------------------------------------------------
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# -----------------------------------------------------------------------------

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.callbacks.tokenizer.radar.visualization import RadarSampleVisualizationCallback
from cosmos_framework.data.tokenizer.radar.grid import (
    COS_PHASE,
    GRID,
    MASK,
    NUM_CHANNELS,
    RADIOMETRIC_A,
    RADIOMETRIC_B,
    SENSOR_KEY,
    SIN_PHASE,
    cell_centres,
)
from cosmos_framework.evaluation.tokenizer.radar.visualize import (
    _BEV_BACKGROUND_RGB,
    _BEV_MIN_RCS,
    _BEV_MIN_SNR,
    _DEFAULT_BEV_SIZE_PX,
    _RCS_SIZE_MAX,
    _RCS_SIZE_MIN,
    BEV_FORWARD_M,
    BEV_LATERAL_M,
    POLAR_CHANNELS,
    _marker_radii,
    _occupancy,
    _phase,
    _radial_velocity,
    bev_canvas_hw,
    build_bev_reconstruction_video,
    build_reconstruction_channel_videos,
    render_bev,
    render_radar_bev_video,
    render_radar_occupancy_video,
    render_radar_phase_video,
    wandb_video_array,
)


def _painted(frame: np.ndarray) -> np.ndarray:
    """Boolean mask of the pixels carrying a return rather than the BEV background.

    Everything here that counts or locates returns goes through this, so the tests keep
    working if the background ever stops being black.
    """
    return (frame != np.asarray(_BEV_BACKGROUND_RGB, dtype=np.uint8)).any(axis=-1)


def _clip(*, occupied: bool = True, recon_logit: float = 8.0) -> tuple[torch.Tensor, torch.Tensor]:
    video = torch.zeros(1, NUM_CHANNELS, 3, 16, 32)
    recon = torch.zeros(1, NUM_CHANNELS, 3, 16, 32)
    if occupied:
        video[0, :MASK, :, 2, 4] = torch.tensor([0.2, -0.4, 0.6, 0.5, -0.5])[:, None]
        video[0, MASK, :, 2, 4] = 1.0
        recon[0, :MASK, :, 2, 4] = torch.tensor([0.25, -0.35, 0.55, 0.4, -0.4])[:, None]
        recon[0, MASK] = -8.0
        recon[0, MASK, :, 2, 4] = recon_logit
    else:
        recon[0, MASK] = -8.0
    return video, recon


@pytest.mark.L0
@pytest.mark.CPU
def test_cell_centres_put_column_zero_on_the_left() -> None:
    ranges, azimuths = cell_centres()
    assert ranges[0] < ranges[-1]
    assert azimuths[0] > 0.0
    assert azimuths[-1] < 0.0


@pytest.mark.L0
@pytest.mark.CPU
def test_polar_videos_stack_input_recon_error_and_drop_the_prepend() -> None:
    video, recon = _clip()
    videos = build_reconstruction_channel_videos(video, recon, drop_prepended_frame=True)

    assert set(videos) == {name for name, _, _ in POLAR_CHANNELS} | {"mask"}
    assert all(len(frames) == 2 for frames in videos.values())
    frame = videos["elevation"][0]
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.shape[1] == 32
    assert frame.shape[0] > 16 * 3
    assert frame.dtype == np.uint8


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_cells_render_black_on_polar_and_bev() -> None:
    video, recon = _clip(occupied=False)
    videos = build_reconstruction_channel_videos(video, recon, drop_prepended_frame=False)
    frame = videos["elevation"][0]
    content = frame[(frame != 255).any(axis=2)]
    assert content.size == 0 or int(content.max()) == 0
    bev = render_bev(np.zeros((16, 32), dtype=bool), np.zeros((16, 32)), size_px=32)
    assert bev.shape == (*bev_canvas_hw(32), 3)
    assert not _painted(bev).any()


@pytest.mark.L0
@pytest.mark.CPU
def test_visualization_honors_validity_threshold() -> None:
    video, reconstruction = _clip(recon_logit=0.0)
    _, keep_at_low_threshold = _occupancy(video, reconstruction, validity_threshold=0.4)
    _, reject_at_high_threshold = _occupancy(video, reconstruction, validity_threshold=0.6)
    assert keep_at_low_threshold[0, 0, 0, 2, 4]
    assert not reject_at_high_threshold[0, 0, 0, 2, 4]


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_puts_occupied_cells_on_a_side_by_side_panel() -> None:
    video, recon = _clip()
    panels = build_bev_reconstruction_video(video, recon, drop_prepended_frame=False, bev_size_px=64)
    height, width = bev_canvas_hw(64)
    assert len(panels) == 3
    assert panels[0].shape[0] == height
    assert panels[0].shape[1] > width
    painted = np.argwhere(_painted(panels[0][:, :width]))
    assert painted.size > 0


@pytest.mark.L0
@pytest.mark.CPU
def test_wandb_layout_is_time_channel_height_width() -> None:
    frames = [np.zeros((8, 12, 3), dtype=np.uint8), np.ones((8, 12, 3), dtype=np.uint8)]
    array = wandb_video_array(frames)
    assert array.shape == (2, 3, 8, 12)


@pytest.mark.L0
@pytest.mark.CPU
def test_callback_logs_polar_and_bev_when_wandb_is_active(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[dict[str, object]] = []

    class _Video:
        def __init__(self, array: np.ndarray, fps: float, format: str) -> None:
            del format
            self.array = array
            self.fps = fps

    monkeypatch.setattr(
        "cosmos_framework.callbacks.tokenizer.radar.visualization.distributed.is_rank0",
        lambda: True,
    )
    monkeypatch.setattr(
        "cosmos_framework.callbacks.tokenizer.radar.visualization._HAS_WANDB",
        True,
    )
    fake_wandb = SimpleNamespace(run=object(), Video=_Video, log=lambda payload, step: logged.append(payload))
    monkeypatch.setattr("cosmos_framework.callbacks.tokenizer.radar.visualization.wandb", fake_wandb)

    video, recon = _clip()
    callback = RadarSampleVisualizationCallback(vis_interval=10, bev_size_px=32)
    output = {"inputs": video, "reconstructions": recon}
    data = {"modality": ["radar"]}
    # As the trainer calls them: batch end with the pre-step count, step end with the count after the step.
    callback.on_training_step_batch_end(None, data, output, loss=torch.zeros(()), iteration=9)
    callback.on_training_step_end(None, data, output, loss=torch.zeros(()), iteration=10)

    assert len(logged) == 1
    keys = set(logged[0])
    assert f"vis/{SENSOR_KEY}_radar_geometric_elevation" in keys
    assert f"vis/{SENSOR_KEY}_radar_radiometric_snr" in keys
    assert f"vis/{SENSOR_KEY}_radar_radiometric_rcs" in keys
    assert f"vis/{SENSOR_KEY}_radar_occupancy_mask" in keys
    assert f"vis/{SENSOR_KEY}_radar_bev" in keys
    assert f"vis/{SENSOR_KEY}_radar_kinematic_radial_velocity_sin_phase" in keys


@pytest.mark.L0
@pytest.mark.CPU
def test_sample_radar_videos_colorize_occupancy_phase_and_bev() -> None:
    video, _ = _clip()
    occupancy = render_radar_occupancy_video(video[0])
    phase = render_radar_phase_video(video)
    bev = render_radar_bev_video(video, size_px=32)
    height, width = bev_canvas_hw(32)

    assert occupancy.shape == (3, 3, 16, 32)
    assert phase.shape == (3, 3, 16, 32)
    assert bev.shape == (3, 3, height, width)
    assert occupancy.dtype == np.uint8
    assert int(occupancy.max()) > 0
    assert int(phase.max()) > 0
    assert int(bev.max()) > 0


@pytest.mark.L0
@pytest.mark.CPU
def test_empty_sample_radar_videos_stay_black() -> None:
    video, _ = _clip(occupied=False)
    occupancy = render_radar_occupancy_video(video)
    phase = render_radar_phase_video(video)
    bev = render_radar_bev_video(video, size_px=32)

    assert int(occupancy.max()) == 0
    assert int(phase.max()) == 0
    assert not _painted(bev.transpose(0, 2, 3, 1)).any()


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_drops_behind_ego_and_beyond_sixty_metre_lateral() -> None:
    """The canvas is forward-only and ±60 m wide; the far-left FOV edge is cropped."""
    ranges, azimuths = cell_centres()
    valid = np.zeros((GRID.range_bins, GRID.azimuth_cols), dtype=bool)
    values = np.zeros_like(valid, dtype=np.float64)

    far_left = 0
    far_range = GRID.range_bins - 1
    y_far_left = float(ranges[far_range] * np.sin(azimuths[far_left]))
    x_far_left = float(ranges[far_range] * np.cos(azimuths[far_left]))
    assert y_far_left > BEV_LATERAL_M
    assert x_far_left > 0.0
    valid[far_range, far_left] = True
    values[far_range, far_left] = 1.0

    ahead = GRID.azimuth_cols // 2
    mid_range = _range_bin_at(BEV_FORWARD_M / 2.0)
    y_ahead = float(ranges[mid_range] * np.sin(azimuths[ahead]))
    x_ahead = float(ranges[mid_range] * np.cos(azimuths[ahead]))
    assert abs(y_ahead) < BEV_LATERAL_M
    assert 0.0 < x_ahead < BEV_FORWARD_M
    valid[mid_range, ahead] = True
    values[mid_range, ahead] = 0.5

    size_px = 64
    bev = render_bev(valid, values, size_px=size_px)
    height, width = bev_canvas_hw(size_px)
    assert bev.shape == (height, width, 3)
    # Square metres-per-pixel over a 100 m x 120 m crop, so the plot is wider than tall.
    assert width > height
    assert _painted(bev).any()
    assert not _painted(bev)[:, 0].any()

    painted = np.argwhere(_painted(bev))
    # Mid-range ahead sits near the vertical centre, not on the ego's bottom row.
    assert 8 <= int(painted[:, 0].mean()) <= height - 8
    assert abs(int(painted[:, 1].mean()) - width // 2) <= 2


def _range_bin_at(metres: float) -> int:
    """Index of the range bin whose centre is nearest ``metres``."""
    ranges, _ = cell_centres()
    return int(np.argmin(np.abs(ranges - metres)))


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_drops_returns_past_the_hundred_metre_plot_range() -> None:
    """The grid reaches 256 m but the plot stops at 100 m, so a far return is not drawn.

    Straight ahead at both ranges, so only the range cap can separate them: if the plot
    still spanned the grid, the far cell would paint the same column nearer the top.
    """
    ranges, _ = cell_centres()
    assert ranges[-1] > BEV_FORWARD_M, "grid should outrange the plot for this to mean anything"
    ahead = GRID.azimuth_cols // 2

    near = np.zeros((GRID.range_bins, GRID.azimuth_cols), dtype=bool)
    near[_range_bin_at(BEV_FORWARD_M / 2.0), ahead] = True
    far = np.zeros_like(near)
    far[_range_bin_at(BEV_FORWARD_M * 1.5), ahead] = True
    values = np.ones((GRID.range_bins, GRID.azimuth_cols), dtype=np.float64)

    assert _painted(render_bev(near, values, size_px=64)).any()
    assert not _painted(render_bev(far, values, size_px=64)).any()


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_marker_grows_with_rcs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A strong reflector paints more pixels than a weak one at the same range."""
    monkeypatch.setattr(
        "cosmos_framework.evaluation.tokenizer.radar.visualize.cell_centres",
        lambda: (np.array([100.0, 100.0]), np.radians(np.array([20.0, -20.0]))),
    )
    valid = np.ones((2, 2), dtype=bool)
    phase = np.zeros((2, 2))
    # Column 0 is the left detection, column 1 the right one; only RCS differs.
    rcs = np.stack([np.array([1.0, -1.0]), np.array([1.0, -1.0])])

    sized = render_bev(valid, phase, size_values=rcs, size_px=_DEFAULT_BEV_SIZE_PX)
    _, width = bev_canvas_hw(_DEFAULT_BEV_SIZE_PX)
    painted = _painted(sized)
    strong = int(painted[:, : width // 2].sum())
    weak = int(painted[:, width // 2 :].sum())
    assert strong > weak
    # The weakest return is still a dot, not a speck: a single pixel disappears against
    # the background, which is what made a whole scan look like a handful of returns.
    assert weak > 1

    # Without RCS there is nothing to size by, so every cell is one pixel.
    unsized = render_bev(valid, phase, size_px=_DEFAULT_BEV_SIZE_PX)
    assert int(_painted(unsized).sum()) == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_marker_is_a_filled_dot_at_every_size() -> None:
    """Every marker is solid, and a stronger return is a strictly bigger solid dot.

    Asserted at both ends of the RCS span because an earlier version drew the large
    markers as hollow rings, to stop them covering weaker returns behind them. That
    reads as two different symbols rather than one size channel; the occlusion is
    handled by the radius ceiling and the back-to-front paint order instead.
    """
    valid = np.zeros((GRID.range_bins, GRID.azimuth_cols), dtype=bool)
    phase = np.zeros_like(valid, dtype=np.float64)
    valid[_range_bin_at(BEV_FORWARD_M / 2.0), GRID.azimuth_cols // 2] = True

    def painted_marker(unit_rcs: float) -> tuple[np.ndarray, int, int]:
        # Interpolated across the default size window, so this picks a fraction of the
        # radius span without assuming what that window is.
        rcs = np.full(valid.shape, _RCS_SIZE_MIN + unit_rcs * (_RCS_SIZE_MAX - _RCS_SIZE_MIN))
        painted = _painted(render_bev(valid, phase, size_values=rcs, size_px=_DEFAULT_BEV_SIZE_PX))
        rows, cols = np.nonzero(painted)
        # Both shapes are symmetric about the centre, so the painted mean recovers it.
        return painted, int(round(rows.mean())), int(round(cols.mean()))

    largest, centre_v, centre_u = painted_marker(1.0)  # max RCS -> the largest radius
    assert largest[centre_v, centre_u], "the largest marker is filled, not an outline"
    # Solid: every pixel within the radius is painted, so the count matches the disc's
    # area rather than just its rim.
    rows, cols = np.nonzero(largest)
    radius = np.hypot(rows - centre_v, cols - centre_u).max()
    inside = np.hypot(*np.mgrid[: largest.shape[0], : largest.shape[1]] - np.array([[[centre_v]], [[centre_u]]]))
    assert int(largest.sum()) == int((inside <= radius).sum())

    smaller, centre_v, centre_u = painted_marker(0.2)
    assert smaller[centre_v, centre_u], "and so is a weak return"
    assert int(smaller.sum()) < int(largest.sum()), "with RCS still carried by the size"


@pytest.mark.L0
@pytest.mark.CPU
def test_radial_velocity_resolves_phase_against_the_cycle_ambiguity() -> None:
    """A full half-turn of phase is half the ambiguity interval, in m/s.

    The ambiguity is per scan and varies between them -- measured at 18.00 to 25.98
    m/s over 38 clips -- so the same phase has to decode to different speeds in
    different frames. That is the whole reason it cannot be folded into a constant.
    """
    frames = 2
    clip = torch.zeros((1, NUM_CHANNELS, frames, 4, 4))
    clip[:, SIN_PHASE] = 0.0
    clip[:, COS_PHASE] = -1.0  # atan2(0, -1) = pi, so the phase coordinate is +1
    ambiguity = torch.tensor([18.0, 25.98])

    velocity = _radial_velocity(clip, ambiguity)

    torch.testing.assert_close(velocity[0, 0, 0], torch.full((4, 4), 9.0))
    torch.testing.assert_close(velocity[0, 0, 1], torch.full((4, 4), 12.99))

    with pytest.raises(ValueError, match="doppler_ambiguity has 3 entries for 2 frames"):
        _radial_velocity(clip, torch.tensor([18.0, 20.0, 22.0]))


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_colour_tracks_speed_not_cycle_when_ambiguity_is_given() -> None:
    """Equal phase in two cycles is two speeds, so it must not be one colour.

    Without the ambiguity the renderer can only show phase, and phase is a fraction
    of an interval that changes scan to scan. Passing it makes the colour metric, so
    the same colour is the same m/s in every frame and clip.
    """
    frames = 2
    clip = torch.zeros((1, NUM_CHANNELS, frames, GRID.range_bins, GRID.azimuth_cols))
    clip[:, MASK, :, _range_bin_at(BEV_FORWARD_M / 2.0), GRID.azimuth_cols // 2] = 1.0
    clip[:, SIN_PHASE] = 0.6
    clip[:, COS_PHASE] = 0.8  # identical phase in both frames
    ambiguity = torch.tensor([18.0, 25.98])  # but different intervals

    with_ambiguity = render_radar_bev_video(clip, doppler_ambiguity=ambiguity, size_px=_DEFAULT_BEV_SIZE_PX)
    on_phase_only = render_radar_bev_video(clip, size_px=_DEFAULT_BEV_SIZE_PX)

    def colours(video: np.ndarray, frame: int) -> set[tuple[int, ...]]:
        rgb = np.transpose(video[frame], (1, 2, 0))
        return {tuple(int(c) for c in rgb[row, col]) for row, col in np.argwhere(_painted(rgb))}

    assert colours(with_ambiguity, 0) != colours(with_ambiguity, 1), "different speeds, different colours"
    assert colours(on_phase_only, 0) == colours(on_phase_only, 1), "phase alone cannot tell them apart"


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_marker_spans_many_sizes_across_the_rcs_window() -> None:
    """Size has to resolve RCS into more than a couple of steps to carry anything.

    The radius is rounded to whole pixels, so the span and the window together decide
    how many sizes exist. An earlier 1.5-3.7 px radius over the channel's full [-1, 1]
    left three reachable radii and, on measured clips, drew 70% of returns at 2 px and
    the rest at 3 px. Both halves matter, so this walks the real window and counts the
    distinct sizes that come out of it.

    Four is the floor rather than the six the 1-6 px span reached: that span read as
    blobs at preview scale and was narrowed to 1-4 px. Four still clears the collapse
    this guards against, where size stops carrying RCS at all.
    """
    window = np.linspace(_RCS_SIZE_MIN, _RCS_SIZE_MAX, 256)
    radii = _marker_radii(window, size_px=_DEFAULT_BEV_SIZE_PX, size_min=_RCS_SIZE_MIN, size_max=_RCS_SIZE_MAX)

    assert len(np.unique(radii)) >= 4, f"only {len(np.unique(radii))} marker sizes across the RCS window"
    assert radii.min() >= 1, "the weakest return is still a dot"
    assert np.all(np.diff(radii) >= 0), "size rises monotonically with RCS"

    # The window is the one real returns occupy, not the encodable range: pooled over
    # generated clips, RCS runs about -24 to +23 dBsm inside an envelope of -50 to +50.
    assert (_RCS_SIZE_MIN, _RCS_SIZE_MAX) != (-1.0, 1.0)
    assert _RCS_SIZE_MAX - _RCS_SIZE_MIN < 1.0


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_marker_radius_scales_with_the_canvas() -> None:
    """The same RCS covers the same fraction of a small and a large canvas."""
    valid = np.zeros((GRID.range_bins, GRID.azimuth_cols), dtype=bool)
    phase = np.zeros_like(valid, dtype=np.float64)
    rcs = np.full(valid.shape, 1.0)
    # Mid-plot rather than mid-grid: the grid's centre bin is 128 m, past the plot's cap.
    valid[_range_bin_at(BEV_FORWARD_M / 2.0), GRID.azimuth_cols // 2] = True

    small = render_bev(valid, phase, size_values=rcs, size_px=_DEFAULT_BEV_SIZE_PX)
    large = render_bev(valid, phase, size_values=rcs, size_px=2 * _DEFAULT_BEV_SIZE_PX)
    small_px = int(_painted(small).sum())
    large_px = int(_painted(large).sum())
    assert small_px > 1
    assert large_px > small_px


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_keeps_doppler_on_colour_when_rcs_sets_the_size() -> None:
    """Two detections with equal RCS and opposite Doppler render different colours."""
    valid = np.zeros((GRID.range_bins, GRID.azimuth_cols), dtype=bool)
    phase = np.zeros_like(valid, dtype=np.float64)
    rcs = np.zeros_like(valid, dtype=np.float64)
    # Mid-plot rather than mid-grid: the grid's centre bin is 128 m, past the plot's cap.
    plotted_row = _range_bin_at(BEV_FORWARD_M / 2.0)
    approaching = (plotted_row, GRID.azimuth_cols // 2 - 200)
    receding = (plotted_row, GRID.azimuth_cols // 2 + 200)
    for cell, doppler in ((approaching, -1.0), (receding, 1.0)):
        valid[cell] = True
        phase[cell] = doppler

    bev = render_bev(valid, phase, size_values=rcs, size_px=_DEFAULT_BEV_SIZE_PX)
    painted = np.argwhere(_painted(bev))
    colours = {tuple(int(channel) for channel in bev[row, col]) for row, col in painted}
    assert len(colours) == 2


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_does_not_paint_cells_behind_ego(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "cosmos_framework.evaluation.tokenizer.radar.visualize.cell_centres",
        lambda: (np.array([20.0, 40.0]), np.array([np.pi, 0.0])),
    )
    valid = np.ones((2, 2), dtype=bool)
    values = np.ones((2, 2))
    bev = render_bev(valid, values, size_px=32)
    height, width = bev_canvas_hw(32)
    assert bev.shape == (height, width, 3)
    assert _painted(bev).any()
    painted = np.argwhere(_painted(bev))
    # Behind (az=π, x<0) is dropped; only the forward column (az=0) remains.
    assert set(np.unique(painted[:, 1]).tolist()) <= {width // 2 - 1, width // 2, width // 2 + 1}


@pytest.mark.L0
@pytest.mark.CPU
def test_bev_drops_occupied_cells_below_the_detection_floor() -> None:
    """Occupancy alone does not draw a cell; the return has to clear the sensor floor.

    A generated grid can mark a cell occupied and then give it a return weaker than the
    sensor could have reported, which is not a detection the radar could have made.
    """

    def painted_cells(*, snr: float, rcs: float) -> int:
        clip = torch.zeros(1, NUM_CHANNELS, 1, 16, 32)
        clip[0, MASK, :, 2, 4] = 1.0
        clip[0, RADIOMETRIC_A, :, 2, 4] = snr
        clip[0, RADIOMETRIC_B, :, 2, 4] = rcs
        bev = render_radar_bev_video(clip, size_px=32)
        return int(_painted(bev.transpose(0, 2, 3, 1)).sum())

    assert painted_cells(snr=0.0, rcs=0.0) > 0, "a strong return is drawn"
    assert painted_cells(snr=0.0, rcs=_BEV_MIN_RCS - 0.01) == 0, "a sub-floor RCS is not"
    assert painted_cells(snr=_BEV_MIN_SNR - 0.01, rcs=0.0) == 0, "a sub-floor SNR is not"
    # Exactly at the floor still counts: the bound is inclusive.
    assert painted_cells(snr=_BEV_MIN_SNR, rcs=_BEV_MIN_RCS) > 0

    # The floors are the sensor's own, so a clip rasterized from real detections keeps
    # every cell: the encodable range bottoms out at the SNR floor by construction.
    assert _BEV_MIN_SNR == -1.0
    assert -1.0 < _BEV_MIN_RCS < 0.0


@pytest.mark.L0
@pytest.mark.CPU
def test_a_bf16_clip_renders_exactly_as_its_fp32_upcast() -> None:
    """The pipeline keeps raw radar in the loader's bf16; the radar views must draw what the fp32 upcast drew.

    The phase is the one value computed from the clip rather than read from it, so it is taken in fp32 whatever the
    clip's dtype; every other channel is converted to fp32 on its way to numpy.
    """
    frames = 3
    generator = torch.Generator().manual_seed(0)
    clip = torch.zeros((1, NUM_CHANNELS, frames, GRID.range_bins, GRID.azimuth_cols))
    clip[:, :MASK] = torch.rand(clip[:, :MASK].shape, generator=generator) * 2 - 1
    clip[:, MASK] = (torch.rand(clip[:, MASK].shape, generator=generator) < 0.05).float()
    bf16 = clip.to(torch.bfloat16)
    upcast = bf16.float()  # what the pipeline used to hand the views
    ambiguity = torch.tensor([18.0, 22.0, 25.98])

    assert torch.equal(_phase(bf16), _phase(upcast)) and _phase(bf16).dtype == torch.float32
    np.testing.assert_array_equal(render_radar_phase_video(bf16), render_radar_phase_video(upcast))
    np.testing.assert_array_equal(render_radar_occupancy_video(bf16), render_radar_occupancy_video(upcast))
    np.testing.assert_array_equal(
        render_radar_bev_video(bf16, doppler_ambiguity=ambiguity, size_px=64),
        render_radar_bev_video(upcast, doppler_ambiguity=ambiguity, size_px=64),
    )
