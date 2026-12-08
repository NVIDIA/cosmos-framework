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

"""Same-scene bird's-eye figures of the real DiT's radar KPI dumps (``*_radar_kpi.npz``): generated vs real.

Every generated scan is drawn against its own real scan: both come from ONE dump (one arm's drawn sample), at the
same scan, decoded with the same true Doppler ambiguity interval ``A`` of that scan. Figures that put several arms
side by side additionally require the arms to show the same physical radar scan: same clip, same absolute radar
scan index, same host timestamp, same ``A`` and, unless explicitly allowed, the same time base.

Why: DiT arms are sampled with different radar time bases. ``host`` arms (V1, V1n, the noise ablations) pick radar
scans by host receive time, ``sensor`` arms (v8) by the radar's own measurement time, so the same clip's dump
index ``t`` is a different real scan in the two (one scan apart), with a different ``A``. Wrapped Doppler is only
comparable under the same ``A``: one static world reads e.g. -10.5 m/s with one scan's ``A`` and +8.7 m/s with the
next scan's. Pairing an arm's generated scan with another arm's real scan at the same ``t`` therefore looks like a
Doppler sign error that does not exist. :class:`ScanPair` and :func:`check_same_scene` refuse such pairs.

Scan identity: clip key, shard url, scan count and ``A`` come from the dump; the time base (``source``), the
absolute radar ``scan_index`` and ``host_timestamp_us`` per scan come from the dump's ego sidecar
(``<dump>.ego.json``, written next to the dump by the ego-sidecar builder of the DiT KPI scoring). A sidecar that
does not describe its dump (``score_dit_radar.sidecar_identity_error``) is refused. A dump without a sidecar still
gives a valid real/generated pair (both from one dump), but cannot be compared across arms (identity unknown).

Drawing: sensor at the origin, 0-120 m ahead (up), +-81 m sideways (left is left); colour = WRAPPED Doppler as the
sensor reports it, a continuous diverging scale over ``[-A/2, A/2)`` of the shown scan (points with no defined
Doppler phase in grey). Captions are wrapped, then shrunk, then truncated so they never leave their panel.

usage:
    python -m cosmos_framework.tools.tokenizer.radar.same_scene_bev \\
        --dump "V1=<dir>/x_radar_kpi.npz" --dump "v8 30k RAW=<dir>/y_radar_kpi.npz" \\
        --scan-index 896755 [--allow-time-base-mismatch] \\
        [--camera frame.jpg --camera-clip <clip key the image was cut from> --camera-frame 31] --out scene.png

A camera image carries no clip identity of its own, so ``--camera`` needs the clip it was taken from
(``--camera-clip``) and its camera frame (``--camera-frame``), both stated by the caller. Neither is ever taken
from the radar dumps: an image of another clip or another frame is refused, not relabelled as the shown scene.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.text import Text

from cosmos_framework.evaluation.tokenizer.radar import sensor_noise as sn
from cosmos_framework.tools.tokenizer.radar import score_dit_radar as sdr

FORWARD_M = 120.0  # drawn reach ahead of the sensor
LATERAL_M = 81.0  # drawn half-width to each side
RANGE_RINGS_M = (40.0, 80.0, 120.0)
DOPPLER_CMAP = "coolwarm_r"  # diverging, as visualize_bev; centre (0 m/s) light grey
NAN_DOPPLER_RGBA = (0.55, 0.55, 0.55, 1.0)  # points whose Doppler phase is undefined
A_TOL_MPS = 1e-3  # true A is stored as float32
TIME_BASES = ("host", "sensor")
EL, SNR, RCS, SIN, COS = range(5)  # channels of a sparse dump row's values


class PairingError(ValueError):
    """Scans that do not show the same radar scan were about to be compared."""


@dataclass(frozen=True)
class ScanIdentity:
    """Which physical radar scan a dump's scan ``t`` is.

    ``time_base`` / ``scan_index`` / ``host_timestamp_us`` are ``None`` when the dump has no ego sidecar.
    """

    dump: str
    clip_key: str
    url: str
    t: int
    n_scans: int
    ambiguity_mps: float
    time_base: str | None
    scan_index: int | None
    host_timestamp_us: int | None
    camera_frame: int | None


@dataclass(frozen=True)
class Scan:
    """One decoded radar scan of a dump row: ``role`` is ``"real"`` or ``"generated"``; ``points`` as
    ``sensor_noise.points_from_cells`` (``doppler_mps`` wrapped into ``[-A/2, A/2)`` with the scan's true ``A``)."""

    role: str
    label: str
    identity: ScanIdentity
    points: dict[str, np.ndarray]

    @property
    def n_points(self) -> int:
        return int(self.points["range_m"].size)


def identity_mismatches(a: ScanIdentity, b: ScanIdentity, *, check_time_base: bool = True) -> list[str]:
    """Reasons ``a`` and ``b`` are not provably the same radar scan (empty when they are)."""
    out = []
    if a.clip_key != b.clip_key:
        out.append(f"clip {a.clip_key} != {b.clip_key}")
    if a.url != b.url:
        out.append(f"shard url {a.url} != {b.url}")
    if check_time_base:
        if a.time_base is None or b.time_base is None:
            out.append("time base unknown (dump without an ego sidecar)")
        elif a.time_base != b.time_base:
            out.append(f"time base {a.time_base} != {b.time_base}")
    if a.scan_index is None or b.scan_index is None:
        out.append("radar scan index unknown (dump without an ego sidecar)")
    elif a.scan_index != b.scan_index:
        out.append(f"radar scan index {a.scan_index} != {b.scan_index} (dump scans t={a.t} / t={b.t})")
    if (
        a.host_timestamp_us is not None
        and b.host_timestamp_us is not None
        and a.host_timestamp_us != b.host_timestamp_us
    ):
        out.append(f"scan host timestamp {a.host_timestamp_us} != {b.host_timestamp_us} us")
    if not abs(a.ambiguity_mps - b.ambiguity_mps) <= A_TOL_MPS:
        out.append(f"Doppler ambiguity A {a.ambiguity_mps:.3f} != {b.ambiguity_mps:.3f} m/s")
    return out


@dataclass(frozen=True)
class ScanPair:
    """One arm's generated scan and its own real scan. Construction refuses any pair that is not the same scan of
    the same dump (so a generated scan can never be drawn against another arm's or another time's real scan)."""

    arm: str
    real: Scan
    generated: Scan

    def __post_init__(self) -> None:
        why = []
        if self.real.role != "real":
            why.append(f"'real' scan has role {self.real.role}")
        if self.generated.role != "generated":
            why.append(f"'generated' scan has role {self.generated.role}")
        if self.real.identity.dump != self.generated.identity.dump:
            why.append(f"real and generated come from different dumps ({self.real.identity.dump} vs "
                       f"{self.generated.identity.dump})")  # fmt: skip
        if self.real.identity.t != self.generated.identity.t:
            why.append(f"dump scan t {self.real.identity.t} != {self.generated.identity.t}")
        why += identity_mismatches(self.real.identity, self.generated.identity, check_time_base=True)
        # a dump without a sidecar has no time base / scan index, but real and generated of one dump scan are one scan
        same_dump_scan = self.real.identity == self.generated.identity
        why = [w for w in why if not (same_dump_scan and "unknown" in w)]
        if why:
            raise PairingError(f"{self.arm}: refusing to pair real and generated scans: " + "; ".join(why))

    @property
    def identity(self) -> ScanIdentity:
        return self.real.identity

    def to_json(self) -> dict[str, Any]:
        """Plain-data panel for HTML / SVG renderers: identity plus ``[x_fwd_m, y_left_m, wrapped_doppler_mps | None]``
        per point of ``real`` and ``generated`` (Doppler wrapped with this scan's ``A``)."""
        a = self.identity.ambiguity_mps

        def rows(points: dict[str, np.ndarray]) -> list[list[float | None]]:
            x, y = bev_xy(points)
            d = wrap_doppler(points["doppler_mps"], a)
            return [[round(float(u), 2), round(float(v), 2), None if not np.isfinite(w) else round(float(w), 3)]
                    for u, v, w in zip(x, y, d)]  # fmt: skip

        return {"arm": self.arm, "generated_label": self.generated.label, "identity": vars(self.identity).copy(),
                "real": rows(self.real.points), "generated": rows(self.generated.points)}  # fmt: skip


# ---- loading ----------------------------------------------------------------------------------------------------------


def _sidecar(path: Path, npz: Any, n_scans: int) -> dict | None:
    side = Path(str(path)[: -len(".npz")] + ".ego.json") if str(path).endswith(".npz") else None
    if side is None or not side.exists():
        return None
    meta = json.loads(side.read_text())
    why = sdr.sidecar_identity_error(meta, npz)
    if why is not None:
        raise PairingError(f"{side}: ego sidecar does not describe this dump: {why}")
    for name in ("scan_index", "host_timestamp_us"):
        if meta.get(name) is not None and len(meta[name]) != n_scans:
            raise PairingError(f"{side}: {len(meta[name])} {name} values != {n_scans} dump scans")
    if meta.get("source") is not None and meta["source"] not in TIME_BASES:
        raise PairingError(f"{side}: unknown time base {meta['source']!r} (expected one of {TIME_BASES})")
    return meta


def scan_identities(dump: str | Path) -> list[ScanIdentity]:
    """Identity of every scan of a dump (no dense rows are read)."""
    path = Path(dump)
    with np.load(path, allow_pickle=False) as npz:
        n_scans = int(npz["shape"][0])
        a = npz["true_a"].astype(np.float64)
        if a.size != n_scans:
            raise PairingError(f"{path}: {a.size} true A values != {n_scans} scans")
        frames = npz["radar_frame_indices"] if "radar_frame_indices" in npz.files else None
        meta = _sidecar(path, npz, n_scans) or {}
        key, url = str(npz["key"]), str(npz["url"]) if "url" in npz.files else ""
    scan_index, host_ts = meta.get("scan_index"), meta.get("host_timestamp_us")
    return [
        ScanIdentity(
            dump=str(path.resolve()),
            clip_key=key,
            url=url,
            t=t,
            n_scans=n_scans,
            ambiguity_mps=float(a[t]),
            time_base=meta.get("source"),
            scan_index=None if scan_index is None else int(scan_index[t]),
            host_timestamp_us=None if host_ts is None else int(host_ts[t]),
            camera_frame=None if frames is None else round(float(frames[t])),
        )
        for t in range(n_scans)
    ]


def _row_points(npz: Any, row: int, t: int, ambiguity: float) -> dict[str, np.ndarray]:
    index = npz[f"row{row}_index"].astype(np.int64)
    keep = index[:, 0] == t
    values = npz[f"row{row}_values"][keep].astype(np.float32)
    r, c = index[keep, 1], index[keep, 2]
    return sn.points_from_cells(r, c, values[:, EL], values[:, RCS], values[:, SIN], values[:, COS], ambiguity,
                                values[:, SNR])  # fmt: skip


def load_scan_pair(
    dump: str | Path, arm: str, *, t: int | None = None, scan_index: int | None = None, generated_row: int = 0
) -> ScanPair:
    """The real scan and generated row ``generated_row`` of one dump at dump scan ``t`` or absolute radar
    ``scan_index`` (exactly one of the two)."""
    if (t is None) == (scan_index is None):
        raise ValueError("give exactly one of t / scan_index")
    path = Path(dump)
    ids = scan_identities(path)
    if scan_index is not None:
        hits = [i for i in ids if i.scan_index == scan_index]
        if not hits:
            known = "no ego sidecar" if ids[0].scan_index is None else f"{ids[0].scan_index}..{ids[-1].scan_index}"
            raise PairingError(f"{arm}: radar scan {scan_index} is not in {path} (scans {known})")
        t = hits[0].t
    if not 0 <= t < len(ids):
        raise ValueError(f"{arm}: t={t} outside the dump's {len(ids)} scans")
    identity = ids[t]
    with np.load(path, allow_pickle=False) as npz:
        labels = [str(v) for v in npz["labels"]]
        roles = sdr.rows_by_role(labels)
        if len(roles["real"]) != 1:
            raise PairingError(f"{path}: expected one real row, found {len(roles['real'])}")
        if not 0 <= generated_row < len(roles["generated"]):
            raise PairingError(f"{path}: no generated row {generated_row} ({len(roles['generated'])} present)")
        real_row, gen_row = roles["real"][0], roles["generated"][generated_row]
        a = identity.ambiguity_mps
        real = Scan("real", labels[real_row], identity, _row_points(npz, real_row, t, a))
        gen = Scan("generated", labels[gen_row], identity, _row_points(npz, gen_row, t, a))
    return ScanPair(arm, real, gen)


def check_same_scene(pairs: Sequence[ScanPair], *, allow_time_base_mismatch: bool = False) -> None:
    """Refuse arms that do not show the same radar scan (clip, absolute scan index, host timestamp, ``A`` and, unless
    ``allow_time_base_mismatch``, time base). Each arm is still drawn against its own real scan."""
    if not pairs:
        raise ValueError("no scan pairs")
    arms = [p.arm for p in pairs]
    if len(set(arms)) != len(arms):
        raise PairingError(f"duplicate arm names {arms}")
    ref = pairs[0]
    errors = []
    for p in pairs[1:]:
        why = identity_mismatches(ref.identity, p.identity, check_time_base=not allow_time_base_mismatch)
        if why:
            errors.append(f"{p.arm} vs {ref.arm}: " + "; ".join(why))
    if errors:
        raise PairingError("arms do not show the same radar scan: " + " | ".join(errors))


def load_same_scene(
    dumps: Mapping[str, str | Path],
    *,
    scan_index: int,
    generated_row: int = 0,
    allow_time_base_mismatch: bool = False,
) -> list[ScanPair]:
    """One :class:`ScanPair` per arm (``{arm: dump}``) at absolute radar scan ``scan_index``, checked to be one scene."""
    pairs = [load_scan_pair(d, arm, scan_index=scan_index, generated_row=generated_row) for arm, d in dumps.items()]
    check_same_scene(pairs, allow_time_base_mismatch=allow_time_base_mismatch)
    return pairs


# ---- drawing ----------------------------------------------------------------------------------------------------------


def wrap_doppler(v: np.ndarray, ambiguity: float) -> np.ndarray:
    """Doppler as the sensor reports it: wrapped into ``[-A/2, A/2)`` (NaN stays NaN)."""
    return sn.wrap(np.asarray(v, np.float64), float(ambiguity))


def doppler_norm(ambiguity: float) -> Normalize:
    return Normalize(vmin=-ambiguity / 2.0, vmax=ambiguity / 2.0)


def doppler_colors(v: np.ndarray, ambiguity: float, cmap: str = DOPPLER_CMAP) -> np.ndarray:
    """``[N, 4]`` RGBA of wrapped Doppler on the continuous diverging scale over ``[-A/2, A/2)``."""
    w = wrap_doppler(v, ambiguity)
    rgba = colormaps[cmap](doppler_norm(ambiguity)(np.nan_to_num(w)))
    rgba = np.atleast_2d(rgba).copy()
    rgba[~np.isfinite(w)] = NAN_DOPPLER_RGBA
    return rgba


def bev_xy(points: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Forward and left offsets (m) of each point on the ground plane (range x cos / sin azimuth; azimuth > 0 is left)."""
    az = np.deg2rad(points["azimuth_deg"])
    return points["range_m"] * np.cos(az), points["range_m"] * np.sin(az)


def draw_bev(ax: Axes, points: dict[str, np.ndarray], ambiguity: float, *, marker_size: float = 4.0) -> None:
    """Bird's-eye scatter of one scan: sensor at the origin, up = forward, left = left, colour = wrapped Doppler."""
    x, y = bev_xy(points)
    inside = (x >= 0) & (x <= FORWARD_M) & (np.abs(y) <= LATERAL_M)
    ax.set_xlim(LATERAL_M, -LATERAL_M)  # +y (left of the sensor) drawn on the left
    ax.set_ylim(0.0, FORWARD_M)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ang = np.deg2rad(np.linspace(-sn.AZIMUTH_MAX_DEG, sn.AZIMUTH_MAX_DEG, 121))
    for r in RANGE_RINGS_M:
        ax.plot(r * np.sin(ang), r * np.cos(ang), color="0.85", lw=0.6, zorder=1)
        ax.text(0.0, r - 1.5, f"{r:.0f} m", color="0.5", fontsize=6, ha="center", va="top", zorder=1)
    for s in (-1.0, 1.0):
        edge = np.deg2rad(s * sn.AZIMUTH_MAX_DEG)
        reach = min(FORWARD_M / np.cos(edge), LATERAL_M / abs(np.sin(edge)))
        ax.plot([0.0, reach * np.sin(edge)], [0.0, reach * np.cos(edge)], color="0.85", lw=0.6, zorder=1)
    ax.scatter(y[inside], x[inside], s=marker_size, c=doppler_colors(points["doppler_mps"][inside], ambiguity),
               linewidths=0, zorder=2)  # fmt: skip
    ax.plot([0.0], [0.0], marker="^", color="black", ms=6, zorder=3, clip_on=False)
    ax.tick_params(labelsize=6, length=2)
    ax.set_xticks([60.0, 30.0, 0.0, -30.0, -60.0])
    ax.set_yticks([0.0, 40.0, 80.0, 120.0])


def _wrap_lines(text: str, width_px: float, measure) -> list[str]:  # noqa: ANN001 - measure: str -> px
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            cand = word if not line else f"{line} {word}"
            if measure(cand) <= width_px:
                line = cand
                continue
            if line:
                lines.append(line)
            line = ""
            while measure(word) > width_px and len(word) > 1:  # a word wider than the panel is broken by character
                k = len(word) - 1
                while k > 1 and measure(word[:k]) > width_px:
                    k -= 1
                lines.append(word[:k])
                word = word[k:]
            line = word
        lines.append(line)
    return lines


def fit_text(
    ax: Axes, text: str, *, max_size: float = 8.0, min_size: float = 5.0, weight: str = "normal", va: str = "top"
) -> Text:
    """Draw ``text`` inside ``ax`` (axis hidden) without overflowing it: word-wrapped to the axes width, shrunk
    down to ``min_size``, and at ``min_size`` truncated with an ellipsis to the lines that fit."""
    ax.set_axis_off()
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    box = ax.get_window_extent(renderer)
    width, height = box.width * 0.98, box.height * 0.98
    probe = Text(0, 0, "", figure=fig, fontweight=weight)

    def measure(s: str, size: float) -> tuple[float, float]:
        probe.set_text(s)
        probe.set_fontsize(size)
        e = probe.get_window_extent(renderer)
        return e.width, e.height

    size = max_size
    while True:
        lines = _wrap_lines(text, width, lambda s, z=size: measure(s, z)[0])
        if measure("\n".join(lines), size)[1] <= height or size <= min_size:
            break
        size = max(min_size, size - 0.5)
    while len(lines) > 1 and measure("\n".join(lines), size)[1] > height:
        lines = lines[:-1]
        last = lines[-1].rstrip()
        while last and measure(last + " ...", size)[0] > width:
            last = last[:-1]
        lines[-1] = last + " ..."
    y = 1.0 if va == "top" else 0.5
    return ax.text(0.0, y, "\n".join(lines), transform=ax.transAxes, fontsize=size, fontweight=weight, ha="left",
                   va=va, wrap=False)  # fmt: skip


@dataclass(frozen=True)
class CameraFrame:
    """A camera image of the shown scene: ``image`` HxWx3 (uint8 or float); ``clip_key`` = the clip the image was
    taken from, as stated by its source (never copied from a radar dump); ``frame_index`` = the clip's camera
    frame, which must be the camera frame of the shown scan in at least one arm's dump."""

    image: np.ndarray
    clip_key: str
    frame_index: int


def default_caption(pair: ScanPair) -> str:
    i = pair.identity
    base = "unknown time base" if i.time_base is None else f"{i.time_base}-time"
    scan = "" if i.scan_index is None else f" · radar scan #{i.scan_index}"
    return (f"{base} · dump scan {i.t + 1} of {i.n_scans}{scan} · A {i.ambiguity_mps:.2f} m/s · "
            f"{pair.real.n_points} real / {pair.generated.n_points} generated points · {pair.generated.label}")  # fmt: skip


def render_same_scene(
    pairs: Sequence[ScanPair],
    *,
    camera: CameraFrame | None = None,
    title: str | None = None,
    captions: Mapping[str, str] | None = None,
    allow_time_base_mismatch: bool = False,
    panel_inches: float = 3.2,
) -> Figure:
    """Figure with one column per arm: the arm's own real scan (top) and its generated scan (bottom), one wrapped
    Doppler colour scale over ``[-A/2, A/2)``, an optional camera frame and a header. Refuses arms that are not
    one scene (:func:`check_same_scene`)."""
    check_same_scene(pairs, allow_time_base_mismatch=allow_time_base_mismatch)
    ref = pairs[0].identity
    if camera is not None:
        if camera.clip_key != ref.clip_key:
            raise PairingError(f"camera frame of clip {camera.clip_key} != shown clip {ref.clip_key}")
        frames = {p.arm: p.identity.camera_frame for p in pairs}
        if camera.frame_index not in frames.values():
            raise PairingError(f"camera frame {camera.frame_index} is not the shown scan's camera frame in any arm "
                               f"({frames})")  # fmt: skip
    a = ref.ambiguity_mps
    n = len(pairs)
    bev_h = panel_inches * FORWARD_M / (2 * LATERAL_M)
    cam_h = min(2.2, 0.45 * panel_inches * n * camera.image.shape[0] / camera.image.shape[1]) if camera else 0.0
    heights = [0.5, cam_h, 0.3, bev_h, bev_h, 0.6]
    fig = Figure(figsize=(panel_inches * n + 0.9, sum(heights) + 0.3), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(len(heights), n + 1, height_ratios=heights, width_ratios=[panel_inches] * n + [0.12],
                          left=0.04, right=0.93, top=0.97, bottom=0.03, hspace=0.12, wspace=0.08)  # fmt: skip
    bases = sorted({str(p.identity.time_base) for p in pairs})
    header = [
        title or "Same radar scan, every arm drawn against its own real scan",
        f"clip {ref.clip_key} · radar scan #{ref.scan_index} · A = {a:.2f} m/s · time base {' / '.join(bases)}",
    ]
    if camera is not None:
        cam_ax = fig.add_subplot(gs[1, :n])
        cam_ax.imshow(camera.image)
        cam_ax.set_axis_off()
        follows = [p.arm for p in pairs if p.identity.camera_frame == camera.frame_index]
        header[1] += f" · camera frame {camera.frame_index} (the shown scan's frame for {', '.join(follows)})"
    fit_text(fig.add_subplot(gs[0, :n]), "\n".join(header), max_size=9.0)
    for k, p in enumerate(pairs):
        fit_text(fig.add_subplot(gs[2, k]), p.arm, max_size=9.0, weight="bold", va="center")
        for row, scan in ((3, p.real), (4, p.generated)):
            ax = fig.add_subplot(gs[row, k])
            draw_bev(ax, scan.points, a)
            ax.text(0.02, 0.98, f"{scan.role} · {scan.n_points} pts", transform=ax.transAxes, fontsize=7,
                    va="top", ha="left", bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1})  # fmt: skip
        cap = default_caption(p)
        extra = (captions or {}).get(p.arm)
        fit_text(fig.add_subplot(gs[5, k]), cap if not extra else f"{extra}\n{cap}", max_size=7.0, min_size=4.5)
    cax = fig.add_subplot(gs[3:5, n])
    bar = fig.colorbar(ScalarMappable(norm=doppler_norm(a), cmap=DOPPLER_CMAP), cax=cax)
    bar.set_label(f"wrapped Doppler (m/s), [-A/2, A/2) = ±{a / 2:.2f}", fontsize=7)
    bar.ax.tick_params(labelsize=6)
    return fig


def _by_arm(items: Sequence[str], flag: str) -> dict[str, str]:
    out = {}
    for item in items:
        arm, sep, value = item.partition("=")
        if not sep or not arm or not value:
            raise SystemExit(f"{flag} expects ARM=VALUE, got {item!r}")
        out[arm] = value
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", action="append", required=True, help="ARM=PATH of a *_radar_kpi.npz (repeatable)")
    pick = ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--scan-index", type=int, help="absolute radar scan index (from the ego sidecars)")
    pick.add_argument("--t", type=int, help="dump scan index of the FIRST arm; other arms use its radar scan")
    ap.add_argument("--generated-row", type=int, default=0)
    ap.add_argument("--allow-time-base-mismatch", action="store_true",
                    help="compare host- and sensor-time arms at the same radar scan (each vs its own real scan)")  # fmt: skip
    ap.add_argument("--camera", type=Path, help="camera image of the scene (jpg / png)")
    ap.add_argument("--camera-clip", help="clip key the camera image was taken from (required with --camera; "
                    "checked against the dumps' clip, never filled in from them)")  # fmt: skip
    ap.add_argument("--camera-frame", type=int, help="its camera frame index in the clip (required with --camera)")
    ap.add_argument("--caption", action="append", default=[], help="ARM=TEXT extra caption line (repeatable)")
    ap.add_argument("--title")
    ap.add_argument("--json", type=Path, help="also write the panels' plain data (ScanPair.to_json) here")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    dumps = _by_arm(args.dump, "--dump")
    scan_index = args.scan_index
    if scan_index is None:
        first = scan_identities(next(iter(dumps.values())))
        if not 0 <= args.t < len(first):
            raise SystemExit(f"--t {args.t} outside the first dump's {len(first)} scans")
        scan_index = first[args.t].scan_index
        if scan_index is None:
            if len(dumps) > 1:
                raise SystemExit("the first dump has no ego sidecar: cannot find the same radar scan in other arms")
            pairs = [load_scan_pair(next(iter(dumps.values())), next(iter(dumps)), t=args.t,
                                    generated_row=args.generated_row)]  # fmt: skip
    if scan_index is not None:
        pairs = load_same_scene(dumps, scan_index=scan_index, generated_row=args.generated_row,
                                allow_time_base_mismatch=args.allow_time_base_mismatch)  # fmt: skip
    camera = None
    if args.camera is None and (args.camera_clip is not None or args.camera_frame is not None):
        raise SystemExit("--camera-clip / --camera-frame describe a --camera image, which is missing")
    if args.camera is not None:
        if not args.camera_clip or args.camera_frame is None:
            raise SystemExit("--camera needs --camera-clip (the clip the image was taken from) and --camera-frame")
        from matplotlib import image as mpimg

        camera = CameraFrame(mpimg.imread(args.camera), args.camera_clip, args.camera_frame)
    fig = render_same_scene(pairs, camera=camera, title=args.title, captions=_by_arm(args.caption, "--caption"),
                            allow_time_base_mismatch=args.allow_time_base_mismatch)  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    if args.json is not None:
        args.json.write_text(json.dumps([p.to_json() for p in pairs]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
