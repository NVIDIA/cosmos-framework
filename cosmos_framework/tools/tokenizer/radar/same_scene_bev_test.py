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

"""Same-scene radar BEV rendering on synthetic ``*_radar_kpi.npz`` dumps with ego sidecars.

The synthetic clip mimics the time-base offset of the real arms: a host-time dump (as V1) starts one radar scan
earlier than a sensor-time dump (as v8) of the same clip, so the same dump scan ``t`` is a different radar scan with
a different Doppler ambiguity ``A``, while the same absolute radar scan holds identical real points in both.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from matplotlib import colormaps
from matplotlib.figure import Figure

from cosmos_framework.evaluation.tokenizer.radar import sensor_noise as sn
from cosmos_framework.tools.tokenizer.radar import dit_sensor_kpis as dsk
from cosmos_framework.tools.tokenizer.radar import same_scene_bev as ssb
from cosmos_framework.tools.tokenizer.radar import score_dit_radar as sdr

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

_KEY = "drive7_100_200"
_URL = "shard/part_000001/000001.tar"
_FIRST_SCAN = 1000  # absolute radar scan index of the host-time dump's first scan
_N_CLIP_SCANS = 20  # radar scans of the synthetic clip
_A = 18.0 + 6.0 * (np.arange(_N_CLIP_SCANS) % 3) / 2.0  # 18 / 21 / 24 m/s cycle, as the sensor's A 3-cycle
_PER_SCAN = 40


def _clip_scans(seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per clip scan: (``[n, 2]`` row/col cells, ``[n, 5]`` normalised channels) with a defined Doppler phase."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(_N_CLIP_SCANS):
        cells = rng.choice(1024 * 1024, _PER_SCAN, replace=False)
        phase = rng.uniform(-np.pi, np.pi, _PER_SCAN)
        values = np.c_[rng.uniform(-1, 1, (_PER_SCAN, 3)), np.sin(phase), np.cos(phase)].astype(np.float16)
        out.append((np.c_[cells // 1024, cells % 1024], values))
    return out


def _sparse(scans: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    index = np.concatenate([np.c_[np.full(len(c), t), c] for t, (c, _) in enumerate(scans)]).astype(np.int16)
    return index, np.concatenate([v for _, v in scans])


def _write(path: Path, *, time_base: str, offset: int, n: int, sidecar: bool = True, a_scale: float = 1.0) -> Path:
    """A dump of clip scans ``offset .. offset + n - 1``; real rows from the clip, generated rows from another seed."""
    real = _clip_scans(seed=1)[offset : offset + n]
    gen = _clip_scans(seed=2 + offset)[:n]
    rows = [_sparse(real), _sparse(real), _sparse(real), _sparse(gen)]
    payload = {
        "labels": np.array(
            ["radar control signal", "real radar", "decoded clean radar tokens", "generated radar (guidance 3.0)"]
        ),  # fmt: skip
        "shape": np.array([n, 1024, 1024], dtype=np.int32),
        "true_a": (_A[offset : offset + n] * a_scale).astype(np.float32),
        "condition_frames": np.arange(0, dtype=np.int32),
        "key": np.array(_KEY),
        "url": np.array(_URL),
        "radar_frame_indices": (np.arange(offset, offset + n) * 2 + (0 if time_base == "sensor" else 1)).astype(
            np.float32
        ),
        "radar_ego_speed": np.full(n, 10.0, dtype=np.float32),
    }
    for i, (index, values) in enumerate(rows):
        payload[f"row{i}_index"], payload[f"row{i}_values"] = index, values
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    if sidecar:
        meta = {"key": _KEY, "url": _URL, "source": time_base,
                "radar_frame_indices": [int(f) for f in payload["radar_frame_indices"]],
                "scan_index": list(range(_FIRST_SCAN + offset, _FIRST_SCAN + offset + n)),
                "host_timestamp_us": [50_000 * (offset + k) for k in range(n)]}  # fmt: skip
        Path(str(path)[:-4] + ".ego.json").write_text(json.dumps(meta))
    return path


@pytest.fixture
def v1_dump(tmp_path: Path) -> Path:
    """Host-time arm (as V1): clip scans 0..16."""
    return _write(tmp_path / "v1" / "Iter000000001" / "s_radar_kpi.npz", time_base="host", offset=0, n=17)


@pytest.fixture
def v8_dump(tmp_path: Path) -> Path:
    """Sensor-time arm (as v8): clip scans 1..19, one radar scan later than the host-time arm at the same ``t``."""
    return _write(tmp_path / "v8" / "Iter000000001" / "s_radar_kpi.npz", time_base="sensor", offset=1, n=19)


def test_a_pair_is_the_dumps_own_real_and_generated_scan(v1_dump: Path) -> None:
    pair = ssb.load_scan_pair(v1_dump, "V1", t=5)
    ident = pair.identity
    assert (ident.clip_key, ident.time_base, ident.scan_index, ident.t) == (_KEY, "host", _FIRST_SCAN + 5, 5)
    assert ident.ambiguity_mps == pytest.approx(_A[5])
    assert pair.real.label == "real radar" and pair.generated.label.startswith("generated")
    # the points are the scorer's own decoding of the dense clip (dit_sensor_kpis.clip_points) at the same A
    sample = sdr.load_sample(v1_dump)
    for scan, row in ((pair.real, sample["real"]), (pair.generated, sample["generated"][0])):
        ref = dsk.clip_points(row, 5, float(sample["a"][5]))
        order = np.lexsort((scan.points["col"], scan.points["row"]))
        ref_order = np.lexsort((ref["col"], ref["row"]))
        for name in ("range_m", "azimuth_deg", "doppler_mps"):
            np.testing.assert_allclose(scan.points[name][order], ref[name][ref_order], rtol=0, atol=1e-6)


def test_the_same_radar_scan_is_found_by_its_scan_index_across_time_bases(v1_dump: Path, v8_dump: Path) -> None:
    v1 = ssb.load_scan_pair(v1_dump, "V1", scan_index=_FIRST_SCAN + 8)
    v8 = ssb.load_scan_pair(v8_dump, "v8", scan_index=_FIRST_SCAN + 8)
    assert (v1.identity.t, v8.identity.t) == (8, 7)
    np.testing.assert_array_equal(v1.real.points["doppler_mps"], v8.real.points["doppler_mps"])
    assert v1.identity.ambiguity_mps == v8.identity.ambiguity_mps


def test_regression_host_time_real_vs_sensor_time_generated_is_refused(v1_dump: Path, v8_dump: Path) -> None:
    """The deck bug: V1's real scan (host time) drawn as the reference of v8's generated scan (sensor time) at the
    same dump scan ``t``: another radar scan with another ``A``, so one static world shows opposite Doppler signs."""
    t = 9
    v1 = ssb.load_scan_pair(v1_dump, "V1", t=t)
    v8 = ssb.load_scan_pair(v8_dump, "v8", t=t)
    # the failure it caused: the same real reflector reads differently wrapped under the two scans' A
    assert v1.identity.ambiguity_mps != pytest.approx(v8.identity.ambiguity_mps)
    with pytest.raises(ssb.PairingError) as err:
        ssb.ScanPair("v8", real=v1.real, generated=v8.generated)
    msg = str(err.value)
    assert "different dumps" in msg and "time base host != sensor" in msg
    assert f"radar scan index {_FIRST_SCAN + t} != {_FIRST_SCAN + t + 1}" in msg and "Doppler ambiguity A" in msg
    # and side by side at the same t, the arms are not one scene either
    with pytest.raises(ssb.PairingError, match="radar scan index"):
        ssb.check_same_scene([v1, v8], allow_time_base_mismatch=True)
    with pytest.raises(ssb.PairingError, match="radar scan index"):
        ssb.render_same_scene([v1, v8], allow_time_base_mismatch=True)


def test_pairs_with_swapped_roles_or_scans_of_one_dump_are_refused(v1_dump: Path) -> None:
    a, b = ssb.load_scan_pair(v1_dump, "V1", t=3), ssb.load_scan_pair(v1_dump, "V1", t=4)
    with pytest.raises(ssb.PairingError, match="dump scan t 3 != 4"):
        ssb.ScanPair("V1", real=a.real, generated=b.generated)
    with pytest.raises(ssb.PairingError, match="role"):
        ssb.ScanPair("V1", real=a.generated, generated=a.real)


def test_time_base_mismatch_is_refused_unless_explicitly_allowed(v1_dump: Path, v8_dump: Path) -> None:
    pairs = [ssb.load_scan_pair(d, arm, scan_index=_FIRST_SCAN + 8) for arm, d in (("V1", v1_dump), ("v8", v8_dump))]
    with pytest.raises(ssb.PairingError, match="time base host != sensor"):
        ssb.check_same_scene(pairs)
    with pytest.raises(ssb.PairingError, match="time base host != sensor"):
        ssb.load_same_scene({"V1": v1_dump, "v8": v8_dump}, scan_index=_FIRST_SCAN + 8)
    ssb.check_same_scene(pairs, allow_time_base_mismatch=True)
    same = ssb.load_same_scene(
        {"V1": v1_dump, "v8": v8_dump}, scan_index=_FIRST_SCAN + 8, allow_time_base_mismatch=True
    )
    assert [p.identity.time_base for p in same] == ["host", "sensor"]


def test_same_time_base_arms_at_the_same_scan_are_one_scene(tmp_path: Path, v8_dump: Path) -> None:
    other = _write(tmp_path / "v8b" / "s_radar_kpi.npz", time_base="sensor", offset=1, n=19)
    pairs = ssb.load_same_scene({"v8": v8_dump, "v8 other": other}, scan_index=_FIRST_SCAN + 4)
    assert {p.identity.t for p in pairs} == {3}


def test_a_different_ambiguity_is_refused(tmp_path: Path, v8_dump: Path) -> None:
    other = _write(tmp_path / "v8b" / "s_radar_kpi.npz", time_base="sensor", offset=1, n=19, a_scale=1.01)
    with pytest.raises(ssb.PairingError, match="Doppler ambiguity A"):
        ssb.load_same_scene({"v8": v8_dump, "v8 other": other}, scan_index=_FIRST_SCAN + 4)


def test_a_different_clip_is_refused(v8_dump: Path) -> None:
    pair = ssb.load_scan_pair(v8_dump, "v8", t=2)
    moved = dataclasses.replace(pair.identity, clip_key="drive8_100_200")
    other = ssb.ScanPair("other", dataclasses.replace(pair.real, identity=moved),
                         dataclasses.replace(pair.generated, identity=moved))  # fmt: skip
    with pytest.raises(ssb.PairingError, match="clip drive7_100_200 != drive8_100_200"):
        ssb.check_same_scene([pair, other])


def test_a_stale_sidecar_is_refused(v8_dump: Path) -> None:
    side = Path(str(v8_dump)[:-4] + ".ego.json")
    meta = json.loads(side.read_text())
    side.write_text(json.dumps({**meta, "key": "drive9_0_1"}))
    with pytest.raises(ssb.PairingError, match="does not describe this dump"):
        ssb.load_scan_pair(v8_dump, "v8", t=0)


def test_a_dump_without_sidecar_pairs_with_itself_but_is_never_compared(tmp_path: Path, v8_dump: Path) -> None:
    bare = _write(tmp_path / "bare" / "s_radar_kpi.npz", time_base="sensor", offset=1, n=19, sidecar=False)
    pair = ssb.load_scan_pair(bare, "bare", t=3)
    assert pair.identity.time_base is None and pair.identity.scan_index is None
    ssb.render_same_scene([pair])  # a single arm vs its own real scan needs no identity
    with pytest.raises(ssb.PairingError, match="unknown"):
        ssb.check_same_scene([ssb.load_scan_pair(v8_dump, "v8", t=3), pair], allow_time_base_mismatch=True)
    with pytest.raises(ssb.PairingError, match="no ego sidecar"):
        ssb.load_scan_pair(bare, "bare", scan_index=_FIRST_SCAN + 4)


@pytest.mark.parametrize("a", [18.0, 21.0, 24.0])
def test_wrapped_doppler_colour_is_continuous_inside_and_wraps_at_half_a(a: float) -> None:
    cmap = colormaps[ssb.DOPPLER_CMAP]
    eps = 1e-3
    v = np.array([-a / 2, -a / 2 + eps, 0.0, a / 2 - eps, a / 2 + eps, a + 1.0, np.nan])
    w = ssb.wrap_doppler(v, a)
    np.testing.assert_allclose(w[:4], v[:4], atol=1e-12)  # the sensor's interval is left as it is
    assert w[4] == pytest.approx(-a / 2 + eps) and w[5] == pytest.approx(1.0)  # beyond +A/2 wraps around
    rgba = ssb.doppler_colors(v, a)
    np.testing.assert_allclose(rgba[0], cmap(0.0))
    np.testing.assert_allclose(rgba[3], cmap(1.0 - eps / a), atol=1e-9)
    np.testing.assert_allclose(rgba[2], cmap(0.5))
    np.testing.assert_allclose(rgba[4], rgba[1])  # A/2 + eps is the same reported Doppler as -A/2 + eps
    np.testing.assert_allclose(rgba[6], ssb.NAN_DOPPLER_RGBA)
    # the extremes of the scale are the two ends of the diverging map, the middle its centre
    assert not np.allclose(rgba[1], rgba[3], atol=0.2)


def test_points_decoded_from_phase_land_on_the_scale_ends_near_plus_minus_pi() -> None:
    a = 20.0
    phase = np.array([np.pi - 1e-4, -np.pi + 1e-4])
    pts = sn.points_from_cells(np.array([10, 10]), np.array([500, 501]), np.zeros(2), np.zeros(2), np.sin(phase),
                               np.cos(phase), a)  # fmt: skip
    np.testing.assert_allclose(pts["doppler_mps"], [a / 2, -a / 2], atol=1e-3)
    rgba = ssb.doppler_colors(pts["doppler_mps"], a)
    cmap = colormaps[ssb.DOPPLER_CMAP]
    np.testing.assert_allclose(rgba[0], cmap(1.0), atol=0.02)
    np.testing.assert_allclose(rgba[1], cmap(0.0), atol=0.02)


def test_bev_geometry_left_is_positive_and_forward_is_up() -> None:
    pts = {"range_m": np.array([50.0, 50.0, 50.0]), "azimuth_deg": np.array([0.0, 30.0, -30.0])}
    x, y = ssb.bev_xy(pts)
    np.testing.assert_allclose(x, [50.0, 50 * np.cos(np.pi / 6), 50 * np.cos(np.pi / 6)])
    np.testing.assert_allclose(y, [0.0, 25.0, -25.0])
    fig = Figure()
    ax = fig.add_subplot()
    ssb.draw_bev(ax, {**pts, "doppler_mps": np.zeros(3)}, 20.0)
    assert ax.get_xlim() == (ssb.LATERAL_M, -ssb.LATERAL_M) and ax.get_ylim() == (0.0, ssb.FORWARD_M)


def _inside(fig: Figure, text, ax) -> bool:  # noqa: ANN001
    r = fig.canvas.get_renderer()
    t, b = text.get_window_extent(r), ax.get_window_extent(r)
    return t.x0 >= b.x0 - 0.5 and t.x1 <= b.x1 + 0.5 and t.y0 >= b.y0 - 0.5 and t.y1 <= b.y1 + 0.5


@pytest.mark.parametrize("words", [5, 60, 2000])
# Budget only (RF-032-4 VTC-262): 60.0 s (timed out) / 19.9 / 16.2 s for its three parameters on a slow pod (junit of
# the failed job) in the shadow CI's job A order, 49.8 / 23.6 / 23.0 s alone on an idle cpu node; Timeout (>60 s) on
# job A of one gaps2 pipeline, a first occurrence after green runs; the lanes' 60 s pytest-timeout is what co-located
# pods cross; the assertions are unchanged.
@pytest.mark.timeout(300)
def test_caption_never_leaves_its_panel(words: int) -> None:
    fig = Figure(figsize=(3, 2), dpi=100)
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.1, 0.1, 0.5, 0.2))
    text = " ".join(f"word{k}" for k in range(words)) + " /a/very/long/unbreakable/path/" + "x" * 200
    artist = ssb.fit_text(ax, text, max_size=9.0, min_size=5.0)
    assert _inside(fig, artist, ax)
    assert artist.get_fontsize() >= 5.0
    if words == 2000:
        assert artist.get_text().endswith("...")


def test_render_same_scene_writes_a_figure(tmp_path: Path, v1_dump: Path, v8_dump: Path) -> None:
    pairs = ssb.load_same_scene(
        {"V1": v1_dump, "v8": v8_dump}, scan_index=_FIRST_SCAN + 8, allow_time_base_mismatch=True
    )
    camera = ssb.CameraFrame(np.zeros((9, 16, 3), np.uint8), _KEY, pairs[1].identity.camera_frame)
    long_caption = "a caption far too long for one line " * 20
    fig = ssb.render_same_scene(pairs, camera=camera, captions={"v8": long_caption}, allow_time_base_mismatch=True)
    out = tmp_path / "scene.png"
    fig.savefig(out)
    assert out.stat().st_size > 10_000
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_transform() == ax.transAxes and not ax.axison:
                assert _inside(fig, text, ax), text.get_text()[:40]
    with pytest.raises(ssb.PairingError, match="camera frame 999"):
        ssb.render_same_scene(pairs, camera=dataclasses.replace(camera, frame_index=999), allow_time_base_mismatch=True)
    with pytest.raises(ssb.PairingError, match="camera frame of clip"):
        ssb.render_same_scene(
            pairs, camera=dataclasses.replace(camera, clip_key="other"), allow_time_base_mismatch=True
        )
    panel = pairs[0].to_json()
    assert panel["identity"]["scan_index"] == _FIRST_SCAN + 8 and len(panel["real"]) == _PER_SCAN
    assert all(abs(d) <= panel["identity"]["ambiguity_mps"] / 2 for _, _, d in panel["real"] if d is not None)


def test_cli_refuses_the_mismatched_time_bases_and_renders_with_the_flag(
    tmp_path: Path, v1_dump: Path, v8_dump: Path
) -> None:
    args = ["--dump", f"V1={v1_dump}", "--dump", f"v8={v8_dump}", "--t", "8", "--out", str(tmp_path / "s.png")]
    with pytest.raises(ssb.PairingError, match="time base"):
        ssb.main(args)
    ssb.main([*args, "--allow-time-base-mismatch", "--json", str(tmp_path / "s.json")])
    data = json.loads((tmp_path / "s.json").read_text())
    assert [d["identity"]["t"] for d in data] == [8, 7]
    assert (tmp_path / "s.png").stat().st_size > 10_000


def test_cli_takes_the_camera_clip_from_the_caller_not_the_radar_dump(
    tmp_path: Path, v1_dump: Path, v8_dump: Path
) -> None:
    from matplotlib import image as mpimg

    image = tmp_path / "frame.png"
    mpimg.imsave(image, np.zeros((9, 16, 3), np.uint8))
    frame = ssb.load_scan_pair(v8_dump, "v8", scan_index=_FIRST_SCAN + 8).identity.camera_frame
    args = ["--dump", f"V1={v1_dump}", "--dump", f"v8={v8_dump}", "--scan-index", str(_FIRST_SCAN + 8),
            "--allow-time-base-mismatch", "--camera", str(image), "--camera-frame", str(frame)]  # fmt: skip
    out = tmp_path / "s.png"
    # an image of another clip at the expected frame number is refused, not labelled as the shown scene
    with pytest.raises(ssb.PairingError, match="camera frame of clip drive8_0_1"):
        ssb.main([*args, "--camera-clip", "drive8_0_1", "--out", str(out)])
    # the clip is never filled in from the dump
    with pytest.raises(SystemExit, match="--camera-clip"):
        ssb.main([*args, "--out", str(out)])
    with pytest.raises(SystemExit, match="missing"):
        ssb.main([*args[:7], "--camera-clip", _KEY, "--out", str(out)])
    assert not out.exists()
    ssb.main([*args, "--camera-clip", _KEY, "--out", str(out)])
    assert out.stat().st_size > 10_000
