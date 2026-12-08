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

"""RangedClipTar returns exactly the member bytes tarfile extracts, reading a small part of the clip."""

from __future__ import annotations

import io
import json
import random
import tarfile
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.data.tokenizer.radar.grid import NUM_CHANNELS, SENSOR_KEY
from cosmos_framework.data.tokenizer.radar.preprocessing import (
    count_scans,
    load_prepared_radar_video,
    load_radar_bev_manifest,
)
from cosmos_framework.data.tokenizer.radar.ranged_clip_tar import (
    RadarAssetReadError,
    RangedClipTar,
)


def _scan_npz(rng: np.random.Generator, cells: int, *, range_bins: int = 64, azimuth_cols: int = 64) -> bytes:
    """A scan member whose compressed size grows with its occupied cell count, as in the processed clips."""
    output = io.BytesIO()
    values = rng.standard_normal((cells, NUM_CHANNELS)).astype(np.float16)
    flat = rng.choice(range_bins * azimuth_cols, size=cells, replace=False)
    np.savez_compressed(
        output,
        range_bins=np.asarray(range_bins, dtype=np.int32),
        azimuth_cols=np.asarray(azimuth_cols, dtype=np.int32),
        radar_row=(flat // azimuth_cols).astype(np.int32),
        radar_col=(flat % azimuth_cols).astype(np.int32),
        radar_values=values,
        map_row=(flat // azimuth_cols).astype(np.int32),
        map_col=(flat % azimuth_cols).astype(np.int32),
        map_values=values,
    )
    return output.getvalue()


def _clip(
    n_scans: int = 120,
    *,
    seed: int = 0,
    cells_in_manifest: bool = True,
    shuffle_members: bool = False,
    bad_hint: Any = None,
) -> bytes:
    rng = np.random.default_rng(seed)
    output = io.BytesIO()
    scans = []
    members = []
    for i in range(n_scans):
        cells = int(rng.integers(5, 3000))
        name = f"scan_{370000 + i}.npz"
        members.append((name, _scan_npz(rng, cells)))
        scans.append(
            {
                "file": name,
                "scan_index": 370000 + i,
                "doppler_ambiguity": 20.0 + i * 0.01,
                "radar_cells": (bad_hint if i % 3 == 0 else cells)
                if bad_hint is not None
                else (cells if cells_in_manifest else 1),
                "map_cells": 0,
            }
        )
    if shuffle_members:
        random.Random(seed).shuffle(members)
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        manifest = json.dumps({"sensor": SENSOR_KEY, "scans": scans}).encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    return output.getvalue()


def _ranged(clip: bytes) -> RangedClipTar:
    def fetch(start: int, size: int) -> bytes:
        return clip[start : start + size]

    return RangedClipTar(length=len(clip), fetch=fetch, label="test")


def _full_members(clip: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(clip)) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers()}


@pytest.mark.L0
@pytest.mark.CPU
def test_every_window_reads_the_same_bytes_as_tarfile_and_far_less_of_the_clip() -> None:
    clip = _clip()
    full = _full_members(clip)
    names = [s["file"] for s in json.loads(full["manifest.json"])["scans"]]
    fetched = []
    for start in range(0, len(names) - 8 + 1, 7):
        ranged = _ranged(clip)
        assert ranged.manifest() == json.loads(full["manifest.json"])
        window = names[start : start + 8]
        assert ranged.read_many(window) == [full[n] for n in window]
        assert ranged.stats.fallback_reason is None
        assert ranged.stats.requests <= 1 + 6 + 3  # tail + probes + span (+ extensions)
        fetched.append(ranged.stats.bytes_fetched)
    assert max(fetched) < len(clip) / 3


@pytest.mark.L0
@pytest.mark.CPU
def test_misleading_cell_counts_still_find_the_scan_or_fall_back_with_identical_bytes() -> None:
    clip = _clip(cells_in_manifest=False, seed=3)
    full = _full_members(clip)
    names = [s["file"] for s in json.loads(full["manifest.json"])["scans"]]
    for start in (0, 50, len(names) - 8):
        ranged = _ranged(clip)
        assert ranged.read_many(names[start : start + 8]) == [full[n] for n in names[start : start + 8]]


@pytest.mark.L0
@pytest.mark.CPU
def test_member_order_different_from_manifest_falls_back_to_the_whole_clip() -> None:
    clip = _clip(n_scans=40, shuffle_members=True, seed=5)
    full = _full_members(clip)
    names = [s["file"] for s in json.loads(full["manifest.json"])["scans"]]
    ranged = _ranged(clip)
    assert ranged.read_many(names[10:18]) == [full[n] for n in names[10:18]]
    assert ranged.stats.fallback_reason is not None


@pytest.mark.L0
@pytest.mark.CPU
def test_decoded_video_is_bit_identical_to_the_whole_clip_path() -> None:
    clip = _clip(n_scans=60, seed=7)
    assert count_scans(_ranged(clip)) == count_scans(clip) == 60
    assert load_radar_bev_manifest(_ranged(clip)) == load_radar_bev_manifest(clip)
    for modality in ("radar", "map"):
        for start in (0, 17, 52):
            a = load_prepared_radar_video(clip, modality=modality, start_index=start)
            b = load_prepared_radar_video(_ranged(clip), modality=modality, start_index=start)
            assert torch.equal(a[0], b[0]) and a[1] == b[1] and torch.equal(a[2], b[2])


@pytest.mark.L0
@pytest.mark.CPU
def test_a_failed_range_read_raises_the_read_error() -> None:
    clip = _clip(n_scans=20)

    def broken(start: int, size: int) -> bytes:
        raise TimeoutError("object store timeout")

    with pytest.raises(RadarAssetReadError):
        RangedClipTar(length=len(clip), fetch=broken).manifest()

    def short(start: int, size: int) -> bytes:
        return clip[start : start + size - 1]

    with pytest.raises(RadarAssetReadError):
        RangedClipTar(length=len(clip), fetch=short).manifest()


@pytest.mark.L0
@pytest.mark.CPU
def test_local_file_fetch_reads_a_clip_inside_a_larger_file(tmp_path) -> None:
    clip = _clip(n_scans=30, seed=9)
    path = tmp_path / "shard.tar"
    path.write_bytes(b"x" * 4096 + clip + b"y" * 512)

    def fetch(start: int, size: int) -> bytes:  # clip-relative offsets inside the shard file
        with open(path, "rb") as source:
            source.seek(4096 + start)
            return source.read(size)

    ranged = RangedClipTar(length=len(clip), fetch=fetch)
    full = _full_members(clip)
    names = [s["file"] for s in ranged.manifest()["scans"]]
    assert ranged.read_many(names[3:11]) == [full[n] for n in names[3:11]]


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("bad_hint", ["many", float("nan"), -5, "null", 1e308, "huge"])
def test_unusable_cell_count_hints_do_not_drop_a_readable_clip(bad_hint: Any) -> None:
    """The cell counts only place the first probe: a null, non-numeric or negative one must not make the ranged
    reader fail on a clip the whole-clip path decodes."""
    clip = _clip(n_scans=30, seed=13, bad_hint=None if bad_hint in ("null", "huge") else bad_hint)
    if bad_hint == "null":  # JSON null in the manifest
        clip = _clip(n_scans=30, seed=13, bad_hint="__null__").replace(b'"__null__"', b"null      ")
    if bad_hint == "huge":  # a JSON integer beyond float range (10**400)
        clip = _clip(n_scans=30, seed=13, bad_hint="_" * 401).replace(
            b'"' + b"_" * 401 + b'"', b"1" + b"0" * 400 + b"  "
        )
    full = _full_members(clip)
    ranged = _ranged(clip)
    names = [s["file"] for s in ranged.manifest()["scans"]]
    assert ranged.read_many(names[10:18]) == [full[n] for n in names[10:18]]


@pytest.mark.L0
@pytest.mark.CPU
def test_compressed_clip_falls_back_and_still_decodes_like_the_whole_clip_path() -> None:
    import gzip

    clip = gzip.compress(_clip(n_scans=20, seed=11))
    assert load_radar_bev_manifest(clip) == load_radar_bev_manifest(_ranged(clip))
    a = load_prepared_radar_video(clip, start_index=4)
    ranged = _ranged(clip)
    b = load_prepared_radar_video(ranged, start_index=4)
    assert torch.equal(a[0], b[0]) and a[1] == b[1]
    assert ranged.stats.fallback_reason is not None


@pytest.mark.L0
@pytest.mark.CPU
def test_duplicate_scan_name_uses_the_last_copy_like_tarfile() -> None:
    clip = _clip(n_scans=12, seed=13)
    with tarfile.open(fileobj=io.BytesIO(clip)) as tar:
        members = [(m, tar.extractfile(m).read()) for m in tar.getmembers()]
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as archive:
        for i, (m, data) in enumerate(members):
            if i == 3:  # a stale earlier copy of scan 5 before the real one
                stale = tarfile.TarInfo(members[5][0].name)
                stale.size = 1000
                archive.addfile(stale, io.BytesIO(b"\0" * 1000))
            archive.addfile(m, io.BytesIO(data))
    clip = out.getvalue()
    full = _full_members(clip)
    names = [s["file"] for s in json.loads(full["manifest.json"])["scans"]]
    ranged = _ranged(clip)
    assert ranged.read_many(names[2:10]) == [full[n] for n in names[2:10]]


@pytest.mark.L0
@pytest.mark.CPU
def test_short_read_while_extending_the_span_raises_the_read_error() -> None:
    clip = _clip(n_scans=40, seed=17)
    names = [s["file"] for s in json.loads(_full_members(clip)["manifest.json"])["scans"]]
    calls = []

    def flaky(start: int, size: int) -> bytes:
        calls.append(size)
        return clip[start : start + size] if len(calls) <= 2 else clip[start : start + size - 1]

    ranged = RangedClipTar(length=len(clip), fetch=flaky)
    with pytest.raises(RadarAssetReadError):
        ranged.read_many(names[30:38])
    assert ranged.read_many([]) == []


@pytest.mark.L0
@pytest.mark.CPU
def test_corrupt_manifest_is_left_to_the_decoder_which_drops_the_sample() -> None:
    from cosmos_framework.datasets.generator.multiview.multiview_dataset import (
        ExtractRadarTokenizerClip,
    )

    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as archive:
        info = tarfile.TarInfo("manifest.json")
        info.size = 5
        archive.addfile(info, io.BytesIO(b"{not "))
    ranged = _ranged(out.getvalue())
    with pytest.raises(json.JSONDecodeError):
        ranged.manifest()
    decoder = ExtractRadarTokenizerClip(num_source_frames=2)
    assert decoder({"__key__": "bad", "radar_bev": ranged}) is None
    assert decoder({"__key__": "bad", "radar_bev": out.getvalue()}) is None  # the whole-clip path drops it too


@pytest.mark.L0
@pytest.mark.CPU
def test_decoder_reraises_a_read_failure_instead_of_dropping() -> None:
    from cosmos_framework.datasets.generator.multiview.multiview_dataset import (
        ExtractRadarTokenizerClip,
    )

    clip = _clip(n_scans=20)

    def broken(start: int, size: int) -> bytes:
        raise TimeoutError("object store timeout")

    decoder = ExtractRadarTokenizerClip(num_source_frames=2)
    with pytest.raises(RadarAssetReadError):
        decoder({"__key__": "clip", "radar_bev": RangedClipTar(length=len(clip), fetch=broken)})
