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

"""Read only the members a tokenizer sample needs from one processed ``radar_bev`` clip TAR.

A processed clip TAR holds one ``scan_<id>.npz`` per radar scan (~250 KB each, ~230 per clip) followed by ``manifest.json``.
A training sample uses the manifest and 8 consecutive scans, about 3% of the clip, but the plain reader downloads the whole
TAR (60-850 MB) for every sample. ``RangedClipTar`` fetches instead:

1. the TAIL of the clip (one range read) and finds the ``manifest.json`` header in it;
2. the header of the first wanted scan: its position is predicted from the manifest's per-scan cell counts (compressed size
   grows with the number of occupied cells) and confirmed by reading a window around the prediction and matching the
   ustar header (name + checksum). Headers of other scans seen in a window become exact anchors for the next prediction;
3. the wanted scans in ONE contiguous range read (scans are consecutive members), extended if the estimate was short.

Every member it returns is the exact byte content ``tarfile`` would extract (same headers, same sizes), so the decoded sample
is bit-identical. That rests on what the processed-clip writer guarantees: member names are unique and written exactly as the
manifest lists them (names compare exactly, as ``tarfile.extractfile`` does), and every header is valid. A repeated scan
name is detected (and falls back) only when both copies lie in the bytes read; a duplicate or a corrupt header elsewhere in
the archive is not seen, so the whole-clip path would extract the last copy or drop the clip where this reader returns the
window it found.

Where the reads run: in the Lance loader only the tail (manifest) read runs in the concurrent media prefetch; the probe and
span reads (~3-10 MB) run in the decoder, in the consuming worker, before it can hand out the sample. The whole-clip read
they replace was 20-25x larger and blocked the same worker's stream through the in-order prefetch.

Anything unexpected (no manifest in the tail, member order different from the manifest, a non-regular member, the scan not
found within the probe budget) falls back to reading the whole clip once, as the plain reader does.
"""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from cosmos_framework.runtime.logging import log

BLOCK = 512
TAIL_BYTES = (
    128 * 1024,
    1024 * 1024,
)  # manifest.json: ~75 KB for 232 scans; the second, larger tail covers ~3,000 scans
# Header position model: a scan member's size ~ SCAN_WEIGHT_BASE + radar_cells + map_cells (manifest counts). On 154 never-seen
# v8 clips the predicted header offset is off by 42 KB at p99 and 72 KB at most (members ~300 KB), so the first probe window
# (+-256 KiB) almost always holds the header; each miss doubles the window and adds the headers it saw as exact anchors.
SCAN_WEIGHT_BASE = 200.0
SPAN_MARGIN = 1.15  # the window's predicted byte span, plus 15% and SPAN_PAD; a short read is extended
SPAN_PAD = 64 * 1024
PROBE_HALF_WIDTH = 256 * 1024
MAX_PROBES = 6
MANIFEST_NAME = "manifest.json"
FALLBACK_LOG_LIMIT = 20  # per process; a regression back to whole-clip reads shows in the training log
_fallbacks_logged = 0

# fetch(start, size) -> exactly ``size`` bytes of the clip from clip-relative offset ``start``; raises on failure.
Fetch = Callable[[int, int], bytes]


class RadarAssetReadError(OSError):
    """A range read of a radar asset failed. Raised, never turned into a dropped sample (the plain reader raises too)."""


# Far above any radar grid (a scan has at most a few million cells): larger hints are treated as unusable, so the
# weight sums stay finite.
_MAX_CELL_HINT = 1e12


def _cell_hint(value: Any) -> float:
    """A manifest cell count as a position hint: a missing, null, non-numeric, negative or implausibly large value counts
    as 0 (the prediction is then rougher, and the exact-name probes and the whole-clip fallback still apply), never an
    error."""
    try:
        cells = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return cells if 0.0 <= cells <= _MAX_CELL_HINT else 0.0  # (NaN fails both comparisons)


@dataclass
class ReadStats:
    """Range reads issued and bytes fetched by one ``RangedClipTar`` (for validation and logging)."""

    requests: int = 0
    bytes_fetched: int = 0
    probes: int = 0
    fallback_reason: str | None = None


def _parse_header(block: bytes) -> tarfile.TarInfo | None:
    """A valid ustar / GNU header (checksum checked) or None. An all-zero block (end of archive) is None too."""
    if len(block) != BLOCK or block == bytes(BLOCK):
        return None
    try:
        return tarfile.TarInfo.frombuf(block, tarfile.ENCODING, "surrogateescape")
    except tarfile.HeaderError:
        return None


def _padded(size: int) -> int:
    return (size + BLOCK - 1) // BLOCK * BLOCK


@dataclass
class _Located:
    header_offset: int
    size: int

    @property
    def data_offset(self) -> int:
        return self.header_offset + BLOCK

    @property
    def end(self) -> int:  # next header offset
        return self.data_offset + _padded(self.size)


@dataclass
class RangedClipTar:
    """Lazy, member-level view of one processed radar clip TAR stored at ``length`` bytes behind ``fetch``.

    ``read(name)`` / ``read_many(names)`` return member bytes; ``manifest()`` the parsed ``manifest.json``.
    Not thread-safe: the Lance loader creates it in a media-prefetch thread (which reads the manifest) and hands it, once,
    to the decoder in the consuming thread; it is never used by two threads at the same time.
    """

    length: int
    fetch: Fetch
    label: str = ""
    stats: ReadStats = field(default_factory=ReadStats)
    _manifest: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _manifest_at: _Located | None = field(default=None, init=False, repr=False)
    _anchors: dict[str, _Located] = field(default_factory=dict, init=False, repr=False)
    _full: tarfile.TarFile | None = field(default=None, init=False, repr=False)
    # Last probe read, reused by the span read.
    _window: tuple[int, bytes] | None = field(default=None, init=False, repr=False)
    # A scan name seen at two offsets in the bytes read (probe windows and the span): tarfile would extract the LAST copy,
    # so only the whole-clip path is exact. Best-effort: a second copy outside every read window is not seen (the processed
    # clip writer never writes one; the member-order check still requires the window's scans to be consecutive).
    _duplicate: bool = field(default=False, init=False, repr=False)

    # ---------------------------------------------------------------- I/O
    def _get(self, start: int, size: int) -> bytes:
        start = max(0, start)
        size = max(0, min(size, self.length - start))
        if size == 0:
            return b""
        try:
            payload = self.fetch(start, size)
        except Exception as error:  # noqa: BLE001 - re-raised as the read error contract
            raise RadarAssetReadError(
                f"radar asset range read failed ({self.label} {start}+{size}): {error}"
            ) from error
        if payload is None or len(payload) != size:
            got = None if payload is None else len(payload)
            raise RadarAssetReadError(f"incomplete radar asset range read ({self.label} {start}+{size}, got {got})")
        self.stats.requests += 1
        self.stats.bytes_fetched += size
        return payload

    def _fallback(self, reason: str) -> tarfile.TarFile:
        global _fallbacks_logged
        if self._full is None:
            self.stats.fallback_reason = reason
            if _fallbacks_logged < FALLBACK_LOG_LIMIT:
                _fallbacks_logged += 1
                log.warning(
                    f"RangedClipTar: whole-clip read for {self.label} ({self.length:,} B): {reason}", rank0_only=False
                )
            # "r:*" as the whole-clip path (preprocessing._clip_members): a compressed clip still decodes.
            self._full = tarfile.open(fileobj=io.BytesIO(self._get(0, self.length)), mode="r:*")
        return self._full

    # ---------------------------------------------------------------- manifest
    def manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            self._manifest = json.loads(self.read(MANIFEST_NAME))
        return self._manifest

    def _read_manifest_from_tail(self) -> bytes | None:
        for tail_bytes in TAIL_BYTES:
            tail_start = max(0, self.length - tail_bytes) // BLOCK * BLOCK
            tail = self._get(tail_start, self.length - tail_start)
            found: _Located | None = None
            for pos in range(0, len(tail) - BLOCK + 1, BLOCK):
                info = _parse_header(tail[pos : pos + BLOCK])
                if info is None or info.name != MANIFEST_NAME or not info.isreg():
                    continue
                found = _Located(tail_start + pos, info.size)  # the last one wins, as in tarfile
            if found is not None:
                if found.end > self.length:
                    return None
                self._manifest_at = found
                lo = found.data_offset - tail_start
                return tail[lo : lo + found.size]  # data_offset + size <= length, and the tail runs to length
            if tail_start == 0:
                return None
        return None

    # ---------------------------------------------------------------- scans
    def _scan_records(self) -> list[dict[str, Any]]:
        # The decoder's own scan list (same sensor filtering), so names and order match what it asks for.
        from cosmos_framework.data.tokenizer.radar.preprocessing import list_scans

        return list_scans(self.manifest())

    def _predict(self, records: list[dict[str, Any]], index: int) -> int:
        """Predicted header offset of scan ``index``: cumulative cell-count weights between the nearest exact anchors."""
        assert self._manifest_at is not None
        weights = [
            SCAN_WEIGHT_BASE + _cell_hint(r.get("radar_cells")) + _cell_hint(r.get("map_cells")) for r in records
        ]
        names = [str(r["file"]) for r in records]
        lo_i, lo_off = -1, 0  # before scan 0: offset 0
        hi_i, hi_off = len(records), self._manifest_at.header_offset
        for i, name in enumerate(names):
            at = self._anchors.get(name)
            if at is None:
                continue
            if i <= index and i > lo_i:
                lo_i, lo_off = i, at.header_offset
            if i >= index and i < hi_i:
                hi_i, hi_off = i, at.header_offset
        if lo_i == index:
            return lo_off
        start_i = lo_i if lo_i >= 0 else 0
        span_w = sum(weights[start_i:hi_i]) or 1.0
        before_w = sum(weights[start_i:index])
        return int(lo_off + (hi_off - lo_off) * before_w / span_w) // BLOCK * BLOCK

    def _scan_window(self, start: int, size: int, wanted: str) -> _Located | None:
        """Read [start, start+size), record every scan header in it as an anchor, return the wanted one if seen."""
        start = max(0, start) // BLOCK * BLOCK
        payload = self._get(start, size)
        self._window = (start, payload)
        found = None
        for pos in range(0, len(payload) - BLOCK + 1, BLOCK):
            info = _parse_header(payload[pos : pos + BLOCK])
            if info is None or not info.isreg():
                continue
            name = info.name
            located = _Located(start + pos, info.size)
            if located.end > self.length:
                continue
            seen = self._anchors.get(name)
            if seen is not None and seen.header_offset != located.header_offset:
                self._duplicate = True
            self._anchors[name] = located
            if name == wanted:
                found = located
        return found

    def _locate(self, records: list[dict[str, Any]], index: int) -> _Located | None:
        name = str(records[index]["file"])
        if name in self._anchors:
            return self._anchors[name]
        assert self._manifest_at is not None
        half = PROBE_HALF_WIDTH
        for _ in range(MAX_PROBES):
            self.stats.probes += 1
            guess = self._predict(records, index)
            located = self._scan_window(guess - half, 2 * half, name)
            if located is not None:
                return located
            half *= 2
        return None

    def read_many(self, names: Sequence[str]) -> list[bytes]:
        """Member bytes for ``names``; consecutive scan names are fetched in one contiguous range read."""
        names = [str(n) for n in names]
        if not names:
            return []
        if self._full is not None:
            return [self._extract_full(n) for n in names]
        if names == [MANIFEST_NAME]:
            payload = self._read_manifest_from_tail()
            if payload is None:
                return [self._extract_full(MANIFEST_NAME, reason="manifest.json not in the clip tail")]
            return [payload]
        records = self._scan_records()
        index_of = {str(r["file"]): i for i, r in enumerate(records)}
        idx = [index_of.get(n) for n in names]
        if any(i is None for i in idx) or idx != list(range(idx[0], idx[0] + len(idx))):
            return [self._extract_full(n, reason="members are not consecutive manifest scans") for n in names]
        first = self._locate(records, idx[0])
        if self._duplicate:
            return [self._extract_full(n, reason="a scan name appears twice in the clip") for n in names]
        if first is None:
            return [self._extract_full(n, reason=f"scan {names[0]} not found in {MAX_PROBES} probes") for n in names]
        # One contiguous read from the first wanted header; size from the cell-count model, extended if short.
        assert self._manifest_at is not None
        stop = self._manifest_at.header_offset
        end_i = idx[-1] + 1
        predicted_end = self._predict(records, end_i) if end_i < len(records) else stop
        base, limit = first.header_offset, stop - first.header_offset
        want = min(int(max(predicted_end - base, BLOCK) * SPAN_MARGIN) + SPAN_PAD, limit)
        span = b""
        if self._window is not None:  # bytes of the probe window from the first wanted header on are already here
            w_start, w_bytes = self._window
            if w_start <= base < w_start + len(w_bytes):
                span = w_bytes[base - w_start : base - w_start + want]
        if len(span) < want:
            span += self._get(base + len(span), want - len(span))

        def extend(needed: int) -> bytes | None:
            """``span`` grown to at least ``needed`` bytes, or None past the scans."""
            nonlocal span
            if len(span) < needed:
                more = min(needed - len(span) + SPAN_PAD, limit - len(span))
                if more < needed - len(span):
                    return None
                span += self._get(base + len(span), more)
            return span

        out: list[bytes] = []
        pos = 0
        for name in names:
            info = _parse_header(span[pos : pos + BLOCK]) if extend(pos + BLOCK) is not None else None
            if info is None or not info.isreg() or info.name != name or extend(pos + BLOCK + info.size) is None:
                return [
                    self._extract_full(n, reason=f"member at the position of {name} is not that scan") for n in names
                ]
            seen = self._anchors.get(name)
            if seen is not None and seen.header_offset != base + pos:
                self._duplicate = True
            self._anchors[name] = _Located(base + pos, info.size)
            out.append(span[pos + BLOCK : pos + BLOCK + info.size])
            pos += BLOCK + _padded(info.size)
        if self._duplicate:
            return [self._extract_full(n, reason="a scan name appears twice in the clip") for n in names]
        return out

    def read(self, name: str) -> bytes:
        return self.read_many([name])[0]

    def _extract_full(self, name: str, reason: str = "") -> bytes:
        tar = self._fallback(reason or "fallback")
        member = tar.extractfile(name)
        if member is None:
            raise FileNotFoundError(f"radar_bev tar is missing {name!r}")
        return member.read()
