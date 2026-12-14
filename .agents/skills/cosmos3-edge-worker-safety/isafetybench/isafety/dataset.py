# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Index and profile the iSafetyBench download.

Source: https://huggingface.co/datasets/raiyaanabdullah/isafety-bench
(CC BY-NC-SA 4.0 — see the README).

Layout as distributed: two directories, ``hazard/`` and ``normal/``, of MP4s.
No captions, no annotations, no splits.

**The structural fact that governs everything downstream**: the 1100 clips come
from only ~151 distinct YouTube videos. Filenames encode the source —
``<youtube_id>_trim_<n>.mp4`` or ``<youtube_id>_clip<n>_trim_<n>.mp4`` — and one
source contributes 102 clips on its own. Clips from one source are near
duplicates of each other: same scene, same camera, seconds apart. Splitting at
the clip level would put those on both sides of the train/test boundary and
inflate every score. ``source_id`` exists so ``prepare.plan_splits`` can group
by it.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .taxonomy import BY_DIRECTORY, CLASSES

# "<id>_trim_7.mp4" and "<id>_clip0_trim_7.mp4" both belong to source "<id>".
_TRIM_SUFFIX = re.compile(r"_trim_\d+$")
_CLIP_SUFFIX = re.compile(r"_clip\d+$")


def source_id(path: Path) -> str:
    """The YouTube video a clip was cut from."""
    stem = path.stem
    stem = _TRIM_SUFFIX.sub("", stem)
    stem = _CLIP_SUFFIX.sub("", stem)
    return stem


@dataclass
class Clip:
    clip_id: str
    path: str
    class_id: int
    label: str
    source: str  # grouping key — clips sharing this are near duplicates
    width: int
    height: int
    fps: float
    num_frames: int
    duration_s: float
    size_mb: float
    codec: str
    has_audio: bool


def _ffprobe(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()[:200]}")
    return json.loads(proc.stdout)


def _describe(path: Path) -> Clip:
    meta = _ffprobe(path)
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    num, den = video["avg_frame_rate"].split("/")
    fps = float(num) / float(den) if float(den) else 0.0

    directory = path.parent.name
    if directory not in BY_DIRECTORY:
        raise KeyError(f"unexpected class directory {directory!r} for {path}")
    cls = BY_DIRECTORY[directory]

    return Clip(
        clip_id=f"{cls.label}_{path.stem}",
        path=str(path),
        class_id=cls.class_id,
        label=cls.label,
        source=source_id(path),
        width=video["width"],
        height=video["height"],
        fps=round(fps, 3),
        num_frames=int(video.get("nb_frames") or 0),
        duration_s=round(float(meta["format"]["duration"]), 3),
        size_mb=round(int(meta["format"]["size"]) / 1e6, 2),
        codec=video["codec_name"],
        has_audio=any(s["codec_type"] == "audio" for s in meta["streams"]),
    )


def index_clips(dataset_root: str | Path, workers: int = 16) -> list[Clip]:
    """Probe every clip. Raises if the tree is not the expected two-class layout."""
    root = Path(dataset_root).expanduser()
    files = sorted(p for p in root.rglob("*.mp4") if ".cache" not in p.parts)
    if not files:
        raise FileNotFoundError(f"no .mp4 files under {root}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        clips = list(pool.map(_describe, files))
    return sorted(clips, key=lambda c: (c.class_id, c.source, c.clip_id))


def to_records(clips: list[Clip]) -> list[dict]:
    return [asdict(c) for c in clips]


def class_table(clips: list[Clip]) -> list[dict]:
    rows = []
    for cls in CLASSES:
        mine = [c for c in clips if c.class_id == cls.class_id]
        durations = sorted(c.duration_s for c in mine)
        rows.append({
            "class_id": cls.class_id,
            "label": cls.label,
            "clips": len(mine),
            "sources": len({c.source for c in mine}),
            "median_s": durations[len(durations) // 2] if durations else 0.0,
            "max_s": durations[-1] if durations else 0.0,
            "total_min": round(sum(durations) / 60, 1),
        })
    return rows


def summarize(clips: list[Clip]) -> dict:
    durations = sorted(c.duration_s for c in clips)
    per_source = Counter(c.source for c in clips)
    counts = Counter(c.class_id for c in clips)
    resolutions = Counter(f"{c.width}x{c.height}" for c in clips)
    return {
        "num_clips": len(clips),
        "num_sources": len(per_source),
        "clips_per_source": {
            "min": min(per_source.values()),
            "median": sorted(per_source.values())[len(per_source) // 2],
            "max": max(per_source.values()),
        },
        # The largest source as a share of the corpus: how much of any split one
        # grouping decision can swing.
        "largest_source_share": round(max(per_source.values()) / len(clips), 3),
        "class_counts": {BY_DIRECTORY[c.label].class_id: n for c, n in
                         ((cls, counts[cls.class_id]) for cls in CLASSES)},
        "class_balance": {cls.label: round(counts[cls.class_id] / len(clips), 3) for cls in CLASSES},
        "total_hours": round(sum(durations) / 3600, 2),
        "duration_s": {
            "min": durations[0],
            "median": durations[len(durations) // 2],
            "p90": durations[int(len(durations) * 0.9)],
            "max": durations[-1],
        },
        "distinct_resolutions": len(resolutions),
        "top_resolutions": resolutions.most_common(5),
        "codecs": sorted({c.codec for c in clips}),
        "clips_with_audio": sum(c.has_audio for c in clips),
    }


def sources_by_class(clips: list[Clip]) -> dict[int, set[str]]:
    out: dict[int, set[str]] = defaultdict(set)
    for clip in clips:
        out[clip.class_id].add(clip.source)
    return dict(out)
