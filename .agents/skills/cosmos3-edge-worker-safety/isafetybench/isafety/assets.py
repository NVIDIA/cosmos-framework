# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Build the figures checked into ``assets/``.

Everything here is derived from the source corpus, so the notebook can rebuild
it from scratch. Outputs are kept small on purpose: the contribution guidelines
cap any single file at 10 MB, and the source corpus is 9.4 GB.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .dataset import Clip
from .taxonomy import BY_ID, CLASSES

PREVIEW_HEIGHT = 360
PREVIEW_SECONDS = 4
PREVIEW_FPS = 8


def _pick_representative(clips: list[Clip], class_id: int, split: str = "test") -> Clip:
    """A mid-length clip of this class — avoids 1.4 s and 20 s outliers."""
    members = sorted(
        (c for c in clips if c.class_id == class_id and c.split == split),
        key=lambda c: c.duration_s,
    )
    if not members:
        members = sorted((c for c in clips if c.class_id == class_id), key=lambda c: c.duration_s)
    return members[len(members) // 2]


def extract_frame(clip: Clip, dst: Path, *, at_fraction: float = 0.5, height: int = 360) -> Path:
    """Grab a single frame from ``at_fraction`` through the clip."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-ss", f"{clip.duration_s * at_fraction:.2f}", "-i", clip.path,
         "-frames:v", "1", "-vf", f"scale=-2:{height}", str(dst)],
        check=True,
    )
    return dst


def make_preview(clip: Clip, dst: Path, *, height: int = PREVIEW_HEIGHT,
                 seconds: int = PREVIEW_SECONDS, fps: int = PREVIEW_FPS) -> Path:
    """A short, small MP4 preview the notebook can play inline."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    start = max(0.0, (clip.duration_s - seconds) / 2)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-ss", f"{start:.2f}", "-t", str(seconds), "-i", clip.path,
         "-vf", f"scale=-2:{height},fps={fps}",
         "-c:v", "libx264", "-crf", "30", "-preset", "veryfast",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
        check=True,
    )
    return dst


def _font(size: int):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def class_montage(clips: list[Clip], dst: Path, *, cell_height: int = 260, columns: int = 4) -> Path:
    """A labelled contact sheet with one frame per class.

    Ordered so each unsafe class sits directly above its safe counterpart,
    which is the comparison a reader needs to judge how separable the pairs are.
    """
    tmp_dir = dst.parent / "_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Row 1: unsafe 0-3. Row 2: the safe twin of each, 4-7.
    order = [0, 1, 2, 3, 4, 5, 6, 7]
    frames = []
    for class_id in order:
        clip = _pick_representative(clips, class_id)
        frame_path = extract_frame(clip, tmp_dir / f"c{class_id}.jpg", height=cell_height)
        frames.append((class_id, Image.open(frame_path).convert("RGB")))

    cell_w = max(img.width for _, img in frames)
    label_h = 46
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (cell_w * columns, (cell_height + label_h) * rows), "white")
    draw = ImageDraw.Draw(sheet)
    title_font, sub_font = _font(19), _font(16)

    for index, (class_id, img) in enumerate(frames):
        row, col = divmod(index, columns)
        x, y = col * cell_w, row * (cell_height + label_h)
        sheet.paste(img, (x + (cell_w - img.width) // 2, y))
        cls = BY_ID[class_id]
        # Red band for unsafe, green for safe — readable at a glance.
        band = (176, 32, 32) if cls.hazard == "unsafe" else (28, 128, 56)
        draw.rectangle([x, y + cell_height, x + cell_w, y + cell_height + label_h], fill=band)
        draw.text((x + 8, y + cell_height + 4), f"{class_id}  {cls.label}", font=title_font, fill="white")
        draw.text((x + 8, y + cell_height + 25), cls.hazard.upper(), font=sub_font, fill="white")

    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dst, quality=88)
    for leftover in tmp_dir.glob("*.jpg"):
        leftover.unlink()
    tmp_dir.rmdir()
    return dst


def build_all(clips: list[Clip], assets_dir: str | Path) -> dict[str, str]:
    """Build the montage plus one preview per class."""
    assets_dir = Path(assets_dir)
    written = {"montage": str(class_montage(clips, assets_dir / "class_montage.jpg"))}
    for cls in CLASSES:
        clip = _pick_representative(clips, cls.class_id)
        # class 2's published directory is "2_opened_panel cover" — a space, not
        # an underscore. Slugify so the asset filenames stay shell-safe.
        slug = cls.label.lower().replace(" ", "_")
        preview = make_preview(clip, assets_dir / "previews" / f"{cls.class_id}_{slug}.mp4")
        written[f"preview_{cls.class_id}"] = str(preview)
    return written
