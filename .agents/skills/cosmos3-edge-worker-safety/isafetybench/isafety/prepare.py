# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Materialize iSafetyBench into the Reasoner SFT layout, with grouped splits.

Output tree (one directory per split)::

    <out_root>/videophy2_train/
        meta.json                     [{"id", "media", "conversation"}, ...]
        media/<clip_id>.mp4           re-encoded to TARGET_HEIGHT
        text/<clip_id>.json           {"conversations": [user, assistant]}
    <out_root>/videophy2_val/
        ...

The two leaf directories are named after VideoPhy-2 because they are dataset
*keys*: the shipped ``videophy2_sft_edge`` experiment resolves its sources
through ``DATAINFO["videophy2_train"]`` / ``["videophy2_val"]``, built from
``$VIDEOPHYSICS_ROOT`` at import time. Reusing the names lets this application
run on a stock cosmos-framework with no patch to the framework package.

**Splits are grouped by source video, and this is not optional.** The 1100
clips come from ~151 YouTube videos; one source alone contributes 102 clips.
Clips from one source are near duplicates — same scene, same camera, seconds
apart. A clip-level random split puts them on both sides of the boundary and
reports a number that mostly measures memorisation. Grouping costs accuracy on
paper and is the only way to get a figure that means anything.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from .dataset import Clip, index_clips
from .taxonomy import BY_ID, CLASSES, CLASSIFY_PROMPT, training_target

# Clips top out at ~8 s, so at the processor's 2 fps they yield <=16 frames and
# never reach its 32-frame cap. At 480p that is ~6.7k tokens worst case, well
# inside the 16k packing budget. (720p would also fit here, ~11.7k — an easy
# experiment on this dataset specifically, since the clips are short.)
TARGET_HEIGHT = 480

MEDIA_FIELD = "video_0"
TRAIN_DIR = "videophy2_train"
VAL_DIR = "videophy2_val"


@dataclass
class SplitPlan:
    train: list[Clip]
    val: list[Clip]
    test: list[Clip]

    def counts(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}


def plan_splits(
    clips: list[Clip],
    *,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 1993,
) -> SplitPlan:
    """Split by *source video*, stratified by class, targeting clip-count shares.

    Greedy largest-first bin packing: within each class, sources are assigned
    biggest-first to whichever split is furthest below its clip-count target.
    Largest-first matters because the size distribution is extreme (1 to 102
    clips) — assigning the 102-clip source last would leave no split able to
    absorb it without blowing its target.

    Exact fractions are unreachable when the unit is a whole source; the
    manifest records what was actually achieved.
    """
    rng = random.Random(seed)
    by_class: dict[int, dict[str, list[Clip]]] = defaultdict(lambda: defaultdict(list))
    for clip in clips:
        by_class[clip.class_id][clip.source].append(clip)

    buckets: dict[str, list[Clip]] = {"train": [], "val": [], "test": []}
    names = ("train", "val", "test")

    for class_id in sorted(by_class):
        sources = list(by_class[class_id].items())
        rng.shuffle(sources)  # break ties reproducibly
        sources.sort(key=lambda kv: len(kv[1]), reverse=True)
        total = sum(len(v) for _, v in sources)
        targets = {name: total * frac for name, frac in zip(names, fractions)}
        assigned = {name: 0 for name in names}

        for _, members in sources:
            # Largest deficit wins; ties go to the earlier split.
            name = max(names, key=lambda n: (targets[n] - assigned[n], -names.index(n)))
            buckets[name].extend(members)
            assigned[name] += len(members)

    plan = SplitPlan(
        train=sorted(buckets["train"], key=lambda c: c.clip_id),
        val=sorted(buckets["val"], key=lambda c: c.clip_id),
        test=sorted(buckets["test"], key=lambda c: c.clip_id),
    )

    # No source may appear in two splits — the whole point of the exercise.
    groups = {name: {c.source for c in getattr(plan, name)} for name in names}
    for a in names:
        for b in names:
            if a < b and groups[a] & groups[b]:
                raise AssertionError(f"source leak between {a} and {b}: {sorted(groups[a] & groups[b])[:5]}")
    return plan


def _transcode(clip: Clip, dst: Path, height: int) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", clip.path,
         # -2 keeps the width even (H.264 requires it). Sources range from
         # portrait 360x640 to 1280x720, so only the height is pinned.
         "-vf", f"scale=-2:{height}",
         "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
         "-an",  # audio exists in every clip but is unused by the reasoner
         str(tmp)],
        check=True, capture_output=True,
    )
    tmp.replace(dst)


def transcode_clips(clips: list[Clip], out_dir: str | Path, *, height: int = TARGET_HEIGHT,
                    workers: int = 8) -> list[Clip]:
    """Re-encode to ``height`` and return copies pointing at the result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(clip: Clip) -> Clip:
        dst = out_dir / f"{clip.clip_id}.mp4"
        _transcode(clip, dst, height)
        return replace(clip, path=str(dst))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, clips))


def _conversation(clip: Clip) -> dict:
    """One training sample: the inference prompt in, the label JSON out.

    The user turn is byte-identical to what evaluation sends — both come from
    taxonomy.CLASSIFY_PROMPT.
    """
    return {
        "conversations": [
            {"role": "user", "content": [
                {"type": "video", "video": MEDIA_FIELD},
                {"type": "text", "text": CLASSIFY_PROMPT},
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": training_target(clip.class_id)},
            ]},
        ]
    }


def materialize_split(clips: list[Clip], out_dir: Path, *, height: int = TARGET_HEIGHT,
                      workers: int = 8) -> list[dict]:
    out_dir = Path(out_dir)
    (out_dir / "media").mkdir(parents=True, exist_ok=True)
    (out_dir / "text").mkdir(parents=True, exist_ok=True)

    def one(clip: Clip) -> dict:
        media_rel = f"media/{clip.clip_id}.mp4"
        text_rel = f"text/{clip.clip_id}.json"
        _transcode(clip, out_dir / media_rel, height)
        (out_dir / text_rel).write_text(json.dumps(_conversation(clip)))
        return {"id": clip.clip_id, "media": media_rel, "conversation": text_rel}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        meta = list(pool.map(one, clips))
    meta.sort(key=lambda e: e["id"])
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    # A rebuilt split starts a new balancing cycle; discard its stale backup.
    (out_dir / "meta_unbalanced.json").unlink(missing_ok=True)
    return meta


def build(dataset_root: str | Path, out_root: str | Path, *, seed: int = 1993,
          height: int = TARGET_HEIGHT, workers: int = 8, clips: list[Clip] | None = None,
          overwrite: bool = False) -> dict:
    out_root = Path(out_root)
    if overwrite and out_root.exists():
        shutil.rmtree(out_root)

    clips = clips if clips is not None else index_clips(dataset_root)
    plan = plan_splits(clips, seed=seed)

    materialize_split(plan.train, out_root / TRAIN_DIR, height=height, workers=workers)
    materialize_split(plan.val, out_root / VAL_DIR, height=height, workers=workers)

    def stats(subset: list[Clip]) -> dict:
        counts = {cls.label: sum(1 for c in subset if c.class_id == cls.class_id) for cls in CLASSES}
        return {"clips": len(subset), "sources": len({c.source for c in subset}), "classes": counts}

    manifest = {
        "out_root": str(out_root.resolve()),
        "height": height,
        "seed": seed,
        "grouped_by": "source video (YouTube id parsed from the filename)",
        "counts": plan.counts(),
        "train": stats(plan.train),
        "val": stats(plan.val),
        "test": stats(plan.test),
        "test_clip_ids": [c.clip_id for c in plan.test],
    }
    (out_root / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def balance_manifest(split_dir: str | Path, clips: list[Clip], *, seed: int = 1993) -> dict:
    """Rewrite ``meta.json`` so both classes appear equally often.

    Oversampling with replacement. The pre-balance manifest is kept as
    ``meta_unbalanced.json``; ``restore_unbalanced`` puts it back. Duplicated
    entries keep their original ``id`` — they are the same clip, and renaming
    them would hide the oversampling from anyone reading the manifest.
    """
    split_dir = Path(split_dir)
    meta_path = split_dir / "meta.json"
    backup = split_dir / "meta_unbalanced.json"
    meta = json.loads((backup if backup.exists() else meta_path).read_text())

    class_of = {c.clip_id: c.class_id for c in clips}
    by_class: dict[int, list[dict]] = defaultdict(list)
    for entry in meta:
        by_class[class_of[entry["id"]]].append(entry)

    target = max(len(v) for v in by_class.values())
    rng = random.Random(seed)
    balanced: list[dict] = []
    for class_id in sorted(by_class):
        entries = by_class[class_id]
        repeated = list(entries)
        while len(repeated) < target:
            repeated.append(rng.choice(entries))
        balanced.extend(repeated[:target])
    rng.shuffle(balanced)

    if not backup.exists():
        backup.write_text(meta_path.read_text())
    meta_path.write_text(json.dumps(balanced, indent=2))
    return {
        "target_per_class": target,
        "before": {BY_ID[k].label: len(v) for k, v in sorted(by_class.items())},
        "before_total": len(meta),
        "after_total": len(balanced),
        "max_duplication_factor": round(target / min(len(v) for v in by_class.values()), 2),
    }


def restore_unbalanced(split_dir: str | Path) -> bool:
    split_dir = Path(split_dir)
    backup = split_dir / "meta_unbalanced.json"
    if not backup.exists():
        return False
    (split_dir / "meta.json").write_text(backup.read_text())
    return True
