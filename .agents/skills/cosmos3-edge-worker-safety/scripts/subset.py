# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Skill addition (not in the source recipe): the documented path on a small subset.

``run_subset.sh`` calls this file. Every sub-command uses the recipe's own
functions (``isafety.dataset``, ``isafety.prepare``, ``isafety.hf_eval``,
``isafety.evaluate``) the way README.md does. Only two things are new: the clip
selection in ``select`` and the summary files.

The subset is fixed by the pinned dataset revision: per class directory, the
first ``SOURCES_PER_CLASS`` source videos in sorted order and the first
``CLIPS_PER_SOURCE`` clips of each. Nothing is bundled; the clips are fetched
from the authors' repository at run time, as in the full recipe.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path, PurePosixPath

from isafety import dataset, evaluate, prepare, taxonomy
from isafety.html_report import HF_DATASET, HF_REVISION

SOURCES_PER_CLASS = 6
CLIPS_PER_SOURCE = 3
SPLITS = ("train", "val", "test")


def select(
    repo_files: list[str],
    sources_per_class: int = SOURCES_PER_CLASS,
    clips_per_source: int = CLIPS_PER_SOURCE,
) -> list[str]:
    """The subset: whole source videos, so the grouped split still has something to group."""
    chosen: list[str] = []
    for directory in sorted(taxonomy.BY_DIRECTORY):
        by_source: dict[str, list[str]] = defaultdict(list)
        for name in sorted(repo_files):
            parts = PurePosixPath(name).parts
            if len(parts) == 2 and parts[0] == directory and name.endswith(".mp4"):
                by_source[dataset.source_id(Path(name))].append(name)
        for source in sorted(by_source)[:sources_per_class]:
            chosen.extend(by_source[source][:clips_per_source])
    return chosen


def download(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, snapshot_download

    root = Path(args.root)
    repo_files = HfApi().list_repo_files(HF_DATASET, repo_type="dataset", revision=HF_REVISION)
    chosen = select(repo_files)
    snapshot_download(
        repo_id=HF_DATASET,
        repo_type="dataset",
        revision=HF_REVISION,
        local_dir=str(root),
        allow_patterns=[*chosen, "README.md"],
    )
    found = sorted(str(p.relative_to(root)) for d in taxonomy.BY_DIRECTORY for p in (root / d).glob("*.mp4"))
    if found != sorted(chosen):
        raise SystemExit(
            f"{root} does not hold exactly the {len(chosen)} subset clips ({len(found)} found). "
            "Remove that directory and run the download step again."
        )
    sources = {dataset.source_id(Path(name)) for name in chosen}
    per_class = Counter(PurePosixPath(name).parts[0] for name in chosen)
    print(
        f"subset ready: {len(chosen)} clips from {len(sources)} source videos "
        f"({per_class['hazard']} hazard, {per_class['normal']} normal), revision {HF_REVISION[:8]}"
    )


def prepare_subset(args: argparse.Namespace) -> None:
    root, out = Path(args.root), Path(args.out)

    # README step 1: profile.
    clips = dataset.index_clips(root)
    profile = dataset.summarize(clips)

    # README step 2: grouped split, silent 480p transcode, SFT conversations, test media.
    manifest = prepare.build(root, out, clips=clips, workers=8)
    plan = prepare.plan_splits(clips)
    groups = {name: {c.source for c in getattr(plan, name)} for name in SPLITS}
    overlap = {f"{a}-{b}": sorted(groups[a] & groups[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]}
    if any(overlap.values()):
        raise SystemExit(f"source leak between splits: {overlap}")
    prepare.transcode_clips(plan.test, out / "test_media")

    media = sorted(out.glob("videophy2_*/media/*.mp4")) + sorted((out / "test_media").glob("*.mp4"))
    with_audio, heights = 0, set()
    for path in media:
        streams = dataset._ffprobe(path)["streams"]
        with_audio += any(s["codec_type"] == "audio" for s in streams)
        heights.update(s["height"] for s in streams if s["codec_type"] == "video")
    if len(media) != len(clips) or with_audio or heights != {prepare.TARGET_HEIGHT}:
        raise SystemExit(f"prepared media check failed: {len(media)} files, {with_audio} with audio, heights {heights}")

    # README step 3: the training text must start with the inference prompt and the empty think block.
    train_dir = out / prepare.TRAIN_DIR
    label_of = {c.clip_id: c.label for c in clips}
    class_of = {c.clip_id: c.class_id for c in clips}
    for entry in json.loads((train_dir / "meta.json").read_text()):
        turns = json.loads((train_dir / entry["conversation"]).read_text())["conversations"]
        assert turns[0]["content"][1]["text"] == taxonomy.CLASSIFY_PROMPT, entry["id"]
        assert turns[1]["content"][0]["text"] == taxonomy.training_target(class_of[entry["id"]]), entry["id"]
        assert turns[1]["content"][0]["text"].startswith(taxonomy.THINK_PREFIX), entry["id"]

    # README step 5: the balanced variant of the train manifest, then back to the unbalanced one.
    prepare.restore_unbalanced(train_dir)
    balance = prepare.balance_manifest(train_dir, clips)
    balanced = json.loads((train_dir / "meta.json").read_text())
    balanced_counts = dict(Counter(label_of[e["id"]] for e in balanced))
    if len(set(balanced_counts.values())) != 1:
        raise SystemExit(f"balanced train manifest is not balanced: {balanced_counts}")
    shutil.copyfile(train_dir / "meta.json", out / "train_meta_balanced.json")
    restored = prepare.restore_unbalanced(train_dir)
    after_restore = len(json.loads((train_dir / "meta.json").read_text()))
    if not restored or after_restore != len(plan.train):
        raise SystemExit("the unbalanced train manifest was not restored")

    summary = {
        "dataset": {"repo": HF_DATASET, "revision": HF_REVISION, "clips": len(clips)},
        "profile": profile,
        "split": {name: manifest[name] for name in SPLITS},
        "source_overlap": overlap,
        "prepared_media": {"files": len(media), "with_audio": with_audio, "heights": sorted(heights)},
        "think_prefix_ok": True,
        "balanced_train": {**balance, "class_counts": balanced_counts},
        "restored_unbalanced": restored,
        "train_entries_after_restore": after_restore,
    }
    (out / "subset_summary.json").write_text(json.dumps(summary, indent=2))

    print("split", json.dumps(manifest["counts"]), "sources", json.dumps({name: len(groups[name]) for name in SPLITS}))
    print("source overlap", json.dumps(overlap))
    print(f"prepared media: {len(media)} files, {with_audio} with audio, height {sorted(heights)}")
    print("think-prefix check passed")
    print("balanced train", json.dumps(balanced_counts), "from", json.dumps(balance["before"]))
    print(f"restored unbalanced train manifest: {after_restore} entries")
    print("summary", out / "subset_summary.json")


def score(args: argparse.Namespace) -> None:
    from isafety import hf_eval
    from safetensors import safe_open

    root, out, export = Path(args.root), Path(args.out), Path(args.export)

    # README "How you know it worked": config.json and safetensors in the export; adapters merged on export.
    shards = sorted(export.glob("*.safetensors"))
    if not (export / "config.json").is_file() or not shards:
        raise SystemExit(f"no finished export in {export}")
    keys: list[str] = []
    for shard in shards:
        with safe_open(str(shard), framework="pt") as handle:
            keys.extend(handle.keys())
    lora_keys = [k for k in keys if "lora_" in k]
    if lora_keys:
        raise SystemExit(f"the export still holds adapter tensors: {lora_keys[:3]}")
    print(f"export: {len(shards)} safetensors files, {len(keys)} tensors, 0 lora_ keys (adapters merged)")

    # README step 6, on the subset's test clips.
    plan = prepare.plan_splits(dataset.index_clips(root))
    media = out / "test_media"
    test = [replace(c, path=str(media / f"{c.clip_id}.mp4")) for c in plan.test]
    missing = [c.clip_id for c in test if not Path(c.path).is_file()]
    assert not missing, missing[:5]
    model, processor = hf_eval.load(str(export))
    started = time.time()
    raw = hf_eval.generate(model, processor, test, taxonomy.CLASSIFY_PROMPT, video_fps=2.0, pin_sampling=True)
    metrics = evaluate.score(
        {k: hf_eval.answer_span(v) for k, v in raw.items()},
        {c.clip_id: c.class_id for c in test},
        {k: hf_eval.finished(v) for k, v in raw.items()},
    )
    metrics["seconds_per_clip"] = round((time.time() - started) / len(test), 2)
    # What was scored, and the peak GPU allocation of this step, next to the scores.
    import torch

    metrics["export"] = {
        "path": str(export),
        "safetensors_files": len(shards),
        "tensors": len(keys),
        "lora_keys": len(lora_keys),
    }
    metrics["gpu_peak_allocated_gib"] = (
        round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None
    )
    target = Path(args.metrics)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2))
    print(
        target,
        "num_scored",
        metrics["num_scored"],
        "balanced_accuracy",
        round(metrics["balanced_accuracy"], 3),
        "json_parse_rate",
        round(metrics["json_parse_rate"], 3),
        "gpu_peak_allocated_gib",
        metrics["gpu_peak_allocated_gib"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    for name, function in (("download", download), ("prepare", prepare_subset), ("score", score)):
        step = steps.add_parser(name)
        step.set_defaults(function=function)
        step.add_argument("--root", required=True, help="the subset download (hazard/ and normal/)")
        if name != "download":
            step.add_argument("--out", required=True, help="the prepared data root (VIDEOPHYSICS_ROOT)")
        if name == "score":
            step.add_argument("--export", required=True, help="hf_exports/iter_* directory of the LoRA job")
            step.add_argument("--metrics", required=True, help="metrics JSON to write")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
