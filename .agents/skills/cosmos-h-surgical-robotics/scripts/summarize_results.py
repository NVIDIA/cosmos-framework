#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compare forward-dynamics evaluations of several checkpoints and write a metrics JSON.

The measured reference of this recipe, written by this script, is ``results/metrics.json``.

Each run directory is the output of ``scripts/evaluate.sh`` (``<run>/<split>/seed_<s>/``). Samples
are matched by name across runs, so the comparison is paired (same window, same seed). Reports
PSNR (and SSIM/LPIPS when present) per split, overall and per SutureBot task.

A sample's name is the index of its window in the evaluated dataset, so it names the same clip only
in runs that evaluated the same dataset. Before pairing, the script therefore reads the
``run_manifest.txt`` that ``evaluate.sh`` wrote for each split and stops unless every run evaluated
the same dataset, split, tissues and data root with the same sampling settings and normalizer (the
checkpoint, the stride and the number of samples may differ: such runs are paired on the windows they
share). The settings the runs share are written to the output as ``shared_settings``, without the data
root unless ``--allow-different-data-roots`` paired runs on different ones.

Example::

    python scripts/summarize_results.py --run base=outputs/eval/base \\
        --run iter_3000=outputs/eval/iter_000003000 \\
        --reference base -o outputs/metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

TASKS = ("needle pickup", "needle throw", "knot tying")
METRICS = ("psnr", "ssim", "lpips")

# Settings of run_manifest.txt that every run must share for its samples to be paired. The first four
# define which clip a window index is; the others are the remaining inputs of a sample besides the
# checkpoint and the seed. Not listed, because runs that differ in them still share clips: the
# checkpoint, sample_stride and num_samples (which windows are evaluated) and full_metrics.
PAIRING_KEYS = (
    "dataset_experiment", "dataset", "dataset_split", "data_root", "num_steps", "guidance", "normalizer_sha256",
)  # fmt: skip
# The tissue list each dataset family reads (suturebot_fd/config.py); the other list does not change it.
TISSUE_KEYS = {"suturebot": ("train_tissues",), "suturebot_test": ("test_tissues",)}
ALL_TISSUE_KEYS = ("train_tissues", "test_tissues")
EVALUATE_AGAIN = "Evaluate that checkpoint with scripts/evaluate.sh into a fresh output directory."


def load_manifest(split_dir: Path) -> dict[str, str]:
    """The ``run_manifest.txt`` of a ``<run>/<split>/seed_<s>/`` directory, checked against its location."""
    manifest_file = split_dir / "run_manifest.txt"
    if not manifest_file.is_file():
        sys.exit(
            f"ERROR: {split_dir} holds results without run_manifest.txt, so what they were evaluated on "
            f"is unknown. {EVALUATE_AGAIN}"
        )
    lines = manifest_file.read_text().splitlines()
    manifest = dict(line.split("=", 1) for line in lines if "=" in line)
    if manifest.get("complete") != "1":
        sys.exit(
            f"ERROR: {split_dir} is not a complete evaluation (no complete=1 in run_manifest.txt). "
            "Run scripts/evaluate.sh with the same arguments again; it redoes that split."
        )
    missing = [k for k in ("split", "seed", *PAIRING_KEYS, *ALL_TISSUE_KEYS) if k not in manifest]
    if missing:
        sys.exit(
            f"ERROR: {manifest_file} lacks {', '.join(missing)} (written by an earlier scripts/evaluate.sh). "
            f"{EVALUATE_AGAIN}"
        )
    location = {"split": split_dir.parent.name, "seed": split_dir.name.removeprefix("seed_")}
    for key, value in location.items():
        if manifest[key] != value:
            sys.exit(
                f"ERROR: {manifest_file} records {key}={manifest[key]}, but the directory is for {key} {value} "
                f"(moved or copied results). {EVALUATE_AGAIN}"
            )
    return manifest


def load_run(root: Path) -> tuple[dict[tuple[str, str, str], dict], dict[tuple[str, str], dict[str, str]]]:
    """``{(split, seed, sample): {metric: value, "task": ...}}`` and ``{(split, seed): manifest}``"""
    out, manifests = {}, {}
    # <split>/seed_<s>/<family>/forward_dynamics/<window>/metrics.json (family: suturebot or suturebot_test)
    for metrics_file in sorted(root.glob("*/seed_*/*/forward_dynamics/*/metrics.json")):
        sample_dir = metrics_file.parent
        split_dir = sample_dir.parents[2]
        split, seed = split_dir.parent.name, split_dir.name.removeprefix("seed_")
        if (split, seed) not in manifests:
            manifests[(split, seed)] = load_manifest(split_dir)
        family = sample_dir.parents[1].name
        if family != manifests[(split, seed)]["dataset"]:
            sys.exit(
                f"ERROR: {sample_dir} is a sample of dataset {family}, but {split_dir / 'run_manifest.txt'} "
                f"records dataset={manifests[(split, seed)]['dataset']}. {EVALUATE_AGAIN}"
            )
        metrics = json.loads(metrics_file.read_text())
        prompt = json.loads((sample_dir / "sample_args.json").read_text()).get("prompt", "")
        # The caption is "<robot context> <task>. <duration/resolution metadata>"; the task is the
        # sentence right after the context, which itself lists every task name.
        task = next((t for t in TASKS if f" {t}." in prompt), "unknown")
        out[(split, seed, sample_dir.name)] = {**{m: metrics[m] for m in METRICS if m in metrics}, "task": task}
    if not out:
        raise FileNotFoundError(f"no metrics.json under {root}")
    return out, manifests


def shared_settings(
    manifests: dict[str, dict[tuple[str, str], dict[str, str]]], allow_different_data_roots: bool
) -> dict[str, dict]:
    """``{"<split>/seed_<s>": settings}`` for the evaluations every run has; stops if the runs differ in one.

    Samples are paired by window index, which names the same clip only for the same dataset, split, tissues
    and data root. Two runs on other held-out tissues would otherwise pair unrelated clips index by index.
    """
    shared, problems = {}, []
    for split, seed in sorted(set.intersection(*(set(m) for m in manifests.values()))):
        group = {label: m[(split, seed)] for label, m in manifests.items()}
        dataset = next(iter(group.values()))["dataset"]
        settings = {}
        for key in (*PAIRING_KEYS, *TISSUE_KEYS.get(dataset, ALL_TISSUE_KEYS)):
            values = {label: m[key] for label, m in group.items()}
            if key == "data_root":  # the same directory reached through a symlink or another mount point
                values = {label: str(Path(v).resolve()) for label, v in values.items()}
            elif key in ALL_TISSUE_KEYS:  # "1, 2" and "1,2" are the same roots in the same order (config.py)
                values = {label: ",".join(t.strip() for t in v.split(",") if t.strip()) for label, v in values.items()}
            if len(set(values.values())) == 1:
                if key != "data_root":  # a local path: checked, but kept out of the summary
                    settings[key] = next(iter(values.values()))
            elif key == "data_root" and allow_different_data_roots:
                settings[key] = values  # recorded: the summary rests on these roots holding the same data
            else:
                problems.append(f"  {split}/seed_{seed}: {key}: " + ", ".join(f"{k}={v}" for k, v in values.items()))
        shared[f"{split}/seed_{seed}"] = settings
    if problems:
        sys.exit(
            "ERROR: the runs were not evaluated on the same inputs, so their samples are not the same clips and "
            "cannot be paired. Differences in run_manifest.txt (<run label>=<value>):\n" + "\n".join(problems) + "\n"
            "Evaluate every checkpoint with the same OPENH_DATA_ROOT, SUTUREBOT_TRAIN_TISSUES, SUTUREBOT_TEST_TISSUES "
            "and SUTUREBOT_NORMALIZER. If only data_root differs and the roots hold the same converted data (a copy), "
            "pass --allow-different-data-roots."
        )
    return shared


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {
        "mean": round(mean, 4), "std": round(std, 4), "sem": round(std / math.sqrt(n), 4), "n": n,
        "min": round(min(values), 4), "max": round(max(values), 4),
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="<label>=<evaluate.sh output dir>")
    parser.add_argument("--reference", help="Label of the control run for paired deltas (e.g. base).")
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/metrics.json"))
    parser.add_argument("--metadata", type=Path, help="JSON with revisions/hardware/settings to embed.")
    parser.add_argument(
        "--allow-different-data-roots",
        action="store_true",
        help="Pair runs whose manifests record different data roots. Only if the roots hold the same converted "
        "data (a copy): the script cannot verify that, and other data pairs unrelated clips.",
    )
    args = parser.parse_args()

    runs, manifests = {}, {}
    for spec in args.run:
        label, path = spec.split("=", 1)
        runs[label], manifests[label] = load_run(Path(path))
    settings = shared_settings(manifests, args.allow_different_data_roots)
    # Paired comparison: keep the samples every run has.
    common = set.intersection(*(set(r) for r in runs.values()))
    if not common:
        counts = ", ".join(f"{label}: {len(run)} samples" for label, run in runs.items())
        sys.exit(
            f"ERROR: the runs share no (split, seed, sample) keys ({counts}); nothing to compare. "
            "Evaluate all checkpoints with the same scripts/evaluate.sh settings."
        )
    # The same window of the same data has the same task in every run; if not, the manifests agree but the
    # data behind them does not (e.g. converted again in place between two evaluations).
    for key in sorted(common):
        tasks = {label: run[key]["task"] for label, run in runs.items()}
        if len(set(tasks.values())) > 1:
            sys.exit(
                f"ERROR: window {key[2]} of {key[0]}/seed_{key[1]} is a different clip in the runs (task "
                + ", ".join(f"{label}: {task}" for label, task in tasks.items())
                + "), so the runs were not evaluated on the same data although their manifests pass. Evaluate "
                "all checkpoints again on the same data, into fresh output directories."
            )
    dropped = {label: len(r) - len(common) for label, r in runs.items() if len(r) != len(common)}

    result: dict = {
        "runs": {},
        "paired_samples": len(common),
        "unpaired_samples_dropped": dropped,
        "shared_settings": settings,
    }
    for label, run in runs.items():
        per_split: dict = defaultdict(dict)
        for split in sorted({k[0] for k in common}):
            keys = sorted(k for k in common if k[0] == split)
            for metric in METRICS:
                if metric not in run[keys[0]]:
                    continue
                entry = {"all": stats([run[k][metric] for k in keys])}
                for task in TASKS:
                    task_keys = [k for k in keys if run[k]["task"] == task]
                    if task_keys:
                        entry[task] = stats([run[k][metric] for k in task_keys])
                # A reference evaluated without FULL_METRICS=1 has no SSIM/LPIPS to subtract.
                if args.reference and label != args.reference and metric in runs[args.reference][keys[0]]:
                    ref = runs[args.reference]
                    entry["delta_vs_" + args.reference] = stats([run[k][metric] - ref[k][metric] for k in keys])
                    # Paired difference per task (same clips, same seed).
                    entry["delta_vs_" + args.reference + "_by_task"] = {
                        task: stats([run[k][metric] - ref[k][metric] for k in keys if run[k]["task"] == task])
                        for task in TASKS
                        if any(run[k]["task"] == task for k in keys)
                    }
                per_split[split][metric] = entry
        result["runs"][label] = dict(per_split)
    if args.metadata:
        result["metadata"] = json.loads(args.metadata.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    # Markdown table for the README (PSNR, mean +- SEM over samples).
    splits = sorted({k[0] for k in common})
    print("| Run | " + " | ".join(f"{s} PSNR (dB)" for s in splits) + " |")
    print("|---|" + "---:|" * len(splits))
    for label in runs:
        cells = []
        for s in splits:
            e = result["runs"][label][s]["psnr"]["all"]
            cells.append(f"{e['mean']:.2f} ± {e['sem']:.2f} (n={e['n']})")
        print(f"| {label} | " + " | ".join(cells) + " |")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
