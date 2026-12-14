# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Render the README results table from the metrics JSON in ``results/``.

Generated rather than hand-copied, so the published table cannot drift from the
runs that produced it.
"""

from __future__ import annotations

import json
from pathlib import Path

from .taxonomy import CHANCE_ACCURACY, CLASSES

START = "<!-- RESULTS_TABLE_START -->"
END = "<!-- RESULTS_TABLE_END -->"

# Missing files are skipped, so the table renders from a partial pipeline run.
RUNS = [
    ("metrics_zeroshot", "zero-shot"),
    ("metrics_sft", "SFT"),
    ("metrics_sft_balanced", "SFT + balanced"),
    ("metrics_lora", "LoRA"),
    ("metrics_lora_balanced", "LoRA + balanced"),
]

HEADLINE = [
    ("accuracy", "Accuracy", "{:.3f}", True),
    ("balanced_accuracy", "**Balanced accuracy**", "**{:.3f}**", True),
    ("hazard_recall", "Hazard recall", "{:.3f}", True),
    ("hazard_precision", "Hazard precision", "{:.3f}", True),
    ("hazard_f1", "Hazard F1", "{:.3f}", True),
    ("false_negatives", "Missed hazards", "{}", False),
    ("json_parse_rate", "JSON parse rate", "{:.3f}", True),
    ("truncation_rate", "Truncation rate", "{:.3f}", False),
    ("seconds_per_clip", "Seconds / clip", "{}", False),
]


def _load(results_dir: Path) -> list[tuple[str, dict]]:
    found = []
    for stem, label in RUNS:
        path = results_dir / f"{stem}.json"
        if path.exists():
            found.append((label, json.loads(path.read_text())))
    return found


def render(results_dir: str | Path) -> str:
    results_dir = Path(results_dir)
    runs = _load(results_dir)
    if not runs:
        return "_No metrics found — run the pipeline._"

    labels = [label for label, _ in runs]
    lines = [
        f"Binary hazard vs normal on the 165-clip held-out test split. "
        f"**Chance is {CHANCE_ACCURACY:.2f}**.",
        "",
        "| Metric | " + " | ".join(labels) + " |",
        "|---|" + "|".join(["---:"] * len(labels)) + "|",
    ]
    for key, label, fmt, higher_better in HEADLINE:
        values = [m.get(key) for _, m in runs]
        numeric = [v for v in values if isinstance(v, (int, float))]
        best = (max(numeric) if higher_better else min(numeric)) if numeric else None
        cells = []
        for v in values:
            if v is None:
                cells.append("—")
            else:
                text = fmt.format(v)
                cells.append(f"**{text}**" if v == best and "**" not in fmt and len(numeric) > 1 else text)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    collapsed = ["yes" if m.get("collapsed_to_one_label") else "no" for _, m in runs]
    lines.append("| Collapsed to one label | " + " | ".join(collapsed) + " |")

    lines += ["", "Per-class recall (test support in brackets):", "",
              "| Class | Support | " + " | ".join(labels) + " |",
              "|---|---:|" + "|".join(["---:"] * len(labels)) + "|"]
    support = runs[0][1].get("per_class_support", {})
    for cls in CLASSES:
        key = str(cls.class_id)
        sup = support.get(key, support.get(cls.class_id, "—"))
        cells = []
        for _, m in runs:
            recalls = m.get("per_class_recall", {})
            v = recalls.get(key, recalls.get(cls.class_id))
            cells.append("—" if v is None else f"{v:.3f}")
        lines.append(f"| {cls.label} | {sup} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def update_readme(readme_path: str | Path, results_dir: str | Path) -> bool:
    readme_path = Path(readme_path)
    text = readme_path.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{readme_path} has no {START} / {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    new_text = f"{head}{START}\n{render(results_dir)}\n{END}{tail}"
    if new_text == text:
        return False
    readme_path.write_text(new_text)
    return True
