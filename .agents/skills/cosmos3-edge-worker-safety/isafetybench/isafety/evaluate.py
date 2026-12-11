# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Scoring for binary hazard-vs-normal classification.

The headline is **balanced accuracy** (mean of the two recalls), not plain
accuracy: the test split is 62% normal, so a model that always answers "normal"
scores 0.618 while being useless. Balanced accuracy puts that at 0.5, the same
as a coin flip, which is what it deserves.

Chance is 0.5 here. A binary score is not comparable to a multi-class one — do
not put these numbers in a column beside an 8-way result.

Two failure modes are reported separately from accuracy because they have
different causes and different fixes:

* **truncated** — the model never closed its ``<think>`` block, so there is no
  answer to score. A token-budget problem.
* **format** — an answer was produced but not as the requested JSON object.
"""

from __future__ import annotations

from collections import Counter

from .taxonomy import BY_ID, CHANCE_ACCURACY, CLASSES, parse_prediction

# "hazard" is the positive class for precision/recall: in a safety setting the
# asymmetry that matters is missing an incident.
POSITIVE_ID = 1


def score(predictions: dict[str, str], truth: dict[str, int],
          finished: dict[str, bool] | None = None) -> dict:
    """Score ``{clip_id: answer_text}`` against ``{clip_id: class_id}``."""
    finished = finished or {}
    missing = truth.keys() - predictions.keys()
    if missing:
        raise ValueError(f"missing predictions for {len(missing)} clips: {sorted(missing)[:5]}")

    per_class_total = Counter()
    per_class_hit = Counter()
    confusion = Counter()  # (truth, pred)
    num_json_ok = num_truncated = num_unparseable = 0
    rows = []

    for clip_id, gt in truth.items():
        text = predictions.get(clip_id)
        if text is None:
            continue
        pred, json_ok = parse_prediction(text)
        was_truncated = not finished.get(clip_id, True)

        per_class_total[gt] += 1
        num_json_ok += json_ok
        num_truncated += was_truncated
        if pred is None:
            num_unparseable += 1
        else:
            confusion[(gt, pred)] += 1
            if pred == gt:
                per_class_hit[gt] += 1

        rows.append({
            "clip_id": clip_id, "ground_truth": gt, "prediction": pred,
            "json_ok": json_ok, "truncated": was_truncated, "correct": pred == gt,
        })

    n = sum(per_class_total.values())
    if n == 0:
        raise ValueError("no predictions matched the ground-truth keys")

    recalls = {
        c.class_id: (per_class_hit[c.class_id] / per_class_total[c.class_id])
        if per_class_total[c.class_id] else None
        for c in CLASSES
    }
    seen = [r for r in recalls.values() if r is not None]

    # Positive-class (hazard) precision / recall / F1.
    tp = confusion[(POSITIVE_ID, POSITIVE_ID)]
    fp = sum(v for (t, p), v in confusion.items() if p == POSITIVE_ID and t != POSITIVE_ID)
    # An unparseable hazard is also a missed hazard, not an excluded example.
    fn = per_class_total[POSITIVE_ID] - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    hist = {c.class_id: 0 for c in CLASSES}
    for (_, pred), count in confusion.items():
        hist[pred] += count

    # A model that answers one label for everything can still look decent on
    # plain accuracy; surface it explicitly rather than making a reader infer it.
    collapsed = any(v == n for v in hist.values())

    return {
        "num_scored": n,
        "chance_accuracy": CHANCE_ACCURACY,
        "accuracy": sum(per_class_hit.values()) / n,
        "balanced_accuracy": sum(seen) / len(seen) if seen else 0.0,
        "hazard_precision": precision,
        "hazard_recall": recall,
        "hazard_f1": f1,
        "false_negatives": fn,   # missed hazards — the costly error
        "false_positives": fp,
        "json_parse_rate": num_json_ok / n,
        "truncation_rate": num_truncated / n,
        "num_unparseable": num_unparseable,
        "collapsed_to_one_label": collapsed,
        "per_class_recall": recalls,
        "per_class_support": {c.class_id: per_class_total[c.class_id] for c in CLASSES},
        "prediction_histogram": hist,
        "confusion": {f"{BY_ID[t].label}->{BY_ID[p].label}": v for (t, p), v in sorted(confusion.items())},
        "rows": rows,
    }


def _lookup(mapping: dict, class_id: int, default=None):
    """Read a per-class value whether the keys survived as ints or as strings."""
    if class_id in mapping:
        return mapping[class_id]
    return mapping.get(str(class_id), default)


def format_report(metrics: dict, title: str = "") -> str:
    lines = []
    if title:
        lines += [title, "=" * len(title)]
    lines += [
        f"scored                {metrics['num_scored']}",
        f"accuracy              {metrics['accuracy']:.3f}",
        f"balanced accuracy     {metrics['balanced_accuracy']:.3f}   (chance {metrics['chance_accuracy']:.2f})",
        f"hazard precision      {metrics['hazard_precision']:.3f}",
        f"hazard recall         {metrics['hazard_recall']:.3f}",
        f"hazard F1             {metrics['hazard_f1']:.3f}",
        f"missed hazards (FN)   {metrics['false_negatives']}",
        f"false alarms (FP)     {metrics['false_positives']}",
        f"JSON parse rate       {metrics['json_parse_rate']:.3f}",
        f"truncation rate       {metrics['truncation_rate']:.3f}",
    ]
    if metrics["collapsed_to_one_label"]:
        lines.append("WARNING: every prediction is the same label")
    lines += ["", f"{'label':<10}{'support':>9}{'recall':>9}{'predicted':>11}"]
    for c in CLASSES:
        # A JSON round-trip turns the int class keys into strings, so accept both
        # — this report is read from both in-memory results and metrics files.
        r = _lookup(metrics["per_class_recall"], c.class_id)
        support = _lookup(metrics["per_class_support"], c.class_id, 0)
        predicted = _lookup(metrics["prediction_histogram"], c.class_id, 0)
        r_str = f"{r:.3f}" if r is not None else "   --"
        lines.append(f"{c.label:<10}{support:>9}{r_str:>9}{predicted:>11}")
    lines += ["", "confusion: " + "  ".join(f"{k}={v}" for k, v in metrics["confusion"].items())]
    return "\n".join(lines)


def compare(before: dict, after: dict, label_before: str = "zero-shot",
            label_after: str = "post-trained") -> str:
    keys = [
        ("accuracy", "accuracy"),
        ("balanced_accuracy", "balanced accuracy"),
        ("hazard_recall", "hazard recall"),
        ("hazard_precision", "hazard precision"),
        ("hazard_f1", "hazard F1"),
        ("json_parse_rate", "JSON parse rate"),
        ("truncation_rate", "truncation rate"),
    ]
    width = max(len(name) for _, name in keys)
    lines = [f"{'metric':<{width}}  {label_before:>12}  {label_after:>12}  {'delta':>8}"]
    for key, name in keys:
        b, a = before[key], after[key]
        lines.append(f"{name:<{width}}  {b:>12.3f}  {a:>12.3f}  {a - b:>+8.3f}")
    lines.append(f"{'missed hazards':<{width}}  {before['false_negatives']:>12}  "
                 f"{after['false_negatives']:>12}  {after['false_negatives'] - before['false_negatives']:>+8}")
    return "\n".join(lines)
