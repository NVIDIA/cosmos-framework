# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Audit synchronous GSPO updates from the run history and detached per-pack diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _distribution(values: np.ndarray) -> dict[str, float]:
    p95, p99 = np.percentile(values, [95, 99])
    return {
        "mean": float(values.mean(dtype=np.float64)),
        "p95": float(p95),
        "p99": float(p99),
        "max": float(values.max()),
    }


def _index(directory: Path) -> dict[str, Path]:
    by_row: dict[str, Path] = {}
    for path in directory.glob("*.npz"):
        with np.load(path, allow_pickle=False) as data:
            for key in data["row_ids"]:
                if key in by_row:
                    raise ValueError(f"Repeated diagnostic row {key}, use a fresh audit directory per attempt")
                by_row[key] = path

    return by_row


def summarize(progress: Path, directory: Path) -> list[dict[str, Any]]:
    """Match by step and row ID, with a flat-directory fallback for existing runs."""
    legacy = _index(directory)
    results = []
    for step in json.loads(progress.read_bytes())["history"]:
        if not step["counted"]:
            continue
        step_dir = directory / f"step-{step['step']:06d}"
        by_row = _index(step_dir) if step_dir.is_dir() else legacy
        train = step["publication"]["train"]
        metrics = train["metrics"]
        ids = [
            row
            for micro in train["micro_rank_row_ids"]
            for pack in micro
            for row in (pack if isinstance(pack, list) else [pack])
            if row is not None
        ]
        expected = set(ids)
        if not ids or len(expected) != len(ids) or len(expected) != train["rows"] or not expected.issubset(by_row):
            raise ValueError(f"Step {step['step']} has missing or duplicated rows")
        gaps, penalties, advantages = [], [], []
        clipped = nonfinite = 0
        row_gap = pg = weighted_kl = denom = 0.0
        for path in sorted({by_row[row] for row in ids}):
            with np.load(path, allow_pickle=False) as data:
                counts, gap, kl = data["counts"], data["gap"], data["kl"]
                if not set(data["row_ids"]).issubset(expected) or sum(counts) != len(gap) or len(gap) != len(kl):
                    raise ValueError("Unexpected pack or inconsistent token counts")
                nonfinite += int(data["nonfinite"])
                if nonfinite or not (np.isfinite(kl).all() and np.isfinite(gap).all()):
                    raise ValueError(f"Non-finite score in step {step['step']}")
                limit = float(data["clamp"])
                clipped += int((kl >= limit).sum())
                offsets = np.cumsum(counts) - counts
                row_gap += float((np.add.reduceat(gap, offsets, dtype=np.float64) / counts).sum())
                # The detached-current ratio equals one, so each token's term is -advantage times its TIS / MIS
                # weight (ones without a correction; audits written before the weight was saved count each token
                # once). Use the original loss divisors and row weights.
                weight = data["behavior_weight"] if "behavior_weight" in data.files else np.ones_like(gap)
                if len(weight) != len(gap):
                    raise ValueError("Unexpected pack or inconsistent token counts")
                token_weight = np.add.reduceat(weight, offsets, dtype=np.float64)
                pg -= float(np.sum(data["advantages"] * token_weight / data["divisors"]))
                terms = np.add.reduceat(np.minimum(kl, limit), offsets, dtype=np.float64)
                weighted_kl += float(data["beta"]) * float((terms / data["divisors"]).sum())
                denom += float(data["weights"].sum())
                gaps.append(gap)
                penalties.append(kl)
                advantages.append(data["advantages"])
        gap = np.concatenate(gaps)
        kl = np.concatenate(penalties)
        adv = np.concatenate(advantages)
        if len(gap) != train["trained_tokens"] or denom <= 0 or not np.isfinite(adv).all():
            raise ValueError("Invalid reduction or incomplete token coverage")
        row_gap /= len(ids)
        if not np.isclose(row_gap, metrics["train/train_rollout_logprob_abs_diff"], rtol=1e-4, atol=1e-7):
            raise ValueError("Per-row logprob gap disagrees with trainer aggregation")
        rewards = step["agent_timeout_rewards"]
        results.append(
            {
                "step": step["step"],
                "rollout_version": step["weight_version"],
                "rows": len(ids),
                "tokens": len(gap),
                "groups": step["groups"],
                "informative_groups": step["informative_groups"],
                "raw_reward": rewards["raw_mean"],
                "train_reward": rewards["train_mean"],
                "filtered": rewards["filtered"],
                "truncated_episodes": step["truncated_episodes"],
                "nonfinite_scores": nonfinite,
                "policy_gradient_loss": pg / denom,
                "weighted_kl_loss": weighted_kl / denom,
                "advantage_mean": float(adv.mean()),
                "advantage_std": float(adv.std()),
                "logprob_gap_by_row": row_gap,
                "logprob_gap_by_token": _distribution(gap),
                "gap_gt_0p5_fraction": float((gap > 0.5).mean()),
                "kl_before_value_clamp": _distribution(kl),
                "kl_at_cap_fraction": clipped / len(kl),
                "trainer": {k: v for k, v in metrics.items() if k.startswith(("train/", "optim/"))},
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.progress, args.diagnostics), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
