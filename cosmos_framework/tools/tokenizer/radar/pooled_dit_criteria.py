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

"""Pooled late-window success rule for a DiT radar arm against a control arm.

Every KPI draw of each arm in its iteration window is pooled from the ``dit_sensor_kpis`` cache, and the F1 of the
pooled counts is compared. **Every clip carries the same weight, whatever its number of draws**: a clip's additive
counts (true positives, generated and real points) are averaged over its draws before they are pooled over clips, so
generating too many or too few points still costs F1, but drawing a clip more often in one arm (several re-sample
steps, failed dumps, other cache labels) cannot move an arm's F1 or the verdict. With the same number of draws per clip
this is exactly the pooling of every draw.

The primary metric is ``sn_k3_noel``: one-to-one sensor-noise matching at 3 sigma on range, azimuth and wrap-aware
Doppler, without an elevation gate. The previous metrics, ``sn_k3`` (the same with a 3-sigma elevation gate) and the
strict joint matching (+-2 cells, 0.3 m/s), are kept as secondary outputs.
The comparison population and the 95% CI of ``arm - control`` (cluster bootstrap, 2000 reps, seed 0) depend on the
clips the two arms drew:

* **paired by clip** when at least 80% of each arm's clips are shared: only the shared clips are compared, each with
  weight 1 in both arms, and the bootstrap resamples shared clips;
* **unpaired, drive-level** when the arms share no clip: every clip is compared with weight 1, and each arm is
  resampled by drive (clip-key prefix) independently, a drive carrying all of its clips. Drives are not normalised:
  the estimand stays the clip-weighted F1 of the arm's clips (the point estimate and the paired mode's), and the drive
  is only the resampling cluster for the dependence between clips of one drive. Weighting drives equally would instead
  let a drive with one clip count as much as one with ten;
* otherwise (partial overlap) the verdict is ``INCOMPLETE``: neither population describes both arms.

The reported F1s and their difference are always those of the population the CI is computed on; the clip-weighted
F1s of all loaded clips are reported beside them for information (``all_draws``).

``verdict_primary`` (F1-first, the decision): PASS when the 95% CI of the ``sn_k3_noel`` F1 difference is above 0,
FAIL otherwise; the point ratio and the Doppler W1 below are reported as non-gating flags. The headline beside it,
``f1_over_ceiling``, is each arm's ``sn_k3_noel`` F1 as a fraction of its real-vs-real lag-1 ceiling (the same metric
between two real scans 0.05 s apart on the same clips), with CIs and the difference CI from the same bootstrap draws.

``verdict`` (the previous full rule, secondary) needs all of:

1. both difference CIs above 0 (the arm is better on ``sn_k3`` and on ``strict``);
2. a point ratio closer to 1 than the control's: median over the compared draws of ``n_pred / n_gt`` (in ``|log|``),
   each draw weighted by 1 / its clip's number of draws (the same population and clip weights as the F1s);
3. a Doppler W1 (true ``A``) no worse than the control's x 1.05: the mean over the requested windows of
   ``score_dit_radar`` results (``<results>[label][window]["dit"]["doppler_w1_true_a"]``). Every requested window must
   be present and finite in both arms; otherwise the verdict is ``INCOMPLETE`` and the missing windows are reported.
   These results weight all of a window's draws equally, so the verdict is also ``INCOMPLETE`` when they do not
   describe the compared clips with equal weights: the compared draws are a subset (pairing dropped unshared clips,
   or a ``--prefix`` / parity filter is set), or the clips of an arm have unequal numbers of draws.

usage:
    python -m cosmos_framework.tools.tokenizer.radar.pooled_dit_criteria ARM CONTROL --cache DIR
        --results RESULTS.json [--arm-iters 7500:10000] [--control-iters 7500:10000] [--prefix all]
        [--doppler-windows w8k,w9k,w10k] [--json OUT]

``ARM`` / ``CONTROL`` are cache labels; several labels joined by commas pool, e.g., two re-sample steps of one arm.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cosmos_framework.evaluation.tokenizer.radar.sensor_noise import PRIMARY
from cosmos_framework.tools.tokenizer.radar.dit_sensor_kpis import PREFIX_GROUPS, cached_entries

DOPPLER_TOLERANCE = 0.05
METRICS = ("sn_k3", "strict")  # the previous full rule's metrics
CEILING = ("ceiling_tp", "ceiling_n_pred", "ceiling_n_gt")
COUNTS = ("n_pred", "n_gt", f"{PRIMARY}_tp", "sn_k3_tp", "strict_tp", *CEILING)  # additive per draw
PAIRED_SHARE = 0.8
PAIRED, UNPAIRED = "paired by clip", "unpaired, drive-level"


def load_draws(
    cache: Path, labels: str, lo: int, hi: int, prefix: str = "all", parity: int | None = None
) -> list[dict[str, Any]]:
    """Pooled counts per draw: ``{key, drive, iter, n_pred, n_gt, sn_k3_noel_tp, sn_k3_tp, strict_tp}`` of the ``dit``
    scans and the ``sn_k3_noel`` counts of the real-vs-real lag-1 scans (``ceiling_tp``, ``ceiling_n_pred``,
    ``ceiling_n_gt``)."""
    keep = PREFIX_GROUPS[prefix]
    out = []
    for label in sorted(labels.split(",")):
        for it, s in cached_entries(cache, label, lo, hi):  # only entries whose dump still exists unchanged
            if (parity is not None and (it // 500) % 2 != parity) or (keep is not None and s["prefix"] not in keep):
                continue
            keys = ("n_pred", "n_gt", f"{PRIMARY}_tp", "sn_k3_tp", "strict_tp")
            totals = {k: sum(row.get(k, 0) for row in s["dit"]) for k in keys}
            for name, k in zip(CEILING, (f"{PRIMARY}_tp", "n_pred", "n_gt")):
                totals[name] = sum(row.get(k, 0) for row in s["real_lag1"])
            out.append({"key": s["key"], "drive": s["key"].split("_")[0], "iter": it, **totals})
    return out


def clip_units(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One unit per clip (in order of first draw): the clip's additive :data:`COUNTS` averaged over its draws, and its
    draws' point ratios with the same weight.

    The average is kept exact in integers: every clip's summed counts are scaled by ``weight = L / draws`` with ``L``
    the least common multiple of the draw counts, a common factor that no F1 or ratio depends on. With the same number
    of draws per clip every weight is 1 and a unit is the plain sum of its draws."""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_key.setdefault(r["key"], []).append(r)
    scale = math.lcm(*(len(draws) for draws in by_key.values())) if by_key else 1
    units = []
    for key, draws in by_key.items():
        weight = scale // len(draws)
        unit = {"key": key, "drive": draws[0]["drive"], "draws": len(draws), "weight": weight,
                "ratios": [r["n_pred"] / r["n_gt"] for r in draws if r["n_gt"]]}  # fmt: skip
        unit.update({k: weight * sum(r[k] for r in draws) for k in COUNTS})
        units.append(unit)
    return units


def pooled_f1(rows: list[dict[str, Any]], metric: str) -> float:
    tp = sum(r[f"{metric}_tp"] for r in rows)
    n = sum(r["n_pred"] + r["n_gt"] for r in rows)
    return 2 * tp / n if n else float("nan")


def f1_over_ceiling(rows: list[dict[str, Any]]) -> float:
    """Pooled ``sn_k3_noel`` F1 of the DiT over the pooled real-vs-real lag-1 F1 of the same draws."""
    tp, n_pred, n_gt = (sum(r[k] for r in rows) for k in CEILING)
    ceiling = 2 * tp / (n_pred + n_gt) if n_pred + n_gt else float("nan")
    return pooled_f1(rows, PRIMARY) / ceiling if ceiling else float("nan")


def point_ratio(units: list[dict[str, Any]]) -> float:
    """Median of the draws' ``n_pred / n_gt`` over :func:`clip_units`, each draw weighted by its clip's ``weight`` (the
    median of the list in which each draw appears ``weight`` times; ``np.median`` of the draws when every weight
    is 1)."""
    pairs = sorted((ratio, u["weight"]) for u in units for ratio in u["ratios"])
    total = sum(w for _, w in pairs)
    if not total:
        return float("nan")

    def at(position: int) -> float:
        seen = 0
        for value, w in pairs:
            seen += w
            if seen > position:
                return value
        raise AssertionError(position)

    return (at((total - 1) // 2) + at(total // 2)) / 2


def clip_overlap(arm: list[dict[str, Any]], control: list[dict[str, Any]]) -> dict[str, Any]:
    """Shared clips and the share of each arm's clips that the other arm also drew; the comparison mode."""
    keys_a, keys_c = {r["key"] for r in arm}, {r["key"] for r in control}
    shared = sorted(keys_a & keys_c)
    share_a = len(shared) / len(keys_a) if keys_a else 0.0
    share_c = len(shared) / len(keys_c) if keys_c else 0.0
    if share_a >= PAIRED_SHARE and share_c >= PAIRED_SHARE:
        mode = PAIRED
    elif not shared:
        mode = UNPAIRED
    else:
        mode = None
    return {"shared": shared, "share_arm": share_a, "share_control": share_c, "mode": mode}


def bootstrap(
    arm: list[dict[str, Any]], control: list[dict[str, Any]], paired: bool, reps: int = 2000, seed: int = 0
) -> dict[str, list[float]]:
    """95% CIs over the given (already restricted) :func:`clip_units`, from one set of bootstrap draws: the pooled-F1
    difference per metric (``sn_k3_noel``, ``sn_k3``, ``strict``) and, for :func:`f1_over_ceiling`, each arm's value
    (``ceiling_arm``, ``ceiling_control``) and their difference (``ceiling_diff``). Paired: shared clips are
    resampled, each with its unit in both arms. Unpaired: each arm's drives are resampled, each with all its units."""
    rng = np.random.default_rng(seed)
    shared = sorted({r["key"] for r in arm} & {r["key"] for r in control})
    stats = (PRIMARY, *METRICS, "ceiling_arm", "ceiling_control", "ceiling_diff")
    diffs: dict[str, list[float]] = {m: [] for m in stats}

    def add(ra: list[dict[str, Any]], rc: list[dict[str, Any]]) -> None:
        for m in (PRIMARY, *METRICS):
            diffs[m].append(pooled_f1(ra, m) - pooled_f1(rc, m))
        a, c = f1_over_ceiling(ra), f1_over_ceiling(rc)
        diffs["ceiling_arm"].append(a)
        diffs["ceiling_control"].append(c)
        diffs["ceiling_diff"].append(a - c)

    if paired:
        by_key_a, by_key_c = {u["key"]: u for u in arm}, {u["key"]: u for u in control}
        for _ in range(reps):
            ks = rng.choice(len(shared), len(shared))
            add([by_key_a[shared[i]] for i in ks], [by_key_c[shared[i]] for i in ks])
    else:

        def by_drive(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
            groups: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                groups.setdefault(r["drive"], []).append(r)
            return list(groups.values())

        ga, gc = by_drive(arm), by_drive(control)
        for _ in range(reps):
            ra = [r for i in rng.choice(len(ga), len(ga)) for r in ga[i]]
            rc = [r for i in rng.choice(len(gc), len(gc)) for r in gc[i]]
            add(ra, rc)
    return {m: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for m, v in diffs.items()}


def doppler_w1(results: dict[str, Any], label: str, windows: list[str]) -> dict[str, Any]:
    """Mean Doppler W1 over ``windows`` (``None`` unless every window has a finite value) and the missing windows."""
    rows = results.get(label, {})
    values, missing = [], []
    for w in windows:
        value = (rows.get(w, {}).get("dit") or {}).get("doppler_w1_true_a")
        if value is None or not math.isfinite(float(value)):
            missing.append(w)
        else:
            values.append(float(value))
    return {"mean": None if missing else float(np.mean(values)), "windows": list(windows), "missing": missing}


def evaluate(
    arm: list[dict[str, Any]],
    control: list[dict[str, Any]],
    doppler_arm: dict[str, Any],
    doppler_control: dict[str, Any],
    draws_filtered: bool = False,
) -> dict[str, Any]:
    """The rule's checks and verdict for pooled draws of two arms (see the module docstring).

    ``doppler_arm`` / ``doppler_control`` are :func:`doppler_w1` results over the same requested windows, computed on
    all of each window's draws. ``draws_filtered`` is True when ``arm`` / ``control`` were loaded with a prefix or
    parity filter, so those results do not describe them.
    """
    out: dict[str, Any] = {"n_arm": len(arm), "n_control": len(control)}
    if not arm or not control:
        out["verdict_primary"] = out["verdict"] = "NO DATA"
        return out
    overlap = clip_overlap(arm, control)
    out.update(
        shared_clips=len(overlap["shared"]),
        shared_share_arm=overlap["share_arm"],
        shared_share_control=overlap["share_control"],
        all_draws={
            m: {"arm": pooled_f1(clip_units(arm), m), "control": pooled_f1(clip_units(control), m)}
            for m in (PRIMARY, *METRICS)
        },
    )
    reasons = []
    if overlap["mode"] is None:
        reasons.append(
            f"partial clip overlap ({overlap['share_arm']:.0%} of the arm's clips, {overlap['share_control']:.0%} "
            f"of the control's): pairing needs >= {PAIRED_SHARE:.0%} in both arms, drive-level resampling needs none"
        )
    for name, d in (("arm", doppler_arm), ("control", doppler_control)):
        if d["missing"]:
            reasons.append(f"Doppler W1 missing for the {name} in windows {d['missing']}")
    out["doppler"] = {
        "arm": doppler_arm["mean"],
        "control": doppler_control["mean"],
        "windows": doppler_arm["windows"],
        "missing_arm": doppler_arm["missing"],
        "missing_control": doppler_control["missing"],
        "ok": doppler_arm["mean"] is not None
        and doppler_control["mean"] is not None
        and doppler_arm["mean"] <= doppler_control["mean"] * (1 + DOPPLER_TOLERANCE),
    }
    if overlap["mode"] is None:
        out["mode"] = "partial overlap"
        out["verdict_primary"] = out["verdict"] = "INCOMPLETE"
        out["reasons"] = reasons
        return out
    paired = overlap["mode"] == PAIRED
    n_loaded = len(arm) + len(control)
    if paired:  # the compared population is the shared clips' draws, in both arms
        keep = set(overlap["shared"])
        arm = [r for r in arm if r["key"] in keep]
        control = [r for r in control if r["key"] in keep]
    units_arm, units_control = clip_units(arm), clip_units(control)
    exposure = {
        name: sorted({u["draws"] for u in units}) for name, units in (("arm", units_arm), ("control", units_control))
    }
    out.update(mode=overlap["mode"], n_compared_arm=len(arm), n_compared_control=len(control),
               clips_compared={"arm": len(units_arm), "control": len(units_control)},
               draws_per_clip={name: [d[0], d[-1]] for name, d in exposure.items()})  # fmt: skip
    # The Doppler W1 results weight every draw of a window equally: they describe the compared clips (equal weights)
    # only when no draw was dropped and every clip of an arm has the same number of draws.
    causes = []
    if draws_filtered:
        causes.append("prefix / parity filter")
    if len(arm) + len(control) != n_loaded:
        causes.append("unshared clips dropped by pairing")
    if any(len(d) > 1 for d in exposure.values()):
        causes.append(
            f"unequal draws per clip: arm {exposure['arm'][0]}-{exposure['arm'][-1]}, "
            f"control {exposure['control'][0]}-{exposure['control'][-1]}"
        )
    out["doppler"]["describes_compared_draws"] = not causes
    if causes:
        reasons.append(
            "Doppler W1 weights all of each window's draws equally, not the compared clips (" + "; ".join(causes) + ")"
        )
    arm, control = units_arm, units_control
    ci = bootstrap(arm, control, paired)
    for m in (PRIMARY, *METRICS):
        a, c = pooled_f1(arm, m), pooled_f1(control, m)
        out[m] = {"arm": a, "control": c, "diff": a - c, "ci95": ci[m], "ok": ci[m][0] > 0}
    a, c = f1_over_ceiling(arm), f1_over_ceiling(control)
    out["f1_over_ceiling"] = {"arm": a, "arm_ci95": ci["ceiling_arm"], "control": c,
                              "control_ci95": ci["ceiling_control"], "diff": a - c, "ci95": ci["ceiling_diff"]}  # fmt: skip
    out["verdict_primary"] = "PASS" if out[PRIMARY]["ok"] else "FAIL"

    def log_ratio(r: float) -> float:
        return abs(math.log(max(r, 1e-6)))

    ra, rc = point_ratio(arm), point_ratio(control)
    out["point_ratio"] = {"arm": ra, "control": rc, "ok": log_ratio(ra) < log_ratio(rc)}
    if reasons:
        out["verdict"] = "INCOMPLETE"
        out["reasons"] = reasons
        return out
    ok = all(out[k]["ok"] for k in (*METRICS, "point_ratio", "doppler"))
    out["verdict"] = "PASS" if ok else "FAIL"
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arm")
    p.add_argument("control")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True, help="score_dit_radar results JSON (Doppler W1 per window)")
    p.add_argument("--arm-iters", default="7500:10000")
    p.add_argument("--control-iters", default="7500:10000")
    p.add_argument("--arm-parity", type=int)
    p.add_argument("--control-parity", type=int)
    p.add_argument("--doppler-windows", default="w8k,w9k,w10k")
    p.add_argument("--arm-results-label")
    p.add_argument("--control-results-label")
    p.add_argument("--prefix", default="all", choices=sorted(PREFIX_GROUPS))
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    alo, ahi = (int(v) for v in a.arm_iters.split(":"))
    clo, chi = (int(v) for v in a.control_iters.split(":"))
    arm = load_draws(a.cache, a.arm, alo, ahi, a.prefix, a.arm_parity)
    control = load_draws(a.cache, a.control, clo, chi, a.prefix, a.control_parity)
    results = json.loads(a.results.read_text())
    windows = a.doppler_windows.split(",")
    out = {"prefix": a.prefix, "arm": a.arm, "control": a.control, "arm_iters": [alo, ahi], "control_iters": [clo, chi]}
    out |= evaluate(
        arm,
        control,
        doppler_w1(results, a.arm_results_label or a.arm, windows),
        doppler_w1(results, a.control_results_label or a.control, windows),
        draws_filtered=a.prefix != "all" or a.arm_parity is not None or a.control_parity is not None,
    )
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
