# Radar world model headline KPI (`dit_headline_kpi.py`)

This tool computes the single number we use to decide whether a new camera-to-radar world model is better than the
previous one. It reports that number for three groups of test clips and gives each comparison a 95% confidence
interval.

## Background, in plain terms

- The **world model** (a diffusion transformer, "DiT") looks at the car's camera video and generates the radar scans
  the car's front radar would have measured. The radar scans are compressed and decompressed by a learned **radar
  tokenizer**. Models are named by the tokenizer and the training step of each part, for example "v8 tokenizer 30k
  RAW, DiT 10k" (tokenizer trained for 30,000 steps, raw rather than averaged weights; DiT trained for 10,000 steps).
- A radar scan is a list of points. Each point has a **range** (distance), an **azimuth** (left/right angle) and a
  **Doppler** speed (how fast it approaches or recedes).
- **Strict F1 (Range/Azi/Dop, true Amb)** pairs every generated point with at most one real point. A pair counts only
  if range, azimuth and Doppler all agree within the official tolerance window, called the gate (gate v2,
  `sn_snrrange_sd` in [`../evaluation/sensor_noise.py`](../../../evaluation/tokenizer/radar/sensor_noise.py): range and azimuth windows
  fitted to the real radar's scan-to-scan scatter by SNR and range, wider for weak, noisy returns). It replaced gate v1,
  `sn_osnr_sd`; `--gate s` on gate v1 count files reproduces every number published under it. Doppler is
  compared on the radar's own wrapped scale, using the true per-scan ambiguity ("Amb"). F1 = 2 × matched pairs ÷
  (generated points + real points), so a model is penalised both for missing points and for inventing points.
- The real radar does not repeat itself exactly either. The **ceiling** is the Strict F1 of the *previous real scan*
  (corrected for the car's own motion) against the current real scan: the best score one can expect. Two definitions
  exist (`--ceiling`, see "Ceiling definitions" below): `ceiling_v2`, the default, and `ceiling_v1`, which reproduces
  every number published before 2026-11-05.
- **Headline = Strict F1 ÷ ceiling.** 1.0 would mean "as close to the real scan as the radar is to itself".

## The split by radar history

Each test clip comes from a fixed list of clips (the held-out fixed-clip manifest). Each entry records how many clean
camera frames were given to the model before the scored window (`camera_condition_latents`). Clips with 0 have no
camera or radar history: the model generates the radar from scratch. Clips with 1 or more also give the model 3–5
real radar scans first, which makes the task much easier. Mixing the two groups hides how well the model does on its
own, so the tool always reports, in this order:

| Subset                          | Clips (held-out set)                 | Role                          |
| ------------------------------- | ------------------------------------ | ----------------------------- |
| `no_prefix`, "No radar history" | `camera_condition_latents` = 0 (256) | **primary headline**          |
| `prefix`, "With radar history"  | `camera_condition_latents` ≥ 1 (127) | secondary                     |
| `all`, "All clips"              | every clip (383)                     | the headline before the split |

Each subset computes the Strict F1 **and** the ceiling over its own clips only.

```mermaid
flowchart LR
    M[Held-out clip list<br/>with history per clip] --> S{Split clips}
    C1[Per-clip match counts<br/>model A] --> S
    C2[Per-clip match counts<br/>model B] --> S
    S --> N[No radar history]
    S --> P[With radar history]
    S --> A[All clips]
    N & P & A --> K[Sum counts over the subset<br/>Strict F1 / ceiling]
    K --> B[Paired drive bootstrap<br/>2,000 resamples, seed 0]
    B --> O[Per subset: A, B, A − B, 95% CI,<br/>sample size and floor check]
```

## Confidence intervals and sample-size floor

- A comparison of model A with model B uses only the clips both models scored, so the two models are compared on
  exactly the same scans (a *paired* comparison).
- The 95% confidence interval of A − B comes from a **drive bootstrap**. Each of 2,000 resamples (seed 0) draws the
  test drives with replacement, and every clip of a drawn drive comes along. This respects that clips from one drive
  are alike. A drive is the clip key up to its first `_`; a clip key that is not `<drive>_<start>_<end>` is an
  error, since it would mis-count drives. The resampling is done inside each subset.
- The verdict is "A higher" when the whole interval is above 0, "B higher" when it is below 0, and "n.s." (not
  significant) otherwise. When no resample defines the difference (every resample drew only drives whose ceiling is
  zero), the interval and the verdict are `null`.
- **Display floor:** a subset number is only a result when each model has at least 1,000 scored scans, 100,000 real
  points, 50 clips and 50 drives in it. The intervals resample whole drives, so many clips from a few drives would
  pass the other limits yet give an interval that is too narrow. A smaller subset keeps its sample size, with
  `floor_ok: false` and "BELOW FLOOR" in the table, but it is never a result: every Strict F1 number of it (headline,
  F1, ceiling, precision, recall, persistent-point reads; for a pair also each difference and interval, and the
  verdict) is `null` in the main blocks and "appendix" in the main table. Those numbers are not dropped: they are
  listed in a separate `appendix_below_floor` section of the JSON and an "Appendix: not a result (below the display
  floor, or not at a calibrated cut-off)" section at the end of the table, each with its sample size (clips, drives, scans, real points) and
  `floor_ok: false` and the subset's pooled raw counters (`pooled_counts`; for a pair, per model on the shared
  clips), for things that are not good enough to headline. A subset whose ceiling is zero (no
  real-vs-real match) is an error at or above the floor; below it, its headline is undefined (`null`) and its other
  numbers go to the appendix as usual. The cut-off sweep treats its density-matched headline the same way. `--fail-below-floor` exits with code 2 when any
  subset is not a result: below the floor, or (see below) not at a calibrated cut-off. `--min-scans`,
  `--min-real-points`, `--min-clips` and `--min-drives` can only raise the floor; a value below it is refused (both
  this tool and the cut-off sweep). `--show-below-floor` no longer has an effect (kept so older command lines still run). The
  cut-off sweep (`dit_cutoff_sweep.py`) follows the same rule per point set: an `indicative` point set's numbers (max
  F1, cut-off and ratio at the max, AP, density-matched F1 and ratio, curves, the cut-off gap, pair differences and
  verdicts, and the density-matched headline when the overall set is indicative) move to its `appendix_below_floor`
  with the set's sample size; decision-grade output is unchanged.
- **Calibrated cut-off:** a model's numbers are a result only when its points were decoded at its density-matched
  cut-off τ\* (never a fixed default such as the tokenizer's 0.5 validity threshold). Each model's cut-off comes from
  `--cutoff-manifest ARM=…/MANIFEST.json` (the calibrated re-decode's manifest; the published count files record none,
  so pass it for them) or from the `cutoff` field of its count files (written by `dit_headline_counts`). A model with
  neither, or with a cut-off whose mode is not `density`, has every number, and every pair it is in, moved to the
  appendix labelled "not at a calibrated cut-off: …", at any sample size. The table and `meta.cutoffs` always say
  which cut-off each model was read at. A τ\* at the end of the calibration's cut-off grid (0.05 to 0.95; V1's is
  0.95) is clamped there, not a true density match (the model has too many points even at the top): it is still
  used, but labelled "clamped at the top of the cut-off grid: not a true density match" in the table and in
  `meta.cutoffs[ARM].edge`, in every arm and pair block of that model (`cutoff_edge`) and on its table rows (and in the
  sweep's `density_cutoff_edge`, judged on the grid of its own count files). The scorer takes the edge the manifest
  records (`calibration.density_edge`) when there is one; a tau exactly at 0.05 or 0.95, the grid the radar team's
  calibration uses, is the fallback for manifests that do not record it (the published ones). The cut-off sweep needs no such check: its count files carry the model's
  `density_cutoff` by construction and its headline is the density-matched point.
- **Clip coverage:** each model's row gives the manifest's clips in the subset (`manifest_clips`) and how many that
  model did not score (`missing_clips`, also shown in the table). Two models with different missing clips are not on
  the same clips, so compare them with the paired table, which also reports `clips_only_in_a` / `clips_only_in_b`.
  Clips and drives everywhere (sample sizes, pairs, `missing_clips`, `clips_only_in_a` / `clips_only_in_b`, and the
  cut-off sweep's) count scored clips only: a count file with `all|scans` 0 is no clip.

## Example: v8 tokenizer 30k RAW vs V1 tokenizer (both DiT 10k)

With the default ceiling (`ceiling_v2`), the official gate v2 (`sn_snrrange_sd`), 383 held-out clips:

| Subset                                | V1 → v8 tokenizer 30k RAW | Difference [95% CI]        |
| ------------------------------------- | ------------------------- | -------------------------- |
| No radar history (256 clips, primary) | 0.2352 → 0.2674           | +0.0322 [+0.0230, +0.0416] |
| With radar history (127 clips)        | 0.4431 → 0.5311           | +0.0879 [+0.0741, +0.1006] |
| All clips (383 clips)                 | 0.3040 → 0.3544           | +0.0503 [+0.0416, +0.0587] |

Gate v1 (`sn_osnr_sd`; count files from `dit_headline_counts --gate-metric sn_osnr_sd`, read with `--gate s`) reproduces
the numbers published under it: no radar history 0.2328 → 0.2689, +0.0361 [+0.0265, +0.0460]; with radar history
0.4450 → 0.5389; all clips 0.3030 → 0.3580, +0.0549 [+0.0461, +0.0635].

Under gate v1, `--ceiling ceiling_v1` reproduces the earlier published values (no history 0.2347 → 0.2708, +0.0361 [+0.0264, +0.0461];
with history 0.4476 → 0.5400; all 0.3053 → 0.3599). The figure was drawn with `ceiling_v1`:

![Headline per subset and the paired difference with its 95% CI (ceiling_v1)](docs/dit_headline_kpi_example.svg)

Every subset passes the floor (no radar history: 3,072 scans, 1.41M real points; with radar history: 1,524 scans,
0.70M real points). Every DiT, and the V1 tokenizer, was trained on data from these test drives (only tokenizers v4 and
later held them out), so this set ranks models fairly but does not show generalisation to unseen drives.

## Running it

```bash
python -m cosmos_framework.tools.tokenizer.radar.dit_headline_kpi \
    --manifest FIXED-CLIP-MANIFEST-heldout-v1.json \
    --counts v8raw_30k=/path/to/counts/v8raw_30k \
    --counts v1=/path/to/counts/v1 \
    --pair v8raw_30k:v1 \
    --cutoff-manifest v8raw_30k=/path/to/redecode/v8raw_30k/density/MANIFEST.json \
    --cutoff-manifest v1=/path/to/redecode/v1/density/MANIFEST.json \
    --out headline.json
```

- `--counts ARM=DIR` (repeat per model): a directory of per-clip count files, searched recursively.
- `--cutoff-manifest ARM=MANIFEST.json` (repeat per model): the cut-off the model's counts were made at, for count
  files that do not record one (see "Calibrated cut-off" above).
- `--pair ARM:CONTROL` (repeatable): reported as ARM − CONTROL.
- `--gate` (default `v`, the official gate v2 `sn_snrrange_sd`; `s` = gate v1 `sn_osnr_sd`, for count files
  written with `dit_headline_counts --gate-metric sn_osnr_sd` or before gate v2; a file that names another gate is refused), `--reps` / `--seed` (default 2,000 / 0), `--min-scans`,
  `--min-real-points`, `--min-clips`, `--min-drives`, `--history-field` (default `camera_condition_latents`),
  `--show-below-floor`, `--fail-below-floor`.
- Output: a table on stdout and, with `--out`, a JSON file with `meta`, `arms[arm][subset]` (one model's numbers
  and sample size) and `pairs["A-vs-B"][subset]` (both values, the difference, the CI, the verdict and the floor
  check for each metric: `headline`, `f1`, `ceiling`, `precision`, `recall`). For a subset that is not a result (below
  the floor, or not at a calibrated cut-off) these fields are `null` in `arms`/`pairs` and the values are under
  `appendix_below_floor`. Every block of a model whose τ\* is at the grid edge, and every pair it is in, carries
  `cutoff_edge`, also shown on its table rows.

### Count file format

One JSON file per clip, with the clip `key` and counts summed over the clip's scored scans, for gate prefix `G`
(other fields are ignored):

| Field                                                          | Meaning                                                                                                                                                                                                                                                                                     |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `key`                                                          | clip key, as in the manifest (`<drive>_<start>_<end>`)                                                                                                                                                                                                                                      |
| `cutoff`                                                       | optional (written by `dit_headline_counts`): the decoder cut-off the dump was thresholded at, from the calibrated re-decode's `MANIFEST.json` (`mode`, `tau`, `edge`, ...), or `null`. All files of a model must agree; it decides whether the model is a result (see "Calibrated cut-off") |
| `all\|scans`                                                   | scored scans; a file with 0 must have every other counter 0 too (including the persistent ones), else it is refused                                                                                                                                                                         |
| `all\|G_dit_tp`, `all\|G_dit_npred`, `all\|G_dit_ngt`          | generated vs real: matched pairs, generated points, real points                                                                                                                                                                                                                             |
| `all\|G_lag1v2_tp`, `all\|G_lag1v2_npred`, `all\|G_lag1v2_ngt` | `ceiling_v2` (previous real scan vs real scan): the same three counts                                                                                                                                                                                                                       |
| `all\|G_lag1_tp`, `all\|G_lag1_npred`, `all\|G_lag1_ngt`       | `ceiling_v1`: the same three counts (read only with `--ceiling ceiling_v1`)                                                                                                                                                                                                                 |

A count file without the counters of the chosen ceiling is an error, never a silent fallback to the other definition.

These files are produced today by the radar team's counting step. That step does the point matching, applies the
calibrated cut-off (the decoder threshold at which a model generates as many points as the real radar on a separate
64-clip calibration set) and builds the motion-corrected ceiling. It is not in this repository yet.

## Diagnostic: the best cut-off for moving and stationary points (`dit_cutoff_sweep.py`)

The model outputs, for every radar cell, a probability that the cell holds a point. A **cut-off** on that probability
turns the output into a point cloud: a lower cut-off keeps more points. The headline uses one cut-off per model, the
**density-matched** one: the cut-off at which the model generates as many points as the real radar on a separate
64-clip calibration set.

This tool sweeps the cut-off over a grid and asks, separately for three point sets, which cut-off would give the
highest Strict F1:

- **moving**: points inside the footprint of a ground-truth box of an object that is moving (the radar team's
  moving-object KPI method: boxes from the world-model ground truth, pushed out by 0.5 m);
- **stationary**: every other point (static world, parked objects, clutter);
- **overall**: all points.

Generated points are matched one-to-one to *all* real points with the official gate; each point is labelled afterwards.
For one point set, F1 = (matched real points + matched generated points) ÷ (real points + generated points) of that
set. Per point set, the tool reports:

| Field                                     | Meaning                                                                                                                                                                    |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `max_f1`, `cutoff_at_max`, `ratio_at_max` | the best F1 over the sweep, the cut-off where it occurs, and generated ÷ real points there                                                                                 |
| `density_f1`, `density_ratio`             | F1 and generated ÷ real points at the density-matched cut-off (the headline's)                                                                                             |
| `max_minus_density_f1`                    | `max_f1` − `density_f1`, signed: roughly what a per-set cut-off could add. The density-matched cut-off usually falls between grid points, so this can be slightly negative |
| `ap`, `max_recall`                        | average precision over the sweep (an area from recall 0 up to `max_recall`, the highest recall on the grid; for all points that is the lowest cut-off's)                   |
| `grade`                                   | `decision-grade` if the set meets the floor (1,000 scans, 100,000 real points, 50 clips, 50 drives), else `indicative`                                                     |

Per model and subset, `cutoff_gap_moving_minus_stationary` gives the gap between the two best cut-offs with a 95% drive
bootstrap CI. Per pair, `max_f1`, `ap` and `density_f1` get paired differences with drive-bootstrap CIs (each resample
re-runs the sweep, so its best cut-off can move). All of it is reported for the three clip subsets above.

**This is a diagnostic only.** A model runs with one cut-off at inference, and the headline stays the density-matched
number. F1 here is raw, not divided by the ceiling: the ceiling does not depend on the cut-off, so the best cut-off is
the same either way.

![Strict F1 against the cut-off for moving, stationary and all points; dots mark each curve's best cut-off](docs/dit_cutoff_sweep_example.svg)

Example, all 383 held-out clips, DiT 10k. Stationary and overall points pass the floor in every subset and are in the
main table:

|                                                  | v8 tokenizer 30k RAW                                  | V1 tokenizer                                          |
| ------------------------------------------------ | ----------------------------------------------------- | ----------------------------------------------------- |
| Stationary: max F1 at cut-off (point ratio)      | 0.2097 at 0.275 (0.92×)                               | 0.1761 at 0.825 (1.16×)                               |
| Overall: max F1 at cut-off (point ratio)         | 0.2082 at 0.275 (0.91×)                               | 0.1759 at 0.825 (1.16×)                               |
| Density-matched cut-off: F1 stationary / overall | 0.214: 0.2086 / 0.2072                                | 0.950: 0.1759 / 0.1758                                |
| Point ratio there, stationary                    | 1.04×                                                 | 1.13×                                                 |
| AP stationary / overall                          | 0.0694 / 0.0683                                       | 0.0325 / 0.0325                                       |
| Stationary sample size                           | 383 clips, 383 drives, 4,596 scans, 2.04M real points | 383 clips, 383 drives, 4,596 scans, 2.05M real points |

**Appendix: below the display floor (not a result).** Moving points are below the 100,000-point floor in every subset,
so their numbers, and the moving − stationary cut-off gap (which needs both sets at the floor), are only in the
sweep's appendix:

|                                                         | v8 tokenizer 30k RAW                                   | V1 tokenizer                                           |
| ------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------ |
| Moving: max F1 at cut-off (point ratio)                 | 0.1660 at 0.100 (1.03×)                                | 0.1723 at 0.075 (1.08×)                                |
| Moving at the density-matched cut-off: F1 (point ratio) | 0.1634 (0.74×)                                         | 0.1719 (1.00×)                                         |
| AP moving                                               | 0.0408                                                 | 0.0309                                                 |
| Best cut-off, moving − stationary [95% CI]              | −0.175 [−0.200, −0.125]                                | −0.750 [−0.800, +0.150]                                |
| Moving sample size                                      | 314 clips, 314 drives, 3,768 scans, 75,661 real points | 310 clips, 310 drives, 3,720 scans, 70,324 real points |

How to read it (the moving numbers are indicative only): the v8 model under-generates on moving objects at its
headline cut-off (0.74× the real points), and moving points would prefer a lower cut-off than stationary points (0.100
vs 0.275, a gap whose CI excludes 0). But the F1 that a separate cut-off could add is small: +0.003 for moving points and +0.001 overall. V1's curves are flat because
its probabilities are almost all close to 0 or 1: across the whole sweep it keeps 1.12–1.23× the real point count. Its
best cut-off is therefore not meaningful (note the wide CI).

### Cut-off sweep count files

One JSON file per clip (other fields are ignored), counts summed over the clip's scored scans, official gate:

| Field                                                                                                    | Meaning                                                                                                                                |
| -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `key`                                                                                                    | clip key, as in the manifest                                                                                                           |
| `cutoffs`                                                                                                | the sweep grid, strictly increasing; the same in every file of an arm and in both arms of a pair                                       |
| `density_cutoff`                                                                                         | the arm's density-matched cut-off; the same in every file of an arm                                                                    |
| `scans`, `real_points`, `real_points_moving`                                                             | scored scans, real points, real points inside a moving-object box; a file with `scans` 0 must have every counter 0, else it is refused |
| `ceiling_tp`, `ceiling_npred`, `ceiling_ngt`                                                             | the ceiling's counts (previous real scan vs real scan)                                                                                 |
| `sweep_tp`, `sweep_npred`                                                                                | per cut-off (one value per `cutoffs` entry): matched pairs, generated points                                                           |
| `sweep_tp_real_moving`, `sweep_tp_gen_moving`                                                            | per cut-off: matched pairs whose real point / generated point is moving                                                                |
| `sweep_npred_moving`                                                                                     | per cut-off: generated points inside a moving-object box                                                                               |
| `density_tp`, `density_npred`, `density_tp_real_moving`, `density_tp_gen_moving`, `density_npred_moving` | the same five counts at `density_cutoff`                                                                                               |

Stationary counts are the overall counts minus the moving ones. Like the headline counts, these files come from the
radar team's counting step, which is not in this repository yet. The example above was counted with it and reproduces
the published numbers: AP 0.0683 / 0.0325, the headline 0.3599 / 0.3053, and the moving-object recall and precision at
the density-matched cut-off.

```bash
python -m cosmos_framework.tools.tokenizer.radar.dit_cutoff_sweep \
    --manifest FIXED-CLIP-MANIFEST-heldout-v1.json \
    --counts v8raw_30k=/path/to/sweep-counts/v8raw_30k --counts v1=/path/to/sweep-counts/v1 \
    --pair v8raw_30k:v1 --out sweep.json
```

## Scoring many reads on the training cluster or locally (`cluster_score/`)

`python -m cosmos_framework.tools.tokenizer.radar.cluster_score` runs the counting step and the headline
for many arms (and per-sensor surround reads) as parallel Slurm jobs or locally, from the same entry. See
[`cluster_score/README.md`](cluster_score/README.md).

## Shared calibration code (`../evaluation/calibration.py`)

The cut-off calibration, the operating points, average precision, the F1-optimal points and the corrected ceiling
live in one module, so the headline scorer, the cut-off diagnostic and RadarBench compute them the same way. It is
pure numpy / scipy over count arrays and point dicts (the `evaluation/sensor_noise.py` point layout).

```mermaid
flowchart LR
    CAL[Calibration clips:<br/>generated and real points<br/>per cut-off] --> DC[density_cutoff<br/>operating_points]
    DC --> TAU[tau* and the 1.1x / 1.2x points]
    REAL[Real scans t-1, t<br/>map control raster<br/>sensor timestamps] --> MO[scan_intervals_s<br/>clip_motion]
    MO --> CC[ceiling_cloud_v2<br/>match_counts<br/>ceiling_counts_v2]
    CC --> CEIL[Corrected ceiling counts]
    SW[Sweep counts per cut-off<br/>moving / stationary] --> OPD[operating_point_diagnostic<br/>average_precision, f1_optimal]
    CEIL --> H[dit_headline_kpi]
    OPD --> S[dit_cutoff_sweep]
    CEIL --> S
```

| Function                                                                                                                                                          | What it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `density_cutoff(cutoffs, n_pred, n_real, target=1.0) -> Cutoff`                                                                                                   | the cut-off where generated ÷ real points (pooled over calibration clips) crosses `target`: linear interpolation in the first grid interval below it; clamped to the grid edge and flagged in `Cutoff.edge` when out of reach                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `operating_points(cutoffs, n_pred, n_real, ratios=(1.0, 1.1, 1.2)) -> dict[float, Cutoff]`                                                                        | `tau*` (1.0) and the recall-leaning points                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `average_precision(precision, recall) -> ndarray`                                                                                                                 | partial AP over a sweep (cut-offs ascending): running-max precision integrated over recall from 0 to the recall at the lowest cut-off                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `f1_optimal(cutoffs, f1_curve) -> (index, cutoff, max_f1)`                                                                                                        | the best cut-off; the lowest wins a tie                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `operating_point_diagnostic(counts, cutoffs) -> dict`                                                                                                             | everything in the table of the diagnostic above, per point set                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `validate_sweep_counts(counts, name)`                                                                                                                             | raises if matched points exceed generated / real points, or moving counts exceed totals                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `f1`, `set_f1`, `precision_recall`                                                                                                                                | F1 on pooled counts, F1 of one point set, precision (1 when nothing is generated) and recall                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `match(pred, gt, ambiguity, metric="sn_snrrange_sd")`, `match_counts(...)`                                                                                        | one-to-one matching with an official gate (default gate v2; `"sn_osnr_sd"` = gate v1), and its (matched, predicted, real) counts                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `scan_intervals_s(n, sensor_timestamp_us, scan_index)`                                                                                                            | time between consecutive scans: sensor timestamps, else radar cycles × 50 ms, else 50 ms                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `fit_sensor_velocity`, `register_heading`, `clip_motion(...) -> ClipMotion`                                                                                       | the radar's planar motion per scan from the map control raster (velocity incl. lateral, heading)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `dit_headline_counts --motion-cache DIR`                                                                                                                          | one fitted motion per clip for the ceiling, shared by every arm (the map control raster differs between arms: plain map vs track-fit map). The first dump of a clip writes it, later dumps read it; the official cache is `ceiling-v2-motion`. **Required with the sensor-velocity gate (the default)**: without one each arm would fit its own raster and identical predictions would score differently (the ceiling_v2 ceiling and the sensor-velocity gate both read this motion). With `--no-sensor-velocity-gate` it stays optional and a run without one fits each dump's own raster exactly as before this MR (and records no `motion_entry`), which is how a pre-2026-11-23 number is reproduced; to reproduce one scored against a cache, pass the same cache Each count file records the entry it read (`motion_entry`: id + SHA-256); `dit_headline_kpi` prints a WARNING, side by side and per pair, listing clips on which compared arms used different entries (a warning only: older count files, and ceiling_v1 + ego-speed reads, compare as before). The entry id hashes the clip key and the ego file's time base and scan timing, so a dump whose timing sidecar is missing, refused or different gets another entry, and `dit_headline_counts` prints a warning when it creates a second entry for a clip |
| `static_value`, `static_mask_v2`, `rewrap_doppler`, `compensate_rigid`                                                                                            | static-world Doppler for a velocity vector; static points; re-wrapping into another ambiguity; rigid planar compensation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `ceiling_cloud_v2(previous, motion, t_from, t_to, a_from, a_to)`, `ceiling_counts_v2(real, ego_mps, ambiguity, motion, scans, sensor_velocity_gate=None)`         | `ceiling_v2`'s prediction of the current scan, and a clip's counts in the fields `ceiling_tp`, `ceiling_npred`, `ceiling_ngt`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `SENSOR_VELOCITY_GATE`, `gate_velocity(motion, t, sensor_velocity_gate=None)`, `gate_gt(real_t, ego_mps, sensor_velocity=None)`                                   | which sensor motion the official gate's Doppler half-width reads (see "Doppler gate: ego speed or sensor velocity"), and the real scan as the gate reads it; build the model's side and the ceiling's side with the same choice                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `ceiling_cloud_v1`, `ceiling_counts_v1(real, ego_mps, ambiguity, period_s, scans)`, `compensate`, `static_mask`, `compensate_static`, `scan_period_s`, `travel_m` | `ceiling_v1`, unchanged                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

### Doppler gate: ego speed or sensor velocity

The official gate's Doppler half-width grows with the radar's speed (`sensor_noise.sigma_doppler_fit`). Since
2026-11-23 the default (`calibration.SENSOR_VELOCITY_GATE = True`, count files `"doppler_gate_velocity": "sensor"`) reads
the radar's own velocity (vx, vy) at its mount. The opt-out (`calibration.SENSOR_VELOCITY_GATE = False`,
`dit_headline_counts --no-sensor-velocity-gate`, `"ego_speed"`; also what a count file without the field means) reads the
scan's ego speed as motion along the radar's boresight, the definition of every number published up to 2026-11-23. The
sensor velocity is fitted per scan with `ceiling_v2`'s motion (`sensor_noise.sigma_doppler_fit_vec`): in a turn the front radar also slides
sideways (yaw rate × lever arm), and a near point ahead then sweeps across the beam. Both sides of a headline use the
same setting; `dit_headline_kpi` refuses to compare arms whose count files differ. RadarBench reads the same switch
through the same functions: its exporter ships the radar's fitted velocity and both ceilings, so one flip of
`SENSOR_VELOCITY_GATE` moves the model's side, the ceiling and RadarBench together. In a preliminary same-dump check
(three trained models, about 255 clips each, scored both ways) the sensor-velocity gate moves Strict F1 ÷ ceiling v2 by
+0.0000 to +0.0002 per model, arm-to-arm differences unchanged.
Numbers scored before the change (`ego_speed`) and after it (`sensor`) are two definitions: re-score an older arm with
`--no-sensor-velocity-gate` to keep comparing it with older numbers, or with the default to compare it with new ones.
RadarBench clips exported before the exporter shipped `sensor_velocity_mps` and `ceiling_v2_counts_sensor_gate` are
refused under the default; re-export them, or set `calibration.SENSOR_VELOCITY_GATE = False`.

### Ceiling definitions

|                       | `ceiling_v1` (published up to 2026-11-05)                         | `ceiling_v2` (default)                                                                                                                                                                                                   |
| --------------------- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Static points: motion | straight line along the boresight at the ego speed                | planar rotation + translation: heading change from registering the map raster of scan t−1 on scan t; sensor velocity (vx, vy) fitted to the map raster's predicted Doppler (includes yaw rate × lever arm and mount yaw) |
| Time between scans    | clip mean from the rounded camera frame ids (off by up to 4%)     | the two scans' sensor timestamps (else radar cycles × 50 ms)                                                                                                                                                             |
| Static / moving split | `−v_ego cos(az)`                                                  | `−(vx cos az + vy sin az) cos(el)`                                                                                                                                                                                       |
| Moving points         | kept as measured, Doppler still wrapped with scan t−1's ambiguity | kept at the measured position; Doppler unfolded around the static-world value and re-wrapped with scan t's ambiguity                                                                                                     |

The movers' re-wrap is exact only for movers within half an ambiguity (about ±9–12 m/s) of the static-world value,
such as crossing or slow oncoming traffic. Traffic driving ahead at about the ego's speed is outside that window and
gets the wrong alias, so the re-wrap gains some movers and loses others (net effect in the research note
`KPI-CEILING-V2.md`). The count functions need only numpy; the matching (scipy) is imported on first use.

Checked against the numbers the radar team publishes today:

- `density_cutoff` / `operating_points` reproduce all 205 calibrated cut-offs exactly (to the last bit): `tau*` of
  every model for the DiT output and the tokenizer reconstruction (for example 0.20307348813472825 for the v8
  tokenizer 20k RAW timing-fix model), and the 1.1× / 1.2× points.
- `ceiling_counts_v1` reproduces the published ceiling counts of all 383 held-out clips of six models exactly
  (ceiling 0.576).
- `average_precision` and `operating_point_diagnostic` reproduce the published AP at the official gate (0.0683 /
  0.0325) and the moving-object recall and precision; `dit_headline_kpi` (which takes its F1 from this module)
  reproduces the headline table above exactly.

## Optional secondary read: persistent points

The real radar does not repeat itself: on the 383 held-out clips only **58%** of a scan's points are seen again in the
next scan. To check that the gap to the ceiling is not just radar noise, the scorer can also report a **persistent-point**
read. It never changes the headline or its verdict.

- A real point of scan t is **persistent** when the next real scan sees it again: scan t, moved to t+1 with
  `ceiling_v2`'s motion model, has a one-to-one match in scan t+1 within the official gate
  (`calibration.persistent_mask`). The next scan defines persistence, so the ceiling (which predicts t from t−1) is not
  scored on a set it defined itself.
- Generated points are matched one-to-one to *all* real points, as for the headline. A match on a non-persistent real
  point is "don't care": neither a true nor a false positive.
- `persistent_recall` = matched persistent ÷ persistent real points, and `persistent_f1` = its F1 with the "don't care"
  precision (matched persistent ÷ (generated − matched non-persistent)). Both are divided by the ceiling's same score.
  `persistent_share` is persistent ÷ real points.
- Only with `ceiling_v2`. A clip's last scored scan may have no next scan; it is left out of these counters only.
  So the read has its own sample size (`persistent_sample_size`, per pair `persistent_counts`): its clips, drives and
  scans, and as real points its *persistent* real points, the population its recall and F1 are computed on
  (`real_points_on_its_scans` counts every real point of those scans). It meets the display floor, or not, on it:
  when the headline is a result but the read is below the floor, only the read (its values and counters) moves to
  the appendix, and `--fail-below-floor` exits with code 2 for it too.

It is reported when every count file of an arm has, for both sides `S` in (`dit`, `lag1v2`), the six counters
`all|G_S_pers_{scans,ngt,ngt_p,npred,tp_p,tp_np}` (`calibration.persistent_counts_v2` computes them). A file with some
but not all of them is an error. An arm where only some files have them gets no secondary read, so it never mixes clip
sets. Pairs compare it when both arms have it. A side with `pers_scans` 0 must have all its persistent counters 0, else
the file is refused.

Held-out example, all 383 clips, DiT 10k (research counts; the framework function reproduces them exactly on the
clips checked):

| Arm                  | Strict F1 ÷ ceiling | Persistent recall ÷ ceiling | Persistent F1 ÷ ceiling |
| -------------------- | ------------------- | --------------------------- | ----------------------- |
| V1 tokenizer         | 0.303               | 0.303                       | 0.267                   |
| v8 tokenizer 40k RAW | 0.379               | 0.364                       | 0.348                   |

The ranking and every paired verdict are the same as the headline's. Persistent F1 does not close the gap to the
ceiling, so the model misses stable returns, not only radar flicker.

## Tests

```bash
pytest cosmos_framework/tools/tokenizer/radar/dit_headline_kpi_test.py \
    cosmos_framework/tools/tokenizer/radar/dit_cutoff_sweep_test.py \
    cosmos_framework/evaluation/tokenizer/radar/calibration_test.py -m L0 -q
```
