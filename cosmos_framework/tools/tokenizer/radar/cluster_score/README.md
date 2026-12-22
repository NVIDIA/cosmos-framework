# Score radar world-model reads on the training cluster or locally

One entry point that scores the camera-to-radar world model's fixed-clip reads with the radar team's KPIs (Strict F1
divided by ceiling v2, split by radar history, with paired comparisons and drive-bootstrap CIs) on **any backend**.
It runs the framework's own scoring code ([`dit_headline_counts`](../dit_headline_counts.py), then
[`dit_headline_kpi`](../dit_headline_kpi.py), the code RadarBench also calls) and only decides where and in what order
that runs. It computes no KPI itself.

```
dumps of arm A ─┐                                       ┌─ counts/<unit>/…json   (per clip, Strict F1 + ceiling v2 counts)
dumps of arm B ─┼─ [decode] ─> counts ─> headline ─> summary.json / summary.md
dumps of arm C ─┘   (optional)   (per unit, parallel)  (per sensor group)
```

## Run it locally (the "local training scripts" path)

Same command as on the cluster, with `--backend local` (the default). One arm needs about 1.4 GiB RAM per worker and
about 95 s with 12 workers on a 24-core workstation (382 clips).

```bash
python -m cosmos_framework.tools.tokenizer.radar.cluster_score \
    --arm v8_ema=/data/dumps/v8_ema/density --arm v8=/data/dumps/v8/density --pair v8_ema:v8 \
    --manifest FIXED-CLIP-MANIFEST-heldout-v1.json --out-root /data/scores/v8_ema_vs_v8 \
    --backend local --workers 12
cat /data/scores/v8_ema_vs_v8/summary.md
```

`--arm NAME=DIR`: `DIR` holds the arm's KPI dumps (`*_radar_kpi.npz`) already decoded at the model's density-matched
cut-off, with the `MANIFEST.json` of that calibrated re-decode next to them (without it the arm is listed as "not at a
calibrated cut-off" and is not a result). `--pair A:B` compares A with control B. Many arms and pairs can also come
from one JSON file (`--spec`, format in [`spec.py`](spec.py)). For a model that was not re-decoded yet, pass
`--decode-command "<your re-decode> {dump_dir} {out_dir}"`; its output directory is what gets counted.

## Run it on the training cluster (Slurm)

Set `SHARED_ROOT` to an absolute path shared by the submission host and workers.
Use the checkout and container image under that directory in the following example.

```bash
python -m cosmos_framework.tools.tokenizer.radar.cluster_score \
    --arm … --arm … --pair … --manifest … --out-root "${SHARED_ROOT}/scores/run1" \
    --backend training-cluster --partition cpu --account <account> --qos <qos> \
    --repo-root "${SHARED_ROOT}/cosmos-framework" --container-image "${SHARED_ROOT}/framework.sqsh" \
    --container-mounts "${SHARED_ROOT}:${SHARED_ROOT}" --ssh-host <login-node> \
    --node-cap-command "<command that exits non-zero when the node budget is used up>" \
    [--decode-command "<re-decode>" --gpu-partition <gpu partition>]
```

The driver writes one sbatch script per job under the run's own directory (see *Earlier results are never deleted*
below), then submits them: per arm (or per sensor of a surround arm) one **counts** job on a CPU node (plus a **decode**
job on a GPU node first when `--decode-command` is given), and one **headline** job that runs after all of them
(`--dependency=afterok`), writes the summary and publishes the run. Arms run in parallel; a failed arm cancels the
headline job. `--dry-run` renders the scripts and the plan into a fresh temporary directory (printed) and submits
nothing; it creates nothing next to `--out-root` either (the `--dependency` options are added only at submission, so a
dry-run script is a preview, not something to `sbatch` by hand). All paths are made absolute first. On the training
cluster, `--out-root` and its parent folder must be on the shared filesystem the nodes see, and `--out-root` may not
contain whitespace (Slurm's log path). `--repo-root` must be an absolute path as the job sees it, `--job-prefix` may
only hold letters, digits, `_`, `.` and `-`. With `--ssh-host`, the node-cap command and the `--free-nodes-command` probe
run on the login host; GPU decode jobs do not get `--qos` (add it through `--extra-sbatch` if your partition needs one).
The jobs run the same `unit` and `headline` sub-commands that `--backend local` runs in one process, so local and
cluster results are the same files. A manifest or dump directory that only the nodes can see is not checked before
submitting (the jobs check it, and a failure changes nothing at `--out-root`); the manifest must parse as a fixed-clip
manifest (`entries` with `key` and `camera_condition_latents`) when it is visible here.

Surround reads: give one dump directory per radar sensor (`--arm S@front_left=DIR …`, or `{"sensors": {…}}` in the spec
file). Each (arm, sensor) is scored on its own and compared only with the same sensor of the control, and the summary has
one row group per sensor.

## Backends

| `--backend`        | Where it runs                                               | Status                                                                                       |
| ------------------ | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `local`            | this machine, one process                                   | works; for small jobs and debugging                                                          |
| `training-cluster` | Slurm jobs as above (the eval pool of the training cluster) | works; `--node-cap-command` keeps it inside a node budget                                    |
| `auto`             | the training cluster, else local                            | the training cluster counts as free only when `--free-nodes-command` prints a number above 0 |

On the training cluster, `run` waits for the whole chain: the default `--wait-timeout-hours` is one `--time-limit` per
phase (decode, counts, headline) plus 2 h of queue time. Submitted job ids are kept in `<parent of --out-root>/.<name>.submitted-<run id>.json`, next to the run directory (the headline job
can publish, and so move, the run directory before the submitter has recorded its id);
a failed submission, or a job whose id could not be recorded, cancels the jobs already submitted.

## Earlier results are never deleted

A run never removes or rewrites anything under `--out-root` while it works, and a failed run cannot damage the last
good results. Every job writes into a fresh directory next to it, `<parent of --out-root>/.<name>.run-<run id>` (same
filesystem, so the swap below is a rename, and the nodes see it). Only when the summary is written and valid does the
last step publish the run: the headline job on the cluster (so `--no-wait` runs publish too), the end of `run` locally.

```
before   OUT_ROOT/                       (the last good run)
during   .OUT.run-<id>/                  (all jobs write here; OUT_ROOT is not touched)
after    OUT_ROOT/                       (the new run)
         OUT_ROOT/previous_results/      (the run it replaced; an older previous_results is dropped now)
```

*Valid* means: `summary.json` parses, has a row for every arm (unit) and every pair of the plan, and `summary.md` is
exactly the table of that JSON. Anything else (a failed or timed-out job, a bad summary) leaves `--out-root` byte for
byte as it was and keeps the run's directory, with its logs and status files, for debugging; delete it when done. Status
files and `summary.json` name files relative to `--out-root`, so they stay correct after the rename.

- **Links into earlier results.** Inputs (arm folders, a motion cache, the manifest) may link into or live inside the
  old `--out-root`: it is untouched while the run reads them. After the swap the old files are under `previous_results/`,
  and a path that names the old `--out-root` now names the new run's file (or nothing, if the new run has none there).
- **Reruns and old runs.** Runs do not block each other, each has its own directory. A run is published only if it
  started after the one that is published (run ids are UTC timestamps, so hosts in different time zones compare correctly),
  so a slow older run cannot replace newer results (it stays in its directory).
- **Inputs inside `--out-root`.** Fine for one run at a time. Do not start a second run while another that reads
  such inputs is still going: the first one's publish would change what the second reads. A `--motion-cache` inside
  `--out-root` is refused (a cache miss writes into it, which would change the old results early). A cache folder that
  lies outside `--out-root` but links into it is read as usual; a cache miss that would write through such a link makes
  the counts job fail (`dit_headline_counts --no-write-under`, which the jobs get for the published `--out-root`), so the
  published results are not changed by a run that has not succeeded.
- **The swap itself** is two renames under a lock (`<parent>/.<name>.publish.lock`; if the lock cannot be taken, for
  example on a filesystem without `flock`, nothing is published and the run stays in its directory):
  `--out-root` does not exist for an instant between them. If a process is killed exactly there, the old results are in
  `<run directory>/previous_results`: move that folder back to `--out-root`, or rename the run directory into place.
  The saved `jobs/*.sbatch` scripts and their Slurm log paths name the run directory as it was while the jobs ran.
- **Which directories a run may replace.** An `--out-root` that this tool made (it holds a `.cluster_score_run` file) or
  an empty folder. A folder with other files in it is refused before anything runs: use a new or empty `--out-root`. A
  symlink as `--out-root` is followed: the directory behind it is replaced and the link keeps working.

## What is not in the framework yet

The **calibrated re-decode** (decoding a read's saved latents with the run's tokenizer, finding the density-matched
cut-off on the calibration set, writing the thresholded dumps and their `MANIFEST.json`) still lives in the radar team's
local tooling, outside this repository. This driver therefore takes either already-decoded dumps or a
`--decode-command` that produces them; moving that step into the framework is the follow-up that makes the whole chain
self-contained.

## Output layout

```
OUT_ROOT/plan.json            arms, sensors, pairs
        jobs/*.sbatch  logs/  rendered job scripts and Slurm logs (cluster backend)
        previous_results/     the run this one replaced (same layout)
        decoded/<unit>/       decode output (only with --decode-command)
        counts/<unit>/…json   per-clip count files (the input of dit_headline_kpi)
        status/*.json         per phase: return code, files written, calibrated cut-off, seconds
        headline/headline[-<sensor>].json   dit_headline_kpi's full result
        summary.json, summary.md            arms and pairs, one row per subset (no history, history, all)
```

A subset below the display floor, or an arm not at a calibrated cut-off, is `null` in the summary and listed in the
`appendix_below_floor` of its headline file, as everywhere else in the radar KPI code.

**Which Strict F1 and which ceiling.** Every summary row carries the gate and the ceiling definition its headline file
was scored with (`gate_metric`, e.g. `sn_snrrange_sd` = gate v2, and `ceiling_definition`), and both table headings name
them, so a copied `summary.md` or a standalone `summary.json` cannot be mistaken for gate-v1 numbers. A headline file
that does not name its gate is shown as "not recorded".

**One ceiling for every arm.** The ceiling is fitted from each clip's motion, and the plain-map and track-fit control
rasters give slightly different motions for the same clip (about 1e-4 relative). Pass `--motion-cache DIR`
(`dit_headline_counts --motion-cache`) to give every arm's counts, local or Slurm, the same prepared cache, as the
official scorer does; fill it from the plain-map arms first (an empty directory is filled by whichever arm gets there
first). `summary.json` records the cache each arm was given (`motion_cache`, `same_motion_cache_configured`) and `summary.md` says
whether all arms got the same cache directory. That is the configuration only, not proof that each compared clip used the
same motion entry (the scorer looks motion up by clip and sidecar timing).

The Doppler gate follows the radar's fitted sensor velocity by default, which needs `--motion-cache`: a run without
one is refused before anything runs. `--no-sensor-velocity-gate` (`dit_headline_counts --no-sensor-velocity-gate`)
scores on the pre-2026-11-23 ego-speed gate instead, which keeps the cache optional; without a cache the arms then do
not share one ceiling, and only arms with equivalent control rasters should be compared. Each unit's
`status/<unit>.counts.json` records the gate it used (`sensor_velocity_gate`).

## Tests

```bash
pytest cosmos_framework/tools/tokenizer/radar/cluster_score -m L0 -q
```

They run on CPU in seconds: arm and pair parsing, sensor expansion, job rendering for all backends, submission order
and dependencies (with a fake scheduler), backend selection, an end-to-end local run on synthetic dumps, and result
merging; and the publish step: failed runs leave the old results byte-identical, a good run is swapped in with
`previous_results/` kept, an invalid summary is not swapped, an older run cannot replace a newer one.
