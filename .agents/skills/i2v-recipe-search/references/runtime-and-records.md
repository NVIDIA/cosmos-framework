<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Runtime integration and records

Read this when wiring generation or producing schema version 3 records. For evaluator and selection choices, read [metrics and selection](metrics-and-selection.md).

## Input and runtime boundary

Use the [Framework inference guide](../../../../docs/inference.md), [backend packages](../../../../packages), and [setup guide](../../../../docs/setup.md). Select the I2V mode and input schema; quickstarts can include other modes. Reuse the installed supported environment. The helpers do not install or depend on an inference backend.

A case manifest identifies the image and any supported conditioning, complete prompt, negative prompt or explicit absence, seed, intended behavior, requested output format, and resolved baseline settings. Include embodiment/domain identifiers only when applicable. Map user-owned file layouts and data to the selected runtime's schema, checking action dimensions/timing or view layout when relevant. Do not borrow a different model's input contract.

Discover the installed sampler's override names and allowed values. Some backends use `num_inference_steps`/`flow_shift`, others `num_steps`/`shift`; these are hints, not guaranteed APIs. Verify actual resolved parameters. Search supported steps, shift, guidance, or other requested controls; honor fixed schedules and coupling constraints. There is no requirement that steps be searched or reduced. The ranker validates declared scalar choices, while the runtime integration validates model compatibility and valid parameter combinations.

A generation adapter takes a frozen case plus candidate parameters and saves the rendered request, resolved settings, output hash, timing observations, status/error, and experiment fingerprint. Prefer persistent models, matched hardware, and warm serial requests with GPU completion accounted for. Track cold startup separately. Freeze every setting outside the declared search space, including weights/EMA, hardware, runtime version, output format, and encoding. Search another runtime/checkpoint as a separate experiment with its own baseline.

Generate a fresh baseline and at least one identical-input warm repeat. Metric targets may be that baseline, separate ground truth, conditioning inputs, or absent. Evaluate the original baseline, repeats, and candidates using the same evaluator contract and target per case. Record evaluator versions, raw outputs, and scoring time separately from generation latency. A user-provided executable can produce scores through a small adapter to the schema below; retain the exact invocation and validate its output before ranking.

Use atomic run records and a single-run lock. Investigate unresolved requests before retrying and verify hashes on resume. The fingerprint covers input contents, frozen controls, baseline, and metric definitions. Search-grid extensions and preference changes are recorded separately. Changing a metric implementation/preprocessing requires re-scoring compared artifacts under a revised contract; do not mix old scores into it.

## Optional pixel evaluator

`video_metrics.py` needs `av` and `numpy`. It checks dimensions/FPS/frame counts/timestamps, decodes RGB24, and reports MSE/PSNR without re-encoding. Supply `--expected expected.json` to check both outputs against the request:

```json
{"width": 1280, "height": 720, "frames": 189, "fps": 24}
```

`--frames-csv` provides frame diagnostics. Timestamps are compared relative to clip start with container quantization allowed. A one-frame clip has no first-frame-excluded score. The helper does not silently crop, resize, truncate, or score audio.

To adapt its output `m` to a `pixel_mse` score, copy `m["mse"]` into `value`, `m["candidate_sha256"]` into `candidate_sha256`, and `m["reference_sha256"]` into `target_sha256`. Use `mse_excluding_first` instead only when the evaluator definition explicitly selects it. Save the full helper output beside the normalized record. Baseline self-MSE is zero; its warm repeat measurements must actually be computed, not assumed zero.

## Records schema, version 3

This complete structural example contains fictional numbers, IDs, and hash placeholders. It is not a recipe recommendation. Replace placeholders with actual lowercase SHA-256 digests; retain complete input manifests, evaluator outputs, and generated artifacts alongside these records.

```json
{
  "schema_version": 3,
  "use_case": "A small object moves left to right; retain detail and a still background.",
  "fingerprint": "EXPERIMENT_SHA256",
  "timing_scope": "warm end-to-end request including encoding",
  "expected_samples": ["object@123"],
  "search_space": {"steps": [20, 30], "guidance": [4, 6]},
  "metric_definitions": {
    "pixel_mse": {
      "implementation": "scripts/video_metrics.py:compare, mse field",
      "version": "PINNED_SCRIPT_SHA256_AND_DEPENDENCY_VERSIONS",
      "preprocessing": "Aligned decoded RGB24; all frames and pixels; data range 255",
      "units": "squared RGB24 intensity",
      "direction": "min",
      "target": "baseline",
      "aggregation": "mean",
      "valid_range": [0, 65025]
    }
  },
  "selection": {"policy": "explore"},
  "reference": {
    "parameters": {"steps": 30, "guidance": 6},
    "samples": [{
      "sample_id": "object@123",
      "fingerprint": "EXPERIMENT_SHA256",
      "sha256": "BASELINE_SHA256",
      "targets": {"pixel_mse": "BASELINE_SHA256"},
      "seconds": [100.0],
      "metrics": {
        "pixel_mse": {"value": 0.0, "candidate_sha256": "BASELINE_SHA256", "target_sha256": "BASELINE_SHA256"}
      },
      "repeats": [{
        "sha256": "REPEAT_SHA256",
        "metrics": {
          "pixel_mse": {"value": 0.2, "candidate_sha256": "REPEAT_SHA256", "target_sha256": "BASELINE_SHA256"}
        }
      }]
    }]
  },
  "candidates": [{
    "id": "pilot-a",
    "parameters": {"steps": 20, "guidance": 4},
    "samples": [{
      "sample_id": "object@123",
      "fingerprint": "EXPERIMENT_SHA256",
      "sha256": "CANDIDATE_SHA256",
      "seconds": [75.0],
      "metrics": {
        "pixel_mse": {"value": 400.0, "candidate_sha256": "CANDIDATE_SHA256", "target_sha256": "BASELINE_SHA256"}
      },
      "visual_review": {"status": "pending"}
    }]
  }]
}
```

- `search_space` maps tunable names to nonempty lists of finite numeric, Boolean, or nonempty string choices. Baseline/candidate parameter keys match these names; other settings are frozen in the manifest. Candidate values must be declared, but the baseline may lie outside the candidate grid. Supported ranges are expanded into explicit trial values before ranking; not every Cartesian combination must be run.
- `metric_definitions` declares each selection metric. Its direction is `min`/`max`, target is `baseline`/`ground_truth`/`input`/`none`, and aggregation is `mean`/`median`/`worst`. The ranker checks numeric ranges only when `valid_range` is supplied. Signed metrics are valid. Full evaluator provenance belongs in the saved manifest; the definition identifies that implementation.
- Each baseline sample's `targets` pins every metric's target. A baseline target equals its output hash; a ground-truth or input target is the content hash of that separate artifact/manifest; `none` uses null. Every score records the scored artifact and matching target hash. There is no implicit fallback from ground truth to the baseline.
- Each `metrics` object contains exactly the declared metric names. Every value is a finite scalar; missing, null, NaN, infinity, wrong hashes, and out-of-range scores are errors. Rankers cannot establish whether an evaluator is meaningful; inspect the pilot and its raw output.
- Baseline `seconds` holds warm repeat times one-for-one with `repeats`. The original baseline's scores describe its saved output, while repeat scores quantify observed variability. Candidate `seconds` holds comparable warm timings. For extra candidate repeats, preserve every artifact and score in the run log and state which artifact is used for the ranked per-case score and visual review; do not silently mix one clip's score with another clip's review.
- Latency is the mean of per-case median times. Metrics use their declared case aggregation with equal case weights. Preserve per-case results; averages may hide localized failures. `scope: "each_case"` constraints enforce limits on every case. The helper does not implement weighted or distribution-level aggregation.
- Include every planned candidate, with empty/partial `samples` when incomplete. Excluded records list missing IDs; the run log distinguishes pending, failed, invalid, and unscored cases. Incomplete candidates cannot be selected. Unknown/duplicate cases, changed fingerprints, missing baseline coverage, and malformed scores produce contextual errors.
- `baseline` is reserved and included in frontier/selection results. Recommendations do not require speedup greater than one. They follow the explicit policy and review, which can favor quality or retaining the baseline. Without `selection`, the policy defaults to `explore`.

After an actual full-clip review, use:

```json
{
  "status": "pass",
  "reviewer": "reviewer identifier",
  "notes": "Observed intended motion, detail, background, and relevance of repeat variation.",
  "reference_sha256": "BASELINE_SHA256",
  "candidate_sha256": "CANDIDATE_SHA256",
  "repeat_variation_acknowledged": true
}
```

Here `reference_sha256` always identifies the visual baseline, regardless of metric targets. Use `fail` for unacceptable behavior; absent review means pending. A baseline selected as the final recipe needs its own review, with both hashes equal to its output hash. If either repeat scores or artifact bytes differ, review the cause and relevance before setting acknowledgment. Different bytes may reflect encoding alone; identical scalar scores do not prove perceptual identity. The flag records an assessment, not statistical confidence.

## Migration and validation

Version 3 intentionally rejects version 2 records and removes the metric-specific CLI flags (`--metric`, `--min-psnr-db`, `--max-mse`). Migrate explicitly: declare tunable values and metric metadata; wrap existing real MSE values/hashes into named scores; add baseline scores, targets, and scored warm repeats; record the user's selection policy and any equivalent fixed constraint. Preserve the actual whole-clip/first-frame choice and numeric precision. Do not invent missing repeat measurements or turn a pending review into a pass. Archive the original records and verify the migrated shortlist before relying on it.

Run the portable tests from the repository root with a Python 3.12 or 3.13 analysis environment containing `av==18.1.0` and `numpy==2.4.6`. The analysis dependencies were verified locally on Python 3.13. Check `import av, numpy` in the selected interpreter before running the video helper. Use the interpreter's absolute path when it differs from `python3`.

```bash
python3 -m unittest discover \
  -s .agents/skills/i2v-recipe-search/eval/tests \
  -p test_recipe_search.py -v
```
