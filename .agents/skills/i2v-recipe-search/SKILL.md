---
name: i2v-recipe-search
description: >
  Find a faster image-to-video (I2V) recipe by reducing denoising steps. Use when
  asked how far to cut inference steps for an image, prompt, or intended motion.
  Apply the workflow to any I2V model and runtime with adjustable denoising steps,
  including Cosmos, Wan, and HunyuanVideo. Compare candidates with a matched
  baseline using the user's quality metrics and budget. Tune scheduler shift or
  guidance where supported, rank recorded trials, and review the videos before
  recommending settings.
license: OpenMDW-1.1
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# I2V Step Reduction

Find how many denoising steps you can cut for your image-to-video inputs while preserving the quality and motion you care about. Start from your model's baseline and compare lower step counts on the same image, prompt, and seed. If the runtime supports other sampler controls, such as scheduler shift, tune them alongside steps to see whether they recover quality. Report measured runtime, quality, and search coverage, then review the videos before choosing a recipe.

## When to use this skill

- "Can I reduce the number of steps for this image and prompt?"
- "Find which step and shift combination preserves this motion within my latency budget."
- "Rank my I2V trials by runtime and a metric I already measured."

For existing records, go directly to [Rank recorded trials](#rank-recorded-trials). For ordinary generation without parameter search, start with the selected model's inference guide. Text-to-video, video-to-video, training, and cross-model quality leaderboards are outside this workflow.

## Read this first

1. **Identify what success means.** Record each starting image, complete prompt, negative prompt or explicit absence, seed, supported conditioning, and intended behavior. A single case is sufficient to tune that case. Cover more cases when the recipe must work across them.
2. **Resolve the runtime and baseline.** Read [runtime integration and records](references/runtime-and-records.md). Pin the model revision, weights, runtime versions, compute placement, output format, and model-specific baseline. Check supported overrides and resolved scheduler settings. Verify the backend imports, CUDA is visible to the inference process, weights are accessible, and the output directory is writable before generation.
3. **Choose what to measure.** Read [metrics and selection](references/metrics-and-selection.md). Record each metric's implementation and version, whether higher or lower is better, target, preprocessing, and cross-case aggregation. Use the user's metric or agree on a diagnostic. Matched RGB MSE and PSNR are optional pixel similarity metrics. User-supplied evaluators can score against the generated baseline, ground truth, an input, or without a target.
4. **Declare the search and budget.** Choose a few supported step counts below the baseline. Include the baseline shift to isolate the effect of fewer steps, then add supported shift or guidance values as useful. Freeze the other controls. If the checkpoint has a fixed schedule, check whether it offers a supported shorter schedule before planning live trials. Estimate generation and evaluator costs separately. A pilot uses `cases × (1 + warm baseline repeats + candidates × candidate repeats)` generation requests, plus any extra warm-ups. Record the stop condition and update estimated wall time and GPU-hours from the first measurements.

Paths in links are relative to this file. Run the worked example from the repository root. For live runs, record the absolute path of the selected Python interpreter and artifact directory with each invocation.

## Run a live search

Reference: [runtime integration and records](references/runtime-and-records.md) and [verified model bindings](references/verified-models.md).

1. **Save the plan.** Record the model-specific rendered requests, frozen controls, input and target hashes, baseline recipe, budget, and metric definitions. Include the frozen inputs, controls, baseline, and metric contract in the experiment fingerprint. Track preference or grid changes separately.
2. **Generate the baseline and warm repeat.** Use identical inputs, seed, and runtime. Save both clips and score both against each metric's declared target. Use the repeat to measure warm latency and observe variability. An existing video can supply a separately declared metric target. Generate the baseline in the candidate runtime for matched timing and review.
3. **Run the pilot.** Start with a small set of valid, contrasting choices. Prefer a persistent engine and matched hardware. Measure synchronized warm inference and encoding. Report startup, compile time, queue delay, and evaluator time separately. Save actual scheduler settings, timings, output hashes, and status after each trial. If a shift change fails to change the expected effective schedule, verify the runtime's override before scoring that trial.
4. **Validate and score.** Check that outputs decode and match the requested dimensions, frame count, frame rate, and timing. Apply the metric's declared transforms consistently. For pixel similarity, use [video_metrics.py](scripts/video_metrics.py) and the documented normalization into named scores. Mark invalid or missing samples explicitly. Resolve an invalid baseline before continuing.
5. **Compare and refine.** Use [rank_recipes.py](scripts/rank_recipes.py) to report complete candidates, exclusions, repeat observations, and the Pareto frontier across latency and the declared metrics. Inspect whether the metric distinguishes changes the user cares about. Report flat or misleading scores and discuss a complementary metric before expanding the search. Re-score compared artifacts if the metric contract changes. Refine within the remaining budget and repeat close contenders when variation could affect the choice.
6. **Select and review.** Keep numerical limits fixed for a search round. Record any later user-approved change and rerank the same measurements. Use exploration until the user selects a candidate or provides a rule such as fastest within a quality limit. Review every shortlisted clip in full for intended motion, conditioning, detail, blur, and flicker. Record the reviewer, notes, and matching artifact hashes. Leave review pending when full playback is unavailable. Stop when a reviewed result is accepted, the budget is exhausted, or further trials have little value.

## Rank recorded trials

Reference: [records schema and migration](references/runtime-and-records.md#records-schema-version-3).

Run this CPU-only example from the repository root using Python 3.10 or newer. The bundled [synthetic records](assets/recorded-trials.json) contain three complete candidates and one incomplete candidate over two cases and two metrics with opposite directions. Python's standard library is sufficient. The command creates its output directory if needed. If the skill is installed separately, resolve the two skill paths from the installed skill directory and run from the directory that should receive the outputs.

```bash
python3 .agents/skills/i2v-recipe-search/scripts/rank_recipes.py \
  .agents/skills/i2v-recipe-search/assets/recorded-trials.json \
  --output outputs/ranking.json \
  --csv outputs/ranking.csv
```

The command reports three complete candidates and one excluded candidate. The `balanced` trial is the fastest to meet both fixed quality limits and appears as `shortlisted_id`. `recommended_id` stays null because review is pending. The CSV shows the baseline and all complete trials. Use the same command with the saved schema-v3 records from a live run.

## Verify the output

- Check that all planned cases appear in the records and that incomplete trials are accounted for with their missing sample IDs.
- Check that the timing scope is comparable and that scores, review decisions, and artifact hashes match the retained clips. Investigate baseline repeat differences before endorsing a result.
- Present the metric definitions, per-case measurements, measured speedup, candidate videos, tested scope, and rationale for the choice. Show repeat variation and any limits on confidence. An exploratory run can finish with a shortlist and pending visual review.

## Reference files

- [Runtime integration and records](references/runtime-and-records.md) for commands, formats, resume checks, and schema v3.
- [Metric selection and decision rules](references/metrics-and-selection.md) for evaluator requirements and user preferences.
- [Verified model bindings](references/verified-models.md) for the Wan and HunyuanVideo pilots and scheduler mapping.

## Things not obvious from the docs

- The same shift value can produce different schedules across model families. Use each model's baseline and verify the effective timesteps. A shift that improves one step count can reduce similarity at another.
- Pixel similarity can penalize small time or position differences and hide defects in a small moving object. Inspect clips against the user's intended behavior. Report metrics in their own units and compare their trade-offs with latency.
- Exact baseline repeats provide a useful repeatability check. The user's acceptance limits still come from their objective. If resume encounters a changed fingerprint or artifact hash, investigate the difference before appending measurements.

## Related skills

- [Framework setup](../cosmos3-setup/SKILL.md) for installing a Cosmos Framework runtime.
- [Framework inference guide](../../../docs/inference.md) for Cosmos model inputs and supported backends.
