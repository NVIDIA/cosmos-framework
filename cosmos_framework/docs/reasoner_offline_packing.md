# Reasoner offline sequence packing

This tool turns a cached Reasoner recipe into **segmented, length-exact sequence
packs** that the packed Lance training loader consumes. It runs on CPU nodes and
can start long before training: training may begin as soon as the first segments
are published while later segments are still being prepared.

The tool only reads the existing Lance cache. It assumes the recipe has already
been exported to a local cache (`recipe_cache_manifest*.json`, row-index caches,
`conversations.lance` and `media.shards`).

## Quick start (for people)

You need:

- the recipe's local Lance cache (its `recipe_cache_manifest*.json`);
- your training settings: the experiment and overrides you will train with, a
  local model directory and the container image file;
- the pack length (for example `32768`) and your training topology:
  `LOGICAL_DP,WORKERS,CP`, where `LOGICAL_DP = GPUs / CP` and `WORKERS` is the
  number of dataloader workers.

Then:

1. **Plan once** on one CPU node ([step 1](#1-plan)). A full recipe takes a few minutes.
2. **Run** the same `run` job on as many CPU nodes as you like ([step 2](#2-measure-and-pack)).
   If a job stops, submit it again; it continues where it stopped.
3. **Check progress** with `status` ([step 3](#3-monitor-and-publish)). Training can start as soon
   as `<root>/schedules/<topology>/LATEST.json` exists. The validation set is measured and
   packed first, so `<root>/schedules/<topology>/validation/LATEST.json` appears before it.
4. **Train** with `data_setting.offline_pack_schedule_path=<schedule_path from LATEST.json>`
   (the packed loader comes with the packed-training merge request).

By default 1% of the recipe is held out as a validation set before packing
([Train/validation split](#trainvalidation-split)); training packs never contain it.

Good to know:

- Keep the Lance cache. Training still reads the samples from it.
- `Permission denied` on a shared cache: submit with that group as your primary
  group, for example `sg <group> -c "sbatch job.sh"`.
- Different settings (pack length, model, overrides, image, validation ratio or seed)?
  Use a new `--root`. Never edit files inside a root.
- Packs built before the validation split (or with another ratio or seed) cannot be
  used with a validation set from a new plan; plan and pack again. The Lance cache is reused.

## Instructions for agents

Follow these rules when you run this tool for someone:

1. **Ask, do not guess.** Before `plan`, confirm the recipe name, cache manifest
   path, training overrides (experiment and `model.config.policy.backbone.model_name`),
   container image file, pack length and every training topology (`LOGICAL_DP,WORKERS,CP`).
2. **Use a clean checkout at a fixed commit**, inside the training container, with
   `CONTAINER_IMAGE` exported. For real runs never pass `--allow-dirty-repo`,
   `--streams` or `--max-draws-per-stream`.
3. **Change preprocessing only through `data_setting.*` and `model.*` overrides.**
   Keep the default `data_setting.offline_pack_text_media_shuffle_ratio` (0.01) unless
   the user asks for the earlier no-swap behavior (`0`).
4. **Set `--pack-count-multiple`** to a common multiple of `LOGICAL_DP * WORKERS`
   for every topology (for example `8192` covers `1024,8,1` and `512,8,1`).
   Keep the default `--validation-ratio 0.01` and `--split-seed` unless the user asks
   otherwise; `--validation-ratio 0` disables the validation set.
5. **Never delete, move or edit anything inside `--root`.** To resume, submit the
   same command again.
6. **On failures** (`status` lists them under `failed`), read the records in
   `<root>/failures/`. For video decode timeouts, rerun with `--retry-failed` and
   fewer `--workers`. Do not use `--exclude-persistent-timeouts` unless the user
   agrees; it changes which samples are trained on.
7. **Done** means `status` shows every segment with `"packed": true`, `"failed": []`,
   and both `LATEST.json` files (training and `validation/`) have `"full_epoch": true`.
   Report both `schedule_path`s, their `total_batches`, the `split_id`, the train and
   validation sample counts (`status` → `split` and `accepted_samples_in_packed_segments`)
   and the excluded rows by reason (`drop_reasons` in each segment's `PACKED.json`).

## What is produced

Under one output root:

| Path                               | Content                                                                                                                                                                          |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `plan.json`                        | Frozen epoch: streams, weights, seeded draws, train/validation split, segments, packing settings                                                                                 |
| `preprocessing.json`               | Resolved training augmentors, processor file hashes and code revision                                                                                                            |
| `selections/`                      | Per stream, the seeded draw order mapped to physical source rows: training draws, then validation draws                                                                          |
| `measurements/`                    | Exact token and supervised-token counts for every selected row                                                                                                                   |
| `segments/<k>/`                    | Sample catalogs, the canonical pack plan, `PACKED.json` (with its role), `exclusions.parquet`. Training segments are `0 .. K-1`; with a split, segment `K` is the validation set |
| `schedules/<topology>/`            | Training: readiness receipts, `schedule_through_<k>.json`, `LATEST.json`                                                                                                         |
| `schedules/<topology>/validation/` | Validation: one receipt, `schedule_through_0000.json`, `LATEST.json`                                                                                                             |

Training reads the schedule with the segmented packed Lance loader
(`data_train=lance_segmented_pack_schedule` with
`data_setting.offline_pack_schedule_path=<schedule_through_k.json>`), which lands
in the packed-training merge request; this tool's output format is the one that
loader validates.

During training, offline packs control conversation membership and ordering, not
the realized token count. By default, the loader compares runtime augmentor fingerprints
with the measurement config and requires runtime lengths to equal recorded lengths.
The explicit `offline_pack_allow_augmentor_mismatch` and
`offline_pack_allow_length_mismatch` options relax these checks independently.
It retains configured per-conversation preprocessing, including `max_token_length`
filtering/truncation and tokenizer budgets. With the length opt-in enabled, pack
assembly imposes no additional length limit, so the combined pack may exceed the offline budget.
Attention boundaries, boundary loss masks, and position resets use runtime
conversation lengths. Artifact identity, source snapshots, and resume ordering
are still validated. Offline measurement and pack planning retain their budgets.

`VLMTokensPerSec` logs `packing/max_pack_length`, `packing/min_pack_length`, and
`packing/mean_pack_length` on the same cadence and window as global token throughput
(`every_n=20`, skipping the first 50 optimizer steps in the current preset). These measure
actual tokens per original pack before padding, across all ranks and accumulation
microbatches; merging several packs into one forward preserves their individual
lengths. CP replication leaves the extrema and mean unchanged.

Published catalog, schedule, receipt, and epoch metadata paths under the Cosmos shared
filesystem use `/path/to/data`, even when the publishing host
resolves that mount to `/path/to/data`. Other filesystem paths
retain their resolved namespace. Existing immutable publications are not rewritten;
rebuild in a fresh output root when existing sealed manifests contain the old
namespace. Publishing a new schedule alone cannot repair nested catalog paths.

## Epoch membership

The epoch follows the recipe weights exactly as the ordinary Lance loader does
(`WeightedEpochSchedule`): a stream with weight `w` and `N` cached sample groups
contributes `floor(w) * N` groups from complete passes plus `floor(frac(w) * N)` groups.
Groups are drawn without replacement in a seeded order (per-stream seed derived
from `--planning-seed`) **before** preprocessing. Each segment holds a
proportional slice of every stream, so every segment has the epoch's mixture.

Weights above one use independently seeded complete passes and a fractional
next pass. Each occurrence has a distinct draw position while referencing the
same source row; media is not copied. All occurrences retain epoch=0 augmentation
and the same identity-based train/validation assignment. Weights at or below one
preserve the original selection order. Caches with non-conversation sample
granularity and sample groups with more than one row are rejected when planning.

`--pass-layout` decides where the repeats of a stream with weight above one go:

- `shuffled_occurrences` (default): all of the stream's draws, every pass
  included, are shuffled together before segmentation. Every segment then mixes
  first occurrences and repeats; the share of already-seen samples grows smoothly,
  about `1 - (1 - x)^(w - 1)` at epoch position `x`. A row can occur twice within
  a few steps.
- `sequential_passes`: the passes follow one another, so the first `1/w` of the
  epoch holds only first occurrences and the rest only repeats. When a heavily
  weighted stream starts repeating, the training loss drops by a visible step while
  the validation loss does not (030_103: a 0.01 step at segment 11, where
  `nemotron_sft_audio_reasoning_source_*` at weight 6.18 entered its second pass).
  Plans made before the option behave like this.

Both layouts draw the same samples the same number of times; streams with at most
one pass are identical under both.

## Train/validation split

`plan` holds out a validation set **before** packing, so training packs never
contain a validation sample.

- **Split unit:** the media bundle of a conversation (`media_uuid` in
  `conversations.lance`) when it has media, otherwise the conversation itself
  (`conv_uuid`). All conversations about the same video or image share one unit, so
  that media is never in both sets.
- **Assignment:** a unit is in validation iff
  `blake2b64("media_or_conversation_blake2b64_v1", split_seed, unit) < validation_ratio * 2^64`.
  It depends only on the unit and the seed, never on the epoch, the stream, the draw
  order, the number of workers or packing. The same source row or media referenced
  twice always gets the same role.
- **Recipe weights are unchanged:** each stream's weighted epoch draws are selected
  first, exactly as without a split; those draws are then divided by role. Training
  plus validation is exactly the epoch's draws, and the validation mixture follows
  the recipe weights. `--validation-ratio` is a fraction of split units, so the
  sample fraction is close to it but not exact.
- **Options:** `--validation-ratio` (default `0.01`; `0` disables the split) and
  `--split-seed` (default `20261016`, independent of `--planning-seed`). The ordinary
  loaders' `data_setting.val_split_ratio` is not used by packing and must stay `0`;
  `plan` rejects a nonzero value.
- **Counts:** `plan.json` → `split.train_samples` / `split.validation_samples` are the
  selected draws per role; `status` → `accepted_samples_in_packed_segments` counts the
  samples in packed segments after preprocessing drops. For
  `cosmos35_midtrain_1011_run4`, 152,854,929 draws split into 151,323,223 training and
  1,531,706 validation samples (1.00%).
- **Identity:** `split_id` hashes the algorithm, ratio, seed and cache manifest. Both
  roles' `PACKED.json`, receipts and schedules record the same `split_id` with their
  own `role`, and the role is part of the schedule's stream identity, so training and
  validation receipts cannot be mixed.

The validation segment is measured and packed before the training segments, and
published for every requested topology. It never blocks training: if it cannot be
packed (for example every held-out row of a small plan is dropped), the training
segments are still packed and published, and `run` reports the validation error. Changing the ratio or seed needs a new plan
and new packs; the Lance cache is reused. Packs built without a split cannot serve as
the training input of a run that evaluates on a split's validation set.

## System prompt augmentation (opt-in)

`data_setting.system_prompt_injection_prob` defaults to `null`. In this mode,
the system prompt stage applies the original policy before tokenization. It accepts
the existing `data_setting.strip_original_system_prompt` and
`data_setting.custom_system_prompt` settings. Stripping removes all source system
messages when requested. Otherwise an existing leading system message is retained,
including empty content. A configured default is added when no leading system message remains.

The system prompt stage always runs before tokenization. Set
`data_setting.system_prompt_injection_prob` to a probability to enable augmentation.
Set `data_setting.strip_original_system_prompt=False` when opting in. For conversations with no
system message, empty system text (`[]`, `null`, `""`, or empty text parts),
`You are a helpful assistant.`,
`You are a helpful and harmless assistant.\n\nYou are not allowed to use any tools.`,
or a standalone `/think` or `/no_think`, it removes original system prose and uses that probability to insert one uniformly
chosen entry from the built-in Reasoner system prompt pool. The pool has 100
unique, general-purpose prompts with varied wording, tone and sentence structure;
it adds no task-specific roles, tool protocols or required output formats. The
pool is internal and has no configuration option. Matching strips surrounding
whitespace from the extracted text and then checks for an exact match. Whitespace-only
text counts as empty. Removing a standalone `/think` or `/no_think` changes the thinking-mode
cue in that training sample. A directive alongside other system prose stays with
that message. The stage also retains non-text system content and tool menus.

- `null` or unset: preserve the original behavior and legacy settings.
- `0.0`: remove matching generic/empty system prose without insertion.
- `0.5`: remove it; 50% keep no system prose, 50% choose uniformly from the pool (0.5% per default entry).
- `1.0`: always insert a uniformly chosen pool entry after removal for matching cases.

`system_prompt_injection_prob=0.0` disables insertion. The legacy
`custom_system_prompt` setting applies only in the default policy (`prob=null`).
Offline packing pins the system prompt stage's own random stream to sample
identity at epoch zero, so measurement and replay agree. The preprocessing
fingerprint includes the exact match set, ordered prompt pool, and a version for
changes to the opt-in policy's behavior. Default-mode catalogs are independent
of this fingerprint. Old packs and their cursors remain valid with matching
default prompt settings. Compatibility checks map the default stage back to the
equivalent tokenizer configuration. Under strict checks, enabling the new policy
or changing active settings requires new catalogs and schedules. Existing artifacts are never rewritten.

For a controlled training comparison that keeps the existing published sampling
order and pack membership, reuse the original schedule and explicitly set:

```bash
data_setting.system_prompt_injection_prob=0.5
data_setting.strip_original_system_prompt=False
data_setting.offline_pack_allow_augmentor_mismatch=True
data_setting.offline_pack_allow_length_mismatch=True
```

The first mismatch opt-out permits the changed augmentation fingerprint; the
second permits changed token lengths. The loader keeps the planned samples in
their original order and derives boundaries from actual runtime lengths rather
than repacking, truncating to the old lengths, or drawing replacements. The loader
does not recheck the original pack token budget against the new lengths, so a
pack can exceed that budget. Other
checks, including artifact integrity and chat-template/model-file checks, remain
in effect. Preprocessing failures still fail under the normal strict drop policy;
these flags do not make a changed configuration equivalent to the old one.

## Step by step

All commands run inside the training container from the repository root, with
the same container image that training will use.

### 1. Plan

Pass the **training command's Hydra overrides** after `--`. They determine the
processor, the length limits and every augmentor setting; packs are only valid for
training that resolves the same augmentors. Packing builds its augmentors from
`create_offline_pack_augmentor_config()` resolved against `data_setting.*` and
`model.*`, so change preprocessing through those fields (for example
`data_setting.custom_system_prompt=...`). Overrides that target a loader's
`augmentor_config` are rejected, since packing would otherwise ignore them.

```bash
python -m cosmos_framework.datasets.generator.lance.cli_build_offline_packs plan \
  --root /lustre/.../offline_packs/cosmos35_midtrain_run4_32k \
  --recipe cosmos35_midtrain_1011_run4 \
  --cache-manifest /lustre/.../cosmos35_midtrain_1011_run4_local_20261015/recipe_cache_manifest.lustre.json \
  --context-budget 32768 --num-segments 64 --first-segment-weight 0.1 \
  --pack-count-multiple 8192 \
  -- experiment=pre_exp021_003_qwen3_vl_235b_a22b_instruct_vit2k8k_mbs1_flop3s \
     data_setting.recipe_name=cosmos35_midtrain_1011_run4 \
     model.config.policy.backbone.model_name=/lustre/.../Qwen3-VL-235B-A22B-Instruct-Nemo-Chat
```

- `--context-budget`: the packed sequence length.
- `--num-segments` / `--first-segment-weight`: more segments let training start
  earlier; a small first segment starts it sooner still. Keep segments at a few
  million draws (for example 64 segments for the 153M-draw run4 recipe): packing and
  its validation work on one whole segment at a time, using node memory and `/tmp`.
- `--pack-count-multiple`: every segment's pack count is rounded up to this
  multiple by splitting complete conversations into extra packs. Training consumes
  one pack per logical data-parallel rank per step and needs complete worker
  rounds, so it must be divisible by `logical_dp * dataloader_workers`, where
  `logical_dp = WORLD_SIZE / context_parallel_size`. For example 1024 ranks, CP1
  and 8 workers need a multiple of 8192.
- `data_setting.offline_pack_text_media_shuffle_ratio`: probability of swapping a
  user turn's media and text, as the ordinary loader does. The default `0.01` is
  recommended for training; set `0` explicitly to reproduce packs built without the
  swap (the earlier packed runs). The value is part of the packing contract, so
  changing it needs a new plan under a new `--root`; the Lance cache is reused.
- `model.config.policy.backbone.model_name` must be a local directory; its
  tokenizer and processor files are hashed into the contract.
- `--container-image` (default `$CONTAINER_IMAGE`) must be the image file that
  training will run. Its file identity and the TorchCodec version are pinned in
  the plan; every later step checks that it runs in the same environment.
- Video streams get smaller measurement tasks (`--video-block-rows`); they are
  recognized by `--video-stream-pattern` on the stream name and URL root.

The plan step reads row-index metadata for every stream and writes the draw
ledgers; for a large recipe give it a CPU node and `--threads 32`.

### 2. Measure and pack

Every node runs one `run`; workers claim measurement tasks atomically, so any
number of nodes can join or restart at any time. With `--pack`, one node at a time
seals and packs each segment once all of its measurements exist, replays a few
packs to confirm their lengths, and publishes the requested topologies.

```bash
#!/bin/bash
#SBATCH --partition=cpu --nodes=16 --ntasks-per-node=1 --cpus-per-task=64 --mem=0 --time=04:00:00
export CONTAINER_IMAGE=/lustre/.../cosmos-framework_v12.0.0.sqsh   # the image training will run
srun --container-image="$CONTAINER_IMAGE" --container-mounts=/lustre:/lustre \
  --container-workdir="$REPO" \
  python -m cosmos_framework.datasets.generator.lance.cli_build_offline_packs run \
    --root "$ROOT" --workers 32 --pack --publish 1024,8,1
```

Export `CONTAINER_IMAGE` (the image file passed to `--container-image`) in the
job: every `run` and `pack` refuses to start unless that image, the TorchCodec
version, the code revision, the processor files and the resolved augmentors all
match the plan. Re-submitting the same command resumes where it stopped. Workers refresh the
claim of the task they are measuring; claims of stopped workers are released
after `--stale-claim-minutes` and measured again by any worker. A packing error
is logged and retried while measurement continues.

Observed per-process measurement cost on GB200 CPU nodes is about 0.1–0.6 s per
text row, 0.4 s per image row and several seconds per video row; video dominates.
Measurement tasks are ordered by segment, so early segments complete first.

### 3. Monitor and publish

```bash
python -m cosmos_framework.datasets.generator.lance.cli_build_offline_packs status --root "$ROOT"
python -m cosmos_framework.datasets.generator.lance.cli_build_offline_packs publish --root "$ROOT" --publish 512,8,1
```

Publishing is cheap and can be repeated for other training topologies, as long as
the pack-count multiple is divisible by their worker rounds.

## Drops and exclusions

Nothing is silently replaced or skipped:

- Official augmentor drops (for example malformed media) are recorded per row
  with their reason.
- Video decoding time depends on node load, so a timeout must not decide
  membership. A row that times out is retried in isolation after its block; if it
  still times out, its task fails and the segment is not packed. Rerun later
  (for example with fewer `--workers` per node) using `--retry-failed`. Only a plan
  created with `--exclude-persistent-timeouts` records such rows as
  `video_decode_timeout` exclusions instead; that choice is part of the epoch
  contract.
- Rows longer than the context budget are excluded as `exceeds_context_budget`.
- Each segment lists every excluded row in `exclusions.parquet`, and its counts
  by reason in `PACKED.json`.

Failed tasks are recorded under `failures/`, reported by `status`, and make `run`
exit with an error; rerun with `--retry-failed` after fixing the cause.

## Compatibility contract

Offline measurement records resolved augmentors, processor files, runtime versions,
and source Lance snapshots in the plan. Training validates the sealed artifacts,
runtime environment, and source snapshots. Runtime augmentor fingerprints and
measured token lengths must match unless their respective mismatch option is enabled.

Augmentor views remain pinned to sample epoch 0 for repeatable conversation
selection and formatting. Runtime preprocessing may differ from measurement;
runtime conversations after configured length filtering/truncation determine
attention boundaries and loss masking.
Changing preprocessing can therefore change realized pack sizes without rebuilding
the offline membership plan.

## Interface for the packed-training loader

A training run with validation reads, for one topology `<topology>` =
`ldp<LOGICAL_DP>_w<WORKERS>_cp<CP>`:

| Input               | File                                                                    |
| ------------------- | ----------------------------------------------------------------------- |
| Training schedule   | `schedule_path` in `<root>/schedules/<topology>/LATEST.json`            |
| Validation schedule | `schedule_path` in `<root>/schedules/<topology>/validation/LATEST.json` |

Both are `lance_segmented_offline_packs_v2` schedules; every segment points to an
immutable receipt and a sealed `recipe_global_pack_manifest.json`. Before using them
together, check:

1. `split.role` is `train` for the training schedule and `validation` for the
   validation schedule;
2. both have the same `split.split_id` and `stream_contract_sha256` (the same plan);
3. each receipt's `stream_sha256` equals `segmented_stream_identity(schedule)` of its
   own schedule (the role is part of that identity) and `split_role` matches.

A schedule without `split` comes from a plan with `--validation-ratio 0` and has no
validation set. Validation schedule example (abbreviated paths):

```json
{
  "kind": "lance_segmented_offline_packs_v2",
  "stream_contract_sha256": "5dfa171dd3684a392d5470d62f51479818442d63c1cce7be51ae349d7a31d03e",
  "recipe_name": "cosmos35_midtrain_1011_run4",
  "context_budget": 32768,
  "logical_data_parallel_size": 2,
  "workers": 1,
  "context_parallel_size": 1,
  "split": {
    "role": "validation",
    "algorithm": "media_or_conversation_blake2b64_v1",
    "validation_ratio": 0.1,
    "split_seed": 20261016,
    "split_id": "375d1b4cfa7c6b32742226b0aa9323191b53d57ebe0f17e7b081540244936a43"
  },
  "total_batches": 1,
  "segments": [
    {"index": 0, "start_batch": 0, "num_batches": 1, "receipt_path": "<root>/schedules/ldp2_w1_cp1/validation/receipts/0000.json"}
  ],
  "schedule_sha256": "049ab8679ea93643582bd52b5ebc1a4e9f44605da3ddffe3162b9c0c9e7f3e1b"
}
```

Its receipt:

```json
{
  "ready": true,
  "stream_sha256": "b6fb812e477c60fff4cf5c0da93765740cbe8b40316e3642b5e127804b37ddba",
  "segment_index": 0,
  "start_batch": 0,
  "num_batches": 1,
  "previous_receipt_sha256": null,
  "manifest_path": "<root>/segments/0002/packed/ctx32768/4055.../recipe_global_pack_manifest.json",
  "manifest_file_sha256": "349e6d806eb874c69441cf95504386d2f003edc9d66be0ff838b7ea0e889f233",
  "num_packs": 2,
  "accepted_samples": 12,
  "split_role": "validation",
  "plan_segment": 2
}
```

The training schedule has the same fields with `"role": "train"`, one segment per
packed training segment, and grows as segments are published. Each segment's
`PACKED.json` also records `role` and `split`.

## Mix independently prepared pack sources

Use this optional training loader to reuse shared old-data packs and separately
prepared capability packs. It reads existing artifacts without repacking or
changing conversation boundaries. Existing single-source, segmented and
validation loader groups keep their current behavior.

Prepare sources with the workflow above, using the same model/preprocessing,
context budget and publication topology (logical DP, CP and worker count). Pin a
**fully ready** immutable `schedule_through_<k>.json` for each training source;
include its final segment for a full source epoch. Do not pass `LATEST.json` or
append segments during a mixed run. Validation-role schedules are rejected.

For a training-only run, add these overrides to an offline-packed configuration:

```bash
data_train=lance_mixed_pack_schedules \
'data_setting.offline_pack_mixture_schedule_paths=[/old/schedule.json,/capability/schedule_through_0000.json]' \
data_setting.distributor_type=no_replace \
data_setting.distributor_seed=1993 \
trainer.run_validation=False
```

The loader shuffles the union within each existing logical-DP/worker shard using
the distributor seed, without replacement. CP replicas receive identical packs;
different DP ranks can select different sources in the same global batch. Every
supplied pack is consumed once. Proportions follow **pack counts**: 100k old
samples and 10k new samples do not imply a 10:1 ratio of steps or tokens. This
entry adds no source weights, oversampling, cross-source sample deduplication or
mixed-validation loader. Remove unwanted overlap before packing; repeated
references to the same pack artifact are rejected.

For one epoch, set `trainer.max_iter` to the sum of the training schedules'
`total_batches` divided by `trainer.grad_accum_iter`. With GAS=1, it is exactly the
sum of `total_batches` (already per logical DP rank). For GAS>1, the sum must be
divisible by GAS to consume a complete epoch. A larger horizon fails and an
exhausted snapshot cannot restart. Artifacts must cover complete logical-DP ×
worker rounds, as the producer already enforces.

Use normal full-state checkpoint/resume. The cursor binds the ordered source
list, schedules, receipts, artifacts, shuffle seeds and data partitioning. Keep
those inputs fixed on resume. Switching an existing segmented run to this loader
requires a new run with model-only loading.

### Explicit runtime mismatch options

Both options default to `False`, preserving strict preprocessing and measured-length
validation. Run5 explicitly enables both in its submission configuration:

```text
data_setting.offline_pack_allow_augmentor_mismatch=True
data_setting.offline_pack_allow_length_mismatch=True
```

The augmentor option permits runtime configuration and order changes, including
changed audio arguments, processor paths and supervision. It does not claim those
changes are semantically equivalent. Sealed descriptors, pinned preprocessing files,
source snapshots, plan membership and receipt checks are still validated. The length
option independently permits runtime conversation lengths to differ from measured
lengths. Runtime boundaries are used without capping the total pack length; each
conversation retains its augmentor `max_token_length` truncation.

These options apply to ordinary, segmented, mixed and held-out packed loaders.
Concatenation does not modify the source packs or their signatures. Recipe-global, segmented, mixed and held-out opt-in cursors
bind both options and the resolved runtime augmentor configuration and order. With the
augmentor opt-in, they also bind actual local processor/tokenizer file contents;
in-place file changes invalidate resume. The supported processor factories require
absolute local directories for this opt-in; remote repository sources must be staged
locally first. Original
strict cursors retain their identity; enabling an option changes it, so an existing
strict cursor cannot silently resume under the relaxed contract. Legacy dataset-local
loaders keep their existing iteration-only resume and do not provide this fingerprint
binding; use recipe-global schedules when changing runtime preprocessing.
