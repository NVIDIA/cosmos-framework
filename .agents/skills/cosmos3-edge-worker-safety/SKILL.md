---
name: cosmos3-edge-worker-safety
description: >
  Post-train the Cosmos3-Edge reasoner on iSafetyBench. Use when the user asks
  for worker-safety or industrial-hazard video classification, Cosmos3-Edge
  reasoner SFT, reasoner LoRA, or the balanced hazard split.
metadata:
  industry: MFG
  gpu-budget: S
---

# Worker-safety reasoner post-training

This skill is the recipe. Read and follow [README.md](README.md) in this directory before changing commands, data, or checkpoints. The assets, scripts, launchers, and configs named by that write-up are in this same folder.

Keep the model and dataset revisions pinned in the recipe, and run it on the framework checkout that contains this skill. Do not bundle or rehost a third-party dataset. Report the measured result with the hardware, seeds, and control named in the recipe.

> **Skill note (not in the source):** the source pinned a framework commit; the recipe now runs on the checkout that contains this skill, and the sentence above says so. Everything below this note was added for that checkout: what the recipe needs, which job fits which GPU, and a short check of the documented path on a small subset.

## Read this first

1. **Path convention.** Commands start from the framework repository root, the directory with `pyproject.toml`. `isafetybench/`, `scripts/` and `eval/` are relative to this skill directory, `.agents/skills/cosmos3-edge-worker-safety/`. `docs/` and `cosmos_framework/` are relative to the repository root.
2. **Choose the job by GPU memory** in the table below. The authors measured full SFT at about 93 GB reserved, more than an 80 GB GPU has; there it is unverified and not a route.
3. **The dataset is never copied.** iSafetyBench is CC BY-NC-SA 4.0. Every path downloads it at run time from the authors' Hugging Face repository at the pinned revision. Keep clips, frames and prepared media out of git (the default work folder is inside the checkout and git-ignored) and out of any shared output or artifact directory; share manifests, summaries, metrics and logs only.
4. **README blocks share one shell.** Its exports and its sourcing of `isafetybench/env.sh` do not carry over to a new shell call (skill note at the start of its Commands section). The short check below is one self-contained command per step.
5. **Give every step a long timeout.** Measured in a Linux container on one H100 NVL (2026-12-09): setup 4 to 7 minutes in two runs, most of it the `ffmpeg` packages; download 5 s; prepare 7 s; lora 3 minutes including the 9.2 GB snapshot; score 1 minute. Run each step as one shell call with a timeout of 20 minutes. Where the shell tool allows less (a 10-minute cap, for example), start the step detached, as `nohup bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh setup > setup.out 2>&1 & echo $! > setup.pid` (the same form for `lora` and `score`), then wait for it in the foreground with `tail --pid="$(cat setup.pid)" -f /dev/null; tail -n 5 setup.out` and the longest timeout the shell allows. The step passed when the lines this prints are its "Expected" lines; otherwise they are the error. If the wait is cut off, repeat the wait, not the step. The setup time is mostly a 105 MB package download and varies with the mirror. Never start a step again while it is still running.
6. **After a failure**, read "Things not obvious from the docs" below before changing a command.

## What fits which GPU

| Job                                        | GPU memory                                                                       | Measured by                          | On the checkout that contains this skill                                                                              |
| ------------------------------------------ | -------------------------------------------------------------------------------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| Full SFT, two jobs of 200 iterations       | about 93 GB reserved on one RTX PRO 6000 Blackwell, 97.9 GB                      | the authors, one run each            | not re-measured; on 80 GB unverified, not a route                                                                     |
| LoRA rank 16, two jobs of 300 iterations   | about 41 GB reserved on the same card                                            | the authors, one run each            | not re-measured; the job for 80 GB and 94 GB GPUs                                                                     |
| Short check: 4 LoRA iterations on 33 clips | 36 GB used during training (`nvidia-smi`); scoring allocates 8.4 GiB at its peak | this skill, one H100 NVL, 2026-12-09 | the path this skill's eval runs; fits one 80 GB GPU (scoring also passed limited to 78 GiB; not run on an 80 GB card) |

The zero-shot baseline and the scoring of an export run on the same GPU as LoRA. Disk: the full recipe needs about 120 GB (README); the short check needs the 9.2 GB reasoner snapshot, one LoRA checkpoint and one export (9.2 GB and 4.6 GB for the authors' LoRA run).

## Short check on a small subset

Five steps, in order, each one command from the repository root. The subset is fixed by the pinned dataset revision: per class, the first six source videos in sorted order and the first three clips of each, 33 clips (about 32 MB) from 12 source videos. The steps call the recipe's own functions and its LoRA launcher; [`scripts/run_subset.sh`](scripts/run_subset.sh) and [`scripts/subset.py`](scripts/subset.py) show every command. Steps 1 to 3 need no GPU and write every data file (split manifest, subset summary, balanced train manifest); a request for the prepared data only ends after step 3. Steps 4 and 5 need one GPU. Compare the last lines of each step with its "Expected" before the next step, and stop at the first error. The scores of a 4-iteration run mean nothing; this is a check that the path runs, not a result.

### 1. setup: tools and environment (no GPU)

```bash
bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh setup
```

Installs `ffmpeg` with `apt-get` when it is missing and the user is root (otherwise it prints the command and stops), then runs `uvx --from uv==0.11.29 uv sync --all-extras --group=cu130-train` in the checkout (`cu128-train` when `nvidia-smi` reports a driver older than r580; set `COSMOS_UV_GROUP` to choose yourself). The checkout pins uv 0.11.29, and `uvx` runs that version from any installed uv. Expected last lines: `environment ready: python 3.13.x torch 2.10.0+cu130 huggingface_hub 0.36.2` (versions from `uv.lock`) and an `ffmpeg version` line. Set `HF_TOKEN` in the shell first: neither repository is gated, but anonymous downloads are rate-limited.

### 2. download: the subset (no GPU)

```bash
bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh download
```

Expected last line: `subset ready: 33 clips from 12 source videos (16 hazard, 17 normal), revision 8336f1c5`.

### 3. prepare: grouped split and the balanced variant (no GPU)

```bash
bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh prepare
```

README steps 1 to 3 and the balancing of step 5 on the subset: profile, source-grouped split, silent 480p transcode, SFT conversations, test media, think-prefix check, the balanced train manifest, then the restore of the unbalanced one. Expected last lines:

```text
split {"train": 23, "val": 6, "test": 4} sources {"train": 8, "val": 2, "test": 2}
source overlap {"train-val": [], "train-test": [], "val-test": []}
prepared media: 33 files, 0 with audio, height [480]
think-prefix check passed
balanced train {"hazard": 12, "normal": 12} from {"normal": 12, "hazard": 11}
restored unbalanced train manifest: 23 entries
summary <repository root>/.agents/skills/cosmos3-edge-worker-safety/isafetybench/work/subset/data/isafety_sft/subset_summary.json
```

### 4. lora: four LoRA iterations with the Hugging Face export (GPU)

```bash
bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh lora
```

Checks that CUDA and the video decoder work, downloads `nvidia/Cosmos3-Edge` at the pinned revision (9.2 GB, the first time), restores the unbalanced manifest and runs `isafetybench/launch/launch_lora_isafety_edge.sh` on one GPU with the README's overrides shortened to 4 iterations, validation every 2 and one save with export at iteration 4. Expected: a `GPU ... free MiB` line, `reasoner snapshot ready:`, the launcher's settings, a `LoRA injection successful: N modules wrapped` line from the framework, then `export ready:` with a path that ends in hf_exports/iter_000000004 and a last line `training log:` with the path of lora.log. Without the `LoRA injection successful` line the step stops with an error: the run was not a LoRA run. Report it.

This is one command that runs for several minutes: use the long timeout or the detached form of "Read this first", and wait for `export ready:` or an error before the next step.

### 5. score: the export on the subset's test clips (GPU)

```bash
bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh score
```

README step 6 on the 4 test clips, with the pinned 2 FPS sampling. Expected: `export: ... 0 lora_ keys (adapters merged)`, then the metrics file's path followed by `num_scored 4 balanced_accuracy ... json_parse_rate ... gpu_peak_allocated_gib ...`. The metrics file also records the export it scored (path, file and tensor counts, 0 `lora_` keys) and the peak GPU allocation of the step. Two messages before the scores are expected: a tokenizer warning about an "incorrect regex pattern" and `This processor does not use the size parameter`. After 4 iterations the model still behaves like the base model, which may spend the 48-token budget thinking, so a `json_parse_rate` of 0 is not an error here. Only `num_scored 4` is a pass signal. During this step `nvidia-smi` can show most of the GPU's memory in use: PyTorch keeps freed blocks, the peak allocation was 8.4 GiB, and the step also passed with the process limited to 78 GiB.

## Verify the output

The results of the short check are under the work/subset folder inside `isafetybench/` (to move them, set `ISAFETY_SUBSET_WORK` to the same absolute path on every step; each step is its own shell call). Three locations do not move with it: the 9.2 GB reasoner snapshot in `isafetybench/checkpoints/Cosmos3-Edge` (set `EDGE_MODEL_PATH` to move it), `HF_HOME`, which the steps set to `isafetybench/.hf_cache` unless it is already set, and the environment in the checkout's `.venv`. The setup step also installs `ffmpeg` system-wide. `isafetybench/.gitignore` and the repository's `.gitignore` keep all of them out of git.

```text
work/subset/datasets/isafety-bench/              the 33 downloaded clips: never copy or share
work/subset/data/isafety_sft/split_manifest.json     counts, sources and classes per split
work/subset/data/isafety_sft/subset_summary.json     profile, split, source overlap, media check, balanced variant
work/subset/data/isafety_sft/train_meta_balanced.json   the balanced train manifest (24 entries)
work/subset/logs/lora.log                        the training log of step 4
work/subset/outputs/train/cosmos3/isafety/isafety_lora_edge_subset/hf_exports/iter_000000004/   the export
work/subset/results/metrics_lora.json            the scores of step 5 (class keys "0" = normal, "1" = hazard)
```

| Step     | Correct when                                                                                                                                    |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| download | the last line reports 33 clips from 12 source videos                                                                                            |
| prepare  | the split is 23 / 6 / 4, every source overlap list is empty, no prepared file has audio, and the summary file has `"restored_unbalanced": true` |
| lora     | the log has the `LoRA injection successful` line and the export directory holds config.json and safetensors files                               |
| score    | the step reports 0 `lora_` keys and the metrics file has `"num_scored": 4`                                                                      |

`ffprobe` and `ffmpeg` are available after the setup step. To hand results to someone else, copy the JSON files and the log, not the clips, the prepared media or the checkpoints.

## Things not obvious from the docs

- **`error: Required uv version`, or `Failed to parse pyproject.toml during settings discovery` followed by `No solution found`**: a plain `uv sync` with a uv other than 0.11.29 (the first message from a newer uv, the second from an older one). Use the setup step, or `uvx --from uv==0.11.29 uv sync ...` as in the README.
- **`Extra inputs are not permitted` for `lora_exclude_path_regex`**: a LoRA TOML written for the source's framework pins. This checkout's TOML schema has no such key; use `isafetybench/toml/isafety_lora_edge.toml` as shipped, which keeps adapters out of the vision tower with path-qualified target names.
- **`libnppicc.so`: cannot open shared object file**: TorchCodec needs the NVIDIA libraries of the environment. `isafetybench/env.sh` and both launchers put them on `LD_LIBRARY_PATH`; run Python through them, and do not clear `LD_LIBRARY_PATH` afterwards.
- **Fluent nonsense from the base model**: `nvidia/Cosmos3-Edge` was loaded with plain `transformers`. Score the base snapshot with the framework inference entry point and a training export with `isafetybench/isafety/hf_eval.py` (README, "Two loader rules").
- **`IndexError: 7` in `cosmos_framework/runtime/io/tokenizer/lidar_paths.py`**: the README's zero-shot step starts the framework inference entry point, which at framework revision `6e79f71` cannot be imported from a checkout fewer than three directories below `/` (for example `/app/repo`). Move or clone the checkout to a deeper path for that step. The short check does not use that entry point and runs at any depth.
- **Running `lora` a second time**: the step renames the earlier run directory with a timestamp and starts again from the base weights; nothing is deleted.
- **`no CUDA GPU visible` or a TorchCodec import error at the start of `lora`**: the step stops there, before the 9.2 GB download. See `../cosmos3-env-troubleshoot/SKILL.md`.

## Related skills

| Skill                                  | When to use                                        |
| -------------------------------------- | -------------------------------------------------- |
| `../cosmos3-setup/SKILL.md`            | framework installation and checkpoint downloads    |
| `../cosmos3-post-training/SKILL.md`    | post-training Cosmos3 generator models             |
| `../cosmos3-env-troubleshoot/SKILL.md` | import, CUDA, shared-library and download errors   |
