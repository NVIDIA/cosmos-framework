---
name: cosmos3-post-train-reasoning
description: >-
  Fine-tune the Cosmos3 Reasoner. Use when the user wants LLaVA-OneVision
  image and text alignment on Nano, VideoPhy-2 physical plausibility scoring
  on Edge, Nano or Super, or a short test of these SFT recipes. For answering
  questions with a pretrained model use Reasoner inference. For text-to-video
  training use the generation skill.
---

# Post-train the Cosmos3 Reasoner

Prepare a multimodal batch, check the training configuration or run supervised
fine-tuning (SFT). For example, use a short clip of a moving square to train
Cosmos3-Edge for two optimizer steps and verify the losses and the distributed
checkpoint (DCP). The [full recipes](references/finetune/README.md) use public
datasets and the same four launchers.

## When to use this skill

| User goal                                 | Backbone                                          | Short check                                | Full recipe                                                                   |
| ----------------------------------------- | ------------------------------------------------- | ------------------------------------------ | ----------------------------------------------------------------------------- |
| Align image and text on LLaVA-OneVision   | Nano with Qwen3-VL-8B                             | [Image batch](#llava-onevision-on-nano)    | [500 iterations](references/finetune/toml/sft_config/llava_ov.toml)           |
| Score physics in video on a compact model | Edge with Nemotron-2B-Dense-VL and frozen SigLIP2 | [Two optimizer steps](#videophy-2-on-edge) | [50 iterations](references/finetune/toml/sft_config/videophy2_sft_edge.toml)  |
| Check VideoPhy-2 on Nano                  | Nano with Qwen3-VL-8B                             | [Video batch](#videophy-2-on-nano)         | [50 iterations](references/finetune/toml/sft_config/videophy2_sft_nano.toml)  |
| Check VideoPhy-2 on Super                 | Super with Qwen3-VL-32B                           | [Video batch](#videophy-2-on-super)        | [50 iterations](references/finetune/toml/sft_config/videophy2_sft_super.toml) |

For inference only, follow the [Reasoner inference guide](../../../docs/inference.md#reasoner).
For general dataset formats or other SFT tasks, use [Cosmos post-training](../cosmos3-post-training/SKILL.md).

## Read this first

1. **Select one route.** A preflight resolves a launcher's actual training
   configuration and processes a synthetic record. It stops before checkpoint
   conversion, full dataset loading or weight updates. Only the Edge short
   check trains. Run a full recipe only when the user requests training on
   the real data.
2. **Use the checkout containing this skill.** Run every command from the
   writable Framework checkout root, where `pyproject.toml` and the
   [shared launcher](../../../examples/_sft_launcher_common.sh) live.
   In a prepared evaluation environment, work in `/app/repo` after the
   supplied snapshot has been copied there. Keep that revision throughout.
   References and assets below are relative to this skill.
3. **Check resources.** Use a Linux host with CUDA, working Hugging Face
   access and room for the checkout's Python environment. For a cold cache
   provide `HF_TOKEN` through the environment to avoid anonymous rate limits.
   Keep credentials out of logs. The short checks fetch only
   [pinned releases](scripts/snapshot.py). The three preflights use just
   processor and tokenizer files. Edge fetches the full public
   [Cosmos3-Edge snapshot](https://huggingface.co/nvidia/Cosmos3-Edge).
4. **Separate working files from results.** The [check helper](scripts/check.py)
   prints a fresh working directory inside the checkout's outputs folder.
   Set `OUTPUT_ROOT` to an absolute scratch path to relocate it. Keep this
   outside the artifact directory. The last argument to the check command
   can specify a separate directory for the small JSON report. Its default
   is `/app/artifacts/outputs` when the artifact directory exists, or the
   checkout's outputs folder locally. Choose a fresh report directory on
   repeat runs. The helper refuses to overwrite an existing report.
   Keep the checkpoint and launch log
   in scratch. Never publish raw environment dumps.

## Prepare the environment

Inspect GPU use and disk space before installing or starting a job.

```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.free --format=csv
df -h .
```

Use one GPU for a preflight, four free H100s for the Edge short check and
the [source allocation](references/finetune/README.md) for full training.
For Edge reserve at least 45 GiB of scratch space after setup. In a local
two-rank check on RTX 6000 Ada in December 2026, the downloaded snapshot
occupied about 9 GiB and the two-step DCP about 25 GiB. These figures
exclude packages, caches and any full-dataset work.

Run [shared setup](../../../examples/prepare_skill_training.sh) once in a dedicated checkout. It installs
FFmpeg on Debian or Ubuntu when missing and running as root. Otherwise
provide FFmpeg with shared libraries, libx264 and ffprobe. For a fresh checkout
it selects the locked Python 3.13, uv 0.11.29 and PyTorch 2.10 training
environment (`cu130-train` for driver 580 or newer, `cu128-train` for
570–579). A different uv version can fail the project version check.

```bash
bash examples/prepare_skill_training.sh
```

Continue when the script reports `Training environment ready` with the torch version and expected
GPU count. The [environment helper](scripts/environment.sh) restores the
checkout's Python and CUDA libraries on each call. No separate activation
is needed. See [Framework setup](../../../docs/setup.md) for other systems.

## Run one short check

The original [fixture](assets/motion.json) describes two 16-frame 224 × 224
clips at 8 fps. Each split has a single red square moving smoothly or
jumping across the frame. The helper renders these with Pillow and FFmpeg.
It uses the Framework VideoPhy-2 conversation builder and repeats each
split's clip across 16 manifest entries so all ranks have enough records.
The 1–5 scores are illustrative. LLaVA uses only the first image and the
fixture's question about the square's color. No external media is needed.

### LLaVA-OneVision on Nano

Use the [alignment launcher](references/finetune/launch_sft_llava_ov.sh)
to resolve the Nano conversion target. The short check applies the Qwen
processor to the image and ShareGPT dialogue, then runs the VLM collator.

```bash
bash .agents/skills/cosmos3-post-train-reasoning/scripts/check.sh llava-ov
```

Verify `llava-ov.json` reports job `pre_exp012_llava_ov`, a nonempty
`pixel_values` tensor shape and supervised assistant tokens.

### VideoPhy-2 on Edge

Use the [Edge launcher](references/finetune/launch_sft_videophy2_edge.sh)
with the real released weights and a local train and validation split.
The smoke run uses fully sharded data parallelism (FSDP), SDPA, one
microbatch per optimizer step, no validation and no Hugging Face export.
It checks the padding rule before starting. Wait for the asynchronous
checkpoint write to finish.

```bash
NPROC_PER_NODE=4 bash .agents/skills/cosmos3-post-train-reasoning/scripts/check.sh videophy2-edge
```

Inspect `videophy2-edge.json`. Expect two finite losses and
`iter_000000002` with world size 4. A two-GPU local reproduction uses
`NPROC_PER_NODE=2`. Report the actual world size. Two observations alone
do not establish convergence or benchmark accuracy.

> **Skill note (not in the source)** — In the Edge smoke run the standard
> collator padded a 543-token sample to 544 positions. Edge computed
> rotary positions only for unmasked tokens, so attention failed on unequal
> lengths. The [Edge adapter](scripts/reasoner_collate.py) keeps the causal
> right padding visible to position construction while preserving the
> ignored labels and loss mask. It rejects already masked samples. Use it
> only with the unpadded inputs of this recipe. Set `EDGE_COLLATOR=stock`
> if your Framework build already handles this padding.

### VideoPhy-2 on Nano

Use the [Nano launcher](references/finetune/launch_sft_videophy2_nano.sh)
to resolve the eight-rank configuration. The short check reads a local
manifest record, decodes the clip with TorchCodec and collates a scored
conversation with the 8B processor.

```bash
bash .agents/skills/cosmos3-post-train-reasoning/scripts/check.sh videophy2-nano
```

Verify `videophy2-nano.json` reports job `videophy2_sft_nano`, the
`Cosmos3-Nano-Reasoner` conversion target, shard degree 8 and a nonempty
`pixel_values_videos` shape.

### VideoPhy-2 on Super

Use the [Super launcher](references/finetune/launch_sft_videophy2_super.sh)
to check that the Super recipe selects the 32B backbone and full sharding.
The short check exercises the same video reader with the 32B processor.

```bash
bash .agents/skills/cosmos3-post-train-reasoning/scripts/check.sh videophy2-super
```

Verify `videophy2-super.json` reports job `videophy2_sft_super`, the
`Cosmos3-Super` conversion target, a nonempty `pixel_values_videos` shape
and shard degree `-1` (infer from the training world size).

## Verify the output

1. Require exit status zero and inspect the JSON printed by the check and
   written under the requested filename. Each invocation resolves a fresh
   configuration using [the shared launch logic](scripts/sft.sh).
2. For a preflight, check that `mode` is `preflight`. The script verifies
   both supervised assistant and ignored prompt tokens, matching label and
   token masks, and padding to a multiple of 16. The conversion target is
   a planned path. Do not report model conversion or training.
3. For Edge, check that `mode` is `training`. The helper reads the actual
   loss lines from `launch.log`, follows `latest_checkpoint.txt`, reads
   `checkpoint_complete.json` and checks metadata and nonempty shard data
   for model, optimizer, scheduler and trainer. Report the two measured
   losses and per-component byte counts. A process exit alone is insufficient.

## Train on the full dataset

1. Read the [original recipes and dataset links](references/finetune/README.md).
   Accept any applicable terms. Budget separately for real data, base
   checkpoints, conversion, training state and exports. The source reports
   eight H100 80 GB GPUs. A four-rank setting alone does not guarantee fit,
   especially for the Super 32B model.
2. Choose one [full launcher](references/finetune/README.md#quick-start).
   The first Nano or Super run converts a matching Cosmos checkpoint with
   the Qwen visual tower. Edge reads the released snapshot directly.
   LLaVA streams data. VideoPhy-2 materializes both splits on disk. Use
   `DRY_RUN=1` with a launcher to inspect its configuration before training.
3. Start the same launcher without the dry-run setting on an idle allocation.
   The launchers default to eight ranks. Set `NPROC_PER_NODE` when using a
   different allocation. Choose a fresh absolute `OUTPUT_ROOT` for an
   independent run. Reuse a run only for an intentional, compatible resume.
4. Check finite losses, progress to the requested iteration and completed
   DCP components. For safetensors check [VLM export settings](references/finetune/README.md#export-to-hugging-face-safetensors).
   The [TAO alternatives](references/finetune/README.md#tao-agent-skills)
   include video QA and optical inspection workflows.

## If a step stops

- **CUDA or decoder import** — Check the driver's supported CUDA version,
  FFmpeg shared libraries and the wheel paths from the environment helper.
  See [environment troubleshooting](../cosmos3-env-troubleshoot/SKILL.md).
- **Download or conversion** — Check access to the named release and space
  in both the Hugging Face cache and working filesystem. Inspect any partial
  conversion before reusing it. Keep working checkpoints separate.
- **Launch failure** — Read `launch.log` in the printed working directory.
  Address the first failing rank or missing component before starting a new
  run. Never copy an earlier run's JSON as evidence for a failed check.
