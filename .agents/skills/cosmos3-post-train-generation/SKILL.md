---
name: cosmos3-post-train-generation
description: >-
  Use when fine-tuning the Cosmos3 video generator on structured captions,
  checking a Vision SFT recipe, training Edge or Nano, or adapting Super
  attention with LoRA. Covers T2V, I2V and V2V. For four-step students use
  generator distillation. For scoring video use Reasoner post-training.
---

# Fine-tune the Cosmos3 video generator

Choose a [Vision SFT recipe](references/finetune/README.md) for captioned video.
To check the path before a long training job, use the small moving-square fixture.
The Edge check exercises distributed training. The Nano and Super checks decode
the same clip and resolve the production recipe without loading weights.

## Read this first

1. Identify the goal and pick one row below. Keep synthetic checks separate from
   training on BridgeData2 or a user dataset. A successful config check verifies
   input and settings. It cannot establish GPU memory fit, loss or output quality.
2. Use the writable Framework checkout containing this skill, with every shell block
   starting at the repository root. In a prepared evaluation workspace use the supplied
   checkout in `/app/repo` and keep that revision. Use Linux, CUDA and Bash.
3. Check `nvidia-smi`, `df -h .` and the free space on any separate cache mount.
   Allow about 40 GiB for a cold Python environment and package cache. For Edge
   allow **another 80 GiB** on the work filesystem, plus 32 GiB shared memory
   when using a container. These are short-check estimates.
4. Use a **new** work path for each attempt, outside the artifact directory.
   The examples write small JSON reports under `outputs/` (relative to
   `/app/artifacts` when present, otherwise the checkout). They keep the
   dataset, converted weights and checkpoints under the checkout's
   `outputs-training/`. Keep large files and credentials out of reports.

| Goal                     | Short check                                           | Full training                                                           |
| ------------------------ | ----------------------------------------------------- | ----------------------------------------------------------------------- |
| Edge full generation SFT | [Two steps on four GPUs](#1-train-edge-for-two-steps) | [Edge TOML](references/finetune/toml/sft_config/vision_sft_edge.toml)   |
| Nano full generation SFT | [Decode and resolve](#2-check-nano) on one GPU        | [Nano TOML](references/finetune/toml/sft_config/vision_sft_nano.toml)   |
| Super attention adapters | [Check LoRA](#3-check-super-lora) on one GPU          | [Super TOML](references/finetune/toml/sft_config/vision_sft_super.toml) |

## Prepare the checkout

Follow [setup](../../../docs/setup.md) for driver support. This helper uses the
checkout's training `.venv` or creates one with Python 3.13, uv 0.11.29 and the
locked CUDA training dependencies. Install FFmpeg with libx264, its shared
libraries and ffprobe first on a shared machine. The helper can install FFmpeg
in a root Debian container.

```bash
bash examples/prepare_skill_training.sh
```

Wait for `Training environment ready`. Each command below uses the same helper
to set the executable and library paths in a fresh shell. The
[check script](scripts/check.py) generates a 61-frame, 256 × 256 video at 24 fps
using [motion.json](assets/motion.json), decodes it with TorchCodec and writes
one record in `video_dataset_file.jsonl` under the generated training split. The structured `caption_json`
covers frames 0–60 inclusive. No BridgeData2 download is needed for any short check.

## 1. Train Edge for two steps

For a request to verify loss and checkpointing, reserve four GPUs such as H100s.
Accept the [Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) and
[Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) terms. Authenticate
with a saved Hugging Face login or `HF_TOKEN`. Never print the token.
The script pins both downloads and converts the released Edge snapshot to DCP.

```bash
bash examples/prepare_skill_training.sh python .agents/skills/cosmos3-post-train-generation/scripts/check.py \
  edge outputs-training/edge outputs/edge.json
```

For a two-GPU development check only, append `--workers 2` when both GPUs have
sufficient memory. The short run uses one sample per batch, one accumulation step,
compilation and validation off, no HF export and a save at iteration 2.
The reference schedule in the report describes the unmodified full recipe.

Verify two finite losses in the Edge work directory’s `train.log` and compare them with
the `edge.json` report. Under `outputs-training/edge/outputs/cosmos3/sft/vision_sft_edge/checkpoints/`,
`latest_checkpoint.txt` must name `iter_000000002`. The checker reads the completion
marker, world size, metadata and shard sizes for model, optimizer, scheduler and
trainer. A directory alone does not establish completion.

## 2. Check Nano

For a request to confirm an eight-GPU full fine-tune before downloading any weights,
compose the training TOML and inspect the decoded clip.

```bash
bash examples/prepare_skill_training.sh python .agents/skills/cosmos3-post-train-generation/scripts/check.py \
  nano outputs-training/nano outputs/nano.json
```

Check the `nano.json` report for `vision_sft_nano`, 61 decoded frames, context parallelism
1, data parallelism 8 and EMA enabled. Full SFT updates the selected generation
parameters, including `moe_gen`. The understanding pathway remains outside the
optimizer selection. The full run saves every 100 iterations through 500.

## 3. Check Super LoRA

For a request to check adapter scope and sharding, inspect the actual optimizer
and model configuration before allocating a training node.

```bash
bash examples/prepare_skill_training.sh python .agents/skills/cosmos3-post-train-generation/scripts/check.py \
  super outputs-training/super outputs/super.json
```

Verify the `super.json` report reports rank 16, alpha 32, the four generation-path
attention projections and only `lora_` optimizer keys. Context parallelism 2 and
data parallelism 4 divide the eight workers. EMA and compilation are off.
The [LoRA guide](references/finetune/README.md#lora-fine-tuning) explains how to
avoid adapting the understanding tower when changing targets.

## 4. Launch a full recipe

Use the [full training instructions](references/finetune/README.md#quick-start)
only when requested. Accept the dataset and model terms first. The launchers
default to eight GPUs, download BridgeData2 and the VAE, convert the base model
and train. Select **one** launcher. For example, on the eight-GPU Nano profile:

```bash
source .venv/bin/activate
bash .agents/skills/cosmos3-post-train-generation/references/finetune/launch_sft_vision_nano.sh
```

For custom data, validate the [JSONL schema](../../../docs/dataset_jsonl.md)
and use the [raw training interface](../../../docs/training.md) with the
matching TOML. The example launchers manage their own BridgeData2 directory.
For a completed run, verify the latest DCP and follow the
[export and Diffusers instructions](references/finetune/README.md#export-to-hugging-face-safetensors).

## Troubleshooting

- On access denial, check the selected model terms and authenticated account before retrying.
  On a decoder import error, verify FFmpeg shared libraries and use the setup helper.
- On a failed run, inspect its log, disk space and GPU allocation. Keep earlier work
  intact and select fresh work and report paths. For full launchers use a fresh
  absolute `OUTPUT_ROOT`. Use the [training guide](../../../docs/training.md) for intentional resume.
- For four-step students use [Distillation](../cosmos3-distillation-generation/SKILL.md).
  For visual question answering or physics scoring use [Reasoning](../cosmos3-post-train-reasoning/SKILL.md).
