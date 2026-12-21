---
name: cosmos3-post-train-bonsai-vineyard-lora
description: >
  Post-train a rank-32 Cosmos3-Nano LoRA on Bonsai Robotics vineyard videos, or compare the released vineyard
  checkpoint with base Nano on a held-out clip. Use when a user asks to reproduce the Bonsai vineyard recipe,
  prepare its seed-image, segmentation or depth requests, score base and tuned vineyard video against real footage, or reproduce the held-out panel and stretch gallery.
---

# Post-train and evaluate the Bonsai vineyard LoRA

One checkpoint generates vineyard video from a seed image, segmentation, depth, or both controls. The partner trained
on 50 front-camera clips and compared generations with real footage from a held-out day. For example, given
`vineyard_test_021`, produce base and tuned videos from the same segmentation, depth, caption and seed, then score both
against the RGB recording. The source recipe is by Sandeep Sam Zachariah (Bonsai Robotics) and Paula Ramos (NVIDIA).

| User goal                                                                 | Start here                                                            |
| ------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Prepare the four native inference requests and inspect their conditioning | Step 1. Python standard library only.                                 |
| Compare the published checkpoint with base Nano                           | Step 2. The partner measured inference on one 96 GB RTX PRO 6000.     |
| Train a new vineyard LoRA and export it                                   | Step 3. The reference allocation is eight A100-80GB GPUs on one node. |
| Recreate the six-clip panel and four out-of-domain comparisons            | [Full benchmark and gallery](references/full-benchmark.md)            |

For generic Cosmos SFT on a different dataset, use [Cosmos post-training](../cosmos3-post-training/SKILL.md).
For the four-stage simulation distillation pipeline, use [Simulation Transfer](../cosmos3-post-train-simulation-transfer/SKILL.md).

## 1. Prepare requests without weights

Use [the packaged fixture](assets/preparation-fixture.json) to check the native request format. It contains an original
synthetic seed and two short control videos. For model evaluation, use the real held-out clip in step 2.

Run the following block **from the directory containing this SKILL.md**. In a Framework checkout that directory is
`.agents/skills/cosmos3-post-train-bonsai-vineyard-lora/`. For a local run, `OUT` defaults to the current directory’s
`outputs/` folder. In the evaluator, set `OUT=/app/artifacts/outputs` in the same shell block.

```bash
OUT="${OUT:-$PWD/outputs}"
python3 scripts/make_specs.py \
  --fixture assets/preparation-fixture.json \
  --output-dir "$OUT"
```

Open the four JSONs in `$OUT/specs/` and check that every referenced input exists. Each request uses the same caption,
seed 2026, 720p, 15 fps and 35 steps.

| File suffix       | Expected input            | Frames | Guidance |
| ----------------- | ------------------------- | -----: | -------: |
| `__i2v.json`      | PNG seed in `vision_path` |    149 |        6 |
| `__seg.json`      | Segmentation MP4          |     61 |        3 |
| `__depth.json`    | Depth MP4                 |     61 |        3 |
| `__segdepth.json` | Both control MP4s         |     61 |        3 |

The three controlled requests use control guidance 0.9 and weight 1 per control. This step produces input files and
request specifications. A generated video or quality score requires step 2.

## 2. Compare base and tuned video

Follow [the held-out comparison](references/held-out-evaluation.md) to prepare the pinned checkpoint directories
and the RGB, segmentation and depth files for **one** public clip. The published Bonsai model is a full export of
about 30 GB. Use its directory as the tuned checkpoint. The same procedure accepts a local export from step 3.

Generate with identical conditions and verify that each video decodes to 61 frames at 1280×720 and 15 fps. Read the
base and tuned rows for PSNR, SSIM and LPIPS. The partner reported 12.21 vs 16.43 dB PSNR and 0.443 vs 0.292 LPIPS
on this clip. Use those values as a reference when interpreting your run and record your hardware and revisions.

## 3. Train and export

Follow [the training procedure](references/training.md) for the pinned Framework environment, dataset, VAE, base DCP
and storage requirements. Start with config composition. On an eight-GPU allocation, run the 10-step smoke and verify
validation loss, checkpoint creation, export and generation before scheduling 150 iterations. The recipe divides
the eight ranks between RGB, segmentation and depth in a 3:3:2 ratio. Do the single-GPU comparison separately.

## Source and permitted use

Credit the partner authors and retain the license notices. The [Bonsai data](https://huggingface.co/datasets/BonsaiRobotics/bonsai-vineyard-sample)
and [released model](https://huggingface.co/BonsaiRobotics/bonsai-vineyard-sample-lora) carry CC BY-NC 4.0
terms. The quick fixture contains synthetic geometry. Read the [partner’s illustrated recipe](references/partner-recipe.md) for the original videos, stills, metrics and limitations.
To reproduce the six vineyard clips and four out-of-domain clips, follow the [full benchmark](references/full-benchmark.md).
