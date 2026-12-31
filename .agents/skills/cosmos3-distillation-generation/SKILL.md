---
name: cosmos3-distillation-generation
description: >-
  Use when planning or running Cosmos3-Super DMD2 distillation for four-step
  text-to-image or image-to-video students. Check the training YAML, resume
  at iteration five and export the student. For sampling with released weights
  use media inference. For video SFT use generation post-training.
---

# Distill a Cosmos3-Super generator

Choose a teacher and its released four-step student. Check the complete launch plan on one GPU
or run the six-iteration training recipe on a GB200 cluster. **Four steps** describes the
sampling schedule. The **six iterations** exercise checkpointing and resume.

## Read this first

1. Read the [recipe](references/distill/README.md) for topology, model terms and the data view.
   T2I takes one 768-class frame from a BridgeData2 clip. I2V takes 61 frames at 480p
   and conditions on the first. Both train a fake-score model initialized from the teacher.
2. Use the writable Framework checkout that contains this file. Start every block at its
   root. In a prepared evaluation workspace use the supplied checkout in `/app/repo`.
   Keep the same revision. Use a clean shell on Linux with CUDA and Python 3.13.
3. For validation, choose **one** example below. The harness runs the real recipe builder
   and validates the resulting YAML. The commands inside the launch transcript use
   temporary, unpopulated paths. Never execute that transcript.
4. Start cluster training only when explicitly requested and the allocation, access and
   shared path are ready. The checked-in profile requires **8 nodes × 4 GB200s**.
   The [16-GPU profile](references/distill/README.md#validated-topology-scope)
   requires coordinated changes to the launcher and TOML. A single node can validate
   a plan. It cannot exercise the distributed training phases.

## Prepare the environment

Check `nvidia-smi` and `df -h .`. Allow about 40 GiB for the training environment and
package cache. Follow [setup](../../../docs/setup.md) for driver requirements.
The shared helper uses the checkout's `.venv` or installs the locked CUDA training
dependencies with uv 0.11.29. It needs FFmpeg and ffprobe. If these are missing,
install them first on a shared machine. The helper can install them in a root Debian container.

```bash
bash examples/prepare_skill_training.sh
```

Wait for `Training environment ready`. The local checks require no model access,
dataset download or sign-in. Use a fresh output directory for each attempt.
Reports go under `outputs/` relative to `/app/artifacts` when present, or the checkout.

## 1. Check text-to-image

For a request such as “Which checkpoint feeds the exported text-to-image student?”,
validate the [T2I TOML](references/distill/toml/distillation_t2i.toml) and launcher together.

```bash
dest=outputs
if [[ -d /app/artifacts ]]; then dest=/app/artifacts/outputs; fi
bash examples/prepare_skill_training.sh python .agents/skills/cosmos3-distillation-generation/scripts/plan.py t2i "$dest"
cat "$dest"/launch_t2i.txt
```

Inspect the generated file `distillation_t2i.yaml` for `cosmos3_super_t2i_dmd2_smoke` and
`num_video_frames: 1`. The transcript should pair `nvidia/Cosmos3-Super-Text2Image`
with `nvidia/Cosmos3-Super-Text2Image-4Step`.

## 2. Check image-to-video

For a request to check first-frame conditioning before reserving a cluster, validate the
[I2V TOML](references/distill/toml/distillation_i2v.toml) and launcher.

```bash
dest=outputs
if [[ -d /app/artifacts ]]; then dest=/app/artifacts/outputs; fi
bash examples/prepare_skill_training.sh python .agents/skills/cosmos3-distillation-generation/scripts/plan.py i2v "$dest"
cat "$dest"/launch_i2v.txt
```

Inspect the generated file `distillation_i2v.yaml` for `cosmos3_super_i2v_dmd2_smoke` and
`num_video_frames: 61`. The transcript should pair `nvidia/Cosmos3-Super-Image2Video`
with `nvidia/Cosmos3-Super-Image2Video-4Step`.

### Verify either plan

The [plan checker](scripts/plan.py) captures the rank-zero dry run, checks both training
commands and runs the [native builder](references/distill/build_distillation_config.py)
with `--validate-only`. It reloads the YAML, checks the separate teacher and student
DCP paths, FSDP width 32 and sampler times 1, 15/16, 5/6 and 5/8. Verify the transcript
starts fresh through iteration 5, resumes strictly to 6, then exports from
`iter_000000006` with `--student-only-checkpoint-metadata`. Return both files and
identify them as a plan. No losses, checkpoint or export were generated.

## 3. Run the distributed recipe

Accept the [BridgeData2 terms](https://huggingface.co/datasets/nvidia/BridgeData2-Subset-Synthetic-Captions)
and the model terms linked in the [recipe table](references/distill/README.md#supported-recipes).
Verify rank zero can read both models and the Wan2.2 VAE using saved Hugging Face
credentials or `HF_TOKEN`. Never print credentials.

On every node activate the training environment with `source .venv/bin/activate`.
Use a fresh absolute `DISTILL_ROOT` on high-capacity shared storage, unique
`NODE_RANK` values 0–7, the same rank-zero address and a free common port.
Follow **one** launch block from the checkout root on each node.

- [Launch T2I](references/distill/README.md#launch-t2i)
- [Launch I2V](references/distill/README.md#launch-i2v)

Rank zero prepares assets. Check training logs for finite losses, the iteration-5
save, a successful strict resume and the terminal iteration-6 checkpoint. Inspect
the [output tree](references/distill/README.md#outputs) for the exported student.
Record any phases that did not run. Six iterations verify mechanics and cannot
establish sample quality.

## Recovery and related skills

- If a command refuses an existing output, preserve it. Choose another output directory
  for a plan or a new shared root on **every** node before a fresh training attempt.
- If a rank waits for files, inspect rank zero first. Check license acceptance,
  available space and mount visibility before submitting more work.
- If YAML validation fails, check the mode, shard count and checkpoint paths against
  the checked-in TOML. Do not bypass strict validation or mix teacher and student modes.
- For sampling, see [published four-step students](references/distill/README.md#inference-with-the-published-four-step-students).
  For supervised training, see [Generation](../cosmos3-post-train-generation/SKILL.md).
