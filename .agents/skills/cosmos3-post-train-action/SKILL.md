---
name: cosmos3-post-train-action
description: >
  Fine-tune Cosmos3-Nano for robot action prediction or forward dynamics.
  Use when preparing DROID, LIBERO-10, four-suite LIBERO or RoboCasa policy SFT,
  training an action-conditioned DROID video predictor, checking dataset layout
  and distributed launch settings before allocating GPUs, testing a RoboCasa
  checkpoint in closed loop, or converting egocentric hand poses to 57D actions.
  For inference with a released policy or general video generation, use the
  corresponding inference skill.
---

# Post-train Cosmos3-Nano for robot actions

## When to use this skill

- “Can I train a LIBERO policy on all four suites?” Choose a policy recipe, validate the launch and stage the suites.
- “Predict what the camera will see after these DROID actions.” Train forward dynamics on both outcomes.
- “Check the 64-node DROID launch before I book GPUs.” Generate a launch plan, then stop. This needs no GPUs, weights or robot dataset.

## Read this first

1. Use the **Framework checkout containing this skill**. When provided at `/app/repo`, use that copy. Shell blocks start at the checkout root and run as one Bash call. Links are relative to this skill. The [recipe directory](references/finetune/README.md) contains the launchers, TOMLs and default working data paths.
2. Choose the model output below. For a launch plan, read the table and go straight to [Preview the launch](#preview-the-launch). For training, also read the linked data guide, [prepare the training host](#prepare-the-training-host) and check the GPU allocation. Full recipes require at least eight GPU workers. For a two-step DROID weight update on four H100s, use the [synthetic training route](#train-on-a-tiny-droid-fixture).
3. Keep the default recipe directory names when staging data. Supply **absolute paths** for overrides, and use a fresh output directory for each smoke run. Do not run a launcher without `--plan` until the user wants training and the resources are ready.

## Action policy

Predict a chunk of actions from observations, robot state and a task prompt. Choose one row. The links cover data access, preprocessing and the corresponding training commands.

| Preview selector                                                 | Input and action contract                                   | Nodes × GPUs | Iterations / save interval |
| ---------------------------------------------------------------- | ----------------------------------------------------------- | ------------ | -------------------------- |
| [`droid`](references/finetune/README.md#quick-start)             | DROID successes, 8D joint positions, 32 steps, JSON prompts | 64 × 4       | 10000 / 1000               |
| [`libero-10`](references/finetune/README.md#libero-quick-start)  | `libero_10` only, 10D relative actions, 16 steps            | 2 × 8        | 2000 / 500                 |
| [`libero-all`](references/finetune/README.md#libero-quick-start) | Equal mix of spatial, object, goal and 10, same encoding    | 2 × 8        | 5000 / 500                 |
| [`robocasa`](references/finetune/README.md#robocasa-quick-start) | 18 target atomic tasks, 15D including mobile base, 32 steps | 4 × 4        | 16000 / 1000               |

- **DROID** — Stage [Cosmos3-DROID](https://huggingface.co/datasets/nvidia/Cosmos3-DROID) under a parent named `droid_plus_lerobot_640x360_20260412`. Point `DATASET_PATH` there and leave `DROID_ROOT` unset. For URI keys in the [keep-ranges filter](https://huggingface.co/datasets/KarlP/droid), set `DROID_FILTER_SOURCE_PREFIX` to the URI prefix **before** the complete relative episode ID. Preserve date and directory components. Use the same JSON prompt format at inference.
- **LIBERO** — Set `LIBERO_ROOT` to the individual suite for LIBERO-10 or to the parent of the four [LeRobot v3 suites](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3) for the mixture. Both use 20 fps, third-person and wrist views, and `quantile_rot` normalization.
- **RoboCasa** — Convert a copy of the original v2.1 export to LeRobot v3.0 before training. Set `ROBOCASA_ROOT` to the converted parent. The guide covers `TASK_SET=target_atomic` and the optional 65-task and 300-task pretraining splits. Keep the original export for [closed-loop evaluation](#check-a-robocasa-policy-in-simulation).

## Forward dynamics

Choose [`droid-fd`](references/finetune/action_fd_droid_posttrain.md) to predict video from an initial frame and a 16-step sequence of 10D end-effector actions. The default is one eight-GPU node, 20000 iterations and a checkpoint every 250 iterations.

Set `DATASET_PATH` to the [Cosmos3-DROID](https://huggingface.co/datasets/nvidia/Cosmos3-DROID) parent containing **both** `success` and `failure`. Each split can contain LeRobot metadata directly or under institution subdirectories. Pre-stage the DCP checkpoint and Wan VAE with the [forward dynamics preparation steps](references/finetune/action_fd_droid_posttrain.md#full-reproduction). The launcher checks all three paths before starting workers.

## Preview the launch

Use this for allocation planning. [The supplied inventory](assets/staging.json) lists synthetic file names and filter keys relative to the recipe's data directory. The [preview script](scripts/preview.sh) selects rank zero of the reference layout, sets an example rendezvous address, disables online logging and calls the matching training launcher in `--plan` mode. It ignores real job overrides. No account, CUDA setup or training environment is required.

Use Bash and Python 3.11+ with Pydantic 2. If that Python is absent, the script uses `uv` to provision isolated Python 3.13 and Pydantic 2.12.5. An uncached fallback needs network access for those dependencies. Use a provisioned interpreter for fully offline work.

**Worked example** — Check the DROID policy on 64 four-GPU nodes. Replace `droid` in the assignment with the requested selector. Use a fresh output path. The block stops if a report already exists and writes the JSON only after a successful preview. On failure, diagnose the error before retrying. Keep previous reports separate.

```bash
set -euo pipefail
set -C
recipe=droid
dest="$PWD/outputs"
if [[ -d /app/artifacts ]]; then dest=/app/artifacts/outputs; fi
mkdir -p "$dest"
report="$dest/$recipe.json"
[[ ! -e "$report" && ! -L "$report" ]] || { echo "Refusing to replace $report" >&2; exit 1; }
plan=$(bash .agents/skills/cosmos3-post-train-action/scripts/preview.sh "$recipe")
printf '%s\n' "$plan" > "$report"
cat "$report"
```

[The validator](scripts/plan.py) reads the actual torchrun arguments prepared by the [launcher helper](scripts/launcher.sh), checks the chosen TOML with the Framework SFT schema, builds ordered Hydra overrides and matches the expected dataset markers. The last override for a key wins. Verify each of these in the JSON.

- The expected experiment, dataset root, marker list, maximum iterations and save interval match the requested row. For LIBERO-10 the registered experiment is `action_policy_libero_nano`. The four-suite recipe includes `all` in its experiment name.
- `world_size` equals nodes × GPUs and also `shards` × `replicas`. All five recipes use eight shards. The example yields 256 workers and 32 replicas. The normalized DROID IDs retain `day-1/episode-1` and `day-2/episode-2`. RoboCasa must cover all 18 registered target tasks.
- `torchrun_argv` selects the matching SFT TOML, the last W&B setting is `disabled` and `training_started` is false. Preserve the JSON as emitted. Report the command, elapsed time, observed values and limits of the check.

**Stop here for a planning request.** This validates configuration and the inventory contract only. A plan cannot confirm real data availability, Hydra composition, VRAM fit, checkpoint quality or simulator results. The example rendezvous address and synthetic filter prefix must stay out of real launches.

## Train on a tiny DROID fixture

Use this route for a short **training** check of the DROID policy or forward dynamics.
For a request to plan an allocation, use the [launch preview](#preview-the-launch).
To run the original schedules with robot recordings, follow [full training](#prepare-the-training-host).

### Before starting

1. Reserve a single Linux host with four H100s (94 GiB each for the tested profile),
   32 GiB of shared memory and at least 150 GiB of free disk. Check `nvidia-smi` and
   `df -h .`. Start at the root of the writable Framework checkout containing this skill.
2. Accept the terms for [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano),
   [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and
   [Qwen3-VL tokenizer](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
   Use an authenticated Hugging Face login or `HF_TOKEN`. Never print credentials.
   This check needs no DROID download or robot connection.
3. Run the shared setup once. It checks the current training environment or installs
   locked dependencies into a new `.venv`. On a shared host, install FFmpeg and its
   shared libraries first. The helper can install FFmpeg in a root Debian container.

```bash
bash examples/prepare_skill_training.sh
```

When setup prints `Training environment ready`, run **one** example below.
The [fixture generator](scripts/prepare_droid.py) uses [six synthetic trajectories](assets/droid-trajectories.json).
Each has 36 frames at 15 fps, synchronized wrist and two exterior views, gripper
state and poses. The generator writes LeRobot v3 data locally. These coordinates
illustrate the training interface and must never be used to command real hardware.

### 1. Update a policy

To train the action predictor for two steps, use the four successful episodes and
the generated keep-ranges file. The policy uses joint positions and a 32-step horizon.

```bash
set -euo pipefail
bash examples/prepare_skill_training.sh python .agents/skills/cosmos3-post-train-action/scripts/prepare_droid.py \
  --output outputs-training/policy-data
bash examples/prepare_skill_training.sh python examples/nano_training_smoke.py policy \
  outputs-training/policy-run outputs/droid-policy-train.json \
  --dataset outputs-training/policy-data/droid_plus_lerobot_640x360_20260412 \
  --filter outputs-training/policy-data/droid-ranges.json
```

### 2. Update a forward dynamics model

To train a predictor of future video given actions, supply both the success
and failure splits. The recipe uses 16 steps of end-effector motion.

```bash
set -euo pipefail
bash examples/prepare_skill_training.sh python .agents/skills/cosmos3-post-train-action/scripts/prepare_droid.py \
  --output outputs-training/fd-data
bash examples/prepare_skill_training.sh python examples/nano_training_smoke.py fd \
  outputs-training/fd-run outputs/droid-fd-train.json \
  --dataset outputs-training/fd-data/droid_plus_lerobot_640x360_20260412
```

### Verify the updates

The [training driver](../../../examples/nano_training_smoke.py) converts the pinned
released Nano model to DCP. It runs the native recipe with four FSDP shards, one sample
per rank at resolution 256 and full activation checkpointing. EMA, compilation, validation,
checkpoint saving and export are off. No training state is uploaded.

Check the two losses and gradient norms against the run log. For each rank,
[optimizer hooks](../../../examples/observe_train.py) sample local weights and
the corresponding gradients before and after each optimizer call. Verify two
finite updates per rank with nonzero gradients and changed parameters. The JSON
report includes eight observations and peak CUDA memory. Relative report paths
start under `/app/artifacts` when present, or under the checkout. Keep model
files in the work directory.

On a failed setup, check host drivers and free disk. If a download fails, confirm
access to that repository before trying again. Keep earlier evidence intact
and choose fresh fixture, run and report paths for a new attempt. A successful
short run confirms updates on synthetic data. It does not measure task success,
closed-loop behavior or convergence on the full dataset.

## Prepare the training host

1. Follow [Framework setup](../cosmos3-setup/SKILL.md) in the same checkout. Use Python 3.13, the repository pin for `uv`, and the CUDA **training** group matching the host. Verify the CUDA allocation and TorchCodec video decode checks in [setup](../../../docs/setup.md). Use shared storage and working NCCL between nodes. Keep any CUDA compatibility directories the driver requires.
2. Check disk capacity, access terms and authentication for the selected dataset, [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) and [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B). Use the local Hugging Face login or inject `HF_TOKEN` through the environment. Keep credentials out of commands and logs.
3. Stage the selected data and checkpoints **once** on shared storage before multi-node use. The policy scripts can fetch the VAE, convert the base checkpoint to DCP and download LIBERO or the DROID filter when missing. Verify a complete DCP conversion before reusing a directory. Point `BASE_CHECKPOINT_PATH` to the DCP directory and `WAN_VAE_PATH` to the VAE file.
4. For the full layout run the corresponding launcher once on every node with `NPROC_PER_NODE`, `NNODES`, a distinct zero-based `NODE_RANK`, a common reachable `MASTER_ADDR` and `MASTER_PORT`. Use `EXTRA_TAIL_OVERRIDES` for space-separated Hydra overrides. Set `job.wandb_mode=disabled` for a local run or configure W&B explicitly. The policy and [forward dynamics guide](references/finetune/action_fd_droid_posttrain.md#validate-the-config) document the recipe-specific commands.

## Train on one eight-GPU node

This short example trains LIBERO-10 for ten iterations and requests a checkpoint at step ten. It changes the reference batch and schedule. Run only for an explicit training request after checking the host and data. The launcher can download missing inputs. Change the launcher for a different prepared recipe and supply the dataset variables above in the **same call**.

```bash
set -euo pipefail
source .venv/bin/activate
python -c 'import torch; assert torch.cuda.device_count() == 8, "Allocate exactly eight visible GPUs for this example"'
unset NNODES NODE_RANK MASTER_ADDR
export NPROC_PER_NODE=8
export OUTPUT_ROOT="$(mktemp -d "$PWD/action-smoke.XXXXXXXX")"
export EXTRA_TAIL_OVERRIDES="job.wandb_mode=disabled trainer.max_iter=10 trainer.logging_iter=1 checkpoint.save_iter=10 model.config.parallelism.data_parallel_replicate_degree=1"
echo "Check training output under $OUTPUT_ROOT"
bash .agents/skills/cosmos3-post-train-action/references/finetune/launch_sft_action_policy_libero_10_nano.sh
```

Verify that all ranks initialized, the loss stayed finite and the log reached the requested iteration. Inspect the resolved config, read `latest_checkpoint.txt` under the run's checkpoints directory and verify the referenced DCP directory has metadata and model shards. Report skipped or incomplete steps. Use the [export and conversion instructions](references/finetune/README.md#export-to-hugging-face-safetensors) for a policy release. Export DCP to Hugging Face before converting to Diffusers.

## Check a RoboCasa policy in simulation

Follow the [closed-loop guide](references/finetune/README.md#closed-loop-evaluation) and its [two-process smoke test](references/finetune/smoke_test_robocasa_eval.sh). Run the policy server in the training environment. Use a separate robosuite/RoboCasa Python for the evaluator to avoid conflicting dependencies. Accept the [guardrail model terms](https://huggingface.co/nvidia/Cosmos-Guardrail1) and allow the first download. Supply the run directory and the **original** task export for scene XML.

The smoke test launches its own server. Use an unused local port (default 8912) and leave `OUTPUT_DIR` unset to create a fresh directory. Wait for the server's `/info` response, then verify 15 action dimensions, state required, and the matching camera and horizon settings. Inspect the rollout count and task successes. A successful handshake alone says nothing about policy quality.

## Egocentric hand data

The [conversion guide](references/finetune/README_egocentric_hand_action.md) describes camera, wrist and fingertip conventions, optional normalization and padding. Use the Framework environment with the [converter](references/finetune/data_processing_for_egocentric_hand_action.py) for one bundled example.

```bash
set -euo pipefail
PYTHONPATH=. .venv/bin/python .agents/skills/cosmos3-post-train-action/references/finetune/data_processing_for_egocentric_hand_action.py \
  --output-dir "$PWD/outputs/hand"
```

Expect 122 annotated poses and 121 rows of 57 raw values for `ESCALE_000374`. Check the metadata and pose/fingertip roundtrip errors. The optional video frame count needs the Git LFS video and FFprobe. Compute statistics from the matching dataset before using model-space normalization.

## Troubleshooting

- An inventory error names the missing marker. Check the selected suite or split before downloading anything. An inventory success still requires real data for training.
- For a rank mismatch, check allocation, shard and replica degrees together. Changing only the number of torchrun processes leaves the original parallelism in place.
- If training cannot find a model config, confirm that it runs from the same Framework checkout that contains the skill. Avoid mixing a separately installed release with a newer checkout.
- For resume and checkpoint conventions, see [Framework post-training](../cosmos3-post-training/SKILL.md). For running a released policy, use [Cosmos action-policy inference](https://github.com/NVIDIA/cosmos/tree/main/skills/cosmos3-inference-action-policy).
