<p align="center">
    <a href="https://github.com/NVIDIA/Cosmos"><img src="https://github.com/user-attachments/assets/28f2d612-bbd6-44a3-8795-833d05e9f05f" width="274" alt="NVIDIA Cosmos"/></a>
</p>

# Cosmos Framework

**Cosmos Framework** is a PyTorch toolkit for training and serving physical AI models. 

Fine-tune Cosmos3 for video generation, visual reasoning or robot control and deploy it with [NVIDIA NIM](#optimized-inference-with-nvidia-nim). You can also train non-Cosmos models, such as Qwen, on text and images, or improve policy models such as GR00T-N1.7 and π0.5 in simulation.

<div id="framework-documentation"></div>

## Table of contents

[Setup](#setup) · [Training](#training-pipelines-and-recipes) · [Support matrix](#support-matrix) · [AutoML](#automl-preview) · [Simulation](#simulation) · [Customize](#customize-a-recipe) · [Debug](#run-and-debug-training) · [Inference](#inference) · [Serving](#serving) · [Quantization](#quantization) · [Policy server](#policy-server) · [Agent skills](#agent-skills) · [Reference](#reference)

## Setup

Use [`uv` 0.11.29](./docs/get_started/quickstart.md#install). Choose the environment for your workload before installing dependencies.

| Workload                                                                        | Start here                                                                                                                                                                        |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Cosmos3 fine-tuning or inference                                                | [Local installation](./docs/setup.md#installation) or [NGC container](./docs/setup.md#quickstart-from-the-recommended-base-image)                                                 |
| Qwen conversation fine-tuning                                                   | [Install the SFT environment](./docs/posttrain/guides/sft.md#2-quick-start)                                                                                                       |
| Reinforcement learning (RL), preference training or distillation with Posttrain | [Start the container](./docs/posttrain/howto/run-posttrain.md#1-start-the-container) and [install the runtime](./docs/posttrain/howto/run-posttrain.md#2-install-the-environment) |

### Generate a video on one GPU

For the [Cosmos3-Nano quickstart](./docs/get_started/quickstart.md), budget about 150 GiB of disk space. The weights alone use about 32 GB of GPU memory.

Check the [system requirements](./docs/setup.md#system-requirements), [verify GPU access and video decoding](./docs/setup.md#verify-the-gpu-and-media-runtime), then [sign in to Hugging Face](./docs/get_started/quickstart.md#sign-in-to-hugging-face).

Activate the Cosmos3 environment and run this command from the repository root.

```shell
python -m cosmos_framework.scripts.inference \
    --parallelism-preset=latency \
    -i "inputs/omni/t2v.json" \
    -o outputs/omni_nano \
    --checkpoint-path Cosmos3-Nano \
    --seed=0
```

Open `outputs/omni_nano/t2v/vision.mp4`. To compare prompts, edit [`t2v.json`](./inputs/omni/t2v.json), keep the seed fixed and choose a new output directory.

<div id="training"></div>

## Training pipelines and recipes

<div id="supported-models-by-training-pipeline"></div>

### Support matrix

| Training pipeline                                                              | Reasoning                                                                                                                                                                                                 | Generation                                                                                     | Action                                                                                                                                                                       |
| :----------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **[SFT](./docs/post_training/model_algorithm_support.md#supervised-training)** | [Cosmos3](./examples/README.md#recipe--launch-shell), [Qwen](./docs/posttrain/guides/sft.md), HF\*                                                                                                        | [Cosmos3](./docs/training.md#step-3--run-training) · Full / [LoRA](./docs/sft_config.md#model) | [Cosmos3](./docs/post_training/choose_path.md#sft), [GR00T-N1.7](./docs/post_training/model_algorithm_support.md#gr00t-choosing-a-repository-and-handing-off-a-checkpoint)\* |
| **[Flow-DPO](./docs/posttrain/guides/dpo.md)**                                 | —                                                                                                                                                                                                         | [Cosmos3-Nano](./docs/posttrain/howto/run-posttrain.md#4-dpo)                                  | —                                                                                                                                                                            |
| **[GRPO](./docs/posttrain/guides/grpo.md)**                                    | [Cosmos3](./docs/post_training/choose_path.md#rl)†, [Qwen](./docs/posttrain/guides/grpo.md#2-quick-start), [Alpamayo](./docs/post_training/model_algorithm_support.md#scope-and-adaptation-notes)\*, HF\* | —                                                                                              | —                                                                                                                                                                            |
| **[Token PPO](./docs/posttrain/guides/ppo.md)**                                | [Cosmos3](./docs/post_training/choose_path.md#rl)†, [Qwen](./docs/posttrain/howto/run-posttrain.md#5-ppo), HF\*                                                                                           | —                                                                                              | —                                                                                                                                                                            |
| **[Joint PPO](./docs/posttrain/howto/run-posttrain.md#8-embodied-ppo)**        | —                                                                                                                                                                                                         | —                                                                                              | [GR00T-N1.7](./docs/posttrain/guides/joint-ppo-gr00t-public.md), [π0.5](./docs/posttrain/guides/joint-ppo-pi05-public.md)                                                    |
| **[OPD](./docs/posttrain/guides/opd.md)**                                      | [Cosmos3](./docs/post_training/choose_path.md#rl)†, [Qwen](./docs/posttrain/howto/run-posttrain.md#6-opd), HF\*                                                                                           | —                                                                                              | —                                                                                                                                                                            |
| **[DiffusionNFT](./docs/posttrain/guides/nft.md)**                             | —                                                                                                                                                                                                         | [Cosmos3-Nano](./docs/posttrain/howto/run-posttrain.md#7-nft)                                  | —                                                                                                                                                                            |

\* Additional integration required. HF covers other compatible Hugging Face decoders and VLMs. GR00T SFT provides action-head training only. Alpamayo requires AlpaGym and AlpaSim for GRPO-like training.

† For token-based RL and OPD, [export Cosmos3-Nano or Super Reasoner as Qwen3-VL](./docs/post_training/choose_path.md#rl).

To run [Dr-GRPO](./cosmos_framework/posttrain/configs/dr_grpo_qwen3b_gsm8k.py) or [GSPO](./cosmos_framework/posttrain/configs/gspo_qwen3b_gsm8k.py), [apply the variant settings to a copy of the public GRPO recipe](./docs/posttrain/guides/grpo.md#2-quick-start).

[Detailed model compatibility](./docs/post_training/model_algorithm_support.md) · [GPU-tested recipes](./docs/posttrain/index.md#qualified-commands) · [Reference hardware and run times](./docs/posttrain/howto/run-posttrain-qa.md)

### AutoML (preview)

Use **[AutoML](#automl-preview)** to automatically tune Reasoner training settings, or optimize a system prompt with a fixed checkpoint for your use case.

| Workflow                                                               | Search space                                                        | Example                                                                           |
| :--------------------------------------------------------------------- | :------------------------------------------------------------------ | :-------------------------------------------------------------------------------- |
| [SFT hyperparameter optimization](./docs/automl.md#prepare-and-review) | Learning rate, weight decay, batch size and gradient accumulation   | [Search up to four learning rates](./examples/automl/reasoner.yaml)               |
| [GEPA Auto-Prompter](./docs/automl-prompts.md)                         | System prompt, frame count and pixel budget with a fixed checkpoint | [Tune the prompt and try 8 or 16 frames](./examples/automl/reasoner-prompts.yaml) |

[Install the AutoML core](./docs/automl.md#installation-from-source) separately after `uv sync`. Set the paths and revisions in the SFT template, then preview the search from the repository root without using GPUs.

```bash
uv run --no-sync cosmos-automl plan --manifest examples/automl/reasoner.yaml --workspace outputs/automl
```

### Supervised fine-tuning

For Cosmos3, [choose a recipe and launch script](./examples/README.md). For Cosmos3-Nano Vision SFT on eight GPUs, follow steps 1 and 2 of the [training guide](./docs/training.md), run `bash examples/launch_sft_vision_nano.sh` and [check the saved configuration and checkpoints](./docs/training.md#outputs).

For Reasoner SFT, start with [ShareGPT or LLaVA video conversations](./examples/README.md#video-sft-recipes), [streaming image-text data](./docs/custom_dataset.md#reasoner-vlm--huggingface-image-text-dataset-streaming) or the [DAFT and Cosmos video Q&A recipe](./docs/training.md#hybrid-video-reasoning-sft).

### Post-training and RL

See the [Posttrain guides](./docs/posttrain/index.md) for distributed runs or follow the [single-host walkthrough](./docs/posttrain/howto/run-posttrain.md). The [four-GPU GRPO recipe](./docs/posttrain/howto/run-posttrain.md#3-grpo) trains Qwen2.5-3B on GSM8K with the policy and vLLM sharing GPUs.

<details>
<summary>Check GRPO without GPUs, then run five steps on four GPUs</summary>

Complete [container setup and installation](./docs/posttrain/howto/run-posttrain.md#1-start-the-container) through step 2 to set `POSTTRAIN_PY`. Run the manifest check from the repository root inside the container.

```bash
"$POSTTRAIN_PY" -m cosmos_framework.posttrain.entrypoints.grpo \
  --config cosmos_framework/posttrain/configs/grpo_qwen3b_gsm8k_public_4gpu.py \
  --validate-manifest
```

`bind_check: ok` confirms the [worker and data contracts](./docs/posttrain/howto/preflight.md). GPU memory use still depends on the model and batch size.

```bash
"$POSTTRAIN_PY" -m cosmos_framework.posttrain.entrypoints.grpo \
  --config cosmos_framework/posttrain/configs/grpo_qwen3b_gsm8k_public_4gpu.py -- \
  job.name=grpo_public_4gpu rl.max_steps=5
```

Look for five steps with finite losses. This recipe [disables checkpoint saves by default](./docs/posttrain/howto/run-posttrain-qa.md#how-often-do-the-recipes-write-checkpoints).

</details>

<div id="transfer-auto-and-sim-auto"></div>

### Simulation

Train autoregressive video models for closed-loop interactive simulation.

- **Driving** · For new cameras or LiDAR, [fine-tune Transfer-Auto](./.agents/skills/cosmos3-post-train-simulation-auto/SKILL.md#fine-tune-transfer-auto) **before** [distilling Sim-Auto](./.agents/skills/cosmos3-post-train-simulation-auto/SKILL.md#distill-sim-auto). See the [training stages](./docs/training_sim_auto.md) or [run the released model](./docs/inference_sim_auto.md).
- **Two-arm manipulation** · [Check the data](./docs/bimanual_data_preflight.md) before training [Sim-Bimanual](./.agents/skills/cosmos3-post-train-simulation-bimanual/SKILL.md).
- **Video from spatial controls** · Train [Sim-Transfer](./.agents/skills/cosmos3-post-train-simulation-transfer/SKILL.md) with inputs such as depth maps.

## Shared components and infrastructure

### Customize a recipe

[Choose a training path](./docs/post_training/choose_path.md), then adapt the closest example. Use [TOML](./docs/sft_config.md#toml-at-a-glance) for native Cosmos3 SFT or [Python recipes](./cosmos_framework/posttrain/configs/grpo_qwen3b_gsm8k_public_4gpu.py) and [command-line overrides](./docs/posttrain/reference/config.md#selecting-and-overriding) for Posttrain.

| Change              | Where to start                                                                                                                                                                                                                                                                                                                    |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model or checkpoint | [Load all or selected weights](./docs/sft_config.md#checkpoint) or [adapt a compatible Hugging Face model](./docs/post_training/model_algorithm_support.md#adding-or-qualifying-another-combination).                                                                                                                             |
| Training data       | Follow the [caption format](./docs/dataset_jsonl.md#format) for [video SFT datasets](./docs/dataset_jsonl.md), [map prompts and references](./docs/posttrain/howto/custom-reward.md#data-contract) for GRPO or [load preference pairs](./docs/posttrain/howto/custom-data.md#select-a-custom-dpo-preference-source) for Flow-DPO. |
| Reward              | [Score a group of responses](./docs/posttrain/howto/custom-reward.md#group-native-online-provider-contract), [score generated images](./docs/posttrain/guides/nft.md#2-quick-start) or [adapt a video reward model](./docs/posttrain/howto/custom-reward.md#rank-local-decoded-video-adapter).                                    |
| Validation          | Check [Posttrain SFT loss and gradient norms](./docs/posttrain/guides/sft.md#6-metrics-and-validation) or [schedule DPO accuracy and RL reward checks](./docs/posttrain/howto/train-time-validation.md#schedule-and-metrics).                                                                                                     |
| OPD teacher         | [Prepare the teacher checkpoint](./docs/posttrain/howto/checkpoint-artifacts.md#materialize-an-opd-teacher) and [configure the teacher runtime](./docs/posttrain/reference/config.md#opd-additions-rl).                                                                                                                           |
| Simulator           | [Implement `EmbodimentMap`, `Simulator` and `SimSession`](./docs/posttrain/howto/sim-integration.md#0-the-ownership-boundary) to reuse the rollout loop.                                                                                                                                                                          |

### Run and debug training

| Problem                        | What to check                                                                                                                                                                                                                                                 |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Cosmos3 SFT runs out of memory | [Check allocator fragmentation and activation checkpointing](./docs/faq.md#q-i-get-torchcudaoutofmemoryerror-during-training-sft) before adding GPUs.                                                                                                         |
| GRPO runs out of memory        | [Offload trainer state to the CPU](./docs/posttrain/howto/batching.md#colocated-offload-what-the-trainer-holds-while-the-rollout-runs) during generation or [move rollout to separate GPUs](./docs/posttrain/guides/grpo.md#4-topology-and-launch) with NIXL. |
| GRPO loss stays flat           | Check [`train/grpo_informative_group_count`](./docs/posttrain/guides/grpo.md#6-is-it-training-correctly). A group with identical rewards contributes no gradient.                                                                                             |
| Posttrain starts over          | Check the [save interval](./docs/posttrain/howto/run-posttrain-qa.md#how-often-do-the-recipes-write-checkpoints). [`rl.resume=auto`](./docs/posttrain/howto/run-posttrain.md#9-outputs-and-resume) needs a complete checkpoint under the same job identity.   |

## Inference

For Cosmos3, [run batch inference](./docs/inference.md), [serve requests with Ray and Gradio](./docs/faq.md#q-how-do-i-run-online-inference-with-ray) or [choose a backend](./docs/deploy/serving.md) such as Diffusers, Transformers or vLLM. Use the [standalone wrappers](./packages) to integrate with an existing application.

To reduce GPU memory use, try [CPU offloading for Cosmos3-Nano](./packages/diffusers-cpu-offloading/README.md). For [load-time quantization](./docs/inference.md#model-arguments), set `--dp-shard-size 1` and choose `fp8`, `mxfp8` or `nvfp4` with `--quantization-method`. MXFP8 and NVFP4 require Blackwell GPUs.

## Serving

<div id="inference-optimization-with-nvidia-nim"></div>

<div id="prebuilt-container"></div>

### Optimized inference with NVIDIA NIM

An **NVIDIA NIM** is a production-ready container that runs AI models on NVIDIA GPUs and exposes them through standard APIs. Cosmos3 NIM supports generation and reasoning. Start with a standard model or bring your own checkpoint (BYOC).

Cosmos3 NIM comes preconfigured with optimizations such as FP8 and NVFP4 precision, speculative decoding, and video token pruning. For example, on a single H20, Cosmos3-Nano generated 480p video **about 3× faster** with NIM in FP8 than with PyTorch in BF16. With CPU offloading, the Nano Generator in BF16 needs **31 GiB of GPU memory instead of 58 GiB**.

Cosmos3 NIM is free to use for development, evaluation, and production deployments, with enterprise support through an NVIDIA AI Enterprise license.

[Deploy Cosmos3 NIM](https://docs.nvidia.com/nim/cosmos/latest/deployment.html)

<div id="custom-container"></div>

### Build your own NIM with the Cosmos3 NIM Recipe

The **Cosmos3 NIM Recipe** makes the serving code behind Cosmos3 NIM available as open source. Inspect how each request runs, change the runtime settings, or use the recipe with a coding agent to adapt the Dockerfile and serving code for your own model, API, or deployment.

[Build your own NIM](./nim/README.md)

## Quantization

To export a reusable checkpoint with NVIDIA ModelOpt, choose [FP8 for Edge, Nano or Super](./.agents/skills/cosmos3-quantization/SKILL.md), [NVFP4 for Nano or Super video](./.agents/skills/cosmos3-quantization/references/nvfp4.md) or [FP8 for Transfer-Auto](./.agents/skills/cosmos3-quantization/references/quantize-transfer-auto.md).

## Policy server

To stream actions from a Cosmos3-Nano or Edge [DROID policy](./docs/action_policy_droid_server.md), [start the server](./docs/action_policy_droid_server.md#policy-server) and [connect a RoboLab client](./docs/action_policy_droid_server.md#simulation-client).

## Agent skills

[`AGENTS.md`](./AGENTS.md) maps the repository. Framework skills live in [`.agents/skills/`](./.agents/skills) and [`.claude/skills/`](./.claude/skills). For model-specific inference workflows, see the [Cosmos skills directory](https://github.com/NVIDIA/cosmos/tree/main/skills).

<details>
<summary>Find a skill by task</summary>

| Task                                         | Framework skill                                                                                                                     |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Install dependencies or download checkpoints | [`cosmos3-setup`](./.agents/skills/cosmos3-setup/SKILL.md)                                                                          |
| Find a feature or setting                    | [`cosmos3-codebase-nav`](./.agents/skills/cosmos3-codebase-nav/SKILL.md)                                                            |
| Prepare data, train and export weights       | [`cosmos3-post-training`](./.agents/skills/cosmos3-post-training/SKILL.md)                                                          |
| Tune Reasoner hyperparameters or prompts     | [`cosmos-automl`](./.agents/skills/cosmos-automl/SKILL.md)                                                                          |
| Run inference or serve with NIM              | [`cosmos3-inference`](./.agents/skills/cosmos3-inference/SKILL.md) · [`cosmos3-serving`](./.agents/skills/cosmos3-serving/SKILL.md) |
| Debug CUDA, Docker or checkpoint errors      | [`cosmos3-env-troubleshoot`](./.agents/skills/cosmos3-env-troubleshoot/SKILL.md)                                                    |

</details>

<div id="cosmos-3"></div>

## Reference

- **Environment** · [Setup guide](./docs/setup.md) · [CUDA variants](./docs/setup.md#cuda-variants) · [Recommended base image](./docs/setup.md#recommended-base-image) · [Environment variables](./docs/environment_variables.md) · [FAQ](./docs/faq.md)
- **Development** · [Documentation](https://nvidia.github.io/cosmos-framework/) · [Code structure](./docs/code_structure.md) · [`cosmos_framework/`](./cosmos_framework) · [SFT configuration](./docs/sft_config.md) · [Evaluation](./docs/evaluation.md) · [Posttrain metrics](./docs/posttrain/reference/metrics.md)
- **Cosmos3 NIM** · [Cookbook](./.agents/skills/cookbooks/cosmos3/nim/README.md) · [GPU and model support](./.agents/skills/cookbooks/cosmos3/nim/support-matrix.md) · [Bring your own checkpoint](./.agents/skills/cookbooks/cosmos3/nim/bring-your-own-checkpoint.md)
- **Cosmos3 NIM Recipe** · [Source](./nim/) · [GPU compatibility](./nim/README.md#gpu-compatibility) · [Smoke test](./nim/README.md#run-a-smoke-test) · [Start the server](./nim/README.md#2-start-the-server) · [Generator optimizations](./nim/docs/generator-optimizations.md) · [Reasoner optimizations](./nim/docs/reasoner-optimizations.md)
- **Models** · [NVIDIA Cosmos](https://github.com/nvidia/cosmos) · [Cosmos3 checkpoints](https://huggingface.co/collections/nvidia/cosmos3) · [Architecture](https://research.nvidia.com/labs/cosmos-lab/cosmos3/) · [Technical report](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf)
