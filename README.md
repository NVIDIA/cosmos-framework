<p align="center">
    <img src="https://github.com/user-attachments/assets/28f2d612-bbd6-44a3-8795-833d05e9f05f" width="274" alt="NVIDIA Cosmos"/>
</p>

<p align="center">
    <a href="https://github.com/NVIDIA/Cosmos">NVIDIA Cosmos</a> |
    🤗 <a href="https://huggingface.co/collections/nvidia/cosmos3">Cosmos 3 </a>
</p>

<p align="center">
    Part of the <a href="https://github.com/NVIDIA/Cosmos">NVIDIA Cosmos</a> Platform - the physical AI training framework.
</p>

# Cosmos Framework

**Cosmos Framework** is a PyTorch toolkit for training and serving physical AI models, including the Cosmos model family. Build models that reason about video, generate new scenes or predict robot actions from observations.

Start with a [recipe](#training-pipelines-and-recipes) for Cosmos3, Qwen, GR00T-N1.7 or π0.5. [Use your own data, rewards or simulator](#customize-a-recipe) while reusing the framework’s distributed training, checkpointing and evaluation tools.

To explore Cosmos models, visit the [Cosmos repository](https://github.com/nvidia/cosmos) or see the [Cosmos 3 overview](https://research.nvidia.com/labs/cosmos-lab/cosmos3/) and [technical report](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf). Run Cosmos3 in Python with [`cosmos_framework`](./cosmos_framework) or serve it through an HTTP API with [NVIDIA NIM](#inference-optimization-with-nvidia-nim).

## Table of contents

- **Get started** · [Setup](#setup) · [Documentation](https://nvidia.github.io/cosmos-framework/) · [Generate your first video with Cosmos](./docs/get_started/quickstart.md)
- **Train** · [Training pipelines and recipes](#training-pipelines-and-recipes) · [Support Matrix](#support-matrix) · [Supervised fine-tuning](#supervised-fine-tuning) · [Post-training and RL](#post-training-and-rl) · [Simulation](#simulation)
- **Customize** · [Shared components and infrastructure](#shared-components-and-infrastructure) · [Run and debug training](#run-and-debug-training)
- **Run and serve** · [Inference](#inference) · [NVIDIA NIM](#inference-optimization-with-nvidia-nim) ([prebuilt](#prebuilt-container) or [custom](#custom-container)) · [Quantization](#quantization) · [Policy server](#policy-server)
- **Develop** · [Agent skills](#agent-skills) · [Reference](#reference) · [FAQ](./docs/faq.md)

## Training pipelines and recipes

[Choose a recipe](./docs/post_training/choose_path.md) based on the examples, rewards or simulator you already have.

- **Reasoning** · Use [SFT](./docs/posttrain/guides/sft.md) for labeled conversations. For answers you can verify, try [GRPO on Qwen2.5-3B and GSM8K](./docs/posttrain/guides/grpo.md#2-quick-start).
- **Generation** · Use [Flow-DPO](./docs/posttrain/guides/dpo.md) for ranked image pairs or [DiffusionNFT](./docs/posttrain/guides/nft.md) to score images as Cosmos3-Nano generates them.
- **Action** · Train Cosmos3-Nano on [DROID](./docs/action_policy_droid_posttrain.md) or run Joint PPO with [GR00T-N1.7](./docs/posttrain/guides/joint-ppo-gr00t-public.md) or [π0.5](./docs/posttrain/guides/joint-ppo-pi05-public.md) in LIBERO-Spatial.

### Support Matrix

<table width="100%" id="supported-models-by-training-pipeline">
  <thead>
    <tr>
      <th scope="col" width="25%" align="left">Training pipeline</th>
      <th scope="col" width="25%" align="center">Reasoning</th>
      <th scope="col" width="25%" align="center">Generation</th>
      <th scope="col" width="25%" align="center">Action</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="300" align="left">
        <a href="./docs/post_training/model_algorithm_support.md#supervised-training" title="Supervised fine-tuning">SFT</a><br>
        LoRA on select models
      </td>
      <td width="300" align="center">
        <a href="./examples/README.md#recipe--launch-shell" title="Cosmos3 Reasoner alignment recipes for Nano, Edge and Super">Cosmos</a><br>
        <a href="./docs/posttrain/guides/sft.md" title="Supervised fine-tuning for Qwen text and vision-language models">Qwen (dense &amp; MoE)</a><br>
        <a href="./docs/post_training/model_algorithm_support.md#scope-and-adaptation-notes" title="Adapting the SFT trainer to other Hugging Face models">Compatible HF models</a>
      </td>
      <td width="300" align="center"><a href="./docs/training.md#step-3--run-training" title="Cosmos3 generator training and LoRA recipes">Cosmos</a></td>
      <td width="300" align="center">
        <a href="./docs/post_training/choose_path.md#sft" title="Cosmos3-Nano policy recipes for DROID and LIBERO">Cosmos</a><br>
        <a href="./docs/post_training/model_algorithm_support.md#gr00t-choosing-a-repository-and-handing-off-a-checkpoint" title="Action head only. Supply an offline dataset and training loop.">GR00T-N1.7</a>
      </td>
    </tr>
    <tr>
      <td align="left"><a href="./docs/posttrain/guides/dpo.md" title="Offline preference optimization">Flow-DPO</a></td>
      <td align="center">—</td>
      <td align="center"><a href="./docs/posttrain/howto/run-posttrain.md#4-dpo" title="Cosmos3-Nano image recipe with synthetic preference pairs">Cosmos3-Nano</a></td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td align="left"><a href="./docs/posttrain/guides/grpo.md" title="Group-relative online policy optimization">GRPO</a><br>Config variants<br><a href="./cosmos_framework/posttrain/configs/dr_grpo_qwen3b_gsm8k.py" title="Dr-GRPO configuration example">Dr-GRPO</a>, <a href="./cosmos_framework/posttrain/configs/gspo_qwen3b_gsm8k.py" title="GSPO configuration example">GSPO</a></td>
      <td align="center">
        <a href="./docs/post_training/choose_path.md#rl" title="Export the Cosmos3-Nano or Super Reasoner as Qwen3-VL for token-based RL or OPD">Cosmos</a><br>
        <a href="./docs/posttrain/guides/grpo.md#2-quick-start" title="Qwen2.5-3B on GSM8K and how to configure Dr-GRPO and GSPO">Qwen (dense &amp; MoE)</a><br>
        <a href="./docs/post_training/model_algorithm_support.md#scope-and-adaptation-notes" title="GRPO-like closed-loop training only. Requires AlpaGym, a policy bundle and AlpaSim.">Alpamayo</a><br>
        <a href="./docs/post_training/model_algorithm_support.md#adding-or-qualifying-another-combination" title="Adapt a compatible Hugging Face model for online training">Compatible HF models</a>
      </td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td align="left"><a href="./docs/posttrain/guides/ppo.md" title="Token-level actor-critic training">Token PPO</a></td>
      <td align="center">
        <a href="./docs/post_training/choose_path.md#rl" title="Export the Cosmos3-Nano or Super Reasoner as Qwen3-VL for token-based RL or OPD">Cosmos</a><br>
        <a href="./docs/posttrain/howto/run-posttrain.md#5-ppo" title="Qwen3-0.6B policy and critic recipe">Qwen (dense &amp; MoE)</a><br>
        <a href="./docs/post_training/model_algorithm_support.md#adding-or-qualifying-another-combination" title="Adapt a compatible Hugging Face model for online training">Compatible HF models</a>
      </td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td align="left"><a href="./docs/posttrain/howto/run-posttrain.md#8-embodied-ppo" title="Train a robot policy and value head together">Joint PPO</a></td>
      <td align="center">—</td>
      <td align="center">—</td>
      <td align="center">
        <a href="./docs/posttrain/guides/joint-ppo-gr00t-public.md" title="GR00T-N1.7 Joint PPO on LIBERO-Spatial">GR00T-N1.7</a><br>
        <a href="./docs/posttrain/guides/joint-ppo-pi05-public.md" title="π0.5 Joint PPO on LIBERO-Spatial">π0.5</a>
      </td>
    </tr>
    <tr>
      <td align="left">
        <a href="./docs/posttrain/guides/opd.md" title="On-policy distillation from a teacher">OPD</a><br>
        On-policy distillation
      </td>
      <td align="center">
        <a href="./docs/post_training/choose_path.md#rl" title="Export the Cosmos3-Nano or Super Reasoner as Qwen3-VL for token-based RL or OPD">Cosmos</a><br>
        <a href="./docs/posttrain/howto/run-posttrain.md#6-opd" title="Qwen2.5 on Countdown">Qwen (dense &amp; MoE)</a><br>
        <a href="./docs/post_training/model_algorithm_support.md#scope-and-adaptation-notes" title="Hugging Face model and tokenizer requirements for on-policy distillation">Compatible HF models</a>
      </td>
      <td align="center">—</td>
      <td align="center">—</td>
    </tr>
    <tr>
      <td align="left"><a href="./docs/posttrain/guides/nft.md" title="Online reinforcement learning for diffusion generators">DiffusionNFT</a></td>
      <td align="center">—</td>
      <td align="center"><a href="./docs/posttrain/howto/run-posttrain.md#7-nft" title="Cosmos3-Nano image recipe with a toy reward">Cosmos3-Nano</a></td>
      <td align="center">—</td>
    </tr>
  </tbody>
</table>

[Check model requirements](./docs/post_training/model_algorithm_support.md) for each combination. **R** in the detailed matrix marks a reference recipe, example configuration or documented launch. For GR00T-N1.7 SFT, you supply the offline data and training loop.

### Supervised fine-tuning

Follow the [Cosmos3 training guide](./docs/training.md) for generators, reasoners and robot policies. For Qwen and compatible Hugging Face models, follow the [conversation SFT guide](./docs/posttrain/guides/sft.md).

### Post-training and RL

Use [`cosmos_framework.posttrain`](./docs/posttrain/index.md) for offline training and online RL on a single host or a Ray cluster. Follow the [container guide](./docs/posttrain/howto/run-posttrain.md) to install the pinned runtime. [See which recipes ran on GPUs](./docs/posttrain/index.md#qualified-commands) and [compare run times on the reference hardware](./docs/posttrain/howto/run-posttrain-qa.md).

<details>
<summary><strong>Try GRPO on Qwen2.5-3B</strong> · Check the configuration without GPUs, then run five steps on four GPUs</summary>

Follow the [container setup](./docs/posttrain/howto/run-posttrain.md#1-start-the-container) through step 2. Run these commands from the repository root in the container.

**1. Check the recipe without GPUs.** A successful [manifest check](./docs/posttrain/howto/preflight.md) prints `bind_check: ok`. It checks worker roles and data fields. It cannot tell you whether the model fits in GPU memory.

```bash
"$POSTTRAIN_PY" -m cosmos_framework.posttrain.entrypoints.grpo \
  --config cosmos_framework/posttrain/configs/grpo_qwen3b_gsm8k_public_4gpu.py \
  --validate-manifest
```

**2. Run five steps on four GPUs.** This [reference setup](./docs/posttrain/howto/run-posttrain.md#reference-host-used-for-qualification) uses one GB200 node. The policy and vLLM share the same GPUs.

```bash
"$POSTTRAIN_PY" -m cosmos_framework.posttrain.entrypoints.grpo \
  --config cosmos_framework/posttrain/configs/grpo_qwen3b_gsm8k_public_4gpu.py -- \
  job.name=grpo_public_4gpu rl.max_steps=5
```

Look for five steps with finite loss values. This checks that training runs. Check [`train/grpo_informative_group_count`](./docs/posttrain/guides/grpo.md#6-is-it-training-correctly) to see how many prompts produced answers with different scores. This recipe [disables checkpoint saves by default](./docs/posttrain/howto/run-posttrain-qa.md#how-long-does-each-recipe-run-and-when-can-i-stop-it).

</details>

<div id="transfer-auto-and-sim-auto"></div>

### Simulation

To train step-distilled autoregressive simulation models, use the

- [Sim-Auto](./.agents/skills/cosmos3-post-train-simulation-auto/SKILL.md#distill-sim-auto) skill for multi-camera + LiDAR driving simulation
- [Sim-Bimanual](./.agents/skills/cosmos3-post-train-simulation-bimanual/SKILL.md) for two-arm robot manipulation
- [Sim-Transfer](./.agents/skills/cosmos3-post-train-simulation-transfer/SKILL.md) to generate video from spatial controls such as depth maps.

## Shared components and infrastructure

### Customize a recipe

For an unlisted model, start with the closest example. You can often reuse the trainer and objective by adapting the [model inputs, DataPacker or launch configuration](./docs/post_training/model_algorithm_support.md#adding-or-qualifying-another-combination).

| What you want to change | Where to start                                                                                                                                                                                                                                                                        |
| :---------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Model or checkpoint     | [Compare starting weights for Reasoner SFT](./docs/training.md#step-1---prepare-data-and-config) or [adapt a compatible Hugging Face model](./docs/post_training/model_algorithm_support.md#adding-or-qualifying-another-combination) with your tokenizer, processor and data format. |
| Training data           | [Map JSONL fields](./docs/posttrain/howto/custom-reward.md#data-contract) to prompts and references for GRPO or [load preference pairs](./docs/posttrain/howto/custom-data.md#select-a-custom-dpo-preference-source) for Flow-DPO.                                                    |
| Reward function         | Write a [GRPO scorer](./docs/posttrain/howto/custom-reward.md#group-native-online-provider-contract) for a group of answers or connect an [image reward service](./docs/posttrain/guides/nft.md) for DiffusionNFT.                                                                    |
| Learning objective      | [Switch from GRPO to Dr-GRPO or GSPO](./docs/posttrain/guides/grpo.md#2-quick-start) in the configuration. Both use the GRPO trainer.                                                                                                                                                 |
| Simulator               | [Connect your simulator](./docs/posttrain/howto/sim-integration.md#0-the-ownership-boundary) with `EmbodimentMap`, `Simulator` and `SimSession`. Cosmos runs the rollout loop.                                                                                                        |

<details>
<summary><strong>All shared components</strong> — models, data, rollouts, learning and feedback</summary>

<table width="100%">
  <thead>
    <tr>
      <th scope="col" width="18%" align="center" valign="middle">Component</th>
      <th colspan="2" align="left">Capabilities</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row" align="center" valign="middle">Model</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./examples/README.md#recipe--launch-shell" title="Fine-tune Cosmos3 video generators with text, images or clips">Cosmos3 video</a> from text, images or clips</li>
          <li><a href="./docs/sft_config.md#model" title="Fine-tune generators in full, by layer or with LoRA">Full, layer-wise or LoRA tuning</a> · Nano <a href="./docs/transfer_multicontrol_lora_nano.md" title="Train multi-control LoRA adapters for Cosmos3-Nano">multi-control LoRA</a></li>
          <li><a href="./docs/post_training/choose_path.md#rl" title="Fine-tune Cosmos3 Reasoner for visual Q&amp;A and dialogue">Cosmos3 Reasoner</a> · <a href="./docs/post_training/model_algorithm_support.md#scope-and-adaptation-notes" title="Train Qwen text and Qwen3-VL (dense or MoE) or adapt compatible HF models">Qwen text and Qwen3-VL</a> (dense/MoE) · Compatible HF models</li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/post_training/model_algorithm_support.md#supervised-training" title="Train robot policies with Cosmos3 SFT or Joint PPO for GR00T-N1.7 and π0.5">Cosmos3, GR00T-N1.7 and π0.5</a> policies · <a href="./docs/action_fd_droid_posttrain.md" title="Model DROID forward dynamics">DROID</a> dynamics · <a href="./cosmos_framework/configs/base/experiment/action/posttrain_config/action_policy_robocasa_nano.py#L4-L16" title="Configure RoboCasa actions for mobile manipulation">RoboCasa</a> actions</li>
          <li><a href="./docs/post_training/choose_path.md#distillation" title="Train Transfer-Auto, Sim-Auto, Sim-Transfer and Sim-Bimanual in stages">Staged training</a> for Transfer-Auto, Sim-Auto, Sim-Transfer and Sim-Bimanual</li>
          <li><a href="./docs/sft_config.md#modelbackbone-vlm-only" title="Load vision-language backbones or video tokenizers">VLM backbones</a> and video tokenizers · <a href="./docs/post_training/model_algorithm_support.md#adding-or-qualifying-another-combination" title="Connect a custom model to the trainer and rollout engine">Custom models</a></li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Data</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./cosmos_framework/tools/data/sft/README.md" title="Convert captions or Cosmos Curator output to JSONL">Captions or Curator</a> to JSONL · <a href="./cosmos_framework/tools/data/sft/curator_to_sft_jsonl.py#L4-L26" title="Use edge, blur, depth or segmentation controls for video">Edge, depth, blur and segmentation</a> controls</li>
          <li><a href="./docs/dataset_jsonl.md#format" title="Load JSONL captions and ShareGPT or LLaVA dialogue">JSONL, ShareGPT, LLaVA</a> · <a href="./docs/training.md#hybrid-video-reasoning-sft" title="Load video reasoning examples in DAFT or Cosmos format">DAFT and Cosmos</a> video Q&amp;A · <a href="./docs/action_policy_libero_posttrain.md#1-data" title="Load LeRobot demonstrations with images, state and actions">LeRobot</a> demos</li>
          <li><a href="./docs/posttrain/guides/sft.md#3-data-contract" title="Load chats and tool calls from local or S3 JSONL with local media">Chats and tool calls</a> in local or S3 JSONL · <a href="./docs/posttrain/guides/dpo.md#3-data-contract" title="Read Flow-DPO pairs from JSONL or WebDataset tar shards">Flow-DPO pairs</a> in JSONL or WebDataset</li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/posttrain/guides/sft.md#4-objective-and-masking" title="Apply chat templates and select assistant turns for training">Chat templates</a> · <a href="./docs/posttrain/howto/custom-datapacker.md#qwen3-vl-video-rows" title="Pack text, images and video with model-specific DataPackers">Multimodal packing</a> · <a href="./docs/posttrain/howto/custom-datapacker.md#objective-shaping-stored-ids-are-authoritative-the-packer-still-owns-side-inputs" title="Match prompt tokens between vLLM and the training model">Prompt alignment</a> with vLLM</li>
          <li>Custom <a href="./docs/posttrain/howto/custom-data.md" title="Register custom datasets and batch collators">datasets and collators</a> · <a href="./docs/custom_dataset.md#built-ins" title="Shuffle, stream and shard datasets across workers">Streaming</a>, shuffling, sharding and <a href="./docs/custom_dataset.md#mix-multiple-datasets-by-ratio-one-pipeline" title="Mix datasets by sampling ratio, worker or pipeline">dataset mixing</a></li>
          <li><a href="./docs/custom_dataset.md#token-budget-packing-for-variable-length-sequences" title="Batch by sample count or token budget with the Cosmos loader">Batching</a> by samples or tokens · <a href="./docs/bimanual_data_preflight.md" title="Check SFT data and preview Sim-Bimanual batches">SFT data checks</a> and Sim-Bimanual previews</li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Rollout</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./cosmos_framework/posttrain/roles/rollout/vllm.py#L4-L17" title="Generate responses and token scores with Hugging Face or vLLM">HF and vLLM</a> responses and token scores · <a href="./docs/posttrain/guides/grpo.md#5-key-configuration" title="Set temperature, top-k, top-p, token limits and seeds">Sampling</a> with top-k, top-p and token limits</li>
          <li><a href="./docs/posttrain/guides/grpo.md#dynamic-sampling-dapo" title="Resample GRPO groups with tied rewards using DAPO-style filtering">DAPO-style GRPO resampling</a> for tied rewards · <a href="./docs/posttrain/reference/config.md#rl-knobs-reference-rl-grpo" title="Set GRPO sampling quotas and cap extra rollouts">Rollout limits</a> and quotas</li>
          <li><a href="./docs/posttrain/guides/nft.md#5-key-configuration" title="Sample with UniPC in DiffusionNFT (public recipe for images)">UniPC</a> for DiffusionNFT image sampling</li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/posttrain/howto/run-posttrain.md#8-embodied-ppo" title="Collect robot trajectories in LIBERO with GR00T-N1.7 or π0.5">LIBERO</a> with GR00T-N1.7 or π0.5 · <a href="./docs/posttrain/howto/sim-integration.md#1-what-to-implement" title="Connect custom simulators through observation and action mappings">Custom simulators</a></li>
          <li>Closed-loop <a href="./cosmos_framework/posttrain/entrypoints/alpagym_clrl.py#L3-L18" title="Run closed-loop Alpamayo training with external AlpaGym and AlpaSim">Alpamayo</a> training with external AlpaGym and AlpaSim</li>
          <li><a href="./cosmos_framework/posttrain/control/buffer.py#L3-L15" title="Store trajectories, rewards and advantages for policy updates">Trajectory, reward and advantage buffers</a></li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Learning</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/post_training/choose_path.md#sft" title="Supervised fine-tuning (SFT) on labeled videos, answers or actions">SFT</a> on labeled data · <a href="./docs/posttrain/guides/dpo.md" title="Flow-DPO for learning from preferred and rejected samples">Flow-DPO</a> on preference pairs · <a href="./docs/posttrain/reference/config.md#rl-knobs-reference-rl-dpo" title="Compare policies to reference models in Flow-DPO, GRPO and PPO">Reference policies</a></li>
          <li><a href="./docs/posttrain/guides/grpo.md#2-quick-start" title="GRPO, Dr-GRPO and GSPO for learning from group rewards">GRPO, Dr-GRPO, GSPO</a> · <a href="./docs/posttrain/guides/grpo.md#5-key-configuration" title="Reduce sampling bias with score centering in clipped GRPO">Score centering</a> in clipped GRPO</li>
          <li><a href="./docs/posttrain/guides/ppo.md#flow" title="Token PPO with a separate critic and optional critic warmup">Token PPO</a> with a critic · <a href="./docs/posttrain/howto/run-posttrain.md#8-embodied-ppo" title="Joint PPO for policy and value heads on one backbone">Joint PPO</a> with a shared backbone</li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/posttrain/guides/opd.md#teacher-modes" title="On-policy distillation (OPD) with shared or different tokenizers">OPD</a> across tokenizers · <a href="./docs/post_training/choose_path.md#distillation" title="Distill generators and simulators for fewer denoising steps">Few-step distillation</a> · <a href="./docs/posttrain/guides/nft.md#5-key-configuration" title="DiffusionNFT for learning from rewards on generated samples">DiffusionNFT</a> · <a href="./docs/posttrain/howto/custom-objective.md#the-objective-contract" title="Define custom losses and combine them across workers">Custom losses</a></li>
          <li><a href="./cosmos_framework/trainer/optimization/optimizer_factory.py#L124-L147" title="Train with Adam, AdamW, FusedAdam, Muon or Dion2">Adam, AdamW, FusedAdam, Muon, Dion2</a> · <a href="./docs/sft_config.md#scheduler" title="Schedule learning rates and clip gradients">LR schedules</a> and gradient clipping</li>
          <li><a href="./docs/automl-algorithms.md#capabilities" title="Tune Reasoner SFT with AutoML search algorithms (preview)">Reasoner SFT AutoML</a> (preview) for <a href="./docs/automl.md#prepare-and-review" title="Search learning rate, weight decay and batch settings (preview)">learning rate</a>, weight decay and batch size</li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Feedback</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/posttrain/guides/ppo.md#reward" title="Verify answers with exact match, arithmetic, GSM8K or Countdown">Exact match, math, GSM8K, Countdown</a> · <a href="./docs/posttrain/howto/custom-reward.md#group-native-online-provider-contract" title="Write custom scorers for individual responses or groups">Custom scorers</a> for responses or groups</li>
          <li><a href="./docs/posttrain/guides/nft.md#2-quick-start" title="Score images and videos with your own reward model">Image and video rewards</a> · <a href="./docs/posttrain/reference/config.md#bounded-video-reward-settings" title="Connect remote scorers with timeouts and reward clipping">Remote scoring</a> with clipping and <a href="./docs/posttrain/howto/custom-reward.md#run-bound-catalog" title="Validate reward inputs and reject non-finite scores">score validation</a></li>
          <li><a href="./docs/posttrain/howto/train-time-validation.md#schedule-and-metrics" title="Schedule validation before, during and after training">Scheduled validation</a> of <a href="./docs/posttrain/guides/sft.md#6-metrics-and-validation" title="Measure held-out loss, preference accuracy or rewards">loss, preference accuracy and rewards</a></li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./cosmos_framework/posttrain/embodied/sims/libero/reward.py#L14-L46" title="Track episode returns and success rates in simulation">Returns and success rates</a> · <a href="./docs/evaluation.md" title="Measure action error (MSE) and video quality (PSNR)">Action MSE</a> and video PSNR · <a href="./docs/auto_rig_adherence_evaluation.md" title="Check camera rig adherence across generated views">Camera rig adherence</a></li>
          <li><a href="./cosmos_framework/evaluation/evaluation_manifest_cli.py#L4-L52" title="Validate evaluation inputs and record generated outputs">Evaluation logs</a> · <a href="./cosmos_framework/posttrain/configs/sft_qwen3_vl_8b_robovqa.py#L3-L32" title="Evaluate RoboVQA answers with exact match and token F1">RoboVQA</a> exact match and token F1 · <a href="./docs/automl.md#results-monitoring-and-recovery" title="Distribute Reasoner evaluation across GPUs with torchrun">Multi-GPU Reasoner evaluation</a></li>
          <li><a href="./docs/automl-prompts.md" title="Optimize prompts with GEPA while keeping weights fixed (preview)">GEPA</a> prompt tuning (preview)</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

</details>

### Run and debug training

| What you want to do    | Where to start                                                                                                                                                                                                                                                                            |
| :--------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Catch setup errors     | [Check GPU access and video decoding](./docs/setup.md#verify-the-gpu-and-media-runtime). Run [`--validate-manifest`](./docs/posttrain/howto/preflight.md) for GRPO before reserving GPUs.                                                                                                 |
| Split work across GPUs | [Share GPUs](./docs/posttrain/guides/grpo.md#4-topology-and-launch) between GRPO training and rollout, or use separate pools and sync weights with NIXL.                                                                                                                                  |
| Reduce GPU memory use  | When GRPO training and rollout share GPUs, [offload trainer state to the CPU](./docs/posttrain/howto/batching.md#colocated-offload-what-the-trainer-holds-while-the-rollout-runs) while vLLM generates responses.                                                                         |
| Diagnose flat rewards  | [Check GRPO reward variation](./docs/posttrain/guides/grpo.md#6-is-it-training-correctly). If every answer to a prompt ties, the group contributes no gradient.                                                                                                                           |
| Resume a run           | [Check the save interval](./docs/posttrain/howto/run-posttrain-qa.md#how-long-does-each-recipe-run-and-when-can-i-stop-it) before launch. [`rl.resume=auto`](./docs/posttrain/howto/run-posttrain.md#9-outputs-and-resume) loads the last complete checkpoint for the same Posttrain job. |

<details>
<summary><strong>All shared infrastructure</strong> — job setup, distributed execution, runtime optimization, checkpoints and monitoring</summary>

<table width="100%">
  <thead>
    <tr>
      <th scope="col" width="18%" align="center" valign="middle">Service</th>
      <th colspan="2" align="left">Capabilities</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th scope="row" align="center" valign="middle">Configuration &amp; orchestration</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/setup.md#installation" title="Install training dependencies for CUDA 12.8 or 13.0">CUDA 12.8 or 13.0</a> · <a href="./docs/posttrain/howto/run-posttrain.md#reference-host-used-for-qualification" title="Install pinned RL and conversation SFT environments">Pinned RL and chat SFT</a> environments · <a href="./docs/setup.md#verify-the-gpu-and-media-runtime" title="Check CUDA and video decoding before training">GPU and video checks</a></li>
          <li><a href="./docs/posttrain/reference/config.md#selecting-and-overriding" title="Configure training with TOML, Python or Hydra overrides">TOML, Python or Hydra</a> · <a href="./cosmos_framework/scripts/train.py#L251-L268" title="Preview the resolved configuration with --dryrun">Config preview</a> and <a href="./docs/posttrain/howto/preflight.md" title="Check worker connections with --validate-manifest">worker checks</a></li>
          <li><a href="./cosmos_framework/scripts/train.py#L270-L298" title="Set random seeds and enable deterministic training options">Seeds and determinism</a> · <a href="./docs/posttrain/guides/grpo.md#provenance" title="Record GRPO settings and code revisions on each launch">GRPO metadata</a></li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/posttrain/README.md#layout" title="Assign rollout, reward and training roles to workers">Workers</a> for training, rollout and rewards · <a href="./docs/posttrain/reference/compatibility.md" title="Define roles and trajectories with the Posttrain Python API (experimental)">Posttrain Python API</a> (experimental)</li>
          <li><a href="./docs/posttrain/README.md#orchestration-backend--actordevice-grouping" title="Launch supported jobs locally, with torchrun or on Ray">Local, torchrun or Ray</a> · <a href="./cosmos_framework/posttrain/utils/launch_multinode.py#L549-L556" title="Run multi-node jobs on Slurm with Ray or torchrun">Multi-node Slurm</a></li>
          <li><a href="./docs/automl.md#execution-coverage-and-controller-placement" title="Run AutoML trials locally or on Slurm (preview)">AutoML trials</a> locally or on Slurm (preview)</li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Distributed execution</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./cosmos_framework/parallelism/mesh.py#L8-L28" title="Shard and replicate training state with FSDP2 and HSDP">FSDP2 and HSDP</a> · <a href="./cosmos_framework/parallelism/vlm_context_parallel.py#L4-L30" title="Split long sequences across GPUs with context parallelism">Context parallelism</a></li>
          <li><a href="./docs/posttrain/guides/grpo.md#4-topology-and-launch" title="Use tensor parallelism for vLLM rollouts and OPD teachers">Tensor parallelism</a> for vLLM and OPD teachers · <a href="./docs/posttrain/guides/ppo.md#placement" title="Share or separate GPUs for training and rollouts">Shared or separate GPUs</a></li>
          <li><a href="./cosmos_framework/parallelism/context.py#L39-L83" title="Use GPU-local CPU cores and NCCL or Gloo communication">CPU affinity</a> · NCCL and Gloo</li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./cosmos_framework/posttrain/control/placement/gpu_pair.py#L32-L60" title="Sync policy weights over CUDA IPC or NIXL with optional NCCL relay">Weight sync</a> via CUDA IPC or NIXL · <a href="./docs/posttrain/reference/config.md#rl-knobs-reference-rl-grpo" title="Tune transfer sizes and check NIXL bandwidth">Bandwidth tests</a></li>
          <li><a href="./docs/posttrain/howto/data-plane.md#configuration" title="Transfer trajectories with optional Ray/NIXL pools for GRPO and OPD">GRPO and OPD</a> trajectory pools (Ray/NIXL)</li>
          <li><a href="./docs/posttrain/howto/batching.md" title="Split batches across ranks and accumulate gradients over microbatches">Batch sharding</a> and gradient accumulation</li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Runtime optimization</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./cosmos_framework/tools/reasoner/packing_mbs_advisor.py#L4-L18" title="Estimate batch size from vision-language sequence lengths">VLM batch sizing</a> · <a href="./docs/posttrain/reference/config.md#rl-knobs-reference-rl-grpo" title="Combine BF16 computation with FP32 optimizer state">BF16 compute</a> with FP32 optimizer state</li>
          <li><a href="./docs/sft_config.md#model" title="Choose attention kernels including SDPA and FlashAttention 2">SDPA, FlashAttention 2</a> · <a href="./docs/sft_config.md#modelcompile" title="Use torch.compile for models and supported video tokenizers">torch.compile</a></li>
          <li><a href="./docs/sft_config.md#modelactivation_checkpointing" title="Recompute activations to reduce GPU memory use">Recompute</a> or <a href="./cosmos_framework/parallelism/strategies/activation_offloading.py#L4-L13" title="Offload activations to CPU or move GRPO trainer state to CPU during colocated rollouts">offload</a> activations · CPU offload for colocated GRPO</li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/posttrain/howto/batching.md#the-config-surface" title="Defer FSDP resharding to reduce communication">Deferred FSDP resharding</a></li>
          <li><a href="./docs/posttrain/reference/config.md#rollout-engine-knobs-rollout-vllm" title="Tune vLLM concurrency, scheduling and KV cache size">vLLM</a> concurrency, scheduling and KV cache tuning</li>
          <li><a href="./docs/posttrain/howto/batching.md#%CF%80_old-must-be-frozen-across-the-window--the-ahead-pass" title="Reuse old-policy token scores across GRPO minibatches">Token score reuse</a> in GRPO · <a href="./docs/posttrain/guides/grpo.md#sparse-moe-policies-traininfer-routing-mismatch" title="Replay expert routing for Qwen3-VL-MoE in clipped GRPO">Qwen3-VL-MoE routing replay</a> in clipped GRPO</li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Checkpointing &amp; recovery</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/training.md#step-2--prepare-checkpoint" title="Start from pretrained weights or selected checkpoint parameters">Full or partial weight loading</a> · <a href="./cosmos_framework/callbacks/stage_handoff.py#L4-L22" title="Carry Adam moments across stages with a new learning rate schedule">Adam moments</a> across stages</li>
          <li><a href="./docs/posttrain/reference/checkpoint.md#two-formats-rlcheckpoint_format" title="Save on a schedule in consolidated or distributed (DCP) format">DCP or consolidated saves</a> on a <a href="./cosmos_framework/callbacks/milestone_checkpoint.py#L4-L22" title="Keep milestone checkpoints or save at timed intervals">schedule</a> · <a href="./docs/posttrain/reference/checkpoint.md#two-formats-rlcheckpoint_format" title="Write consolidated checkpoints in the background">Async writes</a> for consolidated files</li>
          <li><a href="./docs/posttrain/reference/checkpoint.md#preemption--timeout-emergency-save" title="Save at a step boundary when the scheduler signals preemption">Save on preemption</a> · <a href="./docs/posttrain/reference/checkpoint.md#resume-rlresume" title="Resume from the latest complete checkpoint or a specific step">Resume</a> by step or latest checkpoint · <a href="./docs/posttrain/guides/ppo.md#checkpoints" title="Save PPO policy, critic and data position together on local storage">Local PPO checkpoints</a></li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/posttrain/reference/checkpoint.md#preference-data-cursor-rldatacursor_resume" title="Restore the next Flow-DPO pair with matching data and worker layout">Flow-DPO resume</a> with matching data and workers · <a href="./docs/posttrain/reference/checkpoint.md#pending-model-validation" title="Resume interrupted validation from a full validation checkpoint">Validation recovery</a></li>
          <li><a href="./docs/posttrain/reference/checkpoint.md#primary-checkpoint-store-versus-archive-upload" title="Manage checkpoint retention and archive to S3 or Google Cloud Storage">Retention and S3/GCS archives</a> · <a href="./docs/posttrain/howto/checkpoint-artifacts.md#publish-verify-prune" title="Publish, verify, download and prune checkpoint artifacts">Artifact verification</a> and cleanup</li>
          <li><a href="./docs/posttrain/howto/checkpoint-artifacts.md#produce-an-artifact" title="Merge expert weights or package a Hugging Face teacher">Merge experts</a> or package teachers · <a href="./cosmos_framework/callbacks/hf_export.py#L4-L20" title="Export vision-language weights to safetensors during training">VLM safetensors</a> · <a href="./docs/training.md#export-checkpoint-to-hugging-face-safetensors" title="Convert checkpoints for Hugging Face, Diffusers or Qwen3-VL">Convert</a> to HF, Diffusers or Qwen3-VL</li>
        </ul>
      </td>
    </tr>
    <tr>
      <th scope="row" align="center" valign="middle">Monitoring &amp; profiling</th>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./docs/sft_config.md#job" title="Log training metrics to JSONL or Weights &amp; Biases">JSONL and W&amp;B</a> logs for <a href="./docs/posttrain/reference/metrics.md#shared-across-algorithms" title="Track rewards, loss and policy divergence by objective">rewards, loss and policy divergence</a></li>
          <li><a href="./docs/posttrain/howto/batching.md#metric-roll-up-token-weighted-not-averaged" title="Aggregate GRPO losses across unequal microbatches">Token-weighted GRPO loss</a> · <a href="./cosmos_framework/callbacks/dataset_exposure.py#L19-L32" title="Track sample and token counts by dataset">Samples and tokens</a> per dataset</li>
          <li><a href="./docs/posttrain/guides/sft.md#6-metrics-and-validation" title="Monitor training metrics, including gradient norms">Gradient norms</a> · <a href="./cosmos_framework/callbacks/loss_spike_rollback.py#L3-L25" title="Roll back supported LoRA runs after gradient spikes">Rollback after spikes</a> for supported LoRA runs</li>
        </ul>
      </td>
      <td width="41%" valign="top">
        <ul>
          <li><a href="./cosmos_framework/callbacks/device_monitor.py#L74-L130" title="Measure throughput, memory and model FLOP utilization">Throughput</a>, memory and MFU · <a href="./cosmos_framework/configs/base/defaults/callbacks.py#L54-L111" title="Inspect activation norms, expert routing and token packing">Activation norms</a>, expert routing and token packing</li>
          <li><a href="./docs/posttrain/howto/data-plane.md#profiling" title="Time rollouts, scoring, training and weight transfers">Stage timings</a> · <a href="./cosmos_framework/runtime/profiling/profilers.py#L96-L148" title="Trace CPU and CUDA work with PyTorch Profiler or Nsight Systems">CPU and CUDA traces</a> in PyTorch Profiler or Nsight Systems</li>
          <li><a href="./cosmos_framework/configs/base/defaults/job_monitor.py#L5-L29" title="Monitor worker heartbeats, device health and termination signals">Worker and GPU health</a>, shutdown signals</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

</details>

## Setup

Check the [system requirements](./docs/setup.md#system-requirements) and choose the environment for your recipe.

- **Cosmos3 fine-tuning and inference** · Use the [local installation guide](./docs/setup.md) or the [recommended NGC PyTorch image](./docs/setup.md#recommended-base-image). For CUDA 13.0, follow the [container quickstart](./docs/setup.md#quickstart-from-the-recommended-base-image) with `nvcr.io/nvidia/pytorch:26.06-py3`.
- **Post-training and RL** · Use the [Posttrain container setup](./docs/posttrain/howto/run-posttrain.md#1-start-the-container) for RL and the [SFT environment](./docs/posttrain/guides/sft.md#2-quick-start) for Qwen conversations. These recipes pin different dependencies.

<details>
<summary><strong>Install locally on Ubuntu</strong> · CUDA 13.0 or 12.8</summary>

[Clone the repository](./docs/setup.md#installation) and install the system dependencies.

```shell
sudo apt-get install -y --no-install-recommends curl ffmpeg git-lfs libgl1 libglib2.0-0 libx11-dev tree wget
```

From the repository root, use [`uv` 0.11.29](./docs/get_started/quickstart.md#install) and select the [CUDA version](./docs/setup.md#cuda-variants) supported by your driver.

```shell
# CUDA 13.0 (recommended)
uv sync --all-extras --group=cu130-train
# Or, for CUDA 12.8:
# uv sync --all-extras --group=cu128-train
source .venv/bin/activate
```

Run the [GPU and media checks](./docs/setup.md#verify-the-gpu-and-media-runtime) before downloading weights. Keep any CUDA compatibility libraries your driver requires in `LD_LIBRARY_PATH`.

</details>

## Inference

[Run a batch job](./docs/inference.md) from sample files, [serve requests with Ray and Gradio](./docs/faq.md#q-how-do-i-run-online-inference-with-ray), or [choose a backend](./docs/deploy/serving.md) such as Diffusers, Transformers or vLLM.

<details>
<summary><strong>Generate a video with Cosmos3-Nano</strong> · One GPU</summary>

After [setup](#setup), [sign in to Hugging Face](./docs/get_started/quickstart.md#sign-in-to-hugging-face) and run this command from the repository root.

```shell
python -m cosmos_framework.scripts.inference \
    --parallelism-preset=latency \
    -i "inputs/omni/t2v.json" \
    -o outputs/omni_nano \
    --checkpoint-path Cosmos3-Nano \
    --seed=0
```

Open `outputs/omni_nano/t2v/vision.mp4`. To try another prompt, edit [`t2v.json`](./inputs/omni/t2v.json) and use a fresh output directory. Keep `--seed` fixed to compare runs.

[Check the output files](./docs/get_started/quickstart.md#check-the-output) · [Evaluate generated videos](./docs/evaluation.md) · [Choose a parallelism preset](./docs/inference.md#parallelism-arguments)

</details>

For integrations, see the [standalone wrappers](./packages). On GPUs with limited memory, use the [Diffusers CPU–GPU offloading adapter](./packages/diffusers-cpu-offloading/README.md) for Cosmos3-Nano generation.

To [quantize weights at load time](./docs/inference.md#model-arguments), set `--dp-shard-size 1` and choose `fp8`, `mxfp8` or `nvfp4` with `--quantization-method`. MXFP8 and NVFP4 require Blackwell GPUs.

### Inference optimization with NVIDIA NIM

Cosmos3 NIM serves models through an HTTP API on NVIDIA GPUs. At launch, choose **Generator** for images, videos and actions or **Reasoner** for questions about images and videos.

#### Prebuilt container

Pull the Cosmos3 NIM image from NVIDIA NGC to serve a standard model or your own compatible checkpoint. NIM selects an inference profile based on your model and available GPUs.

[Deploy Cosmos3 NIM](https://docs.nvidia.com/nim/cosmos/latest/deployment.html) · [Check supported GPUs and profiles](./.agents/skills/cookbooks/cosmos3/nim/support-matrix.md) · [Bring your own checkpoint](./.agents/skills/cookbooks/cosmos3/nim/bring-your-own-checkpoint.md)

#### Custom container

Build a Docker image from the open-source [Cosmos3 NIM Recipe](./nim/README.md) to customize the runtime, adapt the API or change how the server handles requests.

[Check GPU compatibility](./nim/README.md#gpu-compatibility) · [Start the server](./nim/README.md#2-start-the-server) · [Run a smoke test](./nim/README.md#run-a-smoke-test) · [Explore NIM optimizations](./nim/)

## Quantization

Use NVIDIA TensorRT Model Optimizer (ModelOpt) to calibrate a trained checkpoint and export lower-precision weights for inference. This reduces weight storage without retraining the model.

- [FP8 quantization](./.agents/skills/cosmos3-quantization/SKILL.md) for Cosmos3-Edge, Nano and Super, including distilled Super image and video generators.
- [NVFP4 quantization](./.agents/skills/cosmos3-quantization/references/nvfp4.md) for Cosmos3-Nano and Super video models.
- [Transfer-Auto FP8 quantization](./.agents/skills/cosmos3-quantization/references/quantize-transfer-auto.md) for multi-camera driving simulation.

## Policy server

The [DROID policy server](./docs/action_policy_droid_server.md) streams actions to a simulated or physical robot. [Start the server](./docs/action_policy_droid_server.md#policy-server) with a Cosmos3-Nano or Cosmos3-Edge policy, then [connect RoboLab](./docs/action_policy_droid_server.md#simulation-client). Try `BananaInBowlTask` in the viewer or run several simulated environments in parallel.

## Agent skills

Claude Code, Codex CLI, Cursor and other compatible coding agents can load [`AGENTS.md`](./AGENTS.md) for the repository map and select a task-specific `SKILL.md` when the request matches its description. Use [`cosmos3-serving`](./.agents/skills/cosmos3-serving/SKILL.md) to build, configure and troubleshoot the Cosmos3 NIM Recipe container.

<details>
<summary><strong>Find a skill for your task</strong> · Setup, training, inference and troubleshooting</summary>

| Task                                                               | Framework skill                                                                                                               |
| :----------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- |
| Install dependencies, configure Docker or download checkpoints     | [`cosmos3-setup`](./.agents/skills/cosmos3-setup/SKILL.md)                                                                    |
| Find where a feature or parameter lives in `cosmos_framework/`     | [`cosmos3-codebase-nav`](./.agents/skills/cosmos3-codebase-nav/SKILL.md)                                                      |
| Prepare data, convert to DCP, launch SFT and export weights        | [`cosmos3-post-training`](./.agents/skills/cosmos3-post-training/SKILL.md)                                                    |
| Tune Reasoner hyperparameters or optimize prompts with GEPA        | [`cosmos-automl`](./.agents/skills/cosmos-automl/SKILL.md) · [Install from source](./docs/automl.md#installation-from-source) |
| Calibrate and export FP8 or NVFP4 checkpoints                      | [`cosmos3-quantization`](./.agents/skills/cosmos3-quantization/SKILL.md)                                                      |
| Run offline or online inference and adjust parallelism or sampling | [`cosmos3-inference`](./.agents/skills/cosmos3-inference/SKILL.md)                                                            |
| Debug import, CUDA, Docker or checkpoint errors                    | [`cosmos3-env-troubleshoot`](./.agents/skills/cosmos3-env-troubleshoot/SKILL.md)                                              |

</details>

Framework setup and simulation post-training skills live in [`.agents/skills/`](./.agents/skills), mirrored under [`.claude/skills/`](./.claude/skills) for Claude Code. The [Cosmos skills directory](https://github.com/NVIDIA/cosmos/tree/main/skills) covers media generation, reasoning, transfer, NIM, action and simulation inference.

## Reference

| Guide                                                                               | What it covers                                                                                                                                                                                                                           |
| :---------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Setup](./docs/setup.md) · [Environment variables](./docs/environment_variables.md) | Hardware, CUDA, `uv`, Docker, checkpoint downloads and runtime settings.                                                                                                                                                                 |
| [Code structure](./docs/code_structure.md)                                          | Find implementations in [`cosmos_framework/`](./cosmos_framework) and decide where to add code.                                                                                                                                          |
| [Cosmos3 models](https://research.nvidia.com/labs/cosmos-lab/cosmos3/)              | How the Mixture-of-Transformers architecture handles language, images, video, audio and actions.                                                                                                                                         |
| [Training](./docs/training.md) · [Examples](./examples/README.md)                   | Multi-GPU and multi-node runs, FSDP, TP, CP, PP, mixed precision, checkpoint recovery, [JSONL data](./docs/dataset_jsonl.md) and [training outputs](./docs/training.md#outputs).                                                         |
| [Post-training and RL](./docs/posttrain/index.md)                                   | SFT, preference optimization, online RL, distillation, diffusion RL, embodied policies and customization.                                                                                                                                |
| [Simulation](#transfer-auto-and-sim-auto)                                           | [Fine-tune Transfer-Auto](./.agents/skills/cosmos3-post-train-simulation-auto/SKILL.md#fine-tune-transfer-auto) on driving data, then [distill Sim-Auto](./docs/training_sim_auto.md) and [run inference](./docs/inference_sim_auto.md). |
| [Inference](./docs/inference.md) · [Evaluation](./docs/evaluation.md)               | Load a trained checkpoint, choose a mode, generate outputs and score them.                                                                                                                                                               |
| [Policy server](./docs/action_policy_droid_server.md)                               | Run the Cosmos3-Policy-DROID server and client.                                                                                                                                                                                          |
| [FAQ](./docs/faq.md)                                                                | Out-of-memory errors, NCCL hangs, slow training and common configuration issues.                                                                                                                                                         |
| [`AGENTS.md`](./AGENTS.md) · [Agent skills](#agent-skills)                          | Repository map and task instructions for coding agents.                                                                                                                                                                                  |
