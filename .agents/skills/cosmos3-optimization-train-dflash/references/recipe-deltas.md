# How the two ModelOpt recipes map to this skill

These are skill notes, not copies of the notebooks. The public sources are pinned to ModelOpt `a50f34a9678905f4a6ac3efac1f8be72d6b1bf77`:

- [Edge recipe](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/recipes/train_dflash_cosmos3_edge.ipynb)
- [Nano recipe](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/recipes/train_dflash_cosmos3_nano.ipynb)
- [Shared DFlash recipe](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/modelopt_recipes/general/speculative_decoding/dflash.yaml), [training entry point](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/main.py) and [exporter](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/modelopt/torch/export/plugins/hf_spec_export.py).

## Step 1: Select a local frozen target

Edge uses [nvidia/Cosmos3-Edge](https://huggingface.co/nvidia/Cosmos3-Edge) directly. Its root index points into subdirectories; a glob for root-level weights misses them. The notebook's Transformers source pin registers the Edge classes, unlike the shared example's `<5.13` bound. Install the Edge pin in its own environment. The notebook calls out trusted code for Edge; the wrapper never opts in implicitly. The command in the skill assumes you reviewed the pinned release.

Nano uses a Qwen3-VL-shaped **Cosmos3** Reasoner. Use the [stock BF16 Reasoner](../../../../nim/cosmos3_serving/model/profile_contract.py) for the smoke, an existing BF16 Reasoner or the [framework conversion](../../../../docs/training.md#step-2--prepare-checkpoint) of [nvidia/Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano). The converter uses Qwen3-VL-8B-Instruct as the shell and overlays the base release's text and visual weights. Check the reported missing/unexpected counts. The original Omni directory, a generator-only variant and stock Qwen weights are not substitutes. Matching dimensions alone never prove identity.

## Step 2: Select training conversations

The notebooks prepare PAI-Understanding video, VQA v2, curated text and target-completed multilingual prompts. The examples use five PAI shards of 128 prompts, 20,000 VQA training prompts and eight temperatures for multilingual synthesis. They are examples, not required proportions. [Data and tuning](data-and-tuning.md) describes the target-completion and merge paths. The smoke substitutes original synthetic text so that data generation is not a prerequisite for testing training mechanics.

## Step 3: Launch on an allocated node

Both recipes use online DFlash: the target runs frozen during training; only the draft learns. The launcher uses the ModelOpt recipe and overrides, not a reimplementation of forward, loss or optimization. It runs one torchrun process per selected GPU without scheduling jobs, changing device visibility, or installing packages. It supports single-node ordinary HF checkpoints, not FSDP sharded saves.

- **Full:** the notebook settings are 25 epochs, eight ranks, one example per rank, two accumulation steps (effective batch 16), sequence 16,384, answer-only loss, log every 10 updates, save every 1,000, retain 10, two data workers with prefetch 2, unused-parameter search off and no external reporting. The wrapper preserves batch 16 when selecting fewer ranks. Unlike the epoch-only notebook, an explicit positive `--steps` **overrides epochs**; the 4,000 default is a bounded starting budget, not a convergence target. Choose the horizon before starting. The YAML supplies BF16, linear scheduling, learning rate 0.0006 and 100 warmup steps.
- **Smoke:** one GPU, batch and accumulation one, sequence 256, eight anchors, two updates, zero warmup, log every update, save at the end, retain two and read in-process. It still uses the full frozen target and default five draft layers. No random-weight dry run.
- **Both:** block 8, explicit decay loss with factor 4, self-logit distillation and the target-specific architecture and mask in [preflight](../scripts/preflight.py). Full uses 128 anchors. Optional block 16 uses factor 7 per [ModelOpt configuration guidance](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/modelopt/torch/speculative/config.py). This is a separate experiment. The wrapper records the seed, VLM limits, overrides, recipe/data/target hashes and software identifiers. It asks Trainer to save before stopping, leaving its scheduler horizon unchanged.

## Step 4: Export a saved update

The original [HF export command](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/scripts/export_hf_checkpoint.py) loads a consolidated checkpoint with ModelOpt state. The wrapper adds provenance and shape checks, refuses reuse and keeps its manifest outside the compact export. It never exports the top-level final model in place. Use the same target in deployment. Edge requires the vLLM auxiliary-layer remap (commit `146c8c5` or a build containing that change); the Edge notebook excludes v0.27.0 and v0.27.1. The [OSS serving integration](../../../../nim/docs/reasoner-optimizations.md) and the [evaluation skill](../../cosmos3-optimization-evaluate-specdec/SKILL.md) own serving and measurement.
