# Train the vineyard LoRA on Cosmos3-Nano

This skill-local port is based on the [Sandeep Sam Zachariah (Bonsai Robotics) and Paula Ramos (NVIDIA) recipe](https://github.com/NVIDIA/cosmos-framework/pull/424). Their training results were obtained on the partner branch. The commands below target Framework revision `a2e0cc187de14e87418a10a668f20044ae32555d`. The ten-step run and export are the validation gate for this port.

## Prepare the environment

Use a Linux training environment built with the Framework `train` extra and the CUDA group matching the driver. The partner used `uv sync --extra train --group cu128-train` on A100 with driver r575. See [Framework setup](https://github.com/NVIDIA/cosmos-framework/blob/a2e0cc187de14e87418a10a668f20044ae32555d/docs/setup.md). Start each block in the root of the Framework checkout containing this skill. The commands use its `.venv/bin/python`; for a prepared container set `COSMOS_PYTHON` to the absolute path of its training Python.

The partner used one node with eight A100-80GB GPUs, approximately 200 GB of disk, and at least 200 GB of available shared memory in the container. The eight ranks split across RGB, segmentation and depth in a 3:3:2 ratio. Ten optimizer steps took about 25 minutes including startup and validation on that node; 150 took about 3.5 hours. The one-GPU released-checkpoint workflow in the [skill](../SKILL.md) skips training.

## Compose the experiment

The dry run writes the resolved config without loading data or model weights. It still imports the Framework training stack, including its CUDA-linked Python extensions. It cannot validate a missing CUDA toolkit or substitute for an eight-rank run.

```bash
bash .agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts/train.sh --dryrun
```

Inspect `outputs/bonsai-dryrun/cosmos3/sft/transfer_multicontrol_lora_nano/config.yaml`. Check rank 32, alpha 64, stream ratios 3:3:2, distinct validation manifests and 12 validation batches. The worker registers only this experiment and sets PyTorch file-system sharing before loader creation. The recipe-local trainer calculates the model's usual training loss without gradients, in eval mode, using seed 2026 plus the rank. It restores the training RNG states afterward. The stock model class and weight layout are preserved for export.

## Check the validation code on one GPU

In the prepared Framework training environment, run this check before allocating an eight-GPU node. It exercises
the actual vineyard trainer on a small Torch model with synthetic tensors. Two validation calls must produce the
same 12 losses and leave the surrounding Python, NumPy and Torch CPU/CUDA random number generators unchanged.

```bash
skill="$PWD/.agents/skills/cosmos3-post-train-bonsai-vineyard-lora"
CUDA_VISIBLE_DEVICES="${BONSAI_TEST_GPU:-0}" PYTHONPATH="$skill/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  "${COSMOS_PYTHON:-$PWD/.venv/bin/python}" "$skill/eval/check_validation.py"
```

This check and the config dry run use no vineyard footage or Cosmos weights. The eight-GPU integration check
below exercises the real data loaders, distributed training and export.

## Prepare full training inputs

Use the public [Bonsai dataset](https://huggingface.co/datasets/BonsaiRobotics/bonsai-vineyard-sample/tree/7bc0acbd8e4ccb8f6df8cd809a6bd839e09879bb), under CC BY-NC 4.0. The training job reads six JSONL manifests with relative paths under its dataset root. Keep the held-out day separate from these training and validation streams. The command uses the Hugging Face CLI installed beside the training Python. Set `COSMOS_HF_CLI` to the CLI’s absolute path if your container installs it elsewhere.

```bash
set -euo pipefail
python="${COSMOS_PYTHON:-$PWD/.venv/bin/python}"
hf="${COSMOS_HF_CLI:-$(dirname "$python")/hf}"
"$hf" download BonsaiRobotics/bonsai-vineyard-sample --repo-type dataset \
  --revision 7bc0acbd8e4ccb8f6df8cd809a6bd839e09879bb --local-dir examples/data/bonsai-vineyard-sample
"$hf" download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --local-dir examples/checkpoints/wan22_vae
"$hf" download nvidia/Cosmos3-Nano --revision e59a53c25979a090fa8706c9acc0c254a6e89b92 \
  --local-dir examples/checkpoints/Cosmos3-Nano-base-hf
"$python" -m cosmos_framework.scripts.convert_model_to_dcp \
  --checkpoint-path "$PWD/examples/checkpoints/Cosmos3-Nano-base-hf" \
  --config-file "$PWD/cosmos_framework/inference/configs/model/Cosmos3-Nano.yaml" \
  -o "$PWD/examples/checkpoints/Cosmos3-Nano"
```

## Train and export

On the eight-GPU node, start with the ten-step integration check. The resolved TOML is [vineyard.toml](../configs/vineyard.toml). The dry run, ten-step job and full job use separate output roots. To move data or outputs, set absolute `DATASET_PATH`, `BASE_CHECKPOINT_PATH`, `WAN_VAE_PATH`, or `OUTPUT_ROOT` when running the launcher. Use a fresh output root for an independent run.

```bash
bash .agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts/train.sh --smoke
```

Verify that all three streams load, validation logs a finite loss at startup and the checkpoint saves at step 10. Export that checkpoint before starting a full run. The `PYTHONPATH` below keeps the local trainer importable for consumers of the saved training config. The exported generation model uses the standard Cosmos architecture.

```bash
set -e
run="${OUTPUT_ROOT:-$PWD/outputs/bonsai-smoke}/cosmos3/sft/transfer_multicontrol_lora_nano"
PYTHONPATH="$PWD/.agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  "${COSMOS_PYTHON:-$PWD/.venv/bin/python}" -m cosmos_framework.scripts.export_model \
    --checkpoint-path "$run/checkpoints/iter_000000010" --config-file "$run/config.yaml" \
    --no-vit -o "$run/model"
```

Check that the exported `config.json`, model safetensors index and shards exist. Run the [held-out generation and scoring workflow](../SKILL.md) using that export as the tuned checkpoint. A passing export generates a decodable video and finite metrics. Ten steps establish the pipeline; the partner's quality reference is iteration 150.

For the full job, repeat the launch with `--full` and export from `outputs/bonsai-full/cosmos3/sft/transfer_multicontrol_lora_nano/checkpoints/iter_000000150` using its own `config.yaml`. The 200-step cosine schedule is preserved when the recipe stops at 150. The original partner run measured its lowest validation loss at iteration 150 in a 200-step comparison. The default 150-step job does not itself measure iteration 200.
