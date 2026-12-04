# Train the vineyard LoRA on Cosmos3-Nano

This skill-local port is based on the [Sandeep Sam Zachariah (Bonsai Robotics) and Paula Ramos (NVIDIA) recipe](https://github.com/NVIDIA/cosmos-framework/pull/424). Their training results were obtained on the partner branch. The commands below target Framework revision `a2e0cc187de14e87418a10a668f20044ae32555d`. The ten-step run and export are the validation gate for this port.

## Prepare the environment

Use a Linux training environment built with the Framework `train` extra and the CUDA group matching the driver. The partner used `uv sync --extra train --group cu128-train` on A100 with driver r575 (`cu130-train` on newer drivers). See [Framework setup](https://github.com/NVIDIA/cosmos-framework/blob/a2e0cc187de14e87418a10a668f20044ae32555d/docs/setup.md). Start each block in the root of the Framework checkout containing this skill. The commands use its `.venv/bin/python`; for a prepared container set `COSMOS_PYTHON` to the absolute path of its training Python.

The partner used one node with eight A100-80GB GPUs, approximately 200 GB of disk, and at least 200 GB of available shared memory in the container. Plan more disk: one training checkpoint is about 58 GB (measured 2026-12-03 on three H100 GPUs, 10-step run, Framework `a2e0cc1`; the eight-GPU size was not measured) and a `--full` run saves six. The eight ranks split across RGB, segmentation and depth in a 3:3:2 ratio. Ten optimizer steps took about 25 minutes including startup and validation on that node; 150 took about 3.5 hours. The one-GPU released-checkpoint workflow in the [skill](../SKILL.md) skips training.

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

## Launch settings

The partner launcher accepts `EXTRA_TAIL_OVERRIDES`, a space-separated list such as `trainer.max_iter=10 checkpoint.save_iter=10`. You may also pass individual Hydra `key=value` arguments after the mode. Explicit arguments take precedence over the environment and mode defaults. Use a single quoted argument for a value containing spaces. Relative input paths are resolved from the Framework checkout.

| Setting                                                               | Default and effect                                                                                                                                                                                                                                                                                                                   |
| --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `trainer.validation_seed=2026`                                        | Reset Python, NumPy and PyTorch CPU/CUDA RNGs at validation entry using the seed plus the global rank, then restore them. Set `trainer.validation_seed=null` to let the ordinary training RNG stream advance during validation. The skill handles this particular partner override locally and writes the effective seed to the log. |
| `trainer.prefetch_validation=false`                                   | Start validation with a fresh iterator for every call, as in the reference. The stock prefetch option advances a cached iterator when explicitly enabled and therefore changes which samples are compared.                                                                                                                           |
| `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` | Eight ranks, one node, port 50012 by default. Multi-node launches require a distinct node rank on each host and a shared rendezvous address. Only the partner's single-node eight-rank topology has source training measurements; other topologies change per-stream rank allocation.                                                |
| `OUTPUT_ROOT`, `IMAGINAIRE_OUTPUT_ROOT`, `LOG_FILENAME`               | `OUTPUT_ROOT` holds the launch log in its `logs/` directory and, by default, the training run. `IMAGINAIRE_OUTPUT_ROOT` overrides the Framework checkpoint/config root independently. `LOG_FILENAME` overrides the log name.                                                                                                         |
| `COSMOS_TORCH_SHARING_STRATEGY`                                       | The worker sets PyTorch multiprocessing sharing to `file_system` before creating loaders, as in the partner launcher. An explicit value is passed to PyTorch.                                                                                                                                                                        |
| `COSMOS_FRAMEWORK_DIR`                                                | Unset by default: the launcher runs in the Framework checkout that contains this skill. When set, the launcher changes into that directory and uses its `.venv`, `cosmos_framework` and relative data and output paths without a message. Unset it unless you mean another checkout.                                                 |

The three data streams require at least three total ranks. Lower shared-memory capacity than the 200 GB partner reference triggers a launcher warning; inspect `df -h /dev/shm` before proceeding. The loader passes about 1.35 GB per transfer sample.

## Train and export

On the eight-GPU node, start with the ten-step integration check. The resolved TOML is [vineyard.toml](../configs/vineyard.toml). The dry run, ten-step job and full job use separate output roots. To move data or outputs, set absolute `DATASET_PATH`, `BASE_CHECKPOINT_PATH`, `WAN_VAE_PATH`, or `OUTPUT_ROOT` when running the launcher. Use a fresh output root for an independent run.

```bash
bash .agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts/train.sh --smoke
```

Verify that all three streams load, validation logs a finite loss at startup and the checkpoint saves at step 10. Export that checkpoint before starting a full run. The `PYTHONPATH` below keeps the local trainer importable for consumers of the saved training config. The exported generation model uses the standard Cosmos architecture.

```bash
set -e
run="${IMAGINAIRE_OUTPUT_ROOT:-${OUTPUT_ROOT:-$PWD/outputs/bonsai-smoke}}/cosmos3/sft/transfer_multicontrol_lora_nano"
PYTHONPATH="$PWD/.agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  "${COSMOS_PYTHON:-$PWD/.venv/bin/python}" -m cosmos_framework.scripts.export_model \
    --checkpoint-path "$run/checkpoints/iter_000000010" --config-file "$run/config.yaml" \
    --no-vit -o "$run/model"
```

Check that the exported `config.json`, model safetensors index and shards exist. Run the [held-out generation and scoring workflow](../SKILL.md) using that export as the tuned checkpoint. A passing export generates a decodable video and finite metrics. Ten steps establish the pipeline; the partner's quality reference is iteration 150.

For the full job, repeat the launch with `--full` and export from `outputs/bonsai-full/cosmos3/sft/transfer_multicontrol_lora_nano/checkpoints/iter_000000150` using its own `config.yaml`. The 200-step cosine schedule is preserved when the recipe stops at 150. The original partner run measured its lowest validation loss at iteration 150 in a 200-step comparison. The default 150-step job does not itself measure iteration 200.

### Reproduce the checkpoint selection

To reproduce the full comparison that selected step 150, keep the 200-step cosine schedule and increase only the run length in a fresh output root. This is a separate training run on the eight-GPU allocation. Composition can be checked first by substituting `--dryrun` for `--full`.

```bash
OUTPUT_ROOT="$PWD/outputs/bonsai-selection-200" \
  bash .agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts/train.sh --full trainer.max_iter=200
```

Read `avg_final_loss` at steps 0, 50, 100, 150 and 200 in the launch log. The partner measured 0.1322, 0.1289, 0.1321, 0.1206 and 0.1243 respectively. Select the minimum from **your** run, and pass its nine-digit checkpoint directory and corresponding `config.yaml` to the exporter shown above. Exporting the partner's selected iteration uses `iter_000000150`. Their export contained 504 LoRA tensors. Count the tensor keys containing `lora_` in the safetensors index and record the count alongside the held-out scores. These measured counts and losses are reference values for investigating differences, rather than validated tolerances across hardware.
