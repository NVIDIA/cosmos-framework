# Qwen3-VL-30B-A3B vision SFT with expert parallelism

This four-GPU smoke test compares [MoT expert parallelism](../../cosmos_framework/docs/expert-parallelism.md#training)
(EP) settings and checks a same-topology restart. On a fresh run the trainer loads the Qwen3-VL-30B-A3B-Instruct
language weights and copies matching layers to the generation tower. The understanding experts stay frozen while the
generation experts train with fused PyTorch AdamW. EMA and model compilation
are off. The recipe does not cover Reasoner-only training, RL or serving.

## Prepare the environment

Use PyTorch 2.12 or newer for per-parameter FSDP meshes. The default
`cu130-train` and `cu128-train` commands in [Setup](../setup.md#installation)
install Torch 2.10. They cannot run this EP recipe. On Linux ARM64,
`cu130-torch213-train` currently selects a Transformer Engine (TE) extension
built for Torch 2.10. It can fail to import with Torch 2.13. The cuSPARSELt
wheel can also fail platform validation.

For reference, the four-GB200 smoke run used a prepared ARM64 environment
with Python 3.12.3, Torch `2.13.0a0+8145d630e8.nv26.06`, CUDA 13.3, NCCL
2.30.5, TE `2.16.0+4220403e`, Transformers 4.57.6 and TorchCodec
`0.14.0+9f9ed92`. The [NGC 26.06 base](../setup.md#recommended-base-image)
is a starting point. Preserve its matching Torch and CUDA extensions when
adding Framework dependencies. Install compatible attention kernels, FFmpeg
shared libraries, and `ffprobe` and `ffmpeg` on `PATH`. Verify your environment
before training. Run the commands in one Bash session from the repository root.

```bash
uv pip check --python "$(python -c 'import sys; print(sys.executable)')"
python -c 'from torchcodec.decoders import VideoDecoder'
python -c 'import transformer_engine.pytorch'
```

## Stage the inputs

Use the Hugging Face CLI (`hf`) and a fresh absolute path on persistent storage
visible to all ranks. Budget about 1 TB plus headroom for two full
checkpoints with FP32 weights and AdamW states. Check the actual filesystem
usage before launching the second segment.

```bash
root=/path/to/qwen30b-trial-01
export QWEN30B_PATH="$root/qwen"
export WAN_VAE_PATH="$root/wan/Wan2.2_VAE.pth"
export DATASET_PATH="$root/bridge/sft_dataset_bridge"
mkdir -p "$root/runs"

hf download Qwen/Qwen3-VL-30B-A3B-Instruct \
  --revision 9c4b90e1e4ba969fd3b5378b57d966d725f1b86c --local-dir "$QWEN30B_PATH"
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e --local-dir "$root/wan"
hf download nvidia/BridgeData2-Subset-Synthetic-Captions --repo-type dataset \
  --revision 40d018ac1c1a2a4b9734f17fdb21f3d933c49a01 --local-dir "$root/bridge"
test -s "$QWEN30B_PATH/model.safetensors.index.json"
test -s "$WAN_VAE_PATH"
sha256sum "$DATASET_PATH/train/video_dataset_file.jsonl" "$WAN_VAE_PATH"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled AWS_EC2_METADATA_DISABLED=true
```

Before launching, set the training output root described in
[Environment variables](../setup.md#environment-variables) to `$root/runs`.
The default under `/tmp` is usually too small and may be cleared between jobs.
Verify that the trainer sees the intended path in the same shell.

```bash
python - "$root/runs" <<'PY'
import sys
from pathlib import Path
from cosmos_framework.configs.core.config import JobConfig

job = JobConfig(project="cosmos3", group="sft", name="vision_sft_qwen30b_ep2")
expected = Path(sys.argv[1]) / job.path
if Path(job.path_local) != expected:
    raise SystemExit(f"Set the training output root to {sys.argv[1]} before continuing.")
PY
```

Use the same Qwen snapshot for the tokenizer, weight index and all 13 shards.
The [video manifest](../dataset_jsonl.md#format) is
`$DATASET_PATH/train/video_dataset_file.jsonl`. Its `vision_path` entries are
relative to the manifest, and `t2w_windows` supplies the captions. Include valid windows of at least 61 frames with a positive temporal interval. Record
the three revisions and manifest digest with the run.

## Check the configuration

```bash
experiment=vision_sft_qwen30b_ep
args=(--config=cosmos_framework/configs/base/config.py
      --experiment-module="cosmos_framework.configs.base.experiment.sft.$experiment")
python -m cosmos_framework.scripts.training.train "${args[@]}" --dryrun -- experiment="$experiment"
python -m pytest -q -m 'L0 and CPU' "cosmos_framework/configs/base/experiment/sft/${experiment}_test.py"
```

Check the resolved model, both local Qwen paths and the EP degree. The loader
sets `max_samples_per_batch=1`, `num_workers=1` and `prefetch_factor=2` per rank.
Four ranks × one sample × two gradient accumulation steps (`grad_accum_iter=2`) give eight
samples per optimizer update for full batches. EP partitions experts across
these same ranks. It does not multiply the batch size.

## Train and resume

Use one node with four GPUs. Account for both towers, activations, optimizer
state and temporary gathers. A dry run checks configuration only. The first update
starts at zero learning rate. Check later updates for parameter changes.

```bash
launch=(torchrun --standalone --nproc-per-node=4 -m cosmos_framework.scripts.training.train)
"${launch[@]}" "${args[@]}" -- experiment="$experiment" trainer.max_iter=20
"${launch[@]}" "${args[@]}" -- experiment="$experiment" trainer.max_iter=25
```

The save interval is 20 updates. Before the second launch, check for step 20 in
`$root/runs/cosmos3/sft/vision_sft_qwen30b_ep2/checkpoints`.
Keep the same inputs, topology and output root. Confirm that the trainer restores
step 20 and continues through step 25. A final save at step 25 can prevent a
subsequent restart from replaying steps 21–25. The iterable loader does not
guarantee exact sample replay.

The default EP2 setup uses all-to-all, 64 of 128 experts per rank and two-way
expert FSDP. Dense parameters use four-way FSDP with one replica and CP1.
For an EP1 reference, append `model.config.parallelism.expert_parallel_shard_degree=1`
to both launches. Set that degree to 4 for 32 experts per rank and an expert
FSDP group size of one. Each degree gets its own job directory. Run uninterrupted
controls in a new output root and check actual sample IDs before comparing
loss, gradient norms, peak memory and steady-state throughput. The IterSpeed
callback reports a local loss. Aggregate both microsteps across all ranks for
a run-level comparison.
