# FLUX.2 Klein Base 4B with the Diffusers backend

Use this opt-in path for Klein generation, image editing and supervised training. Existing native commands keep their default loader. The training examples use the embedded CF Trainer with an application-owned stream of examples.

## Install and choose a snapshot

Use an environment with a compatible CUDA build of PyTorch and the framework's training dependencies. Install the `diffusers-training` extra from a checkout or wheel that declares it. Check the wheel metadata before using a separately packaged release. The reference setup uses Python 3.12, Diffusers 0.39.0, Transformers 4.57.1, PEFT 0.19.1 and Accelerate 1.14.0. Confirm access to the model and its license before downloading.

Use the module prefix shown here in the source tree. For an installed public package, replace `cosmos_framework` with `cosmos_framework`.

```bash
export KLEIN=/path/to/FLUX.2-klein-base-4B
python -m cosmos_framework.inference --backend diffusers \
  --checkpoint-path "$KLEIN" --local-files-only --device cuda:0 --dtype bfloat16 \
  --prompt "A small red sailboat on a calm alpine lake at sunrise" \
  --height 512 --width 512 --num-inference-steps 50 --guidance-scale 4.0 \
  --seed 20261222 --output sailboat.png
```

Place `--backend diffusers` first. Supply a fresh PNG path. Append `--image first.png --image second.png` for ordered editing. Use multiples of 16 for height and width. For the [pinned Klein Base 4B snapshot](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d), replace the local path with `black-forest-labs/FLUX.2-klein-base-4B`, add `--revision a3b4f4849157f664bdbc776fd7453c2783562f4d` and omit `--local-files-only` on the first download. Keep the snapshot immutable. The loader validates the Base 4B profile and requires built-in components, the chat template, a 1,000-step training schedule and safetensors. Pinned Hub IDs take precedence over same-named local directories. Omit `--revision` for explicit local paths.

## Reuse a worker

```python
import os
from cosmos_framework.inference.diffusers import generate
from cosmos_framework.runtime.backends.diffusers.backend import build_diffusers

settings = dict(backend="diffusers", pretrained_model_name_or_path=os.environ["KLEIN"],
                local_files_only=True, device="cuda:0", dtype="bfloat16")
runtime = build_diffusers(**settings)
images = generate(runtime, "A small red sailboat", width=512, height=512,
                  seed=42, guidance_scale=4.0, num_inference_steps=50)
```

Reuse the runtime for serial requests. Select `task="image-to-image"` at construction to pass a PIL image or an ordered list in `generate(..., image=refs)`. The upstream pipeline resets its own scheduler. Choose either an integer seed or a generator.

## Train and resume

Run the following example in a fresh process. The input JSONL manifest contains one object per line, such as `{"image": "sailboat.png", "prompt": "A small red sailboat"}`. Resolve image paths from the working directory. Every rank must see the same immutable, ordered manifest. This example uses strided rank-local cursors and one example per update. Provide enough rows for all updates, including any skipped windows. Set `STAGE=full` or `STAGE=lora`. A distributed run requires one process per device.

```python
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from cosmos_framework.checkpoint.diffusers_export import export_diffusers
from cosmos_framework.checkpoint.diffusers_training import (
    load_training_checkpoint, save_training_checkpoint,
)
from cosmos_framework.configs.base.diffusers_training import create_klein_trainer
from cosmos_framework.runtime.backends.diffusers.backend import build_diffusers

rank = int(os.getenv("RANK", "0"))
local = int(os.getenv("LOCAL_RANK", "0"))
world = int(os.getenv("WORLD_SIZE", "1"))
torch.cuda.set_device(local)
if os.getenv("STRICT_REPLAY") == "1":
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
if world > 1:
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
stage = os.environ["STAGE"]
torch.manual_seed(20261222 + rank)
rows = [json.loads(line) for line in Path(os.environ["MANIFEST"]).read_text().splitlines()]
steps = int(os.environ.get("STEPS", "1"))
assert len(rows) >= steps * world
model_id = os.environ["MODEL_ID"]  # Use the immutable repository ID and revision.
runtime = build_diffusers(
    pretrained_model_name_or_path=os.environ["KLEIN"], local_files_only=True,
    device=f"cuda:{local}", dtype="bfloat16", mode="train", stage=stage,
)
trainer = create_klein_trainer(runtime, max_steps=steps, fsdp=world > 1)
try:
    cursor = rank
    if os.getenv("RESUME"):
        cursor = load_training_checkpoint(trainer, os.environ["RESUME"], model_id=model_id)
    while trainer.optimizer_steps < steps:
        if cursor // world >= len(rows) // world:
            raise RuntimeError("Manifest has no complete global batch left")
        row = rows[cursor]
        with Image.open(row["image"]) as image:
            receipt = trainer.run_microbatch(dict(
                image=image.convert("RGB"), height=512, width=512, prompt=row["prompt"],
            ))
        cursor += world
        if receipt.outcome == "skipped":
            continue
        assert receipt.outcome == "applied"
    save_training_checkpoint(trainer, os.environ["SAVE"], sample_cursor=cursor, model_id=model_id)
    if world == 1 and os.getenv("EXPORT"):
        export_diffusers(runtime, os.environ["EXPORT"])
finally:
    trainer.finalize()
    if dist.is_initialized():
        dist.destroy_process_group()
```

For example, save the block as `train_klein.py`. Set `MODEL_ID=black-forest-labs/FLUX.2-klein-base-4B@a3b4f4849157f664bdbc776fd7453c2783562f4d` for the pinned base. Use new save and export directories for each run.

```bash
export MODEL_ID=black-forest-labs/FLUX.2-klein-base-4B@a3b4f4849157f664bdbc776fd7453c2783562f4d
export MANIFEST=examples.jsonl
STAGE=lora STEPS=1 SAVE=step-1 EXPORT=adapter python train_klein.py
STAGE=lora STEPS=2 RESUME=step-1 SAVE=step-2 python train_klein.py
STAGE=full STEPS=1 SAVE=shards-1 torchrun --standalone --nproc-per-node=4 train_klein.py
STAGE=full STEPS=2 RESUME=shards-1 SAVE=shards-2 torchrun --standalone --nproc-per-node=4 train_klein.py
```

- Full training updates the Transformer with FP32 master parameters and AdamW at `1e-5`. LoRA uses rank 4, alpha 4, AdamW at `1e-4` and gradient clipping at 1. Qwen3 and the VAE remain frozen. Trainable LoRA factors and AdamW moments stay in FP32. Both stages use FP32 noise, sigma and velocity targets. The Transformer forward uses autocast. PyTorch selects the attention and AdamW implementations by default. Training uses the generation pipeline's Qwen layers (9, 18, 27) and preserves FP32 rotary frequencies. Regenerate any cached text features or latents that used a different recipe.
- To reproduce the upstream single-step references, import `KleinAdapter` from `runtime.backends.diffusers.klein` and pass `adapter=KleinAdapter(upstream_parity=True)` to `build_diffusers`. For full training this selects the original latent precision, math SDPA and single-tensor AdamW. For LoRA it restores the DreamBooth settings (layers 10, 20, 30, encoder cast and base-dtype factors). Use this only for controlled comparisons. A standard reload uses the generation conditioning even for an adapter trained with these settings. Reproduce the reference RNG, data-loader draws and attention backend as well.
- Alternatively provide normalized RGB `pixel_values` or normalized, patchified `latents` of shape `[B,128,H,W]`. Supply a prompt or cached `embeddings` with `txt_ids`. Noise and the scheduler index may be injected for reproducible runs. Supervise only the target prefix. The suffix can contain prepared reference tokens and position IDs. Group samples by text and reference position layout. The Transformer uses the first row of each ID tensor for every sample, so mixed layouts are rejected before the forward pass.
- FSDP2 wraps the five dual-stream blocks, 20 single-stream blocks and root before creating AdamW. The LoRA path shards trainable factors and replicates frozen weights. Use the same world size, dtype, stage, optimizer recipe, base snapshot and accumulation settings on restart. Manifest v4 verifies the training recipe, clipping policy, initial AdamW learning rate and optimizer settings before restore. Use the same recipe on every worker. Earlier experimental manifests cannot be resumed. Full checkpoints written by the previous default with both AdamW flags set to false are also incompatible with automatic selection. Resume those runs with the original code and settings.
- The Trainer owns backward and optimizer steps. With gradient accumulation, advance the cursor per consumed microbatch and checkpoint at a completed update. Restore the application data stream using the returned cursor. Custom samplers, workers and augmentation generators need their own replay policy.
- A non-finite gradient norm rejects the entire accumulation window. The receipt reports `skipped`, gradients are cleared, and neither the optimizer nor the scheduler advances. The consumed window still counts toward the iteration limit. After an exception before mutation, call `trainer.abort_window()` before reusing the trainer. Restore from a known good checkpoint after a failed mutation.
- A fixed seed alone does not guarantee bitwise replay with automatic attention. Some fused backward kernels can accumulate gradients in a different order. For exact restart checks, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `STRICT_REPLAY=1` in the shell before **both** launches of this example. Keep hardware, software and the input stream fixed. This example enables deterministic PyTorch algorithms in the caller. Unsupported operations may raise. CF leaves the process-wide policy unchanged.
- DCP writes model, optimizer, scheduler, rank RNG and cursor state. A completed save has `diffusers.json`. A training runtime hashes the snapshot once per worker. Keep a failed load isolated and rebuild the trainer before retrying.

## Export and extend

Export from a single materialized training runtime. For LoRA the primary module must identify exactly one pipeline component with a named `<component>_lora_layers` save argument. Sharded export and world-size conversion are outside this path. Never consume an export with `.export-incomplete`. Use the official pipeline for verification.

```python
import os
import torch
from diffusers import Flux2KleinPipeline

pipe = Flux2KleinPipeline.from_pretrained(
    os.environ["KLEIN"] if os.environ["STAGE"] == "lora" else os.environ["EXPORT"],
    torch_dtype=torch.bfloat16, local_files_only=True, use_safetensors=True,
)
if os.environ["STAGE"] == "lora":
    pipe.load_lora_weights(os.environ["EXPORT"], weight_name="pytorch_lora_weights.safetensors",
                           local_files_only=True)
```

The task runtime exposes `prepare_inputs`, `predict` and `forward_train`. The training result carries the upstream output and graph-connected scalar loss. The backend owns snapshot resolution, loading and placement. An adapter validates its snapshot, calls `spec.load(cls)` once in `build_model`, binds the processor, translates inputs and postprocesses predictions. Training adapters implement `configure_training`, `forward_train` and `compute_loss`. Implement `primary_module(model)` to return the upstream component to put in eval mode or register for training (for example, `model.unet`). CF registers this module once. The recipe supplies ordered sharding units, the frozen-parameter policy and a gradient clipping limit. The shared executor runs updates and the distributed helper applies FSDP2.

For a class-conditioned DiT snapshot, pass `adapter=DiTAdapter()` from `runtime.backends.diffusers.dit` and `task="class-to-image"` to `build_diffusers`. Use `runtime.predict(runtime.prepare_inputs({"class_labels": [999, 1]}), seed=42, num_inference_steps=20)`. This Python-only example supports inference with DDIM or DPM-Solver and the 1,000-class ImageNet label set. The offline tests use miniature official components. They establish API and pixel parity on the fixture.
