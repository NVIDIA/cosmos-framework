---
name: cosmos3-quantization
description: >
  Quantize Cosmos3 generator checkpoints to static FP8 or packed NVFP4 with the
  cosmos_framework.quantization recipe (ModelOpt): FP8 export for Edge, Nano and Super
  video models, Nano Transfer-Auto (multiview), and Super Text-to-Image and Image-to-Video
  base and 4-step students; local NVFP4 export (with configurable FP8 generator tail and
  FP8/BF16 reasoner) for Nano and Super video models; general PTQ design principles for
  diffusion, two-tower, and MoE models. Use when the user asks to "quantize
  Cosmos3 to FP8 or NVFP4", "quantize Transfer-Auto", "run quantize_fp8_checkpoint / quantize_nvfp4_checkpoint",
  "configure fp8_last_k_layers or mixed_precision_steps", "DEMO=1 vs DEMO=0 calibration",
  "inspect an exported checkpoint", or "design / validate a diffusion quantization recipe".
  Do not use for inference with published FP8 checkpoints (use the cosmos3-inference-*
  skills in NVIDIA/cosmos) nor for framework load-time --quantization-method flags
  (see docs/inference.md).
---

# Cosmos3 FP8 & NVFP4 Quantization

Convert BF16 Cosmos3 generator checkpoints into drop-in Diffusers-layout **FP8** or packed
**NVFP4** checkpoints with NVIDIA TensorRT Model Optimizer (`cosmos_framework.quantization`),
and apply general post-training quantization (PTQ) principles when designing or tuning
recipes for diffusion and multimodal models.

Concrete example: BF16 `nvidia/Cosmos3-Edge` + `DEMO=1` calibration (`t2v`, 1 prompt,
480×720×29) → drop-in `$OUTPUT_ROOT/edge-fp8-<id>/edge-fp8/` containing quantized `transformer/` shards,
`hf_quant_config.json`, `quantization_metadata.json`, `modelopt_state.pth` (FP8 only), and
relative symlinks to untouched source components.

**Path convention:** `references/...` is relative to this skill directory
(`.agents/skills/cosmos3-quantization/`); `../...` targets sibling skills under
`.agents/skills/`; `cosmos_framework/...` and `docs/...` are relative to the repository root.

## Read this first

Before running any command — including `DEMO=1`:

1. **Check the GPU and CUDA version** with `nvidia-smi`. CUDA 13 uses `cu130-train`
   (default); CUDA 12.8 uses `cu128-train`. `DEMO=1` shrinks prompt count and latent shape
   only — it still loads the **full BF16 checkpoint** and runs every sampler step. The
   Variant 4 CPU check needs no GPU; skip this check for it.
2. **Check GPU memory fit before downloading 64B Super checkpoints** with the fit-check block
   after **Setup (once)**. It stops when the Hub BF16 safetensors exceed GPU memory: record
   both numbers — never download or fabricate an output.
3. **Set `OUTPUT_ROOT` to a large volume outside the checkout and artifacts directory.**
   Each export is roughly the size of the BF16 source, plus temporary staging space during
   export. Point `HF_HOME` at large storage as well.
4. **Credentials and runtime calibration data.** Only Variant 4 vendors an asset (its CPU fixture).
   Calibration prompts stream at run time from Hugging Face (`WenhaoWang/VideoUFO` via
   `datasets`), and Variant 3 I2V falls back to `nemotron_vlm_dataset_v2` when
   `I2V_COND_DIR` is unset. You need Hugging Face Hub access and `HF_TOKEN` (or
   `uvx hf@latest auth login`) for gated checkpoints.
5. **Pin `uv 0.11.29` and `nvidia-modelopt[torch]==0.44.0`.** `pyproject.toml` enforces
   `uv == 0.11.29` (`[tool.uv] required-version`) and `nvidia-modelopt==0.44.0`; the Setup
   block installs both and runs a preflight check before any download.
6. **Verify every output** using the inspect snippet and layout checks below, and record
   checkpoint path, `DEMO`/shape, wall-clock time, and peak GPU memory.

## When to use this skill

- Quantize BF16 Cosmos3 checkpoints to static-scale **FP8** (`quantize_fp8_checkpoint`) or
  packed **NVFP4** (`quantize_nvfp4_checkpoint`) with calibrated activation scales.
- Quantize `nvidia/Cosmos3-Nano-Transfer-Auto` (multiview) to FP8 with its own calibrate/export CLI, or check
  that recipe on a CPU-only host with the bundled fixture (Variant 4).
- Inspect exported checkpoint structure (`hf_quant_config.json`, `transformer/config.json`
  `runtime.diffusion_step_policy`, `quantized_layers`, symlinked components).
- Apply general model-builder PTQ principles — precision allocation across towers/layers/MoEs,
  diffusion boundary steps, calibration datasets, paired multi-metric + human evaluation, and
  fast recipe iteration ([`references/quantization-principles.md`](references/quantization-principles.md)).
- **Not for** serving published or self-made FP8 checkpoints: use
  the [generate-media](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-generate-media/SKILL.md),
  [reasoning](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-reasoning/SKILL.md),
  [action](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-action/SKILL.md) or
  [transfer](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-transfer/SKILL.md) skills in NVIDIA/cosmos.
- **Not for** framework load-time quantization flags (`--quantization-method {mxfp8,nvfp4,fp8}`):
  see `docs/inference.md`.
- **Environment / install failures:** `../cosmos3-env-troubleshoot/SKILL.md` and
  `../cosmos3-setup/SKILL.md`.

## Recipe and hardware overview

| Format | Model (`env` override)                                          | Profile & sampler                  | Defaults & GPU guidance                                                                                                   |
| ------ | --------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| FP8    | `nvidia/Cosmos3-Edge` (`C3_EDGE_DIR`)                           | `t2v`, `SAMPLER_VIDEO_BASE`        | 4B. **Verified** on 1× H100 80 GB (`DEMO=1`, PR #385).                                                                    |
| FP8    | `nvidia/Cosmos3-Nano` (`C3_NANO_DIR`)                           | `t2v`, `SAMPLER_VIDEO_BASE`        | 16B. Measured on 1× GB200 (`DEMO=1`, one run, 2026-12-04): 35 GiB peak (`nvidia-smi`). Unverified on H100.                |
| FP8    | `nvidia/Cosmos3-Super` (`C3_SUPER_DIR`)                         | `t2v`, `SAMPLER_VIDEO_BASE`        | 64B. Exceeds 80/94 GB GPU in BF16; run fit check first.                                                                   |
| FP8    | `nvidia/Cosmos3-Super-Text2Image` (`C3_T2I_DIR`)                | `t2i`, `SAMPLER_IMAGE_BASE`        | 64B base (50-step UniPC, CFG 6.0). Exceeds 80/94 GB GPU.                                                                  |
| FP8    | `nvidia/Cosmos3-Super-Text2Image-4Step` (`C3_T2I_4STEP_DIR`)    | `t2i`, `SAMPLER_DISTILLED`         | 64B 4-step student (122.4 GiB BF16 measured in generate-media).                                                           |
| FP8    | `nvidia/Cosmos3-Super-Image2Video` (`C3_I2V_DIR`)               | `i2v`, `SAMPLER_VIDEO_BASE`        | 64B base + `I2V_COND_DIR` or dataset fallback. Exceeds 80/94 GB GPU.                                                      |
| FP8    | `nvidia/Cosmos3-Super-Image2Video-4Step` (`C3_I2V_4STEP_DIR`)   | `i2v`, `SAMPLER_DISTILLED`         | 64B 4-step student + I2V conditioning. Exceeds 80/94 GB GPU.                                                              |
| FP8    | `nvidia/Cosmos3-Nano-Transfer-Auto` (`--checkpoint`/`--source`) | request JSONL, native `Inferencer` | Variant 4. Calibrate/capture need a GPU and FFmpeg; merge and export run on CPU.                                          |
| NVFP4  | `nvidia/Cosmos3-Nano` (`C3_NANO_DIR`)                           | `t2v`, `SAMPLER_VIDEO_BASE`        | `NVFP4-H6-R8`: `fp8_last_k_layers=6`, FP8 reasoner, `mixed_precision_steps=3`. Native NVFP4 inference requires Blackwell. |
| NVFP4  | `nvidia/Cosmos3-Super` (`C3_SUPER_DIR`)                         | `t2v`, `SAMPLER_VIDEO_BASE`        | `NVFP4-R8`: `fp8_last_k_layers=0`, FP8 reasoner, `mixed_precision_steps=3`. Exceeds 80/94 GB GPU in BF16.                 |

## Setup (once)

Run once per checkout as **one shell call** with `FRAMEWORK_ROOT` set to your
`cosmos-framework` checkout (default `/path/to/cosmos-framework`). Skip if the preflight
check at the end already succeeds.

```bash
set -euo pipefail
uv --version 2>/dev/null | grep -q '^uv 0\.11\.29' || {
  curl -LsSf https://astral.sh/uv/0.11.29/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh
  export PATH="$HOME/.local/bin:$PATH"
  hash -r
}
export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-/path/to/cosmos-framework}"
export COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-$FRAMEWORK_ROOT/.venv}"
# Use cu128-train on CUDA 12.8 hosts.
export COSMOS3_UV_GROUP="${COSMOS3_UV_GROUP:-cu130-train}"
export UV_PROJECT_ENVIRONMENT="$COSMOS3_QUANTIZE_VENV"
export GIT_LFS_SKIP_SMUDGE=1
cd "$FRAMEWORK_ROOT"
uv sync --all-extras --group="$COSMOS3_UV_GROUP"
uv pip install --python "$COSMOS3_QUANTIZE_VENV/bin/python" \
  "nvidia-modelopt[torch]==0.44.0" datasets
"$COSMOS3_QUANTIZE_VENV/bin/python" -c "
import torch, modelopt, modelopt.torch.quantization as mtq, cosmos_framework.quantization as cq
assert hasattr(mtq, 'NVFP4_DEFAULT_CFG'), 'ModelOpt missing NVFP4_DEFAULT_CFG'
print('Preflight OK:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'ModelOpt:', modelopt.__version__)
"
```

- **Re-syncing note:** Re-running `uv sync` later can remove packages installed via
  `uv pip install`; re-run the `uv pip install` line if `modelopt` or `datasets` disappears.
- **Headless servers:** If VAE loading fails with `libGL.so.1: cannot open shared object file`,
  install system graphics libraries: `apt-get install -y libgl1 libglib2.0-0` (full list in
  `../cookbooks/cosmos3/README.md#cosmos-framework`).

**Pre-download fit check for 64B Super checkpoints** (after Setup; replace `REPO_ID` as needed — uses PyTorch on the CUDA-visible GPU; when reporting a blocker, also record that GPU's `nvidia-smi` total memory alongside the Hub BF16 size):

```bash
set -euo pipefail
COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-${FRAMEWORK_ROOT:-/path/to/cosmos-framework}/.venv}"
test -x "$COSMOS3_QUANTIZE_VENV/bin/python" || { echo "Run Setup (once) first"; exit 1; }
REPO_ID="${REPO_ID:-nvidia/Cosmos3-Super-Text2Image}" "$COSMOS3_QUANTIZE_VENV/bin/python" - <<'PY'
import os, torch
from huggingface_hub import HfApi
repo = os.environ["REPO_ID"]
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device visible")
gpu_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
info = HfApi().model_info(repo, files_metadata=True)
bf16_gib = sum(s.size or 0 for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")) / 1024**3
print(f"GPU: {gpu_gib:.2f} GiB  |  {repo} bf16 safetensors: {bf16_gib:.2f} GiB")
if bf16_gib > gpu_gib:
    raise SystemExit(f"{repo} does not fit: stop, record both numbers, do not download")
PY
```

## Variant 1 — FP8: Edge, Nano, and Super video (`t2v`)

Reference: [`references/quantize-cosmos3.md`](references/quantize-cosmos3.md) and
[`references/quantization-readme.md`](references/quantization-readme.md).

All three video checkpoints use the same `quantize_fp8_checkpoint` call — change
`C3_EDGE_DIR` / `"nvidia/Cosmos3-Edge"` / `"edge-fp8"` to `C3_NANO_DIR` /
`"nvidia/Cosmos3-Nano"` / `"nano-fp8"` or `C3_SUPER_DIR` / `"nvidia/Cosmos3-Super"` /
`"super-fp8"`. Set `DEMO=0` for full calibration.

Edge FP8 video serves on vLLM-Omni, TensorRT-LLM, Diffusers and SGLang; the NIM ships Edge FP8
as a Reasoner profile only.

```bash
set -euo pipefail
export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-/path/to/cosmos-framework}"
export COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-$FRAMEWORK_ROOT/.venv}"
RUN_ARTIFACTS="${RUN_ARTIFACTS:-$(mktemp -d /tmp/cosmos3-quantize.XXXXXX)}"; export RUN_ARTIFACTS
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a large volume outside the checkout and artifacts dir}"
test -x "$COSMOS3_QUANTIZE_VENV/bin/python" || { echo "Run Setup (once) first"; exit 1; }
DEMO="${DEMO:-1}" "$COSMOS3_QUANTIZE_VENV/bin/python" - <<'PY' 2>&1 | tee "$RUN_ARTIFACTS/quantize_edge_fp8.log"
import os, tempfile, time
from pathlib import Path
out_root = Path(os.environ["OUTPUT_ROOT"]).expanduser().resolve()
out_root.mkdir(parents=True, exist_ok=True)
os.chdir(os.environ["FRAMEWORK_ROOT"])
import torch
from cosmos_framework.quantization import SAMPLER_VIDEO_BASE, SHAPE_VIDEO, SHAPE_VIDEO_DEMO, quantize_fp8_checkpoint
demo = os.environ.get("DEMO", "1") == "1"
run_root = Path(tempfile.mkdtemp(prefix="edge-fp8-", dir=out_root))
out_dir = run_root / "edge-fp8"
if out_dir.exists() or (run_root / ".quantized_transformer_t2v.tmp").exists():
    raise FileExistsError(f"Refusing to overwrite existing output or staging path under {run_root}")
t0 = time.monotonic()
quantize_fp8_checkpoint(
    model_name_or_path=os.environ.get("C3_EDGE_DIR", "nvidia/Cosmos3-Edge"),
    output_dir=out_dir,
    profile="t2v",
    sampler=SAMPLER_VIDEO_BASE,
    shape=SHAPE_VIDEO_DEMO if demo else SHAPE_VIDEO,
    num_samples=1 if demo else 8,
    calibration_behavior="framework",
)
print(f"Exported to: {out_dir} | Wall-clock: {time.monotonic() - t0:.1f}s | Peak CUDA alloc: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")
PY
```

## Variant 2 — FP8: Super Text-to-Image base and 4-step distilled (`t2i`)

Reference: [`references/quantize-super-text2image.md`](references/quantize-super-text2image.md).
The base model and 4-step distilled student share the same network and differ only in their
sampler — calibration replays the exact sampler each model serves:

| Model     | Default checkpoint (`env` override)                          | Sampler preset       | Scheduler / steps / guidance                            |
| --------- | ------------------------------------------------------------ | -------------------- | ------------------------------------------------------- |
| Base      | `nvidia/Cosmos3-Super-Text2Image` (`C3_T2I_DIR`)             | `SAMPLER_IMAGE_BASE` | UniPC (`flow_shift=3`, Karras), 50 steps, CFG 6.0       |
| Distilled | `nvidia/Cosmos3-Super-Text2Image-4Step` (`C3_T2I_4STEP_DIR`) | `SAMPLER_DISTILLED`  | FlowMatchEuler (4 fixed sigmas), 4 steps, CFG 1.0 (off) |

Run the pre-download fit check above first on 80/94 GB GPUs. To quantize the 4-step student,
swap the checkpoint, output subdir (`super-t2i-distilled-fp8`), and `SAMPLER_DISTILLED`:

```bash
set -euo pipefail
export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-/path/to/cosmos-framework}"
export COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-$FRAMEWORK_ROOT/.venv}"
RUN_ARTIFACTS="${RUN_ARTIFACTS:-$(mktemp -d /tmp/cosmos3-quantize.XXXXXX)}"; export RUN_ARTIFACTS
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a large volume outside the checkout and artifacts dir}"
test -x "$COSMOS3_QUANTIZE_VENV/bin/python" || { echo "Run Setup (once) first"; exit 1; }
DEMO="${DEMO:-1}" "$COSMOS3_QUANTIZE_VENV/bin/python" - <<'PY' 2>&1 | tee "$RUN_ARTIFACTS/quantize_super_t2i_fp8.log"
import os, tempfile
from pathlib import Path
out_root = Path(os.environ["OUTPUT_ROOT"]).expanduser().resolve()
out_root.mkdir(parents=True, exist_ok=True)
os.chdir(os.environ["FRAMEWORK_ROOT"])
from cosmos_framework.quantization import SAMPLER_DISTILLED, SAMPLER_IMAGE_BASE, SHAPE_IMAGE, SHAPE_IMAGE_DEMO, quantize_fp8_checkpoint
demo = os.environ.get("DEMO", "1") == "1"
run_root = Path(tempfile.mkdtemp(prefix="super-t2i-fp8-", dir=out_root))
out_dir = run_root / "super-t2i-fp8"  # 4-step: "super-t2i-distilled-fp8"
if out_dir.exists() or (run_root / ".quantized_transformer_t2i.tmp").exists():
    raise FileExistsError(f"Refusing to overwrite existing output or staging path under {run_root}")
quantize_fp8_checkpoint(
    model_name_or_path=os.environ.get("C3_T2I_DIR", "nvidia/Cosmos3-Super-Text2Image"),  # 4-step: C3_T2I_4STEP_DIR, ...-Text2Image-4Step
    output_dir=out_dir,
    profile="t2i",
    sampler=SAMPLER_IMAGE_BASE,  # use SAMPLER_DISTILLED for nvidia/Cosmos3-Super-Text2Image-4Step
    shape=SHAPE_IMAGE_DEMO if demo else SHAPE_IMAGE,
    num_samples=1 if demo else 8,
    calibration_behavior="framework",
)
print(f"Exported to: {out_dir}")
PY
```

## Variant 3 — FP8: Super Image-to-Video base and 4-step distilled (`i2v`)

Reference: [`references/quantize-super-image2video.md`](references/quantize-super-image2video.md).
Calibration VAE-encodes a clean conditioning first frame and holds frame 0 fixed while the
rest of the clip denoises. Set `I2V_COND_DIR` to a local folder of images; if unset, it
falls back to ModelOpt's `nemotron_vlm_dataset_v2` (requires Hub access). Base uses
`SAMPLER_VIDEO_BASE` (50-step UniPC, CFG 6.0); the 4-step student
(`nvidia/Cosmos3-Super-Image2Video-4Step`, `super-i2v-distilled-fp8`) uses
`SAMPLER_DISTILLED` (4 steps, CFG off). Run the fit check first on 80/94 GB GPUs.

```bash
set -euo pipefail
export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-/path/to/cosmos-framework}"
export COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-$FRAMEWORK_ROOT/.venv}"
RUN_ARTIFACTS="${RUN_ARTIFACTS:-$(mktemp -d /tmp/cosmos3-quantize.XXXXXX)}"; export RUN_ARTIFACTS
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a large volume outside the checkout and artifacts dir}"
test -x "$COSMOS3_QUANTIZE_VENV/bin/python" || { echo "Run Setup (once) first"; exit 1; }
DEMO="${DEMO:-1}" "$COSMOS3_QUANTIZE_VENV/bin/python" - <<'PY' 2>&1 | tee "$RUN_ARTIFACTS/quantize_super_i2v_fp8.log"
import os, tempfile
from pathlib import Path
out_root = Path(os.environ["OUTPUT_ROOT"]).expanduser().resolve()
out_root.mkdir(parents=True, exist_ok=True)
cond_dir = os.environ.get("I2V_COND_DIR")
if cond_dir:
    cond_dir = str(Path(cond_dir).expanduser().resolve())
os.chdir(os.environ["FRAMEWORK_ROOT"])
from cosmos_framework.quantization import SAMPLER_DISTILLED, SAMPLER_VIDEO_BASE, SHAPE_VIDEO, SHAPE_VIDEO_DEMO, quantize_fp8_checkpoint
demo = os.environ.get("DEMO", "1") == "1"
cond_dataset = None if cond_dir else "nemotron_vlm_dataset_v2"
print("conditioning from:", cond_dir or f"dataset {cond_dataset}")
run_root = Path(tempfile.mkdtemp(prefix="super-i2v-fp8-", dir=out_root))
out_dir = run_root / "super-i2v-fp8"  # 4-step: "super-i2v-distilled-fp8"
if out_dir.exists() or (run_root / ".quantized_transformer_i2v.tmp").exists():
    raise FileExistsError(f"Refusing to overwrite existing output or staging path under {run_root}")
quantize_fp8_checkpoint(
    model_name_or_path=os.environ.get("C3_I2V_DIR", "nvidia/Cosmos3-Super-Image2Video"),  # 4-step: C3_I2V_4STEP_DIR, ...-Image2Video-4Step
    output_dir=out_dir,
    profile="i2v",
    sampler=SAMPLER_VIDEO_BASE,  # use SAMPLER_DISTILLED for nvidia/Cosmos3-Super-Image2Video-4Step
    shape=SHAPE_VIDEO_DEMO if demo else SHAPE_VIDEO,
    num_samples=1 if demo else 8,
    calibration_behavior="framework",
    i2v_cond_dir=cond_dir,
    i2v_cond_dataset=cond_dataset,
)
print(f"Exported to: {out_dir}")
PY
```

## Variant 4 — FP8: Nano Transfer-Auto (multiview)

Reference: [`references/quantize-transfer-auto.md`](references/quantize-transfer-auto.md); read it before the first
command. Transfer-Auto needs multiview requests, WSM control videos and LiDAR, so it is not a
`quantize_fp8_checkpoint` profile: `python -m cosmos_framework.quantization.transfer_auto calibrate|capture|search|export`
calibrates through the native `Inferencer` (the inference CLI path) on request JSONL files and exports 504 linears to static E4M3.
**CPU check (no GPU, no download):** after Setup (once), run the reference's "CPU check on a synthetic checkpoint"
block as ONE shell call from this skill directory with `FRAMEWORK_ROOT` set to this checkout; success is the six
inspector lines it lists (`fp8_weights=28 weight_scales=28 input_scales=28`, …).

## Variant 5 — NVFP4: Nano and Super video (`t2v`)

Reference: [`references/nvfp4.md`](references/nvfp4.md) and
[`references/quantize_nvfp4_nano_super.md`](references/quantize_nvfp4_nano_super.md).
Exports local packed NVFP4 checkpoints from BF16 sources with an optional FP8 generator tail
and FP8 or BF16 reasoner. Native NVFP4 inference requires Blackwell tensor cores.

| Control                   | Env var                 | Effect                                                                                                                                                                                   |
| ------------------------- | ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fp8_last_k_layers`       | `FP8_LAST_K_LAYERS`     | Final `k` generator blocks (`[depth-k, depth)`) use FP8; remaining generator blocks use packed NVFP4. Script default: `6` (Nano `NVFP4-H6-R8`), `0` (Super `NVFP4-R8`); API default `0`. |
| `quantize_language_model` | `QUANTIZE_REASONER`     | `1`: W8A8 FP8 reasoner (`R8`); any other value: BF16 reasoner (`R16`).                                                                                                                   |
| `mixed_precision_steps`   | `MIXED_PRECISION_STEPS` | First and last `N` denoising iterations use A16 generator activations; `0` uses native activations throughout. Default: `3`.                                                             |

Always use a fresh target directory — `quantize_nvfp4_checkpoint` raises `FileExistsError`
if `output_dir` exists. This block is for Nano; for Super, run the Super script in
[`references/quantize_nvfp4_nano_super.md`](references/quantize_nvfp4_nano_super.md):

```bash
set -euo pipefail
export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-/path/to/cosmos-framework}"
export COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-$FRAMEWORK_ROOT/.venv}"
RUN_ARTIFACTS="${RUN_ARTIFACTS:-$(mktemp -d /tmp/cosmos3-quantize.XXXXXX)}"; export RUN_ARTIFACTS
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a large volume outside the checkout and artifacts dir}"
test -x "$COSMOS3_QUANTIZE_VENV/bin/python" || { echo "Run Setup (once) first"; exit 1; }
cd "$FRAMEWORK_ROOT"
DEMO="${DEMO:-1}" "$COSMOS3_QUANTIZE_VENV/bin/python" - <<'PY' 2>&1 | tee "$RUN_ARTIFACTS/quantize_nano_nvfp4.log"
import os
from pathlib import Path
from cosmos_framework.quantization import SAMPLER_VIDEO_BASE, SHAPE_VIDEO, SHAPE_VIDEO_DEMO, quantize_nvfp4_checkpoint
demo = os.environ.get("DEMO", "1") == "1"
fp8_tail = int(os.environ.get("FP8_LAST_K_LAYERS", "6"))
q_reasoner = os.environ.get("QUANTIZE_REASONER", "1") == "1"
steps = int(os.environ.get("MIXED_PRECISION_STEPS", "3"))
out_dir = Path(os.environ["OUTPUT_ROOT"]).expanduser().resolve() / f"nano-nvfp4-h{fp8_tail}-r{8 if q_reasoner else 16}-steps{steps}"
quantize_nvfp4_checkpoint(
    model_name_or_path=os.environ.get("C3_NANO_DIR", "nvidia/Cosmos3-Nano"),
    output_dir=out_dir,
    profile="t2v",
    sampler=SAMPLER_VIDEO_BASE,
    shape=SHAPE_VIDEO_DEMO if demo else SHAPE_VIDEO,
    num_samples=1 if demo else 8,
    seed=0,
    calibration_behavior="framework",
    fp8_last_k_layers=fp8_tail,
    quantize_language_model=q_reasoner,
    mixed_precision_steps=steps,
)
PY
```

## Demo vs. full calibration

| Setting                     | `DEMO=1` (default)                      | `DEMO=0` (full calibration)          |
| --------------------------- | --------------------------------------- | ------------------------------------ |
| Calibration prompts         | 1                                       | 8                                    |
| Video shape (`t2v` / `i2v`) | `SHAPE_VIDEO_DEMO` (480×720, 29 frames) | `SHAPE_VIDEO` (720×1280, 189 frames) |
| Image shape (`t2i`)         | `SHAPE_IMAGE_DEMO` (512×512, 1 frame)   | `SHAPE_IMAGE` (720×1280, 1 frame)    |
| Purpose                     | Quick end-to-end validation             | Production-shape calibration         |

Weight scales depend only on BF16 weights (`weight_scale = max|W| / 448` for FP8); `DEMO`
affects only calibrated activation scales. Neither mode guarantees reproduction of published
checkpoint scales or generation quality.

## What gets produced and how to verify

Each run writes a drop-in checkpoint directory with a newly written `transformer/` and
relative symlinks back to untouched source components (`vae/`, `scheduler/`, tokenizers, etc.):

| Artifact                                                      | FP8 export                                                               | NVFP4 export                                                                                                                             |
| ------------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `transformer/diffusion_pytorch_model-*.safetensors` + index   | `F8_E4M3` weights + `.weight_scale`, `.input_scale`                      | Packed `uint8` NVFP4 (half last dim) + `.weight_scale` (group 16), `.weight_scale_2`, `.input_scale` (+ `F8_E4M3` for FP8 tail/reasoner) |
| `transformer/config.json`                                     | `quant_algo: "FP8"`, `runtime.diffusion_step_policy` (`reasoner: "a16"`) | `quant_algo: "MIXED_PRECISION"`, per-linear `quantized_layers`, `runtime.diffusion_step_policy` (`reasoner: "native"`)                   |
| `hf_quant_config.json` (root)                                 | Mirror of `quantization_config` (minus `runtime`) for vLLM discovery     | Same (minus `runtime`)                                                                                                                   |
| `transformer/modelopt_state.pth` & root `modelopt_state.pth`  | Written (Diffusers + Transformers graph restore state)                   | **Not written** (vLLM-Omni inference export only)                                                                                        |
| `quantization_metadata.json` & `model.safetensors.index.json` | Written (environment, source, recipe, prompts, regenerated root index)   | Written                                                                                                                                  |

Variant 4 (Transfer-Auto) differs: root files are hard links, not symlinks, and no `modelopt_state.pth` is written;
see the reference's "Export output" and check the CPU fixture with `assets/transfer-auto-smoke/inspect_export.py`.

Inspect any exported FP8 or NVFP4 checkpoint (set `CKPT_DIR` to your exported directory):

```bash
set -euo pipefail
export CKPT_DIR="${CKPT_DIR:?set CKPT_DIR to the printed export directory}"
COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-${FRAMEWORK_ROOT:-/path/to/cosmos-framework}/.venv}"
"$COSMOS3_QUANTIZE_VENV/bin/python" - <<'PY'
import json, os
from pathlib import Path
from safetensors import safe_open

out = Path(os.environ["CKPT_DIR"]).expanduser().resolve()
n_fp8 = n_nvfp4 = n_scale = 0
examples = []
for shard in sorted((out / "transformer").glob("*.safetensors")):
    with safe_open(str(shard), framework="pt") as h:
        for k in h.keys():
            if k.endswith((".input_scale", ".weight_scale", ".weight_scale_2")):
                n_scale += 1
                if k.endswith(".input_scale") and len(examples) < 3:
                    examples.append((k, float(h.get_tensor(k).reshape(-1)[0])))
            elif k.endswith(".weight"):
                dt = h.get_slice(k).get_dtype()
                n_fp8 += dt == "F8_E4M3"
                n_nvfp4 += dt == "U8"

missing = {str(base / f) for base, idx in ((out, "model.safetensors.index.json"),
           (out / "transformer", "diffusion_pytorch_model.safetensors.index.json"))
           for f in json.loads((base / idx).read_text())["weight_map"].values() if not (base / f).is_file()}
missing |= {str(p) for p in out.iterdir() if not p.exists()}  # broken symlinks
if missing:
    raise SystemExit(f"Incomplete checkpoint, missing: {sorted(missing)}")
qcfg = json.loads((out / "hf_quant_config.json").read_text())
tcfg = json.loads((out / "transformer/config.json").read_text()).get("quantization_config", {})
label = "NVFP4" if qcfg.get("quant_algo") == "MIXED_PRECISION" else "FP8"
print(f"{label} checkpoint: {out}")
print(f"  quant_algo   : {qcfg.get('quant_algo')}  (method={qcfg.get('quant_method')})")
if n_nvfp4:
    print(f"  NVFP4 weights: {n_nvfp4}")
print(f"  FP8 weights  : {n_fp8}")
print(f"  scale tensors: {n_scale}")
if "quantized_layers" in tcfg:
    layers = tcfg["quantized_layers"].values()
    print("  layer formats:", {f: sum(v["quant_algo"] == f for v in layers) for f in ("NVFP4", "FP8")})
print("  step policy  :", (tcfg.get("runtime") or {}).get("diffusion_step_policy"))
for k, v in examples:
    print(f"    e.g. {k} = {v:.6g}")
PY
ls -la "$CKPT_DIR" "$CKPT_DIR/transformer"
```

- **Expected values:** `quant_algo` is `FP8` (FP8) or `MIXED_PRECISION` (NVFP4), `quant_method` is `modelopt`,
  weight and scale counts are non-zero, `quantization_metadata.json`'s `recipe.shape` matches your `DEMO` setting;
  the snippet exits with the missing paths if a shard named in either index or a symlink target is absent.
- **Peak GPU memory:** run `nvidia-smi -i <gpu> --query-gpu=memory.used --format=csv,noheader -l 1 > gpu.log &`
  beside the run, then `kill %1`.

## General quantization principles for model builders

Read [`references/quantization-principles.md`](references/quantization-principles.md) when designing, debugging, or
extending quantization recipes for Cosmos or other diffusion / multimodal / MoE models: precision allocation across
towers, layers and diffusion steps, MoE and high-leverage layers, calibration data, paired validation, iteration.

## Serving the exported checkpoint

Mount the export and the BF16 source or `HF_HOME` cache at their original absolute paths
so relative symlinks resolve inside Docker. For vLLM-Omni, serve the local export with
`--served-model-name <original-hf-id>` and omit `--revision`.

- **[NIM Recipe](../inference/nim-serving/SKILL.md)** — Check the [Generator precision and workspace requirements](../../../nim/docs/generator-optimizations.md#precision-memory-and-vae) before serving your export.
- **Audiovisual media (FP8):** [cosmos3-inference-generate-media](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-generate-media/SKILL.md) — [vLLM-Omni](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-generate-media/references/vllm-omni.md#quantized-checkpoints), [Diffusers](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-generate-media/references/diffusers.md#quantized-checkpoints-fp8), [SGLang](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-generate-media/references/sglang.md#fp8).
- **NVFP4 (vLLM-Omni on Blackwell):** [`references/nvfp4.md#local-inference`](references/nvfp4.md#local-inference).
- **Framework-native inference (FP8 only; NVFP4 does not load):** `python -m cosmos_framework.scripts.inference --checkpoint-path <export>` without `--quantization-method`, plus `--mixed-precision-first-steps N --mixed-precision-last-steps N` (N = `mixed_precision_steps`, default 3): it ignores the recorded `diffusion_step_policy` ([`docs/inference.md`](../../../docs/inference.md)), so without them every step runs A8.
- **Reasoner, Action, Transfer (FP8):** [reasoning](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-reasoning/references/vllm.md), [action-forward-dynamics](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-action-forward-dynamics/references/vllm-omni.md), [action-inverse-dynamics](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-action-inverse-dynamics/references/vllm-omni.md), [transfer](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-transfer/references/vllm-omni.md#quantized-checkpoints).

## Reference files

| File                                       | Content                                                                                                             |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| `references/quantization-principles.md`    | General PTQ design, calibration, validation, and iteration guidelines for model builders                            |
| `references/nvfp4.md`                      | NVFP4 recipe controls (`fp8_last_k_layers`, `R8`/`R16`, `mixed_precision_steps`), output format, and serving        |
| `references/quantize_nvfp4_nano_super.md`  | Self-contained Python walkthroughs for Nano and Super NVFP4 export                                                  |
| `references/quantization-readme.md`        | Original FP8 cookbook README (1:1 migration; includes Jupyter setup and Inference table)                            |
| `references/quantize-cosmos3.md`           | Variant 1 notebook (1:1 migration): Edge, Nano, Super video (`t2v`)                                                 |
| `references/quantize-super-text2image.md`  | Variant 2 notebook (1:1 migration): Super Text-to-Image base & 4-step (`t2i`)                                       |
| `references/quantize-super-image2video.md` | Variant 3 notebook (1:1 migration): Super Image-to-Video base & 4-step (`i2v`)                                      |
| `references/quantize-transfer-auto.md`     | Variant 4: Transfer-Auto calibrate, capture/search, export and CPU check (fixture in `assets/transfer-auto-smoke/`) |
| `../cookbooks/cosmos3/README.md`           | Shared environment setup and system libraries (outside this skill)                                                  |

## Things not obvious from the docs

- **Staging directory and overwrite protection:** NVFP4 stages into
  `<OUTPUT_ROOT>/.<name>.quantized_transformer_<profile>.tmp` and raises `FileExistsError` if either target or staging
  dir exists (`cosmos_framework/quantization/__init__.py`). FP8 stages into `<output_dir.parent>/.quantized_transformer_<profile>.tmp`
  and `assemble_output_dir` removes an existing `transformer/`, so give each FP8 run a fresh output root and check both
  paths first. Variant 4 stages into `<output>.partial` and refuses an existing output or `.partial`.
- **Temporary linear fusion during calibration:** To match vLLM runtime fusion, calibration
  temporarily fuses sibling projections via `cosmos_framework/quantization/model_utils.py`
  (`qkv_proj` for FP8; `qkv_proj`, `qkv_proj_moe_gen`, and `gate_up_proj` for NVFP4), then
  unfuses back to standard HF keys with sliced scales before export.
- **Not self-contained:** Symlinks point back into `HF_HOME` (or `C3_*_DIR`). Keep the source
  directory intact and bind-mount it at the same absolute path in containers.
- **ModelOpt state difference:** Only FP8 writes `modelopt_state.pth` (for Diffusers /
  Transformers ModelOpt graph loading). NVFP4 omits it and targets vLLM-Omni only.
- **Hardware envelope:** Only Edge FP8 (`DEMO=1`) has been verified on a single H100 80 GB
  by this skill's eval. On one GB200 (one run each, 2026-12-04) every recipe fit (`DEMO=1` peaks:
  Nano FP8 35 GiB, Nano NVFP4 49 GiB, Super-class FP8 131 GiB and NVFP4 141 GiB); H100 footprints beyond Edge are unverified.

## Related skills

| Skill                                                                                                                           | When to use                                                            |
| ------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `../cosmos3-setup/SKILL.md`                                                                                                     | Framework checkout and environment setup                               |
| `../cosmos3-env-troubleshoot/SKILL.md`                                                                                          | CUDA, `uv sync`, or shared-library (`libGL.so.1`) failures             |
| [cosmos3-inference-generate-media](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-generate-media/SKILL.md) | Serve exported or published FP8 / NVFP4 media checkpoints              |
| `../cosmos3-inference/SKILL.md`                                                                                                 | Framework-native inference and load-time `--quantization-method` flags |
| `../cosmos3-skill-authoring/SKILL.md`                                                                                           | Skill authoring rules and running `eval/eval.config`                   |
