<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Quantize Cosmos3-Nano-Transfer-Auto to FP8

This recipe makes a static per-tensor FP8 (E4M3) checkpoint of `nvidia/Cosmos3-Nano-Transfer-Auto`.
It lives in `cosmos_framework/quantization/transfer_auto.py`. It does not use `quantize_fp8_checkpoint`.
That function runs its own single-view denoise loop. Transfer-Auto needs multiview inputs, WSM control
videos and LiDAR, so the recipe calibrates through the native `Inferencer` (the inference CLI path) on request JSONL
files.

The recipe has three steps. Each step runs alone. Step 2 is optional and has two commands.

| Step      | Function                                  | Result                                                    |
| --------- | ----------------------------------------- | --------------------------------------------------------- |
| calibrate | `calibrate_transfer_auto`                 | JSON with the activation amax of each projection          |
| search    | `search_weight_scales` (optional)         | JSON map: weight key to weight scale                      |
| export    | `export_transfer_auto_fp8`                | FP8 checkpoint streamed from the BF16 source              |

## What is quantized

- 504 linears: q, k, v, o and gate, up, down, in both towers (understanding and generator), in each of the
  36 layers. `projection_map` lists them: 36 layers x 2 towers x 7 projections.
- Weights: E4M3 with a scalar FP32 `weight_scale = max|W| / 448`. Activations: a scalar FP32
  `input_scale = activation_amax / 448`.
- Stays in BF16 and is copied without change: norms, embeddings, `proj_in`, `proj_out`, the time embedder,
  the LiDAR input and output projections, the visual encoder, and all auxiliary models. The VAEs are
  auxiliary files; the LiDAR VAE stays FP32. Attention math (scores, softmax, KV cache) is not quantized.

## Calibration data

- Request JSONL files for the native inference CLI (`python -m cosmos_framework.scripts.inference -i ...`).
- 7 cameras for each request. Each request runs all 35 denoising steps, with both CFG branches.
- The released checkpoint used 12 Drive-Dreams sessions and one released joint RGB/LiDAR sample.
- Run `calibrate` once for each shard of requests. Join the shard files by elementwise max
  (`calibrate --merge`). The reduction is a max, not an average, so the shard order does not matter.

## MAPS (mixed activation precision across steps)

The export writes `quantization_config.runtime.diffusion_step_policy` into `transformer/config.json` with
the upstream `add_diffusion_step_policy` helper. The policy asks for A16 activations in the first 3 and the
last 3 denoising steps and in the reasoner, and A8 (native FP8) in the other steps. The weights stay FP8 in
all steps. `hf_quant_config.json` at the root does not carry the policy (the same as the other recipes).
`--mixed-precision-steps N` changes the count (default 3).

The framework's native inference does not read the policy ([`docs/inference.md`](../../../../docs/inference.md)).
Pass the export as `--checkpoint-path`, without `--quantization-method`, and add
`--mixed-precision-first-steps 3 --mixed-precision-last-steps 3` (N for `--mixed-precision-steps N`). Without
these flags every step runs A8.

## The three commands

Run the Setup (once) block of [`SKILL.md`](../SKILL.md) first. Set `SRC` to the BF16 checkpoint directory (for example
a snapshot of `nvidia/Cosmos3-Nano-Transfer-Auto`), `REQUESTS` to a request JSONL file and `WORK` to a new directory
for the results.
`calibrate` and `capture` decode the WSM control videos with `torchcodec`, which needs the FFmpeg shared
libraries (`libavutil` and others) and the NPP libraries (`libnppicc.so.13`, in the `nvidia/cu13` wheel)
on `LD_LIBRARY_PATH`. If the host has no FFmpeg, install FFmpeg 4 to 8.

```bash
set -euo pipefail
export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-/path/to/cosmos-framework}"
PY="${COSMOS3_QUANTIZE_VENV:-$FRAMEWORK_ROOT/.venv}/bin/python"
: "${SRC:?set SRC to the BF16 checkpoint directory}"
: "${REQUESTS:?set REQUESTS to a request JSONL file}"
: "${WORK:?set WORK to a new directory for the results}"
test -x "$PY" || { echo "$PY is missing: run the Setup (once) block of SKILL.md first"; exit 1; }
test ! -e "$WORK/fp8" || { echo "$WORK/fp8 exists and export refuses it: set WORK to a new directory"; exit 1; }
mkdir -p "$WORK"
cd "$FRAMEWORK_ROOT"
# 1. Calibrate (GPU).
"$PY" -m cosmos_framework.quantization.transfer_auto calibrate \
  --checkpoint "$SRC" --requests "$REQUESTS" --output "$WORK/amax.json" --output-dir "$WORK/calibrate-media"
# 2. Capture projection inputs from the BF16 model (GPU), then search the weight scales.
"$PY" -m cosmos_framework.quantization.transfer_auto capture \
  --checkpoint "$SRC" --requests "$REQUESTS" --output "$WORK/captures.pt" --output-dir "$WORK/capture-media"
"$PY" -m cosmos_framework.quantization.transfer_auto search \
  --source "$SRC" --activation-amax "$WORK/amax.json" --captures "$WORK/captures.pt" --output "$WORK/weight_scales.json"
# 3. Export from the BF16 source.
"$PY" -m cosmos_framework.quantization.transfer_auto export \
  --source "$SRC" --activation-amax "$WORK/amax.json" --weight-scales "$WORK/weight_scales.json" --output "$WORK/fp8"
```

Step 2 is optional: without it, run `export` without `--weight-scales` (the plain max recipe). For several
request shards, run `calibrate` once per shard and join the files with
`calibrate --merge <amax-a.json> <amax-b.json> --output <amax.json>`.

The same steps are available as Python functions: `calibrate_transfer_auto`, `search_weight_scales` and
`export_transfer_auto_fp8`.

### Weight-scale search

For each projection, the search tries 12 multipliers of the max-derived weight scale
(1, 0.95, 0.9, 0.8, 0.7, 0.5, 0.25, 0.125, 1.125, 1.25, 1.5, 2). It keeps the one with the lowest
projection-output MSE on the captured activation rows. Activations are fake-quantized with their
`input_scale`. Multiplier 1 wins ties. The output holds only the projections where another multiplier
wins. The released checkpoint (`weight-mse`) changed 451 of 504 weight scales. Its captures came from 8
sessions, the first, middle and last step, and both CFG branches.

`capture` (`capture_projection_inputs`) runs the native generation on the request files, one request at a
time, with the same eager, uncached runtime as `calibrate`. It keeps 32 evenly spaced real-token rows
(padding removed) of each projection input at the first, middle and last denoising step, for both CFG
branches (6 of the 70 network calls for 35 steps). `--extreme-row` also keeps the row with the largest
value. The file is a `torch.save` dict: `"<request name>/call<N>:<weight_key>"` to a `[rows, in_features]`
tensor. The function raises if the number of network calls is not `num_steps x 2`. The rows are a
bounded sample, not a population estimate. For the released checkpoint, the captures came from 8
sessions. `search` joins the rows of all captures for each projection, and each projection needs rows.

### Export output

- `transformer/`: all shards of the source, with E4M3 weights and the `weight_scale` and `input_scale`
  scalars for the 504 projections. All other tensors are bit-identical to the source.
- `transformer/config.json` with `quantization_config` and `runtime.diffusion_step_policy`,
  `hf_quant_config.json`, both weight indexes.
- `quantization_metadata.json`: provenance (`collect_quantization_metadata`), `activation_amax`,
  `tensor_coverage` and `candidate_changes.weight_scales`.
- All other files of the source root are hard-linked (copied when the file systems differ). A symlink, as in an
  HF cache snapshot, is resolved first, so the output holds the file and not the link.

## Reproduce a published checkpoint

Export with the `activation_amax` and the weight-scale map of the checkpoint metadata and compare every
tensor in `transformer/*.safetensors`. The two checkpoints must have no differing, missing or extra tensors.
This needs neither the calibration data nor the captures.

## CPU check on a synthetic checkpoint

`calibrate --merge` and `export` need no GPU, no model download and no request files. The skill bundles a
fixture for them: [`make_fixture.py`](../assets/transfer-auto-smoke/make_fixture.py) writes a two-layer synthetic
BF16 checkpoint (28 projection weights, 3 other tensors, 2 shards) and two activation-amax shard files, and
[`inspect_export.py`](../assets/transfer-auto-smoke/inspect_export.py) prints the facts of an export next to its
source. The check covers the merge and the export only: `calibrate` on requests, `capture` and `search` are not
run, and the fixture is not a calibration result.

1. Build the framework environment with the `Setup (once)` block of `SKILL.md`. A host without a GPU keeps that
   block's default group (`cu130-train`); the `nvidia-smi` check of "Read this first" does not apply to this check.
2. Run the block below as ONE shell call from this skill directory (the one with `references/`; or set
   `SKILL_DIR`), with `FRAMEWORK_ROOT` set to the framework checkout root. Set `SMOKE_OUT` to the directory that
   receives `amax.json`, `fp8/` and `inspect.txt`; the default is a new temporary directory. The export of the
   fixture is about 50 KB, so `SMOKE_OUT` may be a results directory. `export` defaults to `--device cuda`, so a
   host without a GPU needs `--device cpu`, as the block passes it.

```bash
set -o pipefail
export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-/path/to/cosmos-framework}"
export COSMOS3_QUANTIZE_VENV="${COSMOS3_QUANTIZE_VENV:-$FRAMEWORK_ROOT/.venv}"
SKILL_DIR="${SKILL_DIR:-$PWD}"; PY="$COSMOS3_QUANTIZE_VENV/bin/python"; SMOKE_ASSETS="$SKILL_DIR/assets/transfer-auto-smoke"
test -f "$FRAMEWORK_ROOT/pyproject.toml" -a -d "$FRAMEWORK_ROOT/cosmos_framework" || { echo "FRAMEWORK_ROOT=$FRAMEWORK_ROOT is not a cosmos-framework checkout"; exit 1; }
test -x "$PY" || { echo "$PY is missing: run the Setup (once) block of SKILL.md first"; exit 1; }
test -f "$SMOKE_ASSETS/make_fixture.py" || { echo "run this block from the skill directory or set SKILL_DIR"; exit 1; }
SMOKE_OUT="${SMOKE_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/transfer-auto-smoke.XXXXXX")}"; mkdir -p "$SMOKE_OUT" && SMOKE_OUT="$(cd "$SMOKE_OUT" && pwd)" || exit 1
test ! -e "$SMOKE_OUT/fp8" -a ! -e "$SMOKE_OUT/fp8.partial" || { echo "$SMOKE_OUT/fp8 or fp8.partial exists and export refuses it: set SMOKE_OUT to a new directory"; exit 1; }
FIXTURE="$(mktemp -d "${TMPDIR:-/tmp}/transfer-auto-fixture.XXXXXX")/fixture"
cd "$FRAMEWORK_ROOT" || exit 1
"$PY" -c "import cosmos_framework.quantization.transfer_auto" || { echo "the recipe does not import with $PY: Setup (once) has not run for this checkout, or the checkout has no Transfer-Auto recipe"; exit 1; }
"$PY" "$SMOKE_ASSETS/make_fixture.py" "$FIXTURE" || exit 1
"$PY" -m cosmos_framework.quantization.transfer_auto calibrate \
  --merge "$FIXTURE/amax-shard0.json" "$FIXTURE/amax-shard1.json" \
  --output "$SMOKE_OUT/amax.json" || exit 1
"$PY" -m cosmos_framework.quantization.transfer_auto export \
  --source "$FIXTURE/source" \
  --activation-amax "$SMOKE_OUT/amax.json" \
  --output "$SMOKE_OUT/fp8" \
  --device cpu || exit 1
"$PY" "$SMOKE_ASSETS/inspect_export.py" "$FIXTURE/source" "$SMOKE_OUT/fp8" | tee "$SMOKE_OUT/inspect.txt" || exit 1
echo "CPU check outputs: $SMOKE_OUT"
```

What a correct run prints: `calibrate --merge` prints nothing; `export` prints one line for each shard
(`[export] diffusion_pytorch_model-00001-of-00002.safetensors: 41 tensors`, then `...-00002-of-00002.safetensors:
46 tensors`) and `[export] done: <SMOKE_OUT>/fp8 (28 projections, 0 searched weight scales)`; the inspector prints
the six lines below, which the block also saves as `inspect.txt`:

```text
fp8_weights=28 weight_scales=28 input_scales=28
other_tensors=3 unchanged=3
quant_algo=FP8 quantized_layers=28
policy first_steps=3:a16 last_steps=3:a16 reasoner=a16
metadata quantized_count=28
layers.0.mlp.down_proj: input_scale=0.040179 amax=18.0
```

The two shard files rise and fall in opposite directions, so the merged file takes values from both: in
`amax.json`, 28.0 for `layers.0.self_attn.to_q.weight` comes from shard 1 and 28.0 for
`layers.1.mlp_moe_gen.down_proj.weight` from shard 0, and 18.0 for `layers.0.mlp.down_proj.weight` (shard 0 holds
11.0) gives the `input_scale` of the last line, 18 / 448. `export` refuses an output directory that exists, also
the `fp8.partial` directory that a failed export leaves behind, so repeat the check with a new `SMOKE_OUT`.

## Tests

`pytest tests/quantization/transfer_auto_test.py` runs on CPU with a tiny synthetic checkpoint.
