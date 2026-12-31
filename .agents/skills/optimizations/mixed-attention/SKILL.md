---
name: mixed-attention
description: >-
  Use when choosing dense or sparse attention for a diffusion model, diagnosing
  why a request stays dense, comparing FlashAttention, SageAttention and FA4
  SubBlock, or tuning sparsity by layer and denoising step. Includes CPU routing
  checks and a Cosmos3 Nano example for vLLM-Omni and NIM.
license: OpenMDW-1.1
---

# Tune mixed attention for diffusion models

Long videos make dense attention expensive because doubling the sequence length roughly quadruples
the number of token pairs. On eligible Nano calls, FA4 SubBlock skips lower-ranked blocks.
The selector adds overhead, so both recipes keep short requests dense.

## When to use this skill

Use this guide to choose a dense baseline, inspect when sparse attention activates and test quality on a new checkpoint. The bundled recipes target Cosmos3 Nano. For another model, [map its attention operations](references/implementation-and-porting.md) and [calibrate the schedule](references/calibration-and-ablation.md) before reusing any layer numbers or token cutoffs.
For a quick routing check, go directly to [CPU verification](#verify-routing-on-cpu).

## Choose a recipe

| Recipe                     | Dense generation, including transfer | Eligible sparse calls |
| -------------------------- | ------------------------------------ | --------------------- |
| [Flash](assets/flash.json) | FlashAttention                       | FA4 SubBlock          |
| [Sage](assets/sage.json)   | SageAttention                        | FA4 SubBlock          |

To match the Nano NIM profiles, use Flash for Blackwell SM100/103 FP8 or NVFP4 and for Hopper SM90 FP8
with Ulysses degree above one. Use Sage for Hopper FP8 with Ulysses degree one. Both recipes keep
understanding and multi-control on Flash. For other checkpoints, start with a dense reference and
[qualify the recipe](#tune-or-port-the-policy) before enabling it.

Count **video latent patches before sharding**. Step and layer indices start at zero.

| Request                        | Generation policy                                                                                                                   |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| Transfer, any length           | Dense at every step. In direct vLLM-Omni, removing `additional_schedules.transfer` makes Transfer inherit ordinary routing.         |
| Ordinary, below 6,144 tokens   | Dense at every step.                                                                                                                |
| Ordinary, 6,144 tokens or more | Dense steps 0–9. From step 10, layers 1, 2, 22, 31, 32 and 33 stay dense. The other 30 use 256 × 128 blocks at 60% target sparsity. |

A ten-step request never switches. See [recipe design](references/recipe-design.md) before editing schedules or overrides.

## Run in vLLM-Omni or Cosmos NIM

From the Cosmos Framework root, set `recipe="$PWD/.agents/skills/optimizations/mixed-attention/assets/flash.json"` (or `sage.json` in that directory) for direct vLLM-Omni and Packaged Cosmos NIM; both files include the 6,144-token cutoff and `additional_schedules.transfer`. For the Framework OSS image, use the bundled Framework recipes `oss_recipe="$PWD/nim/cosmos3_serving/configs/attention/nano_sparse60_flash_attn.json"` (or `nano_sparse60_sage_attn.json`).

| Runtime             | Add to the launch command                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| vLLM-Omni           | Pass `--diffusion-attention-config "$(cat "$recipe")"` to `vllm serve nvidia/Cosmos3-Nano --omni`. In Python pass the parsed JSON as `diffusion_attention_config`.                                                                                                                                                                                                                                                                                              |
| Framework OSS image | Automatic bundled selection applies only to shipped Nano FP8/NVFP4 configs below. For Nano BF16 or custom checkpoints (`COSMOS3_MODEL__MODEL_PATH`), mount `-v "$oss_recipe:/config/attention.json:ro"` and pass `-e COSMOS3_ACCELERATION__ATTENTION_CONFIG_PATH=/config/attention.json -e COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS=6144`. Keep [sparse attention enabled](../../../../nim/docs/generator-optimizations.md#attention-and-compilation). |
| Packaged Cosmos NIM | Add `-v "$recipe:/config/attention.json:ro" -e NIM_ATTENTION_CONFIG=/config/attention.json` before the Generator image name in `docker run`.                                                                                                                                                                                                                                                                                                                    |

In the Framework OSS image, the [Generator resolver](../../../../nim/cosmos3_serving/configs/generator.py) auto-selects a bundled recipe only for shipped Nano checkpoints (`COSMOS3_CORE__MODEL_VARIANT=nano`, `COSMOS3_MODEL__MODEL_PATH` unset, `COSMOS3_ACCELERATION__ENABLE_SPARSE_ATTENTION=true`):

- **Blackwell SM100/103** with `COSMOS3_CORE__PRECISION=fp8` or `nvfp4` (`FLASH_ATTN`): `nano_sparse60_flash_attn.json`.
- **Hopper SM90** with `COSMOS3_CORE__PRECISION=fp8` and `ulysses_size=1` (`SAGE_ATTN`): `nano_sparse60_sage_attn.json`.
- **Hopper SM90** with `COSMOS3_CORE__PRECISION=fp8` and `ulysses_size>1` (`COSMOS3_ACCELERATION__ATTENTION_BACKEND` unset or `FLASH_ATTN`): `nano_sparse60_flash_attn.json`.

Nano **BF16** (including the default launch in [`nim/README.md`](../../../../nim/README.md#2-start-the-server)) and custom checkpoints do not get automatic bundled recipe selection on Hopper or Blackwell; mount an OSS recipe explicitly to apply it:

```bash
oss_recipe="$PWD/nim/cosmos3_serving/configs/attention/nano_sparse60_flash_attn.json"  # or nano_sparse60_sage_attn.json on SM90 with ulysses_size=1
# Add before the image name in the Nano BF16 `docker run` command:
#   -v "$oss_recipe:/config/attention.json:ro" \
#   -e COSMOS3_ACCELERATION__ATTENTION_CONFIG_PATH=/config/attention.json \
#   -e COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS=6144 \
```

The Framework OSS image's pinned `vllm-omni` (`nim/engine-base/Dockerfile`) does not accept `additional_schedules`; the resolver keeps Transfer dense (`transfer_attention_layout="dense"`) by default and injects the 6,144-token `small_request` cutoff automatically for bundled selection (when `COSMOS3_ACCELERATION__ATTENTION_CONFIG_PATH` is set, pass `COSMOS3_ACCELERATION__SPARSE_ATTENTION_MIN_TOKENS=6144` or include `small_request` in the JSON). If mounting a custom copy edited from `assets/flash.json` or `assets/sage.json` into the Framework OSS image, remove `additional_schedules` first. Clear conflicting environment overrides before launch.
Match checkpoint, precision, cache, CFG and Ulysses degrees across runtimes. Compare the resolved policy
against the routing table above. See the [vLLM-Omni launcher](references/serving.md#four-gpu-text-to-video-smoke-test)
and [NIM profile and request example](references/evidence-and-nim.md#check-the-deployed-profile).

The [published BF16 benchmark](references/evidence-and-nim.md) measured 109.12 s dense versus 87.61 s
mixed60 (1.25×) on one GB300. It used a long video and does not establish the best short-request cutoff.

## Verify routing on CPU

Run the relevant block from the writable skill directory (`.agents/skills/optimizations/mixed-attention` in
Cosmos Framework) with Python 3.10+. No GPU or downloads are needed. The [inspector](scripts/inspect_recipe.py)
and [verifier](scripts/verify_recipe.py) cover the bundled recipes and target-only edits.
The inspector lists dense and sparse layer indices using the resolved preset's `name: block_sparse`.
FlashAttention can serve both. For custom layouts or schedules, pass your JSON to the
[smoke test](references/serving.md#request-and-verify) as its second argument.

### Flash

```bash
set -eu
mkdir -p outputs
python3 scripts/inspect_recipe.py assets/flash.json > outputs/flash.json
python3 scripts/verify_recipe.py outputs/flash.json --backend FLASH_ATTN
```

Expect `PASS FLASH_ATTN target=0.6 cases=8 transfer_sparse=0 mixed_sparse=30`.

### Sage

```bash
set -eu
mkdir -p outputs
python3 scripts/inspect_recipe.py assets/sage.json > outputs/sage.json
python3 scripts/verify_recipe.py outputs/sage.json --backend SAGE_ATTN
```

Expect the same counts with `SAGE_ATTN`. To compare transfer, run both blocks and inspect the four
transfer rows in each report. Each must have zero sparse layers.

### Change the target without changing routing

Use a fresh output directory. The helper refuses to overwrite a recipe.

```bash
set -eu
mkdir -p outputs
python3 scripts/inspect_recipe.py assets/flash.json \
  --target 0.5 \
  --copy outputs/flash50.json > outputs/check50.json
python3 scripts/verify_recipe.py outputs/check50.json --backend FLASH_ATTN --target 0.5
```

Expect `target=0.5` with unchanged layer counts. Pass the recipe copy to the engine.
The layout name `mixed60` is only a label. The selector reads the numeric target.

### Check whether the sweep changes the work

```bash
set -eu
mkdir -p outputs
python3 scripts/inspect_recipe.py assets/flash.json \
  --compare-target 0.5 \
  --blocks 48 80 > outputs/budgets.json
cat outputs/budgets.json
```

Both targets keep 24 of 48 unprotected blocks after alignment. With 80 blocks, the original keeps 32 and
the trial keeps 40. Use the second shape to [compare targets](references/experimental-lessons.md#avoid-duplicate-experiments).

## Verify GPU execution

Use the [four-rank probe](references/serving.md#four-rank-probe) to check both schedules and compare
FA4 with masked attention on synthetic inputs. For Sage kernel execution, trace a dense generation call.

For a live trace, inspect an uncached ordinary request at step 10 above the cutoff.
Expect sparse execution in layer 0 and dense in layer 1. Repeat with transfer and expect both dense.
If the plan and trace disagree, check [kernel compatibility and caching](references/kernel-internals.md#diagnose-before-retuning).

## Tune or port the policy

1. **Map the calls.** For a fine-tune, check masks, patch geometry and head counts. For a new architecture,
   [wire one self-attention operation](references/implementation-and-porting.md) and verify dense equivalence first.
2. **Screen candidates.** The [MiniMax-H3 work](https://www.lmsys.org/blog/2026-08-27-minimax-h3-h200)
   motivated a dense prefix. Nano also needed six layer exceptions. Reassess both for a new workload using
   the [tuning guide](references/experimental-lessons.md).
3. **Validate full trajectories.** Some low-L2 layers still caused severe quality regressions.
   Run [paired ablations](references/calibration-and-ablation.md), check transfer fidelity separately
   and accept a speedup only when it exceeds timing variation within the agreed quality budget.

## Related skills

- [Cosmos3 setup](../../cosmos3-setup/SKILL.md) for the Framework environment.
- [Cosmos3 quantization](../../cosmos3-quantization/SKILL.md) for FP8 checkpoint preparation.
- [Cosmos3 inference](../../cosmos3-inference/SKILL.md) for Framework inference and links to NIM workflows.
