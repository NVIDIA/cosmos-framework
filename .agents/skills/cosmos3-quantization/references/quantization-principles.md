<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# General Quantization Principles for Model Builders

Practical design guidelines for building and tuning post-training quantization (PTQ)
recipes for diffusion, multimodal, and MoE world foundation models — distilled from
building Cosmos3 FP8 and NVFP4 checkpoints and applicable to other model architectures.

These are recommended design principles and empirical patterns, not universal guarantees.
Every model family, bit-width, and serving backend needs validation on its own target
tasks.

## 1. Architecture-aware precision allocation

Uniformly quantizing every linear layer to the lowest bit-width rarely yields the best
quality-per-byte tradeoff. Allocate precision where errors amplify most and save bits
where the network is redundant.

### Keep the reasoning tower in higher precision (two-tower diffusion models)

In diffusion architectures with two transformer towers — such as Cosmos3's Reasoner
(understanding / conditioning) and Generator (denoising) towers — the quality of tokens
produced by the reasoning tower strongly governs downstream generation quality.

- **Practice:** Run the reasoning tower in higher precision than the generation tower.
- **Cosmos3 example:** In NVFP4 recipes (`cosmos_framework/quantization/nvfp4_recipe.py`),
  the generator runs in NVFP4 (`W4A4`) while the reasoner stays in `W8A8` FP8
  (`quantize_language_model=True`, denoted `R8`) or BF16 (`quantize_language_model=False`,
  `R16`). In FP8 recipes (`cosmos_framework/quantization/export.py`), the default
  `diffusion_step_policy` sets `reasoner: "a16"` so reasoner activations stay in 16-bit.

### Use selective and mixed-precision layer schedules

Quantizing only a subset of layers — or combining two quantized formats across depth —
often recovers substantial visual quality with minimal memory or throughput overhead.

- **Practice:** When full low-bit quantization degrades outputs, keep a targeted subset
  of blocks (often the final blocks closest to output decoding) at a higher precision.
- **Cosmos3 example:** `quantize_nvfp4_checkpoint(..., fp8_last_k_layers=k)` keeps the
  final `k` generator blocks (`[num_layers - k, num_layers)`) in FP8 while quantizing the
  remaining generator blocks to NVFP4. Cosmos3-Nano defaults to `NVFP4-H6-R8` (`k=6`);
  Cosmos3-Super defaults to `NVFP4-R8` (`k=0`).

### Watch attention projections

Attention projections (Q/K/V and output projections) are commonly more sensitive to
quantization than feed-forward (MLP) projections.

- **Practice:** If a full-block recipe shows quality degradation, test running attention
  projections at higher precision (e.g., FP8 inside an NVFP4 block, or BF16 inside an
  FP8 block) or leaving them unquantized before backing off the entire block.

### MoE-specific components: shared experts and routers

Mixture-of-Experts layers have asymmetric sensitivity across their sub-modules:

- **Shared experts:** Because a shared expert contributes to every token, quantization
  error in it affects the entire sequence. Consider leaving shared experts in higher
  precision than routed experts.
- **MoE routers:** Routers are well known to be sensitive to quantization and are tiny in
  parameter count; small logit perturbations can flip expert assignments. Leaving routers
  unquantized is standard practice.

### The general rule: protect high-leverage, low-parameter layers

It is OK to leave sensitive parts of a network unquantized.

- **What to look for:** Layers whose error propagates across many tokens or downstream
  blocks, yet whose parameter count is small relative to the whole model. Typical examples:
  - Projections that touch every token (input/output patch projections, cross-modality
    adapters, `lm_head`).
  - Conditioning / timestep embedders (`time_embedder`).
  - Embeddings, normalization layers, and rotary embeddings.
  - MoE routers and shared experts.
- **Why it pays off:** Skipping quantization on these layers barely increases memory
  footprint or runtime, while eliminating disproportionate sources of quality loss.
- **Cosmos3 example:** Both FP8 (`cosmos_framework/quantization/calibration.py`,
  `_BASE_SKIP_TOKENS_NO_LM`; `export.py`, `_DIFFUSERS_IGNORE_MODULES`) and NVFP4
  (`nvfp4_recipe.py`, `module_precision`) leave embeddings, norms, `time_embedder`,
  modality towers/projections (`proj_in`, `proj_out`, `visual`, `projector`, audio/action
  projections), and `lm_head` in BF16.

### Align calibration structure with serving-time linear fusion

Serving engines such as vLLM fuse sibling projections (for example, Q/K/V into `qkv_proj`
and MLP gate/up into `gate_up_proj`) so they share a single activation scale at runtime.

- **Practice:** Temporarily fuse those sibling linears during calibration so the
  calibrator records one shared activation scale, then unfuse them back into standard
  checkpoint keys for export.
- **Cosmos3 example:** `cosmos_framework/quantization/model_utils.py`
  (`temporary_fuse_named_linears`) fuses `qkv_proj` during FP8 calibration, and fuses
  `qkv_proj`, `qkv_proj_moe_gen`, and `gate_up_proj` during NVFP4 calibration.

## 2. Diffusion-specific step precision

In iterative denoising models, not all timesteps tolerate quantization equally:

- **Early steps** establish global scene geometry, layout, and motion trajectories.
- **Late steps** resolve fine spatial textures and sharp edges.
- **Middle steps** are typically more tolerant of lower-precision activations.
- **Practice:** Run the first few and last few denoising iterations in higher precision
  (such as A16 activations over quantized weights). This is especially impactful for
  aggressive formats like **NVFP4**, where uniform W4A4 across every step tends to cause
  larger quality degradation.
- **Cosmos3 example:** `mixed_precision_steps=3` writes `runtime.diffusion_step_policy`
  into `transformer/config.json`, requesting A16 generator activations for the first 3 and
  last 3 denoising iterations and native quantized activations in the middle. When first
  and last windows overlap (such as a 4-step distilled student), all steps use A16
  activations while weights remain quantized. Set `mixed_precision_steps=0` to test
  native activations throughout.

## 3. Calibration dataset design

For static-scale PTQ, weight scales are computed directly from the BF16 weights, while
**activation scales** depend entirely on the activations observed during calibration.

- **Match the downstream task:** Calibration data should reflect real serving workloads —
  do not rely solely on tiny or synthetic prompts when shipping a production recipe.
- **Cover the full input distribution:**
  - **Production modalities:** If possible include every modality the checkpoint serves (e.g., text,
    image conditioning for I2V, video shapes, audio/action if applicable).
  - **Typical inputs:** Representative prompts, resolutions, and frame counts.
  - **Tail cases:** High-motion scenes, unusual lighting/contrast, dense text, or
    out-of-the-ordinary prompts that push activation dynamic range.
  - **Long contexts:** Long prompts, multi-frame / high-resolution latents, or long
    multimodal context windows so activation maxima are not underestimated.
- **Match the serving sampler:** Calibration must replay the exact sampler, step count,
  and guidance regime used at inference. For example, a 4-step CFG-free distilled student
  should be calibrated with `guidance_scale=1.0` and its 4 fixed sigmas — calibrating a
  CFG unconditional branch that is never executed at serving time distorts scales.

## 4. Quality validation

Never judge a quantized checkpoint from a single run or a single scalar score.

### Use paired comparisons with matched noise and seeds

- Evaluate the **original (BF16)** checkpoint and the **quantized** checkpoint on the
  exact same input prompts and conditioning media.
- For diffusion models, verify that **initial noise tensors and random seeds correspond
  exactly** between the baseline and quantized runs. Otherwise, normal sampling variance
  masks or exaggerates quantization errors.

### Combine multiple complementary metrics

No single metric captures every aspect of generation quality, and optimizing against one
metric alone can lead to incorrect conclusions.

- Use a panel of complementary metrics, for example:
  - **PSNR** — pixel-level fidelity relative to the BF16 reference output.
  - **LPIPS** — perceptual similarity (catches structural/textural drift that pixel MSE
    misses).
  - **FVD** — distributional and temporal video quality across a set of clips.

### Keep a human in the loop

Automated metrics miss failure modes that people spot immediately: subtle color shifts,
face/hand distortion, temporal flicker, ringing around edges, or semantic drift.

- Treat **human visual inspection** of paired side-by-side outputs as a first-class
  validation step alongside quantitative metrics, not an afterthought.

## 5. Fast, hypothesis-driven iteration loop

Finding the right quantization recipe is an empirical engineering loop. Optimize the loop
for speed and diagnostic clarity:

1. **Fix an evaluation suite first:** Curate a compact, representative set of evaluation
   examples (covering typical and hard cases) with fixed seeds and matched initial noise,
   wired to your multi-metric harness and side-by-side visual viewer.
2. **Record the BF16 baseline:** Generate reference outputs and baseline scores once on
   the fixed suite.
3. **Run candidate recipes:** Change one axis at a time where possible — e.g., FP8 vs.
   NVFP4, `fp8_last_k_layers` depth, `mixed_precision_steps`, reasoner precision, or
   leaving attention projections / shared experts unquantized.
4. **Analyze what got stronger — and hypothesize why:** Inspect both the metric panel and
   side-by-side visuals. Ask *where* the error came from (early vs. late steps, specific
   layer depths, attention vs. MLP, reasoner tokens, or calibration range under-coverage).
5. **Refine and repeat:** Use the hypothesis to pick the next recipe rather than running
   blind grid searches. Once a recipe wins on the fast suite, validate it with full
   calibration (`DEMO=0` or production calibration set) and broader evaluation.
