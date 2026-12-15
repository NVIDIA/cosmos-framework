# Adapt the draft without changing the frozen target

Use this checklist for a fine-tune of Edge or Nano, or when planning a port. The runnable presets deliberately support only those two BF16 layouts. A new vocabulary, different head geometry, other model family or Super requires a separately validated port; do not bypass the guard by editing the checkpoint's model type.

## Establish the target contract

1. Start with a trusted local HF Reasoner. Record the source revision, processor and chat template. For a fine-tune, generate completions with the **fine-tuned** target. Keep the old target and draft intact for comparison.
2. Inspect the root architecture, nested text config, tokenizer special IDs and actual embedding/head tensor sizes. Use the text decoder, never vision depth or projector width. Check query heads × head dimension, integral grouped-query ratio, KV heads, intermediate width, position limit, RMS epsilon, vocabulary, model-specific media IDs and RoPE base. Prefer `rope_parameters.rope_theta` when present over the flat attribute. ModelOpt injects target features into draft attention; mismatched rotary frequencies misalign context.
3. Compare with [the preset definitions](../scripts/preflight.py). Edge is `cosmos3_edge`, width 2048, 28 layers, 16 query heads and mask 100. Nano is `qwen3_vl`, width 4096, 36 layers, 32 query heads and mask 151669. Both use eight KV heads and head dimension 128. The mask is a recipe-specific embedding index, not the padding ID. Do not guess it from another model, add a vocabulary entry, or require an arbitrary tokenizer's named mask. Confirm it is in range, reserved for the intended use and does not collide with meaningful tokens.
4. Validate `AutoConfig`, `AutoModelForImageTextToText`, `AutoProcessor` and the actual VLM collator with [preflight](../scripts/preflight.py). Check the tokenizer emits the intended assistant boundaries, and examine at least one sample per modality after expansion. New architectures must also expose ModelOpt's required embedding, language backbone, LM head and hidden-state outputs. Test saving, reloading and serving before scaling.

## Choose depth and feature fusion together

[ModelOpt's DFlash module](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/modelopt/torch/speculative/plugins/modeling_dflash.py) takes one distinct zero-based target decoder output per draft layer. The embedding output is not layer zero: for decoder ID `i`, ModelOpt reads hidden state `i + 1`. Do not add this offset yourself. The outputs are concatenated in capture order, projected by `fc.weight`, then normalized. For draft depth D and target width H in these recipes, the projection shape is `[H, D × H]`. Every draft layer receives the fused context, not just its corresponding tap.

- The five-layer uniform selection is `[1, 7, 13, 19, 25]` for Edge and `[1, 9, 17, 25, 33]` for Nano. Default projection shapes are `[2048, 10240]` and `[4096, 20480]`.
- A four-layer Edge trial with `--depth 4 --target-layers 1,9,17,25` uses `[2048, 8192]`. This changes the projection and decoder weights. Start a fresh run. Changing only the capture IDs also changes semantics, even when shapes still match.
- Block size is independent of depth. Block B includes the known context token and permits B − 1 speculative proposals. Sequence length must be divisible by B and fit the text context **after** visual expansion. Do not hand-edit exported layer IDs or block size to tune serving.

## Distinguish continuation from a new experiment

Resume only a trusted, complete `checkpoint-N` with the same training inputs, run path and schedule. Match the dataset bytes and immutable referenced media, target, checkout, package versions, world size, batch, limits, depth, layers, block, sequence length and total steps. The wrapper hashes the JSONL, not the referenced media; use immutable storage or an independent media checksum list.

For a new stack, run a small uninterrupted control with the same seed and horizon. Compare the next loss, learning rate and draft tensors after a pause and resume. In the four-layer Edge smoke, the 47 draft tensors at step three matched the uninterrupted run exactly after pausing at one. Treat this as a check on that setup, not a guarantee of bitwise reproducibility across kernels or GPU types. An unchanged step counter alone cannot detect a reinitialized projection or an optimizer restart.

For new data, longer context, a revised learning-rate schedule or architecture, allocate a new run. A compatible trained draft may be a warm-start candidate using ModelOpt's `dflash_init_checkpoint` in a separate recipe; that initializes weights, not optimizer, scheduler or RNG. Confirm support and matching shapes in the pinned [DFlash implementation](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/modelopt/torch/speculative/plugins/hf_dflash.py) before using it. The wrapper has no cross-run resume or automatic architecture conversion.

After export, validate the actual tensors and pair the exact target fingerprint with the deployment. A fine-tune may have identical shapes but a different output distribution. Compare held-out acceptance, quality and end-to-end latency under the same sampling settings before replacing an existing draft.
