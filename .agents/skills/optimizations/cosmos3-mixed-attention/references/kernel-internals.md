# Kernel internals and troubleshooting

## Where time goes

FlashAttention streams tiles through on-chip memory and updates the softmax incrementally. It avoids writing a full attention matrix to GPU memory, but still scores all allowed pairs. Doubling the token count roughly quadruples the pair count for dense self-attention.

SageAttention uses lower-precision arithmetic for parts of attention, including quantized query and key products. Scaling and conversion cost time. The exact types depend on the implementation and GPU. Model weight precision alone tells you little about attention arithmetic. In the Sage recipe, generation switches from Sage to FA4 on sparse calls. No single call applies both approximations.

The [SubBlock selector](https://github.com/vllm-project/vllm-omni/blob/0f4942faead2873238c02f97fd2f8e19a2ee07fb/vllm_omni/diffusion/attention/block_selection/subblock_topk.py) and executor do different work.

1. Mean-pool Q and K in groups of 16 tokens. For a 256 × 128 tile this gives 16 query summaries and 8 key summaries.
2. Score candidate tiles from those summaries per query head and query block. Reserve any protected prefix blocks and rank the remaining candidates. Top-k can be exact for these scores while the scores themselves approximate token-level relevance.
3. FA4 attends to the original tokens in selected blocks. Omitting a block changes both the values available and the softmax normalization. A small but salient feature can disappear in a pooled summary.

At 60% target sparsity, 100 unprotected key blocks leave roughly 40. Block rounding, protected tokens and tail tiles change the realized fraction. A protected token prefix applies within a call. The ten-step dense prefix applies across denoising iterations.

For a [FlashInfer experiment](https://github.com/vllm-project/vllm-omni/pull/12066), change only the dense preset
and keep the sparse provider fixed. Ports of this workflow to SGLang and TensorRT-LLM are planned.

## Setup and compatibility

Follow the [vLLM-Omni FA4 installation guide](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/fa4_subblock_poc.md#installation) at the revision you deploy. For a compatible CUDA 13 source checkout the extra is `pip install '.[fa4]'`. The Sage variant also requires a compatible SageAttention installation. Check the actual GPU capability, CUDA, PyTorch and kernel versions in the serving environment.

The Sage backend rejects explicit attention masks. Check the mask and head size before using Sage on a new role. Use Flash for incompatible calls.

Use the [same backend selection](../SKILL.md#choose-a-recipe) in both runtimes.
For strict Ulysses, both query and KV head counts must divide evenly across the group.
Check the [supported compile modes](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/attention_strategies_poc.md).
Recheck speed after changing sharding because communication and local work change.

## Diagnose before retuning

| Symptom                        | First check                                                                                                                             |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- |
| Every call is dense            | Inspect the resolved mode, global patch count, step count and role. Probe generation layer 0 on step 10 of a long non-transfer request. |
| Sparse plan, no sparse kernels | Check for cache hits, backend errors or fallback. Profile a cache miss and look for selection followed by sparse execution.             |
| Sparse kernels, no speedup     | Time selection plus execution against dense at the same shape. Check communication, graph breaks and time outside the transformer.      |
| Quality drops on short clips   | Check whether dense generation uses Sage. Compare against Flash with identical weights and seeds before changing sparsity.              |
| Unexpected transfer behavior   | Inspect the named schedule and the preset behind its dense layout. Check that the engine recognizes transfer mode.                      |
