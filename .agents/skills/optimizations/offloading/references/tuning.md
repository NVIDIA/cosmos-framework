# How to implement and tune offload

## Estimate the cost

Let `R` and `G` be the reasoner and generator bytes staged per GPU, including streamed buffers.
Sum the bytes in each distinct host buffer at the precision used for the copy. Include quantization
scales and any higher-precision tensors that move with the blocks. Exclude weights that stay on the GPU.
If the runtime expands FP8 weights to BF16 before copying, count the BF16 bytes.

For one conditioning pass followed by `F` full generator passes, estimate host-to-device traffic
and exposed copy time separately.

| Mode       | Weight traffic     | Exposed copy time                                         |
| ---------- | ------------------ | --------------------------------------------------------- |
| Resident   | Zero after startup | No weight staging during inference                        |
| Component  | `R + G`            | Reasoner load + generator load                            |
| Layer-wise | `R + F × G`        | Reasoner waits + sum of waits across all generator passes |

The [35-pass example](../SKILL.md#estimate-memory-savings-and-transfer-overhead) assumes each stack
needs loading. If the reasoner is already resident, omit its component load. For layer-wise offloading,
count actual passes per GPU when guidance runs separate branches. For cache hits or partial passes,
sum the bytes actually copied. Account for prefetched blocks crossing request boundaries consistently.

For each block, estimate the next copy time as `bytes / measured host-to-device bandwidth`.
The exposed wait is roughly `max(0, next copy time − current block compute time)`. A 512 MiB copy at
32 GiB/s takes 15.6 ms. With 6 ms of compute, that boundary alone costs about 9.6 ms per pass, or
0.34 s across 35 passes. With 20 ms of compute, the copy can finish before it is needed.

The break-even average wait per generator pass is approximately
`(reasoner load + generator load − layer-wise reasoner waits) / F`.
In the example, `(250 + 250 − 40) / 35 ≈ 13.1 ms`. Above that, prefer component offloading if it fits. With full overlap, layer-wise offloading can save VRAM with little latency cost.
Check end-to-end time too. Startup, synchronization and contention for bandwidth can still matter.

## How vLLM-Omni moves weights

The [Cosmos3 transformer](https://github.com/vllm-project/vllm-omni/blob/4e85983a57ab498481201566881de168e60af386/vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py#L1845-L1850)
defines exactly two model-wise offload groups, reasoner (`language_model.layers`) and generator
(`gen_layers`). The [component switch](https://github.com/vllm-project/vllm-omni/blob/4e85983a57ab498481201566881de168e60af386/vllm_omni/diffusion/models/cosmos3/transformer_cosmos3.py#L1934-L1952)
returns immediately when the requested group is already active. Conditioning K/V survives the switch.
Budget separately for embeddings, heads and other tensors outside these groups.

**Layer-wise offloading.** Each stack has an independent ring of [block hooks](https://github.com/vllm-project/vllm-omni/blob/0f4942faead2873238c02f97fd2f8e19a2ee07fb/vllm_omni/diffusion/offloader/layerwise_backend.py).
Group CPU weights and buffers by dtype, retain shape and offset metadata and stage the first block.
The current block waits for its copy. A separate stream stages the next block while computation proceeds.
Hooks bind storage views without replacing parameter objects, then release device storage when safe.
The final block prefetches block zero for the next pass. If a cache hit skips a prefetch hook,
the next block may need a synchronous copy. Immutable host weights avoid a reverse weight copy.

Budget for the current and prefetched blocks, other resident modules, pinned memory, activations, caches,
workspaces and VAE decode. Summing two average block sizes underestimates the peak. Inspect the largest
adjacent pair and any inactive stack's staged weights. Core vLLM uses a different [static pool](reasoner.md).

## Practical decisions

- Video can give transfers more time to overlap, yet larger activations leave less room for resident weights.
  Try component offloading first when each stack fits. Switch to layer-wise offloading if memory or latency warrants it.
- Recheck after speeding up attention. Faster compute shrinks the window available for prefetch.
  Profile again at the target resolution and batch size.
- Cold loading and steady-state peaks differ. A single loading thread limits checkpoint staging at startup.
  Per-step copies read CPU memory without reopening the checkpoint.
  Check host limits and pinned allocations before interpreting a killed process as GPU exhaustion.
- On unified-memory systems, CPU and GPU allocations draw from shared capacity. Do not add their reported
  totals as independent pools or apply the discrete-GPU floors unchanged.

## Adapt to a new checkpoint or pipeline

1. Trace which modules execute once, which repeat and which share parameters. Keep shared state resident
   until its final consumer. Preserve conditional and unconditional K/V when switching phases.
2. For a component port, implement explicit activation boundaries around the two phases. If the model
   interleaves them every step, estimate the extra traffic before adopting the same split.
3. For a layer port, declare streamable block containers in execution order. See
   [block discovery](https://github.com/vllm-project/vllm-omni/blob/0f4942faead2873238c02f97fd2f8e19a2ee07fb/vllm_omni/diffusion/offloader/block_discovery.py).
   Include buffers, quantization scales and packed storage. Preserve aliases and strides. Check the first
   block after a skipped layer, a cache hit, a shape change and a second request.
4. Confirm copy events precede consumers and storage survives all dependent streams. Compare against a resident
   reference before enabling graph capture or distributed execution. Native Framework has separate
   [component](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/cosmos_framework/inference/optimization/component_offloading.py)
   and [layerwise](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/cosmos_framework/inference/optimization/layerwise_offloading.py)
   implementations. Do not assume their CUDA graph settings carry over to Omni.

## Verify the result

Run resident, component and layer sequentially on the same physical GPU where the reference fits.
Keep precision, seed, guidance, resolution, steps, compilation, guardrails and cache settings fixed.
Exclude one warmup and report three runs, median and range. Record cold load separately. If resident
fails, report the failure and compare feasible modes without claiming a speedup over an absent baseline.

Check raw outputs before encoding. If hashes differ, report maximum absolute error and RMSE, repeat
the resident run to estimate baseline variation and inspect task quality. Compiled FP8 output can vary
across fresh processes. For Transfer, compare conditioning fidelity. For chat, compare deterministic token IDs.

| Symptom              | Diagnostic and next step                                                                                                                                                                                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Mode appears ignored | Check the [Framework startup log](../SKILL.md#oss-nim-recipe) or run the [packaged NIM profile inspector](generator.md#test-a-packaged-nim). In Omni logs look for `Cosmos3 component-level CPU offload enabled` or `Layer-wise offloading enabled on`. Check the block count. |
| Startup killed       | Inspect cgroup memory events, host free memory and locked-memory limits. Reduce concurrent loading and recheck peak host usage.                                                                                                                                                |
| OOM after denoising  | Identify decode in the trace. Try supported VAE tiling and compare peak memory and seams.                                                                                                                                                                                      |
| Layer-wise slowdown  | Trace host-to-device copies alongside compute. Look for gaps before blocks on successive steps. Include reasoner waits and compare with both component loads.                                                                                                                  |
| Unexpected drift     | Compare a single block before and after rematerialization, including scales, buffers and the first block after wraparound.                                                                                                                                                     |
