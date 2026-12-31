# Expert parallelism

Set `model.config.parallelism.expert_parallel_shard_degree` to enable expert parallelism (EP). The default is 1. EP is supported in the MoT training pipeline, where both the understanding and generation MoE towers use the native routed-expert backend, and in the reasoner pipeline for its MoE decoders; the reasoner rejects EP for other model families.

EP divides the expert axis across contiguous rank groups. The independent expert FSDP mesh shards each expert's rows over `expert_data_parallel_shard_degree` ranks, by default `world_size / (ep × expert_data_parallel_replicate_degree)`, which is `world_size / ep` without expert replicas; that group size must divide dim 2 of every stacked expert weight (the hidden size for `gate_up_proj [E,2I,H]` and the expert intermediate size for `down_proj [E,H,I]`), which is checked before FSDP wraps the experts. For example, 24 ranks at EP4 leave a six-rank group, which divides I=1536 but not H=4096, so `gate_up_proj` cannot be sharded. Non-expert parameters retain the configured FSDP/HSDP layout, and context parallelism retains its existing layout. The EP degree must divide the world size and the number of experts. EP with FSDP requires PyTorch 2.12's per-parameter mesh support.

## Training

Use the framework entry `cosmos_framework.scripts.training.train` with `--config=cosmos_framework/configs/base/config.py`, the chosen `experiment` override and `model.config.parallelism.expert_parallel_shard_degree=<ep>`.

For the reasoner, use `--config=cosmos_framework/configs/base/reasoner/config.py` and the same parallelism override.

Expert parallelism requires each token to be routed to fewer experts than the model has (`num_experts_per_tok < num_experts`), whether or not the model is compiled; setup rejects every-expert routing.

`model.config.parallelism.expert_data_parallel_replicate_degree` adds expert replicas (HSDP for the experts), which bounds each expert all-gather to one replica on large jobs.

Selective activation checkpointing saves only the attention ops by default (`activation_checkpointing.save_ops_regex`), so the backward recompute repeats each MoE block's count and token all-to-alls. Adding `^all_to_all_single\.default$` to `save_ops_regex` keeps their outputs instead (the policy matches the op overload's `__name__`, `all_to_all_single.default`, not its qualified `_c10d_functional` name), as torchtitan does, at the memory cost of every MoE layer's dispatched and combined token rows; it is not the default because production EP64 runs have little memory headroom.

DION2 reconstructs complete expert matrices over the expert FSDP group for Newton–Schulz, including paired gate/up/down megabatches. Learning-rate scaling uses the logical matrix dimensions. Hyperball takes each expert's update and weight norms, and its radius, over the expert FSDP group, so it applies to row-sharded experts as to whole ones.

## Communication backends

`parallelism/strategies/ep_backends.py` provides HybridEP as an alternative to the default `all_to_all` transport. Select it in the parallelism config (`model.config.parallelism.*`):

| Setting                               | Meaning                                                                                                                                                                                           |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `expert_parallel_backend`             | `all_to_all` (default), `hybrid_ep` (DeepEP), or `cudnn_mok` (fused CuTe MoK)                                                                                                                     |
| `expert_parallel_max_tokens_per_rank` | Longest per-rank und or gen token stream one MoE call sees (after packing, CP sharding and padding). Required for `hybrid_ep` (>0) and `cudnn_mok` (>=512, multiple of 256); a longer call raises |
| `expert_parallel_num_sms`             | Communication SM budget: `null` keeps the HybridEP library default or uses 24 for MoK's forward, backward and recomputation kernels                                                               |
| `expert_parallel_sync_free`           | `True` (default): static buffers, no host sync per MoE call. `False`: buffers sized from each step's counts                                                                                       |
| `expert_parallel_capacity_factor`     | Sync-free `hybrid_ep` only: cap the receive capacity at this multiple of the balanced load; rows routed past it are dropped                                                                       |

Without a capacity factor HybridEP is dropless, so sync-free buffers are sized for the worst-case routing, `min(EP, num_experts / top_k)` times the balanced load (see `worst_case_imbalance`): 4x at EP4, 16x at EP16 and above for 128 experts with top-8. That suits small EP groups; for large ones set `expert_parallel_sync_free=False` or a capacity factor. Dispatches that dropped rows are counted on the device and logged by the `hybrid_ep_token_drops` callback (`moe_capacity/*` in W&B), a no-op without a capacity factor.

HybridEP hands the router scores to the local experts, which fuse them into the SwiGLU before `down_proj` as the native path does; with sync-free dispatch the same kernel stops at the routed rows, bounded on the device. An activation-checkpoint recompute dispatches again from its recomputed routing, like the forward: about 0.1–0.25 ms more per call (measured at EP4 with 17K tokens and hidden 4096 on GB200), and host-synced dispatch blocks the host again. The dispatch stays invisible to selective activation checkpointing. A rank whose experts receive no rows runs them on zero-row padding, so their weight gradients come out exactly zero rather than undefined.

`deep_ep` is imported lazily; the default `all_to_all` needs nothing installed. `cosmos-framework_v12.0.3` ships it. `parallelism/strategies/ep_backends_test.py` (unit parity, worst-case and empty routing, recompute, capacity) and `parallelism/strategies/ep_backends_mot_test.py` (MoT training parity) validate it, and `tools/moe/benchmark_ep_backends.py` times one MoE layer per backend, on one node or across nodes with `srun`. The HybridEP buffers hold the EP group's communicators, so they are released through `parallelism.context.register_pre_destroy_hook` before the trainer destroys the process group.

## CuTe MoK training

Use `model.config.parallelism.expert_parallel_backend=cudnn_mok` with
`expert_parallel_sync_free=True`, `expert_parallel_capacity_factor=null` and an
`expert_parallel_max_tokens_per_rank` of at least 512, divisible by 256. Choose
the longest per-rank understanding or generation stream after packing, CP
sharding and padding, round up to a multiple of 256, and enforce the 512 minimum.
The tested environment was the
existing `cosmos-framework_v12.0.3.sqsh` image with cuDNN frontend 1.34.0 and CUTLASS
DSL 4.8.1 cu13. The adapter expects these dependencies to be supplied by the
runtime environment; it does not provide a framework installation extra.

The adapter defaults to 24 communication SMs for forward, backward and backward
recomputation (cuDNN defaults are 40 forward and 28 backward). Set
`model.config.parallelism.expert_parallel_num_sms=32`, for example, to change
all three together. The library validates the SM count against the device and
kernel requirements. Different SM counts use separate cached plans.

`parallelism/strategies/cudnn_mok.py` adapts the public
`cudnn.moe_ep.cutemok` prepare/forward/backward operators. This experimental
backend fuses dispatch, BF16 SiLU expert computation and combine, including
backward. It leaves routing and shared experts on the existing framework path.
It does not use `moe.grouped_gemm` or the inference-only `moe.backend` setting.
The separate Cake MoK API is not used.

Every rank pads its local tokens to the configured budget (including empty ranks),
with masked inputs zeroed, scores zeroed and expert IDs set to -1. MoK therefore
sees the same token count on every rank without a host count exchange. A call
exceeding the budget raises; the budget must cover both towers after CP sharding.
The schedule capacity covers worst-case routing plus per-expert alignment; this
adapter does not intentionally drop tokens.

Supported devices are SM100/SM103, with EP groups of 4, 8, 16, 32 or 64 GPUs
sharing PyTorch symmetric memory and NVLink multicast access. The cuDNN prepare
step validates the hardware and symmetric-memory capabilities. This is not an
InfiniBand transport. Preparation JIT-compiles the kernels on first use. All
ranks must execute the same MoE calls in the same order and grad mode, as for
HybridEP. The adapter does not add a per-call collective agreement check.

Canonical expert parameters remain `gate_up_proj [E_local,2I,H]` and
`down_proj [E_local,H,I]`; no persistent packed weight copy or checkpoint format
change is introduced. Combined FC1 is passed to cuDNN directly. Autograd returns
input, score and weight gradients, while saved schedule/context tensors use
PyTorch saved-tensor hooks so activation checkpointing can recompute them. MoK
calls are opaque to `torch.compile` and selective-AC dispatch caching; surrounding
routing, attention and shared experts retain their existing compilation.

Plans share workspace across sequential layers of the same geometry and EP group.
Calls must use one stream order; concurrent use of one plan is unsupported. Plans
are released collectively, after CUDA synchronization, before process-group
teardown. With frozen experts and no differentiable inputs the call is forward
only, although the cached plan is prepared with backward capability.

CPU adapter checks are in `cudnn_mok_test.py`. The existing `ep_backends_test.py`
adds CuTe MoK output/gradient parity under uniform, masked/uneven, hot and cold
routing. `ep_backends_mot_test.py` adds the eager and compiled MoT training paths
with FSDP and full activation checkpointing. Run those GPU tests in v12.0.3:

```bash
torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly --L1 --GPU -q \
  cosmos_framework/parallelism/strategies/ep_backends_test.py \
  -k 'test_ep_backend_matches_full_expert_block and cudnn_mok and sync_free'
torchrun --standalone --nproc_per_node=4 -m pytest -p no:randomly --L1 --GPU -q \
  cosmos_framework/parallelism/strategies/ep_backends_mot_test.py -k cudnn_mok
```

These are qualification tests, not a claim of performance or full-run loss parity.

## Compilation and parameter names

Under EP a MoE block cannot be compiled whole, because the all-to-all dispatch and combine are not traceable. Each MoE call compiles as functions around them: the routing (`route_tokens`), the local experts (`ep_backends.local_experts`, shared by both transports) and the shared expert (`run_shared_expert`). The reasoner's MoE blocks name the same kind of functions in `_ep_compiled_regions`, for example Qwen3-VL-MoE its routing. The attention and RMSNorm modules, including attentions held in a `ModuleDict` or `ModuleList`, compile their forwards in place. No `OptimizedModule` wrapper enters the decoder block, so every parameter keeps its name, and the name-based optimizer policy (orthogonalization and weight-decay skip patterns, Hyperball, shared-expert splitting) selects the same parameters with and without EP.

## Collective invariant

Every rank of an EP group must run the same MoE calls, in the same order and the same grad mode: each MoE call issues all-to-alls over the group, which pair with whatever call the peers are in. Rank-local branches that skip a MoE block, forwards on a subset of ranks (for example a sampling callback on rank 0), and routed inputs that require grad on some ranks only would hang the group or exchange another layer's tokens. Each dispatch therefore exchanges a call tag (experts module, call count, grad mode) with the expert counts, and every rank of the group raises a `RuntimeError` naming the divergent ranks when the tags differ. The check rides on the existing count exchange and device-to-host copy, so only the `all_to_all` transport performs it; HybridEP has no such exchange, and the invariant holds for it unchecked.

## Inference

The framework CLI (`python -m cosmos_framework.inference`) and `run_inference`/`Inferencer` API accept `ep_size` (`--ep-size` on the CLI). For example, on four ranks, `cp_size=4`, `cfgp_size=1`, `ep_size=4`, or `cp_size=2`, `cfgp_size=2`, `ep_size=2`, keeps all expert collectives inside one inference replica.

EP must divide `cp_size`. EP groups are contiguous ranks and CP is the innermost overlay axis, so this keeps each EP group inside one CFG branch of one sample replica. EP groups cannot cross independent sample replicas, whose forward counts can differ, nor the two CFG branches: once guidance turns on, a branch whose text KV cache is already warm skips the understanding MoE while the other branch runs it, so a group spanning both would issue different expert collectives and hang. Automatic CP/CFG planning does not silently change the requested EP degree; incompatible resolved layouts are rejected. CUDA graphs are disabled for distributed EP inference.

When FSDP is enabled (`dp_shard_size > 1`, or CPU offload in a native config), EP currently requires a single inference replica: `cp_size * cfgp_size == world_size`. The expert FSDP mesh spans the whole world even when dense FSDP stays within each replica; different denoising step counts would hang its all-gathers. For example, eight ranks with CP2/CFG1/EP2/FSDP2 are rejected. Use a single replica, disable FSDP, or disable EP for that layout.

Published and native checkpoint loading use the target expert placements. Existing parameter names and the EP-disabled load path remain supported.

## Implementation and checks

- `parallelism/strategies/expert_parallel.py` owns expert placement and differentiable all-to-all dispatch/combine. Dispatch context belongs to each forward, including activation-checkpoint recomputation.
- `parallelism/strategies/ep_backends.py` owns the backend selection (`ExpertParallelBackendConfig`), the HybridEP transport, the local-experts compute both transports share, and the token-drop counters; `ep_backends_kernels.py` holds its Triton row kernels.
- `parallelism/strategies/mot.py` installs EP before context parallelism, activation checkpointing, compilation and FSDP. Expert and dense FSDP parameter groups share the decoder block's checkpoint boundary and average gradients over the full training world.
- `model/reasoner/parallelize.py` installs reasoner EP (`apply_ep`) before activation checkpointing, compilation and FSDP, with the same expert FSDP groups and full-world gradient averaging as MoT.
- `model/reasoner/qwen3_vl_moe/routed_experts` owns local routing and grouped expert GEMMs. EP weights routed outputs after the down projection, preserving the original EP numerical behavior.
- `trainer/optimization` owns DION2 row-shard updates. `checkpoint/formats` owns checkpoint placement; inference request and loading modules thread the public EP degree.

The CPU routing tests exercise real four-rank Gloo collectives, masked tokens, empty ranks, gradients and the call-tag check; they replace only the hardware-specific grouped GEMM/index kernels. The spawned CPU optimizer regression compares full row-sharded updates against unsharded updates. CUDA/NCCL tests additionally cover native kernels, FSDP gradient scaling, selective activation checkpointing, frozen experts and checkpoint placement; they require a compatible GPU environment.
