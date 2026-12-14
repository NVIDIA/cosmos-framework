# Cosmos routed-expert adapters

`MoEExperts` preserves the parameter names used by Qwen and Cosmos. Expert weights are stored
output-dimension first, `gate_up_proj [E,2I,D]` (gate rows, then up rows) and
`down_proj [E,D,I]`, so fused kernels (e.g. Dist-MoE, DeepGEMM) use them without
copies and `torch._grouped_mm` reads them as transposed views. Optimizer state and
new checkpoints use the same layout. Hugging Face checkpoints and older DCP
checkpoints hold the transposed `[E,D,2I]` / `[E,I,D]` layout; the loaders detect it
by shape and transpose on load, and HF export transposes back (see `expert_layout.py`).
It consumes existing top-k IDs, differentiable combine scores, real-token expert
counts, and an optional padding mask. Routing, shared experts, norms, residuals,
and load-balancing metadata stay in the model.
Real-token top-k IDs must be distinct. Masked IDs may be invalid; accelerated
execution replaces them with distinct valid IDs and zero combine weights.

Native PyTorch is the default. Training, activation recomputation, and eval with
gradients use native autograd. Native uses the existing grouped-MM implementation
on CUDA half/BF16 tensors and a portable reference on CPU/other dtypes. Sonic is
not included.

The native grouped-MM implementation and its Triton padding kernel live in
`native.py` and `native_kernels.py`. `NativeMoEExperts` owns the common parameter
setup, initialization, and grouped-MM methods. The adapter and the config-based
Qwen wrapper extend this class; the old kernel imports remain compatibility exports.
The separate Qwen naive implementation remains an independent reference.

## Selecting inference kernels

```python
from projects.cosmos3.cosmos3.models.moe.interface import (
    MoEBackendConfig,
    configure_moe,
    prepare_moe,
)

model.eval()
configure_moe(model, MoEBackendConfig(backend="flash_infer_cutedsl"))
selected = prepare_moe(model, num_tokens=540)
# Compile/capture after preparation, then execute under torch.no_grad() or inference_mode().
```

For construction through Cosmos's Qwen factory, set `moe_backend`
and `moe_precision` on the text config. MoT exposes these through
`text_config_overrides`. Defaults are `native` and `bf16`.
`configure_moe` can also be applied separately to understanding/generation towers.
When towers have different token counts, pass `prepare_moe` a mapping from every
expert module's name (as returned by `named_modules`) to its token count.

| Backend               | Precision             | Scope                                                          |
| --------------------- | --------------------- | -------------------------------------------------------------- |
| `native`              | Native tensor dtype   | Training and inference                                         |
| `deep_gemm`           | BF16                  | Local SM10x inference                                          |
| `flash_infer_cutedsl` | BF16                  | Local SM100 inference; `MEGA_NO_DIST=1` required before import |
| `flash_infer_cutlass` | BF16 / explicit NVFP4 | Architectures supported by the installed pinned backend        |
| `auto`                | BF16                  | DeepGEMM, CuTeDSL, CUTLASS, then native                        |

`auto` is a deterministic compatibility preference, not a claim of the fastest
kernel for every shape. Only known incompatibilities and missing imports cause
fallback; kernel execution failures remain visible. Explicit incompatible
selections raise `BackendUnavailable`. Inspect `selected_backend`,
`fallback_reason`, or the mapping returned by `prepare_moe`.

The adapters use the APIs benchmarked at DeepGEMM `2.8.0+78b6900` and FlashInfer
`0.7.0+a31c725`. Dependencies are optional and loaded only when preparing that
backend. No distributed process group is created by the adapters. DTensor weights
are unsupported by accelerated preparation; `auto` retains native execution.
Native training continues to support the existing FSDP path.

## Preparation and lifetime

Each layer owns packed weights separately from its exact-shape workspace. Eager
inference prepares on first use. Token-count changes release and rebuild only the
workspace and launch state, retaining the packed weights. Parameter edits or
replacement invalidate both. Loading weights, moving/casting the module,
switching train/eval mode, or reconfiguring the backend also clears both caches. Parameters and optimizer
state stay canonical; derived buffers are absent from the state dict.

Prepare explicitly after loading/sharding and before `torch.compile` or CUDA
graph capture. Compiled inference assumes immutable weights: re-prepare after
direct in-place edits, and discard/recapture old graphs. Prepare a new shape
before compiling it. Parameters created inside `torch.inference_mode()` have no
version counters: eager shape changes still reuse their packed weights, but an
explicit `prepare()` always repacks them to preserve refresh-after-edit behavior.
Keep the module alive through graph replays. A workspace
supports serial execution; concurrent streams/requests need separate instances.
Call each expert's `close()` or `configure_moe(model, MoEBackendConfig())` to
release prepared resources after execution finishes.

NVFP4 is explicitly opt-in. Runtime/replay checks do not establish model quality
or BF16 numerical equivalence. The BF16 correctness checks compare isolated
routed outputs so residuals cannot hide expert errors.

## Validation

`interface_test.py` checks the portable contract. `adapter_gpu_test.py` is opt-in
with `COSMOS_MOE_GPU_TEST=1`, `MEGA_NO_DIST=1`, and the pinned B200 environment.
It covers Super/Ultra expert dimensions, uniform/skewed routes, top-k overrides,
masked/non-finite padding, fullgraph compilation, changed-input graph replay,
state loading, native training/optimizer/checkpointing, one-rank FSDP, and actual
MoT forward passes through both towers. Model tests use production dimensions
at one-layer depth with synthetic weights; they do not qualify a complete
pretrained model, generation quality, or multi-rank accelerated execution.

`benchmarks/validate_moe_model.py` additionally runs the full 48-layer Super VFM
with random weights, both towers, all 128 experts per layer, and the full
vocabulary. It compares the adapter's native path against the legacy Qwen entry
point exactly with deterministic reductions, checks every accelerated expert against native,
and exercises packed single/multiple-sample inputs and autoregressive decoding.

```bash
python -m projects.cosmos3.cosmos3.benchmarks.validate_moe_model --mode inference
torchrun --standalone --nproc_per_node=2 -m \
  projects.cosmos3.cosmos3.benchmarks.validate_moe_model --mode training
# Add --compile to the training command to exercise the production compiler pass.
```

The training check uses production FSDP2 and full activation checkpointing with
the understanding tower frozen. Every backend selection must fall back to native
for backward and AdamW updates. It also verifies a distributed checkpoint round
trip for one complete decoder layer and native/auto inference after training.
Packed attention requires the repository's NATTEN dependency.

The full-model inference check releases packed expert buffers after each layer
to fit on one B200; timings include preparation and numerical checks. Training
uses two B200s. Inputs start at synthetic text IDs and VAE latents. These checks
do not qualify pretrained generation quality, a tokenizer/VAE pipeline, full-depth
Ultra, or persistent accelerated buffers under FSDP/CUDA graph capture.

Existing benchmark custom-op tests import these model implementations through
compatibility modules in `benchmarks/`.

On 2026-10-02, the combined B200 validation passed **116 tests**: 16 portable
adapter tests, 55 GPU adapter/model cases, 2 existing benchmark custom-op tests,
and 43 existing Qwen routing/shared-expert regressions. Ruff/pre-commit and
Pyrefly 0.39.2 passed on the affected files. BF16 expert comparisons required
relative L2 error below 2% and elementwise `atol=0.03125, rtol=0.03` against native.

From the repository root in the pinned environment:

```bash
COSMOS_MOE_GPU_TEST=1 MEGA_NO_DIST=1 python -m pytest -q \
    --confcutdir=projects/cosmos3/cosmos3 \
    projects/cosmos3/cosmos3/models/moe/interface_test.py \
    projects/cosmos3/cosmos3/models/moe/adapter_gpu_test.py
```

## Persistent full-model inference benchmark

`benchmarks/benchmark_moe_model.py` measures full-depth Super (48 layers) and
Ultra (94 layers), retaining every active layer's packed weights and workspace
through warmup and measurement. It uses random BF16 weights, a real native text
prefill, and cached-text denoising forwards. Inactive understanding MLPs move to
CPU after prefill. Each decoder has independent weights; multiple GPUs execute
consecutive groups of layers serially, with transfers included in latency.
There is no overlapped pipeline, tensor parallelism, or expert parallelism.

```bash
MEGA_NO_DIST=1 COSMOS_ATTN_BACKENDS=natten python -m \
  projects.cosmos3.cosmos3.benchmarks.benchmark_moe_model \
  --model super --devices 1 --output build/moe_adapter/super_memory.json
MEGA_NO_DIST=1 COSMOS_ATTN_BACKENDS=natten python -m \
  projects.cosmos3.cosmos3.benchmarks.benchmark_moe_model \
  --model ultra --devices 8 --output build/moe_adapter/ultra_memory.json
# On H200, use --backends native flash_infer_cutlass and enough GPUs for the weights.
# --tokens accepts 540, 3510, and 8280 visual-token grids; native always runs first.
```

The JSON report includes synchronized latency samples and per-GPU memory in GiB:
resident allocations before/after preparation, preparation peak allocated/reserved
memory, and warm-forward peak allocated/reserved memory. These peaks use the
PyTorch allocator. A separate device-used snapshot after warmup includes allocations
outside PyTorch; it is not a device-wide peak. Numerical audits and preparation
are excluded from warm latency and memory peaks. All active expert preparations
must remain unchanged across timing, and every expert is checked against native.

Default measurements use five warmups and three repetitions of 20 forwards.
The benchmark excludes the tokenizer, VAE, CFG, and diffusion sampling loop;
random initialization does not validate pretrained generation quality. Backend
autotuning is not enabled by this script; any externally loaded tuning cache
must be documented with the results. GPU capacity must cover the canonical
weights, packed copies, preparation temporaries, and active workspaces together.
