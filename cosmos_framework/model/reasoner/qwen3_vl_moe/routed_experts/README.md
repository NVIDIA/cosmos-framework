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

Cosmos grouped-MM experts default to native PyTorch. Hopper BF16 pull-style
MegaMoE is an explicit opt-in for supported SM90 inference; `auto` never selects it. Training,
activation recomputation, and eval with gradients use native autograd. Native uses the existing grouped-MM implementation
on CUDA half/BF16 tensors and a portable reference on CPU/other dtypes. Sonic is
not included.

The native grouped-MM implementation and its Triton padding kernel live in
`native.py` and `native_kernels.py`. `NativeMoEExperts` owns the common parameter
setup, initialization, and forward. The adapter and the config-based Qwen wrapper
extend this class; the old kernel imports remain compatibility exports.

Grouped MM keeps the routing scores in FP32 and applies them to the gated activation
in FP32, rounded once: SiLU through a weighted SwiGLU with a one-pass Triton backward,
any other activation through a slower generic path. Each token's top-k expert outputs,
and in backward its top-k input gradients, are summed in a fixed order in FP32, so two
runs agree bitwise. `native.naive` is the portable reference for CPU, other dtypes and
empty inputs.

`interface.py` holds the common adapter (`MoEExperts`) and its cache lifecycle.
Configuration, compatibility errors and the backend-neutral preparation protocols
live in `contracts.py`. `backends.py` owns
hardware selection and lazy backend construction. Weight layouts, workspaces,
and kernel calls remain in their backend implementation modules.

## Native grouped GEMM

`model.config.moe.grouped_gemm` (`MoEConfig`, in both the reasoner and generator
pipeline configs) selects the grouped GEMM the native experts run, in training and in
inference whenever the native path runs (MoE backend `"native"`, or a fallback to it):
`"torch"` (default, `torch._grouped_mm`) or `"quack_dynamic"` (`quack_grouped_mm.py`,
quack CuTe-DSL kernels with a dynamic tile scheduler, forward, dgrad and wgrad).
Like the inference backend, the choice is part of each expert's `MoEBackendConfig`
(`grouped_gemm`). The training pipelines and the inference loaders apply it to their own
model with `interface.configure_moe_grouped_gemm` before compiling, and an explicit
inference `moe_backend` keeps it. Where quack cannot run (not SM100, or quack-kernels
missing), training and inference keep `torch._grouped_mm` with a warning, so a config
that selects quack still runs on, for example, Hopper.
On SM100 `torch._grouped_mm` assigns tiles statically to one CTA per SM, so any other
resident kernel (FSDP's NCCL all-gather or reduce-scatter in training) makes it
1.4-1.7x slower; the dynamic scheduler loses only the SMs that are taken. Settings are
pinned, one per GEMM kind (never autotuned in training: routed row counts change every batch)
and, matching what `torch._grouped_mm` already does, the weight gradient is written in the
weights' output-first layout, so autograd takes it without a copy. Each process compiles the
kernels once, in memory, on the first step (3-4 s on GB300). quack's on-disk kernel cache
(`QUACK_CACHE_DIR`) is turned off, so a kernel compiled by other code or with other settings is
never loaded.

## Selecting inference kernels

```python
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import MoEBackendConfig
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.interface import configure_moe, prepare_moe

model.eval()
configure_moe(model, MoEBackendConfig(backend="flash_infer_cutedsl"))
selected = prepare_moe(model, num_tokens=540)
# Compile/capture after preparation, then execute under torch.no_grad() or inference_mode().
```

For construction through Cosmos's Qwen factory, set `moe_backend`
and `moe_precision` on the text config. MoT exposes these through
`text_config_overrides`. Construction defaults to `native` and `bf16` on every
device and never queries the GPU, so training processes are unaffected; the
low-level `MoEBackendConfig()` default is also `native`.

Inference chooses the backend at load time with `--moe-backend` (`InferenceArgs`,
`run_inference`, `Inferencer`, `load_mot_network(..., moe_backend=...)` for published
(Diffusers) checkpoints, or `load_model_from_checkpoint(..., moe_backend=...)` for
training (DCP) checkpoints):

- unset: keep the configured backend (`native` by default);
- `native`: force native execution for every routed expert;
- `flash_infer_hopper_mega_moe`: require Hopper MegaMoE; loading raises instead of
  falling back.
Both loaders write canonical rows, then call `reconfigure_moe_backend`; each Hopper
expert permutes its rank-local shard in place before the model is returned, so
forward never repacks.
Both explicit choices run BF16, so they also reset NVFP4 experts to BF16 precision
(weights are stored canonically; only quantized packing quantizes them).
`configure_moe` can also be applied separately to understanding/generation towers.
When towers have different token counts, pass `prepare_moe` a mapping from every
expert module's name (as returned by `named_modules`) to its token count.

| Backend                       | Precision             | Scope                                                                    |
| ----------------------------- | --------------------- | ------------------------------------------------------------------------ |
| `native`                      | Native tensor dtype   | Training and inference                                                   |
| `deep_gemm`                   | BF16                  | Local SM10x inference                                                    |
| `flash_infer_cutedsl`         | BF16                  | Local SM100 inference; `MEGA_NO_DIST=1` required before import           |
| `flash_infer_cutlass`         | BF16 / explicit NVFP4 | Architectures supported by the installed pinned backend                  |
| `flash_infer_hopper_mega_moe` | BF16                  | SM90 inference loaders only (`--moe-backend`); `MEGA_NO_DIST=1` required |
| `auto`                        | BF16                  | DeepGEMM, CuTeDSL, CUTLASS, then native (never Hopper MegaMoE)           |

`auto` is a deterministic compatibility preference, not a claim of the fastest
kernel for every shape. DeepGEMM Mega and CuTeDSL Mega are SM100-only, so `auto`
skips them on SM90. Only known incompatibilities and missing imports cause
fallback; kernel execution failures remain visible. Explicit incompatible
selections raise `BackendUnavailable`. Inspect `selected_backend`,
`fallback_reason`, or the mapping returned by `prepare_moe`.

The adapters use the APIs benchmarked at DeepGEMM `2.8.0+78b6900` and FlashInfer
`0.7.0+a31c725`. Dependencies are optional and loaded only when preparing that
backend. Hopper uses the separately qualified FlashInfer revision
`0e44b0ef80f6ecdf3052143862b786cf5be49045`, CUTLASS DSL 4.8.0 and TVM FFI
0.1.11. No distributed process group is created by the adapters. Ordinary
accelerated preparation does not accept DTensors. Hopper instead has the loader
reorder FSDP-owned shards into the kernel's row order, as described below. Other
backends keep their existing paths. Native training continues to support FSDP.

## Hopper inference and FSDP

Output-first storage is already the kernel's K-major layout, so `down_proj [E,D,I]`
is used as stored; only `gate_up_proj [E,2I,D]` needs a different row order, from
gate rows then up rows into eight-row `[gate8,up8]` groups (`interleave_gate_up` in
`flash_infer_hopper.py`). The loaders put that order in place once, after loading, so no
separate preparation step or FSDP override is needed. Both `load_mot_network`
(Diffusers) and `load_model_from_checkpoint` (DCP) call one function,
`reconfigure_moe_backend` (`inference/loading/mot.py`), after loading canonical
weights. It hands the chosen backend to every expert's
`MoEExperts.reconfigure_moe_backend`, which records it and, for eval-mode experts
with the explicit Hopper backend, delegates to
`flash_infer_hopper.reorder_loaded_experts`:

1. It checks the absence of expert parallelism, SiLU, expert-dimension-only
   sharding, the optional dependencies, the offline tuning cache and the absence of
   CUDA graphs, raising rather than falling back. Expert parallelism also shards on
   dim 0 but keeps shards local through forward and dispatches tokens between ranks,
   so its experts always stay canonical.
2. It permutes the experts' local `gate_up_proj` shard in place, without
   communication or a retained copy. The reordering stays within each expert, so it
   commutes with expert-dimension FSDP/HSDP sharding. Experts of equal geometry
   share one `HopperRuntime` (`flash_infer_hopper.shared_runtime`).

FSDP then all-gathers the already reordered rows, and forward creates transposed
views of the current gathered weights without packing or retaining weight pointers.
If repacking happened in forward instead, every FSDP gather would refresh the
weights and force a new copy of `gate_up_proj` per layer per forward.
Workspaces are shared across equal expert geometries, with three exact token
shapes retained for conditional/unconditional text and generation. A fourth
shape evicts the least recently used workspace before allocation.

There is no other route to the kernel: an expert configured for Hopper MegaMoE
that the loader did not reorder (another loader, or tools that call `prepare_moe`)
raises `BackendUnavailable` instead of building a reordered copy.

Install the FlashInfer revision listed above, `nvidia-cutlass-dsl==4.8.0` with
its matching `libs-*` packages, and `apache-tvm-ffi==0.1.11` in the inference
environment. They are not declared as a package extra: no FlashInfer release yet
ships the SM90 BF16 MegaMoE frontend (`flashinfer-python` 0.7.2.post1 lacks
`moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/shim/hopper_bf16.py`), so
pinning a released version would install a build that cannot run this backend.
Declare them once a release includes it. Without them, selecting Hopper raises
at load time. Set `MEGA_NO_DIST=1` before importing FlashInfer; without it,
selecting Hopper also raises.
Set `FLASHINFER_MOE_EP_KNOB_CACHE` to a persistent offline tuning-cache file.
There is no tuning sweep in a forward: cached knobs are used when present,
otherwise the upstream heuristic applies.
Matching cache entries are checked across token buckets before any weights are
reordered; an unsupported contract raises before reordering. Keep the offline cache fixed for the
lifetime of a loaded model.

All backends retain the original routing-count cast-after-expansion expressions.
An affected TorchInductor graph generated out-of-bounds routing-count accesses;
casting before mask expansion avoided that code generation. The workaround is
deferred, and its trigger conditions across shapes and compiler versions remain
unverified.

CUDA graphs and concurrent calls on the shared runtime are unsupported.
Hopper selection raises for incompatible layouts, dependencies, or CUDA graphs
rather than falling back. The opt-in FA4
runtime keeps its older DSL and automatically uses native MoE. Backend execution
failures remain visible.

Reordered experts are inference-only: inference never trains, saves or reloads
them, so there is no inverse permutation. A forward in training mode, with
gradients, or after a backend or precision change raises rather than run the
kernel-ordered rows through native code. Moving and casting keep the row order;
`init_weights` writes canonical values and clears it.

Hopper CPU checks live in `flash_infer_hopper_test.py`; GPU checks (single-GPU and
four-rank FSDP/HSDP) live in `flash_infer_hopper_gpu_test.py`. CUTLASS grouped GEMM and the Hopper pull-style kernel
are separate backend selections.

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
    cosmos_framework/model/reasoner/qwen3_vl_moe/routed_experts/interface_test.py \
    cosmos_framework/model/reasoner/qwen3_vl_moe/routed_experts/adapter_gpu_test.py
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
