# Context parallelism for packed Qwen3-VL

This extends [local packed training](reasoner_packed_training.md) from CP1 to
CP2 and CP4. It depends on that consumer, its loss normalization, preprocessing
contract and exact delivered-worker cursor. Publication / automatic preparation
is an independent extension.

## Shared CP interface

`models/context_parallel.py` owns the Ulysses forward/backward exchange,
router normalization, global next-token label shift, sequence ownership and
post-fusion embedding/position/mask slicing. `parallelize_vlm.apply_cp()` is the
single setup pass, called before activation checkpointing, compile and FSDP.
`HFModel.context_parallel_spec()` supplies explicit native decoder and attention
module references, the native position layout and supported input contract.
The shared implementation does not discover attention by class-name matching or
infer support for another model from its projection names.

A spec also names the one objective that consumes the shard-local outputs:
the native fused weighted CE, or an `external_objective` the caller computes
from them. The caller must score each local position against its
full-sequence next-token target and scale any trained loss so WORLD averaging
recovers the full-sequence objective; `apply_cp` cannot verify this. It
rejects a spec that declares neither objective or both.

For a native dense or MoE Qwen3-VL,
`model/reasoner/qwen3_vl/context_parallel.py::qwen3_vl_context_parallel_spec`
builds that binding; `HFModel.context_parallel_spec()` calls it with the fused
CE, and a caller that computes its own objective calls it with
`external_objective=True`. Such a caller forwards one unpadded sequence at a
time: `parallelism/vlm_context_parallel.py::shard_sequence` pads it to a
multiple of the CP degree and keeps the rank's slice, `SequenceShard.owned`
names the positions of a scoring window that the slice holds, and
`gather_window` (per-position values) or `gather_rows` (per-position objects)
reassembles the window across the CP group. Every rank of a CP group forwards
and backpropagates every sequence, including a rank that owns none of the
window: the attention exchange is a collective in both directions.

The batch policy preserves each integration's existing sharding stage:

| Integration                                      | Tokens and native positions                                      | Labels                             | Decoder input slicing                                                     |
| ------------------------------------------------ | ---------------------------------------------------------------- | ---------------------------------- | ------------------------------------------------------------------------- |
| Qwen3-VL text-only                               | Sliced during batch preparation                                  | Shifted globally, then sliced once | Already local; no decoder hook                                            |
| Qwen3-VL image/video, with multimodal CP enabled | Retained through native fusion                                   | Shifted globally, then sliced once | Existing post-fusion call; aligned mRoPE, visual masks and DeepStack rows |
| Signemo integration                              | Retained through native fusion, including text-only dummy vision | Shifted globally, then sliced once | Shared decoder pre-hook; native `packing_args` remain global              |

Qwen's fused embedding slice keeps its existing clone; the Signemo integration
keeps a contiguous slice. Native RoPE generation, attention kernels and fused-loss
precision remain with their integrations. Binding metadata adds no parameters or
checkpoint keys. Signemo requires its native packing integration from tracked change;
sharing the CP core alone does not make an arbitrary model eligible.

Packing and CP have different adapter boundaries. The shared pack planner,
loader, collator, conversation isolation metadata and weighted objective are
model-independent. A native forward adapter only translates that protocol into
the model's actual forward signature, fused-hidden output and RoPE convention.
For example, the exported Signemo top-level forward drops the shared boundary
kwargs, so its adapter must forward them as native `packing_args`; duplicating a
planner or loss implementation is unnecessary.

The API tests pin one label shift and one token slice, pass ordering, checkpoint
keys and model eligibility. They supplement the distributed CPU tests below.
Same-topology native GPU comparisons are required to qualify a refactor; these
contracts alone do not establish numerical identity of a full training run.

## Topology and data ownership

CP overlays the FSDP world: `dp_shard * dp_replicate == WORLD_SIZE`; do not
multiply the allocated GPU count by CP again. Each logical data rank is
`rank // CP`, so there are `WORLD_SIZE / CP` distinct packs per forward.
QKV and attention output use sequence/head all-to-all. The loader replicates a
pack within each CP group and delivers a new pack for every forward.

Every rank in a CP group must receive the same fully preprocessed pack before
sharding: token IDs, labels, conversation boundaries, positions and media. The
strict packed loader preserves this contract through deterministic reconstruction
and fail-on-error loading. A custom loader must preserve it too; equal lengths
alone are insufficient. The model does not compare per-step input checksums
across ranks. The distributed contract tests and recorded GPU input comparisons
verify their test inputs, rather than providing a runtime check for custom loaders.

The same complete conversation boundaries and native positions used by CP1
are retained. Labels shift on the full sequence before slicing, and each
conversation's valid-token count and objective weight are global across CP.
The configured MoE auxiliary objective uses its original grouping; changing
pack membership, CP or GAS can change that objective.

Image/video encoding and fusion occur before decoder sharding and are
replicated within each CP group. Native mRoPE positions, visual masks and
DeepStack features are sliced together, including shards with no visual tokens.
CP introduces no media resizing or temporal compression.

## Configure a launch

Fused weighted CE requires `liger-kernel` in the Python environment used by
training ranks. The qualified version is `0.7.0`. The
`cosmos-framework_v12.0.0.sqsh` image requires this package to be supplied separately;
include it when preparing the job environment or provide its installation on the
job's `PYTHONPATH`. Check the import in the same container and environment before
loading the model or checkpoint:

```python
from importlib.metadata import version

import liger_kernel
from liger_kernel.ops import fused_linear_cross_entropy

print(version("liger-kernel"), liger_kernel.__file__)
print(fused_linear_cross_entropy.LigerFusedLinearCrossEntropyFunction)
```

Prepare schedules for the intended logical DP, workers and CP, then apply these
overrides to the packed training preset:

```text
model.config.parallelism.context_parallel_shard_degree=4
model.config.policy.qwen3_vl_cp_multimodal=True
model.config.policy.attn_implementation=cosmos
model.config.policy.use_weighted_ce=True
model.config.policy.enable_fused_weighted_ce=True
model.config.policy.recompute_fused_weighted_ce=True
model.config.policy.normalize_weighted_ce_over_accumulation_window=True
model.config.compile.enabled=True
model.config.lbl.method=global
```

Keep the chosen weighted-CE exponent, GAS and auxiliary configuration identical
when comparing runs. Logical packs per optimizer update are
`(WORLD_SIZE / CP) * packs_per_batch * GAS`. FSDP reduction precision affects
numerical variability, and grouped-MM experts always sum each token's top-k outputs
in a fixed order in FP32; neither promises bitwise equivalence between different
topologies.

Both train and validation schedules must name the same CP/logical-DP topology.
As in CP1, the default `trainer.prefetch_validation=False` repeats the same fixed
prefix. Set `trainer.prefetch_validation=True` with a positive `max_val_iter` to
advance through the held-out schedule and checkpoint its independent `val`
cursor. Ranks within each CP group consume identical validation inputs; neither
mode advances the training cursor. Validation epochs wrap deterministically.

The CP model path handles validation sharding and loss in the same way as
training. Native checkpoint/validation ordering and cursor retention follow
[the CP1 validation contract](reasoner_packed_training.md#trainvalidation-contract),
including the changed chunk-to-step mapping after an advancing-mode resume.

CP requires native RoPE, zero attention dropout, supported head counts,
and no KV cache. Qwen3-VL audio fusion runs before the shared decoder CP slice.
The `VLMModel` training entrypoint supports native Qwen audio with fused weighted CE;
full audio inputs are retained until fusion, then decoder inputs are sliced once.
With compilation enabled, decoder attention exchanges shards via
the same traceable DTensor redistribution used by VFM CP; the eager path retains
its existing custom-autograd all-to-all. Validate CP=2/4 GPU loss parity and
collective ordering before relying on a new compiled training recipe.
The shared decoder also supports CP8 and CP16 for text GRPO, and CP up to 64. Query heads must divide evenly across ranks.
When a group has more ranks than KV heads, the exchange repeats each KV head across its contiguous group
of query heads. Autograd sums those contributions in backward. A CP group that already divides the KV
head count uses the original exchange directly.
The ordinary `VLMRecipeDataLoader` rejects CP>1: matching worker seeds cannot
coordinate rank-local decode failures. Use the strict packed Lance loader and
keep runtime pack drops disabled. Per-sample data-stat aggregation unsupported
under CP fails explicitly; throughput accounting deduplicates CP replicas.

## Shared fused weighted CE

For Qwen3-VL and Signemo with fused weighted CE enabled, the default backend is now
chunked, with a 4096-token projection tile. The tensor loss implementation and
model-side loss wrapper are shared. Native bindings provide hidden states and
the current gathered vocabulary weight through FusedWeightedCEModelSpec;
FSDP/CP normalization and all nine loss statistics stay in the common loss.
The result type is `FusedWeightedCEOutput`; training and evaluation consume
this shared interface. Direct callers of the tensor loss retain their existing
segmented default; the shared model adapter selects chunked explicitly.

HFModel configures this shared loss after native model preparation and before
parallelization. Qwen3-VL retains its validated position phases, and Signemo
retains native fusion, interleaved mRoPE and the projection input dtype. Prepared
Signemo boundaries are translated to
its native packing_args convention without repacking tokens. Signemo's complete
packed loader/CP integration still requires the native integrations in tracked change
and tracked change; a shared loss binding alone does not establish an additional CP
implementation.

Set model.config.policy.fused_weighted_ce_backend=segmented explicitly to retain
the previous scalar-Liger path. This is also the override for a comparison or
continuation that needs that previous arithmetic. Changing code defaults does
not rewrite running jobs; a later resume with the new defaults selects chunked
unless the saved/effective configuration explicitly selects segmented.
Startup logs identify the actual backend, and the policy fields remain in the
resolved experiment/W&B configuration.

Chunked forward computes losses only, projects supervised tokens, and recomputes
logits in backward with one FP32 local head-gradient accumulator. The
recompute_fused_weighted_ce and qwen3_vl_accumulate_head_grad_fp32 options only
control segmented; chunked does not change its recomputation or accumulation
behavior in response to them. The separate enable_fused_weighted_ce switch
remains opt-in, so recipes using logits loss retain that path.

## Packed head-gradient accumulation

When the segmented backend is selected, packed fused Qwen3-VL defaults to
`model.config.policy.qwen3_vl_accumulate_head_grad_fp32=True` at CP1, CP2 and CP4.
Each conversation still uses native BF16/FP16 Liger compute. Its output-layer
weight gradient is promoted before contributions from different conversations
are added, and the sum is cast once to the gathered weight dtype. This avoids
repeated BF16 rounding when a pack contains many conversations. Forward losses,
weighting and hidden gradients are unchanged at fixed inputs and weights.
Checkpoint parameter layouts are unchanged.

The conversations share one compute-weight allocation; the FP32 autograd
connection uses scalar storage in forward. The FP32 accumulator requires additional
storage during backward; measure overall peak memory and step time for the
intended model and topology. Set the option to `False` to reproduce the old accumulation
behavior. It does not affect logits loss, Qwen3.5, unpacked Qwen3-VL, validation
under `no_grad`, or a frozen output head. This precision correction alone does
not guarantee CP parity; the native training acceptance gate must pass.

## Recovery and backend qualification

Keep the full checkpoint, consumed receipt chain, preprocessing and topology
unchanged for exact resume. CP changes are new runs with newly qualified batch
membership, not elastic continuation of the same data cursor.

Native very-long attention still needs backend qualification. With NATTEN
0.21.6 Blackwell FMHA, one causal BF16 262,144-token conversation with 64 query
heads, 4 KV heads and head dimension 128 fails at CP1. CP4 changes the per-rank
query-head shape and avoids that particular offset boundary; this does not
qualify every long-context shape. Packs of shorter independent conversations
have different attention shapes. Finite outputs alone are insufficient.

The distributed CPU contract test exercises real Gloo CP2/CP4 collectives,
forward/backward exchange, global label boundaries, loss/gradient references,
router weighting and DeepStack ownership. It substitutes only the CUDA CE
kernel. Full GPU attention, FSDP, MoE and native long-context qualification must
be recorded separately for a production launch.

The shared CE forward and its binding protocol live next to `models/context_parallel.py`; native model differences supply callbacks to each protocol. Signemo CE is validated with its native FA2 path; full native Signemo CP and data-packing preparation remain separate integration work.
