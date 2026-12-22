# cuDNN FlexAttention for multiview training

Select the backend in the experiment config:

```python
model.config.joint_attn_implementation = "multiview"
model.config.multiview_attention.backend = "flex_cudnn"
```

The equivalent Hydra override is
`model.config.multiview_attention.backend=flex_cudnn` for an existing multiview
experiment. `COSMOS_ATTN_BACKENDS` still controls ordinary attention calls such as UND
self-attention; it does not select this masked GEN backend. `auto` keeps its
existing preference order.

For the v12.0.0 container, install these versions in the Python environment used
by training, then start a fresh Python process:

```bash
python -m pip install --upgrade \
    'nvidia-cudnn-frontend==1.32.0' \
    'nvidia-cutlass-dsl==4.8.1'
```

Allow pip to install the matching CUTLASS DSL library packages. The tested
container's cuDNN runtime 9.23.0 does not need upgrading. This path uses the
frontend's experimental CuTeDSL FlexAttention implementation. It requires CUDA
on SM90/SM100/SM103 and BF16 or FP16 inputs. Frontend 1.32.0 with CUTLASS DSL 4.8.1
was tested on GB200; the adapter reports missing dependencies when selected and
does not import them for other backends.

The shared multiview `mask_mod` in `flex_mask.py` defines visibility. That module
also builds PyTorch BlockMasks and converts metadata runs into cuDNN key
intervals, including sample isolation,
caption scope, controls, cross-view time bounds, first-frame anchors, and padding.
GEN queries attend fused `[UND | GEN]` keys in one softmax. KV stays in its existing
packed order; cross-view windows do not gather or duplicate KV. The UND/GEN
concatenation and native mask-plan storage still consume memory. Endpoint storage
is `4 * number_of_endpoints * number_of_GEN_tokens` bytes, and native forward and
backward schedules add further memory.

Plans are constructed once per batch outside the decoder, shared across its
layers, and released when batch metadata and saved autograd state are released.
Post-Ulysses head counts include GEN KV-head expansion. Native operators support
`torch.compile(fullgraph=True)` and first-order backward, including full and
selective activation checkpointing. Native calls are excluded from automatic
CUDA-graph capture, including `mode="reduce-overhead"`, so changing a batch's plan
cannot replay stale pointers. The default selective-checkpoint regex list
includes `flex_cudnn_fwd`; a custom regex list must include that name to save the
GEN attention output. Use `save_only_marked_ops=False` to save this unmarked fused
call. A manually captured CUDA graph must retain its plan for the lifetime of
the graph and be recaptured for a different mask.

This implements the existing Flex multiview scope: maskless-only cross-view action
flags and geometry encodings retain their existing errors. Like the other multiview
Flex backends, this backend requires
`attention_io_layout="sequence_sharded"`, which uses Ulysses when context parallelism
is enabled. Context parallelism may be disabled. Replicated attention I/O is rejected
before parallelization setup. An arbitrary user-defined PyTorch `mask_mod` or
`score_mod` is not accepted by this adapter.

## Causal teacher-forcing replay

`teacher_forcing_kv_implementation="multiview_flex_kv"` selects multiview replay:
teacher-forcing replay and the multiview KV-cache attention of rolling, AR,
transfer-AR and persistent joint caches. Saved and published configs may name it
`multiview_maskless_kv`, its former name; loading maps that name to
`multiview_flex_kv`. There is one replay implementation, with the same
visibility on every Flex backend. The gapped FlashAttention-4 maskless replay
and the earlier frame-index Flex replay mask have both been removed.

`model/mot/causal/cudnn_replay.py` evaluates one replay predicate: the shared
role and causality rule intersected with the union of the same-view, decomposed
cross-view (same camera-anchored instant, or a past capture-time window) and
caption partitions. The original maskless partition excludes control tokens
from cross-view attention. In full two-pass TF with a physical time window,
`controls_read_strict_past_clean_rgb` lets controls read visible clean targets
from strictly earlier chunks within that window. This applies even when a pack
contains no radar. Setting `radar_visible_cameras=null` removes only the physical
camera restriction. Other views cannot read control keys.
Every visible key is counted once. The predicate is evaluated per
metadata run for the cuDNN key intervals over the global
`[UND | GEN | clean memory]` stream and for block classification, and per token
in the PyTorch FlexAttention `mask_mod`. That `mask_mod` captures only
stream-length tensors, so FlashAttention-4 accepts it under dynamic shapes.

The removed maskless implementation merged the partitions by log-sum-exp and,
unless `deduplicate_cross_view=True`, counted same-view keys that also matched
the cross-view rule twice. That flag has been removed. When a saved config is
loaded, `upgrade_saved_replay_policy` checks the original selector before
mapping aliases. A decomposed `multiview_maskless_kv` snapshot must explicitly
set the flag to `true`. An omitted flag defaulted to `false`, which would change
the weighting on reload. Old Flex snapshots and other scopes ignore the flag. Replay also refuses
`multiview_attention.mask.cross_view.attends_first_frame=True`, which its
predicate does not implement (neither did the maskless replay), and the
cross-view action rules.

`resolve_replay_backend` picks the replay backend when the network is built, for
training and for Hugging Face inference loading alike. An explicit `flex_triton`
or `flex_flash` is kept, and an explicit `flex_cudnn` must have kernels on the
device. Any other `multiview_attention.backend` (`auto`, or `maskless`, which
published Sim-Auto configs name) takes cuDNN Flex on SM90, SM100 and SM103
when the optional dependencies are available. Missing or incompatible packages
select Triton at construction time, as does other CUDA hardware from SM80.
An explicit cuDNN request still fails if dependencies are missing. Kernel
execution errors always propagate. Weight conversion and export construct with Triton geometry and never run
attention. The network skips the base bidirectional plan for replay packs and
builds one replay plan per pack in its language-model pre-hook: a cuDNN plan with
post-Ulysses head counts on `flex_cudnn`, or a block mask on `flex_triton` or
`flex_flash`. The post-saturation static-compile mode requires `flex_cudnn`; use
`--ar-post-saturation-mode default` on the other backends. Replay supports the
`same_view`, `decomposed` and `all_views` scopes on every backend. The loader
selects the backend for the device requested for inference.

The block-mask backends run inside the compiled decoder layers
(`fullgraph=True`, `dynamic=compile_dynamic`) with either
`trainer.compile_config.use_duck_shape` setting. `flex_attention` compares the
mask's block size with its `FlexBackend`'s only in eager mode: under dynamic
compilation the backend's block size is a symbol of its own, and that comparison
let Inductor return an unbound symbol to the backward pass
(`NameError: name 's..' is not defined`). Compiled callers build the mask and
take the backend together, outside the layers.

On one GB200 (BF16, head dimension 128, 7 cameras, 480p, eight or 16 latent
frames per camera, controls, `frames_per_chunk=4`, decomposed scope with
deduplicated cross view), the per-pack plan build took 4–8 ms (60 ms at 16
frames) for both implementations:

| Pass, window, heads (Q/KV)   | Q / KV tokens     | Maskless F+B ms | cuDNN F+B ms | Maskless peak GiB | cuDNN peak GiB |
| ---------------------------- | ----------------- | --------------: | -----------: | ----------------: | -------------: |
| clean, 0.4 s, 1/1            | 174,720 / 175,616 |           15.47 |         7.83 |              2.78 |           0.13 |
| noisy, 0.4 s, 1/1            | 174,720 / 252,056 |           15.81 |         7.66 |              2.86 |           0.13 |
| noisy, 0.4 s, 4/4            | 174,720 / 252,056 |           47.56 |        32.22 |             11.21 |           0.51 |
| noisy, instant, 1/1          | 174,720 / 252,056 |            9.17 |         4.73 |              1.12 |           0.13 |
| noisy, 0.4 s, 1/1, 16 frames | 349,440 / 514,136 |           39.80 |        22.65 |              3.93 |           0.26 |

Before removal, deduplicated maskless edges matched the cuDNN intervals exactly
in 144 small configurations, with matching outputs and gradients; production-size
outputs differed by at most 0.002.

Validation on allocation 2745930 included BF16 rectangular GQA against an FP32
reference, changing plans, compiled full/selective checkpoint backward, plan
lifetime, and the real network packer/dispatch compared with Triton FlexAttention.
Two-rank Ulysses matched single-rank outputs and parameter gradients with both
expanded GEN KV heads and context-parallel KV-head replication.
A compiled 1,482,000-GEN-token case with 14 mixed 480p/720p samples and 448 caption
tokens completed forward/backward with finite outputs and gradients. Sampled
output rows matched an FP32 reference (relative L2 error 0.00237). These component
checks do not measure full training throughput.

Performance validation on the same allocation used one GB200, BF16, one query/KV
head, head dimension 128, and 14 heterogeneous samples totaling 1,482,000 GEN
tokens plus 448 caption tokens. Samples mix 480p/720p, at most 50 latent frames,
and at most 11/6 views respectively. Cross-view bounds were (-0.67, 0.67) seconds
with first-frame anchors. All methods used `torch.compile(fullgraph=True)`,
identical padding, five warmups, and 30 timed iterations in separate processes.
The timed production dispatcher includes all four attention components and
merges, with plans already prepared; it excludes context-parallel communication,
projections, checkpoint recomputation, and the rest of the model.

| Implementation                              | Forward ms | Backward ms | F+B ms | Peak allocated GiB |
| ------------------------------------------- | ---------: | ----------: | -----: | -----------------: |
| Maskless + NATTEN                           |      52.81 |      136.28 | 189.27 |             30.342 |
| Maskless + Flash4                           |      39.59 |      145.05 | 184.22 |             29.743 |
| Maskless + Magi cross-view adapter          |      42.01 |      116.38 | 158.04 |              5.729 |
| Maskless + Flash4 gapped cross-view adapter |      46.49 |      181.85 | 228.41 |              7.202 |
| Flex + Flash4                               |     208.10 |      161.81 | 369.94 |              5.422 |
| cuDNN Flex                                  |      36.01 |       92.49 | 128.52 |              6.374 |

Times are separate medians. Memory includes inputs, resident plans, saved
activations, gradients, and workspaces for one attention block. cuDNN reduced
time by 32.1% and peak allocation by 79.0% versus NATTEN maskless in this test.
Its warm per-batch plan rebuild took 56.2 ms and retained about 2.06 GiB;
production shares that plan across layers. Magi's smaller plan accounts for its
slightly lower absolute peak despite higher incremental forward/backward memory.
Magi and gapped replace only cross-view attention in benchmark adapters, retaining
the production merge. Magi uses internal APIs and verified backward optimizations
with an experimental DSL 4.8.1/quack 0.5.3 compatibility exception.

All six variants passed compiled small-case outputs and all QKV gradients against
independent FP32 math (maximum relative L2 error below 0.41%). Large runs checked
224 output rows against FP32 and every output/gradient element for finiteness.
These results cover more work than earlier cross-view-only benchmarks. Scripts,
raw logs, Chrome traces, and detailed methodology are retained in
`workdir/attention_perf_2745930/`, including `results.md` and `results.json`.
