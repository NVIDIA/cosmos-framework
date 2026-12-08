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
before parallelization setup. Replay/KV-cache inference is also unsupported. An arbitrary
user-defined PyTorch `mask_mod` or `score_mod` is not accepted by this adapter.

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
