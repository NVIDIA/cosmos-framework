# Loading segmented offline packs

When all remaining readiness receipts are published, the segmented loader opens
one worker pool for the schedule. Initialization checks every manifest and its
preprocessing contract together, reading each shared processor/tokenizer file
once. The same loader-scoped evidence also constructs segment-local resume
identities in the parent and workers, without hashing those files again. The
file set and cursor hashes match the original implementation, including any
historical temporary files already bound into existing checkpoints.
There is no process-global file-hash cache. Each artifact still receives
its own receipt-chain, manifest-hash and pinned Lance-version checks.
Existing training ranks divide the complete pack-index/catalog checks and gather
their results before workers start.
Per-rank preprocessing validation and dataset setup use at most four temporary CPU subprocesses,
bounded by available CPUs. Shared model-file evidence is established once in the
parent; subprocesses verify all descriptors and exit before training workers start.

Segments retain their original order. Each segment uses its original native
mixer, ordering mode, ordering seed and worker lanes; the loader never shuffles
the concatenated pack population. Resume keeps the existing global cursor and
translates its partial worker round into the same segment-local cursors. A
cost-repacked schedule still requires its published `legacy_direct` ordering.

Only dataset descriptors are retained for later segments. Pack rows and media
are read lazily, and workers release old segment datasets while sharing the
validated augmentor stack. Metadata memory therefore grows with the number of
segments, while materialized batch memory remains bounded by normal DataLoader
prefetching. Model, tokenizer and template assets must remain immutable during
the loader lifetime; a new initialization verifies their bytes again.

If later receipts are not yet published, the existing incremental loading and
per-segment readiness wait remain available automatically. Held-out validation
continues using its separate cursor and native single-segment loading path.
