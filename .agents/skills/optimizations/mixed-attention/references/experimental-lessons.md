# What to tune first

## What the Nano experiment established

The [measured comparison](evidence-and-nim.md) tested an aggressive policy that made every generation layer
sparse from step zero. It finished fastest, but moved much farther from the dense video than mixed60 did.
That experiment changed both time and depth. It cannot tell us whether the prefix or a particular layer
caused the difference. Test those factors separately before removing an exception.

During Nano tuning, some layers with small representation-space error still caused poor final results.
A dense-trajectory replay feeds the next block the reference output. It deliberately hides how a perturbation
affects subsequent states. Rank candidates cheaply with replay, then run complete generations. Keep examples
that regress as a separate regression set and reserve fresh prompts for the final decision.

## Decisions for a new workload

| Decision   | Starting point                                             | What would change it                                                                                                                                                                                           |
| ---------- | ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Backend    | Compare dense Flash against Flash + sparse first.          | Try dense Sage on short sequences when selection costs dominate. If it already degrades quality, isolate that before adding sparsity.                                                                          |
| Block size | Use the tested 256 query × 128 key geometry for Nano.      | Smaller tiles can isolate local structure but increase scoring and indexing work. Larger tiles can retain many irrelevant tokens. Confirm both selector and executor support before changing either dimension. |
| Target     | Try 0.5 and 0.6 on long requests.                          | Compare realized block counts first. Lower the target if quality fails. Raise it only when extra blocks can actually be skipped.                                                                               |
| Prefix     | Start with ten dense steps for the studied Nano schedule.  | For four-step distillation this never switches. Test one late sparse step first, then move the switch earlier only if quality holds.                                                                           |
| Layers     | Keep the six Nano exceptions on the reference checkpoint.  | Restore groups to dense on a failing prompt, then isolate individual effects. Re-evaluate after changing the checkpoint or conditioning.                                                                       |
| Cutoff     | Compare latency just below and above 6,144 global patches. | Repeat on each GPU family and parallel layout. More GPUs can change local kernel size and communication cost in opposite directions.                                                                           |

## Avoid duplicate experiments

The [SubBlock budget](https://github.com/vllm-project/vllm-omni/blob/0f4942faead2873238c02f97fd2f8e19a2ee07fb/vllm_omni/diffusion/attention/block_selection/subblock_topk.py#L47-L65)
rounds the retained fraction up to whole blocks, then up to a multiple of eight, capped at the number of
unprotected candidates. Protected prefix blocks are kept separately.

For 48 candidates, 60% sparsity requests 20 blocks after rounding and retains 24 after alignment.
At 50%, it also retains 24. At 80 candidates, the same targets retain 32 and 40 respectively.
With identical scores and deterministic selection, the first pair cannot isolate a sparsity effect.
Change the target or shape before paying for another full video sweep.

Count the actual KV blocks per attention call. A 6,144-token video has 48 blocks of 128 only if those tokens
are the entire key sequence with no protected prefix. Conditioning and padding can change the budget.
The request cutoff and the per-call block budget answer different questions.

## When to stop

Keep dense attention if the combined selector and kernel time fails to beat dense, a required mask is unsupported,
or the candidate misses the agreed quality budget. If attention improves but video latency barely moves,
profile the VAE, communication and other transformer work. Further increasing sparsity may add quality risk
without meaningful end-to-end savings.
