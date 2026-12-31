# Local packed Reasoner training

This is the CP1 training consumer for the artifacts produced by
[offline data packing](reasoner_offline_packing.md). It accepts prepared local
Lance sources, measured catalogs, native pack indices and immutable segmented
schedules. Data preparation runs on CPU before training GPUs are allocated.

## Start training on the midtrain recipe

Use the same processor directory, container image, length/media settings and
shuffle setting used for measurement. Checkpoint storage settings may change
when the reviewed processor factory uses the same pinned local directory: the
consumer verifies the recorded processor/tokenizer files before accepting a
change to its bucket or credentials. This does not require repacking. Remote
processor sources and unknown factories still require exact transport settings;
changing tokenizer files, media preprocessing or supervision requires new packs. Install the optional fused CE dependency
inside that training runtime:

```bash
python -m pip install -r cosmos_framework/docs/reasoner/requirements_packed_training.txt
```

The 235B preset requires fused CE. It enables CE recomputation and exponent-zero
weighted CE (ordinary per-token weighting), normalized over the complete
optimizer accumulation window. It retains the original recipe's MoE auxiliary
loss configuration. The runtime must provide Qwen3-VL-capable Transformers
4.57.1 and the repository's native Lance, TorchCodec and attention dependencies.

The named preset defaults to held-out validation. After MR1 finishes at least
one usable train prefix and its validation segment, resolve each `LATEST.json`
pointer once and pass its **immutable `schedule_path`** to training:

```bash
export CONTAINER_IMAGE=/shared/containers/the internal repository.sqsh
# Configure distributed rendezvous / node allocation through your normal launcher.
python -m cosmos_framework.scripts.training.train \
  --config=cosmos_framework/configs/base/reasoner/config.py -- \
  experiment=cosmos35_midtrain_1011_run4_offline_packed \
  model.config.policy.backbone.model_name=/shared/models/Qwen3-VL-235B-A22B-Instruct-Nemo-Chat \
  data_setting.offline_pack_schedule_path=/shared/packs/schedules/ldp64_w8_cp1/schedule_through_0001.json \
  data_setting.offline_pack_validation_schedule_path=/shared/packs/schedules/ldp64_w8_cp1/validation/schedule_through_0000.json \
  data_setting.num_data_workers=8
```

The example topology assumes 64 allocated GPUs and CP1. Choose FSDP degrees,
worker count, execution cap and LR horizon for the real allocation; the schedule
must have matching logical DP, CP and worker counts. The container path must name
the same immutable file used for measurement. No GPU job is launched by this guide.

The input recipe is `cosmos35_midtrain_1011_run4`; its existing local cache may
be used by MR1. MR2 reads the resulting packs and source tables. It produces the
usual training checkpoints and metrics, including validation loss. It does not
re-export the original cache or build packs at GPU startup.

## Train/validation contract

MR1 splits by stable media identity (conversation identity when media identity
is unavailable), using its planning `--validation-ratio` and `--split-seed`.
The default ratio is 0.01. Train and validation have separate artifacts; their
schedules must have opposite roles, the same split ID, seed, ratio, preprocessing
plan and topology. Never point validation at the train schedule or use old unsplit
packs as a substitute. The ordinary `data_setting.val_split_ratio` remains zero:
MR1's recorded split owns membership for this route.

The preset enables `trainer.run_validation=True`, `run_validation_on_start=True`,
`validation_iter=100` and `max_val_iter=32`. A new run validates before its first
optimizer update, so missing or incompatible validation artifacts fail at that
point. Its default `trainer.prefetch_validation=False` reopens the same
deterministic prefix for each validation call, without a checkpoint cursor.
The native trainer skips initial validation when resuming a nonzero checkpoint;
that run opens validation artifacts at its next scheduled validation call.

Set `trainer.prefetch_validation=True` with a positive `max_val_iter` to advance
through the held-out schedule across validation calls. The existing data-state
callback saves the next unconsumed position under the checkpoint's separate
`val` namespace, including partially consumed worker rounds. Training cursors
remain independent. Resume requires the same immutable validation snapshot; its
complete identity is pinned because epoch boundaries depend on its length. The end of a finite validation epoch ends that validation
call; the next iterator repeats the same held-out schedule deterministically
and logs the new epoch. Worker counters remain monotonic across these repeats.
A checkpoint resumes validation at its saved position; validation performed
after that checkpoint is replayed after restoring it. The native trainer saves
before validation at the same training step and does not validate again at the
restored step. For example, with validation every 100 steps, a checkpoint saved
at step 2000 contains the cursor from step 1900. Its next validation after resume
runs at step 2100 and scores the chunk an uninterrupted run scored at step 2000.
The held-out stream continues without skipped chunks, but the chunk-to-step
mapping and validation curve differ after resume. Training inputs are unaffected.
Old checkpoints without validation state start from the beginning of the
held-out schedule.

With `max_val_iter=None`, the native trainer scores a complete finite snapshot
per call and does not keep a persistent cursor, even when prefetch is True.
To disable validation, set `trainer.run_validation=False`; no validation schedule
is opened. Keep advancing validation enabled across checkpoint resumes if its
cursor must be retained: the native callback ignores saved validation state
when persistent validation is disabled and omits it from subsequent checkpoints.
Changing validation cadence or prefix length does not reassign samples between
splits. Keep the fixed-prefix mode for directly comparable cohort metrics;
advancing mode scores different held-out examples across calls.

Splitting does not undo training already performed on an unsplit cohort. To
start a held-out run, use newly split train packs and record that split with the
run. Existing source Lance caches can be reused.

## Preprocessing and supervision

Text, images and multi-frame videos retain complete conversation boundaries,
independent causal attention and per-conversation mRoPE positions. A pack of
short conversations does not create attention between those conversations.
Audio is unsupported by this Qwen3-VL fused path.

`data_setting.offline_pack_text_media_shuffle_ratio` defaults to 0.01; use zero
to disable it. The random choice is pinned to sample epoch zero, so measurement
and every replay see the same text/media order. Changing it requires new packs.

`data_setting.chat_template_path=None` keeps the model's native template.
An explicit path selects the override;
relative paths use the repository root. The epoch plan pins the template bytes,
and workers reject edits before measurement. Changing the template requires new packs.

Structured tool fields and context-only assistant turns retain their source
semantics. `data_setting.mask_inserted_reasoning_prefix=True` restores the
original optional mask on the inserted `<think>\n` prefix. The default is False.
The shared Qwen3-VL processor (including Qwen3.5 and Nemo Chat) always masks a
leading `<think>` token and an empty thinking block containing only newlines.
Newlines after `</think>` remain supervised. Enabling the optional prefix mask
also excludes the first newline after an inserted `<think>` with nonempty reasoning.
Enabled and disabled supervision contracts are distinct and require matching
measurement artifacts. The consumer accepts MR1's omitted False default as
identical to the explicit False default; all other preprocessing differences
remain errors. Never relabel a sealed artifact to change supervision.

## Loss, memory and recovery

With accumulation-window normalization, the trained objective is
`sum(CE numerators) / max(sum(CE denominators), 1) + mean(MoE auxiliary losses)`.
The trainer looks ahead over GAS CPU batches when an active MoE auxiliary loss
requires the full CE denominator. Budget that memory alongside worker prefetch.
Custom training loops must call `prepare_accumulation_window` where required.
Optimizer-boundary metrics include `window_ce_loss`, `window_aux_loss` and
`window_total_loss`. Validation reports its CE/objective statistics separately.

Grouped-MM MoE experts always sum each token's top-k expert outputs, and in
backward its top-k input gradients, in a fixed order in FP32. The model's
`model.config.deterministic=True` or the native launcher's `--deterministic` mode
requests deterministic backend selection for decoder and vision attention.
The selected runtime must support that kernel mode; this request alone does not
qualify whole-model numerical reproducibility. Optional decoder and vision
attention workspace bounds use `qwen3_vl_decoder_attention_max_padded_tokens`
and `qwen3_vl_vision_attention_max_padded_tokens`. Bounds split only between
complete independent sequences; one over-budget sequence remains intact.
Neither setting compresses media or guarantees a total memory ceiling.

Keep the data-state callback, `distributor_type=no_replace` and the full training
checkpoint. Exact cursor recovery requires unchanged workers, logical DP, CP,
ordering, sampling and preprocessing. Partially visited worker rounds are saved.
The finite segmented loader cannot silently repeat an exhausted epoch. Extend
training with a new immutable schedule that preserves every consumed receipt;
`LATEST.json` is not hot-reloaded. Missing receipts fail after the configured
wait, without skipping or replaying data.

Before the first optimizer step, the trainer checks that the finite schedule
covers the absolute training horizon, including steps completed before resume.
For packed training this requires `trainer.max_iter * trainer.grad_accum_iter <=
schedule.total_batches` per logical data rank, also with CP enabled. For example,
six batches with GAS=4 support `max_iter=1`; `max_iter=2` is rejected before
training. The two remaining packs stay unconsumed until a longer immutable
schedule permits the next complete optimizer step. To consume a whole schedule,
its total batch count must be divisible by GAS.

The separate `lance_offline_pack_recipe` route consumes an already prepared
local recipe manifest, including dataset-local, recipe-global, all-samples and
coverage-weighted plans. That route repeats its prepared plan; use the segmented
route for a finite epoch. Object-store publication / automatic preparation and
CP2/CP4 are separate changes layered on this consumer.

Native very-long attention needs backend qualification. In particular, NATTEN
0.21.6 Blackwell FMHA has a documented failing CP1 shape for one causal 262,144-token
conversation with 64 query heads, 4 KV heads and head dimension 128. A packed row
of shorter conversations is a different shape. Finite outputs alone do not prove
correctness for that native long-context case.

## Shared chat template and checkpoint export

The framework carries the training and export behavior from
tracked change,
which already landed in the legacy implementation as `44cf2dea322`. The legacy
route remains independent. The canonical framework template is
`cosmos_framework/data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_no_empty_thinking.jinja`.

Explicit template overrides support Qwen3 model names, including text-only Qwen3,
Qwen3-VL and Qwen3.5. This option does not add new model implementations or
training processor routes. Local model directories may identify the family through
`config.json.model_type`. Set `data_setting.chat_template_path` for ordinary Lance
and offline packed training. The deprecated WebDataset recipe rejects an explicit
path instead of silently ignoring it. Keep `None` for the native template. The
reasoning is no longer merged into the answer before tokenization: that template
prints `reasoning_content` itself, and for one that does not name the field
(stock Qwen3-VL Instruct) the processor puts the reasoning back in front of the
answer as `<think>\n...\n</think>\n\n` (an empty reasoning is not printed).
The override retains each assistant turn's separate reasoning, normalizes edge
LF characters and removes only leading empty thinking prefixes. Answer examples
containing think tags remain intact. Whatever the template, `TokenizeData` first
moves a leading inline `<think>...</think>` block of an assistant answer into
`reasoning_content` (empty blocks and a lone leading `</think>` are dropped), and
every added-token spelling left in data text is tokenized as plain text
(`data/reasoner/literal_text_escape.py`). Training removes runs of U+E000
directly after `<` before checking the template so it sees the text the tokenizer reads.
This rule requires every added token to start with `<`. Training leaves
Cosmos3-Edge and Nemotron-VL tokenizers unchanged.

JSON answer rewriters (TL/timestamps,
subject tracking and Describe Anything) reject matching rows with separate
reasoning or a leading thinking tag before changing media or targets. This includes empty
thinking blocks and orphan closing tags that cannot be parsed as JSON. Invalid
source-PTS temporal augmentation still raises before this guard drops a row.
Media-only timestamp overlays leave the conversation untouched. The shared
thinking mask applies to ordinary Qwen3-VL and Qwen3.5 as well as Nemo Chat,
including when no template override is selected. For reasoning inference, prefill
`<think>` through a chat template that supplies it in the generation prompt
(`enable_thinking=True` for the supplied template); the
stock Qwen3-VL Instruct template alone does not supply that prefix. We recommend
a frozen code snapshot for resumed jobs.

For a Reasoner-only fine-tune (`job.task = "vlm"`), run the following from
the public Framework checkout. Set `RUN_DIR` to the completed training run.
Use its saved configuration, the latest DCP checkpoint and a fresh destination.

```bash
CKPT="$RUN_DIR/checkpoints/$(cat "$RUN_DIR/checkpoints/latest_checkpoint.txt")"
python -m cosmos_framework.scripts.export_vlm_dcp \
  --checkpoint-path "$CKPT" --config-file "$RUN_DIR/config.yaml" \
  --output-dir "$RUN_DIR/model"
```

Check the processor and chat template against the training inputs before
serving. This command does not provide a custom template override or convert
arbitrary packed MoE checkpoints.

Template-byte changes require newly measured packs, even if the path stays the
same or `allow_augmentor_mismatch=True`. Old packs without the optional template
argument accept its explicit `None` default without rewriting their sealed
fingerprint. Cached export overrides modify files in place: do not override a
directory that is being served. Multi-file export is not transactional.

Changes to reasoning formatting or JSON-row filtering require newly measured
catalogs and pack plans for affected data before sealing. Runtime admission checks
configuration and template artifacts, not arbitrary Python implementation changes;
an accepted old seal alone does not establish preprocessing equivalence.
The literal-text rule above is such a change: in a pack measured before it, a row
that spells a bar-less added token (`<think>`, `<tool_call>`, ...) in data text,
or whose answer starts with a malformed thinking prefix (whitespace or an empty
block before the block, a lone `</think>`, an unclosed `<think>`, a second block),
is a few tokens longer or shorter than measured, and a run without
`data_setting.offline_pack_allow_length_mismatch=True` stops there.
