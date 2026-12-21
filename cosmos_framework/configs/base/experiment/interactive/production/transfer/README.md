# Transfer Stage 1: direct-resize teacher forcing

Use the interactive training config with
`experiment=causal_8b_tf_transfer_480p_direct_resize_caption_mix`.
The default eight-way data-parallel sharding requires at least two four-GPU
GB200 nodes. Submit production runs through `sbatch` and the training launcher.
For a one-node debug allocation, this is the inner command to run **inside the
allocation's training container**, with four-way sharding explicitly selected:

```bash
torchrun --standalone --nproc_per_node=4 -m scripts.train \
  --config=projects/cosmos3/cosmos3/configs/simulation/config.py -- \
  experiment=causal_8b_tf_transfer_480p_direct_resize_caption_mix \
  model.config.parallelism.data_parallel_shard_degree=4 \
  trainer.max_iter=1 trainer.logging_iter=1 job.wandb_mode=disabled
```

This is a new recipe; existing Transfer experiments retain their configurations.
It initializes from the EMA weights of the completed, evaluated iteration 3806
checkpoint of `cosmos3_ga_16bm8b_transfer_480p720p_direct_resize_caption_mix`.
The durable model-only backup is pinned in `stage1_tf.py`:

```text
s3://bucket/cosmos3_vfm/cosmos3_transfer_teacher/cosmos3_ga_16bm8b_transfer_480p720p_direct_resize_caption_mix/checkpoints/iter_000003806
```

The recipe loads its EMA weights with `load_ema_to_reg=True`. Training state starts
fresh (`load_training_state=False`); the normal checkpointer still resumes this
new run's own training state on restart. There is no separate frozen teacher
network: the training targets and clean teacher-forced history are real RGB.

The WebDataset source is
`cosmos_transfer2_high_quality_v4p2_20250823_video_whole_depth_seg`.
The 480p stream uses the Qwen
`structured_captions_200_all_qwen3-vl-8b-lora-v1.5-merged` captions. Text dropout is
0.1; retained captions are 93% structured and 7% the same caption chunk's dense
`temporal_caption`.

| Stream | Loader batch size | Sampling weight | RGB frames | Flow shift |
| ------ | ----------------: | --------------: | ---------: | ---------: |
| 480p   |                 2 |               1 |      9–201 |          5 |

The minimum is **9 decoded RGB frames**, including after temporal subsampling
and alignment to `4k+1` frames. Caption windows shorter than 9 frames, and clips
that fall below 9 after subsampling, are skipped. Nine RGB frames encode to
three latent frames; each causal chunk still contains one latent frame.

Checkpoints are saved every **500 iterations**, with an explicit **30-minute
wall-clock interval** and `keep_last=1`. This retains the latest timed checkpoint
in addition to iteration milestones. Timed saves run at iteration boundaries
and coordinate with asynchronous and upcoming iteration saves.

The shared chunk-aware loader chooses the caption window and aligned RGB/control
frame indices. RGB is directly resized with bicubic antialiasing inside bounded
decoder batches (`resize_on_read=True`). Depth uses bilinear resizing;
segmentation uses nearest neighbor. Edge and blur controls are computed from the
resized RGB. Samples above the shared 3% aspect-distortion limit are skipped;
preprocessing does not reflection-pad RGB targets.

Teacher forcing uses **one latent frame per chunk** in both the model and
datasets, causal controls with strictly past clean RGB history, no control
dropout, and one logical control/target pair per packed sample. Clean KV remains
differentiable; the second pass contains only target tokens. The optimizer keeps
the established Stage-1 constant learning rate of `1e-5`, and full activation
checkpointing is enabled. Tokenizer warmup covers 480p only.

The nominal token budget remains 74,000. The 201 RGB-frame ceiling produces
51 latent frames. Packing is limited by
`max_samples_per_batch=1`, not a sequence-length ceiling; this budget is not a
GPU-memory guarantee. Before a production launch, validate a forward/backward
step at the full 480p frame ceiling and a short autoregressive rollout on the target GPUs.

CPU configuration checks:

```bash
pytest projects/cosmos3/cosmos3/configs/simulation/production/transfer/transfer_stage1_tf_test.py
```

## Stage 2: direct-resize TF-dCM

Use the same interactive training entry point with
`experiment=causal_8b_tf_dcm_transfer_480p_direct_resize_caption_mix_from_stage1_iter6000`.
The recipe in `stage2_tfdcm.py` derives from the corrected Stage-1 builder, so it
retains the 480p WebDataset stream, aligned caption/frame selection, direct
decoder resizing, 3% aspect-distortion filtering, and the 93% structured / 7%
dense caption mixture described above. Stage 2 retains 10% text dropout, matching
Stage 1. The 93% / 7% caption mixture applies when text is not dropped.

Both the student and the frozen causal teacher initialize from the EMA weights
of the pinned Stage-1 checkpoint:

```text
s3://bucket/cosmos3_interactive/cosmos3_transfer_teacher_forcing/causal_8b_tf_transfer_480p_direct_resize_caption_mix/checkpoints/iter_000006000
```

The student checkpointer reads the checkpoint root with `load_ema_to_reg=True`
and `load_training_state=False`. The frozen teacher reads its `/model` component
with the explicit `net_ema` prefix. This starts fresh Stage-2 training state;
subsequent restarts resume Stage 2's own state while the teacher stays pinned to
Stage 1 iteration 6000.

Teacher CFG uses guidance **3.0** and the serialized Transfer negative prompt
from `packages/cosmos3/cosmos3/defaults/neg_prompts.json`. The negative branch
retains each sampled clip's duration, effective FPS, and resized dimensions.
It conditions on the same controls and clean RGB history as the positive branch.
This explicit frozen-teacher negative branch remains active independently of
text dropout, including when the positive caption is dropped.

| Setting                                   | Value                                                                            |
| ----------------------------------------- | -------------------------------------------------------------------------------- |
| Model / training strategy                 | `mot_fsdp_tf_dcm` / `teacher_forcing_dcm`                                        |
| RF shift                                  | 5, inherited from Stage 1                                                        |
| Noise grid / teacher transition           | 48 levels / one interval                                                         |
| Learning rate / Adam betas / weight decay | `2e-6` / `(0.0, 0.999)` / `0.01`                                                 |
| Loss multiplier                           | 100                                                                              |
| Text / control dropout                    | 0.1 / 0                                                                          |
| Distilled sampler                         | Four-step SDE at `[1, 15/16, 5/6, 5/8]`                                          |
| Training limit                            | 10,000 iterations                                                                |
| Checkpoints                               | Every 250 iterations; every 30 minutes keep only the latest completed timed save |

Training uses one latent frame per causal chunk, clean teacher-forced RGB
history, target-only replay, deferred FSDP resharding, and full activation
checkpointing. A teacher-guided transition supplies the lower-noise input; the
student matches its own stop-gradient clean prediction there. The 48-level grid
sets noise spacing, not a full 48-step teacher rollout per training example.

CPU recipe checks:

```bash
pytest projects/cosmos3/cosmos3/configs/simulation/production/transfer/transfer_stage2_tfdcm_test.py
```

Before production submission, validate a full-length forward/backward step and
a four-step rollout on the allocated GPUs. Compare Stage 1 and Stage 2 with the
same native 480-tier evaluation inputs and metric version. If original-size
delivery files are also exported, evaluate the retained `vision_model.mp4`.

## Stage 3: direct-resize SF-DMD

Use the interactive training entry point with
`experiment=causal_8b_sf_dmd_transfer_480p_direct_resize_caption_mix_from_stage2_iter2250`.
The production recipe in `stage3_sfdmd.py` initializes the causal student and
its EMA from **Stage 2 iteration 2250 EMA**, starting fresh Stage-3 training state.
The frozen bidirectional teacher and trainable fake-score network both initialize
from the corrected bidirectional Transfer **iteration 3806 EMA** pinned by Stage 1.
The distillation checkpointer saves the student, EMA, fake-score network and both
optimizers for subsequent full-state resumes.

Teacher CFG is explicitly **3**, using the same serialized Transfer negative
prompt as Stage 2. Positive and negative teacher calls receive identical controls,
noisy generated RGB, timesteps and conditioning plans; negative text preserves
the Transfer system prompt and actual clip duration, FPS and resized dimensions.
The explicit negative branch remains active when positive text is dropped.

The student uses **one latent frame per chunk** and the four-step SDE schedule
`[1, 15/16, 5/6, 5/8]` ending at zero, with RF shift 5. After the optional real-RGB
prefix, its history contains generated RGB. Replayed training backpropagates
one generated latent at a time. The recipe keeps an unquantized 51-latent KV
window, a one-latent attention sink, full activation checkpointing and CP=1.
Eight-way FSDP sharding supports the existing 62-node / 248-GPU allocation;
the actual longest-rollout memory requirement still needs an allocated-GPU check.

Stage 3 uses the same registered WebDataset source as Stage 1 and Stage 2:
`cosmos_transfer2_high_quality_v4p2_20250823_video_whole_depth_seg`, with captions
from `structured_captions_200_all_qwen3-vl-8b-lora-v1.5-merged`. An offline reference
table indexes complete eligible caption windows and the RGB/depth/segmentation
tar-member byte ranges. It covers the registered source population, including
all source resolution tiers; the model's output tier remains 480p. The published
Lance index is not reused, because its caption windows and population differ.
The shared corrected preprocessing is retained: 480p only, 9–201 RGB frames,
bicubic antialiased direct RGB resize during bounded decoding,
bilinear depth, nearest segmentation, and edge/blur derived from resized RGB.
No reflection padding is introduced. Samples above 3% aspect distortion are
replaced. Text dropout is zero; captions use 93% structured /
7% same-window dense text, and control dropout remains zero.

`IndexedTransferLengthDataLoader` wraps `IndexedTransferWebDataset` and requires
a completed WebDataset reference table before training starts. The default manifest
is `s3://bucket/users/zhonghaow/transfer_webdataset_length_index_20261007/manifest.json`.
The loader downloads and verifies the published index into its local cache, so code
snapshots do not depend on the submitting repository's `outputs` directory. Local
ranks reuse verification while the cached file and expected checksum are unchanged.
Override `dataloader_train.dataset.manifest_path` to use a different published or local index.
The loader never builds the index inside training workers or falls back to Lance captions.

The seed and consumed fetch count select one latent-length bucket with probability
proportional to its indexed population. Buckets below the nine-RGB-frame minimum
receive zero sampling weight. All ranks select the same bucket, while rank-specific
seeds independently draw videos from that bucket. Each caption's complete window is
resampled to the requested length before metadata and text tokenization, preserving
aligned RGB/control frame indices. Invalid samples are replaced within the same
bucket; bounded retries never switch the selected horizon. The index applies the
caption, frame, FPS and aspect policy before computing bucket weights. Corrupt media
can still be rejected at runtime. Workers read only the chosen RGB tar member and,
for depth or segmentation, its selected control member; edge/blur are derived from
the resized RGB.

The 93% branch retains the structured JSON, including `temporal_caption`; the 7%
branch extracts that field from the same selected chunk. Indexing validates caption
structure and temporal bounds, not whether the prose accurately describes the
video. Returning to WebDataset does not itself repair contradictory caption text.

The registered WebDataset index builder requires a separate data service.
For local training in the public checkout, start with the Sim-Transfer
bundle workflow from the repository root. Set `MANIFEST` to a whole-clip
JSONL manifest and `TOKENIZER` to the local tokenizer directory. Choose a new
directory for `BUNDLE`. Use the matching CUDA and FFmpeg libraries from
the training environment. On a CUDA 13 installation with NPP in
`site-packages/nvidia/cu13/lib`, keep that path on `LD_LIBRARY_PATH`
along with the host compatibility libraries.

```bash
TOOL=.agents/skills/cosmos3-post-train-simulation-transfer/scripts/paibench_local_bundle.py
python "$TOOL" prepare-custom --manifest "$MANIFEST" --tokenizer "$TOKENIZER" --output "$BUNDLE" --dataset-name sim_transfer_example2
python "$TOOL" validate --bundle "$BUNDLE" --report "${BUNDLE}-validation.json" --resolution 480
```

This checks local controls and captions for the local training path. The
following details describe the registered WebDataset format.

The inventory pins the registered shard manifests. The builder reads tar headers,
MP4 container metadata, and caption JSON through byte ranges, without decoding or
downloading complete video shards. Each unique RGB video is assigned its longest
eligible complete caption window, breaking ties by start/end/chunk key, as in the
existing indexed sampler. This preserves per-video weighting; it does not reproduce
Stage 1's random selection among every caption window in a long video.

For a Slurm array, pass `--partition-index "$SLURM_ARRAY_TASK_ID" --num-partitions N`
to each build task. Retries recheck source ETags, sizes, and missing objects before
reusing completed shard parts; changed sources are rescanned and atomically replace
their old parts. Metadata-access errors stop the build. Run `merge` only after
all partitions succeed; it checks complete source coverage and revalidates source
URIs, ETags, sizes, and missing objects before inserting parts and again before
publishing `manifest.json`. Merge uses `--creds-path` for these metadata reads.
If a source changed, rerun `build` for the affected partition and then `merge`;
no completed manifest is published on validation failure. Source objects must
remain unchanged after publication. `--max-shards` supports bounded probes, whose
incomplete parts cannot be finalized into a production index. Media reads require
the recorded object ETags, and the loader verifies the published index checksum.

One worker pool serves all lengths with prefetch enabled and no loader collectives.
Restoring the consumed fetch count restores the next bucket and indexed video draw
independently of worker prefetch. The model also checks equal rollout lengths within
each FSDP shard group and keeps one logical control/RGB pair per rank. Existing model
synchronization shares the real-RGB prefix count across ranks.

The student/fake-score learning rates are `1e-6`/`2e-7`, with one student update
per five fake-score updates. Checkpoints are saved asynchronously every 250
iterations and every 30 minutes (`dcp_async_mode_enabled=True`), using a pinned CPU
snapshot and a background writer. Retention keeps the latest completed timed
checkpoint (`keep_last=1`) after verifying the student/fake-score optimizer and
scheduler components; an incomplete replacement never displaces a complete save.

Before production submission, validate both update phases, a full 201-frame
rollout and full-state restart on allocated GPUs. CPU recipe/loader checks are:

```bash
pytest projects/cosmos3/cosmos3/configs/simulation/production/transfer/transfer_stage3_sfdmd_test.py \
    projects/cosmos3/cosmos3/datasets/indexed_transfer_length_loader_test.py
```

For inference, use `stage3_inference.py` with the selected **Stage 3 EMA** `model`
checkpoint and the `transfer_stage3_sfdmd` sample preset. Inference skips the
Stage 2 initializer and training scorers, retains four-step SDE generation with
one latent per chunk, and replays generated RGB into unbounded KV history without
an attention sink, matching the Table Y inference policy. The training recipe
keeps window 51 and sink 1. Use `--experiment-overrides
model.config.kv_cache_inference_size=51 model.config.attention_sink_size=1`
to select a finite window and sink explicitly. Student guidance is 1; the teacher's
training CFG and negative prompt are already distilled into the weights.
The preset uses 480p direct resizing, a 121-frame cap, no RGB prefix or overlap,
and native model-size outputs. Optional source-size restoration remains inside
the inference pipeline. See the [Stage 3 inference instructions](../../../../../../../docs/inference_transfer.md)
for the eager CP=1 / CFG-parallelism=1 command and control-input conventions.
