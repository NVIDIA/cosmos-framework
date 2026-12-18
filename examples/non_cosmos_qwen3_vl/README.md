# Non-Cosmos adapter reference: dense Qwen3-VL SFT

This reference qualifies the existing dense Qwen3-VL adapter contracts with a bounded,
offline CPU regression. It complements the existing
[Qwen3-VL RoboVQA skill](../../.agents/skills/cosmos3-qwen3-vl-robovqa-sft/SKILL.md)
and [8B recipe](../../cosmos_framework/posttrain/configs/sft_qwen3_vl_8b_robovqa.py).
Use that skill for pretrained-model training and before/after task scoring.

The CPU validation instantiates Framework's vendored native
`cosmos_framework.model.reasoner.qwen3_vl.qwen3_vl.Qwen3VLForConditionalGeneration`,
configured from `transformers.Qwen3VLConfig`, with random weights, one text layer,
one vision layer, width 32 and a local fixture tokenizer. It uses generated 8×8
images and real Transformers Qwen media preprocessing. This checks adapter
integration; it does **not** measure pretrained-model quality, establish an 8B CPU
training recipe, or qualify another model family. Dense Qwen3-VL is a provisional
reference choice, not an agreement about the initial supported families.

## Model and data contracts

| Boundary               | Contract                                                                                                                                                                                                                                                     | Implementation                                                                                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Model selection        | `NativePolicyBuildSpec(builder=..., model_id=..., model_config=..., requires_collated_policy_forward=True)`. One artifact supplies model configuration, tokenizer and processor.                                                                             | [`config/model.py`](../../cosmos_framework/posttrain/config/model.py), existing 8B recipe                                                                    |
| SFT source declaration | Register `spec -> (name_or_path, trust_remote_code)` beside the native builder. Undeclared builders fail before training. Qwen's resolver checks `qwen3_vl` / `qwen3_vl_moe` metadata. Registration alone does not qualify a new family.                     | [`model/sft_source.py`](../../cosmos_framework/posttrain/model/sft_source.py), [`model/qwen3_vl.py`](../../cosmos_framework/posttrain/model/qwen3_vl.py)     |
| Policy forward         | `forward_policy_batch(batch)` accepts collated text and media tensors and returns logits `[batch, sequence, vocabulary]`. Media must influence the logits and receive gradients during full SFT.                                                             | [`model/protocol.py`](../../cosmos_framework/posttrain/model/protocol.py), `Qwen3VLPolicy`                                                                   |
| Dataset                | `SFTDatasetConfig(path=...)` loads JSONL. Alternatively, `factory` plus JSON-serializable `factory_kwargs` must return a nonempty map-style dataset with `__len__`, `__getitem__`, and immutable nonempty `cursor_fingerprint()`. Choose exactly one source. | [`data/datasets/sft.py`](../../cosmos_framework/posttrain/data/datasets/sft.py), [`config/sft.py`](../../cosmos_framework/posttrain/config/sft.py)           |
| Packing                | `QwenSFTDataPacker` renders complete conversations, expands media on CPU, then builds unshifted labels. User/context/media/padding positions are `-100`; assistant bodies and their end token carry loss. No silent truncation.                              | [`data/packer/sft.py`](../../cosmos_framework/posttrain/data/packer/sft.py)                                                                                  |
| Objective and trainer  | `make_objective(packer)` computes masked next-token CE with one causal shift. `LLMTrainer.train(trajectories)` performs optimizer updates. `SFTDatasetEnv` supplies trajectories and resumable row order.                                                    | [`algorithm/sft.py`](../../cosmos_framework/posttrain/algorithm/sft.py), [`roles/env/sft.py`](../../cosmos_framework/posttrain/roles/env/sft.py)             |
| Resume                 | Save model, optimizer, training state **and data cursor** at an update boundary. Restore trainer and cursor before requesting more rows. Model-only artifacts cannot resume training exactly.                                                                | [`roles/trainer/llm.py`](../../cosmos_framework/posttrain/roles/trainer/llm.py), [`entrypoints/sft.py`](../../cosmos_framework/posttrain/entrypoints/sft.py) |

The CPU regression calls `build_qwen3_vl_policy` with the real model constructor,
native multimodal-forward override and CPU materialization hook. It does not exercise
the production checkpoint loader, distributed FSDP, activation checkpointing, BF16 or
the higher-level GPU entrypoint. Both consolidated and single-process DCP checkpoint
I/O use the framework implementations, without mocking model or checkpoint behavior.

## Input schema and preprocessing

One JSON object per line. For example, place `frame.png` beside `train.jsonl`:

```json
{"messages":[{"role":"user","content":[{"type":"image","image":"frame.png"},{"type":"text","text":"What color is the object?"}]},{"role":"assistant","content":"red"}],"meta":{"item":"episode-001"}}
```

Text-only content may be a string. Video parts use
`{"type":"video","video":"clip.mp4"}`. Local relative media paths resolve against
the JSONL directory, or explicit `media_root`; they are not URLs. Use stable item
identities to keep episodes disjoint between training and held-out data. JSONL
identity includes normalized rows and media hashes. A custom factory must include
its media bytes and transformation version in its own immutable identity.

For your own data, convert source questions, answers and local media into these rows.
Keep the model's tokenizer and processor together. Run `--validate-rows` before
training to check role grammar, expanded lengths, media tokens and assistant masks.
Changing the processor's frame selection changes what is trained: the RoboVQA skill
extracts lossless clips containing the evaluator's selected frames and disables
further frame sampling. Reuse its preparation and verification steps for RoboVQA.
For other data, declare frame rate, selection, resize budgets and split policy.
Do not silently truncate overlong rows or substitute a processor from another family.

## Executable CPU validation

Use the isolated Posttrain **SFT** environment, not the root Framework environment
(which pins Transformers below 5). From the repository root, select an existing
SFT environment with Transformers 5.8.1, or prepare a separate one using the
[pinned Posttrain dependency project](../../docker/posttrain/environment/pyproject.toml):

```bash
export SFT_ENV=/absolute/path/to/private/sft-venv
UV_PROJECT_ENVIRONMENT="$SFT_ENV" uv sync --project docker/posttrain/environment \
  --locked --no-group transformers4 --group sft
bash examples/non_cosmos_qwen3_vl/validate_cpu.sh "$SFT_ENV/bin/python" -q
```

Environment preparation may download runtime dependencies; it is separate from the
offline CPU validation and does not download model weights. The project has
`package = false`: use `PYTHONPATH=.` from this checkout for all direct commands.
The launcher sets it, disables CUDA/network model access, checks the pinned
Transformers version, and explicitly runs `validate_adapter.py` through pytest.
An incompatible environment fails instead of silently skipping validation.
Append `--collect-only` to list cases. Expected: four passing cases, no skips.

The validation lives with the example because posttrain source/tests are sync-managed
or individually owned; a new test there would require a mapping/ownership change.
It is not part of root GPU pytest discovery. The existing stdlib CI discovery runs
[`ci/non_cosmos_qwen3_vl_example_test.py`](../../ci/non_cosmos_qwen3_vl_example_test.py)
to check launcher execution, dependency-failure handling and the documented paths.
That lightweight coverage does not replace running the four native CPU cases.

The native validation checks:

- Relative image paths, real image patch expansion and ignored image labels.
- The native source resolver and automatic packer loading from saved local model
  metadata and fixture processor/tokenizer sidecars, with identical packed IDs,
  labels and every media tensor. The exact supervised span is the color answer plus
  its end token; all context, vision markers and the final newline are ignored.
- Nonzero vision gradients and weight updates with `weight_decay=0.0`, pixel
  sensitivity with unchanged text/labels, and zero vision gradients/updates on the
  text-only dummy-vision path.
- A right-padded two-image batch through the real native forward/backward path.
- Consolidated and DCP saves after update 1, followed by restoration into a separately
  initialized real model and restoration of the shuffled data cursor.
- Two continued updates with exactly equal row IDs, reported metrics, every model
  tensor and every AdamW state tensor against the uninterrupted branch.
- Equal objective evaluation after continuation and rejection of cursor restoration
  when image bytes change while filenames and JSONL rows remain the same.

Evaluation uses a separate generated yellow image, absent from the red/blue/green
training fixture, to check numerical restoration. It is not a task-quality result.
Tiny architecture success does not establish pretrained
checkpoint loading, tokenizer compatibility or video correctness for the full model.
Multi-image rows, deepstack layers, gradient accumulation, scheduler restoration
and the GPU entrypoint's full checkpoint lifecycle are outside this CPU validation.

## Pretrained GPU validation handoff

Use the existing skill's pinned setup, snapshot and RoboVQA preparation. Its measured
full-parameter 8B training needs one GPU with at least 150,000 MiB free; even its
two-update smoke training needs that memory. This CPU reference does not lower it.
The separate experimental [QLoRA PR #405](https://github.com/NVIDIA/cosmos-framework/pull/405)
has its own recipes and acceptance work; it is not required or qualified here.

The entrypoint's `--help` can run without weights or CUDA. Once the skill's SFT
environment, complete snapshot and prepared dataset are present, run:

```bash
export SFT_ENV=/absolute/path/to/pinned/sft-runtime-with-apex
export SFT_MODEL_PATH=/absolute/path/to/pinned/Qwen3-VL-8B-Instruct
export SFT_DATA_ROOT=/absolute/path/to/prepared/robovqa
PYTHONPATH=. "$SFT_ENV/bin/python" -m cosmos_framework.posttrain.entrypoints.sft --help
PYTHONPATH=. "$SFT_ENV/bin/python" -m cosmos_framework.posttrain.entrypoints.sft \
  --config cosmos_framework/posttrain/configs/sft_qwen3_vl_8b_robovqa.py --validate-manifest
PYTHONPATH=. "$SFT_ENV/bin/python" -m cosmos_framework.posttrain.entrypoints.sft \
  --config cosmos_framework/posttrain/configs/sft_qwen3_vl_8b_robovqa.py --validate-rows
```

Those two validations must pass on the **real** artifacts before allocating training.
They were not run on an 8B snapshot as part of this CPU regression. For full-quality
validation, follow the skill's before/train/export/after sequence unchanged.
The row command was exercised with the saved tiny fixture processor and three image
rows. The unmodified manifest check correctly refused the CPU runtime's missing
`apex`: the real recipe requires `apex.optimizers.FusedAdam` for BF16 storage.

The existing recipe deliberately saves model-only output. To qualify exact GPU
resume separately, retain its original 125-update horizon and use the direct entrypoint.
With the default output root, these branches write to separate directories:

- A: `/tmp/imaginaire-output/posttrain_sft/qwen3_vl_8b_robovqa/resume-A/20261216000001`
- B: `/tmp/imaginaire-output/posttrain_sft/qwen3_vl_8b_robovqa/resume-B/20261216000002`

These paths follow `posttrain/utils/entry.py::out_dir`; there is no `--output-root`
flag on this entrypoint. Confirm the logged path when using a customized runtime.
Use fresh branch directories. Set `SFT_ENV`, `SFT_MODEL_PATH` and `SFT_DATA_ROOT` as
above. Start uninterrupted branch A:

```bash
PYTHONPATH=. "$SFT_ENV/bin/torchrun" --standalone --nproc_per_node=1 \
  -m cosmos_framework.posttrain.entrypoints.sft \
  --config cosmos_framework/posttrain/configs/sft_qwen3_vl_8b_robovqa.py -- \
  'rl.checkpoint_components=["model","optimizer","training_state"]' \
  rl.save_every=10 job.name=resume-A rl.run_ts=20261216000001 rl.resume=off
```

After update 10 commits a complete checkpoint, snapshot that directory before
retention can prune optimizer state. Keep A running. Copy the complete directory,
not only its model component; then launch B with an explicit source:

```bash
export COPIED_CHECKPOINT=/absolute/path/to/snapshot/iter_000010
cp -a /tmp/imaginaire-output/posttrain_sft/qwen3_vl_8b_robovqa/resume-A/20261216000001/checkpoints/iter_000010 \
  "$COPIED_CHECKPOINT"
PYTHONPATH=. "$SFT_ENV/bin/torchrun" --standalone --nproc_per_node=1 \
  -m cosmos_framework.posttrain.entrypoints.sft \
  --config cosmos_framework/posttrain/configs/sft_qwen3_vl_8b_robovqa.py -- \
  'rl.checkpoint_components=["model","optimizer","training_state"]' \
  rl.save_every=10 job.name=resume-B rl.run_ts=20261216000002 "rl.resume=$COPIED_CHECKPOINT"
```

The snapshot parent must exist and the snapshot destination must not exist before
`cp -a`. Verify B logs restoration at update 10; compare updates 11 onward against A
with identical software, data, seed, world size and schedule. A fresh branch with
`rl.resume=auto` would cold-start, so do not substitute it for the explicit path.
Do not change `max_steps` between branches. The CPU validation tests both real
checkpoint formats through this explicit-copy resolution, but does not execute the
GPU entrypoint or establish BF16 resume tolerances.
The data cursor is included by the SFT entrypoint's full checkpoint lifecycle.
Use direct entrypoint relaunches: the skill's `train` wrapper archives prior run
directories, so repeating that wrapper is not an exact-resume experiment.

| Acceptance gate             | CPU evidence                                                                 | Remaining GPU acceptance                                                                                         |
| --------------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| Real family adapter         | Reduced real dense Qwen3-VL forward and backward                             | Pinned 8B snapshot loads through native builder; correct processor/tokenizer                                     |
| Data and preprocessing      | Generated images through real processor; content-bound cursor                | RoboVQA split leakage checks and frame verification pass; every real row packs                                   |
| Training                    | Vision weights change; finite SFT metrics                                    | Agreed recipe completes; finite loss/gradients; record memory and throughput                                     |
| Checkpoint continuation     | Both formats restore exact weights, moments, row order and continued results | Full-state 8B restart; record next row IDs, step, optimizer state and metrics; agree BF16/distributed tolerances |
| Evaluation                  | Restored objective equals uninterrupted objective                            | Same fixed held-out scorer before/after; agree quality metric, threshold and seed policy                         |
| Continued domain adaptation | Same-data exact continuation only                                            | Agree whether supervised domain SFT or another objective; new data is a new run, not exact resume                |

Engineering still needs to select the initial families and training paths, approve
the real dataset/splits and artifact revisions, choose hardware and checkpoint
format, and set numerical/quality thresholds. No universal parity or arbitrary-model
support follows from this example. Extending another family requires its own builder,
processor/masking contract, data identity and acceptance evidence.
