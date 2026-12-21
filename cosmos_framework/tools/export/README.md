# `cosmos_framework.tools.export`

Exporters that turn training artifacts into the documents and snapshots the inference route consumes. Ownership row
M-10.10 (`checkpoint/formats/{diffusers,huggingface}.py` for the conversions, `tools/export/` for the exporters).

| Tool                                                                                                                                                                                                                                         | Runs with                                                                           | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `legacy_inference_config.py`                                                                                                                                                                                                                 | the route environment with `COSMOS_TRAINING=1` (composes the training config store) | resolved inference document from a legacy MODULE config / experiment or a full configuration document, for inference in the public-checkpoint mode                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `hf_snapshot.py`                                                                                                                                                                                                                             | the route environment (`cosmos3` package + torch/safetensors/huggingface_hub)       | training DCP checkpoint → published diffusers snapshot                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `export_model.py`                                                                                                                                                                                                                            | the route environment                                                               | legacy main 1e411d46cb9's `scripts/export_model.py` (G2a copy, 2026-10-31; re-copied 2026-11-02 with the `--cosmos3-nano-sim-bimanual*` / `--cosmos3-nano-sim-auto*` causal-manifest flags): training experiment + DCP → the flat HF export (`config.json` document, `model-*.safetensors`, `model.safetensors.index.json`, `checkpoint.json`); **stream-only** (weights streamed from the DCP through `checkpoint.formats.checkpoint_readers`, no model construction); inputs as in legacy: a local or an `s3://` DCP (read through `checkpoint.storage.s3_filesystem.S3StorageReader`; the `--cosmos3-nano-sim-bimanual` / `--cosmos3-nano-sim-auto` exports need a local materialized checkpoint), reasoner weights from a local path, the HF cache, or -- with `--download-reasoner-checkpoint` (+ `--reasoner-checkpoint-cache-root`) -- synced from the configured S3 URI into the local export cache |
| `export_config.py`, `export_config_store.py`, `export_train_config.py`, `export_schemas.py`, `prepare_student_config.py`, `multiview_export.py`                                                                                              | the route environment                                                               | the legacy config-side export chain, copied with import rewrites only (`distillation_export.py`, `multiview_captions.py`, `public_model_config.py`, `export_config_utils.py` are their helpers)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `cosmos3_nano_sim_auto_export.py`, `cosmos3_nano_sim_bimanual_export.py`, `cosmos3_nano_sim_bimanual_action_contract.py`, `cosmos3_nano_sim_bimanual_unified_contract.py` (+ the two `*.schema.json`, `cosmos3_nano_sim_bimanual_export.md`) | the route environment                                                               | legacy main's causal-manifest side of the export (G2a re-copy, 2026-11-02): the Sim-Auto and Sim-Bimanual manifests `export_model.py` derives from the resolved training config and the local DCP tree; import rewrites only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `radar_vae_export.py`                                                                                                                                                                                                                        | the route environment                                                               | the radar codec bundle `hf_snapshot.py --radar-tokenizer-checkpoint` writes as `radar_vae/` (config.json + FP32 `diffusion_pytorch_model.safetensors` with the latent statistics), read back with `inference/loading/radar.py` before the export returns                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `lidar_vae_export.py` (+ `lidar_vae_export.md`)                                                                                                                                                                                              | the route environment                                                               | legacy main's LiDAR-VAE re-export that `export_model.py` runs when the export carries a `lidar` config: constructs the LiDAR tokenizer from the model config (local `vae_path`; no S3 on the route) and re-saves the complete inference VAE + stats -- the one weight-touching step of the config side (G2a re-copy, 2026-11-02)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |


## `hf_snapshot.py`: DCP checkpoint → diffusers snapshot

```bash
python -m cosmos_framework.tools.export.hf_snapshot \
    --checkpoint /tmp/run/checkpoints/iter_000002000/model \
    --base-snapshot /tmp/snapshots/Cosmos3-Nano \
    --output /tmp/exports/my-finetune \
    [--model-config model.json] [--no-ema] [--dtype bf16] [--max-shard-size-gib 5] [--repo-id org/name]
```

Copy the DCP checkpoint and the base snapshot to the compute node's local disk (`/tmp`) first and write the export
there; reading tens of gigabytes from Lustre is the slow part. Move the finished snapshot afterwards.

What it writes, and where each step comes from:

- `transformer/diffusion_pytorch_model*.safetensors` (+ index when split): the checkpoint's `net_ema.` tensors when the
  checkpoint has them (`--no-ema` selects `net.`), renamed with the legacy forward map
  (`checkpoint/formats/diffusers_export._network_to_diffusers_key`), floating tensors cast to `--dtype` (bf16 as the
  legacy conversion), split into 5 GiB shards with the legacy file names and index
  (`checkpoint/formats/checkpoint_readers.stream_safetensors_checkpoint`). The vision tower
  (`language_model.visual.*`) and the positional cache (`latent_pos_embed.*`) are not transformer tensors and are not
  written.
- Everything else is copied from `--base-snapshot`: `vae/`, `scheduler/`, the tokenizer files, `vision_encoder/`,
  `sound_tokenizer/`, `model_index.json`, the preprocessor configs, `assets/`, and both `config.json` files.
  `--model-config` replaces the root `config.json`'s `model` block with a document produced in the training
  environment (the block `scripts/export_model.py` composes from the experiment).
- `model.safetensors.index.json` (the root alias index) and `modular_model_index.json` are regenerated with the legacy
  writers from the files actually written.
- `export_summary.json`: namespace, dtype, tensor count, dropped source tensors, copied files.

Before writing anything the tool proves the checkpoint is the base snapshot's architecture: every exported tensor name
must exist in the base `transformer/` index with the same shape and dtype, and the base index must have no tensor the
checkpoint lacks. A checkpoint that changed the architecture, carries a trained vision tower, or targets a non-empty
output directory is refused with the offending names.

### Radar fine-tunes: `--radar-tokenizer-checkpoint`

No published base ships radar heads or a radar codec. For a camera + radar fine-tune of a published base (the GTC Berlin
Nano + front radar run, fine-tuned from `Cosmos3-Nano-Transfer-Auto`):

```bash
python -m cosmos_framework.tools.export.hf_snapshot \
    --checkpoint /tmp/run/checkpoints/iter_000036000/model --no-ema \
    --base-snapshot /tmp/snapshots/Cosmos3-Nano-Transfer-Auto \
    --radar-tokenizer-checkpoint /tmp/radar/iter_000040000_raw.pt --radar-tokenizer-config radar_tokenizer_v8 \
    --radar-fps 20 --radar-codec-dtype bfloat16 \
    --model-config /tmp/exports/radar-only-30k-model.json \
    --output /tmp/exports/nano-auto-front-radar
```

`--model-config` is required with `--radar-tokenizer-checkpoint`: the training recipe's `model` block, as
`scripts/export_model.py` composes it from the radar experiment (a flat stage-1 export carries it in its own
`config.json`, so it needs no flag). Without it the root `model.config` would be the base's plus the three radar
declarations, and the settings the inference route reads from the document alone (`radar_attends_captions`,
`radar_patch_spatial_hw`, `radar_independent_inference_noise`) would silently come from the base or the code's defaults
instead of the recipe. The export refuses, naming what is missing, when the document lacks any of
`config.radar_state_ch`, `config.radar_fps`, `config.radar_tokenizer`, `config.radar_independent_inference_noise`,
`config.diffusion_expert_config.radar_patch_spatial_hw` (null is accepted: the camera's patch size) or
`config.multiview_attention.mask.radar_attends_captions`.

The GTC Berlin Nano + front radar recipe (`cosmos3_nano_auto_release_radar_only_30k` and its 100k continuation,
`configs/base/experiment/generator/multiview/av/nano_auto_release_radar_joint.py`, added by
tracked change) declares, and so the document must
carry:

| setting                                           | value                                                                                           |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `radar_state_ch`                                  | 128                                                                                             |
| `radar_fps`                                       | 20                                                                                              |
| `radar_tokenizer`                                 | the v8 tokenizer (`radar_tokenizer_v8`, 40k RAW weights), encoded in `bfloat16`                 |
| `radar_independent_inference_noise`               | `false` (the recipe leaves the default)                                                         |
| `diffusion_expert_config.radar_patch_spatial_hw`  | `null`: the camera's patch size (2), so the radar heads take 128 x 2 x 2 = 512 values per patch |
| `multiview_attention.mask.radar_attends_captions` | `true` (the recipe leaves the default)                                                          |
| `radar_sensor_embedding_slots`                    | unset: front radar, no per-sensor embedding                                                     |

- `transformer/` gains `radar_proj_in.*` / `radar_proj_out.*` (from `radar2llm` / `llm2radar`), shaped by the network
  constructor (`diffusers_export.radar_tensor_shapes`); every other tensor is still checked against the base.
  A surround-radar document (`radar_sensor_embedding_slots` > 0: front + corners) also gains
  `radar_sensor_embed.weight` `[slots, hidden]`; a front-radar document gets no embedding.
- `radar_vae/` holds the codec: the local tokenizer checkpoint read with its strict loader (keys, shapes, the
  `phase_plus_a` signature, the embedded latent statistics), written as FP32 safetensors and read back with the
  inference loader.
- The root `model.config` declares `radar_state_ch`, `radar_fps` and `radar_tokenizer`, which the inference route binds
  the codec from.
- `--radar-codec-dtype` is the codec's compute dtype at inference and must be the one the DiT was trained with (the
  Berlin run encodes radar in bfloat16). `--radar-fps` is the scan rate the DiT placed radar on (20 Hz for the ARS 620).
- A checkpoint with radar heads but no `--radar-tokenizer-checkpoint`, or a document that declares radar without one, is
  refused before anything is written. A failure after the first write (the radar bundle, a shard, the base copy, the
  config files) removes what the run created: the output directory itself when it did not exist, else its contents.
- A surround-radar snapshot (`radar_sensor_embedding_slots` > 0) loads only with the network module of tracked change (the
  per-sensor embedding `radar_sensor_embed`); this export's round-trip test attaches the embedding by hand. A surround
  snapshot exported earlier without the training document lost its sensor embedding and must be re-exported with
  `--model-config`.

#### Scoring a radar snapshot with RadarBench

The inference route's opt-in `radar.write_radar_bench_clip` writes `radar_bench_clip.npz` in RadarBench's **legacy** clip
format only (point clouds of the generated and real scans, scored by RadarBench's legacy metrics). It carries no Strict F1 /
ceiling v2 inputs (`doppler_ambiguity_mps`, `ego_speed_mps`, `radar_history_scans`, `ceiling_v2_counts`) and no
density-matched cutoff declaration, so RadarBench reports no Strict F1 / ceiling headline for it. Those inputs are to be
supplied by an evaluation-side adapter in RadarBench that calls the framework's KPI scorer; that adapter is a follow-up and
is not part of the export or the inference route. A radar control that is not local (`s3://`) is read through boto3; a
read error (`ClientError`, connection failure) is logged and named in `radar_bench_error` like any unreadable archive, and
the finished generation is kept.

Scope (plan `users/pzeren/rf030_docs/export_plan.md`, D-EX-1..6): same-architecture fine-tunes of a published base
(Stage 0/1 of the Sim products). Distilled students need the model-config document (`fixed_step_sampler_config`) and
the `FlowMatchEulerDiscreteScheduler` scheduler metadata the legacy `convert_model_to_diffusers.py --distilled-scheduler`
branch writes; vLLM-Omni manifests (`cosmos3_nano_sim_auto`, Sim-Bimanual contracts) are served by the
legacy export chain copied into this package (`export_model.py` and its config side, `convert_model_to_dcp.py`,
`convert_model_to_diffusers.py`; G2a / G2b, 2026-10-31).

Verification of the Nano round trip (public snapshot → legacy `convert_model_to_dcp.py` → this tool → tensor-identical
snapshot → route bit-exact) is recorded in `users/pzeren/rf030_docs/export_e2/`.

### `export_model.py --no-stream-weights`: the old option and its streamed equivalent

Legacy `scripts/export_model.py` had two ways to write the weights of the flat HF export. The framework keeps one, the
streamed one, and refuses `--no-stream-weights` before any output is written (`_refuse_route_narrowings`). This is an
interface narrowing with a documented equivalent, not a second implementation of the old path.

| Legacy invocation                                   | What it did                                                                                                                                                                                                                                    | Framework equivalent                                                                                                                                                                                 |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `export_model.py ...` (default, `--stream-weights`) | reads tensors from the DCP and writes the shards without constructing the model; one process or `torchrun` workers                                                                                                                             | the same command on `tools/export/export_model.py` (same flags, same outputs)                                                                                                                        |
| `export_model.py --no-stream-weights ...`           | builds `Cosmos3OmniModel` from the experiment, `dcp.load`s the checkpoint into it and writes with `save_pretrained`; one process only (`torchrun` workers are refused); the option's own help text is "Disable only for compatibility testing" | drop the flag: the streamed export of the same experiment and checkpoint. Every other flag keeps its meaning (`--config-only`, `--vit`, `--use-ema-weights`, the reasoner and causal-manifest flags) |

The old option had no user in the repository: no workflow document, script, test or CI job passes it. With the default
`--skip-source-video-tokenizer` it cannot start in legacy either: `_build_runtime_model_dict` calls
`_build_export_model_dict(model_dict)` without its required keyword argument, a `TypeError` before the model is built
(read from the code at legacy main; not executed). It runs only together with `--no-skip-source-video-tokenizer`, which
constructs the real video tokenizer.

Behaviour of the model-construction path that the streamed export does not reproduce (read from the two branches of
the legacy script; the old path was not executed for this comparison):

| Model-construction path                                                                                                                                                 | Streamed export                                                                                                                                             | Needed for the export workflow?                                                                                                                                                                                                                               |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The checkpoint must hold every parameter of the model built from the experiment: a key the DCP lacks fails the load at export time                                      | No model is built, so there is no expected key set; the export holds what the DCP's selected namespace holds                                                | No: the same mismatch surfaces when the export is loaded into the model. The causal-manifest exports (`--cosmos3-nano-sim-bimanual*`, `--cosmos3-nano-sim-auto*`) keep their own inventory check on the streamed shards (`assert_source_interactive_weights`) |
| Only the model's own parameters are saved; other `net.*` tensors of the DCP are dropped                                                                                 | Every tensor of the selected namespace is exported                                                                                                          | No                                                                                                                                                                                                                                                            |
| `--use-ema-weights` on a checkpoint without EMA tensors fails                                                                                                           | Falls back to the `net.` namespace (`checkpoint_readers.DcpCheckpoint`)                                                                                     | No; check the checkpoint for `net_ema.` tensors when the EMA weights are the point of the export                                                                                                                                                              |
| Floating tensors are saved in the precision of the constructed model (`config.precision`)                                                                               | Floating tensors are written as bf16                                                                                                                        | No: bf16 is what the default legacy export wrote                                                                                                                                                                                                              |
| An omitted reasoner is restored through the model's own loader (`_complete_reasoner_weights_for_export`); tied weights and the shard layout come from `save_pretrained` | The reasoner tensors are streamed from the reasoner snapshot through the same weight converters (`include_reasoner`); shards are split by the stream writer | No; the two artifacts were not compared tensor by tensor, because the old path has no runnable default                                                                                                                                                        |

No behaviour of the old path is required by a documented workflow, so nothing is implemented for it. A consumer that
needs one of the rows above (for example a strict key check at export time) is a new requirement on the streamed
export, not a port.

### Loading contract of the exported artifacts

The exports keep the identities legacy serialized; they are strings in the artifact, not imports. Exporting and loading
back needs neither `packages/cosmos3` nor `projects/cosmos3/cosmos3` (executed with those roots and the three plugin
packages refused in every interpreter; record in `users/pzeren/rf030_docs/followup_16489/export-independence.md`).

| Artifact                                                               | Serialized identity                                                                                                                                                                                                                                                                              | Loaded by                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| flat HF export (`export_model.py`)                                     | `model_type: "cosmos3_omni"`; `auto_map` naming `cosmos3.model.Cosmos3OmniConfig` / `cosmos3.model.Cosmos3OmniModel`; the `model` document in public aliases (the model class stays `projects.cosmos3.cosmos3.models.omni_mot_model.OmniMoTModel` / `…omni_mot_causal_model.OmniMoTCausalModel`) | the framework: `convert_model_to_dcp.py --checkpoint-path <dir> --config-file <dir>/config.json`, and the inference loader for the `model` document. The `auto_map` strings are provenance only: `transformers`' `trust_remote_code` loader does not accept a three-part module reference (`ValueError: too many values to unpack`, with or without the legacy package importable), so no remote-code consumer depends on them |
| diffusers snapshot (`hf_snapshot.py`, `convert_model_to_diffusers.py`) | `model_type: "cosmos3_omni"`, `architectures: ["Cosmos3ForConditionalGeneration"]`, no `auto_map`                                                                                                                                                                                                | the framework: the inference route and `convert_model_to_dcp.py`. External `transformers` consumers: `import transformers_cosmos3` (the `transformers-cosmos3` plugin registers `cosmos3_omni` with `AutoConfig`), then `AutoConfig.from_pretrained`; stock `transformers` without the plugin does not know the model type. The same import also reads the flat export's `config.json`                                         |
