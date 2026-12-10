# Cosmos3-Nano-Sim-Bimanual causal export

Pass `--cosmos3-nano-sim-bimanual` to produce a vLLM-Omni-compatible two-stage export. The
exporter derives the manifest from the resolved experiment configuration and
the checkpoint path and contents. This includes checkpoint identity, chunk and
cache settings, architecture, tokenizer compression, mRoPE, sampler, and
conditioning metadata. For an action-generation model,
it emits `conditioning.mode="action"` and derives the action contract from the
resolved training experiment. AgiBot and HandPose contracts use checked-in statistics;
camera-pose contracts derive their affine scaling directly from the resolved
`CameraDatasetSharded` config. For an action-free Cosmos3-Nano-Sim-Transfer model,
it emits `conditioning.mode="control_video"` with the fixed edge, blur, depth,
and segmentation hint contract required by vLLM-Omni, and validates that neither
the model config nor checkpoint contains action generation weights.

Frozen pre-unification YAM datasets are exported as three 20D embodiments:
`abc_yam`, `molmoact2_yam`, and `xdof_yam`. They share model domain 16 and the
same left-arm/right-arm field layout, but retain their separate checked-in
normalizers under `datasets/action/legacy/normalizers`. Only the exact legacy
dataset targets are recognized. The unified `yam_dataset` classes have different
coordinate semantics and must not be substituted when exporting a checkpoint
trained with the frozen implementations.

`HandPoseDataset` exports the 57D `hand_pose` embodiment on domain 3 when its
resolved config uses `wrist_plus_finger_tips`, backward-framewise poses, rot6d,
and `quantile_rot`. The layout contains camera motion, right wrist motion, five
right fingertip positions in the right wrist frame, then the corresponding left
hand fields. Its normalizer uses the pinned
`hand_pose_backward_framewise_rot6d.json` statistics. Other keypoint selections
have different action widths and are rejected.

The target AgiBotWorld and GEAR dataset classes currently default to the same
`agibot_backward_framewise_rot6d.json` statistics. If a resolved GEAR LazyCall
explicitly selects the legacy GEAR statistics instead, the contract records a
separate normalizer for that embodiment even though both use model domain 15.
Camera forward-dynamics experiments use a 9D `camera_pose` embodiment entry:
translation followed by rot6d, domain 2, with `translation_scale` and
`rotation_scale` recorded in the resolved config excerpt. AgiBot entries use
their 29D layout and domain 15. Because raw dimension, layout, domain, and
normalizer are recorded per embodiment, one jointly trained checkpoint may
publish camera, HandPose, AgiBot, and legacy YAM entries in the same action contract.

An action checkpoint may also publish a supported embodiment that is absent
from the resolved experiment by passing `--cosmos3-nano-sim-bimanual-add-embodiments`.
This option augments the resolved descriptors; it does not change the model
configuration used to construct or load the checkpoint. The exporter assumes
the caller has verified that the checkpoint supports every added embodiment.
For an added `camera_pose` descriptor, the camera normalization scales default
to translation `10` and rotation `1` and can be set explicitly with
`--cosmos3-nano-sim-bimanual-camera-translation-scale` and
`--cosmos3-nano-sim-bimanual-camera-rotation-scale`. Added `agibotworld` descriptors use
the pinned `agibot_backward_framewise_rot6d.json` statistics.

```bash
python -m cosmos3.scripts.export_model \
  --config-file projects/cosmos3/cosmos3/configs/simulation/config.py \
  --experiment demo_stage2_tfdcm_chunk2_embodiment_a_agibot_480p \
  --checkpoint-path /path/to/iter_000004000/model \
  -o /path/to/stage1 \
  --cosmos3-nano-sim-bimanual
```

The runtime KV window comes from `model.config.kv_cache_inference_size`. When
the experiment leaves it unbounded, the exporter uses 96 latent frames. Pass
`--cosmos3-nano-sim-bimanual-window-frames` to override either value.

To make the artifact advertise both main embodiments regardless of which one
the experiment declares:

```bash
python -m cosmos3.scripts.export_model \
  --config-file projects/cosmos3/cosmos3/configs/simulation/config.py \
  --experiment causal_8b_sf_dmd_max_4step_cam_chunk4_480p_961f \
  --checkpoint-path /path/to/iter_000001600/model \
  -o /path/to/stage1 \
  --cosmos3-nano-sim-bimanual \
  --cosmos3-nano-sim-bimanual-add-embodiments agibotworld camera_pose \
  --cosmos3-nano-sim-bimanual-camera-translation-scale 10 \
  --cosmos3-nano-sim-bimanual-camera-rotation-scale 1
```

For action-generation models, Stage 1 publishes `cosmos3_nano_sim_bimanual_manifest.json`
plus `cosmos3_nano_sim_bimanual_action_sources/`, containing the resolved action-config
excerpt and strict JSON Schema. AgiBot exports additionally bundle byte-exact
source statistics. Normalizer provenance is pinned automatically to the
current the internal repository revision, and the exporter rejects statistics files that
differ from that revision. Camera-pose normalization is self-contained in the
contract and resolved config excerpt. For Transfer models, only the manifest
and tensor inventory sidecars are published. Stage 2 automatically consumes
and verifies the applicable files when converting the Stage-1 directory, then
removes `cosmos3_nano_sim_bimanual_manifest.json` from the final Diffusers output. It writes
the complete `conditioning` object only to `transformer/config.json` and
selects `Cosmos3NanoSimTransferPipeline`; discovery metadata intentionally omits
the conditioning contract so vLLM-Omni has a single immutable source.

## Naming and existing exports

The shared `--cosmos3-nano-sim-bimanual` flag enables causal export for both
Cosmos3-Nano-Sim-Bimanual and Cosmos3-Nano-Sim-Transfer. Variant selection
continues to come from the resolved checkpoint: action conditioning selects
`Cosmos3NanoSimBimanualPipeline`, and control-video conditioning selects
`Cosmos3NanoSimTransferPipeline`. Both model indexes use the selected class.
Shared sidecars retain the `cosmos3_nano_sim_bimanual` prefix for both variants;
transformer and root configuration use `cosmos3_nano_sim_bimanual`, while model
indexes use `_cosmos3_nano_sim_bimanual` for discovery metadata.

Run Stage 2 on the Stage-1 output directory:

```bash
python -m cosmos3.scripts.convert_model_to_diffusers \
  --checkpoint-path /path/to/stage1 \
  -o /path/to/diffusers
```

Legacy export flags, helper module names, and artifact metadata are no longer
accepted. Regenerate old exports from the original checkpoint through both
stages into fresh directories. Conversion rejects legacy markers before
falling back to ordinary Cosmos3 conversion. Artifact schema v1, action schema
v3, tensor layouts, behavioral hashes, and normalization semantics are unchanged.

`fixed_step_sampler_config.t_list` contains the constant inference schedule (two or
four steps). For SF-DMD forward dynamics, export the experiment's generated-frame
schedule: `[1.0, 0.8333333333333334]` for step42. Frame zero is supplied by the
conditioning image; this export does not preserve unconditional frame-zero sampling.
`window_frames: null` means full history with zero sinks; finite windows keep
existing behavior. The production unified 59D action contract uses action schema 5.
