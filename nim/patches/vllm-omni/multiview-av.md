# Multiview serving

The engine base builds the multiview runtime from the vLLM-Omni revision
pinned in the [engine Dockerfile](../../engine-base/Dockerfile).

## Cosmos3 patch

`multiview-av-cosmos3-integration.patch` (`transfer.py` only) routes
staged MP4 controls and RGB inputs through
`cosmos3_serving.generator.media.decode_video_frames` and its codec policy (software VP8/VP9/AV1,
NVDEC H.264/HEVC/MPEG-4). The engine's ImageIO cannot read these MP4s, so
without the patch every multiview request fails. Upstream's ImageIO path is
removed, and a missing `cosmos3_serving` raises `ImportError`, so it cannot live
in the fork.

## Runtime contract

The checkpoint's `multiview` object accepts only `cameras`,
`cross_view_past_window_seconds`, `rig_view_embedding`, `inference_defaults`,
and, for joint exports, `lidar` and `lidar_latent_patch_size_hw`. Legacy schema
versions, backend settings, caption aliases and attention switches are rejected.
Never rewrite old checkpoint metadata at startup to bypass this validation.

Backend overrides are `maskless` and `triton`. An absent override selects
maskless when bundled FA2/FA3/FA4 is available, otherwise Triton. The runtime
passes the variable through untouched for multiview, so the engine rejects an
empty or unknown value. The former `fa4` strategy is
invalid; Blackwell maskless still uses bundled FA4 kernels.

Multiview environment knobs, for multiview only (other variants drop them with a
warning):

- `COSMOS3_MEMORY__OFFLOAD_MODE=layer` selects multiview layer offload as one
  setting that combines DiT layer offload and VAE tiling. VAE tiling has no separate variable.
- The runtime validates `COSMOS3_MEMORY__OFFLOAD_MODE`,
  `VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS` and `VLLM_OMNI_COSMOS3_FUSED_INDEXED_MERGE`
  at startup, and sets `VLLM_OMNI_COSMOS3_MASKLESS_KERNEL` itself from the
  attention backend rule, ignoring a user value.
- `VLLM_OMNI_COSMOS3_MULTIVIEW_BACKEND`, `..._MULTIVIEW_OUTPUT_TRANSPORT`,
  `..._MULTIVIEW_VAE_OFFLOAD`, `..._MASKLESS_HEAD_GROUPS`, `..._SAGE_MIN_KEYS`
  reach the workers unchanged; the engine alone validates them.
  `VLLM_OMNI_SEACACHE_HISTORY_DEVICE` does the same on every variant.

Multiview has its own registered preprocessor and postprocessor. The latter
processes one camera at a time into the final CPU buffer (BF16 NumPy output
in 16-frame chunks, uint8 when `preserve_uint8_video` is set) and preserves
numeric LiDAR separately. The runtime disables engine guardrails with
`model_config={"guardrails": False}` and retains its own guardrail workflow.

The public API remains WSM-controlled camera or joint camera/LiDAR
T2V/I2V, with canonical camera ordering, subsets, per-camera videos, and
2–401 requested frames. Captions come only from per-view prompts; a
top-level prompt is rejected. Public negatives map exclusively to
`per_view_negative_prompt`; the strict runtime rejects shared negatives.
Joint requests explicitly set `lidar.return_output=true` and may add measured
LiDAR conditioning through `lidar.condition` and `num_conditional_sweeps`.

SeaCache is the multiview default. Set `COSMOS3_ACCELERATION__CACHE_BACKEND=none`
to disable it. Layer-offload profiles enable VAE offload and use host memory
for cache history. The default multiview request timeout is four hours.

## Verification and release

The serving build runs the engine base's `verify_image.py`, then applies the
Cosmos3 patch with `git apply --check`, so the build fails if it no longer applies.
`transfer.py` is not hashed in the engine provenance, so the later
`verify_image.py` runs still pass against the base manifest. Native vLLM,
dependency, engine version and snapshot checks remain enabled.
