# LiDAR tokenizer

This package contains TransformerVAE tokenizers for LiDAR range-map videos.

## V0: 16x range-only tokenizer (legacy)

Inference-only, checkpoint-compatible. Expects normalized range maps with shape
`[B, 1, T, 128, 1024]` and produces latents `[B, 128, T, 8, 64]` (16x spatial,
1x temporal).

```python
from cosmos_framework.runtime.manifests.lidar_tokenizer_v0 import (
    LidarTokenizerV0Interface,
)

tokenizer = LidarTokenizerV0Interface()
latents = tokenizer.encode(range_video)
reconstruction = tokenizer.decode(latents)
```

Hydra name: `lidar_tokenizer_v0`.

## V1: range + intensity + mask tokenizer

Expects `[B, 3, T, 128, 3600]` (metric range, unit intensity, mask), produces latents
`[B, 128, T, 16, 225]` (**8×16** spatial / 1× temporal), and decodes to
`[B, 3, T, 128, 3600]` (metric range, unit intensity, mask logits).

Compression is asymmetric: patch `2×4` plus two 2×2 merges → H/8, W/16 on the
native 3600-column range map (no azimuth downsample).

The interface and training wrapper own the configured metric range bounds and
perform network normalization internally. The preprocessor leaves range in
metres and intensity in `[0, 1]`; mask is an explicit `{0, 1}` channel.

```python
from cosmos_framework.runtime.manifests.lidar_tokenizer_v1 import (
    LidarTokenizerV1Interface,
)
from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    prepare_lidar_video_3ch,
)

# video: [3, T, 128, 3600] from prepare_lidar_video_3ch(...)
tokenizer = LidarTokenizerV1Interface(load_checkpoint=False, device="cpu")
latents = tokenizer.encode(video.unsqueeze(0))       # [1,128,T,16,225]
recon, validity = tokenizer.decode(latents, return_validity=True)  # recon [1,3,...]
```

There is no default checkpoint for this interface: the V1 family is a family,
and V1.1 and V1.2 differ in both architecture and canvas, so a caller loading
weights names them. Hydra reaches them by recipe --
`lidar_tokenizer_v1_r105_b1800_symmetric` and `lidar_tokenizer_v1p2_r105_b1800`
-- each pinning a checkpoint alongside the `network_config` that matches it.

A V1 checkpoint owns its latent statistics and its metric range bounds, which
the training wrapper embeds as buffers in the same model state as the weights.
There is no way to supply them separately, so the affine and the weights it
belongs to cannot be paired wrongly.

## Canonical assets

Published under `s3://bucket/lidar/`:

```text
lidar/
├── tokenizer/
│   ├── checkpoints/ckpt.pt    # V0, 16x range-only
│   ├── latent_stats.pt        # V0's stats; the only published sidecar
│   ├── v1p1/checkpoints/      # 8x8, 1800 bins; stats embedded
│   └── v1p2/checkpoints/      # 16x16, 1808 canvas; stats embedded
└── data/
    ├── lidar/<key>.tar
    ├── hdmap/<key>.tar
    └── metadata/<key>.npz
```

Credential: `credentials/gcp_checkpoint.secret`

A training checkpoint is not one of these assets: it also carries the optimizer,
scheduler and scaler state and, with EMA enabled, a second copy of every
trainable tensor under an `ema.` prefix, which is most of its size. Serving one
means copying `payload["model"]` up to a path above, minus the `ema.` keys and
keeping everything else -- the buffers, and the latent statistics and metric
range bounds the training wrapper embeds in that same state and
`parse_lidar_checkpoint_stats` reads back out of it.

## Preprocessing

### V0 (`prepare_lidar_video`)

Scatter sparse returns to a dense `[T,128,3600]` map, keep the nearest return
per group of 3 columns (`[T,128,1200]`), normalize metric range in `[5,100] m`
to `[-1,1]` with dropped rays at `-1`, prepend a duplicate of frame 0, then
nearest-resize the width to 1024. Eight sweeps therefore yield a 9-frame clip.

```python
from cosmos_framework.runtime.io.tokenizer.lidar_paths import (
    DEFAULT_DATA_ROOT,
    s3_backend_args,
)
from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    find_lidar_samples,
    load_lidar_sample,
    prepare_lidar_video,
)

backend_args = s3_backend_args()
sample = find_lidar_samples(DEFAULT_DATA_ROOT, backend_args=backend_args)[0]
frames = load_lidar_sample(sample, backend_args=backend_args)  # [8,128,3600] metric
video = prepare_lidar_video(frames).unsqueeze(0)  # [1,1,9,128,1024]
```

### V1 (`prepare_lidar_video_3ch`)

Same sparse→dense rasterization at native `[T,128,3600]` (no column downsample).
Stacks metric range, unit intensity, and sensor-valid mask into
`[3,T,128,3600]`. Network compression is **8×16** (H×W) with patch `[2,4]`.

```python
from cosmos_framework.data.tokenizer.lidar.preprocessing import prepare_lidar_video_3ch

# metric, intensity: dense [T,128,3600]
video = prepare_lidar_video_3ch(metric, intensity)  # [3,T,128,3600]
```

## Long sequences (WAN-style streaming)

Training uses **9-frame** clips (8 source sweeps + prepended frame 0). For videos up
to ~20s (~200 sweeps at 10 Hz), do **not** raise `bottleneck_3d_max_t` for a
one-shot joint-3D forward. Instead:

1. Prepare the full clip once (`prepend_first_frame=True` only at the start)
2. Call `encode_streaming` / `decode_streaming` with `chunk_frames=9`
3. Causal KV caches carry context across chunks (`bottleneck_3d_max_t` is the
   sliding temporal context window, default 32)

```python
latent = tokenizer.encode_streaming(video, chunk_frames=9)
recon, validity = tokenizer.decode_streaming(latent, chunk_frames=9, return_validity=True)
```

## Training V1

Recipe: `cosmos_framework/configs/base/experiment/tokenizer/lidar/lidar_transformer_vae.py`.

Default data source is MADS v1 via the shared multiview WebDataset path
(`lidar_tokenizer_training=True`): contiguous random windows of 8 sweeps with
frame 0 prepended → `[3, 9, 128, 3600]`. Set
`LIDAR_TOKENIZER_DATA_SOURCE=lidargen` for standalone LidarGEN tars.

```bash
# Single node
torchrun --nproc_per_node=4 --master_port=12341 -m cosmos_framework.scripts.training.train \
  --config=cosmos_framework/configs/base/experiment/tokenizer/lidar/lidar_transformer_vae.py
```

Useful env overrides: `LIDAR_TOKENIZER_MAX_ITER`, `LIDAR_TOKENIZER_BATCH_SIZE`,
`LIDAR_TOKENIZER_VIS_INTERVAL`, `LIDAR_TOKENIZER_NUM_WORKERS`,
`LIDAR_TOKENIZER_JOB_NAME`, and `LIDAR_TOKENIZER_LOAD_PATH` for optional
model-weight initialization (training starts from scratch when unset).

## Tests

The 16x reconstruction test loads the checkpoint and a real clip from S3
(falling back to provisioned local fixtures), then encodes, decodes, and asserts
MAE over the rays the encoder treats as valid. The 3-channel path has preprocessing
unit tests and a shape smoke test with random weights (`load_checkpoint=False`).
See [`test_data/README.md`](../../../data/tokenizer/lidar/test_data/README.md) for overrides and commands.
