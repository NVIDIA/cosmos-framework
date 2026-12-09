# LiDAR tokenizer fixtures

Default assets live on GCS (S3 API):

- Checkpoint: `s3://bucket/lidar/tokenizer/checkpoints/ckpt.pt`
- Latent stats: `s3://bucket/lidar/tokenizer/latent_stats.pt`
- Samples: `s3://bucket/lidar/data`
- Credential: `credentials/gcp_checkpoint.secret`

The data root follows the LidarGEN layout:

```text
data/
├── lidar/<key>.tar
├── hdmap/<key>.tar
└── metadata/<key>.npz
```

## Overriding the defaults

- `LIDAR_TOKENIZER_CKPT`
- `LIDAR_TOKENIZER_LATENT_STATS`
- `LIDAR_TOKENIZER_DATA_ROOT`
- `LIDAR_TOKENIZER_CREDENTIAL_PATH`

To keep private local copies under this gitignored directory instead:

```bash
python -m cosmos_framework.data.tokenizer.lidar.provision_test_assets \
  --checkpoint-root /path/to/lidar_tokenizer \
  --data-root /path/to/lidar/data
```

Or set `LIDAR_TOKENIZER_CHECKPOINT_ROOT` and `LIDAR_TOKENIZER_DATA_ROOT`.

## Running

CPU tests (data loading and preprocessing) need network access when using S3:

```bash
pytest -q projects/cosmos3/cosmos3/data/tokenizer/lidar/preprocessing_test.py
```

The reconstruction test is L1 and needs CUDA plus `natten`:

```bash
pytest -q projects/cosmos3/cosmos3/runtime/manifests/lidar_reconstruction_test.py --L1 -k reconstruction -s
```

Set `SKIP_LIDAR_RECONSTRUCTION_TEST=1` to force-skip loading the multi-GB checkpoint.
