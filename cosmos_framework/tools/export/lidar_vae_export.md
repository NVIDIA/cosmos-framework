# Export the V1.2 LiDAR VAE

Full joint-camera/LiDAR exports package the encoder and decoder together in both
the intermediate HF checkpoint and the final Diffusers checkpoint:

```text
lidar_vae/
  config.json
  diffusion_pytorch_model.safetensors
```

This is a weights-and-configuration component. It does not yet provide a
Diffusers `from_pretrained()`/`encode()`/`decode()` class or pipeline integration.
The current vLLM-Omni encoder loader still expects `lidar_encoder/`; using these
new joint artifacts with vLLM-Omni requires a later loader update. Existing
artifacts are not migrated in place.

## Convert a checkpoint

Run in the the internal repository Cosmos3 environment, with access to the tokenizer
checkpoint referenced by the joint experiment. Use fresh output directories if
the old output contains `lidar_encoder/` or `lidar_decoder/`.

```bash
python -m cosmos3.scripts.export_model \
  --checkpoint-path "$COSMOS3_JOINT_DCP" \
  --config-file "$COSMOS3_JOINT_CONFIG" \
  --backbone-type cosmos3_multiview \
  -o "$COSMOS3_JOINT_HF"

python -m cosmos3.scripts.convert_model_to_diffusers \
  --checkpoint-path "$COSMOS3_JOINT_HF" \
  -o "$COSMOS3_JOINT_DIFFUSERS"
```

For module-based experiment configs, also supply the experiment selector used
by the original DCP export. No LiDAR-specific CLI flags are required.

DCP → HF loads the reference tokenizer once with its normal strict checkpoint
validation and embedded latent statistics. HF → Diffusers checks the complete
VAE inventory, shapes, precision, and metadata before loading the transformer,
then copies the component unchanged. It does not fetch a replacement tokenizer
when assets are missing. Older encoder-only HF exports must be re-exported from
DCP. Camera-only conversion and `--config-only` retain their existing behavior;
config-only output contains no usable VAE weights.

## Tensor and configuration contract

The safetensors file contains the reference `encoder.*`, `quant_conv.*`,
`post_quant_conv.*`, and `decoder.*` state, their persistent buffers, and one
shared copy of `coords`, `latent_mean`, and `latent_std`. Floating-point tensors
remain contiguous FP32 even when the transformer is exported as BF16. Optimizer
and training-wrapper state are excluded.

The JSON stores the full network constructor configuration, including default
arguments and decoder overrides, plus the V1.2 projection, latent channels,
compression, FPS, streaming settings, dtype, posterior-mean policy, and
`apply_validity_mask`. The range projection contains the validity threshold.
Explicit architecture settings and shared metadata must agree with the
transformer's `multiview.lidar` contract.

The VAE is intentionally absent from `model.safetensors.index.json`,
`model_index.json`, and `modular_model_index.json`. The root weight index remains
an index for transformer/vision-encoder loading, and the pipeline indexes do not
advertise an executable LiDAR class.

Future runtime consumers must preserve the reference behavior:

- Encode the posterior mean and normalize it as `(latent - latent_mean) / latent_std`.
- Before decoding, undo normalization as `latent * latent_std + latent_mean`.
- Production latents have shape `[B, 128, T, 8, 113]`. The raw network decoder
  returns `[B, 3, T, 128, 1808]`: normalized range, normalized intensity, and
  validity logits. These are not metric-output tensors.
- Apply reference range/intensity conversion and sigmoid validity handling,
  using the saved range span, mask setting, and probability threshold. Follow the
  saved streaming chunk/context settings for long sequences.
- Recover the 1800 semantic columns with the reference inverse width transform,
  which removes four circular-padding columns from each side. Do not resize the
  decoder output. Point-cloud conversion and previews remain runtime work.

## Validation

The CPU tests use a small instance of the actual reference VAE architecture and
synthetic weights. They cover complete export, exact value preservation,
constructor defaults, malformed tensors/configuration, migration errors, and
conversion/index behavior. They do not execute attention or generation kernels.

```bash
uv run pytest cosmos_framework/tools/export/lidar_vae_export_test.py \
  cosmos_framework/tools/export/multiview_export_test.py cosmos_framework/tools/export/export_model_test.py
```

After running both export stages on a production checkpoint, validate the
saved component and exact tensor equality in the same environment:

```python
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from cosmos3.scripts.lidar_vae_export import LIDAR_VAE_WEIGHTS, validate_lidar_vae

hf = Path(os.environ["COSMOS3_JOINT_HF"])
diffusers = Path(os.environ["COSMOS3_JOINT_DIFFUSERS"])
metadata = json.loads((hf / "config.json").read_text())["multiview"]["lidar"]
source = validate_lidar_vae(hf, metadata)
converted = validate_lidar_vae(diffusers, metadata)
expected = load_file(source / LIDAR_VAE_WEIGHTS)
actual = load_file(converted / LIDAR_VAE_WEIGHTS)
assert expected.keys() == actual.keys()
for name, tensor in expected.items():
    assert torch.equal(tensor, actual[name]), name
print(f"Validated {len(expected)} VAE tensors without precision changes")
```

Production-checkpoint validation requires the real checkpoint and remains
separate from synthetic CPU test results. No generation or visual comparison is
required for this packaging change.
