# Cosmos3 tokenizers and encoders

This directory is the project-level home for Cosmos3 tokenizer and encoder
training, evaluation, and development code.

- `uniae/`: UniAE training, inference, evaluation, and tooling.
- `lidar_tokenizer/`: LiDAR tokenizer models, preprocessing, training, tests,
  and recipes.

Add future encoder families, such as `multiview_vl_encoder/`, as sibling
directories here.

The released Cosmos3 runtime interfaces remain in
`projects/cosmos3/cosmos3/tokenizers/`. Those adapters import implementations
from the project directories above when an implementation is internal-only.
