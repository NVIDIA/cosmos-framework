# Change log

## Unreleased

- The public package now follows the Framework source layout. For direct
  Python imports, consult the [package map](docs/code_structure.md).
- File-based inference regenerates outputs by default. Pass `--resume` to
  reuse successful outputs with matching receipts. Use a fresh output
  directory when changing the number of outputs or comparing runs.
- For checkpoint migration, keep the original run configuration with its
  DCP checkpoint. Follow the [export instructions](docs/training.md) before
  using a trained checkpoint for inference. A previous training run's DCP
  directory and an exported model directory serve different purposes.

## 1.2.2 (May 14, 2026)

- New features
  - Add action policy closed-loop evaluation.

## 1.2.1 (May 08, 2026)

- New features
  - Add [action policy post-training (SFT)](./docs/training.md).

## 1.2.0 (May 05, 2026)

- New features
  - Add action modalities (Forward Dynamics, Inverse Dynamics, Policy) for Cosmos3-Nano model.
  - Upgrade Cosmos3-Nano checkpoint to improve T2V, I2V quality.

## 1.1.1 (May 01, 2026)

- New features
  - Add DCP checkpoint conversion/inference.

## 1.1.0 (April 29, 2026)

- New features
  - Add [Post-Training (Supervised Fine-Tuning)](./docs/training.md).
