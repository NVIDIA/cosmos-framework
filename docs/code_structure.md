# Code Structure

<!--TOC-->

______________________________________________________________________

**Table of Contents**

- [Repository Layout](#repository-layout)
- [The `cosmos_framework/` Package](#the-cosmos_framework-package)
  - [`cosmos_framework/callbacks/`](#cosmos_frameworkcallbacks)
  - [`cosmos_framework/checkpoint/`](#cosmos_frameworkcheckpoint)
  - [`cosmos_framework/configs/`](#cosmos_frameworkconfigs)
  - [`cosmos_framework/data/`](#cosmos_frameworkdata)
  - [`cosmos_framework/datasets/`](#cosmos_frameworkdatasets)
  - [`cosmos_framework/evaluation/`](#cosmos_frameworkevaluation)
  - [`cosmos_framework/inference/`](#cosmos_frameworkinference)
  - [`cosmos_framework/inference2/`](#cosmos_frameworkinference2)
  - [`cosmos_framework/model/`](#cosmos_frameworkmodel)
  - [`cosmos_framework/tools/`](#cosmos_frameworktools)
  - [`cosmos_framework/trainer/`](#cosmos_frameworktrainer)
  - [`cosmos_framework/utils/`](#cosmos_frameworkutils)
  - [`cosmos_framework/posttrain/`](#cosmos_frameworkposttrain)
- [Supporting Directories](#supporting-directories)
- [Where to Add New Code](#where-to-add-new-code)

______________________________________________________________________

<!--TOC-->

## Repository Layout

```text
Cosmos/
├── cosmos_framework/             # Main package (training infra + inference subpackage)
│   ├── defaults/       # Public inference CLI sample defaults
│   ├── inference/      # Inference CLI, model execution and serving
│   ├── posttrain/      # RL/SFT algorithms, orchestration, workers and launchers
│   ├── ...             # Training subpackages: data, datasets, model, trainer, checkpoint, …
│   └── scripts/        # CLI entry-point scripts: train.py, _train.py, inference.py, export_model.py, …
├── packages/           # Backend shim packages: transformers-cosmos3, vllm-cosmos3
├── docs/               # User documentation (you are here)
├── docker/             # Dockerfiles for reproducible environments
├── examples/           # Runnable training / fine-tuning / inference examples
├── tests/              # Unit and integration tests
├── tools/              # Standalone CLI utilities (e.g. checkpoint conversion)
├── pyproject.toml      # uv-managed dependency manifest
├── uv.lock             # Pinned dependency graph (do not edit by hand)
└── .python-version     # Python version pin (used by uv)
```

`cosmos_framework/` is the single Python package. Training infrastructure (data, model, trainer, callbacks, checkpoint, utils, …) lives in top-level subpackages. Inference execution and serving live under `cosmos_framework/inference/`; the public CLI reads sample defaults from `cosmos_framework/defaults/`. The library-style backend shims that load Cosmos3 checkpoints into upstream ecosystems live under `packages/{transformers,vllm}-cosmos3/` (Diffusers needs no shim: diffusers ≥ 0.39 ships `Cosmos3OmniPipeline` natively).

## The `cosmos_framework/` Package

The `cosmos_framework/` package is organized around the workflow of a large-scale, distributed training run — particularly post-training and reinforcement-learning regimes — with each subpackage owning one concern.

```text
cosmos_framework/
├── callbacks/      # Training lifecycle hooks
├── checkpoint/     # Saving, loading and checkpoint conversion
├── configs/        # Training schemas, experiment configs and shared serialization
├── data/           # Dataset construction, processing, decoding and packing
├── datasets/       # Generator/reasoner datasets and data-loader implementations
├── defaults/       # Public inference CLI sample defaults
├── evaluation/     # Metrics, inference evaluation and task-specific suites
├── inference/      # Inference CLI implementation, model execution and serving
├── inference2/     # Checkpoint resolution, architecture mapping and conversion
├── model/          # Model definitions
├── parallelism/    # Distributed parallelism helpers
├── posttrain/      # RL/SFT runtime
│   ├── algorithm/  # Objectives, RL updates and reward functions
│   ├── comm/       # Communication and weight transfer
│   ├── control/    # Job orchestration, placement and lifecycle
│   ├── launcher/   # Run reservation and Slurm launching
│   ├── roles/      # Trainer, rollout, reward and other role implementations
│   └── workers/    # Worker groups and execution backends
├── scripts/        # Public command entry points
├── tools/          # In-package CLI utilities
├── trainer/        # Native training loop and pipelines
└── utils/          # Shared utilities
```

This map highlights the main workflow directories rather than every subpackage.
RL orchestration lives under `posttrain/`; there are no top-level `algorithm/`,
`communicator/`, `controller/`, `launcher/` or `workers/` directories.

### `cosmos_framework/callbacks/`

Pluggable lifecycle hooks invoked by the trainer at well-defined points (step begin/end, epoch boundary, eval, save, exception). Use callbacks for cross-cutting concerns such as wandb/W&B logging, gradient clipping, MoE stability monitoring, dataloader-state checkpointing, and learning-rate logging.

### `cosmos_framework/checkpoint/`

All checkpoint I/O lives here:

- DCP (PyTorch Distributed Checkpoint) save/load
- HuggingFace `safetensors` import/export
- Schema migration and resume-from-step logic

### `cosmos_framework/configs/`

Training schemas and shared configuration helpers:

- `configs/toml_config/` — the user-facing pydantic schema for the structured TOML interface consumed by `cosmos_framework.scripts.train --sft-toml=…`. `sft_config.py` defines `SFTExperimentConfig` (with `extra="forbid"` on every sub-model). `toml_config_helper.py` handles VFM↔VLM path remaps and OmegaConf env interpolation.
- `configs/base/` — internal LazyConfig-based experiment SKUs. `base/experiment/sft/*.py` registers Cosmos3 SFT experiments (e.g. `vision_sft_nano.py`, `vision_sft_super.py`). `base/reasoner/` contains Reasoner-specific configuration.
- `configs/core/` — shared configuration serialization and registry; its `serialization.py` defines the package root used by the public CLI defaults loader.

See [`docs/sft_config.md`](./sft_config.md) for the full field-by-field TOML reference.

### `cosmos_framework/data/`

Dataset construction, processors, augmentors, decoders, tokenizers and sequence packing.
For example, `data/generator/local_datasets/sft_dataset.py` constructs native SFT datasets.

### `cosmos_framework/datasets/`

Generator and Reasoner dataset and data-loader implementations, including
`datasets/generator/joint_dataloader.py`. Both trees are active: native SFT configs
import dataset construction from `data/` and loader implementations from `datasets/`.
Follow the imports in the relevant recipe before choosing where to extend it.

### `cosmos_framework/evaluation/`

Evaluation harnesses run against trained checkpoints — metrics, dataset-driven eval loops, and reporting. Distinct from `inference/`: evaluation is offline and metric-oriented.

### `cosmos_framework/inference/`

The public CLI at [`scripts/inference.py`](../cosmos_framework/scripts/inference.py)
delegates to `inference/runner.py`. Follow these imports for CLI changes:

- `runner.py` — CLI arguments and orchestration; imports `Inferencer` from `inferencer.py`.
- `preprocessing/omni_requests.py`, `preprocessing/requests.py` — sample/setup schemas and validation.
- `loading/`, `config/` — checkpoint loading and inference configuration.
- `inferencer.py`, `pipelines/`, `postprocessing/` — model execution and output handling.
- `services/` — serving implementations and `services/ray_serve_configs/` YAML files. The `ray/serve.py`, `ray/submit.py` and `ray/gradio.py` entry points delegate here; older YAML files remain under `ray/configs/`.

The CLI defaults loader in `preprocessing/omni_requests.py` imports `PACKAGE_DIR`
from [`configs/core/serialization.py`](../cosmos_framework/configs/core/serialization.py).
It reads `cosmos_framework/defaults/<mode>/sample_args.json`.
Negative prompt files named by these defaults resolve in the same tree.

Older modules also remain: `args.py`, `common/`, `model.py` and `inference.py`.
The loader in `args.py` imports `PACKAGE_DIR` from `common/config.py`, so it reads
`cosmos_framework/inference/defaults/<mode>/sample_args.json` instead.
Its configuration tree is `inference/configs/`, distinct from the CLI's `inference/config/`.
Both defaults trees exist; use the loader's imports to choose which one to edit.

Training-side experiment SKUs live separately at `cosmos_framework/configs/base/experiment/sft/*.py` (see [`cosmos_framework/configs/`](#cosmos_frameworkconfigs)) — not under `inference/`.

Library-style backend shims that adapt Cosmos3 checkpoints to the Transformers / vLLM ecosystems live separately under `packages/{transformers,vllm}-cosmos3/`. Diffusers needs no shim: diffusers ≥ 0.39 ships `Cosmos3OmniPipeline` / `Cosmos3OmniTransformer` natively.

### `cosmos_framework/inference2/`

Checkpoint resolution, architecture mapping and DCP/Diffusers conversion utilities.
It is not the public inference CLI; start with `scripts/inference.py` and
`inference/runner.py` for generation. See the [inference guide](inference.md).

### `cosmos_framework/model/`

Model architectures and the parallelism wrappers around them (FSDP, tensor parallel, context parallel, pipeline parallel). `model/image_editing/` currently contains only `__init__.py`, and `model/omni/`
contains only `.gitkeep`; neither provides a standalone model implementation.
Generator and Reasoner implementations live in `model/generator/` and `model/reasoner/`.

### `cosmos_framework/tools/`

CLI entry points surfaced from the package (as opposed to standalone scripts in the top-level `tools/`). Use this for utilities that need to import `cosmos_framework.*` internals.

### `cosmos_framework/trainer/`

The training loop itself — gradient accumulation, optimizer step, scheduler step, mixed-precision policy, and the dispatcher that fires callbacks. Stays narrow on purpose: model details live in `model/`, post-training objectives live in `posttrain/algorithm/`.

### `cosmos_framework/utils/`

Shared low-level helpers (logging, config loading, distributed setup, profiling). Keep this folder *thin* — anything substantial should grow into its own subpackage.

### `cosmos_framework/posttrain/`

The RL/SFT runtime owns objectives in `algorithm/`, worker execution in `workers/`,
role implementations in `roles/`, communication in `comm/`, orchestration in
`control/`, and run/Slurm launching in `launcher/`. Extend these existing directories
for post-training features. Start with the [post-training path chooser](post_training/choose_path.md).

`docs/post_training/` contains the Framework path chooser and support matrix.
`docs/posttrain/` contains synced runtime guides; follow the
[documentation editing guide](README.md) rather than editing those generated pages locally.
The Python runtime is `cosmos_framework/posttrain/`; `post_training/` is a documentation directory.

## Supporting Directories

- `docs/` — user guides, including standalone topic pages; use the [documentation overview](README.md) and [site navigation manifest](../tools/docs/nav.yml) to find them.
- `tests/` — pytest tests, mirroring the `cosmos_framework/` package layout.
- `examples/` — runnable end-to-end examples; see `examples/README.md`.
- `docker/` — Dockerfiles and image build helpers; see `docker/README.md`.
- `cosmos_framework/scripts/` — CLI entry-point scripts (`train.py`, `inference.py`, `export_model.py`, …); invoke as `python -m cosmos_framework.scripts.<name>`. Primary training entry point: `cosmos_framework.scripts.train` driven by a structured, pydantic-validated TOML interface (`--sft-toml=<recipe-toml>`); recipe TOMLs live under [`examples/toml/sft_config/`](../examples/toml/sft_config/) and the schema is defined in [`cosmos_framework/configs/toml_config/sft_config.py`](../cosmos_framework/configs/toml_config/sft_config.py) — see [`examples/README.md`](../examples/README.md) and [`docs/training.md`](./training.md).
- `packages/` — library-style backend shims: `packages/{transformers,vllm}-cosmos3/`, each installable independently.

## Where to Add New Code

| You want to add…                            | Put it in…                                                                       |
| ------------------------------------------- | -------------------------------------------------------------------------------- |
| A new loss function                         | `cosmos_framework/posttrain/algorithm/` (post-training objectives)               |
| A new RL update rule                        | `cosmos_framework/posttrain/algorithm/`                                          |
| A new reward function or head               | `cosmos_framework/posttrain/algorithm/reward/`                                   |
| A new model architecture                    | `cosmos_framework/model/`                                                        |
| A new dataset format / augmentation         | `cosmos_framework/data/`                                                         |
| A new training callback                     | `cosmos_framework/callbacks/`                                                    |
| A new checkpoint format or converter        | `cosmos_framework/checkpoint/`                                                   |
| A new launcher back-end (Slurm flavor, k8s) | `cosmos_framework/posttrain/launcher/`                                           |
| A new RL worker role                        | `cosmos_framework/posttrain/roles/` (roles), `posttrain/workers/` (execution)    |
| A new evaluation suite                      | `cosmos_framework/evaluation/`                                                   |
| A new runnable example                      | `examples/`                                                                      |
| A new standalone CLI tool                   | `tools/` (repo root) for non-cosmos imports, otherwise `cosmos_framework/tools/` |
| A new test                                  | `tests/` mirroring the package path                                              |
