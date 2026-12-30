# AGENTS.md — Cosmos-Framework

Read this file first — it is the canonical map for navigating the Cosmos repository and stays up to date.

**Cosmos** is a framework for training and serving world foundation models. Everything lives in a single top-level `cosmos_framework/` Python package:

- **Training infrastructure** — top-level subpackages under `cosmos_framework/` (data, model, trainer, callbacks, checkpoint, …).
- **Inference infrastructure** — `cosmos_framework/inference/` (Diffusers / Transformers / vLLM-friendly inference core, online serving via Ray + Gradio).
- **Backend packages** — `packages/{transformers,vllm}-cosmos3/` provide library-style shims that load Cosmos3 checkpoints into the respective ecosystems.
- **Entry-point scripts** — `cosmos_framework/scripts/` (`train.py`, `inference.py`, `export_model.py`, …) invoked as `python -m cosmos_framework.scripts.<name>`. Primary training entry point: `cosmos_framework.scripts.train` driven by a structured, pydantic-validated TOML interface (`--sft-toml=<recipe-toml>`); the schema lives at [`cosmos_framework/configs/toml_config/sft_config.py`](./cosmos_framework/configs/toml_config/sft_config.py) and the canonical recipe pattern is documented in [`examples/README.md`](./examples/README.md).

> All paths below are relative to the repository root (the directory containing `pyproject.toml`, the `cosmos_framework/` Python package, and `packages/`).

## Commands

| Task                   | Command                                             |
| ---------------------- | --------------------------------------------------- |
| Lint                   | `uv run ruff check .`                               |
| Format check           | `uv run ruff format --check .`                      |
| Auto-fix lint + format | `uv run ruff check --fix . && uv run ruff format .` |
| Type-check             | `uv run pyrefly check`                              |
| Test (all)             | `uv run pytest`                                     |
| Test (single file)     | `uv run pytest --capture=no <path>`                 |

Config files: `.ruff.toml` (ruff), `pyrefly.toml` (pyrefly), `.pytest.toml` (pytest), `conftest.py` (pytest fixtures).

A `justfile` is provided at the root with longer recipes (`just install`, `just lint`, `just test`, `just docker-cu130`).

## Rules

- Always answer questions with references to code or documentation in `file:line` format.
- When unsure, point the user to the closest doc rather than guessing.
- Keep this file short. Link out to skills and docs for detail — this file is included in every prompt.
- Inference code belongs under `cosmos_framework/inference/`; training infrastructure belongs under the other `cosmos_framework/` subpackages. Don't blur the two — if you find yourself adding training-time imports inside `cosmos_framework/inference/` (or vice versa), reconsider.

## Key File Locations

### Training (`cosmos_framework/`)

| What                                     | Where                                           |
| ---------------------------------------- | ----------------------------------------------- |
| Post-training algorithms and rewards     | `cosmos_framework/posttrain/algorithm/`         |
| Training loop                            | `cosmos_framework/trainer/`                     |
| Models + parallelism                     | `cosmos_framework/model/`                       |
| Data processing                          | `cosmos_framework/data/`                        |
| Generator and Reasoner loaders           | `cosmos_framework/datasets/`                    |
| Checkpoint I/O                           | `cosmos_framework/checkpoint/`                  |
| Callbacks (logging, eval)                | `cosmos_framework/callbacks/`                   |
| Post-training worker groups and dispatch | `cosmos_framework/posttrain/workers/`           |
| Post-training orchestration              | `cosmos_framework/posttrain/control/`           |
| Post-training launchers                  | `cosmos_framework/posttrain/launcher/`          |
| Evaluation harness                       | `cosmos_framework/evaluation/`                  |
| CLI tools                                | `cosmos_framework/tools/`, `tools/` (repo root) |

For a per-subpackage tour with descriptions, see [`docs/code_structure.md`](./docs/code_structure.md).

### Inference (`cosmos_framework/inference/`)

| What                   | Where                                                                                                     |
| ---------------------- | --------------------------------------------------------------------------------------------------------- |
| CLI entry point        | `cosmos_framework/scripts/inference.py`                                                                   |
| CLI flags and sampling | `cosmos_framework/inference/runner.py`, `cosmos_framework/inference/preprocessing/omni_requests.py`       |
| Per-modality defaults  | `cosmos_framework/defaults/<mode>/sample_args.json`                                                       |
| Model execution        | `cosmos_framework/inference/inferencer.py`, `cosmos_framework/inference/pipelines/`                       |
| Ray serving            | `cosmos_framework/inference/services/` (implementation), `cosmos_framework/inference/ray/` (CLI wrappers) |
| Backend packages       | `packages/{transformers,vllm}-cosmos3/`                                                                   |
| Example inputs         | `inputs/omni/*.json`, `inputs/reasoner/*.json`                                                            |

Use `cosmos_framework/inference2/` for checkpoint mapping and conversion.
Start with [the inference package map](./docs/code_structure.md#cosmos_frameworkinference) for the CLI and its defaults.

### Serving

| What                                     | Where                                                            |
| ---------------------------------------- | ---------------------------------------------------------------- |
| Cosmos3 NIM (prebuilt container)         | `.agents/skills/cookbooks/cosmos3/nim/README.md`                 |
| Cosmos3 NIM Recipe (build your own)      | `nim/README.md`                                                  |
| Serving skill                            | `.agents/skills/inference/nim-serving/`                          |
| Adapt the recipe to another model or API | `nim/docs/code-structure.md`, then `nim/docs/*-optimizations.md` |

## Documentation

| Doc                                                | What it covers                                                    |
| -------------------------------------------------- | ----------------------------------------------------------------- |
| [docs/setup.md](./docs/setup.md)                   | Install, NGC base image, CUDA variants, base-checkpoint download. |
| [docs/code_structure.md](./docs/code_structure.md) | Repo layout and per-subpackage tour of `cosmos_framework/`.       |
| [docs/training.md](./docs/training.md)             | Single- and multi-node launches, parallelism, mixed precision.    |
| [docs/inference.md](./docs/inference.md)           | Sample arguments, parallelism, schemas, troubleshooting.          |
| [docs/faq.md](./docs/faq.md)                       | Troubleshooting (OOM, NCCL, slow training) + env vars.            |

Agent skills (codebase navigation, env troubleshooting, inference, post-training, setup) live in [`.agents/skills/`](./.agents/skills) and [`.claude/skills/`](./.claude/skills).

For the open-source Cosmos3 NIM, use the [serving skill](./.agents/skills/inference/nim-serving/SKILL.md) to build the image and send a first request. The [optimization skills](./.agents/skills/optimizations/README.md) cover Generator attention, quantization, weight offloading and DiT caching, Reasoner video processing, speculative decoding and multi-replica routing.

Find Generate Media, Reasoning, Transfer, packaged NIM, Action and Simulation inference recipes in [the Cosmos skills directory](https://github.com/NVIDIA/cosmos/tree/main/skills). Framework setup and Simulation post-training recipes live in this repository.

## Common Tasks

AutoML uses the [`cosmos-automl`](./.agents/skills/cosmos-automl/SKILL.md) skill
and native adapter under [`cosmos_framework/automl/`](./cosmos_framework/automl/).
Read [`docs/automl.md`](./docs/automl.md) for installation, supported searches,
GEPA prompt optimization, and validation limits. The SLURM helpers in
[`tools/cosmos_workflows/`](./tools/cosmos_workflows/README.md) are shared
execution assets, not a second AutoML entrypoint.

### Training

| Task                     | Command                                                                                                                                                |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Single-GPU train (smoke) | `python -m cosmos_framework.scripts.train --sft-toml=examples/toml/sft_config/<recipe>.toml`                                                           |
| Multi-GPU train          | `IMAGINAIRE_OUTPUT_ROOT=outputs/train torchrun --nproc-per-node=8 -m cosmos_framework.scripts.train --sft-toml=examples/toml/sft_config/<recipe>.toml` |
| Resume from checkpoint   | Re-run the same `train --sft-toml=<recipe>.toml` against the same `IMAGINAIRE_OUTPUT_ROOT` (auto-resume from latest DCP).                              |
| Export Generator DCP     | `python -m cosmos_framework.scripts.export_model --checkpoint-path "$CHECKPOINT_PATH" --config-file "$RUN_DIR/config.yaml" -o "$RUN_DIR/model"`        |
| Run a config sweep       | `just run python -m cosmos_framework.scripts.train --sft-toml=examples/toml/sft_config/<recipe>.toml -- key.path=value ...`                            |

For pure VLM checkpoints, follow the [VLM export instructions](./docs/training.md) using the run’s saved configuration.

### Inference

| Task                    | Command                                                                                                                           |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Single-GPU inference    | `python -m cosmos_framework.scripts.inference -i inputs/omni/t2v.json -o outputs/ --checkpoint-path Cosmos3-Nano`                 |
| Multi-GPU inference     | `torchrun --nproc-per-node=4 -m cosmos_framework.scripts.inference --parallelism-preset=latency -i ... -o outputs/ ...`           |
| Start online Ray server | `python -m cosmos_framework.inference.ray.serve --parallelism-preset=latency -o outputs/ray_serve --checkpoint-path Cosmos3-Nano` |
| Launch Gradio UI        | `python -m cosmos_framework.inference.ray.gradio --port=8080`                                                                     |
| See all CLI flags       | `python -m cosmos_framework.scripts.inference --help`                                                                             |

## Gotchas

- **NGC / PyTorch containers**: inherited libraries can conflict with PyTorch. Do not clear `LD_LIBRARY_PATH` automatically: required CUDA compatibility libraries may be there. See [`docs/setup.md`](./docs/setup.md#pytorch-import-issue) and verify CUDA initialization after changing paths.
- **Reproducibility** — Set `--seed <int>` when comparing inference runs. File-based generation can derive an omitted seed from the sample name and output directory.
- **JSON paths**: relative paths inside input JSON files resolve relative to the JSON file's directory, not the working directory.
- **File-based inference regenerates outputs by default.** Use unique sample names. Add `--resume` to reuse successful results with matching receipts and complete outputs. If inputs or settings changed, or an older receipt lacks a resume key, rerun without `--resume`. Choose a fresh output directory to keep previous results. Benchmarks and profiling runs never skip work by reusing a result.
- **Separation of concerns**: keep training-time imports out of `cosmos_framework/inference/`, and keep heavyweight inference-only deps (vLLM, Ray Serve, Gradio) gated behind optional extras so plain training installs stay slim.
