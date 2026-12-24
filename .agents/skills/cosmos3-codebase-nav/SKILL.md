---
name: cosmos3-codebase-nav
description: >
  Navigate the Cosmos3 package codebase to find where parameters, configs, defaults,
  scripts, and documentation live. Use when the user asks "where is X in cosmos3",
  "how do I find the config for Y", "where are the defaults", "where do I change a
  parameter", or any question about locating files, modules, or settings. Also use
  when the user opens or edits files and needs orientation.
---

# Cosmos3 Codebase Navigation

## When to use this skill

- Use this skill when an agent is navigating the Cosmos3 package
- Use this skill to answer "where is X", "how do I find the config for Y", or any file-location question
- Use this skill when the user opens or edits cosmos3 files and needs orientation

## Path convention

Run commands from the repository root. Paths beginning with `../../../` are relative to this skill. Other paths start at the repository root.

- `cosmos_framework/` — main training package (data, model, trainer, callbacks, checkpoint, utils, …).
- `cosmos_framework/configs/base/experiment/` — vfm (generator) experiment SKUs referenced by `[job].experiment` in the recipe TOMLs.
- `cosmos_framework/configs/base/reasoner/experiment/` — vlm (reasoner) experiment SKUs.
- `cosmos_framework/data/` constructs and processes samples. `cosmos_framework/datasets/` includes the loaders. Follow the imports in the training recipe.
- `cosmos_framework/inference/` — the public CLI uses `runner.py`, `inferencer.py` and `pipelines/`. Serving code lives in `services/`.
- `cosmos_framework/inference2/` — checkpoint resolution, architecture mapping and conversion.
- `cosmos_framework/scripts/` — top-level entry-point scripts (train, inference, eval, export_model, convert_model_to_dcp, upsample_prompts, caption_from_video, captions_to_sft_jsonl, action_policy_server_libero, …). Invoked as `python -m cosmos_framework.scripts.<name>`.
- `examples/toml/sft_config/<recipe>.toml` + `examples/launch_sft_<recipe>.sh` — paired SFT recipes (training entry-point input). The shell sources `examples/_sft_launcher_common.sh`, which forwards into `cosmos_framework.scripts.train --sft-toml=...`.
- `cosmos_framework/configs/toml_config/` — pydantic schemas (`sft_config.py`) and helpers that validate the recipe TOML at load time.

## Quick Reference

### Where parameters and defaults live

| What you're looking for                                   | File                                                                                                         |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| CLI arguments                                             | `../../../cosmos_framework/inference/runner.py` → `InferenceArgs`                                            |
| Sampling params (num_steps, guidance, shift, fps, etc.)   | `../../../cosmos_framework/inference/preprocessing/omni_requests.py` → `SamplingArgs`, `SamplingOverrides`   |
| Per-modality default values                               | `../../../cosmos_framework/defaults/<mode>/sample_args.json`                                                 |
| Setup params (parallelism, checkpoints, model path)       | `../../../cosmos_framework/inference/preprocessing/omni_requests.py` → `OmniSetupArgs`, `OmniSetupOverrides` |
| Common args base classes                                  | `../../../cosmos_framework/inference/preprocessing/requests.py` → `ArgsBase`, `OverridesBase`                |
| Ray serving parallelism presets                           | `../../../cosmos_framework/inference/services/ray_serve_configs/` → `latency.yaml`, `throughput.yaml`        |
| Feature flags                                             | `../../../cosmos_framework/configs/core/flags.py`                                                            |
| Prompt upsampler system prompt                            | `../../../cosmos_framework/defaults/prompt_upsampler.txt`                                                    |
| Video captioner system prompt                             | `../../../cosmos_framework/defaults/video_captioner.txt`                                                     |
| SFT recipe TOMLs (paired with `examples/launch_sft_*.sh`) | `../../../examples/toml/sft_config/<recipe>.toml`                                                            |
| SFT pydantic schema (validates the recipe TOML)           | `../../../cosmos_framework/configs/toml_config/sft_config.py`                                                |
| Training experiment SKUs (vfm)                            | `../../../cosmos_framework/configs/base/experiment/`                                                         |
| Training experiment SKUs (vlm / reasoner)                 | `../../../cosmos_framework/configs/base/reasoner/experiment/`                                                |
| Example inputs                                            | `../../../inputs/omni/t2i.json`, `../../../inputs/omni/t2v.json`, `../../../inputs/omni/i2v.json`, …         |

### Config defaults resolution chain

Follow `OmniSampleOverrides.build_sample()` in `../../../cosmos_framework/inference/preprocessing/omni_requests.py` to see how a request is resolved.

1. Check `defaults_file` in the request. Without a custom file, `_load_modality_defaults()` reads `../../../cosmos_framework/defaults/<mode>/sample_args.json`.
2. Check explicit fields from the request and CLI. The code merges these overrides with the defaults and validates the result.
3. Check the model and resolution rules. For example, `_RESOLUTION_SHIFT_DEFAULTS` can supply a shift when the applicable branch leaves it unset.

The table gives the values in the JSON files before overrides.

| Mode          | Default file                                                      | Key defaults                                   |
| ------------- | ----------------------------------------------------------------- | ---------------------------------------------- |
| `text2image`  | `../../../cosmos_framework/defaults/text2image/sample_args.json`  | `num_frames=1`, `guidance=4.0`, `shift=3.0`    |
| `text2video`  | `../../../cosmos_framework/defaults/text2video/sample_args.json`  | `num_frames=189`, `guidance=6.0`, `shift=10.0` |
| `image2video` | `../../../cosmos_framework/defaults/image2video/sample_args.json` | `num_frames=189`, `guidance=6.0`, `shift=10.0` |

Action and video2video modes also have defaults under `cosmos_framework/defaults/{image2image,video2video,forward_dynamics,inverse_dynamics,policy}/sample_args.json`.

Users can also supply a custom defaults file per-request via the `defaults_file` field in sample arguments (see `../../../docs/inference.md`).

### Where to make changes

| Task                            | Edit                                                                                                                                              |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Change a built-in default value | `../../../cosmos_framework/defaults/<mode>/sample_args.json`                                                                                      |
| Add a sampling parameter        | `SamplingArgs` and `SamplingOverrides` in `../../../cosmos_framework/inference/preprocessing/omni_requests.py`, then update the affected defaults |
| Change parallelism presets      | `latency.yaml` or `throughput.yaml` in `../../../cosmos_framework/inference/services/ray_serve_configs/`                                          |
| Add a new script                | `../../../cosmos_framework/scripts/` — follow `inference.py` as the pattern                                                                       |

### Key entry points

| Entry point                        | How to run                                                                                   |
| ---------------------------------- | -------------------------------------------------------------------------------------------- |
| Batch inference                    | `python -m cosmos_framework.scripts.inference`                                               |
| Training                           | `python -m cosmos_framework.scripts.train --sft-toml=examples/toml/sft_config/<recipe>.toml` |
| Online serving (Ray)               | `python -m cosmos_framework.inference.ray.serve`                                             |
| Submit to Ray server               | `python -m cosmos_framework.inference.ray.submit`                                            |
| Gradio UI                          | `python -m cosmos_framework.inference.ray.gradio`                                            |
| Prompt upsampling                  | `python -m cosmos_framework.scripts.upsample_prompts`                                        |
| Model export (HF)                  | `python -m cosmos_framework.scripts.export_model`                                            |
| DCP conversion                     | `python -m cosmos_framework.scripts.convert_model_to_dcp`                                    |
| Diffusers conversion               | `python -m cosmos_framework.scripts.convert_model_to_diffusers`                              |
| Video captioning                   | `python -m cosmos_framework.scripts.caption_from_video`                                      |
| Captions → SFT JSONL               | `python -m cosmos_framework.scripts.captions_to_sft_jsonl`                                   |
| Action policy server (LIBERO HTTP) | `python -m cosmos_framework.scripts.action_policy_server_libero`                             |
| Action policy server (RoboLab WS)  | `python -m cosmos_framework.scripts.action_policy_server_robolab`                            |

### Documentation

| Doc                               | Covers                                                     |
| --------------------------------- | ---------------------------------------------------------- |
| `../../../AGENTS.md`              | Commands, rules, key file locations (read this first)      |
| `../../../README.md`              | Overview, quickstart, examples                             |
| `../../../docs/README.md`         | Guides by task and documentation ownership                 |
| `../../../docs/setup.md`          | Installation, environment, checkpoints                     |
| `../../../docs/code_structure.md` | Repo layout and per-subpackage tour of `cosmos_framework/` |
| `../../../docs/inference.md`      | Sample args, default values, custom defaults               |
| `../../../docs/training.md`       | SFT / post-training workflow                               |
| `../../../docs/faq.md`            | FAQ, tips, and troubleshooting                             |
