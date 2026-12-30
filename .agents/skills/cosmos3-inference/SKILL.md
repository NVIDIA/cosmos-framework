---
name: cosmos3-inference
description: >
  Guide users through running Cosmos3 inference — offline batch generation, online
  serving with Ray and Gradio, parallelism options, input formats, sampling parameters,
  and prompt upsampling. Use when the user asks "how do I run inference",
  "how do I generate a video", "how do I serve the model", "what parameters should I use",
  or any question about running the model to produce outputs.
---

# Cosmos3 Inference

To deploy Cosmos3 for serving, use the prebuilt [Cosmos3 NIM](../cookbooks/cosmos3/nim/README.md), or build and run the open-source Cosmos3 NIM Recipe with the [serving skill](../../../.agents/skills/inference/nim-serving/SKILL.md). For quantization, weight offloading, DiT caching, mixed attention, video token pruning, speculative decoding, frame sessions or session affinity, choose an [optimization skill](../../../.agents/skills/optimizations/README.md).

For Generate Media, Reasoning, Transfer, packaged NIM, Action or Simulation recipes, open [the inference skills in NVIDIA/cosmos](https://github.com/NVIDIA/cosmos/tree/main/skills). This guide covers the Framework inference runtime.

## When to use this skill

- Use when a user wants to generate images or videos with Cosmos3
- Use when a user asks about inference parameters, input formats, or parallelism
- Use when a user wants to set up online serving (Ray Serve, Gradio)
- Use when a user asks about prompt engineering or upsampling
- For environment or import errors, hand off to **cosmos3-env-troubleshoot**

## Path convention

All paths below are relative to the cosmos3 package root (`../../../` from this skill file). All `uv run` / `python` commands should also be run from there.

## Where to find answers

| User question                                                           | Go to                                                                                   |
| ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| How do I run inference? (single-GPU, multi-GPU)                         | `README.md` § Inference                                                                 |
| Which model should I use? (Nano vs Super, memory, shift)                | `docs/models/README.md` and `docs/inference.md` § Models                                |
| Which modality? (t2i, t2v, i2v, examples)                               | `docs/inference.md` § Modes                                                             |
| What parallelism preset? (latency vs throughput)                        | `README.md` § Inference                                                                 |
| What input fields are available? (prompt, vision_path, num_frames, ...) | `docs/inference.md` § Sample Arguments                                                  |
| What are the default parameter values?                                  | `cosmos_framework/defaults/<model_mode>/sample_args.json` (per-modality JSON)           |
| How do I use custom defaults?                                           | `docs/inference.md` § Custom Defaults                                                   |
| How do I override a parameter? (precedence)                             | `docs/faq.md` § How do I override a default parameter?                                  |
| What is the shift parameter?                                            | `docs/faq.md` § What is the `shift` parameter?                                          |
| How many frames can I generate? (resolution caps)                       | `docs/faq.md` § How many frames can I generate?                                         |
| How do I start Ray Serve / Gradio / submit requests?                    | `docs/faq.md` § How do I run online inference with Ray?                                 |
| How do I upsample short prompts?                                        | `docs/faq.md` § Prompt upsampling                                                       |
| How do I use the low-level API? (examples/)                             | `examples/inference.py` (model API) / `examples/inference_pipeline.py` (pipeline API)   |
| All CLI flags                                                           | `uv run --all-extras --group=cu130 python -m cosmos_framework.scripts.inference --help` |

## Things not obvious from the docs

- **Path resolution**: relative paths in input JSON files are resolved relative to the **JSON file's directory**, not the working directory.
- **Seed**. Set `--seed` and record the model revision, hardware and runtime to reproduce a run. Outputs can vary across processes or devices even with the same seed.
- **File-based inference regenerates outputs by default.** Use unique sample names. Add `--resume` to reuse successful results with matching receipts and complete outputs. If inputs or settings changed, or an older receipt lacks a resume key, rerun without `--resume`. Choose a fresh output directory when changing the output count or evaluating a new run. This keeps older images out of the evaluation. Benchmarks and profiling runs never skip work by reusing a result.
- **`--keep-going`**: continues processing remaining samples after a per-sample failure (e.g. guardrail rejection). Used in online serving by default.
- **Unique names**: every sample in a run must have a unique `name` field, or the script will error.

## Related skills

| Skill                                  | When to use                                    |
| -------------------------------------- | ---------------------------------------------- |
| `../cosmos3-setup/SKILL.md`            | Installation and environment setup             |
| `../cosmos3-codebase-nav/SKILL.md`     | Finding files, parameters, and configs in code |
| `../cosmos3-env-troubleshoot/SKILL.md` | Debugging environment and runtime errors       |
