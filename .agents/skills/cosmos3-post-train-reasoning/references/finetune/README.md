# Cosmos3 Reasoner Fine-Tuning (SFT)

Supervised fine-tuning (SFT) of the Cosmos3 Reasoner on your own data. Tested on 8×H100 (80 GB).

| Recipe                                                | Launch shell                    | Dataset                                                                                        | Notes                                                                                                                                                                     |
| ----------------------------------------------------- | ------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Alignment SFT (LLaVA-OneVision)                       | `launch_sft_llava_ov.sh`        | [lmms-lab/LLaVA-OneVision-Data](https://huggingface.co/datasets/lmms-lab/LLaVA-OneVision-Data) | Streams from HF; Cosmos3-Nano Reasoner checkpoint auto-prepared                                                                                                           |
| Physical-plausibility SFT (VideoPhy-2)                | `launch_sft_videophy2_nano.sh`  | [videophysics/videophy2_train](https://huggingface.co/datasets/videophysics/videophy2_train)   | 1–5 plausibility scoring; dataset + checkpoint auto-prepared                                                                                                              |
| Physical-plausibility SFT (VideoPhy-2, Cosmos3-Super) | `launch_sft_videophy2_super.sh` | [videophysics/videophy2_train](https://huggingface.co/datasets/videophysics/videophy2_train)   | Cosmos3-Super tier — Qwen3-VL-32B full fine-tune; dataset + checkpoint auto-prepared                                                                                      |
| Physical-plausibility SFT (VideoPhy-2, Cosmos3-Edge)  | `launch_sft_videophy2_edge.sh`  | [videophysics/videophy2_train](https://huggingface.co/datasets/videophysics/videophy2_train)   | Cosmos3-Edge tier — Nemotron-2B-Dense-VL (SigLIP2 tower, frozen); dataset auto-prepared; reasoner weights load directly from the (ungated) `nvidia/Cosmos3-Edge` snapshot |

All use `[job].task = "vlm"`. The Nano recipes bootstrap from a Cosmos3-Nano Reasoner checkpoint; the Cosmos3-Super recipe bootstraps from a Cosmos3-Super Reasoner checkpoint (Cosmos3-Super LM merged onto the Qwen3-VL-32B visual tower); the Nano/Super checkpoints are auto-prepared on first run. The Cosmos3-Edge recipe loads its reasoner weights (Edge's own Nemotron-2B-Dense-VL LM + SigLIP2 reasoner tower) directly from the public `nvidia/Cosmos3-Edge` snapshot at startup — no conversion step.

## Prerequisites

> **Skill note (not in the source)** — This is the original full-run reference. Use [the skill](../../SKILL.md) for setup and bounded checks. The paths below point into the current checkout. The current setup guide recommends `nvcr.io/nvidia/pytorch:26.06-py3` for CUDA 13. The original image recommendation is retained for context.

1. **Install the framework.** These recipes drive `cosmos_framework.scripts.train`, so install a cosmos-framework checkout first — follow the shared [Cosmos Framework setup](../../../../../docs/setup.md) (in that checkout, run `uv sync --all-extras --group=cu130-train`; use `cu128-train` on a CUDA 12.x driver).
2. **Recommended container.** For a curated CUDA + PyTorch base, NVIDIA recommends starting from the NGC PyTorch container **`nvcr.io/nvidia/pytorch:25.09-py3`** (CUDA 13; use **`:25.06-py3`** for a CUDA 12.8 driver). See the framework [setup guide](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/setup.md#recommended-base-image).
3. **Activate** the framework venv so `cosmos_framework` is importable: `source .venv/bin/activate` from the checkout root.
4. **Hugging Face access.** The Cosmos3-Nano base checkpoint and datasets are fetched from HF — authenticate once with `uvx hf@latest auth login` (or export `HF_TOKEN`); accept any dataset terms first.
5. **Run from this directory** (`.agents/skills/cosmos3-post-train-reasoning/references/finetune/`). Any downloads, converted checkpoints, and run outputs default to `data/`, `checkpoints/`, and `outputs/` here.

## Quick start

Each launcher is a complete recipe — just run it from this folder.

> **Skill note (not in the source)** — Choose one full training command below. For a short check, stay in [the skill](../../SKILL.md). All four launchers read the checkout environment and delegate the original torchrun arguments to [the shared launcher](../../../../../examples/_sft_launcher_common.sh). Use `DRY_RUN=1` for configuration resolution alone. That mode skips materialization, model downloads, checkpoint conversion and training. For VideoPhy-2 the scripts look for both split manifests. Set `VIDEOPHYSICS_ROOT` to an absolute path to reuse prepared data, or leave it unset. The Super allocator setting is preserved. Before Nano or Super training, the helper checks for the converted config, tokenizer and all indexed model shards. Inspect any interrupted conversion and move it aside before rebuilding.

```text
bash launch_sft_llava_ov.sh          # alignment SFT; dataset streams from HF, builds the Cosmos3-Nano Reasoner checkpoint, then trains
# or
bash launch_sft_videophy2_nano.sh    # first run materializes VideoPhy-2 + builds the Cosmos3-Nano Reasoner checkpoint, then trains
# or (Cosmos3-Super tier — Qwen3-VL-32B full fine-tune)
bash launch_sft_videophy2_super.sh   # first run materializes VideoPhy-2 + builds the Cosmos3-Super Reasoner checkpoint, then trains
# or (Cosmos3-Edge tier — Nemotron-2B-Dense-VL, 2B; also fits a 4-GPU node)
bash launch_sft_videophy2_edge.sh    # first run materializes VideoPhy-2, then trains (reasoner weights load directly from nvidia/Cosmos3-Edge)
```

The VideoPhy-2 download/convert steps are skipped once their outputs exist (Edge has no convert step — its weights stream from the HF cache). Paths are fixed at the top of each script — edit them there to relocate data or checkpoints.

These recipes default to 8 GPUs. On a 4-GPU node (e.g. GB200×4), set `NPROC_PER_NODE=4` when invoking the launch script.

> **Skill note (not in the source)** — The launcher sets `--nproc_per_node` and adjusts the fixed FSDP shard degree for both Nano recipes together. Super and Edge infer it from the world size. The four TOMLs keep their original settings. Only the working directory, split flag and four-rank example comments changed. The Edge launcher stages [a pinned release](../../scripts/snapshot.py) and uses the [right-padding adapter](../../scripts/reasoner_collate.py) described in the skill. Use `EDGE_COLLATOR=stock` for a Framework build that already aligns right-padded positions. The two-step check uses SDPA. The full Edge recipe keeps the original attention implementation.

## Outputs

Training writes to `outputs/train/<project>/<group>/<name>/`:

- `checkpoints/iter_<N>/` — DCP checkpoint (model / optim / scheduler / trainer state); `checkpoints/latest_checkpoint.txt` names the newest.
- `config.yaml`, launch metadata, logs, and one directory per registered callback.

## Export to Hugging Face safetensors

> **Skill note (not in the source)** — For these VLM jobs, use the [VLM export callback](../../../../../cosmos_framework/callbacks/hf_export.py) during training. Check `checkpoint.hf_export.enabled` in the resolved config and inspect `hf_exports/iter_<N>/` for the actual safetensors and config. The two-step check disables export. The original standalone example below is retained as historical text only. Do not run it on these VLM checkpoints. The [general exporter](../../../../../cosmos_framework/tools/export/export_model.py) reads the generator's `action_gen` field, absent from the Reasoner configs.

```text
RUN_DIR=outputs/train/<project>/<group>/<name>
CKPT=$RUN_DIR/checkpoints/$(cat "$RUN_DIR/checkpoints/latest_checkpoint.txt")
python -m cosmos_framework.scripts.export_model \
    --checkpoint-path "$CKPT" --config-file "$RUN_DIR/config.yaml" -o "$RUN_DIR/model"
```

The original next step used `$RUN_DIR/model` as `--checkpoint-path` with the [Reasoner inference guide](../../../../../docs/inference.md#reasoner). Confirm compatibility with the intended inference loader separately before using a VLM export.

## Advanced configuration

These recipes are intentionally minimal. For the full post-training reference — raw `torchrun`, resuming, every TOML field, and advanced parallelism — see the canonical framework docs:

- [Post-Training (SFT) guide](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/training.md)
- [SFT structured-TOML config reference](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/sft_config.md)
- [JSONL dataset format](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/dataset_jsonl.md) · [environment variables](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/environment_variables.md) · [FAQ / OOM during SFT](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/faq.md)

> SFT here is a multi-GPU `torchrun` job, so these cookbooks ship as launch scripts + this README rather than a one-click notebook.

## TAO agent skills

You can also post-train the Cosmos 3 Reasoner with [NVIDIA TAO agent skills](https://github.com/NVIDIA-TAO/tao-skills-bank). TAO agent skills help a coding agent automate data validation, configuration, container execution, evaluation, and hyperparameter optimization.

- [Post-train Cosmos 3 on video question answering with LoRA and AutoML](https://github.com/NVIDIA-TAO/tao-tutorials/blob/main/tutorials/tao_agent_skills_examples/post_train_cosmos3/post_train_cosmos3_lora.md)
- [Post-train Cosmos 3 for Automated Optical Inspection (AOI)](https://github.com/NVIDIA-TAO/tao-tutorials/blob/main/tutorials/tao_agent_skills_examples/post_train_cosmos3/post_train_cosmos3_aoi.md)

See [Post-Train NVIDIA Cosmos 3 in One Day Using Agent Skills](https://developer.nvidia.com/blog/post-train-nvidia-cosmos-3-in-one-day-using-agent-skills/) for an end-to-end overview.
