---
name: cosmos3-optimization-train-dflash
description: >
  Train, resume, adapt and export a DFlash speculative decoding drafter for a frozen
  Cosmos3 Edge or Nano Reasoner with NVIDIA ModelOpt. Use when preparing target-generated
  JSONL, checking VLM supervision, choosing draft depth and feature fusion, running a
  one-GPU smoke or multi-GPU training, recovering a checkpoint, or validating compact
  DFlash weights for vLLM or OSS NIM. Not for target SFT, Generator training, starting
  a serving stack or benchmarking an existing draft.
license: OpenMDW-1.1
---

# Train and export a Cosmos3 DFlash draft

Train a small block predictor while keeping the Reasoner frozen. For example, four [synthetic conversations](assets/train-smoke.jsonl) and a BF16 Edge target produce a five-layer draft after two updates, a compact HF export and a sibling SHA256 manifest. This checks mechanics, not speed or quality.

DFlash uses intermediate target features, a known token and masked positions to predict a block in parallel. The target verifies proposals and corrects the first rejection. Several output tokens can share one expensive target pass. The [ModelOpt implementation](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/modelopt/torch/speculative/plugins/hf_dflash.py) trains the draft to match target predictions at sampled positions, not to improve the target's reasoning.

## When to use this skill

- “Train a DFlash head for my Cosmos3 Reasoner.” “Export checkpoint 4000 for vLLM.” “Change depth, then test resume.”
- Train when long autoregressive decoding dominates and a matching draft is unavailable or performs poorly after a fine-tune. For an unmodified stock target, try the [bundled OSS draft](../../../nim/docs/reasoner-optimizations.md) first. Prompt lookup can be cheaper for copying. For short replies dominated by image encoding, prefill or queues, measure those costs before spending a training budget.
- For target post-training, use [framework training](../../../docs/training.md). For acceptance or throughput with an existing draft, use [evaluate speculative decoding](../cosmos3-optimization-evaluate-specdec/SKILL.md).

## Read this first

1. Read [recipe deltas](references/recipe-deltas.md) for the selected target. **Edge** uses the released Edge directory. **Nano** uses a Cosmos3 Reasoner in Qwen3-VL format, not the raw Omni snapshot. Do not substitute stock Qwen. For another fine-tune or depth, read [adapt a target](references/adapt-target.md) first.
2. Choose **one** worked case: Edge, Nano, or four-layer Edge resume. For actual training, first pass the matching smoke, then follow [data and tuning](references/data-and-tuning.md) and the full-run section. Never promote a smoke draft as a trained accelerator.
3. Use only trusted checkpoints, model code and local ModelOpt sources. Loading a training checkpoint includes serialized training state. Remote code is off by default. The Edge examples explicitly opt in for the reviewed pinned release only. Keep the same checkout, versions, target, data and scheduler horizon through resume and export.
4. Use a free, allocated GPU, never one hosting another job. Do not launch Slurm jobs or servers with these commands. The wrapper launches **torchrun itself**. Use a new run directory and a new export destination, not shared paths or links to prior runs. Preserve the checkpoint until verification succeeds.

**Path convention:** run each Bash block as a single call from the Cosmos Framework repository root. Code links are relative to this skill. If delivered separately, replace the `s=` assignment in each applicable block with the absolute skill directory. The commands use `$HOME/cosmos-dflash` for persistent environments, models and checkpoints, and `outputs` under the current directory for compact results. Replace those locations consistently if your storage or artifact root differs. No activation or previous shell exports are assumed.

## Prepare the environment

Recommended starting point: Linux x86-64, Bash, Git, Python 3.12, uv 0.11.29, an NVIDIA driver compatible with the PyTorch CUDA 12.8 wheels, native BF16 and a writable local filesystem with file locks. Use a high-memory GPU such as an H100 for the smoke; exact minimum VRAM and run time are unknown. The full notebook examples request eight GPUs on one node. Every rank holds the target; adding ranks is not model sharding. Budget for HF caches, the target, retained **full** checkpoints with optimizer state, the final model and the draft. A Nano conversion also loads the Qwen shell and Cosmos weights on CPU. Check RAM, free disk and quota before downloading.

Use [framework setup](../../../docs/setup.md) for system packages, CUDA troubleshooting and the separate Nano conversion environment. Have network access to GitHub, PyPI, PyTorch and Hugging Face, accept applicable licenses and provide `HF_TOKEN` through the environment if required. Do not print tokens. FFmpeg shared libraries and a compatible video decoder are needed for video training. Do not clear `LD_LIBRARY_PATH` or reset scheduler device restrictions.

### Install the selected variant

Run once per variant. In this block set `v=edge` for Edge and adapt, or `v=nano` for Nano. Skip installation if the selected environment and checkout already pass the readiness checks. Use separate venvs: the shared example's Transformers `<5.13` does not register Edge. The Edge commit reports `5.18.0.dev0`; do not install the Nano constraint over it. The pins below are recommended, not a claim of a tested end-to-end installation on every host.

```bash
set -euo pipefail
unset PYTHONPATH
v=edge
w="$HOME/cosmos-dflash"
mo="$w/Model-Optimizer"
rev=a50f34a9678905f4a6ac3efac1f8be72d6b1bf77
case "$v" in
  edge) tf="transformers @ git+https://github.com/huggingface/transformers.git@df04b012229d50d2b6dfba32c61c3057c3a40ea1" ;;
  nano) tf="transformers==5.12.1" ;;
  *) exit 2 ;;
esac
mkdir -p "$w"
test -w "$w"
df -h "$w" .
free -h
nvidia-smi
uv --version
if [ ! -e "$mo" ]; then
  git clone https://github.com/NVIDIA/Model-Optimizer.git "$mo"
  git -C "$mo" switch --detach "$rev"
fi
test "$(git -C "$mo" rev-parse HEAD)" = "$rev"
test ! -e "$w/env-$v"
uv venv --no-config --python 3.12 --seed "$w/env-$v"
py="$w/env-$v/bin/python"
"$py" -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.11.0 torchvision==0.26.0
"$py" -m pip install \
  -e "$mo[hf]" \
  "$tf" \
  accelerate==1.14.0 datasets==5.0.1 peft==0.18.1 safetensors==0.8.0 \
  rich==15.0.0 av==18.1.1 fsspec==2026.6.0
"$py" -m pip check
```

Run this readiness block **before downloading weights** with the same `v` choice. Require import success, correct version and live native BF16. If it fails, fix that variant's environment or GPU allocation first. Keep serving dependencies separate. The optional [CPU preflight tests](eval/test_preflight.py) exercise capture ordering and BF16 checks with tiny tensors; run them with the selected interpreter.

```bash
set -euo pipefail
unset PYTHONPATH
v=edge
w="$HOME/cosmos-dflash"
s=.agents/skills/cosmos3-optimization-train-dflash
test -s "$s/assets/train-smoke.jsonl"
test -w .
PYTHONPATH="$w/Model-Optimizer:$w/Model-Optimizer/examples/speculative_decoding" \
  "$w/env-$v/bin/python" - "$v" <<'PY'
import sys, torch, transformers, main
from modelopt.torch.speculative.plugins.hf_dflash import HFDFlashModel
assert transformers.__version__ == {"edge":"5.18.0.dev0", "nano":"5.12.1"}[sys.argv[1]]
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(), torch.cuda.mem_get_info())
PY
```

**Only for video training:** PyAV alone is not enough for this Edge processor. TorchVision 0.26 removed `read_video`, and a default PyPI TorchCodec build can require `libnvrtc.so.13` even on a CUDA 12.8 setup. For CPU video decoding with the training wheels above use the matching CPU build and shared FFmpeg libraries. A standalone `ffmpeg` executable is insufficient.

```bash
set -euo pipefail
unset PYTHONPATH
v=edge
py="$HOME/cosmos-dflash/env-$v/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torchcodec==0.11.0+cpu'
"$py" -c 'from torchcodec.decoders import VideoDecoder; print(VideoDecoder)'
```

If the error mentions `libavutil`, install shared FFmpeg 7 (for example with `micromamba create -y -p "$HOME/cosmos-dflash/ffmpeg" -c conda-forge ffmpeg=7`). For that prefix add `export LD_LIBRARY_PATH="$HOME/cosmos-dflash/ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"` to the start of the decoder check and each video preflight and training block. Preserve the CUDA compatibility libraries. Recheck the GPU and one real video before scaling.

### Obtain the selected target

If you already have the matching trusted target, skip its acquisition block and substitute its absolute directory for the `--model` value everywhere. Do **not** replace the run's model on resume.

**Edge or adapt:** download the complete pinned [Edge release](https://huggingface.co/nvidia/Cosmos3-Edge/tree/6afc1256321c3a8e623d89be3bc5117a1e90f96b) including nested shards.

```bash
set -euo pipefail
w="$HOME/cosmos-dflash"
test ! -e "$w/edge"
"$w/env-edge/bin/hf" download nvidia/Cosmos3-Edge \
  --revision 6afc1256321c3a8e623d89be3bc5117a1e90f96b \
  --local-dir "$w/edge"
test -s "$w/edge/model.safetensors.index.json"
```

**Nano only, stock BF16 Reasoner:** for the stock smoke use the preconverted [OSS serving profile](../../../nim/cosmos3_serving/model/profile_contract.py) `nim/nvidia/cosmos3:reasoner-nano-bf16-final-v2`. The [public downloader](../../../nim/scripts/download_checkpoints.py) fetches the stock pair; train against the target only. The existing draft is not an initialization checkpoint. The extra `six` dependency is for the download client.

```bash
set -euo pipefail
unset PYTHONPATH
w="$HOME/cosmos-dflash"
test ! -e "$w/nano"
uv run --no-config --with six --script nim/scripts/download_checkpoints.py \
  --root "$w/models" --model-type reasoner --variant nano --precision bf16
target="$w/models/dl/cosmos3_vreasoner-nano-bf16-final-v2"
test -s "$target/config.json"
ln -sT "$target" "$w/nano"
```

**Nano alternative, when the exact Hub source is required:** instead of the stock profile, use the public [Reasoner conversion](../../../cosmos_framework/scripts/convert_model_to_vlm_safetensors.py) at framework revision `301a6246d3fe9399a5caa7671017ef3ee5d3cc94`. The converter downloads the catalog's `nvidia/Cosmos3-Nano` and the `Qwen/Qwen3-VL-8B-Instruct` shell. Record resolved revisions. Use the Framework lock in a separate environment, not either ModelOpt venv. If already synced, skip the sync line. Require zero unexpected and zero missing Cosmos tensors for the base release; otherwise stop and check the input variant and vision shards. Do not assume that different sources are byte-identical.

```bash
set -euo pipefail
w="$HOME/cosmos-dflash"
test ! -e "$w/nano"
UV_PROJECT_ENVIRONMENT="$w/framework" uv sync --frozen --all-extras --group=cu128-train
"$w/framework/bin/python" -m cosmos_framework.scripts.convert_model_to_vlm_safetensors \
  --checkpoint-path Cosmos3-Nano \
  --vlm-model-name Qwen/Qwen3-VL-8B-Instruct \
  -o "$w/nano"
test -s "$w/nano/config.json"
```

## Run one worked case

Use a clean shell without a `PYTHONPATH` pointing at another checkout or Transformers installation. When using Slurm, enter an allocation on **one** node and run the block once, not once per rank. Without Slurm use the same command with only the intended GPUs visible.

**Validation scope:** on one H100 and separately on one B200, both two-step runs completed with the pinned ModelOpt source, PyTorch 2.11.0+cu128, the variant-specific Transformers versions above, a local Edge release and the stock NGC Nano Reasoner. Each five-layer export matched all 58 draft tensors in its checkpoint and passed independent verification. The four-layer Edge interruption and resume was tested on H100 only. These checks do not cover convergence, multi-GPU scaling, custom architectures or the alternative Nano conversion. A two-step draft can load correctly yet accept virtually no proposals.

Every `train` automatically runs [preflight](scripts/preflight.py). It checks disk and GPU lower bounds, model and recipe compatibility, every JSONL row and media path, and actual assistant supervision on sampled rows. Require `Preflight OK`, eligible assistant tokens, finite loss and `Saved …checkpoint-N` with the expected step. Capacity checks cannot guarantee a fit. `--cpu-only` on the standalone preflight skips GPU checks, not tokenization; it does not train.

### Edge or Nano: train two steps and export

Reference: [per-variant recipe differences](references/recipe-deltas.md). Set `v=edge` or `v=nano` in this block. The [wrapper](scripts/train_export.py) defaults to the bundled smoke asset, one GPU, two optimizer steps, sequence 256 and five draft layers. Run only for the requested target. Require `global_step=2, max_steps=2`, followed by the verifier result.

```bash
set -euo pipefail
v=edge
w="$HOME/cosmos-dflash"
s=.agents/skills/cosmos3-optimization-train-dflash
py="$w/env-$v/bin/python"
args=(--variant "$v" --model "$w/$v" --modelopt "$w/Model-Optimizer")
case "$v" in
  edge) args+=(--trust-remote-code) ;;
  nano) ;;
  *) exit 2 ;;
esac
"$py" "$s/scripts/train_export.py" train \
  "${args[@]}" \
  --data "$s/assets/train-smoke.jsonl" \
  --run "$w/run-$v"
"$py" "$s/scripts/train_export.py" export \
  "${args[@]}" \
  --checkpoint "$w/run-$v/checkpoint-2" \
  --export "outputs/$v"
"$py" "$s/scripts/verify_export.py" \
  --variant "$v" \
  --model "$w/$v" \
  --export "outputs/$v"
```

### Adapt Edge and resume the same schedule

Reference: [depth and fusion](references/adapt-target.md). This is a **new** four-layer run, not a continuation of the five-layer model. Keep `--steps 3` on both invocations. `--stop-after 1` means absolute update one; the callback requests a save there and returns Trainer's stop signal **after** saving. It does not kill the process or shorten the LR schedule.

Supply one zero-based target layer per draft layer in **strictly increasing order**. ModelOpt preserves your sequence; vLLM captures in decoder order. Reject unsorted IDs before training, resume or export. Never sort the metadata of a trained draft to make it load.

```bash
set -euo pipefail
w="$HOME/cosmos-dflash"
s=.agents/skills/cosmos3-optimization-train-dflash
py="$w/env-edge/bin/python"
base=(--variant edge --model "$w/edge" --modelopt "$w/Model-Optimizer" --trust-remote-code)
train=("${base[@]}" --run "$w/run-adapt" --steps 3 --depth 4 --target-layers 1,9,17,25)
"$py" "$s/scripts/train_export.py" train \
  "${train[@]}" \
  --stop-after 1
"$py" - "$w/run-adapt/checkpoint-1/trainer_state.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    state = json.load(f)
assert (state["global_step"], state["max_steps"]) == (1, 3)
print("Paused at 1 of 3")
PY
"$py" "$s/scripts/train_export.py" train \
  "${train[@]}" \
  --resume
"$py" "$s/scripts/train_export.py" export \
  "${base[@]}" \
  --checkpoint "$w/run-adapt/checkpoint-3" \
  --export outputs/adapt
"$py" "$s/scripts/verify_export.py" \
  --variant edge \
  --model "$w/edge" \
  --export outputs/adapt
```

Require `Starting global_step=1, max_steps=3` on resume and final `global_step=3, max_steps=3`. Four concatenated Edge features change the fusion matrix from `[2048, 10240]` to `[2048, 8192]`. Do not resume after changing the depth, taps, data, context, target, world size or schedule.

## Scale up with target-generated data

Reference: [data preparation and tuning](references/data-and-tuning.md). Use reviewed prompts with assistant answers generated by the deployed target. Hold out independent prompts and media; compare temperature 0.6 with variants before multiplying the corpus. Test one modality at a time. More multimodal data and block 16 are not universally better. Short-to-long context and deeper drafts have helped Super in some experiments; test them separately on your distribution. Super is not a wrapper preset.

On an allocated eight-GPU node, set `v` to the selected target and put the merged JSONL at `$HOME/cosmos-train.jsonl`. Every rank needs access to the same absolute media paths. First inspect the standalone preflight; the training command repeats it. For an exhaustive processor check add `--probe-rows 0` to preflight. Keep the host allocation and disk quota through export.

```bash
set -euo pipefail
v=edge
w="$HOME/cosmos-dflash"
s=.agents/skills/cosmos3-optimization-train-dflash
py="$w/env-$v/bin/python"
base=(--variant "$v" --model "$w/$v" --modelopt "$w/Model-Optimizer")
case "$v" in
  edge) base+=(--trust-remote-code) ;;
  nano) ;;
  *) exit 2 ;;
esac
train=("${base[@]}" --profile full --data "$HOME/cosmos-train.jsonl" --run "$w/full-$v" --gpus 8)
"$py" "$s/scripts/preflight.py" \
  "${train[@]}"
"$py" "$s/scripts/train_export.py" train \
  "${train[@]}" \
  --steps 4000 \
  --save-every 1000
"$py" "$s/scripts/train_export.py" export \
  "${base[@]}" \
  --checkpoint "$w/full-$v/checkpoint-4000" \
  --export "outputs/$v-full"
```

Full runs use sequence 16,384, block 8, 128 anchors and effective batch 16. For 1, 2 or 4 GPUs change only `--gpus` before starting; accumulation becomes 16, 8 or 4 respectively. `--steps` is a chosen total optimizer budget overriding epochs; 4,000 is not a quality target. Set it and the final checkpoint name together. For a scheduled interruption add `--stop-after` below that horizon and omit export until finished.

**Resume after interruption:** rerun the same training block with `--resume` added to `train` only, no old `--stop-after`. Use the original run directory; do not give a checkpoint path as `--run`. The highest numbered checkpoint must include consistent Trainer state, consolidated weights, ModelOpt state, tokenizer, optimizer, scheduler and rank RNG files. An incomplete latest save is a stop: preserve it for diagnosis, confirm the previous complete checkpoint, and move the incomplete one outside the run only with the owner's approval. Never silently roll back or extend a completed schedule.

## Export independently and verify the output

Reference: [export contract](references/recipe-deltas.md#step-4-export-a-saved-update). A saved checkpoint can be exported without training data or a new training launch. This example uses the Edge smoke and a **different** destination. Change the target, checkpoint and output together for another run; omit the trust switch for Nano. For a trusted notebook checkpoint without wrapper metadata add `--native` only after independently confirming the original target. Architecture checks cannot recover that provenance.

```bash
set -euo pipefail
w="$HOME/cosmos-dflash"
s=.agents/skills/cosmos3-optimization-train-dflash
"$w/env-edge/bin/python" "$s/scripts/train_export.py" export \
  --variant edge \
  --model "$w/edge" \
  --modelopt "$w/Model-Optimizer" \
  --trust-remote-code \
  --checkpoint "$w/run-edge/checkpoint-2" \
  --export outputs/edge-copy
"$w/env-edge/bin/python" "$s/scripts/verify_export.py" \
  --variant edge \
  --model "$w/edge" \
  --export outputs/edge-copy
```

1. Require exactly `config.json` and `model.safetensors` inside the export. The wrapper checks the exported tensors against the saved draft before creating a manifest. The [verifier](scripts/verify_export.py) checks `DFlashDraftModel`, Qwen3 draft geometry, target depth, mask, capture IDs, RoPE and **every** BF16 tensor shape. Expect 58 tensors at depth five, 47 at depth four. The five-layer Nano projection is `[4096, 20480]`. Block 8 proposes seven tokens; one position is the known context token.
2. Keep the sibling `<export>.manifest.json` separately. Export creates it exclusively; re-verification recomputes hashes for both files and the target. For a pre-existing trusted export **without** a manifest, `--create-manifest` on the verifier establishes a new baseline, not proof of its training history. Never regenerate a mismatching manifest. Report the target, step, loss, checks and artifact paths, not a speedup.
3. For deployment, follow the [OSS NIM Reasoner launch](../../../nim/README.md#2-start-the-server) and [speculation settings](../../../nim/docs/reasoner-optimizations.md). Use the matching variant, BF16 and original target. For a custom target mount it read-only at `/target` and set `COSMOS3_MODEL__MODEL_PATH=/target`. Mount the **compact export directory** read-only at `/draft`; add `COSMOS3_SPECULATIVE__METHOD=dflash`, `COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH=/draft` and `COSMOS3_SPECULATIVE__NUM_SPECULATIVE_TOKENS=7` to the container environment for block 8. Use absolute container paths readable by its UID. Confirm the resolved model and draft, not just a successful request.

Only for an already running OSS Reasoner on localhost, after checking its bundled JPEG is hydrated with Git LFS, run this client from `nim/`:

```bash
set -eu
cd nim
COSMOS_URL=http://127.0.0.1:8000 bash examples/first_request.sh reasoner
```

Require a nonempty caption and successful `result.json` in the printed attempt directory. The helper checks `/health` and discovers `/v1/models`. This verifies a request, not speculative acceptance. Use [the sibling evaluation skill](../cosmos3-optimization-evaluate-specdec/SKILL.md) to compare target-only and DFlash under matched prompts, sampling and concurrency.

## Troubleshoot before retrying

- **Quantization metadata or non-BF16 tensors:** these presets require unquantized BF16 weights. Inspect the root and `text_config`, `hf_quant_config.json` and the actual safetensor headers, not only the embedding or compute dtype. Use the matching BF16 source; do not delete metadata or relabel FP8 weights.
- **Unknown architecture or bad head sizes:** inspect the target's root and nested text config and run the selected interpreter's `-m pip show transformers`. Restore the Edge pin or convert Nano; require preflight success before relaunch.
- **Edge missing or unexpected keys on resume:** ModelOpt first reconstructs a consolidated HF model with `from_pretrained`. A second raw Trainer load can then report original names such as `to_q` versus `q_proj`. The restored step alone is not proof. Require `Matched … draft tensors` before the first resumed update and again on export. Stop on missing tensors during the initial model load, a changed frozen target or any failed check.
- **All labels masked, zero loss or near-zero accuracy:** run standalone preflight with `--probe-rows 0`. Check actual assistant boundaries, consecutive eligible tokens, truncation and target identity. Fix the examples or template and start fresh; do not switch off answer-only masking to hide the symptom.
- **Video decode or length error:** test the reported row with the real processor. Check absolute paths, TorchCodec/FFmpeg compatibility and expanded visual length. Reduce pixel, prompt or assistant caps or use a larger divisible sequence in a new run.
- **Nano video generation:** a healthy SGLang server can return plausible text without using the frames. Run the [reversed-clip check](references/data-and-tuning.md#check-that-the-target-sees-the-video) before generating a dataset. The OpenCV and attention workarounds there apply only to generation.
- **Out of memory or stalled save:** inspect `nvidia-smi`, `free -h`, `df -h` and quota on the actual rank and output mounts. Release unrelated loads, reduce sequence length for a new experiment or allocate more memory/storage. A fresh checkpoint must pass state checks before resuming.
- **Export fails or serving loads the wrong draft:** confirm the saved update, ModelOpt revision and target hash. Preserve incomplete outputs and use a fresh destination after fixing the cause. Re-run verification, check the container mount and Edge auxiliary-layer remap, then repeat the first request before benchmarking.
