<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# Worker Safety — Post-Train the Cosmos3-Edge Reasoner on iSafetyBench

> **Authors:** [Paula Ramos](https://www.linkedin.com/in/paula-ramos-phd/)
> **Organization:** [NVIDIA](https://nvidia.com/)

**Description.** iSafetyBench is a public set of industrial video labeled **hazard** or **normal**. This recipe scores the Cosmos3-Edge Reasoner on those clips with no training, then post-trains it four ways: full supervised fine-tuning and LoRA, each on the published class mix and on a train set balanced to equal class counts. All four checkpoints are scored on the same 165 held-out clips.

**Value.** A reader gets a zero-shot reference and four trained checkpoints evaluated on the same held-out clips. The recipe documents an important evaluation limitation: the Framework zero-shot path fixes four frames per clip, while post-trained exports perform best with the 2 FPS sampling used during training. Treat cross-path differences as directional, not as like-for-like gains. The procedure showcases inference and post-training of the Cosmos 3 Edge reasoner. The user downloads the dataset and keeps the license check. NVIDIA does not host the video.

| Clip                                                                                                                                                                                 | Recorded result                                                                |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------ |
| [Watch hazard corrected by post-training](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/hazard/-0zRCAh9_N4_trim_0.mp4) | **Hazard, corrected.** Truth: hazard. Zero-shot: normal. SFT and LoRA: hazard. |
| [Watch normal work that stayed correct](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/normal/0E-P6HrYYQI_trim_0.mp4)   | **Normal, kept.** Truth: normal. Zero-shot, SFT, and LoRA: normal.             |
| [Watch hazard still missed](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/hazard/uOAJL-g4Y_w_trim_2.mp4)               | **Hazard, still missed.** Truth: hazard. Zero-shot, SFT, and LoRA: normal.     |

| Model                                                                       | Workload                                | Use case                                      |
| --------------------------------------------------------------------------- | --------------------------------------- | --------------------------------------------- |
| `nvidia/Cosmos3-Edge` reasoner @ `344d602b128d1bbdacb43b08d0a3626f46343e29` | Zero-shot, then four post-training runs | Industrial video in, `hazard` or `normal` out |

## What You'll Build

- A **user-started download** of iSafetyBench from the authors' Hugging Face repo, pinned revision `8336f1c57076d598677effa1da9870b300790804`
- A **source-grouped split**: train 770 / val 165 / test 165, seed 1993. No YouTube source appears in two splits
- A **zero-shot baseline** of the untouched Edge reasoner on the 165 test clips
- **Four post-training runs** on the same prepared data:

| Run                          | Sampling                                         | Iterations | Export                      |
| ---------------------------- | ------------------------------------------------ | ---------: | --------------------------- |
| `isafety_sft_edge`           | unbalanced, as published                         |        200 | `hf_exports/iter_000000200` |
| `isafety_sft_edge_balanced`  | train manifest oversampled to equal class counts |        200 | `hf_exports/iter_000000200` |
| `isafety_lora_edge`          | unbalanced                                       |        300 | `hf_exports/iter_000000300` |
| `isafety_lora_edge_balanced` | train manifest oversampled                       |        300 | `hf_exports/iter_000000300` |

Run all four. Comparing a balanced SFT with an unbalanced LoRA mixes two changes and hides whether the gain came from the sampler or from the training method.

## Pipeline

| Stage | What happens                                                                         | GPU |
| ----- | ------------------------------------------------------------------------------------ | --- |
| 1     | User downloads the pinned snapshot. Profile the 1100 clips and the 151 source videos | no  |
| 2     | Grouped split, transcode to silent 480p, write the SFT conversations                 | no  |
| 3     | Zero-shot smoke test of Cosmos3-Edge on the test split                               | yes |
| 4     | Full SFT and LoRA, each unbalanced and balanced                                      | yes |
| 5     | Score all four exports against the zero-shot run, same clips, same prompt            | yes |

## Prerequisites

### GPU

This recipe runs on a local GPU. The recorded run used one RTX PRO 6000 Blackwell Server (97.9 GB). Full SFT reserved about 93 GB. LoRA rank 16 reserved about 41 GB. A local card in that class is enough for the full recipe. A card with 48 GB is enough for the LoRA jobs.

To run the same steps on a rented machine, so the recipe stays reusable when the workstation changes, use [NVIDIA Brev](https://docs.nvidia.com/brev/latest/). Brev rents GPU virtual machines. You search for a GPU, create an instance, and open a shell on it. Files in `/home/ubuntu/workspace` stay on disk when the instance is stopped.

- [Brev documentation](https://docs.nvidia.com/brev/latest/)
- [Quickstart](https://docs.nvidia.com/brev/getting-started/quickstart): install the CLI, log in, and create the first instance
- [GPU instances](https://docs.nvidia.com/brev/concepts/gpu-instances): what an instance is, and that `/home/ubuntu/workspace` survives stop

```bash
brev search gpu --min-vram 96 --sort price    # full SFT and LoRA
brev search gpu --min-vram 48 --sort price    # LoRA only
brev create isafetybench --gpu <type from that search>
brev shell isafetybench
```

Stop the instance when the run finishes. On Brev, keep this folder and the framework checkout under `/home/ubuntu/workspace` so they stay on disk after a stop.

Install cosmos-framework once, following the [shared setup guide](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/setup.md). Read the CUDA line from `nvidia-smi`. Driver r580 or newer uses `cu130-train`. Driver r575 uses `cu128-train`.

> **Skill note (not in the source):** the source cloned cosmos-framework here and checked out commit `f44bc4775e748a7c61abc1c4a919c9449d1e5985`. This recipe now ships inside the framework and runs on the checkout that contains this skill, so the block below changes into that checkout instead: replace `/absolute/path/to/cosmos-framework` with that checkout's root, the directory with `pyproject.toml`. That checkout pins uv 0.11.29 (`[tool.uv] required-version` in its `pyproject.toml`): a plain `uv sync` with another uv does not install (uv 0.13.0 stops with `Required uv version`; uv 0.8.22, which cannot read this `[tool.uv]` table, warns `Failed to parse pyproject.toml during settings discovery` and ends with `No solution found when resolving dependencies`; both measured for this repository on 2026-12-08), and `uvx --from uv==0.11.29 uv` runs the pinned version from whatever uv is installed. As root, for example in a container, drop `sudo`. The `setup` step in [SKILL.md](SKILL.md) does the same in one command and picks the group from the driver.

```bash
export PATH="$HOME/.local/bin:$PATH"
sudo apt-get update && sudo apt-get install -y ffmpeg git git-lfs
cd /absolute/path/to/cosmos-framework    # the checkout that contains this skill
# Reuse uvx or verify the pinned uv installer before running it.
bash .agents/skills/cosmos3-edge-worker-safety/scripts/run_subset.sh ensure_uvx
uvx --from uv==0.11.29 uv sync --all-extras --group=cu130-train    # r575: --group=cu128-train
```

`ffmpeg` and `ffprobe` are required before the profile and the transcode. `uv` lives in `~/.local/bin`, which a non-login shell does not put on `PATH`. Set `HF_TOKEN` in this shell before the downloads. Do not write the token into a file in this folder.

The code that this page runs is [`isafetybench/`](isafetybench/) next to this file. Copy that folder onto the machine. It is empty of data: no clips, no checkpoints, no metrics. The run creates those.

```bash
export COSMOS_FRAMEWORK_DIR=/absolute/path/to/cosmos-framework
export APP=/absolute/path/to/isafetybench
cd "$APP"
source env.sh
```

| Requirement                                                | Why                                                                                                   |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| Hugging Face login the user starts                         | the dataset download is user-initiated                                                                |
| `ffmpeg` / `ffprobe`                                       | profiling and the silent 480p transcode                                                               |
| About 120 GB free disk if all four runs are kept           | dataset 1.3 GB, Edge snapshot 8.6 GB, 480p corpus, one DCP plus one export per run                    |
| LoRA only: Reasoner LoRA support in the framework checkout | The checkout must contain `lora_enabled` and `merged_weight`. The check is in [Resources](#resources) |

Two loader rules:

- `torchcodec` needs the venv's own CUDA libraries. `source env.sh` puts the venv `nvidia/*/lib` directories on `LD_LIBRARY_PATH`. An empty `LD_LIBRARY_PATH` leaves every decode failing on `libnppicc.so.12`.
- Do not load `nvidia/Cosmos3-Edge` with plain `transformers`. The snapshot stores the language model under pre-remap names (`to_q` / `to_k` / `to_v` / `to_out`). The load warns and does not raise, and the model then emits fluent nonsense. Score the base snapshot with `cosmos_framework.scripts.inference`. Score a training export with `transformers`.

### Resources

Open these addresses. The URL is the identifier. A short name is only a label for the row.

| What               | Address                                                                                                                                                                                                          |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Framework          | The cosmos-framework checkout that contains this skill, `$COSMOS_FRAMEWORK_DIR`. Skill note below the table                                                                                                      |
| Setup              | [docs/setup.md](https://github.com/NVIDIA/cosmos-framework/blob/main/docs/setup.md)                                                                                                                              |
| Reasoner snapshot  | [`nvidia/Cosmos3-Edge` @ `344d602b128d1bbdacb43b08d0a3626f46343e29`](https://huggingface.co/nvidia/Cosmos3-Edge/tree/344d602b128d1bbdacb43b08d0a3626f46343e29)                                                   |
| Dataset snapshot   | [`raiyaanabdullah/isafety-bench` @ `8336f1c57076d598677effa1da9870b300790804`](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/tree/8336f1c57076d598677effa1da9870b300790804)                      |
| Application `$APP` | [`isafetybench/`](isafetybench/) next to this file: `isafety/prepare.py`, `launch/launch_sft_isafety_edge.sh`, `launch/launch_lora_isafety_edge.sh`, `toml/isafety_sft_edge.toml`, `toml/isafety_lora_edge.toml` |

> **Skill note (not in the source):** the source pinned the framework to commit `f44bc4775e748a7c61abc1c4a919c9449d1e5985` (release 2026-10-09) and merged a framework pull request for the Reasoner LoRA export onto it with `git fetch` and `git merge`. Both pins and that merge step are removed: the recipe runs on the framework checkout that contains this skill, which has Reasoner LoRA. The LoRA TOML and `isafetybench/isafety/hf_eval.py` name that checkout's LoRA keys and module paths, and the two searches below name its files (the source searched two other files, one of which this checkout does not have). The numbers under [Results](#results) were recorded on the source's pins and have not been re-measured on this checkout.

LoRA support is in `$COSMOS_FRAMEWORK_DIR` when both searches match:

```bash
grep -q lora_enabled \
  "$COSMOS_FRAMEWORK_DIR/cosmos_framework/configs/base/defaults/reasoner_policy.py" \
  && grep -q merged_weight \
  "$COSMOS_FRAMEWORK_DIR/cosmos_framework/checkpoint/formats/huggingface.py" \
  && echo "LoRA export support is in this checkout"
```

Skip `launch_lora_isafety_edge.sh` when they fail. A LoRA job on a checkout without both strings finishes as a full fine-tune at the LoRA learning rate.

### GPU you need

Recorded on one RTX PRO 6000 Blackwell (97.9 GB), `NPROC_PER_NODE=1`. Full SFT uses `activation_checkpointing.mode = "full"` and reserves about 93 GB. LoRA rank 16 reserved about 41 GB on that server. Do not drop a full-SFT job and then compare the remaining LoRA number with a balanced-SFT number from another machine.

## Dataset

| Name         | Source                                                                                                                                        | Licence                                  | Size              |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ----------------- |
| iSafetyBench | [`raiyaanabdullah/isafety-bench`](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench) @ `8336f1c57076d598677effa1da9870b300790804` | CC BY-NC-SA 4.0. Non-commercial use only | 1.3 GB, 1100 MP4s |

The published download is two folders, `hazard/` (420 clips) and `normal/` (680 clips). There are no captions, no per-action labels, and no official split in that snapshot. The files come from about 151 YouTube videos. Filenames are `<youtube_id>_trim_<n>.mp4`. Clips that share a YouTube id are near-duplicates. The dataset was not modified.

These conditions apply to every use of the data:

- **Demo only.** Use is a demonstration of Cosmos 3 Edge reasoner inference and post-training.
- **No redistribution.** NVIDIA does not host, mirror, or re-share the dataset, the clips, the frames, or the thumbnails. Do not commit the download, and do not copy it into this repository.
- **The user starts the download.** Before fetching, confirm that the content and the licence are appropriate for the intended use. Each user is responsible for checking the content of datasets and the applicable licenses and determining if suitable for the intended use.
- **Takedown.** If the dataset author objects, this recipe and its use of the data come out.
- **No new personal data.** Do not identify people, create biometric identifiers or voiceprints, add sensitive attributes, or synthesize content that mimics a person. Store the download, the prepared media, and the checkpoints on access-restricted local disk. The transcode removes audio.

The card describes an open-vocabulary multi-label benchmark. Those extra annotations are not in this Hugging Face snapshot. This recipe does the binary task the snapshot supports. Chance on a balanced test set is **0.50**.

```bash
# The user reviews the licence, then fetches only the MP4s and the dataset card.
python - << 'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path("work/datasets/isafety-bench")
snapshot_download(
    repo_id="raiyaanabdullah/isafety-bench",
    repo_type="dataset",
    revision="8336f1c57076d598677effa1da9870b300790804",
    local_dir=str(root),
    allow_patterns=["hazard/*.mp4", "normal/*.mp4", "README.md"],
)
n = len(list(root.glob("hazard/*.mp4"))) + len(list(root.glob("normal/*.mp4")))
assert n == 1100, n
print(f"dataset ready: {n} clips")
PY
```

Download the reasoner the same way. Exclude nothing: the training loader reads the snapshot's safetensors index.

```bash
python - << 'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="nvidia/Cosmos3-Edge",
    revision="344d602b128d1bbdacb43b08d0a3626f46343e29",
    local_dir="checkpoints/Cosmos3-Edge",
)
PY
export EDGE_MODEL_PATH="$PWD/checkpoints/Cosmos3-Edge"
export ISAFETY_ROOT="$PWD/work/datasets/isafety-bench"
```

## Splits

`isafety.prepare.plan_splits` assigns **whole source videos**, stratified by class, seed 1993, targeting 70 / 15 / 15 of the clips. Within each class the largest source is assigned first, because one source is 102 clips and cannot be split.

| Split | Clips | Sources | normal | hazard |
| ----- | ----: | ------: | -----: | -----: |
| train |   770 |      64 |    476 |    294 |
| val   |   165 |      43 |    102 |     63 |
| test  |   165 |      44 |    102 |     63 |

Val and test stay unbalanced. Only the train manifest is oversampled, and only for the two balanced jobs. After a balanced job, restore the unbalanced manifest before the next job.

## Commands

From `$APP`, with `env.sh` sourced and `COSMOS_FRAMEWORK_DIR` set.

> **Skill note (not in the source):** the blocks of this section share one shell. `source env.sh` and the variables that earlier blocks export (`ISAFETY_ROOT`, `EDGE_MODEL_PATH`, `VIDEOPHYSICS_ROOT`, `OUTPUT_ROOT`, `EXPORT`, `OUT`) do not carry over to a new shell call, and the relative paths resolve against `$APP`. When every block runs in its own shell call, as a coding agent runs them, start each call with `cd "$APP" && source env.sh` and the exports that block needs, as absolute paths. [SKILL.md](SKILL.md) runs the same path on a small subset with one self-contained command per step.

**1. Profile.** Expect 1100 clips, about 151 sources, and a largest source near 9% of the corpus. A directory other than `hazard/` or `normal/` is a failed download.

```bash
cd "$APP"
python - << 'PY'
import json, os
from pathlib import Path
from isafety import dataset
root = Path(os.environ["ISAFETY_ROOT"])
clips = dataset.index_clips(root)
summary = dataset.summarize(clips)
print(json.dumps(summary, indent=1))
assert summary["num_clips"] == 1100
PY
```

**2. Prepare.** Writes `videophy2_train/` and `videophy2_val/` under the output root. Those directory names are the dataset keys the shipped `videophy2_sft_edge` dataflow already knows. Transcode is 480p, aspect ratio kept, audio removed. Also transcode the test clips so the base model and the exports see the same files.

```bash
export VIDEOPHYSICS_ROOT="$PWD/work/data/isafety_sft"
python - << 'PY'
import json, os
from pathlib import Path
from isafety import dataset, prepare
root = Path(os.environ["ISAFETY_ROOT"])
out = Path(os.environ["VIDEOPHYSICS_ROOT"])
clips = dataset.index_clips(root)
manifest = prepare.build(root, out, clips=clips, workers=8)
print(json.dumps(manifest["counts"], indent=1))
plan = prepare.plan_splits(clips)
assert not ({c.source for c in plan.train} & {c.source for c in plan.test})
prepare.transcode_clips(plan.test, out / "test_media")
print("prepared", manifest["train"]["clips"], "train clips,", len(plan.test), "test clips")
PY
```

**3. Check the think-block alignment before any training.** Cosmos3-Edge opens a `<think>` block at generation time. A training target with no think tags is rendered as a closed `<think></think>` and the two disagree at the first token. Training then looks like it did nothing. `taxonomy.THINK_PREFIX` is `<think>\n</think>\n`. The rendered training text must start with the inference prompt. Stop if the assertion fails.

The classification prompt asks for one line of JSON and nothing else: `{"label": "<hazard|normal>"}`. The assistant target is that JSON, prefixed with the empty think block. Train and eval use the same prompt string, `taxonomy.CLASSIFY_PROMPT`.

```bash
python - << 'PY'
from isafety.prepare import _conversation
from isafety.taxonomy import CLASSIFY_PROMPT, THINK_PREFIX, training_target
from isafety.dataset import Clip

clip = Clip("sample", "sample.mp4", 1, "hazard", "sample", 1, 1, 1.0, 1, 1.0, 1.0, "h264", False)
user = _conversation(clip)["conversations"][0]["content"][1]["text"]
target = _conversation(clip)["conversations"][1]["content"][0]["text"]
assert user == CLASSIFY_PROMPT
assert target == training_target(1) == THINK_PREFIX + '{"label": "hazard"}'
assert training_target(0).endswith('{"label": "normal"}')
print("think-prefix check passed")
PY
```

**4. Zero-shot.** About 40 minutes for 165 clips on one RTX PRO 6000 Blackwell Server (97.9 GB), through the framework inference entry point, `max_new_tokens` 1024. Write `metrics_zeroshot.json`. Score the base snapshot with `isafety.inference`, which calls `cosmos_framework.scripts.inference`. Do not load it with `transformers`.

```bash
python - << 'PY'
import json, os
from dataclasses import replace
from pathlib import Path
from isafety import dataset, evaluate, inference, prepare, taxonomy

root = Path(os.environ["ISAFETY_ROOT"])
media = Path(os.environ["VIDEOPHYSICS_ROOT"]) / "test_media"
plan = prepare.plan_splits(dataset.index_clips(root))
test = [replace(c, path=str(media / f"{c.clip_id}.mp4")) for c in plan.test]
missing = [c.clip_id for c in test if not Path(c.path).is_file()]
assert not missing, missing[:5]
sample = Path("work/zeroshot_samples.jsonl")
inference.build_sample_file(test, taxonomy.CLASSIFY_PROMPT, sample)
inference.run_inference(
    sample, "work/zeroshot", os.environ["EDGE_MODEL_PATH"], os.environ["COSMOS_FRAMEWORK_DIR"],
)
gens = inference.collect("work/zeroshot")
metrics = evaluate.score(
    {k: inference.answer_span(v) for k, v in gens.items()},
    {c.clip_id: c.class_id for c in test},
    {k: v.finished for k, v in gens.items()},
)
Path("results").mkdir(exist_ok=True)

def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value

Path("results/metrics_zeroshot.json").write_text(json.dumps(_jsonable(metrics), indent=2))
print("balanced_accuracy", round(metrics["balanced_accuracy"], 3), "n", metrics["num_scored"])
PY
```

**5. The four training jobs.** Each launch is the application shell. It calls `torchrun -m cosmos_framework.scripts.train --sft-toml=...` and points the collator at `isafety.collate.EdgePaddedVLMCollator`. That collator is required: the stock collator pads to a multiple of 16 and masks the pad, and Edge then builds mRoPE over the unpadded length, so most samples crash in the first attention block.

Balance only the train split, train, score, then restore. Leave val and test alone.

> **Skill note (not in the source):** the two full-SFT jobs of this block reserved about 93 GB on the authors' 97.9 GB card, the two LoRA jobs about 41 GB. On a GPU with less memory than that card, for example 80 GB, full SFT is unverified and not a route: run only the two LoRA jobs of this block there.

```bash
export EDGE_MODEL_PATH="${EDGE_MODEL_PATH:?}"
export VIDEOPHYSICS_ROOT="${VIDEOPHYSICS_ROOT:?}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs/train}"
export NPROC_PER_NODE=1

# Unbalanced full SFT. ~24 min on one 96 GB Blackwell.
python -c "from isafety import prepare; import os; from pathlib import Path; prepare.restore_unbalanced(Path(os.environ['VIDEOPHYSICS_ROOT'])/'videophy2_train')"
EXTRA_TAIL_OVERRIDES="job.name=isafety_sft_edge trainer.validation_iter=50 trainer.max_val_iter=20 checkpoint.save_iter=200 checkpoint.hf_export.enabled=true" \
  bash launch/launch_sft_isafety_edge.sh

# Balanced full SFT. Same 200 iterations. The only change is the train prior.
python - << 'PY'
import os
from pathlib import Path
from isafety import dataset, prepare
root = Path(os.environ["ISAFETY_ROOT"])
train = Path(os.environ["VIDEOPHYSICS_ROOT"]) / "videophy2_train"
prepare.restore_unbalanced(train)
print(prepare.balance_manifest(train, dataset.index_clips(root)))
PY
EXTRA_TAIL_OVERRIDES="job.name=isafety_sft_edge_balanced trainer.validation_iter=50 trainer.max_val_iter=20 checkpoint.save_iter=200 checkpoint.hf_export.enabled=true" \
  bash launch/launch_sft_isafety_edge.sh
python -c "from isafety import prepare; import os; from pathlib import Path; prepare.restore_unbalanced(Path(os.environ['VIDEOPHYSICS_ROOT'])/'videophy2_train')"

# Unbalanced LoRA, then balanced LoRA.
# Skip both unless the Resources searches find lora_enabled and merged_weight.
# LoRA: 300 iterations, validation every 75.
EXTRA_TAIL_OVERRIDES="job.name=isafety_lora_edge trainer.validation_iter=75 trainer.max_val_iter=20 checkpoint.save_iter=300 checkpoint.hf_export.enabled=true" \
  bash launch/launch_lora_isafety_edge.sh

python - << 'PY'
import os
from pathlib import Path
from isafety import dataset, prepare
root = Path(os.environ["ISAFETY_ROOT"])
train = Path(os.environ["VIDEOPHYSICS_ROOT"]) / "videophy2_train"
prepare.restore_unbalanced(train)
print(prepare.balance_manifest(train, dataset.index_clips(root)))
PY
EXTRA_TAIL_OVERRIDES="job.name=isafety_lora_edge_balanced trainer.validation_iter=75 trainer.max_val_iter=20 checkpoint.save_iter=300 checkpoint.hf_export.enabled=true" \
  bash launch/launch_lora_isafety_edge.sh
python -c "from isafety import prepare; import os; from pathlib import Path; prepare.restore_unbalanced(Path(os.environ['VIDEOPHYSICS_ROOT'])/'videophy2_train')"
```

On a GPU without a usable flash-attn build, append `model.config.policy.attn_implementation=sdpa` to `EXTRA_TAIL_OVERRIDES`.

Exports land at:

```text
$OUTPUT_ROOT/cosmos3/isafety/isafety_sft_edge/hf_exports/iter_000000200
$OUTPUT_ROOT/cosmos3/isafety/isafety_sft_edge_balanced/hf_exports/iter_000000200
$OUTPUT_ROOT/cosmos3/isafety/isafety_lora_edge/hf_exports/iter_000000300
$OUTPUT_ROOT/cosmos3/isafety/isafety_lora_edge_balanced/hf_exports/iter_000000300
```

**6. Score each export** with `isafety.hf_eval` on the same 165 silent 480p test clips and `taxonomy.CLASSIFY_PROMPT`. Write these files under `$APP/results/`:

- `metrics_zeroshot.json`
- `metrics_sft.json`
- `metrics_sft_balanced.json`
- `metrics_lora.json`
- `metrics_lora_balanced.json`

Score an export with `isafety.hf_eval`. The export is a transformers checkpoint. The framework inference command cannot read it. Repeat the block for each export, changing `EXPORT` and `OUT`.

```bash
export EXPORT="$OUTPUT_ROOT/cosmos3/isafety/isafety_lora_edge_balanced/hf_exports/iter_000000300"
export OUT=results/metrics_lora_balanced.json
python - << 'PY'
import json, os
from dataclasses import replace
from pathlib import Path
from isafety import dataset, evaluate, hf_eval, inference, prepare, taxonomy

root = Path(os.environ["ISAFETY_ROOT"])
media = Path(os.environ["VIDEOPHYSICS_ROOT"]) / "test_media"
plan = prepare.plan_splits(dataset.index_clips(root))
test = [replace(c, path=str(media / f"{c.clip_id}.mp4")) for c in plan.test]
model, processor = hf_eval.load(os.environ["EXPORT"])
raw = hf_eval.generate(
    model,
    processor,
    test,
    taxonomy.CLASSIFY_PROMPT,
    video_fps=2.0,
    pin_sampling=True,
)
metrics = evaluate.score(
    {k: hf_eval.answer_span(v) for k, v in raw.items()},
    {c.clip_id: c.class_id for c in test},
    {k: hf_eval.finished(v) for k, v in raw.items()},
)
out = Path(os.environ["OUT"])
out.parent.mkdir(exist_ok=True)

def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value

out.write_text(json.dumps(_jsonable(metrics), indent=2))
print(out, "balanced_accuracy", round(metrics["balanced_accuracy"], 3))
PY
```

This command evaluates a post-trained export with the 2 FPS sampling used for
training. `pin_sampling=True` is required: without it, the processor resamples
the decoded frame list to four frames and `video_fps` has no effect. The
Framework zero-shot path also fixes four frames and cannot currently be pinned
without a framework change. Record the frame count with each metric file and
treat zero-shot as a reference, not a like-for-like gain baseline.

**7. Write the report.** This is required. The metrics JSON is the score. The HTML page is how you look at a success and a failure. It links each clip back to the authors' repository. It does not copy the video.

```bash
cd "$APP"
python - << 'PY'
import os
from pathlib import Path
from isafety import dataset, html_report
root = Path(os.environ["ISAFETY_ROOT"])
clips = dataset.index_clips(root)
results = Path("results")
html_report.build(results, Path("report/isafety_report.html"), clips=clips)
html_report.write_predictions_table(results, results / "test_split_predictions.csv", clips=clips)
print("report/isafety_report.html")
print("results/test_split_predictions.csv")
PY
```

Open `report/isafety_report.html` in a browser. The filter buttons are the showcase: **SFT + balanced correct**, **SFT + balanced wrong**, **Fixed by post-training**, **Regressed**, **Missed hazard**.

### Files this run must create

Start from the code in [`isafetybench/`](isafetybench/). After a finished run these paths exist on that machine and are not committed:

| Path                                                                | What it is                                                  |
| ------------------------------------------------------------------- | ----------------------------------------------------------- |
| `work/datasets/isafety-bench/hazard/*.mp4` and `normal/*.mp4`       | the user-started download, 1100 clips                       |
| `checkpoints/Cosmos3-Edge/`                                         | the pinned reasoner snapshot                                |
| `work/data/isafety_sft/`                                            | silent 480p train and val conversations, plus `test_media/` |
| `work/data/isafety_sft/split_manifest.json`                         | 770 / 165 / 165, grouped by source                          |
| `results/clip_index.json`                                           | the profile from stage 1                                    |
| `results/metrics_zeroshot.json` and the four `metrics_*.json` files | one score file per run                                      |
| `results/test_split_predictions.csv`                                | 165 rows, truth and each run's prediction                   |
| `report/isafety_report.html`                                        | the same 165 rows, with a link to each source clip          |
| `outputs/train/cosmos3/isafety/<job>/hf_exports/iter_*`             | the four inference checkpoints                              |

## Settings

Shared by all four jobs: experiment `videophy2_sft_edge`, `precision=bfloat16`, `grad_accum_iter=8`, `activation_checkpointing.mode=full`, `max_sequence_length=16000`, `wandb_mode=disabled`, seed 1993.

|                | Full SFT                                   | LoRA                                                        |
| -------------- | ------------------------------------------ | ----------------------------------------------------------- |
| TOML           | `toml/isafety_sft_edge.toml`               | `toml/isafety_lora_edge.toml`                               |
| Learning rate  | 1e-6                                       | 5e-6                                                        |
| Iterations     | 200                                        | 300                                                         |
| Trainable      | everything except the frozen SigLIP2 tower | rank 16, alpha 32, `q_proj,k_proj,v_proj,o_proj`            |
| LoRA exclusion | —                                          | `^model\.visual\.` so adapters stay out of the vision tower |
| Optimizer keys | all                                        | `lora_` only                                                |
| Validation     | every 50 steps, 20 val iters               | every 75 steps, 20 val iters                                |
| Checkpoint     | save and export at step 200                | save and export at step 300                                 |

`lora_B` starts at zero, so LoRA uses the higher learning rate and the longer schedule. The vision tower shares three projection names with the language model. Without the path exclusion, adapters land in the frozen tower and the run still looks healthy.

> **Skill note (not in the source):** the LoRA column records the source's settings. On the framework checkout that contains this skill, `toml/isafety_lora_edge.toml` sets `lora_target_modules = "mixer.q_proj,mixer.k_proj,mixer.v_proj,mixer.o_proj"` and has no `lora_exclude_path_regex`: this checkout's TOML schema rejects that key (`Extra inputs are not permitted`), and the path-qualified names select the same language-model projections and keep adapters out of the vision tower. Do not add the key back and do not use the plain names.

A DCP checkpoint is only needed to resume. A LoRA DCP was 9.2 GB and its HF export was 4.6 GB. LoRA adapters are merged on export, so a LoRA export has no `lora_` keys.

## Results

Recorded on 1× RTX PRO 6000 Blackwell (97.9 GB), driver 575.57.08,
PyTorch `2.10.0+cu128`, with the pinned model, dataset, and framework revisions
above. Every row scores the same 165 held-out clips (102 normal, 63 hazard);
the clip-set hash is `2fd6619565ca947f`. **Chance is 0.50.**

> **Skill note (not in the source):** "the framework revisions above" are the source's pins, which this file no longer carries: framework commit `f44bc4775e748a7c61abc1c4a919c9449d1e5985` plus the Reasoner LoRA pull request that the source merged onto it. Nothing in this section has been re-measured on the framework checkout that contains this skill. There the LoRA TOML selects the language-model projections by path-qualified target names in place of the source's `lora_exclude_path_regex` (the note in `isafetybench/toml/isafety_lora_edge.toml`).

> [!IMPORTANT]
> Read the frame row before comparing columns. Zero-shot receives four frames
> through the Framework path, while the post-trained rows use the 2 FPS
> sampling seen during training. The table characterizes each checkpoint under
> its appropriate inference setting; it is not a controlled estimate of gain
> over zero-shot.

These three held-out hazards were all called normal by the base model. They show what SFT and LoRA each change.

| Clip                                                                                                                                                                                     | Recorded result                                                                                                        |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [Watch hazard fixed by both SFT and LoRA](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/hazard/-BzGMvclD88_trim_2.mp4)     | **SFT and LoRA both fix it.** Truth: hazard. Zero-shot: normal. SFT: hazard. LoRA: hazard.                             |
| [Watch hazard fixed by SFT only](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/hazard/2HrxaCu8fFY_clip0_trim_7.mp4)        | **SFT fixes it. LoRA does not.** Truth: hazard. Zero-shot: normal. SFT: hazard. LoRA: normal.                          |
| [Watch hazard fixed by LoRA and balanced SFT](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/hazard/-0zRCAh9_N4_trim_3.mp4) | **LoRA fixes it. Plain SFT does not.** Truth: hazard. Zero-shot: normal. SFT: normal. SFT + balanced and LoRA: hazard. |

| Metric                | zero-shot |       SFT | SFT + balanced |      LoRA | LoRA + balanced |
| --------------------- | --------: | --------: | -------------: | --------: | --------------: |
| Frames per clip       |         4 |       ~14 |            ~14 |      4–16 |            4–16 |
| Accuracy              |     0.770 | **0.903** |      **0.903** |     0.842 |           0.800 |
| **Balanced accuracy** | **0.762** | **0.915** |      **0.919** | **0.851** |       **0.829** |
| Hazard recall         |     0.730 |     0.968 |      **0.984** |     0.889 |           0.952 |
| Hazard precision      |     0.687 | **0.813** |          0.805 |     0.757 |           0.674 |
| Missed hazards        |        17 |         2 |          **1** |         7 |               3 |
| JSON parse rate       |     0.988 | **1.000** |      **1.000** |     0.994 |           0.994 |
| Truncation rate       |     0.018 | **0.000** |      **0.000** |     0.006 |           0.006 |
| Seconds per clip      |      6.12 |      2.22 |           2.20 |      3.23 |            3.25 |

Per-class recall, test support in brackets:

| Class  | Support | zero-shot |   SFT | SFT + balanced |  LoRA | LoRA + balanced |
| ------ | ------: | --------: | ----: | -------------: | ----: | --------------: |
| normal |     102 |     0.794 | 0.863 |          0.853 | 0.814 |           0.706 |
| hazard |      63 |     0.730 | 0.968 |          0.984 | 0.889 |           0.952 |

### Frame-sampling check

Training decodes at 2 FPS and retains 10–17 frames. By default, the export
processor resamples its input to four frames even when `video_fps=2.0` is
passed. The measured sensitivity for each LoRA export is:

| Export          | Evaluation setting                 | Frames | Accuracy | Balanced accuracy | Normal recall | JSON parse rate |
| --------------- | ---------------------------------- | -----: | -------: | ----------------: | ------------: | --------------: |
| LoRA            | processor default                  |      4 |    0.624 |             0.660 |         0.510 |           0.752 |
| LoRA            | `pin_sampling=True`, 2 FPS         |   4–16 |    0.842 |             0.851 |         0.814 |           0.994 |
| LoRA + balanced | processor default                  |      4 |    0.655 |             0.696 |         0.520 |           0.770 |
| LoRA + balanced | `pin_sampling=True`, 2 FPS         |   4–16 |    0.800 |             0.829 |         0.706 |           0.994 |

The four-frame setting is off-distribution for the post-trained exports and
mostly reduces normal recall and answer-format compliance. JSON parse rate is a
quick diagnostic: a post-trained result far below 0.99 likely used the wrong
sampling policy. The current Framework zero-shot path cannot be pinned to the
training setting, so do not report zero-shot-to-post-training deltas as a
controlled measurement.

## Examples

These three clips are from the pinned dataset revision. The page links to the authors' files. It does not store the video. Labels are from the recorded run: zero-shot, then SFT with balanced sampling.

| What it shows                           | Clip in the authors' repo                                                                                                                                                    | Truth  | Zero-shot | SFT + balanced |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | --------- | -------------- |
| A hazard the post-training corrected    | [`hazard/-0zRCAh9_N4_trim_0.mp4`](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/hazard/-0zRCAh9_N4_trim_0.mp4) | hazard | normal    | hazard         |
| Normal work that stayed correct         | [`normal/0E-P6HrYYQI_trim_0.mp4`](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/normal/0E-P6HrYYQI_trim_0.mp4) | normal | normal    | normal         |
| A hazard the post-training still missed | [`hazard/uOAJL-g4Y_w_trim_2.mp4`](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/blob/8336f1c57076d598677effa1da9870b300790804/hazard/uOAJL-g4Y_w_trim_2.mp4) | hazard | normal    | normal         |

The full success and failure list is `report/isafety_report.html` after step 7. Filter **SFT + balanced correct** for the successes and **SFT + balanced wrong** for the failures. Each row links to that clip in the authors' repository.

### How you know it worked

- The download is 1100 files, `hazard/*.mp4` and `normal/*.mp4`, revision `8336f1c5`, and those files are not in the git tree.
- `split_manifest.json` shows train/val/test counts 770/165/165, and no source id is in two splits.
- Prepared MP4s have no audio stream.
- The think-prefix assertion passed before training.
- Each finished job has `config.json` and at least one `.safetensors` in its `hf_exports/iter_*` directory.
- The train manifest is restored to the unbalanced file after the balanced jobs.
- `results/` contains the five `metrics_*.json` files, and `results/test_split_predictions.csv` has 165 data rows.
- `report/isafety_report.html` opens and lists the same 165 clips, with a link on each row.
- JSON parse rate on the post-trained SFT export is 1.0, truncation rate is 0, balanced accuracy is above the 0.50 chance floor, and the model did not collapse onto one label.
- The comparison table has five model columns: zero-shot, SFT, SFT + balanced, LoRA, and LoRA + balanced. Include the frame count for every column.

## Prompt and agent guide

**Prompt.** One prompt for training and evaluation:

```text
You are an industrial workplace-safety video analyst. Watch this video from an industrial or construction environment and decide whether it shows a hazardous incident or normal operation.

Answer "hazard" if the video shows an accident, a near-miss, unsafe behaviour, equipment failure, fire, a fall, a collision, or any event that endangers people or property.
Answer "normal" if the video shows routine work proceeding safely, with no incident.

Judge only what is visible. Neither answer is preferred: report what the video actually shows.

Respond with one line of JSON and nothing else, in exactly this form:
{"label": "<hazard|normal>"}
```

The assistant target for class `hazard` or `normal` is `<think>\n</think>\n` plus `{"label": "<hazard|normal>"}`.

**Running this recipe with a coding agent.**

- Resolve every external dependency from the [Resources](#resources) table. Use the URL in that row. Do not search the web for the dataset by name.
- The dataset download is user-initiated. Do not commit it, rehost it, or copy clips into the recipe.
- Run the four jobs in the Commands section. Restore the unbalanced manifest between them.
- Do not load Edge with plain `transformers`.
- Do not report a score as a certified safety result.
- A run is finished only when the checks under "How you know it worked" pass.

## Known limitations

- **Demo only, non-commercial.** CC BY-NC-SA 4.0. Not for a product, a customer delivery, or a redistributed bundle of the clips.
- **Not a safety system.** 165 test clips from 44 source videos of public footage. Do not present the scores as occupational-safety monitoring.
- **Binary labels only.** Multi-label action tags are not in the Hugging Face snapshot this recipe downloads.
- **Near-duplicates.** A clip-level random split leaks sources and inflates the score. Keep the source-grouped split.
- **Single seed.** Every recorded run is seed 1993, one repetition. Per-class moves of a few points on 63 hazard clips are directional.
- **Training/evaluation sampling differs.** Training retains the frames decoded
  at 2 FPS. The Framework zero-shot path and the export processor default each
  reduce a clip to four frames. `pin_sampling=True` restores the training
  setting for exports but not for zero-shot, so no single configuration
  currently aligns all paths. Compare results only within one sampling setting.
- **LoRA needs Reasoner LoRA support in the framework checkout.** Run the two searches in [Resources](#resources) first. A checkout that fails them will finish the LoRA jobs as a full fine-tune and report a misleading result.

## Document Information

|             |                                                                                                                                                                                                                                                                                           |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Application | [`isafetybench/`](isafetybench/) next to this file. A new machine copies this folder and creates the files in [Files this run must create](#files-this-run-must-create)                                                                                                                   |
| Framework   | The cosmos-framework checkout that contains this skill. The recorded results used commit [`f44bc4775e748a7c61abc1c4a919c9449d1e5985`](https://github.com/NVIDIA/cosmos-framework/commit/f44bc4775e748a7c61abc1c4a919c9449d1e5985) with the Reasoner LoRA change the source merged onto it |
| Model       | [`nvidia/Cosmos3-Edge` @ `344d602b128d1bbdacb43b08d0a3626f46343e29`](https://huggingface.co/nvidia/Cosmos3-Edge/tree/344d602b128d1bbdacb43b08d0a3626f46343e29)                                                                                                                            |
| Data        | [`raiyaanabdullah/isafety-bench` @ `8336f1c57076d598677effa1da9870b300790804`](https://huggingface.co/datasets/raiyaanabdullah/isafety-bench/tree/8336f1c57076d598677effa1da9870b300790804), CC BY-NC-SA 4.0, user-downloaded at runtime, 1.3 GB, not modified, not shared                |
| Use         | Demonstration of inference and the four post-training runs                                                                                                                                                                                                                                |
| Recorded on | 1× RTX PRO 6000 Blackwell, the table in Results                                                                                                                                                                                                                                           |
