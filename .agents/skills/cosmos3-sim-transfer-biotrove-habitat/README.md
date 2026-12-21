<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: OpenMDW-1.1 -->

# BioTrove — Augment specimen photographs into field-habitat video with Cosmos3-Nano-Sim-Transfe

> **Authors:** [Paula Ramos](https://www.linkedin.com/in/paula-ramos-phd/)
> **Organization:** [NVIDIA](https://nvidia.com/)

Insect and plant-pest models need examples of each specimen in the field: on crop leaves, bark, soil, and water, under daylight and dusk. Reference photographs often show the specimen on a tray, in a bottle, on fabric, or against a lab backdrop. Field photographs of the same species can be scarce or hard to collect.

This recipe closes that gap by generating the habitat. It keeps the specimen's outline and pose from a real reference photograph and lets Cosmos3-Nano-Sim-Transfer render a new scene around it. The output is habitat-context video you can add to a training set before post-training a detector, classifier, or vision-language model.

**32978509, Sundowner.** Filename `biotrove_85278`. Source photograph, mask, and Cosmos 3 result.

| Source photograph                                                                                                       | Mask        | Cosmos 3 result |
| ----------------------------------------------------------------------------------------------------------------------- | ----------- | --------------- |
| ![Sundowner source, BioTrove photo 32978509](https://inaturalist-open-data.s3.amazonaws.com/photos/32978509/medium.jpg) | not bundled | not bundled     |

> **Skill note (not in the source):** the source showed the mask and the Cosmos 3 result of this specimen here. Its photograph is CC BY-NC on iNaturalist, and the public skill bundles the stills derived from the three CC0 photographs only. [Results](#results) shows those three specimens with their masks and results.

The recipe covers the inference step of that augmentation. It ends with generated clips on disk. Selecting clips, labelling them, and post-training a downstream model are separate steps.

**Description.** Seven BioTrove specimen photographs go in, and seven 121-frame habitat clips come out.

1. `reference_images.json` maps each filename id to its BioTrove `photo_id` and original `photo_url`. The download script saves those photographs.
2. A guided SAM 2.1 mask isolates the specimen.
3. The mask is repeated into a 121-frame segmentation control video.
4. Cosmos3-Nano-Sim-Transfer generates the habitat clip from that control and a habitat prompt.

Start with one photograph, check the mask and the clip, then run all seven.

**Value.** Each run gives a repeatable photo-to-habitat step for specimen data. The mask fixes the silhouette, and the prompt describes the surrounding scene, so specimen texture stays on the specimen. The model sees only the mask and the prompt. Colour and wing pattern therefore change, so use the clips to vary background context. Species identity still comes from the source label. The user downloads the photographs. NVIDIA does not host them.

| Model                                                                                         | Workload                                                                  | Use case                             |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------ |
| [`nvidia/Cosmos3-Nano-Sim-Transfer`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer) | Video-to-video inference, one segmentation control, 4 steps, guidance 1.0 | Specimen photo in, habitat video out |

> **Dataset notice:** Each user is responsible for checking the content of datasets and the applicable licenses and determining if suitable for the intended use.

## What this repository already provides

Use the Sim-Transfer runtime below. Do not add a second copy.

| Piece            | Where                                                                                                                                                                               |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Framework        | This repository, [`NVIDIA/cosmos-framework`](https://github.com/NVIDIA/cosmos-framework): the checkout that contains this folder, set up by the commands in [Framework](#framework) |
| Inference module | `python -m cosmos_framework.scripts.inference` in that checkout                                                                                                                     |
| Checkpoint       | [`nvidia/Cosmos3-Nano-Sim-Transfer`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer)                                                                                       |
| Control contract | `model_mode: video2video` and one segmentation `control_path`                                                                                                                       |

This recipe calls that module with Cosmos3-Nano-Sim-Transfer and one segmentation control. Training, LoRA, and checkpoint export are not in that runtime.

> **Skill note (not in the source):** the source named a pre-release framework repository at one commit and a pre-release copy of the checkpoint. The public recipe runs in the checkout that contains this folder, with the public checkpoint; record the checkout's revision (`git rev-parse HEAD`) with every result. The last sentence above describes the runtime the authors used. This repository also contains Sim-Transfer post-training ([`../cosmos3-post-train-simulation-transfer/SKILL.md`](../cosmos3-post-train-simulation-transfer/SKILL.md)), which this recipe does not use.

## What this folder recipe adds

| Add                                     | Why                                                                                                                        |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `reference_images.json`                 | filename id mapped to the BioTrove `photo_id` and `photo_url`                                                              |
| `scripts/download_reference_images.py`  | downloads each mapped BioTrove `photo_url`                                                                                 |
| `inference_prompts.jsonl`               | one habitat prompt per pinned photograph                                                                                   |
| `scripts/generate_guided_sam2_masks.py` | builds one specimen mask from a box and points                                                                             |
| `mask_guidance.json`                    | the normalized box and points for the seven pinned photographs                                                             |
| `scripts/prepare_static_controls.py`    | letterboxes the still to 544×736 and writes the 121-frame control video plus the JSON spec                                 |
| `assets/`                               | mask and Cosmos 3 stills for the three specimens whose photographs are CC0. Source photographs stay at their BioTrove URLs |

> **Skill note (not in the source):** the source bundled stills for all seven specimens. The public skill bundles the six stills derived from the three CC0 photographs (filename ids 62819, 84010, 81606) and none derived from the other four. Added with the public skill: `scripts/run_bundled_example.sh` and `scripts/check_clip.py` (one command per step and an output check for a bundled specimen, described in [SKILL.md](SKILL.md)), `assets/84010_control_fixture.json` (a text copy of one mask still, for checkouts that hold Git LFS pointer files), `eval/eval.config` (the evaluation cases), the `license` field of `reference_images.json` and the `--local-ids` option of `scripts/download_reference_images.py`.

`metadata/`, `data/`, `seg/`, `prepared/`, `outputs/`, `report/`, and `.venv-prep/` are created by the run. Do not add them to the repository.

## Prerequisites

### GPU

This recipe runs on a local GPU. One habitat clip at this output size, after the checkpoint was cached, took 32.9 s wall clock on one NVIDIA H100 80GB HBM3, with peak GPU memory 42,031 MiB. A cold start was 2 min 52 s. The saved `vision.mp4` is 544 wide by 736 high, 121 frames, 30 fps. Measure these seven photographs before quoting that time for them.

> **Skill note (not in the source):** the authors measured these figures with the pre-release framework and checkpoint that the source named. With this repository at revision `6e79f71` and the public checkpoint at revision `3af18a4`, one clip of specimen 84010 from its bundled mask still was measured on 2026-12-09 on one NVIDIA H100 NVL: 73 s for the inference command including the model load with a cached checkpoint, peak GPU memory 40,195 MiB, and a `vision.mp4` of 544 by 736, 121 frames, 30 fps. The other six photographs and the SAM 2.1 masks are not measured with this repository.

To run the same steps on a rented machine, use [NVIDIA Brev](https://docs.nvidia.com/brev/latest/). Files in `/home/ubuntu/workspace` stay on disk when the instance is stopped.

> **Skill note (not in the source):** the three `brev` commands below rent a machine. Skip them on a machine that already has the GPU. The block is shown as text because its second line has a placeholder to fill in by hand.

```text
brev search gpu --min-vram 80 --sort price
brev create biotrove-habitat --gpu <type from that search>
brev shell biotrove-habitat
```

Stop the instance when the run finishes.

### Software

| Need                                                                                                                          | Check                                                                                   |
| ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| NVIDIA driver r580 or newer for the `cu130-train` wheels. On r575 use `--group cu128-train`                                   | `nvidia-smi`                                                                            |
| Git, Git LFS                                                                                                                  | `git lfs version`                                                                       |
| uv 0.11.29                                                                                                                    | `uv --version`. Install with `curl -LsSf https://astral.sh/uv/0.11.29/install.sh \| sh` |
| A Hugging Face token. `nvidia/Cosmos3-Nano-Sim-Transfer` is public, and a token avoids the rate limits of anonymous downloads | `hf auth whoami`                                                                        |

> **Skill note (not in the source):** this table changed in four places. The dependency groups are the ones [`docs/setup.md`](../../../docs/setup.md) installs in this repository (the source named `cu130` and `cu128` of the pre-release framework). uv is pinned: this repository's `pyproject.toml` requires uv 0.11.29, a newer uv stops inside the checkout with `Required uv version` (measured with uv 0.13.0 on 2026-12-08); an older uv does not stop: it warns `Failed to parse pyproject.toml during settings discovery`, ignores the pin, and `uv sync` then ends with `No solution found when resolving dependencies` (measured with uv 0.8.22 on 2026-12-09). The GitHub CLI and the row on GitHub access to two pre-release repositories are gone, because this repository is public. The Hugging Face row named the pre-release copy of the model, which needed an access request; the public model needs none.

On Ubuntu:

```bash
sudo apt-get update && sudo apt-get install -y git git-lfs time
```

> **Skill note (not in the source):** the source block also installed the GitHub CLI, ran `gh auth login` and `gh auth setup-git` (interactive, and only needed for the pre-release repositories) and ended with an `export HF_TOKEN=` line that held a placeholder. Run as written, that line is a shell error and would replace a token that is already set.

Set `HF_TOKEN` in the shell only. Do not write it into a file in this folder.

### Paths

```bash
export WORK=/home/ubuntu/workspace
export COSMOS_FRAMEWORK_DIR="$WORK/cosmos-framework"
export SIM_TRANSFER_CHECKPOINT="$COSMOS_FRAMEWORK_DIR/checkpoints/Cosmos3-Nano-Sim-Transfer"
export APP="$COSMOS_FRAMEWORK_DIR/.agents/skills/cosmos3-sim-transfer-biotrove-habitat"
export PATH="$HOME/.local/bin:$PATH"
```

> **Skill note (not in the source):** the source pointed `COSMOS_FRAMEWORK_DIR` into a clone of a pre-release repository and `APP` at a placeholder path. Here `COSMOS_FRAMEWORK_DIR` is the root of this repository's checkout (in an existing checkout, set it to that root) and `APP` is this folder inside it. Every block below reads these variables, and some blocks continue in the directory or the environment of the block before them: run this block and the blocks of one section in one shell call. A new shell keeps neither the variables nor the directory.

`APP` is this folder. The inference process launches `uv` itself, so `~/.local/bin` must be on `PATH` in the shell that runs generation.

### Framework

Clone the Cosmos Framework and install its environment.

```bash
mkdir -p "$WORK"
[ -d "$COSMOS_FRAMEWORK_DIR/.git" ] || git clone https://github.com/NVIDIA/cosmos-framework.git "$COSMOS_FRAMEWORK_DIR"
cd "$COSMOS_FRAMEWORK_DIR"
uv sync --locked --python 3.13 --all-extras --group cu130-train
```

> **Skill note (not in the source):** the source cloned two pre-release repositories, pulled their Git LFS files and checked out one framework commit, then ran `uv sync --python 3.13 --group cu130`. This block clones this repository when `COSMOS_FRAMEWORK_DIR` is not a checkout yet and installs the environment of [`docs/setup.md`](../../../docs/setup.md) with the same Python version; `--locked` is added so that the install uses the committed lock file. The extras are needed for inference too: without them, importing the inference entry point of this repository stops with `No module named 'wandb'` (measured on CPU on 2026-12-08). The install ran on 2026-12-09 in a Linux container with uv 0.11.29 and gave Python 3.13 with torch 2.10.0+cu130.

### Checkpoint

```bash
"$COSMOS_FRAMEWORK_DIR/.venv/bin/hf" download nvidia/Cosmos3-Nano-Sim-Transfer \
  --local-dir "$SIM_TRANSFER_CHECKPOINT"
```

> **Skill note (not in the source):** the repository id is the public one. `--checkpoint-path` also accepts that id in place of a directory: the framework then resolves `nvidia/Cosmos3-Nano-Sim-Transfer` through the Hugging Face cache, which is what `scripts/run_bundled_example.sh` does by default.

### Preparation environment

```bash
cd "$APP"
uv venv --python 3.12 .venv-prep
uv pip install --python .venv-prep/bin/python \
  torch torchvision transformers accelerate pillow numpy opencv-python-headless huggingface_hub
```

## Dataset

These are the seven specimens mapped to [BGLab/BioTrove](https://huggingface.co/datasets/BGLab/BioTrove). The filename id is the sample id in this folder. `photo_id` is the BioTrove photograph. The download script saves each original `photo_url`.

The user downloads the photographs. NVIDIA does not host them. Each user is responsible for checking the content of datasets and the applicable licenses and determining if suitable for the intended use.

| Filename id | BioTrove `photo_id` | Scientific name         | Common name               | Reference image                                                                      | Licence of the photograph                                 |
| ----------- | ------------------: | ----------------------- | ------------------------- | ------------------------------------------------------------------------------------ | --------------------------------------------------------- |
| 83735       |           304441862 | *Pyrausta acrionalis*   | Mint-loving Pyrausta Moth | [image](https://inaturalist-open-data.s3.amazonaws.com/photos/304441862/medium.jpg)  | CC BY-NC                                                  |
| 85278       |            32978509 | *Sphingomorpha chlorea* | Sundowner moth            | [image](https://inaturalist-open-data.s3.amazonaws.com/photos/32978509/medium.jpg)   | CC BY-NC                                                  |
| 80922       |           139958422 | *Paectes oculatrix*     | Eyed Paectes Moth         | [image](https://inaturalist-open-data.s3.amazonaws.com/photos/139958422/medium.jpg)  | CC BY-NC                                                  |
| 62819       |             4431481 | *Achaea janata*         | Castor Semi-looper        | [image](https://inaturalist-open-data.s3.amazonaws.com/photos/4431481/medium.jpeg)   | CC0                                                       |
| 84010       |           268357042 | *Renia flavipunctalis*  | Yellow-spotted Renia      | [image](https://inaturalist-open-data.s3.amazonaws.com/photos/268357042/medium.jpeg) | CC0                                                       |
| 62652       |            20033086 | *Abraxas grossulariata* | Magpie Moth               | [image](https://inaturalist-open-data.s3.amazonaws.com/photos/20033086/medium.jpeg)  | none shown on the photograph; its observation is CC BY-NC |
| 81606       |           149082740 | *Parapoynx maculalis*   | Polymorphic Pondweed Moth | [image](https://inaturalist-open-data.s3.amazonaws.com/photos/149082740/medium.jpg)  | CC0                                                       |

> **Skill note (not in the source):** the licence column is what iNaturalist showed for each photograph on 2026-12-08. `reference_images.json` carries the same values in its `license` field. The command below downloads all seven photographs to your machine. To download one, add `--local-ids` with its filename id, for example `--local-ids 84010`.

```bash
cd "$APP"
.venv-prep/bin/python scripts/download_reference_images.py \
  --manifest reference_images.json \
  --output data
ls data
```

`ls data` lists seven photographs named with the filename id, such as `biotrove_85278.jpg`. The BioTrove `photo_id` for each file is in `reference_images.json`.

## Commands

**1. Mask the specimen.** `mask_guidance.json` contains a normalized box and points for each pinned photograph. Open each downloaded image and its mask before inference.

```bash
cd "$APP"
.venv-prep/bin/python scripts/generate_guided_sam2_masks.py \
  --images data \
  --guidance mask_guidance.json \
  --output seg
```

The script prints one line per photo with a score and the mask area. Open `seg/biotrove_85278.png` before inference. The specimen is green. The surrounding surface is black.

**2. Build the control video and the spec.**

```bash
.venv-prep/bin/python scripts/prepare_static_controls.py \
  --images data \
  --seg-maps seg \
  --captions inference_prompts.jsonl \
  --output prepared \
  --sample-ids biotrove_85278
```

The habitat run uses `prepared/specs/biotrove_85278_seg.json` only.

**3. Check the control.** `prepared/controls/seg/biotrove_85278.mp4` is 544 wide by 736 high, 121 frames, 30 fps. The spec sets `model_mode` to `video2video`, `num_steps` to 4, and `guidance` to 1.0. The model log prints the size as `736x544`. That is height first. The saved video is 544×736.

**4. Generate.**

```bash
cd "$COSMOS_FRAMEWORK_DIR"
source .venv/bin/activate
export PATH="$HOME/.local/bin:$PATH"
# Keep CUDA compatibility libraries on the inherited library path.
export COSMOS_TRAINING=0

# Skill note (not in the source): the source also passed --condition-stream-encode. The inference entry point of
# this repository refuses that flag, so it is gone and the control video is encoded in one pass (the default).
python -m cosmos_framework.scripts.inference \
  -i "$APP/prepared/specs/biotrove_85278_seg.json" \
  -o "$APP/outputs/85278_habitat_seg_seed42" \
  --checkpoint-path "$SIM_TRANSFER_CHECKPOINT" \
  --seed 42 \
  --no-use-torch-compile \
  --kv-cache-inference-size 30 \
  --attention-sink-size 3 \
  --dp-shard-size 1 --cp-size 1 --cfgp-size 1 \
  --no-guardrails \
  --debug
```

The clip is `$APP/outputs/85278_habitat_seg_seed42/biotrove_85278_seg/vision.mp4`.

**All seven.** Prepare without `--sample-ids`, then run each segmentation spec.

```bash
cd "$APP"
.venv-prep/bin/python scripts/prepare_static_controls.py \
  --images data --seg-maps seg --captions inference_prompts.jsonl --output prepared

cd "$COSMOS_FRAMEWORK_DIR"
# Skill note (not in the source): --condition-stream-encode is gone here too, as in step 4. This loop uses the
# shell of step 4: in a new shell, run the five lines that open the block of step 4 first.
for id in 83735 85278 80922 62819 84010 62652 81606; do
  python -m cosmos_framework.scripts.inference \
    -i "$APP/prepared/specs/biotrove_${id}_seg.json" \
    -o "$APP/outputs/${id}_habitat_seg_seed42" \
    --checkpoint-path "$SIM_TRANSFER_CHECKPOINT" \
    --seed 42 \
    --no-use-torch-compile \
    --kv-cache-inference-size 30 \
    --attention-sink-size 3 \
    --dp-shard-size 1 --cp-size 1 --cfgp-size 1 \
    --no-guardrails \
    --debug
done
```

### When it fails

| Message                                          | Cause                                                    | Fix                                                                |
| ------------------------------------------------ | -------------------------------------------------------- | ------------------------------------------------------------------ |
| `Duplicate local_id`                             | `reference_images.json` lists the same filename id twice | keep one row per filename id                                       |
| `empty photo_url`                                | a mapped row has no BioTrove photograph URL              | restore the `photo_url` for that `photo_id`                        |
| `Expected one image for biotrove_<id>, found []` | the guidance key has no downloaded photograph            | run the download script, and use the `biotrove_<filename_id>` stem |
| `uv: command not found`                          | `~/.local/bin` is not on `PATH`                          | `export PATH="$HOME/.local/bin:$PATH"`                             |
| 401 or 403 from Hugging Face                     | `HF_TOKEN` is set but not valid. The model is public     | set a valid `HF_TOKEN`, or unset it                                |
| `vision_path` or multi-control rejected          | the spec is not one of this folder's `*_seg.json` files  | use `prepared/specs/biotrove_<filename_id>_seg.json`               |

> **Skill note (not in the source):** the Hugging Face row named a pre-release organisation; the public model needs no access request. Five messages that this repository adds:

| Message                                                                                                          | Cause                                                                                                            | Fix                                                                                        |
| ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `Required uv version` does not match the running version                                                         | a uv other than 0.11.29 runs inside this checkout                                                                | install uv 0.11.29 as in [Software](#software)                                             |
| `Failed to parse pyproject.toml during settings discovery`, then `No solution found when resolving dependencies` | a uv older than 0.11.29 runs inside this checkout                                                                | install uv 0.11.29 as in [Software](#software)                                             |
| `condition_stream_encode requires internal Transfer support`                                                     | the command passes `--condition-stream-encode`, as the source did                                                | remove the flag                                                                            |
| `No module named 'wandb'`                                                                                        | the environment was installed without the extras, as with the source's `--group cu130`                           | run the `uv sync` command of [Framework](#framework)                                       |
| `IndexError: 7` in `cosmos_framework/runtime/io/tokenizer/lidar_paths.py` when the inference entry point starts  | the checkout is fewer than three directories below `/`, for example `/app/repo` (measured at revision `6e79f71`) | move or clone the checkout to a deeper path, for example `/usr/local/src/cosmos-framework` |

## Results

Each finished job writes `outputs/<filename_id>_habitat_seg_seed42/biotrove_<filename_id>_seg/vision.mp4`. Seed 42, one segmentation control, 121 frames. The source photographs stay at the mapped BioTrove `photo_url`. The mask and Cosmos 3 stills below are in `assets/`.

| Specimen                         | Source photograph                                                                                               | Mask                                                        | Cosmos 3 result                                                       |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------- |
| Mint-loving Pyrausta, 83735      | ![Mint-loving Pyrausta source](https://inaturalist-open-data.s3.amazonaws.com/photos/304441862/medium.jpg)      | not bundled                                                 | not bundled                                                           |
| Sundowner, 85278                 | ![Sundowner source](https://inaturalist-open-data.s3.amazonaws.com/photos/32978509/medium.jpg)                  | not bundled                                                 | not bundled                                                           |
| Eyed Paectes, 80922              | ![Eyed Paectes source](https://inaturalist-open-data.s3.amazonaws.com/photos/139958422/medium.jpg)              | not bundled                                                 | not bundled                                                           |
| Castor Semi-looper, 62819        | ![Castor Semi-looper source](https://inaturalist-open-data.s3.amazonaws.com/photos/4431481/medium.jpeg)         | ![Castor Semi-looper mask](assets/62819_control.jpg)        | ![Castor Semi-looper Cosmos 3 result](assets/62819_vision.jpg)        |
| Yellow-spotted Renia, 84010      | ![Yellow-spotted Renia source](https://inaturalist-open-data.s3.amazonaws.com/photos/268357042/medium.jpeg)     | ![Yellow-spotted Renia mask](assets/84010_control.jpg)      | ![Yellow-spotted Renia Cosmos 3 result](assets/84010_vision.jpg)      |
| Magpie moth, 62652               | ![Magpie moth source](https://inaturalist-open-data.s3.amazonaws.com/photos/20033086/medium.jpeg)               | not bundled                                                 | not bundled                                                           |
| Polymorphic Pondweed moth, 81606 | ![Polymorphic Pondweed moth source](https://inaturalist-open-data.s3.amazonaws.com/photos/149082740/medium.jpg) | ![Polymorphic Pondweed moth mask](assets/81606_control.jpg) | ![Polymorphic Pondweed moth Cosmos 3 result](assets/81606_vision.jpg) |

> **Skill note (not in the source):** the source showed a mask and a result for all seven specimens. The four rows that read "not bundled" are the specimens whose photographs are not CC0 ([Dataset](#dataset) has the licence of each): the stills derived from them are not part of the public skill. The masks and results shown are the authors', made with the runtime the source named.

## How you know it worked

- `reference_images.json` maps all seven filename ids to their BioTrove `photo_id` and `photo_url`.
- `data/` has the seven photographs and is not committed.
- Each `seg/biotrove_<filename_id>.png` covers the specimen and leaves out the surrounding surface.
- `prepared/specs/biotrove_<filename_id>_seg.json` sets `model_mode` to `video2video`, `num_frames` to 121, `num_steps` to 4, and `guidance` to 1.0.
- Each job writes `vision.mp4` and `sample_outputs.json`.
- The capture surface from the reference photo is absent in the clip.
- Wing colour and pattern are allowed to change.

## Prompt guide

Cosmos3-Nano-Sim-Transfer generates each clip from one caption and one segmentation control. The caption for this recipe is the `prompt` string in [`inference_prompts.jsonl`](inference_prompts.jsonl). `prepare_static_controls.py` copies that string into the spec and sets `prompt_upsampling` to false.

The [Sim-Transfer recipe](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-simulation-transfer/references/transfer-guide.md#prompt-upsampling) upsamples a caption before inference, then keeps `prompt_upsampling: false` so the runtime does not upsample it again. Its segmentation example passes a long JSON caption through `prompt_path`. An inline `prompt` is also valid. The documented short form is one sentence that names the subject and the scene. These seven lines use that inline form. They were not run through the documented upsampling step, so the sentence in the file is the full caption the checkpoint receives.

> **Skill note (not in the source):** the link pointed to the pre-release cookbook. It now points to the section of the same name in the public guide, which is shorter: it says that a saved caption is ready to use and that `prompt_upsampling` stays false for a prepared caption. The public guide does not describe `prompt_path`, the upsampling step or the short form that this paragraph attributes to the recipe.

`emphasize_control_in_prompt` is false, so the runtime does not add a sentence about the mask. The caption itself has to say what stays on the specimen and what the habitat is. No negative prompt is set.

`sample_id` must be `biotrove_<filename_id>`, the same stem as the downloaded file. A mismatched id is ignored, and the spec falls back to the generic prompt in `prepare_static_controls.py`.

Each line does four things:

1. Name the specimen with the common name and the scientific name, and state the pose the mask should hold.
2. Name the habitat after "Place the".
3. Keep scales, fur, and wing pattern on the specimen, and name the background materials.
4. Name the capture surface that should disappear, then lock the camera: static, no camera movement, no object movement.

| `sample_id`      | Habitat                                 | Capture surface the caption removes  |
| ---------------- | --------------------------------------- | ------------------------------------ |
| `biotrove_83735` | flowering mint, herb field, daylight    | moth texture on the plants           |
| `biotrove_85278` | grass stem, field edge, dusk            | bottle, cork, glass, tray            |
| `biotrove_80922` | tree bark, orchard, daylight            | moth texture on the bark             |
| `biotrove_62819` | castor leaf, cultivated field, daylight | none named beyond the plant and soil |
| `biotrove_84010` | straw and soil, field edge, daylight    | paper label, black backdrop          |
| `biotrove_62652` | currant leaf, garden crop, daylight     | plastic dish, countertop             |
| `biotrove_81606` | pondweed, farm pond, daylight           | fabric                               |

Colour words in the caption, such as "orange-red" or "black spots", are the only colour signal. The checkpoint does not see the photograph.

To add a specimen, copy one line. Change `sample_id`, the names, the pose, the habitat, and the surface that should disappear. Leave the closing camera sentence. Leave `prompt_upsampling` false. When you compare two captions, keep the mask, seed, and sampling settings fixed.

## Known limitations

- **The model never sees the source photo.** It sees the mask and the prompt. Silhouette and pose hold. Species colour and wing pattern do not.
- **Scene geometry around the specimen is invented.**
- **Open the mask before inference.** The boxes in `mask_guidance.json` are a starting point for these seven photographs.
- **One control per run.** This checkpoint rejects `vision_path` and rejects a second control in the same spec.
- **Inference only.** Full SFT and LoRA are not in the Sim-Transfer runtime. Skill note (not in the source): this is the runtime the authors used; see the note under [What this repository already provides](#what-this-repository-already-provides).
- **Single seed,** 42. The 33-second H100 figure is one cached clip at this output size. Measure these seven photographs before quoting that time for them.
