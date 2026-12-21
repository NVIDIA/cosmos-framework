---
name: cosmos3-sim-transfer-biotrove-habitat
description: >
  Augment scarce specimen photographs into field-habitat video with Cosmos3-Nano-Sim-Transfer. Use when the user asks about BioTrove, iNaturalist specimen photos, habitat augmentation, segmentation-guided sim transfer, or inference-only post-training data.
metadata:
  industry: AG
  gpu-budget: S
---

# BioTrove habitat augmentation

This skill is the recipe. Read and follow [README.md](README.md) in this directory before changing commands, data, or checkpoints. The assets, scripts, launchers, and configs named by that write-up are in this same folder.

Keep the framework, model, and dataset revisions pinned in the recipe. Do not bundle or rehost a third-party dataset. Report the measured result with the hardware, seeds, and control named in the recipe.

> **Skill note (not in the source):** the source pinned a framework commit. The public recipe runs on the framework checkout that contains this skill; record its revision (`git rev-parse HEAD`) with every result. The checkpoint is named by repository id, `nvidia/Cosmos3-Nano-Sim-Transfer`, and is not pinned by revision, as in the source. The dataset pin is the `photo_id` and `photo_url` of each photograph in `reference_images.json`.

## Run one bundled example

> **Skill note (not in the source):** this section, `scripts/run_bundled_example.sh` and `scripts/check_clip.py` were added with the public skill; the source had the two paragraphs above and the README. The README's command blocks share one shell (the variables of its "Paths" block). Where every command starts a new shell, use the two commands below: each is one shell call and sets its own paths.

The two commands take one specimen from its photograph to a habitat clip. They skip SAM 2.1: the mask is the bundled still. They work for the three specimens whose photographs are CC0, the only ones whose mask stills are bundled: `62819` (Castor Semi-looper), `84010` (Yellow-spotted Renia) and `81606` (Polymorphic Pondweed Moth). The example is `84010`: `assets/84010_control.jpg` in, a 121-frame clip of the moth on straw and soil out. The bundled still is a 354 by 480 preview of the control frame, so this control is coarser than one built from a SAM 2.1 mask of the photograph, which the README's steps produce.

- Run the blocks with this folder as the working directory, or call the script by its full path from anywhere: it finds this folder from its own location. For step 2 it uses the framework checkout that contains this folder; when this folder is a copy outside a checkout, it uses the current directory if that is a checkout. The checkout must be at least three directories below `/` (`/usr/local/src/cosmos-framework` works, `/app/repo` and `/workspace/cosmos-framework` do not): at framework revision `6e79f71` the inference entry point fails to import from a shallower path with `IndexError: 7`, and step 2 stops with that reason before it installs anything.
- `WORK` is the work directory, and the script creates it. Set it in the same shell call as the command, on a line of its own before the command as in the blocks below; the script also reads `WORK` from the environment when its third argument is empty. It is not the `WORK` of the README's "Paths" block, which is the workspace that holds the clone: in a shell that ran that block, set `WORK` again, or the outputs go into that workspace. When a task names an output folder, use that folder as `WORK`: every output path below is inside it. In the skill evaluator, set `WORK=/app/artifacts/outputs`.
- Prerequisites: `uv` on `PATH` (any version: step 1 reads no uv configuration, and step 2 fetches uv 0.11.29 for the framework environment itself), and network access to PyPI, to the iNaturalist open-data bucket and to Hugging Face. The framework install of step 2 also needs `releases.astral.sh` (uv downloads CPython 3.13 there when the machine has none) and, when the uv cache is cold, `download.pytorch.org` for the torch wheels and GitHub (`github.com` and `nvidia-cosmos.github.io`: prebuilt wheels and the two git dependencies of `uv.lock`). No ffmpeg is needed. The bundled stills are Git LFS files. `84010` needs none of them: where `assets/84010_control.jpg` is a pointer file, step 1 uses its text copy `assets/84010_control_fixture.json` (the same bytes, checked by sha256), so do not run `git lfs pull` for it. `62819` and `81606` need the real stills: in a checkout without Git LFS files step 1 stops for them and prints the `git lfs pull` command to run.

### 1. Prepare the control video and the spec (CPU, under a minute)

```bash
WORK="${WORK:-$PWD/outputs}"
bash scripts/run_bundled_example.sh prepare 84010 "$WORK"
```

The step downloads photograph 268357042 (CC0) into `$WORK/data`, copies the bundled mask still to `$WORK/seg`, builds the control with `scripts/prepare_static_controls.py` and checks it with `scripts/check_clip.py`. Continue when the last line starts with `PREPARE OK`. A correct run produces these facts, which the step also writes to `$WORK/prepared/check.json`:

- `$WORK/prepared/controls/seg/biotrove_84010.mp4` is 544 wide by 736 high, 121 frames, 30 fps.
- `$WORK/prepared/specs/biotrove_84010_seg.json` sets `model_mode` to `video2video`, `num_frames` to 121, `num_steps` to 4 and `guidance` to 1.0, and has one `seg` control whose `control_path` is that control video.

The step also writes edge and blur controls and specs. The habitat run uses the `seg` spec only.

**If the step stops with `URLError` or `HTTPError`**, the photograph was not downloaded. Check network access to `inaturalist-open-data.s3.amazonaws.com`, then run the same command again.

### 2. Generate the clip (one GPU with 80 GB)

```bash
WORK="${WORK:-$PWD/outputs}"
bash scripts/run_bundled_example.sh generate 84010 "$WORK"
```

The step runs step 1 first when its files are missing. It then installs the framework environment in the checkout that contains this folder, unless that environment already imports and `COSMOS_UV_GROUP` is not set (`uv sync --locked --python 3.13 --all-extras --group cu130-train` with uv 0.11.29, the install of [docs/setup.md](../../../docs/setup.md)), checks that CUDA initialises, and runs the inference command of the README's step 4 with seed 42 and the checkpoint `nvidia/Cosmos3-Nano-Sim-Transfer` from the Hugging Face cache (about 30 GB on the first run). Continue when the last line starts with `GENERATE OK`. A correct run produces these facts, which the step also writes to `$WORK/84010_habitat_seg_seed42/check.json`:

- `$WORK/84010_habitat_seg_seed42/biotrove_84010_seg/vision.mp4` is 544 wide by 736 high, 121 frames, 30 fps.
- `$WORK/84010_habitat_seg_seed42/biotrove_84010_seg/sample_outputs.json` has `status` `success`.

The command runs for one to several minutes: with this repository it took 87 s on one H100 NVL, including the environment install from a warm uv cache, with a cached checkpoint (status note below); a cold uv cache and a first checkpoint download come on top. The authors measured 32.9 s per clip with a cached checkpoint and 2 min 52 s for a cold start on one H100 80 GB with their runtime. Give the shell call a timeout of 30 minutes. Where the shell tool allows less, start the same command detached instead, as `mkdir -p "$WORK"; nohup bash scripts/run_bundled_example.sh generate 84010 "$WORK" > "$WORK/generate.log" 2>&1 & echo $! > "$WORK/generate.pid"`, then wait for it with `tail --pid="$(cat "$WORK/generate.pid")" -f /dev/null; tail -n 1 "$WORK/generate.log"` and the longest timeout the shell allows. The run succeeded when the line this prints starts with `GENERATE OK`. If the wait is cut off, repeat the wait, not the generate command. **If a foreground call is cut off before its last line**, check that no inference process is left (`pgrep -f '[.]venv/bin/python -m cosmos_framework.scripts.inference'` prints nothing), then run the same command again: it keeps the installed environment and the downloaded checkpoint. Never start a second run while one is still on the GPU.

Three variables change what the step uses. Set them in the same shell call:

- `COSMOS_FRAMEWORK_DIR`: the framework checkout root (the directory with `pyproject.toml`), when the script should not look for it.
- `SIM_TRANSFER_CHECKPOINT`: a local checkpoint directory, for example the one the README's "Checkpoint" step downloads.
- `COSMOS_UV_GROUP`: `cu128-train` on a driver that does not support CUDA 13. When it is set, the step syncs the environment to that group on every run, so it also switches an environment that is already installed.

> **Skill note (not in the source):** status on 2026-12-09. Both steps ran end to end at framework revision `6e79f71` with checkpoint revision `3af18a4` in a Linux container with one NVIDIA H100 NVL, uv 0.11.29, Python 3.13 and torch 2.10.0+cu130, and produced the facts above. Step 1 took 2 s with the photograph downloaded in the step. Step 2 took 87 s with a warm uv cache and a cached checkpoint: the inference command ran for 73 s including the model load, the saved clip is 15.0 MB, and peak GPU memory was 40,195 MiB (`nvidia-smi`, sampled every 5 s). A first checkpoint download and a cold uv cache are not included in these figures. The authors' figures above come from the runtime the source named.

### Check a video of this recipe

Both steps above already run `scripts/check_clip.py` on what they write, so there is nothing more to run for them. The script decodes one control video or clip with OpenCV and compares it with 544 by 736, 121 frames, 30 fps; it exits with status 1 and lists the differences when they do not match. To check another video of this recipe, pass its path: `uv run --no-config --no-project --python 3.12 --with numpy==2.2.6 --with opencv-python-headless==4.13.0.92 python scripts/check_clip.py <video>`. Neither ffmpeg nor ffprobe is needed.
