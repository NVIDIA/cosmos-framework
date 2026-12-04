# Compare a vineyard checkpoint with the base model

Use the front-camera clip `vineyard_test_021` to generate one video with base Cosmos3-Nano and one with the released Bonsai checkpoint or your own training export. Both generations use the same segmentation and depth clips, caption, seed 2026, 35 steps and camera resolution. The reference is the original RGB video from a held-out recording day.

## Prepare the host

Use the [Framework setup guide](../../cosmos3-setup/SKILL.md) and a writable work directory. The partner measured inference on one 96 GB RTX PRO 6000 (roughly 2.5–3 minutes per generation after setup) and lists an 80 GB GPU as a prerequisite. Cold downloads and scoring take additional time. The Bonsai release is a roughly 30.5 GB, seven-shard **full model export**. Allow space for both models, the Wan2.2 VAE, the scorer's pretrained AlexNet weights, the cache and generated media.

The data and released export are attributed to Bonsai Robotics under CC BY-NC 4.0. Use them within the terms on their model and dataset cards. The base model's terms and notices also apply to its weights. Partner recipe authors are Sandeep Sam Zachariah (Bonsai Robotics) and Paula Ramos (NVIDIA). [Dataset](https://huggingface.co/datasets/BonsaiRobotics/bonsai-vineyard-sample/tree/7bc0acbd8e4ccb8f6df8cd809a6bd839e09879bb), [released model](https://huggingface.co/BonsaiRobotics/bonsai-vineyard-sample-lora/tree/7a5c912055b86f93bf6972443b9a007a2d5c3b25), [source recipe](https://github.com/NVIDIA/cosmos-framework/pull/424).

## Generate and score a pair

From the Framework checkout root, run the block in one Bash shell with the Framework virtual environment already installed. It uses the checkout's Python and Hugging Face CLI. It downloads only one clip's three videos and the metadata index. The Framework fetches the Wan2.2 VAE on first use. The default enables Framework guardrails; access to the guardrail weights is required. The partner's published numbers used guardrails off. If reproducing that setting, explicitly set `BONSAI_GUARDRAILS=off` before running the block and record the setting with the results.

```bash
set -euo pipefail
repo=$PWD
skill="$repo/.agents/skills/cosmos3-post-train-bonsai-vineyard-lora"
work="$repo/outputs/bonsai-vineyard"
python="$repo/.venv/bin/python"
hf="$repo/.venv/bin/hf"
"$python" -c 'import cv2, lpips, skimage, torch; from cosmos_framework.scripts.inference import InferenceArgs; assert torch.cuda.is_available(), "CUDA GPU required"'
mkdir -p "$work"

"$hf" download BonsaiRobotics/bonsai-vineyard-sample --repo-type dataset \
    --revision 7bc0acbd8e4ccb8f6df8cd809a6bd839e09879bb \
    --include metadata.csv 'clips/vineyard_test_021/rgb.mp4' \
    'clips/vineyard_test_021/seg.mp4' 'clips/vineyard_test_021/depth.mp4' \
    --local-dir "$work/data"
base=$("$hf" download nvidia/Cosmos3-Nano --revision e59a53c25979a090fa8706c9acc0c254a6e89b92)
tuned=$("$hf" download BonsaiRobotics/bonsai-vineyard-sample-lora --revision 7a5c912055b86f93bf6972443b9a007a2d5c3b25)
PYTHON="$python" bash "$skill/scripts/compare_checkpoints.sh" \
    "$work/data" "$base" "$tuned" "$work/held-out"
```

For a checkpoint you trained, set `tuned` to the directory created by Framework's safetensors export in place of downloading the Bonsai model. Pass a fresh output directory to retain earlier results. The Framework training environment includes the scoring dependencies. If an inference-only environment lacks them, install into the same interpreter with `uv pip install --python .venv/bin/python lpips==0.1.4 'scikit-image==0.26.0; python_version >= "3.11"' 'scikit-image==0.25.2; python_version < "3.11"'` and repeat the import check. LPIPS uses the pretrained AlexNet weights from the Torch cache or its first-use download.

## Verify the result

The [comparison script](../scripts/compare_checkpoints.sh) runs the native inference command twice with the same [input specification](../scripts/make_specs.py). The [scorer](../scripts/score.py) decodes both `vision.mp4` outputs completely and requires 61 frames each at 1280×720 and 15 fps. It compares frames 0, 2, …, 60 with the matching RGB frames. PSNR and SSIM use 640×360 grayscale. LPIPS uses AlexNet and 448×256 RGB in the range −1 to 1.

Inspect the two rows in `metrics.csv` or `metrics.json` under the output directory, and view `base/vineyard_test_021__segdepth/vision.mp4` alongside `lora/vineyard_test_021__segdepth/vision.mp4`. All three scores must be finite. The partner reported 12.21 dB PSNR and 0.443 LPIPS for base and 16.43 dB and 0.292 for its released export on this clip. These are reference observations for one seed. See the [partner's held-out and stretch results](https://github.com/sandeepzachariah/cosmos-framework/blob/81ca1de28966a4dff1d43af0bf787470481b6740/docs/transfer_multicontrol_lora_nano.md#results) for the wider comparisons.
