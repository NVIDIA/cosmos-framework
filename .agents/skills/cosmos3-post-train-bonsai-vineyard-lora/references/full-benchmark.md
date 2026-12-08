# Reproduce the held-out panel, stretch comparison and gallery

Use this workflow when you want the partner's full comparison across clips and modes. It generates **64 videos** and recreates the score tables and six gallery items. For a faster check, use the [one-clip comparison](held-out-evaluation.md). Source authors are Sandeep Sam Zachariah (Bonsai Robotics) and Paula Ramos (NVIDIA). [Partner recipe](https://github.com/NVIDIA/cosmos-framework/pull/424)

## Fixed comparison

Both checkpoints receive the same input specifications, captions and seed (2026). Segmentation, depth and joint segmentation-plus-depth each produce a 61-frame video. Seed-image inference uses the first RGB frame and produces a 149-frame video. Each is 1280×720 at 15 fps. The original dataset designates the panel before any outputs are examined.

| Set               | Clip IDs                                                                                                        | Modes                                                 | Base + tuned generations |
| ----------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- | -----------------------: |
| Held-out vineyard | `vineyard_test_000`, `002`, `005`, `009`, `021`, `027` (six rows with `eval_panel=True` in the pinned metadata) | Seed image, segmentation, depth, segmentation + depth |                       48 |
| Stretch           | `orchard_stretch_000`, `orchard_stretch_001`, `strawberry_stretch_000`, `strawberry_stretch_001`                | Seed image, segmentation + depth                      |                       16 |

The partner reported about three hours for Stage 5 on one 96 GB RTX PRO 6000. Allow extra time for downloads, score calculation and encoding. Use the Framework environment and access described in [the held-out guide](held-out-evaluation.md). Keep the dataset and checkpoints under their documented licenses. The default enables Framework guardrails for both arms. The source measurements used guardrails off. For an explicitly requested reproduction with those settings, set `BONSAI_GUARDRAILS=off` for the run and record it with the results.

## Run the original benchmark on your checkpoints

Start in the Framework checkout root containing this skill and run this block in one Bash shell. The default uses the published base and tuned models at the revisions below. To compare your own training result, set `TUNED_EXPORT` to the absolute path of its exported safetensors directory. Set `BASE_EXPORT` to reuse an existing base snapshot. The full dataset is approximately 1.9 GB. The one-clip data directory from the quick comparison contains only one of the ten clips needed here.

```bash
set -euo pipefail
repo=$PWD
bench="$repo/.agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts/benchmark"
python="${COSMOS_PYTHON:-$repo/.venv/bin/python}"
hf="$(dirname "$python")/hf"
work="$repo/outputs/bonsai-benchmark"
dataset="${DATASET_PATH:-$work/dataset}"
out="${BENCHMARK_OUTPUT:-$work/evaluation}"
mkdir -p "$work"

"$python" -c 'import cv2, imageio_ffmpeg, lpips, numpy, pandas, skimage, torch; assert torch.cuda.is_available(), "CUDA GPU required"'
if [[ -z "${DATASET_PATH:-}" ]]; then
    "$hf" download BonsaiRobotics/bonsai-vineyard-sample --repo-type dataset \
        --revision 7bc0acbd8e4ccb8f6df8cd809a6bd839e09879bb --local-dir "$dataset"
fi
if [[ -z "${BASE_EXPORT:-}" ]]; then
    BASE_EXPORT=$("$hf" download nvidia/Cosmos3-Nano --revision e59a53c25979a090fa8706c9acc0c254a6e89b92)
fi
if [[ -z "${TUNED_EXPORT:-}" ]]; then
    TUNED_EXPORT=$("$hf" download BonsaiRobotics/bonsai-vineyard-sample-lora --revision 7a5c912055b86f93bf6972443b9a007a2d5c3b25)
fi
PYTHON="$python" bash "$bench/run.sh" "$dataset" "$BASE_EXPORT" "$TUNED_EXPORT" "$out"
```

Choose a new output directory for each independent run. The [launcher](../scripts/benchmark/run.sh) first checks the 24 panel and eight stretch requests, then groups native inference by checkpoint and set. Before scoring, the [video checker](../scripts/benchmark/verify.py) verifies the frame count, dimensions and fps for every base and tuned file. The original generation for each sample is available at `<output>/<panel-or-stretch>/<base-or-lora>/<clip>__<mode>/vision.mp4`.

## Regenerate summaries and media from existing outputs

The benchmark includes byte-for-byte copies of the three helpers from the partner submission. Their embedded examples refer to the original PR layout. In this skill use [make_specs.py](../scripts/benchmark/make_specs.py), [score.py](../scripts/benchmark/score.py) and [make_media.py](../scripts/benchmark/make_media.py). The spec helper retains all three source presets (`--set smoke`, `panel`, `stretch`). The scorer retains `--models` and `--every`.

If you have the 64 original or regenerated outputs and their specs in that layout, you can run only the following stage. From the checkout root, set `DATASET_PATH` and `BENCHMARK_OUTPUT` to those existing directories. This stage runs on CPU. LPIPS requires its pretrained AlexNet weights in the local Torch cache or network access on first use.

```bash
set -euo pipefail
bench="$PWD/.agents/skills/cosmos3-post-train-bonsai-vineyard-lora/scripts/benchmark"
python="${COSMOS_PYTHON:-$PWD/.venv/bin/python}"
data="${DATASET_PATH:?Set DATASET_PATH to the pinned dataset directory}"
out="${BENCHMARK_OUTPUT:?Set BENCHMARK_OUTPUT to the existing benchmark directory}"
for cohort in panel stretch; do
    "$python" "$bench/verify.py" "$cohort" "$out/$cohort" --videos
    "$python" "$bench/score.py" "$data" "$out/$cohort"
done
"$python" "$bench/make_media.py" "$data" "$out/panel" "$out/stretch" "$out/gallery"
for cohort in panel stretch; do
    cp "$out/$cohort/metrics.json" "$out/gallery/metrics_$cohort.json"
done
```

Each cohort produces a per-clip `metrics.csv` (48 or 16 rows) and a `metrics.json` with per-crop, per-mode means and sample standard deviations for six metrics. The scorer also counts how many clips improved on the five metrics with a specified better direction. PSNR/SSIM use grayscale at 640×360 and LPIPS uses AlexNet with RGB at 448×256, all on every second frame. Saturation and brightness are absolute HSV mean gaps on every fifth frame. The motion ratio is mean absolute frame-to-frame pixel change divided by the reference's value. The source article also discusses optical-flow camera motion and contrast-corrected foliage motion. Its published scorer contains no implementation for those two additional observations. Compare generated aggregates with the partner's [panel summary](assets/transfer_multicontrol_lora_nano/metrics_panel.json) and [stretch summary](assets/transfer_multicontrol_lora_nano/metrics_stretch.json).

The gallery writes H.264 MP4s at 15 fps, midpoint JPG posters and 480-pixel-wide GIFs at 7.5 fps. Its six items use the partner's preselected examples:

| Gallery item                        | Inputs displayed                                                                            |
| ----------------------------------- | ------------------------------------------------------------------------------------------- |
| `hero`                              | `vineyard_test_002`: segmentation, ground truth, base, tuned                                |
| `before`, `after`, `before-after`   | `vineyard_test_021`: base, tuned, synchronized base/tuned pair                              |
| `stretch_orchard`, `stretch_bedded` | `orchard_stretch_000` and `strawberry_stretch_000`: segmentation, ground truth, base, tuned |

All gallery generations use the segmentation-plus-depth request. The [partner's article](partner-recipe.md#results) describes the original hardware, quality results and limitations.

To exercise the helper contracts on CPU without downloading a checkpoint, run the [synthetic regression tests](../scripts/benchmark/test_benchmark.py) with the same Python dependencies. They cover set selection, scoring and gallery generation. Their images and test-only LPIPS weights do not measure model quality.
