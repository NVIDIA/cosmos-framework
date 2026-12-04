# Validate your run

Run the README's environment and input checks before preparing the examples.
Use the pinned Cosmos framework and inference bundle listed in the recipe.

## Before generation

- Confirm that the selected Python environment can import PyTorch, NumPy,
  PyYAML, Pillow, PyArrow, and PyAV, and that FFmpeg is available.
- Confirm that all four GPUs are visible to the notebook kernel.
- Validate the saved action contract, normalization statistics, and prepared
  manifest with `failuregen.showcase.load_context`.
- Prepare the three fixed examples and inspect their donor and host previews.

Preparation checks input hashes and requires a complete 16-action window for
both donor and host. It uses the fixed timestamps in `configs/showcase.json`
without reading episode outcome annotations.

## Expected outputs

`showcase.json` lists three examples, their conditioning-action files, and the
output path for each generated video. For each example, check:

| Output                | Expected contents                                                                      |
| --------------------- | -------------------------------------------------------------------------------------- |
| Source previews       | One donor window and one host window, each showing all three camera views.             |
| Conditioning actions  | 16 finite vectors with 20 values each, plus the raw actions used before normalization. |
| Generated `synth.mp4` | 17 frames at 5 FPS and 960 × 960 resolution.                                           |
| Run metadata          | Input hashes, seed, checkpoint reference, and action/configuration details.            |

The frames cover timestamps 0–3.2 seconds. The encoded video has a 3.4-second
playback duration. All three supplied examples use seed 0 and 30 sampling steps.

Display donor, host, and generated video side by side. Check that the generated
clip keeps a coherent host scene and that the event is visible enough to assess.
Record the observed outcome; a generated continuation can show the intended
failure, a different failure, or success.

## Troubleshooting

If model initialization reports a missing configuration key, confirm that the
framework checkout matches the revision listed in the recipe. For input-hash or
contract errors, use the checkpoint's matching prepared data and normalizer.
Do not edit the contract to accept unrelated inputs.

If preparation stopped partway through, select a fresh output directory before
trying again. Reusing a completed output directory requires the same inputs.
Regenerated video bytes can vary with framework and hardware versions.
