# Simulation Transfer inference

This recipe generates video from a caption and one precomputed **edge**, **blur**,
**depth**, or **segmentation** control using
[`nvidia/Cosmos3-Nano-Sim-Transfer`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer).
The causal model generates video autoregressively while retaining control and
generated-latent history.

Compiled inference includes [numerical-preservation safeguards](transfer_numerical_preservation.md)
without an additional option. The recipe below keeps its existing eager settings.

Follow [the framework setup instructions](setup.md) first. Use one NVIDIA GPU
with sufficient memory and a CUDA dependency group matching your driver. The
control-video decoder requires PyAV 18. Run commands below from the framework
repository root with its virtual environment active.

## Checkpoint and sample inputs

Use the [Cosmos Sim-Transfer skill](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-simulation-transfer/SKILL.md#cosmos-framework)
alongside the Framework checkout. Its checkpoint step supplies the model, Nano text tokenizer and Wan video VAE.
Its [example2 preparation](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-simulation-transfer/references/hf-sample.md#download-and-prepare-example2)
downloads the Hugging Face sample and uses the skill's helper to write four native request files under
`$SIM_TRANSFER_OUTPUT/requests/`: `depth.json`, `edge.json`, `blur.json` and `seg.json`.
Each request uses the example's caption, 121 frames at 30 FPS and a 16:9 canvas.

## Run inference

From the Framework environment, run the [native depth example](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-simulation-transfer/SKILL.md#3-generate-the-depth-example)
with the checkpoint and resource overrides from the preceding step. It calls `cosmos_framework.scripts.inference` with
`$SIM_TRANSFER_OUTPUT/requests/depth.json` and writes results to `$SIM_TRANSFER_OUTPUT/generated/depth`.
For a different control, select its request and use a separate output directory. The matched checkpoint uses its
four-step schedule. The skill documents the supported canvas, control preprocessing and sampling settings.

## Validate the output

For each run, verify that `sample_outputs.json` reports success, `vision.mp4`
decodes for all 121 requested frames at 30 FPS, and the generated video follows
the spatial control through the final chunk. Also inspect temporal consistency
and visible artifacts across the full clip.
