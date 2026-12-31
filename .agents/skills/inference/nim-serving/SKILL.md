---
name: nim-serving
description: >-
  Use when someone asks what NVIDIA NIM is in Cosmos3, builds an open-source
  NVIDIA NIM serving image from a checkout, chooses a runtime, previews a Docker
  build, sends a first request, troubleshoots a Cosmos3 NIM Recipe endpoint, or
  wants to adapt the recipe into an optimized inference server for a custom
  model, API or deployment. The worked example uses the Cosmos Framework nim/
  directory and its Generator and Reasoner clients.
license: OpenMDW-1.1
---

# Build and test a NIM serving container

## When to use this skill

- Build the serving image from source or preview the build on a CPU host.
- Check readiness and send a first request to a local or existing endpoint.

First identify the model, image and API the operator uses. The commands below run from the Cosmos Framework repository root and target its Cosmos3 image. For another NIM, check its build instructions, supported profiles, readiness route and request schema before adapting the workflow.

Start with the [main container README](../../../../nim/README.md). It is the operator’s guide to the container under `nim/`. For a question about how the container fits into the wider training and inference repository, also point to the [Cosmos Framework README](../../../../README.md).

## Explain what the container does

NVIDIA NIM packages optimized inference software as a microservice. An application calls its HTTP API, and the service runs the model on NVIDIA GPUs. This repository provides the open-source serving code used by the Cosmos3 NIM. You build one image from that code and choose the runtime and checkpoint when you start a server.

| What the operator wants                | Which runtime to use | Example result                              |
| -------------------------------------- | -------------------- | ------------------------------------------- |
| Generate images, video, or actions     | Generator            | A text prompt produces a saved video.       |
| Ask a question about an image or video | Reasoner             | A photo of a robot produces a text caption. |

For “What is this?” or “Where do I start?”, explain the service in those terms, recommend the runtime that matches the user’s input and desired output, and share the relevant README section. An overview only needs the documentation. If the user supplies a running URL, go directly to [Call an existing endpoint](#call-an-existing-endpoint). For training a model, use the framework training workflow. For the prebuilt Cosmos3 NIM from NGC, use the [Cosmos3 NIM docs](../../cookbooks/cosmos3/nim/README.md).

## Go from a checkout to a first request

1. **Check the checkout and host.** Stay in the supplied checkout. Verify its Makefile, endpoint helper and robot JPEG before building. [Serving checkout checks](../../../../nim/README.md#get-the-serving-checkout)
   Build on Linux x86-64 or Arm64 with Make, a reachable Docker daemon (`docker info`), and Buildx (`docker buildx version`). A build can run on a CPU host. To serve a model, run the README’s container-side GPU and checkpoint-mount write probe. Check the measured Nano BF16 disk sizes and allow separate space for Docker images, builder cache and temporary downloads. The default public base image and checkpoints allow guest access. [Prerequisites and NGC setup](../../../../nim/README.md#prerequisites) · [Tested GPUs](../../../../nim/README.md#gpu-compatibility) · [Memory requirements](../../../../nim/README.md#model-memory-requirements)
2. **Build the shared image.** From the cosmos-framework checkout root, run `BUILDKIT_PROGRESS=plain make -C nim build`. Make prepares the engine base and adds the serving application. If export is interrupted, check Docker storage and retry with the same builder to reuse cached layers. The same image works for both runtimes. If the user asks for a preview, `make -C nim -n build` prints the commands. [README build step](../../../../nim/README.md#1-build-the-image) · [How the container is built](../../../../nim/docs/code-structure.md)
3. **Choose how to run it.** For a first request on a free GPU, use the README’s smoke test for the chosen runtime. It prepares the checkpoint, starts a temporary server, waits up to 30 minutes for readiness, sends one request, and cleans up. For a service the user will keep calling, follow the persistent launch instead. Mount the whole model root so the workspace links resolve inside the container. [Run one smoke test](../../../../nim/README.md#run-a-smoke-test) · [Start a persistent server](../../../../nim/README.md#2-start-the-server)
4. **Show the result.** For example, the Reasoner image-caption smoke sends the bundled robot photo and saves the caption as `reasoner_image_caption/response.txt` under the printed smoke output directory. The Generator text-to-video smoke saves `t2v/vision.mp4` under its own smoke output directory. Only display an artifact after its command succeeds. Use separate output roots for concurrent runs and report the path for this attempt. For a persistent service, wait for the runtime’s readiness probe to return HTTP 200, send a request, and give the user the base URL. If startup stalls, inspect `docker logs cosmos3-serving` for the README launch and check the checkpoint mount before retrying.

**First request example.** After building the image, run this from the checkout root on a free GPU 0 to caption the bundled robot photo. Set `MODEL_ROOT` to the checkpoint disk if it differs from the example. `UV_NO_CONFIG=1` makes the example client independent of the framework’s uv pin.

```bash
UV_NO_CONFIG=1 make -C nim reasoner-smoke-e2e \
    RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" \
    REASONER_CASE=image_caption
```

**Preview only.** To inspect the Generator’s one-request recipe on a machine without a GPU, use Make’s dry run. For an actual run, choose a free GPU. Docker assigns a name automatically. An explicitly requested name that is already occupied makes the launch fail.

```bash
UV_NO_CONFIG=1 make -C nim -n gen-smoke-e2e \
    RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" CASE=t2v
```

## Call an existing endpoint

Ask the service owner for the runtime and a base URL reachable from the client. Export the supplied URL in the shell that runs the helper, for example `export COSMOS_URL=https://cosmos.example.org:8443`. Use the service owner’s address and omit `/v1`. The default `http://127.0.0.1:8000` reaches the README’s local Docker launch. Run the matching block from the Framework checkout root. The host needs Bash, `curl`, `python3` for model discovery, and `uv` on PATH. If `uv` is missing, use the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/). The [first-request helper](../../../../nim/examples/first_request.sh) uses Python 3.12 for the client and prints the attempt directory before its first network probe. Set `OUTPUT_DIR` to an absolute path for a requested destination.

**Reasoner — caption the sample image.** The helper checks `/health` and reads the model ID from `/v1/models`. Expect a list such as `{"data":[{"id":"nvidia/cosmos3-nano-reasoner"}]}`. Set `COSMOS_MODEL` to a known served ID to skip discovery, including when several IDs are served. A cold uv cache needs connectivity to fetch Python and client dependencies. [Preparing the client](../../../../nim/examples/README.md) If the [robot JPEG](../../../../nim/examples/assets/robot_153.jpg) is a Git LFS pointer, run `git lfs pull --include="nim/examples/assets/*"` from the checkout root and retry.

```bash
cd nim && bash examples/first_request.sh reasoner
```

Report the nonblank caption in this attempt’s `response.txt` and the HTTP status in the adjacent `result.json`. A submitted request that fails or returns blank text records an error there. [Reasoner request examples](../../../../nim/examples/README.md#reasoner)

**Generator — generate one video.** The helper checks `/v1/health/ready`, sends the text-to-video request to `/v1/infer`, and checks the decoded frame count against the request.

```bash
cd nim && bash examples/first_request.sh generator
```

Report the printed `vision.mp4` path and check the frame count and HTTP status in `result.json`. A failed submission saves `request.json` and the error in `result.json`. For either runtime a failed initial readiness probe leaves `readiness.http` in the fresh attempt directory. HTTP 503 means the server is unready, 404 calls for checking the runtime and URL, and 000 means curl received no HTTP response. [Generator request examples](../../../../nim/examples/README.md#generator)

## Configure the deployed runtime

Look up the operator’s setting in the [Generator reference](../../../../nim/docs/generator-optimizations.md) or [Reasoner reference](../../../../nim/docs/reasoner-optimizations.md). Give its exact launch option, usable values, default for the selected configuration, and any checkpoint dependency. For example, the Reasoner’s video-pruning rate is the fraction of video tokens **removed**. A rate of zero preserves all tokens from the sampled frames. Frame sampling is a separate request option. [Reasoner configuration](../../../../nim/cosmos3_serving/configs/reasoner.py) · [Video request](../../../../nim/examples/reasoner.py)

Apply a launch override by recreating the container with the same image. Check the resolved settings in the startup log and compare the same request in a fresh output directory. If the user wants to change a shipped default or implementation, follow the [source layout](../../../../nim/docs/code-structure.md) to the setting and engine that consumes it, rebuild, and exercise the affected runtime.

To convert a BF16 Generator checkpoint to FP8 or NVFP4, use the [quantization skill](../../cosmos3-quantization/SKILL.md). If Generator weights leave too little GPU memory, compare [offloading modes](../../optimizations/offloading/SKILL.md#oss-nim-recipe). To reduce repeated work during denoising, evaluate [DiT caching](../../optimizations/dit-caching/SKILL.md).

For a Reasoner, [compare DFlash and n-gram decoding](../../optimizations/evaluate-specdec/SKILL.md) with a standard run. If the target has changed, [check draft compatibility or train a new drafter](../../optimizations/train-dflash/SKILL.md).

For other tuning tasks, choose a [NIM optimization skill](../../optimizations/README.md). Check which image the user runs before applying options. The Framework image reads `COSMOS3_` settings. The packaged NIM uses `NIM_` settings.
