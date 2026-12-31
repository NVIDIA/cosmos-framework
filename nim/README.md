# Cosmos3 NIM Recipe

NVIDIA NIM packages a model’s optimized inference software as a containerized microservice. Applications send requests over HTTP, and the service runs inference on NVIDIA GPUs. [Introduction to NVIDIA NIM](https://docs.api.nvidia.com/nim/docs/introduction)

This directory contains the open-source serving code used by the Cosmos3 NIM. Build one Docker image, then choose a runtime and its settings each time you start a container.

- Use the **Generator** to generate images, videos, or actions with vLLM-Omni, the multimodal inference engine.
- Use the **Reasoner** to answer questions about images and videos with vLLM.

| I want to…                                                                  | Start here                                                                                                                                                                 |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Get a first caption or video on my GPU                                      | [Get the serving checkout](#get-the-serving-checkout) · [Check the host](#prerequisites) · [Build the image](#1-build-the-image) · [Run one smoke test](#run-a-smoke-test) |
| Keep a server running                                                       | [GPU compatibility](#gpu-compatibility) · [Prerequisites](#prerequisites) · [Build the image](#1-build-the-image) · [Start the server](#2-start-the-server)                |
| Understand or customize the image build                                     | [How the container is built](docs/code-structure.md)                                                                                                                       |
| Build my own optimized server for another model or API                      | [How the container is built](docs/code-structure.md) · [Serving skill](../.agents/skills/inference/nim-serving/SKILL.md)                                                   |
| Change Generator caching, attention, offloading, VAE, or multi-GPU settings | [Generator optimizations](docs/generator-optimizations.md)                                                                                                                 |
| Change Reasoner video pruning, speculative decoding, memory, or batching    | [Reasoner optimizations](docs/reasoner-optimizations.md)                                                                                                                   |
| Send a request to a server that's already running                           | [Request examples](examples/README.md)                                                                                                                                     |
| Ask a coding agent to explain NIM or guide me from build to first request   | [Container usage skill](../.agents/skills/inference/nim-serving/SKILL.md)                                                                                                  |
| Tune inference, evaluate speculative decoding or train a DFlash drafter     | [Optimization skills](../.agents/skills/optimizations/README.md)                                                                                                           |

Use the [OSS request examples](examples/README.md) with this image. The packaged NIM cookbook clients can require a NIM profile ID or manifest. The standalone OSS server reports its selected model and variant.

## Get the serving checkout

From an existing Cosmos Framework checkout, start at the repository root. For a fresh checkout, run

```bash
git clone https://github.com/NVIDIA/cosmos-framework.git
cd cosmos-framework
```

Before building, run these checks from the Framework checkout root. For a first caption, `file` should identify the sample as `image/jpeg`. If it is still a Git LFS pointer, install Git LFS and hydrate it in this checkout.

```bash
(
    set -eu
    test -f nim/Makefile || { echo "Open the serving checkout linked above and retry from its root." >&2; exit 1; }
    test -f nim/examples/first_request.sh || { echo "Run this check from the Cosmos Framework repository root." >&2; exit 1; }
    photo=nim/examples/assets/robot_153.jpg
    if [ "$(file -b --mime-type "$photo")" != image/jpeg ]; then
        git lfs install --local
        git lfs pull --include="nim/examples/assets/*"
    fi
    test "$(file -b --mime-type "$photo")" = image/jpeg || { echo "Robot JPEG is missing. Check sparse-checkout and LFS access." >&2; exit 1; }
    echo "Serving Makefile, endpoint helper and robot JPEG are present."
)
```

## GPU compatibility

We tested the Cosmos3 NIM Recipe container on the following NVIDIA GPU SKUs.

| NVIDIA GPU                            | Linux host | Compute capability | GPU count |
| ------------------------------------- | ---------- | ------------------ | --------- |
| H200                                  | x86-64     | 9.0                | 1 or 4    |
| H20 (96 GB)                           | x86-64     | 9.0                | 1 or 4    |
| GB200                                 | Arm64      | 10.0               | 1 or 4    |
| RTX PRO 6000 Blackwell Server Edition | x86-64     | 12.0               | 1         |
| L20                                   | x86-64     | 8.9                | 1         |

## Model memory requirements

These tables list the minimum GPU memory and host RAM for common single-GPU configurations. Larger inputs and concurrent requests can require more memory. FP8 requires compute capability 8.9 or higher and NVFP4 requires 10.0 or higher.

### Generator

| Model        | Precision | GPU memory | System RAM | CPU offloading             |
| ------------ | --------- | ---------: | ---------: | -------------------------- |
| Nano         | BF16      |     58 GiB |     40 GiB | None                       |
| Nano         | BF16      |     31 GiB |     64 GiB | Layers and both guardrails |
| Nano         | FP8       |     44 GiB |     35 GiB | None                       |
| Super        | BF16      |    150 GiB |    112 GiB | None                       |
| Super (H200) | BF16      |    138 GiB |    150 GiB | Text guardrail (automatic) |
| Super        | BF16      |     93 GiB |    150 GiB | Model                      |
| Super        | BF16      |     42 GiB |    150 GiB | Layers                     |
| Super        | FP8       |     93 GiB |     76 GiB | None                       |
| Super        | FP8       |     38 GiB |     80 GiB | Layers                     |

Transfer workloads require additional GPU memory. See the [Generator support matrix](https://docs.nvidia.com/nim/cosmos/4.1.0/support-matrix.html#generator-profiles) for Multiview, specialized models and other offloading options.

### Reasoner

| Model | Precision   | GPU memory | System RAM |
| ----- | ----------- | ---------: | ---------: |
| Edge  | BF16        |     16 GiB |      5 GiB |
| Edge  | FP8         |   14.5 GiB |      5 GiB |
| Nano  | BF16        |   23.1 GiB |     24 GiB |
| Nano  | FP8 / NVFP4 |   23.1 GiB |     17 GiB |
| Super | BF16        |    120 GiB |     72 GiB |
| Super | FP8         |     67 GiB |     43 GiB |
| Super | NVFP4       |     73 GiB |     33 GiB |

See the [Reasoner support matrix](https://docs.nvidia.com/nim/cosmos/4.1.0/support-matrix.html#reasoner-profiles) for additional configurations.

### Nano BF16 Generator on one L20

CPU offloading moves model layers and idle guardrails into host memory. This reduces GPU memory use but requires more system RAM and can slow inference. This example requires at least 31 GiB of GPU memory and 64 GiB of system RAM. Add these options before the image name in `docker run`.

```text
-e COSMOS3_MEMORY__OFFLOAD_MODE=layer \
-e COSMOS3_MEMORY__TEXT_GUARD_OFFLOAD=true \
-e COSMOS3_MEMORY__VIDEO_GUARD_OFFLOAD=true \
```

With both guardrails enabled, we verified text-to-video and image-to-video generation in latency mode at 720p and 189 frames, one request at a time.

## Prerequisites

**Building the image** requires a native Linux x86-64 or Arm64 builder with Make, Docker Engine and Buildx. A CPU host can build it. Start in the [serving checkout](#get-the-serving-checkout). Run the following on the Docker daemon host to see how much space is available on Docker’s own storage volume.

```bash
uname -sm
make --version
docker buildx version
docker info --format '{{.OSType}}/{{.Architecture}}'
docker_root=$(docker info --format '{{.DockerRootDir}}') && df -h "$docker_root"
```

Budget for the image, intermediate layers and builder cache. The final image alone occupied 25.5 GiB in one H200 run. If the daemon or Buildx builder is remote, ask its operator to check free space on that host. If storage is short, use a builder with more room or ask the operator to expand the volume.

**Running a server or smoke test** also requires a CUDA 13-compatible NVIDIA driver, Docker GPU access and checkpoint storage. An empty cache needs write access and a network route to NGC. Use host `curl` to check readiness. The Make smoke tests and optional host download also use `uv`. In the H200 run, **Nano BF16 Reasoner used 18.3 GiB** including its draft model, and **Nano BF16 Generator used 34.7 GiB** including guardrails. Nano is the model size and BF16 is the checkpoint precision. Allow extra room for temporary downloads and runtime caches. [NVIDIA Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) · [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

On the serving host, select the GPU and checkpoint disk you will actually use. The probe reports the GPU’s **free memory**, checks free disk space, and exercises the file lock and symbolic link that checkpoint preparation needs, as the serving user.

```bash
gpu=${GPU_ID:-0}
model_root=${MODEL_ROOT:-"$HOME/cosmos3-models"}
mkdir -p "$model_root" &&
docker run --rm -i --gpus "device=$gpu" --user "$(id -u):$(id -g)" \
    -v "$model_root:/models" ubuntu:22.04 sh -eu <<'CHECK'
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free --format=csv
df -h /models
probe=$(mktemp -d /models/.preflight.XXXXXX)
trap 'rm -f "$probe/link" "$probe/lock"; rmdir "$probe"' EXIT
flock -n "$probe/lock" true
ln -s lock "$probe/link"
test -f "$probe/link"
CHECK
```

If free GPU memory is low, choose a free GPU in your allocation and use its index for `GPUS` in Make or `--gpus device=…` in Docker. If none is available, request a GPU from your scheduler or host operator. If the mount is full, read-only, or fails the lock or link check, choose a larger writable filesystem that supports both operations, or ask the storage operator for one. Pass its path as `MODEL_ROOT` to Make or set `model_root` in the persistent launch below.

**Calling an existing endpoint** requires only the client tools, the sample inputs and a reachable base URL. [Send a request](examples/README.md)

### NGC account setup

The build pulls its base image from the NVIDIA NGC registry (`nvcr.io`). The pinned public image allows guest pulls, and the checkpoint downloader uses guest access. To authenticate Docker for restricted NGC images, complete this setup once on the build host.

1. Sign in with an NVIDIA account or create one, then follow the prompts to activate NGC access. [NGC sign-in](https://ngc.nvidia.com/signin)
2. Generate a personal API key and select **NGC Catalog** under **Services Included** with permission to pull the image. [NGC personal keys](https://org.ngc.nvidia.com/setup/personal-keys)
3. Run the command below and paste the key at the password prompt. Keep the single quotes around the literal username. [NGC registry login guide](https://docs.nvidia.com/ngc/latest/ngc-catalog-user-guide.html#logging-in-to-the-ngc-container-registry)

```bash
docker login nvcr.io --username '$oauthtoken'
```

## 1. Build the image

From the root of `cosmos-framework`, build the image shared by both runtimes.

```bash
cd nim
BUILDKIT_PROGRESS=plain make build
```

The build compiles native kernels and media libraries, then exports the image into Docker. Export can take time after compilation finishes. If it times out, check free space on Docker’s storage volume, keep the builder cache, and rerun the same command on the same builder. [Build stages and verification](docs/code-structure.md)

<a id="run"></a>

## 2. Start the server

Choose `generator` or `reasoner`. This example serves Nano BF16 on GPU 0. For the Generator on one L20, add the [L20 memory settings](#nano-bf16-generator-on-one-l20). The image downloads the selected weights from public NGC on the first start, including the Reasoner draft or Generator guardrails. It starts serving once the downloads and model loading finish. Mount a writable directory to keep the checkpoints when you replace the container.

```bash
runtime=generator  # or reasoner
model_root="$HOME/cosmos3-models"
mkdir -p "$model_root/home"
docker run -d --rm --name cosmos3-serving --gpus device=0 --ipc host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" -e HOME=/models/home \
    -p 127.0.0.1:8000:8000 -v "$model_root:/models" \
    -e COSMOS3_MODEL_TYPE="$runtime" \
    -e COSMOS3_CORE__MODEL_VARIANT=nano -e COSMOS3_CORE__PRECISION=bf16 \
    -e COSMOS3_MODEL__WORKSPACE=/models \
    cosmos3-oss:local
```

The Reasoner accepts per-request video settings such as frame count and sampling rate, which can increase memory use. Keep the loopback binding shown above, or put authentication in front of the server before exposing the port to other clients.

Follow the first download and model loading with `docker logs -f cosmos3-serving`. Restarts reuse cached weights. When checkpoint versions change, the server downloads the missing versions into the cache and prepares a separate workspace so running servers keep their original weights. Concurrent starts can share a volume that supports POSIX file locks and symbolic links. Without a workspace setting or a prepared model at `/opt/cosmos3/workspace`, the server caches downloads in `$HOME/.cache/cosmos3` inside the container.

For an offline serving host, run the following on a connected machine first, then copy the entire `model_root` directory with its symlinks intact. The launch command above uses this cache directly. To use an already prepared workspace read-only, set `COSMOS3_MODEL__WORKSPACE` to its directory under `/models/workspace/` and give the process a separate writable home. If you set `COSMOS3_MODEL__MODEL_PATH`, the server uses that local checkpoint and reports an error if it is missing.

```bash
uv run --no-config --script scripts/download_checkpoints.py --root "$model_root" \
    --model-type "$runtime" --variant nano --precision bf16
```

Use the readiness URL for the runtime you started. When it returns HTTP 200, send a request.

| Runtime   | Check readiness                                   | Send the first request                           |
| --------- | ------------------------------------------------- | ------------------------------------------------ |
| Generator | `curl -fsS http://localhost:8000/v1/health/ready` | [Generate a video](examples/README.md#generator) |
| Reasoner  | `curl -fsS http://localhost:8000/health`          | [Caption an image](examples/README.md#reasoner)  |

The default vLLM Reasoner also exposes `/v1/health/ready` and `/v1/health/live` for probes, and `/v1/metadata` for the served model name and variant.

Stop this server with `docker stop cosmos3-serving`.

To tune inference, choose a setting for your runtime, add its `-e` option before the image name in the launch command, and recreate the container. [Generator inference settings](docs/generator-optimizations.md) · [Reasoner inference settings](docs/reasoner-optimizations.md)

Generator prompt upsampling is optional. When you set `COSMOS3_PROMPT_UPSAMPLING__ENABLED=true`,
the Generator sends the prompt to `COSMOS3_PROMPT_UPSAMPLING__ENDPOINT_URL`. For image-to-video
requests it also sends the starting frame. If upsampling fails, generation continues with the original prompt.

## Run a smoke test

To test the image from step 1 with one request, choose a command below. Each target starts its own temporary server on GPU 0, waits for readiness, saves the result, and removes the container. Use a free GPU. Docker assigns a unique container name for each run. If you supply an occupied name with `CONTAINER=`, the smoke test fails and leaves the existing container running.

### Generate a video

```bash
UV_NO_CONFIG=1 make gen-smoke-e2e RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" CASE=t2v
```

Under the printed smoke output directory, open `t2v/vision.mp4`. Its sibling `result.json` records the frame count and HTTP status.

### Caption an image

```bash
UV_NO_CONFIG=1 make reasoner-smoke-e2e RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" REASONER_CASE=image_caption
```

After a successful run, open `reasoner_image_caption/response.txt` under the printed smoke output directory. If the robot photo is a Git LFS pointer, run `git lfs pull --include="nim/examples/assets/*"` from the Framework checkout root and retry. Each smoke gets a fresh output directory by default. To choose the location, pass a path such as `TEST_OUTPUT_ROOT=examples/outputs/first-caption`. A new or empty directory is used directly. Reusing an occupied root creates a fresh subdirectory. A failed readiness check leaves its last HTTP status in `readiness.http` in the printed directory. For broader coverage, `UV_NO_CONFIG=1 make smoke-e2e RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models"` exercises the Reasoner, Generator, and Multiview on real checkpoints. For development, `make unit` runs the host tests without a GPU. [Make targets](Makefile)
