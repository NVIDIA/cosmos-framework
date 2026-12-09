# How the container is built

Build one Docker image for both the Generator and the Reasoner. Choose the model when you start the container. On first start, it downloads any missing checkpoints into the serving host’s mounted cache. You can also prepare that cache in advance.

## 1. Prepare the build host

Use a Linux x86-64 or Arm64 host with Make, Docker Engine, and Docker Buildx. The host needs network access to pull the base image and fetch dependencies. You can build without a GPU. If your registry requires authentication, sign in before building. [NGC account setup](../README.md#ngc-account-setup)

Check that the Docker daemon is reachable and Buildx is installed.

```bash
docker info
docker buildx version
```

## 2. Build the image

From the root of `cosmos-framework`, run both commands in the same shell.

```bash
cd nim
BUILDKIT_PROGRESS=plain make build
```

Make runs two builds in order. If you need to change what goes into the image, start with the recipe for the relevant stage.

| Stage                                    | What it does                                                                                                                                                                                                                         |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [Engine base](../engine-base/Dockerfile) | Prepares vLLM and vLLM-Omni, compiles GPU kernels, and builds the media libraries. Make reuses the local engine base on later builds if its recipe is unchanged.                                                                     |
| [Serving image](../Dockerfile)           | Adds the Cosmos3 server and its dependencies to the engine base. This is the image you run. The serving code defines the [runtime defaults](../cosmos3_serving/configs/) and [engine launch commands](../cosmos3_serving/commands/). |

After compilation, BuildKit exports and loads the image. If export times out, check space on the Docker storage volume and rerun the build on the same builder. Completed layers and the engine base can be reused.

## 3. Verify the build

After `make build` succeeds, check that Docker lists the serving image locally.

```bash
docker image ls cosmos3-oss
```

To verify inference on a GPU, run one of the smoke tests. Each starts a temporary server from the built image and sends one request. The Generator example saves a video, and the Reasoner example saves an image caption. For a persistent service, follow the server launch instructions. [Run a smoke test](../README.md#run-a-smoke-test) · [Start the server](../README.md#2-start-the-server)

## When to rebuild

Run `make build` again from `nim/` after editing the serving code, changing a dependency, or modifying a kernel. The build supplies the implementations that inference can use. For example, it compiles SageAttention, and the Generator selects a compatible attention backend at startup. Changing that selection or the Reasoner’s video-pruning rate takes effect when you recreate the server with the new setting. Both changes use the existing image.
