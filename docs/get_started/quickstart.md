# Quickstart

Install Cosmos-Framework with `uv`, sign in to Hugging Face, and generate a video from a text prompt with Cosmos3-Nano on one GPU.

## Requirements

| Item   | Requirement                                                                                                                                             |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU    | One NVIDIA GPU, Ampere or newer. Cosmos3-Nano's weights alone take about 32 GB of GPU memory.                                                           |
| Driver | The CUDA 13.0 build needs driver 580 or newer. With an older driver, such as 570, use the CUDA 12.8 group ([CUDA variants](../setup.md#cuda-variants)). |
| OS     | Linux x86-64 or aarch64, glibc 2.35 or newer (for example, Ubuntu 22.04 or newer).                                                                      |
| Python | 3.13, pinned in `.python-version`.                                                                                                                      |
| uv     | Exactly 0.11.29, pinned in `pyproject.toml`.                                                                                                            |
| Disk   | About 150 GiB free: Hugging Face cache ~90 GiB, uv cache ~20 GiB, outputs ~30 GiB.                                                                      |

Before installing, check the GPU assigned to your job and the filesystems that will hold the caches and video. The 32 GB figure covers the weights alone. Inference also needs working memory.

```bash
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
df -h "$HOME" .
```

If the GPU is busy or too small, select an available GPU in your allocation or request a larger GPU from your scheduler or host operator. If space is short, select a writable volume with enough free space and run `df -h` on that mount. Set `HF_HOME` and `UV_CACHE_DIR` to directories there before installation and use an output directory there with `-o`. Ask the host operator for a larger volume or quota if needed.

## Sign in to Hugging Face

The first video uses Cosmos3-Nano and the Cosmos-Guardrail1 checkpoints. Sign in to Hugging Face, accept the license on the [Cosmos-Guardrail1 model page](https://huggingface.co/nvidia/Cosmos-Guardrail1), and create a [read token](https://huggingface.co/settings/tokens) for that account with access to the gated repository.

Before installing dependencies or building an image, check access to the pinned face-blur weights. In Bash, use your exported `HF_TOKEN` or enter it at the hidden prompt. This sends a HEAD request without downloading the checkpoint.

```bash
if [ -z "${HF_TOKEN:-}" ]; then
    read -rsp 'Hugging Face read token: ' HF_TOKEN
    echo
fi
export HF_TOKEN
curl --fail --silent --show-error --head --location --output /dev/null \
    --write-out 'Guardrail checkpoint HTTP %{http_code}\n' \
    --header "Authorization: Bearer ${HF_TOKEN:?A read token is required}" \
    https://huggingface.co/nvidia/Cosmos-Guardrail1/resolve/d6d4bfa899a71454a700907664f3e88f503950cf/face_blur_filter/Resnet50_Final.pth
```

Continue on HTTP 200. For 401 or 403, check license acceptance and token permissions for the same account, then retry. Run inference with this token. The Docker launch in the setup guide forwards it into the container.

## Install

Use your existing Framework checkout, or clone the default branch below for this first-video walkthrough. For the standalone OSS container, start with the [serving checkout instructions](../../nim/README.md#get-the-serving-checkout).

```shell
git clone https://github.com/NVIDIA/cosmos-framework.git
cd cosmos-framework
```

From the checkout root, choose the [Framework Docker build](../setup.md#docker-container) if you have Docker GPU access and lack host administrator privileges. If neither install route is available, ask the host operator for a prepared Framework environment. For native Ubuntu with `sudo` access, run the following.

```shell
sudo apt-get install -y --no-install-recommends curl ffmpeg git-lfs libgl1 libglib2.0-0 libx11-dev tree wget

curl -LsSf https://astral.sh/uv/0.11.29/install.sh | sh
source $HOME/.local/bin/env

# CUDA 13.0 (recommended)
uv sync --all-extras --group=cu130-train
# Or, for CUDA 12.8:
# uv sync --all-extras --group=cu128-train
source .venv/bin/activate
```

Then run the [GPU and media checks](../setup.md#verify-the-gpu-and-media-runtime). To install in a container instead, see [the NGC base image](../setup.md#quickstart-from-the-recommended-base-image) or [Docker container](../setup.md#docker-container).

## Generate your first video

From the repository root, with the environment active:

```shell
python -m cosmos_framework.scripts.inference \
    --parallelism-preset=latency \
    -i "inputs/omni/t2v.json" \
    -o outputs/omni_nano \
    --checkpoint-path Cosmos3-Nano \
    --seed=0
```

| Flag                           | Meaning                                                                                                                                                              |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--parallelism-preset=latency` | The default preset. It only changes the layout on multiple GPUs ([parallelism arguments](../inference.md#parallelism-arguments)).                                    |
| `-i`                           | Sample file. `t2v.json` sets `model_mode` to `text2video`, the sample `name` and the prompt; other fields use [built-in defaults](../inference.md#sample-arguments). |
| `-o`                           | Output directory (required).                                                                                                                                         |
| `--checkpoint-path`            | A model name such as `Cosmos3-Nano`, downloaded from Hugging Face, or a local checkpoint directory.                                                                  |
| `--seed`                       | Random seed for reproducibility.                                                                                                                                     |

## Check the output

Each sample writes to a folder named after its `name`, `t2v` here:

```text
outputs/omni_nano/
├── console.log
├── debug.log
├── setup_args.json           # resolved setup
└── t2v/
    ├── sample_args.json      # resolved sample arguments
    ├── sample_outputs.json   # generation status
    └── vision.mp4            # generated video
```

A rerun can overwrite matching outputs, including `t2v/vision.mp4` and `t2v/sample_outputs.json`. To preserve this run, use a fresh directory for `-o`. [Retry a batch](../faq.md#batch-inference-resume)

## Troubleshooting

- Out of GPU memory: see [Torch CUDA out of memory](../inference.md#torch-cuda-out-of-memory-error), or switch to [Cosmos3-Edge](../inference.md#cosmos3-edge), which fits on one GPU and supports every mode except audio.
- Download, install or import errors: see [Downloading base checkpoints](../setup.md#downloading-base-checkpoints) and [Setup troubleshooting](../setup.md#troubleshooting).

## Next steps

- [Install](../setup.md): other install paths, CUDA variants and environment variables.
- [Run inference](../inference.md): every mode, multi-GPU launches and sample arguments.
- [Models](../models/README.md): which checkpoint fits which task.
- [Post-training](../post_training/choose_path.md): choose between SFT, distillation and RL.
- [Deploy](../deploy/serving.md): choose a serving path.
