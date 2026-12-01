# Cosmos3 serving

Serves the Cosmos3 models over HTTP from one container image:

- **Generator**: text, image and video to video or image, plus action
  prediction (vLLM-Omni).
- **Reasoner**: text from images and video (vLLM).

The supported model variants, precisions and GPU counts are listed in
[`cosmos3_serving/model/profile_contract.py`](cosmos3_serving/model/profile_contract.py).

## Build

```bash
make build
```

The first build compiles the engine base (vLLM, vLLM-Omni, SageAttention and
the media stack), which takes about 20 minutes; later builds reuse it.
The build fetches vLLM-Omni from its pinned public GitHub commit and downloads
the CUDA 13 wheel for `onnxruntime-gpu==1.32.0` from PyPI. The build verifies
the wheel’s SHA-256 before installation. To build only the serving
image, run `make image FROM_IMAGE_NAME=<your-engine-image>` with an engine
base you already built.

## Run

On x86-64 systems with B200 or B300 GPUs, the PyPI wheel cannot run the
RetinaFace and SigLIP video guardrails with ONNX Runtime's CUDA provider.
Both guardrails passed the same checks with the Arm64 wheel on GB200 and GB300.

Checkpoints come from the public NGC model `nim/nvidia/cosmos3`; the download
needs only `uv`:

```bash
uv run --script scripts/download_checkpoints.py --root /data/cosmos3 \
    --model-type generator --variant nano --precision bf16
docker run --gpus all --ipc host -p 8000:8000 -v /data/cosmos3:/models \
    -e COSMOS3_MODEL_TYPE=generator \
    -e COSMOS3_CORE__MODEL_VARIANT=nano -e COSMOS3_CORE__PRECISION=bf16 \
    -e COSMOS3_MODEL__WORKSPACE=/models/workspace/generator-nano-bf16 \
    cosmos3-oss:local
```

Then send requests with the clients in [`examples/`](examples/README.md).

## Test

- `make unit`: host tests, no Docker or GPU.
- `make smoke-e2e MODEL_ROOT=/data/cosmos3`: downloads checkpoints, starts the
  image for the Reasoner, the Generator and Multiview, and runs the example
  requests against each.
