# vLLM-Omni GPU checks

## Four-rank probe

Use a dedicated node with four visible GPUs. Set `OMNI_SRC` to the absolute path of the vLLM-Omni source checkout
including its tests. Run from the skill directory in the provisioned CUDA environment. The probe imports
`tests.helpers.block_sparse` from that checkout. It needs no model files or Hub access.

```bash
set -eu
test -f "${OMNI_SRC:?Set the vLLM-Omni checkout}/tests/helpers/block_sparse.py"
PYTHONPATH="$OMNI_SRC${PYTHONPATH:+:$PYTHONPATH}" torchrun \
  --standalone \
  --nproc-per-node=4 \
  scripts/probe_gpu.py
```

Require exit code zero and the final `PASS 4 ranks`. Per-rank output can interleave.
Each process checks 36 layers for each mode, length and step combination and compares its BF16 sparse output
with FP32 attention over the same selected blocks (absolute tolerance 0.004, relative tolerance 0.02).
The probe checks each resolved assignment for `BlockSparseAttentionSpec` and verifies the provider separately.
Both a dense layer and a SubBlock layer can report `FLASH_ATTN`. The probe uses the bundled recipes.
An NCCL reduction checks participation. A failure importing the test helper means the source checkout or
Python path is wrong. Check those before retrying.

## Four-GPU text-to-video smoke test

### Prepare the runtime

1. Use a Linux vLLM-Omni environment with FA4 SubBlock and [named schedules](https://github.com/vllm-project/vllm-omni/pull/12049).
   Follow the [Nano serving guide](https://github.com/vllm-project/vllm-omni/blob/main/recipes/cosmos3/Cosmos3-Nano.md)
   for installation and model access. Keep the CLI and Python in the same environment.
   For NIM, use the runtime supplied in the image and follow the [NIM client instructions](evidence-and-nim.md#check-the-deployed-profile).
2. Expose four idle, identical Hopper SM90 or datacenter Blackwell SM100/103 GPUs with a compatible driver.
   The example requests CFG degree 2 and strict Ulysses degree 2. Use an exclusive allocation.
   Set writable model and compiler caches before launch. Install curl, ffprobe, setsid and nvidia-smi.
3. Install `cosmos-guardrail`, accept the [guardrail license](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail)
   and supply an authorized `HF_TOKEN` through the environment. Forward it explicitly into a container.
   Do not print it. The script checks both model repositories before starting the server.
4. From the skill directory, inspect [the launcher](../scripts/serve_smoke.sh). It requires a new output directory,
   checks GPU processes, capabilities, package metadata, named schedules, repository access and port 8000.
   If a check fails, correct the reported prerequisite before retrying with a fresh directory.

### Request and verify

From the skill directory, choose one run. Omit the second argument for the bundled Flash recipe.

```bash
bash scripts/serve_smoke.sh outputs/serve
```

To test an edited or independently authored Nano recipe, pass its path as the second argument.
For example, after [creating the 50% trial](../SKILL.md#change-the-target-without-changing-routing), run

```bash
bash scripts/serve_smoke.sh outputs/serve50 outputs/flash50.json
```

The launcher checks for a nonempty JSON object and passes the saved `recipe.json` to vLLM-Omni for
engine validation. Install any kernels required by your recipe. A successful run covers only the layouts
reached by this video request. Check short requests and Transfer separately.

The launcher starts a separate process group on loopback, waits up to 30 minutes for HTTP 200 from
`/health` during initialization and warmup, then posts a multipart request to `/v1/videos/sync`.
It sets a 30-minute server request limit with 30 seconds of client margin and stops its own group on exit, escalating after 30 seconds.
The request uses seed 42, 35 denoising steps and guidance 6.0. This is a functional check, not a benchmark.

Expect the saved recipe, server PID, log, MP4 and ffprobe JSON in the run directory.
Success prints `PASS 1280x720, 189 frames at 24 fps` (7.875 seconds). Confirm the red toy train is visible.
Inspect the server log for unsupported configuration or allocation failures. A video alone does not establish
kernel dispatch. Use a separate trace to confirm the selector and FA4 calls on an uncached eligible step.

### Recovery

- **Startup timeout.** From the skill directory run `tail -n 80 outputs/serve/server.log`. Resolve access,
  import or worker errors before retrying. For an IPC path-length error, set `TMPDIR` and `VLLM_RPC_BASE_PATH` to a short, writable path. Confirm the old workers exited with `nvidia-smi`.
- **HTTP error.** Check the server log for rejected parameters and guardrail failures. Verify the installed
  Nano endpoint matches the linked guide. Preserve the log and submit only a valid request.
- **Invalid video.** Inspect `ffprobe -v error -show_streams outputs/serve/video.mp4`. Check frame rate,
  dimensions and frame count against the request. Do not use a partial file for quality comparisons.
