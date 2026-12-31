---
name: offloading
description: >-
  Use when a Generator runs out of GPU memory, choosing component or layer-wise
  CPU weight offloading, or comparing memory and transfer costs. Covers the
  Cosmos3 OSS NIM Recipe, packaged NIM, vLLM-Omni and standalone vLLM Reasoner.
license: OpenMDW-1.1
---

# Choose CPU weight offloading for inference

Keep weights on the GPU if the peak workload fits. If you need to free VRAM, **try component offloading
first when each stack fits separately**. Use layer-wise offloading when the active stack leaves too little
room for activations, or when profiling shows that computation hides the extra transfers.

## Identify the deployment

- **Built from this repository's [NIM Recipe](../../../../nim/README.md)**. Use
  [Framework settings](#oss-nim-recipe) and check the resolved configuration in the startup log.
- **Pulled a [packaged NIM](#packaged-cosmos-nim)**. Select a profile and check its tags.
- **Launching the engine directly**. Use [vLLM-Omni](#vllm-omni) for generation or
  [vLLM](#standalone-reasoner) for chat.

## When to use this skill

- Fit an image, video or Transfer request into a fixed GPU memory budget.
- Reproduce a Cosmos NIM weight placement policy in vLLM-Omni or investigate slow denoising.
- Decide whether [standalone vLLM](#standalone-reasoner) can offload chat weights.

## Read this first

1. Identify the peak. For VAE decode or chat KV cache pressure, address that allocation first.
2. Record the checkpoint, precision, guardrails, cache, resolution, steps and available GPU and host memory.
   The packaged NIM example uses general-purpose Nano FP8 on one discrete GPU with resident guardrails.
3. Run one server at a time. Verify the active mode before timing.

## How offloading works

The Cosmos3 Generator in vLLM-Omni has two decoder stacks. The **reasoner** prepares conditioning.
The **generator** reuses it across diffusion steps.

- **Model-wise offloading and component offloading are the same mode** (`model`). Only one of these stacks
  occupies GPU memory at a time. vLLM-Omni loads the reasoner for conditioning, then evicts it and
  loads the generator once for all denoising steps. Other allocations still need VRAM.
- **Layer-wise offloading** (`layer`) streams both stacks from CPU memory. While block *i* computes, a
  separate copy stream prefetches block *i + 1*. The GPU releases the current block’s weights after use.
  Each full generator pass streams the weights again.

**Prefetch trades about one extra block of GPU memory for less waiting.** While the current block
runs, its weights and the next block’s weights coexist on the GPU. The rest of the active stack can
stay in CPU memory. With 10 ms of compute, an 8 ms copy can finish in time. A 13 ms copy leaves
about 3 ms of waiting at that boundary on each pass. Overlap reduces waiting without reducing bytes moved.

vLLM-Omni prefetches automatically during layer-wise offloading. The separate
[vLLM prefetch flags](references/reasoner.md) apply to standalone chat serving.

## Choose the Generator mode

| Placement  | OSS NIM Recipe                       | Packaged NIM             | Direct vLLM-Omni             |
| ---------- | ------------------------------------ | ------------------------ | ---------------------------- |
| Resident   | `COSMOS3_MEMORY__OFFLOAD_MODE=none`  | `NIM_OFFLOAD_MODE=none`  | Omit offload flags           |
| Component  | `COSMOS3_MEMORY__OFFLOAD_MODE=model` | `NIM_OFFLOAD_MODE=model` | `--enable-cpu-offload`       |
| Layer-wise | `COSMOS3_MEMORY__OFFLOAD_MODE=layer` | `NIM_OFFLOAD_MODE=layer` | `--enable-layerwise-offload` |

For a fixed model, each full generator pass streams roughly the same weight bytes regardless of token
count. Longer or higher-resolution videos usually take more compute per block, giving prefetch more
time to finish. Their larger activations also leave less VRAM for weights. Small images often expose
copy waits, which makes component offloading a good starting point when it fits.

### Packaged NIM memory requirements

These thresholds apply to packaged Nano profiles on one discrete GPU. For a Framework build,
check the [model memory requirements](../../../../nim/README.md#model-memory-requirements)
and measure the peak on your workload. The packaged NIM selects a compatible profile at startup
when the variable is unset. Pin the mode for comparisons. Switching from image to video requests does
not change it.

The [published Nano FP8 profiles](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/support-matrix.md#L172-L204)
with resident guardrails require both the listed memory and GPU compute capability.
Check your GPU with `nvidia-smi --query-gpu=name,compute_cap --format=csv`.

| Nano FP8 mode | Min. compute capability | Generation VRAM (GiB) | Transfer VRAM (GiB) | Host RAM (GiB) |
| ------------- | ----------------------: | --------------------: | ------------------: | -------------: |
| None          |                     8.9 |                    44 |                  50 |             35 |
| Model         |                     8.9 |                    38 |                  44 |             36 |
| Layer         |                     8.9 |                    32 |                  38 |             36 |

The [NIM hardware matrix](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/support-matrix.md#L57-L69)
lists minimum compute capabilities of 8.0 for BF16 and 8.9 for FP8 for Generator and Reasoner. NVFP4 requires
10.0 and is listed only for standalone Reasoner. Memory floors vary by precision.

At 40 GiB available VRAM and 36 GiB host memory, start with component offloading for an image.
**A Generator can serve images and still reject Transfer.** NIM checks Transfer headroom separately.
At 40 GiB, only layer-wise offloading meets the Transfer minimum with resident guardrails. These
thresholds determine profile eligibility. Leave room for workload peaks. The 31 GiB profile offloads
guardrails and requires 64 GiB of host RAM.

## Estimate memory savings and transfer overhead

In this example, switching from component to layer-wise offloading lowers the generation admission
threshold by 6 GiB. Measure actual peak VRAM with the intended request. Layer-wise offloading still needs
the current and prefetched blocks, other resident weights, activations and workspaces.

For a **BF16 traffic estimate**, assume 8 billion offloaded parameters per stack on one GPU.
At two bytes per parameter, each stack transfers 16 GB. Starting with both stacks on the CPU,
one reasoner pass and 35 full generator passes give the following host-to-device traffic.

| Weight storage | Reasoner | Generator per load | Component (one load each) | Layer-wise (one reasoner + 35 generator loads) |
| -------------- | -------: | -----------------: | ------------------------: | ---------------------------------------------: |
| BF16           |    16 GB |              16 GB |                 **32 GB** |                                     **576 GB** |
| FP8            |     8 GB |               8 GB |                 **16 GB** |                                     **288 GB** |

FP8 halves the theoretical traffic if every weight crosses the link at one byte per parameter.
These estimates use decimal GB. The NIM thresholds above use GiB and describe available memory.
The assumed split is illustrative. [Count the actual staged tensors](references/tuning.md#estimate-the-cost)
for your checkpoint.

**Compare the time the GPU waits in both phases.** If staging each component takes 250 ms, component
offload costs 500 ms. Layer-wise prefetch can overlap copies with computation in both stacks.
Suppose the reasoner still waits 40 ms and each generator pass waits 12 ms. That adds up to
`40 + 35 × 12 = 460 ms`. Despite moving more data, layer-wise offloading saves 40 ms of waiting.
At 15 ms per generator pass, the total rises to 565 ms and component offloading wins if it fits.

These are illustrative transfer delays. [Measure overlap per block](references/tuning.md#estimate-the-cost)
and compare end-to-end latency before choosing a mode.

## Run the Generator

### OSS NIM Recipe

The [Framework Generator](../../../../nim/cosmos3_serving/configs/generator.py#L96-L104)
defaults to `none`. Setting only `NIM_OFFLOAD_MODE` leaves that default unchanged.
From the repository root, preview a Nano FP8 video request on GPU 0 with component offloading.

```bash
UV_NO_CONFIG=1 make -C nim -n gen-smoke-e2e RC=cosmos3-oss:local \
  MODEL_ROOT="$HOME/cosmos3-models" VARIANT=nano PRECISION=fp8 CASE=t2v \
  EXTRA_RUN_DOCKER_ARGS='-e COSMOS3_MEMORY__OFFLOAD_MODE=model'
```

Check the printed Docker command for `-e COSMOS3_MEMORY__OFFLOAD_MODE=model`.
The preview needs Make and a checkout. It starts no container and downloads no weights.
For a real run, follow the [serving skill](../../inference/nim-serving/SKILL.md) to check
the host and build the image. With GPU 0 free, remove `-n`. Check `t2v/result.json`
and `t2v/vision.mp4` in the printed output directory. Repeat with `layer` on the same input.

For a [persistent server](../../../../nim/README.md#2-start-the-server), set the example's
precision to `fp8` and add the same `-e` option before the image name. Recreate the container for
each mode. In `docker logs cosmos3-serving`, find `Resolved generator config` and check
`offload_mode=model` or `offload_mode=layer` on the `memory` line.
The [metadata endpoint](../../../../nim/cosmos3_serving/generator/api/app.py#L214-L221)
reports the model and variant. Only the packaged NIM example below uses profile tags.

[Guardrail placement](../../../../nim/docs/generator-optimizations.md#precision-memory-and-vae)
is independent of model weight placement. Keep those settings fixed when comparing modes.
For [Multiview](references/generator.md#multiview-exception), layer mode also enables VAE tiling.

### Packaged Cosmos NIM

Follow the [Generator deployment cookbook](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/deployment.md#launch-generator)
for NGC authentication and a writable cache. With Docker GPU access, an exported `NGC_API_KEY`
and GPU 0 free, run the cookbook profile preflight with the same selectors as the launch below.
For the [edge-guided Transfer example](references/generator.md#run-edge-guided-transfer) with 40 GiB
available VRAM, set `NIM_OFFLOAD_MODE=layer` in both places. Check the timeout guidance before launch.

```bash
set -eu
: "${NGC_API_KEY:?Export your NGC key}"
cache="${LOCAL_NIM_CACHE:-$HOME/.cache/nim/cosmos3}"
mkdir -p "$cache"
docker run -d --name cosmos3-generator --gpus '"device=0"' \
  --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=65536:65536 \
  -p 127.0.0.1:8000:8000 -v "$cache:/opt/nim/.cache" -e NGC_API_KEY \
  -e NIM_MODEL_TYPE=generator -e NIM_MODEL_VARIANT=nano -e NIM_PRECISION=fp8 \
  -e NIM_TAGS_SELECTOR=text_guard_offload=resident,video_guard_offload=resident \
  -e NIM_PERF_PROFILE=latency -e NIM_OFFLOAD_MODE=model nvcr.io/nim/nvidia/cosmos3:2.2.0
```

Wait for HTTP 200 from `/v1/health/ready`. Run the [packaged NIM profile inspector and request client](references/generator.md#test-a-packaged-nim).
Confirm the requested `offload` mode and check that `text_guard_offload` and `video_guard_offload`
both report `resident`. If no profile matches, check host memory limits
and free VRAM before changing precision. Stop and remove your test container before reusing its name.

### vLLM-Omni

Use the [Nano setup guide](https://github.com/vllm-project/vllm-omni/blob/main/recipes/cosmos3/Cosmos3-Nano.md)
for CUDA, checkpoint access and guardrails. Expose one GPU. The default model ID demonstrates the
policy. Set `CHECKPOINT` to an equivalent FP8 checkpoint to compare against FP8 NIM.

```bash
vllm serve "${CHECKPOINT:-nvidia/Cosmos3-Nano}" --omni --host 127.0.0.1 --port 8000 \
  --init-timeout 1800 --enable-cpu-offload \
  --disable-multithread-weight-load --num-weight-load-threads 1
```

For layer-wise offloading, replace `--enable-cpu-offload` with `--enable-layerwise-offload`.
The single loading thread matches NIM checkpoint startup. It does not control per-step prefetch.
Wait for HTTP 200 from `/health`, then run the [matching video request](references/generator.md#compare-the-same-video-request)
or use the Nano guide's image example.
Check [deployment constraints](references/generator.md#reproduce-the-weight-policy-in-vllm-omni) before combining optimizations.

## Standalone Reasoner

The [Framework Reasoner](../../../../nim/docs/reasoner-optimizations.md#prefill-batching-and-memory)
and packaged Reasoner NIM serve chat separately. Neither exposes the Generator weight offload
setting. Omit both Generator selectors.
In direct vLLM, try prefetch for selected layers or UVA for a per-GPU host weight budget.
Use the [vLLM launch examples](references/reasoner.md) and measure prefill and decode separately.

## Verify performance and correctness

1. Check the Framework startup log, packaged NIM profile or [engine log](references/tuning.md#verify-the-result). In a trace, look for
   a reasoner load followed by a generator load, or block copies in both phases. Measure compute-stream waits.
2. Compare feasible modes sequentially on the same GPU. Keep request, seed, precision and compilation fixed.
   Exclude one warmup. Report median and range over three runs, peak VRAM and peak host memory.
3. Compare raw output hashes. If they differ, measure numerical error and check task quality.
   For Transfer, inspect adherence to the conditioning input. [Diagnose regressions](references/tuning.md#verify-the-result).

## Adapt to another architecture

Trace one request and mark modules that run once versus every step. A text encoder followed by a
repeated denoiser is a good component boundary. If two modules alternate every step, swapping them
repeatedly loses that advantage. For a denoiser that cannot fit, identify ordered blocks and measure
whether each block can hide its successor's copy. [Check shared tensors and skipped blocks](references/tuning.md#adapt-to-a-new-checkpoint-or-pipeline).

## Optional CPU checks

Run the relevant block from the skill directory with Python 3.10+ and writable output space.
The [planner](scripts/plan.py) prints launch options without downloading weights or querying an image.

### Generator comparison

```bash
set -eu
mkdir -p outputs
for mode in none model layer; do
  python3 scripts/plan.py generator "$mode" > "outputs/$mode.json"
done
```

Use `oss_generator` for the Framework container and `nim_generator` for the packaged image.
For direct Omni, expect no offload flags for `none` and exactly one mode for each other file.
Pass the `omni_kwargs` object as keyword arguments to Omni. The report itself is not an engine config.

### Reasoner comparison

```bash
set -eu
mkdir -p outputs
python3 scripts/plan.py nim-reasoner > outputs/reasoner.json
python3 scripts/plan.py vllm --layers 16 --group 8 --count 2 --ahead 1 > outputs/prefetch.json
```

Expect no NIM offload flags. The standalone example selects indices 6, 7, 14 and 15 in a hypothetical
16-module sequence. Supply the actual number of eligible modules for your model.

## References and related skills

- [DiT caching](../dit-caching/SKILL.md) can change how often the Generator runs a full pass.
  Hold caching fixed while comparing offload modes.
- [Native Cosmos Framework offload](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/docs/inference.md#component-cpu-offloading)
  has separate text-prefill restrictions and requires `--no-use-cuda-graphs`.
- Use [Cosmos3 inference](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cosmos3-inference/SKILL.md) for native workflows and
  [quantization](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cosmos3-quantization/SKILL.md) when changing precision is acceptable.
