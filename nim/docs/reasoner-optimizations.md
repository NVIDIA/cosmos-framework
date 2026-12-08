# Reasoner optimizations

A video request passes through decoding and frame sampling, visual encoding, prompt processing (prefill), and generation of the answer (decode). To change how much video context the language model processes, start with **video-token pruning**. To change how the answer tokens are produced, start with **speculative decoding**. A streaming frame session has its own memory and scheduling settings.

Set the variables below at container startup, before the image name in `docker run`. The startup log prints `Resolved reasoner config` followed by the launch plan. [Start a Reasoner](../README.md#2-start-the-server) · [Reasoner settings](../cosmos3_serving/configs/reasoner.py) · [Engine argument mapping](../cosmos3_serving/commands/vllm_startup.py)

## Video-token pruning with VidCom2 or EVS

| Environment variable | Usable values | Default |
| --- | --- | --- |
| `COSMOS3_MULTIMODAL__VIDEO_PRUNING_RATE` | Decimal from `0` inclusive to `1` exclusive | `0.6` |
| `COSMOS3_MULTIMODAL__VIDEO_PRUNING_METHOD` | `vidcom2`, `evs` | `vidcom2` |

The rate is the fraction of **video tokens to remove**. At `0.6`, VidCom2 targets roughly 40% retention. For 1,000 visual tokens that means about 400 reach the language model, subject to rounding and a minimum of one retained token per temporal slice. VidCom2 assigns more of that budget to visually distinctive content. EVS scores changes between adjacent temporal slices and keeps at least one full slice's worth of tokens. A higher rate gives the language model fewer visual details to work with. Check that the answers still capture events relevant to your application. [VidCom2 implementation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/multimodal/video_prune/vidcom2.py) · [EVS implementation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/multimodal/video_prune/evs.py)

Set the rate to `0` for full visual context. The serving layer then clears the method. At the other boundary, `1.0` passes the serving wrapper's validation but fails the pinned engine's validation at startup. Frame sampling is separate: the request's `media_io_kwargs.video.fps` controls how many frames per second are sampled **before** token pruning. [Serving resolver](../cosmos3_serving/configs/reasoner.py) · [Pinned vLLM validation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/multimodal.py) · [Video request](../examples/reasoner.py)

### Try two pruning rates

From `nim/`, build the image once with `make build`, then run the same `video_caption` case twice against that image. Each invocation starts a fresh container and writes to its own directory. The smoke target enables streaming in both runs. To reproduce a deployment that serves ordinary video requests only, use the [persistent launch](../README.md#2-start-the-server) for both instead.

```bash
UV_NO_CONFIG=1 make reasoner-smoke-e2e RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" REASONER_CASE=video_caption \
    TEST_OUTPUT_ROOT=examples/outputs/vidcom-default
UV_NO_CONFIG=1 make reasoner-smoke-e2e RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" REASONER_CASE=video_caption \
    TEST_OUTPUT_ROOT=examples/outputs/unpruned \
    EXTRA_RUN_DOCKER_ARGS='-e COSMOS3_MULTIMODAL__VIDEO_PRUNING_RATE=0'
```

Open `reasoner_video_caption/response.txt` under each output root and compare the description against the clip. Each `result.json` includes the client-observed request duration and usage when returned by the server. That duration includes generating the answer. Measure time to first token separately with a streaming response if prompt latency is the question. On a persistent server, check the `multimodal` line in `docker logs cosmos3-serving` for the effective rate and method.

## Speculative decoding

DFlash uses a draft checkpoint to propose tokens that the target model verifies. N-gram speculation finds candidate continuations in the prompt. How much work either saves depends on how often the target accepts the proposals and how many tokens the request generates.

| Environment variable | Valid values and default | Effect |
| --- | --- | --- |
| `COSMOS3_SPECULATIVE__METHOD` | `dflash` (default), `ngram`, `none` | Select the drafting method. Use `none` for target-only decoding. |
| `COSMOS3_SPECULATIVE__NUM_SPECULATIVE_TOKENS` | Integer ≥ 1. DFlash defaults to `7`, n-gram to `3`. | Maximum draft length per speculative step. |
| `COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH` | Absolute directory inside the container. Default is the variant's draft under the model workspace. | Use a compatible local draft with DFlash. The downloader supplies drafts for Edge, Nano, and Super. |
| `COSMOS3_SPECULATIVE__PROMPT_LOOKUP_MIN`, `COSMOS3_SPECULATIVE__PROMPT_LOOKUP_MAX` | Positive n-gram lengths, minimum ≤ maximum. Defaults `2` and `5`. | Set the range of prompt matches for n-gram proposals. |
| `COSMOS3_SPECULATIVE__CONFIG` | JSON object, unset by default | Extra vLLM speculation parameters. `method` and `model` are reserved. An active method is required. |

The launch plan expresses the public `ngram` setting as vLLM's `ngram_gpu`. Check the draft path and its mounted files first if DFlash fails during startup. [Speculation mapping](../cosmos3_serving/commands/vllm_startup.py) · [Draft checkpoint layout](../cosmos3_serving/model/profile_contract.py)

## Prefill, batching, and memory

`COSMOS3_ACCELERATION__OPTIMIZATION_PRESET` is optional. Its two presets set starting values for different latency goals. Explicit settings override preset values, subject to runtime constraints. The bundles themselves have no performance qualification in this export. [Preset definitions and precedence](../cosmos3_serving/model/optimization_presets.py)

| Preset | Which settings it fills in |
| --- | --- |
| `TTFT` (time to first token) | Disables speculation. Sets a batch budget of 32,768 tokens at ≥70 GiB usable GPU memory or 16,384 below. The unchunked multimodal minimum still applies. |
| `TPOT` (time per output token) | Selects DFlash, allows chunked multimodal input, and starts at a 4,096-token batch budget. |
| Either preset with tensor parallelism > 1 | Sets multimodal encoder parallelism to `data` to distribute media across ranks. |

| Environment variable | Values and defaults | Effect |
| --- | --- | --- |
| `COSMOS3_CORE__PRECISION` | `bf16`, `fp8`, `nvfp4`. When unset, selection follows GPU compute capability. | Match the downloaded checkpoint. Edge supplies BF16 and FP8. Nano and Super also supply NVFP4. Explicitly select a precision available for the variant. |
| `COSMOS3_CORE__NUM_GPUS` | `1` by default. Super BF16 also accepts `2`. | Sets tensor parallel size. Expose both GPUs to Docker for a two-GPU run. |
| `COSMOS3_BATCHING__MAX_MODEL_LEN` | `-1` (auto, default) or positive integer | Caps the context length. |
| `COSMOS3_BATCHING__MAX_NUM_SEQS` | Integer ≥ 1. The default depends on the device. | Maximum sequences scheduled together. More concurrent work needs KV-cache capacity. |
| `COSMOS3_BATCHING__MAX_NUM_BATCHED_TOKENS` | Integer ≥ 1, subject to the multimodal minimum | Scheduler token budget per iteration. With `COSMOS3_MULTIMODAL__DISABLE_CHUNKED_MM_INPUT=true` (default), minimum 16,384 for Nano/Super and 24,300 for Edge. |
| `COSMOS3_BATCHING__ENABLE_CHUNKED_PREFILL`, `COSMOS3_BATCHING__ENABLE_PREFIX_CACHING` | Booleans, both default `true` | Split long prefills across scheduler iterations and reuse matching prompt prefixes, respectively. |
| `COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION` | Fraction > 0 and ≤ 1, automatic when unset | Explicit vLLM share per GPU. Automatic sizing accounts for available pool, CUDA contexts, `GPU_MEMORY_HEADROOM_GIB` (≥ 0, default `1.0`) and `VIDEO_DECODER_MEMORY_GIB` (≥ 0 per API server, default `0.0`), both in the same `COSMOS3_MEMORY__` group. An explicit share replaces this calculation. |
| `COSMOS3_ACCELERATION__KV_CACHE_DTYPE` | `bfloat16`, `fp8`, or leave unset | Controls storage of attention keys and values. The automatic path accounts for precision, GPU, and speculation. It chooses BF16 with streaming and with DFlash outside SM90. |
| `COSMOS3_ACCELERATION__ATTENTION_BACKEND` | vLLM backend name or unset | The resolver selects `FLASH_ATTN` for FP8 on SM90 and `FLASHINFER` for FP8 elsewhere. Other cases may defer to vLLM. |
| `COSMOS3_ACCELERATION__LINEAR_BACKEND` | `auto`, `cutlass`, `flashinfer_cutlass`, `flashinfer_cutedsl`, `torch` | Defaults to `torch`, except for NVFP4 on GPUs outside compute capability 10.x (including RTX PRO 6000 Blackwell), where it defaults to `auto`. |
| `COSMOS3_ACCELERATION__COMPILATION_CONFIG` | vLLM compilation JSON object, default varies with device | Controls compilation and CUDA graphs. The resolver adjusts encoder graph capture for streaming, GPU memory, and precision. Inspect the resolved object before overriding it. |

On one L20, automatic sizing reserves memory for video. With DFlash, vLLM is capped at 80% for Edge BF16, Edge FP8 and Nano FP8. With speculation disabled, the cap is 80% for Edge BF16 and 70% for Edge FP8.

[Batch and memory resolution](../cosmos3_serving/configs/reasoner.py) · [Supported cores and precisions](../cosmos3_serving/model/profile_contract.py)

## Video decoding, streaming, and Dynamo

The default video loader is `pynvvc`. H.264, HEVC, and MPEG-4 Part 2 use NVIDIA hardware decoding (NVDEC). VP8, VP9, and AV1 use the CPU decoder path. If an H.264 input fails to decode, check that Docker exposes the GPU and its video driver libraries. The image sets `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video`. [Decoder implementation and codec routing](../patches/vllm/pynvvc_backend.py)

| Environment variable | Values and defaults | Effect |
| --- | --- | --- |
| `COSMOS3_MULTIMODAL__MEDIA_IO_KWARGS` | JSON object. Default `{"video":{"video_backend":"pynvvc"}}`. | Sets server-wide media loader options. For a single video, set its sampling rate in the request, for example `"media_io_kwargs":{"video":{"fps":4}}`. |
| `COSMOS3_NVDEC_PEAK_DECODERS` | Positive integer, default `8` | Caps concurrent hardware decodes per process. The effective cap also respects the detected decoder count. |
| `COSMOS3_DISABLE_HW_DECODING` | Boolean, default `false` | When enabled, rejects inputs that require NVDEC. To inspect codec and decoder selection on a request, set `COSMOS3_VERBOSE_VIDEO_LOG=1`. |
| `COSMOS3_VIDEO_PERF_LOG` | Boolean, off by default | Set to `1` for decoder-stage timings in the logs. |
| `COSMOS3_STREAMING__ENABLED` | Boolean, default `false` | Adds persistent frame sessions. It disables async scheduling and the multimodal preprocessing cache, and uses one API server process. Ordinary token streaming for a chat response is available independently. |
| `COSMOS3_STREAMING__MAX_SESSIONS`, `COSMOS3_STREAMING__MAX_VIDEO_SEGMENTS` | Integers ≥ 1, defaults `2` and `8` when enabled | Bound concurrent sessions and retained video segments. The resolver reserves an image limit of at least twice their product. |
| `COSMOS3_SERVER__API_SERVER_COUNT` | Integer 1–16, default `1` | Adds API processes in front of one engine. Each has its own decoders. Streaming and Dynamo worker mode both require `1`. |
| `COSMOS3_DYNAMO__WORKER` | Boolean, default `false` | Launches a Dynamo frontend and worker. `COSMOS3_DYNAMO__DISCOVERY_BACKEND` defaults to `file` when active. Use the typed Reasoner settings for shared engine arguments. |

[Frame session examples](../examples/README.md#reasoner) · [Dynamo launch mapping](../cosmos3_serving/commands/dynamo_worker_startup.py) · [Where to modify the serving code](code-structure.md)
