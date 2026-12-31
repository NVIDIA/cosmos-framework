---
name: session-affinity
description: >-
  Use when repeated questions about one video, image or document reach different
  replicas. Route related requests to one worker, choose a session key and TTL,
  put shared media first and verify prefix cache hits. Covers sticky routing with
  NVIDIA Dynamo, X-Dynamo-Session-ID and --router-session-affinity-ttl-secs.
  The two-worker example uses the OSS Cosmos3 Reasoner image.
license: OpenMDW-1.1
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Session affinity for multimodal serving

When several replicas of a vision-language model sit behind one router, each
replica keeps its own caches. A round-robin router sends twenty questions
about one video to up to twenty replicas, and each one fetches, decodes,
encodes and prefills the same video again. Session affinity binds a client
label to the replica that served it first, so later requests with the same
label meet a warm cache.

Example: two Cosmos3 Nano Reasoner workers behind a Dynamo frontend, four
questions about the bundled `assets/video_caption.mp4`. With a stable
`X-Dynamo-Session-ID` all four land on one worker and its prefix-cache hit
counter rises; without the header round robin alternates between the workers.

## When to use this skill

- You serve a vision-language (or any long-context) model with two or more
  replicas behind a router, and requests repeat an expensive input: several
  questions per video, multi-turn chat over one image, agents re-reading one
  document.
- You want to know whether affinity will help a workload before deploying it,
  how to pick the session key, or why a deployment shows no gain.
- You want a runnable reference: the Cosmos3 Reasoner NIM with Dynamo
  (Variant 1, Docker on one GPU; Variant 2, the cookbook's Kubernetes manifest).
- Not for: a single replica (nothing to route), deploying one NIM
  ([cosmos3-inference-nim](https://github.com/NVIDIA/cosmos/tree/main/skills/cosmos3-inference-nim)), reducing tokens per video
  (video-token pruning), or splitting prefill and decode across workers.

## Read this first

1. **Affinity only helps when requests repeat something expensive.** Before
   enabling it, count how many requests share the same media item within a few
   minutes. One request per video gains nothing (Decision table below).
2. **Key the session by the shared input, not by the user.** For video Q&A the
   session ID is the video (e.g. `<dataset>:<file name>`), so every question
   about that video meets the same caches, whoever asks it.
3. **Put the shared part first in the prompt.** A prefix cache reuses only
   identical *leading* tokens. Video-then-question shares the video's tokens
   across questions; question-then-video shares almost nothing.
4. **Header plus TTL.** In Dynamo, affinity needs both the frontend option
   `--router-session-affinity-ttl-secs <N>` and the request header
   `X-Dynamo-Session-ID`. The header alone does nothing; the TTL alone has
   nothing to bind.
5. **Verify from the workers, not the client.** Client latency is noisy on a
   handful of requests. The proof is which worker's request counter moved and
   whether its prefix-cache hits rose (Verify the output).
6. **Use one OSS image for all three containers.** The frontend and workers
   must speak the same Dynamo protocol. The example uses Nano Reasoner FP8
   and two 30 GiB workers on one idle GPU with at least 72,300 MiB. This
   leaves at least 15% for CUDA and the system.

## How it works

1. **What a replica caches.** A vLLM-based worker keeps (a) a multimodal
   processor cache: the decoded and preprocessed video, keyed by a hash of its
   content, and (b) a prefix cache: attention KV blocks for token sequences it
   has already prefilled. Both are per replica. Neither is shared across GPUs.
2. **What round robin does.** Each request goes to the next replica. With `R`
   replicas and `Q` questions per video, a video is prepared and prefilled up
   to `min(R, Q)` times instead of once.
3. **What affinity changes.** The first request with a new session ID is
   routed normally (round robin here), and the router records
   `session → replica`. Later requests with that ID go to the same replica
   (`hard` mode, Dynamo's default) or prefer it (`soft` mode, a policy may
   override). A binding unused for the TTL expires. Bindings are router-local
   state: a router restart forgets them; multiple frontend replicas sync them
   on a best-effort basis.
4. **Where the gain comes from.** Skipping video preparation (processor cache)
   helps regardless of prompt order. Skipping prefill of the video tokens
   (prefix cache) needs the video at the start of the prompt.

## Decision table

Measured figures come from the public Dynamo recipe for Cosmos3 Nano Reasoner:
8× H200, one FP8 replica per GPU, Cosmos3 NIM 2.1.0, AIPerf, 200 synthetic
30-second videos × 20 questions, 128 output tokens, one run per cell. The
question-before-video run is the
[first recipe version](https://github.com/ai-dynamo/dynamo/blob/4e2a36a1c4/recipes/cosmos3-nano-reasoner/perf/README.md);
the video-before-question rerun is the
[current one](https://github.com/ai-dynamo/dynamo/blob/c16c23550f/recipes/cosmos3-nano-reasoner/perf/README.md).

| Workload property                          | Expectation                                                                                          | Evidence                                                                                                                              |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Many questions per video, several replicas | Large gain in throughput and TTFT                                                                    | c16: 21.39 → 37.68 req/s (+76%), TTFT p50 303 → 62 ms; c1: TTFT p95 519 → 87 ms (question-first run)                                  |
| Same, video placed before the question     | Further gain from prefix reuse, for both routings                                                    | c16: 24.15 RR / 43.93 affinity req/s, +13% / +17% vs question-first (video-first rerun)                                               |
| One request per video                      | No gain; routing behaves like round robin                                                            | No repeated input to reuse (reasoned, not measured)                                                                                   |
| One replica                                | No effect                                                                                            | Nothing to route                                                                                                                      |
| A few very hot sessions                    | Load imbalance: a hot replica queues while others idle                                               | Hard mode always returns to the bound replica (Dynamo router docs); consider `soft` mode with a load-aware router — *unverified here* |
| TTL much longer than cache residency       | Pinned without benefit                                                                               | The binding does not know whether the replica evicted the entry (reasoned)                                                            |
| Worker restarts or scale-out               | Sessions rebind on the next request after their worker disappears; new workers get only new sessions | Dynamo router docs                                                                                                                    |

Recommended starting TTL: 300 s (the value both recipes use). Measure your
own revisit interval: the TTL should cover the gap between questions about
one item, not the whole day.

## Apply it to your own model

The router does not care which model serves the request. For any Dynamo
deployment:

1. **Frontend**: add `--router-session-affinity-ttl-secs 300` (or
   `DYN_ROUTER_SESSION_AFFINITY_TTL_SECS=300`) to `python -m dynamo.frontend`.
   It works with `--router-mode round-robin`, `random` and `kv`. With
   `--router-mode kv` the router already prefers replicas holding a prefix;
   affinity adds stickiness for inputs whose cached form the KV router cannot
   see (the processor cache). Combining them is *unverified here*.
2. **Engine**: keep prefix caching on (vLLM's default) and give the
   multimodal processor cache room for your working set (vLLM
   `--mm-processor-cache-gb`). Affinity routes to a cache; it cannot help if
   the cache is too small to keep the item until the next question.
3. **Client**: send `X-Dynamo-Session-ID: <stable id of the shared input>` on
   every request about that input, and order message content
   media-first: `[{"type": "video_url", ...}, {"type": "text", ...}]`.
   Reference the same bytes or the same URL each time; the processor cache key
   is derived from the media content or its UUID.
4. **Identical replicas**: every replica behind one model name must publish
   the same model card (same checkpoint, tokenizer and context length). Pin
   the context length with `COSMOS3_BATCHING__MAX_MODEL_LEN` in the OSS image
   or `--max-model-len` in vLLM.
5. **Proxies** must forward `X-Dynamo-Session-ID` to the frontend.
6. **Measure**: compare round robin and affinity on the same replica count and
   the same request file, one deployment at a time, and check per-worker
   metrics as in Verify the output.

## Variant 1 — OSS Cosmos3 Reasoner, Docker, two workers on one GPU

In production each replica normally has its own GPU. This example shares one
GPU. Run the commands from this skill’s directory on a dedicated Linux host
with Docker, Buildx, Make, NVIDIA Container Toolkit, Python 3 and curl.
Reserve host ports 8000 and 18300–18301 on a trusted network.

1. **Build the [OSS image](../../../../nim/README.md#1-build-the-image).**
   Set `FRAMEWORK_ROOT` to the Framework checkout (in the evaluator, `/app/repo`).
   The public base image and Nano checkpoints support guest access.
   If you already built the same checkout, set `OSS_IMAGE` to its local tag
   and skip the build.

   ```bash
   export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-$(git rev-parse --show-toplevel)}"
   export OSS_IMAGE="${OSS_IMAGE:-cosmos3-oss:local}"
   make -C "$FRAMEWORK_ROOT/nim" build IMAGE="$OSS_IMAGE"
   ```

2. **Launch the frontend and workers.** The script checks the GPU and pins
   all three containers to the printed image ID. It starts the workers one
   at a time behind a shared frontend. The first downloads missing weights
   to `$MODEL_ROOT/cosmos3-sa` on the Docker host. The second reuses them.
   Allow 50 GB for the cache. An existing cache must be writable by uid 1000.

   ```bash
   MODEL_ROOT="/tmp/cosmos3-sa-models-$(id -u)" bash scripts/launch_local.sh
   ```

   Wait for `frontend lists 2 generate instance(s)` and `READY:`. Record the
   tag, image ID and worker startup times. On failure, save the logs with
   the printed `STATE_FILE=... bash scripts/teardown_local.sh` command (or
   `bash scripts/teardown_local.sh` for the latest active launch) before
   retrying. Launch preserves the previous `latest` record until it creates a
   resource, and teardown only removes containers and the discovery volume
   created and labeled by the recorded launch. If another deployment uses a
   name, leave it running and choose a different host.

3. **Run the check.** Four questions with a stable session ID, then the same
   four without the header:

   ```bash
   python3 scripts/session_affinity_check.py \
     --frontend http://localhost:8000 \
     --worker-metrics http://localhost:18300/metrics http://localhost:18301/metrics \
     --video assets/video_caption.mp4 \
     --output outputs/session_affinity_report.json
   ```

   It exits 0 when every request with the header went to one worker and the
   requests without it reached both. Per request it prints the worker index,
   the latency and the prefix-cache hit/query tokens.

4. **Tear down** (saves each container's log before removing it):

   ```bash
   bash scripts/teardown_local.sh outputs/logs
   ```

## Variant 2 — Kubernetes with the Dynamo operator

Reference: [`../../cookbooks/cosmos3/nim/dynamo/dynamo_deployment.md`](../../cookbooks/cosmos3/nim/dynamo/dynamo_deployment.md)
and its manifest [`reasoner.yaml`](../../cookbooks/cosmos3/nim/dynamo/reasoner.yaml).

The cookbook's regular Dynamo manifest already starts the frontend with
`--router-mode round-robin --router-session-affinity-ttl-secs 300` and two Nano
FP8 workers, one per GPU. Follow that page for the cache, the model download
and the deployment; then send the `X-Dynamo-Session-ID` header from your
client. To compare, deploy a copy without the TTL option, one at a time on the
same GPUs. This skill's eval does not cover Kubernetes: treat this variant as
documented by the cookbook, *unverified by this skill*.

## Verify the output

- **Routing**: in `outputs/session_affinity_report.json`,
  `verdict.sticky` is `true` (all `with_session_id` requests have the same
  `worker`) and `verdict.spread` is `true` (`without_session_id` requests hit
  both workers).
- **Cache reuse**: each phase sends its own system-prompt tag, unique per run,
  ahead of the video, so neither phase can reuse the other's or an earlier
  run's prefix cache. In `with_session_id`, `prefix_hit_tokens` is near zero
  for the first request and covers most of the video's tokens for the next
  three, all on one worker. In `without_session_id`, round robin sends the
  first request to each worker cold: two misses, then hits.
- **Latency** includes video preparation and warm-up. Judge the check by
  routing and prefix-cache hits. Measure throughput separately.
- **Answers**: every `answer` is non-empty text about the video. The check
  does not grade answer quality.
- **Where the counters come from**: each worker's Dynamo system port
  (`DYN_SYSTEM_PORT`, here `:18300/metrics` and `:18301/metrics`):
  `vllm:request_success_total`, `vllm:prefix_cache_queries_total`,
  `vllm:prefix_cache_hits_total`. The frontend’s metrics alone cannot show
  which worker served a request.

## Things not obvious from the docs

- **Pin the same context length on both replicas.** Workers that size their
  context from free memory can publish different model cards. The frontend
  can then drop the model even while both instances appear in `/health`.
  The launcher sets `COSMOS3_BATCHING__MAX_MODEL_LEN=32768` on both workers
  and checks that `/v1/models` still lists the model after both register.
- Dynamo's affinity binds on the first successful dispatch; there is no
  explicit unbind, only idle expiry.
- The prefix cache works in fixed-size token blocks; the shared prefix must
  cover whole blocks to be reused, so a few leading tokens of difference
  (a timestamp in the system prompt, a per-request ID) defeat it entirely.
- With two workers on one GPU (Variant 1), each worker gets a fixed memory
  share (`COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION` computed from `WORKER_VRAM_GIB`); the
  engine’s automatic sizing would give the first worker almost the whole GPU.
  Start them one after the other, as the script does.
- Round robin still benefits from caches when replicas see each item several
  times; affinity widens the gap as the replica count grows.

## Reference files

| File                                                                                  | Owns                                                                              |
| ------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| [`scripts/launch_local.sh`](scripts/launch_local.sh)                                  | OSS image and cache checks, discovery volume, frontend, two workers and readiness |
| [`scripts/session_affinity_check.py`](scripts/session_affinity_check.py)              | The with/without-header comparison and the JSON report (standard library only)    |
| [`scripts/teardown_local.sh`](scripts/teardown_local.sh)                              | Log capture and container removal                                                 |
| [`assets/video_caption.mp4`](assets/video_caption.mp4)                                | 147 KB sample clip (copy of the Reasoner cookbook's `video_caption.mp4`)          |
| [`../../cookbooks/cosmos3/nim/dynamo/`](../../cookbooks/cosmos3/nim/dynamo/README.md) | The NIM's Dynamo deployment guides and manifests                                  |

## Related skills

| Skill                                                                                                                        | When to use                                   |
| ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| [cosmos3-inference-nim](https://github.com/NVIDIA/cosmos/tree/main/skills/cosmos3-inference-nim) (NVIDIA/cosmos)             | One NIM without a router; NIM troubleshooting |
| [cosmos3-inference-reasoning](https://github.com/NVIDIA/cosmos/tree/main/skills/cosmos3-inference-reasoning) (NVIDIA/cosmos) | Reasoner prompts and request formats          |
| [Cosmos3 skill authoring](../../cosmos3-skill-authoring/SKILL.md)                                                            | Editing this skill's eval case                |
