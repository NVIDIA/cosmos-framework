---
name: cosmos3-optimization-session-affinity
description: >
  Apply session-affinity routing to a multi-replica vision-language model
  deployment so repeated questions about the same video or image reuse one
  replica's multimodal processor cache and prefix (KV) cache. Explains how the
  optimization works, when it pays off and when it does not, how to choose the
  session key and prompt order, and how to verify it from worker metrics; the
  runnable example is the packaged Cosmos3 Reasoner NIM behind a Dynamo frontend
  (two workers on one GPU with Docker, or the cookbook's Kubernetes manifest).
  Use when the user asks to "add session affinity", "make the router sticky",
  "route all questions about one video to the same worker", "why does round
  robin re-process my video on every replica", "set X-Dynamo-Session-ID",
  "--router-session-affinity-ttl-secs", or "speed up repeated video questions
  across replicas". Do not use it to deploy a single NIM without a router
  (cosmos3-inference-nim), to prune video tokens, or to set up disaggregated
  prefill/decode serving.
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
6. **Variant 1 pins**: image `nvcr.io/nim/nvidia/cosmos3:2.2.0` for the
   frontend and both workers (it bundles `ai-dynamo==1.5.0.dev20260902`, whose
   `dynamo.frontend` has the affinity options); Nano Reasoner FP8; one GPU with
   at least 72,300 MiB, i.e. an 80 GB-class GPU (two workers of 30 GiB each
   may take at most 85% of the GPU, the rest stays free for CUDA and the
   system; a 64 GiB GPU is too small); Docker with the NVIDIA container
   toolkit; `curl` and `python3` on the host (the NIM image has no `curl`); `NGC_API_KEY` exported. Do not swap in another frontend
   version: the worker and frontend must speak the same Dynamo runtime.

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
   the context length (`--max-model-len`, or `NIM_MAX_MODEL_LEN` for the NIM)
   rather than letting each engine size it from its own free memory (Things
   not obvious below).
5. **Proxies**: any proxy between client and frontend must forward the header.
   The Cosmos3 NIM worker proxy forwards affinity headers by default
   (`NIM_DYNAMO_PROXY_FORWARDED_REQUEST_HEADERS_LIST` adds others).
6. **Measure**: compare round robin and affinity on the same replica count and
   the same request file, one deployment at a time, and check per-worker
   metrics as in Verify the output.

## Variant 1 — Cosmos3 Reasoner NIM, Docker, two workers on one GPU

Reference: [`../../cookbooks/cosmos3/nim/configuration.md`](../../cookbooks/cosmos3/nim/configuration.md)
("Run NIM as a Dynamo Worker"); scripts in this skill.

Two workers share one GPU to keep the example on a single device; in
production each replica normally has its own GPU. Paths below are relative to
this skill's directory; run every command from it.

1. **Check the host.** Use a dedicated Linux Docker host with the prerequisites
   above and an idle GPU. The example uses host networking. Reserve port 8000
   and ports 18100–18101, 18200–18201 and 18300–18301 on a trusted network.
   Check `docker info` and export `NGC_API_KEY` in the launch environment.

2. **Launch the frontend and workers.** The script logs in to NGC, pulls the
   pinned image and checks the GPU for compute processes and sufficient
   memory. It starts the workers one at a time. Both use the same checkpoint
   in `$LOCAL_NIM_CACHE/cosmos3-sa`. Use a directory on the Docker host with
   at least 50 GB free. The script assigns uid 1000 to the subdirectory it
   creates and checks that the container user can write there.

   ```bash
   LOCAL_NIM_CACHE=/tmp/cosmos3-sa-nim-cache bash scripts/launch_local.sh
   ```

   Success ends with `frontend lists 2 generate instance(s)` and a `READY:`
   line; with a cold model cache the workers were ready after 239 s and 178 s
   on 1x H100 NVL, and after 261 s and 200 s on 1x H100 80 GB. On failure the script prints the failing container's last
   160 log lines; fix the cause, run `bash scripts/teardown_local.sh`, then
   relaunch. Teardown only removes containers and the discovery volume
   labeled by this example. If another deployment already uses a name,
   leave it running and choose a different host.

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
  first request to each worker cold: two misses, then hits. Verified on a
  fresh stack (1x H100 80 GB, NIM 2.2.0), run twice in a row: each run's
  session went to one worker with 0/1712, then 1680/1710, 1680/1709 and
  1680/1715 prefix-hit tokens; without the header the requests alternated
  between the workers with 0/1713, 0/1711, 1680/1710 and 1680/1716. The
  second run showed the same misses as the first.
- **Latency is illustrative, not a benchmark**: the per-worker multimodal
  processor cache (the decoded video) is not reset between phases or runs, so
  only each worker's first request after a launch pays the full video
  preparation together with any one-off warm-up (10.4 s and 9.5 s in the run
  above). Later prefix-cache misses
  took 0.2–0.6 s and hits about 0.1 s. Judge the check by the routing and the
  prefix-cache hits; compare throughput with a benchmark such as the recipe in
  the Decision table.
- **Answers**: every `answer` is non-empty text about the video. The check
  does not grade answer quality.
- **Where the counters come from**: each worker's Dynamo system port
  (`DYN_SYSTEM_PORT`, here `:18300/metrics` and `:18301/metrics`):
  `vllm:request_success_total`, `vllm:prefix_cache_queries_total`,
  `vllm:prefix_cache_hits_total`. The NIM's own `/v1/metrics` in worker mode
  does not carry the engine counters, and the frontend's `/metrics` does not
  say which worker served a request.

## Things not obvious from the docs

- **All replicas must publish the same model card.** A worker whose engine
  derives its context length from free KV memory (the NIM's default
  `NIM_MAX_MODEL_LEN=-1`) can publish a different `context_length` than its
  peer. With `ai-dynamo` 1.5.0.dev20260902 the frontend then removes the model:
  `/v1/models` turns empty although `/health` still lists both instances
  (seen in this skill's verification run: 55,376 vs 59,552 tokens on two
  workers with the same memory share). Pin the context length on every
  replica; `scripts/launch_local.sh` sets `NIM_MAX_MODEL_LEN=32768`.
- **A worker's readiness is not its registration.** With file discovery, each
  NIM worker's private frontend sees every worker in the shared directory, so
  the second worker's `/v1/health/ready` turns ready while its engine is still
  loading. Gate on the shared frontend's `/health` instance count instead.
- Dynamo's affinity binds on the first successful dispatch; there is no
  explicit unbind, only idle expiry.
- The prefix cache works in fixed-size token blocks; the shared prefix must
  cover whole blocks to be reused, so a few leading tokens of difference
  (a timestamp in the system prompt, a per-request ID) defeat it entirely.
- With two workers on one GPU (Variant 1), each worker gets a fixed memory
  share (`NIM_GPU_MEMORY_UTILIZATION` computed from `WORKER_VRAM_GIB`); the
  NIM's automatic sizing would give the first worker almost the whole GPU.
  Start them one after the other, as the script does.
- Round robin still benefits from caches when replicas see each item several
  times; affinity widens the gap as the replica count grows.

## Reference files

| File                                                                                  | Owns                                                                                                    |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| [`scripts/launch_local.sh`](scripts/launch_local.sh)                                  | Variant 1 launch: NGC login, pull, cache check, file-discovery volume, frontend, two workers, readiness |
| [`scripts/session_affinity_check.py`](scripts/session_affinity_check.py)              | The with/without-header comparison and the JSON report (standard library only)                          |
| [`scripts/teardown_local.sh`](scripts/teardown_local.sh)                              | Log capture and container removal                                                                       |
| [`assets/video_caption.mp4`](assets/video_caption.mp4)                                | 147 KB sample clip (copy of the Reasoner cookbook's `video_caption.mp4`)                                |
| [`../../cookbooks/cosmos3/nim/dynamo/`](../../cookbooks/cosmos3/nim/dynamo/README.md) | The NIM's Dynamo deployment guides and manifests                                                        |

## Related skills

| Skill                                                                                                                        | When to use                                   |
| ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| [cosmos3-inference-nim](https://github.com/NVIDIA/cosmos/tree/main/skills/cosmos3-inference-nim) (NVIDIA/cosmos)             | One NIM without a router; NIM troubleshooting |
| [cosmos3-inference-reasoning](https://github.com/NVIDIA/cosmos/tree/main/skills/cosmos3-inference-reasoning) (NVIDIA/cosmos) | Reasoner prompts and request formats          |
| [Cosmos3 skill authoring](../../cosmos3-skill-authoring/SKILL.md)                                                            | Editing this skill's eval case                |
