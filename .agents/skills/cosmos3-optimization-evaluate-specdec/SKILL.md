---
name: cosmos3-optimization-evaluate-specdec
description: >-
  Use when measuring or tuning speculative decoding for a Cosmos3 Reasoner or a
  compatible vLLM model. Compare target-only, DFlash and prompt lookup on text,
  images or video; check draft activity, AL, AR, quality, latency and actual
  throughput; audit ModelOpt results or choose a proposal length. Not for training
  a draft, deploying a Generator or tuning diffusion sampling.
license: OpenMDW-1.1
---

# Evaluate and tune speculative decoding

Answer a workload question, not just “what is the acceptance length?” For example, measure the same Edge image caption with and without the stock draft, check the answers and report whether time to first token and total latency support enabling it. A single caption tests plumbing, not a production speedup.

## When to use this skill

The target ordinarily decodes one token per pass. DFlash uses target features to propose several tokens in parallel. The target verifies the block, accepts a prefix and supplies a correction or bonus token. Verification should preserve the target distribution with a compatible sampler; check that the implementation actually does. The extra draft work and memory pay off only if they save enough target passes.

- **Long, decode-bound replies at low batch:** try DFlash. Use an existing compatible draft. If you changed the target and need a new draft, see [train DFlash](../cosmos3-optimization-train-dflash/SKILL.md).
- **Copying, repeated instructions or repeated spans:** try GPU n-gram lookup. It searches the prompt instead of loading learned weights. Little repetition usually means few useful proposals.
- **Short answers, long visual prompts or saturated batching:** start with target-only. Measure prefill, queueing and decode separately before deciding. Never infer a video gain from text.
- **Saved results only:** skip installation and go directly to [audit results](#audit-results). **Running endpoint:** use [existing services](#existing-services). **New comparison:** use the single-GPU path below. For a full container deployment follow [OSS NIM](#oss-nim).

## Read this first

1. Read [runtime mapping](references/runtime-mapping.md) for the chosen launcher and [metrics and decisions](references/metrics-and-decisions.md) before interpreting a run. The latter covers the differences between ModelOpt and vLLM acceptance metrics, how to measure draft cost and when to keep the baseline.
2. Agree on a latency or throughput target, a task quality floor and the load. Record checkpoint identities and all effective settings before changing anything. Match the baseline and candidate except for speculation. Keep cold vs warm runs distinct.
3. Use the [offline example](#audit-results) to test the computations without a server. For live tests require actual successful requests in each arm and manually check quality before accepting any recommendation.

Run each Bash block as a unit from a Framework checkout. The worked examples use Framework `301a6246d3fe9399a5caa7671017ef3ee5d3cc94`. If the skill was delivered separately, replace `s=` with its absolute path. Use a fresh `--out` for each experiment; change `outputs` consistently if the requested artifact root is elsewhere. Put weights and environments outside it. Never share a GPU with training or benchmark a service receiving unrelated requests.

## Prepare a single-GPU comparison

This path uses the **native vLLM wheel with two Framework patches**, not the complete NIM engine. It exercises the public Edge BF16 pair, a single idle H100 80 GB, eager execution and one request at a time. Use a CUDA 13 compatible driver, Linux x86-64, Bash, Python 3.12, Git, uv, `nvidia-smi`, a writable local disk and network access to PyPI and public NGC. Check the GPU allocation, disk quota, shared memory and model license before downloading. Allow room for Python wheels, cache and both checkpoints. No training environment or NGC key is needed.

**Validation scope:** the public Edge pair served all three input types on one H100 and separately on one B200. The H100 checks also exercised the OSS image-caption client, GPU n-gram and separate text requests with two-update Edge and Nano drafts. These checks establish execution, not a speed guarantee. Released NIM, other hardware and other model families require separate tests.

### Install once

Use a **new, dedicated** environment. Unmodified vLLM 0.32.0 lacks the Edge capture remap. Apply [Edge support](../../../nim/patches/vllm/edge-dflash-support.patch) and the [multimodal boundary fix](../../../nim/patches/vllm/dflash-mm-scheduler-boundary.patch) only to this disposable environment. Never apply them twice or to an installed NIM. A failed patch check means stop and verify the revisions. These patches do not establish parity with a [complete serving build](../../../nim/Dockerfile).

```bash
set -euo pipefail
unset PYTHONPATH
w="$HOME/cosmos-specdec"
mkdir -p "$w"
test ! -e "$w/serve"
df -h "$w" /dev/shm
nvidia-smi
uv venv --no-config --python 3.12 "$w/serve"
py="$w/serve/bin/python"
uv pip install --no-config --link-mode copy --python "$py" \
  vllm==0.32.0 transformers==5.19.0 av==19.1.0
site=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for p in edge-dflash-support dflash-mm-scheduler-boundary; do
  patch="$PWD/nim/patches/vllm/$p.patch"
  git -C "$site" apply --check "$patch"
  git -C "$site" apply "$patch"
done
"$py" -c 'import torch, transformers, vllm; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, vllm.__version__, torch.cuda.get_device_name())'
```

Optional: run `"$HOME/cosmos-specdec/serve/bin/python" -B .agents/skills/cosmos3-optimization-evaluate-specdec/eval/test_controls.py` to test [checkpoint, load and reporting guards](eval/test_controls.py) locally without downloading models.

### Fetch the stock pair

The [Framework downloader](../../../nim/scripts/download_checkpoints.py) prepares both [profile artifacts](../../../nim/cosmos3_serving/model/profile_contract.py) from `nim/nvidia/cosmos3` and prints a workspace path. `--with six` supplies a missing transitive SDK import on clean installations. Reusing the same root reuses completed downloads.

```bash
set -euo pipefail
unset PYTHONPATH
w="$HOME/cosmos-specdec"
uv run --no-config --with six --script nim/scripts/download_checkpoints.py \
  --root "$w/models" --model-type reasoner --variant edge --precision bf16
test -s "$w/models/dl/cosmos3_vreasoner-edge-bf16-final-v2/config.json"
test -s "$w/models/dl/cosmos3_vdflash-edge-bf16-v1-export-80000/model.safetensors"
```

**Own checkpoints:** skip the download. Set `target` to the exact local Reasoner and `draft` to the matching two-file deployment export in the comparison block. Verify hashes and [target compatibility](../cosmos3-optimization-train-dflash/references/adapt-target.md), not just the directory names. A training checkpoint is not a draft. A block of eight includes the known token: start with **seven proposals**, not eight. Record the draft depth and feature taps. Do not edit the weights to sweep the proposal count.

Check that the training `target_layer_ids` are strictly increasing and match the export. ModelOpt uses the supplied order, but vLLM captures in decoder order; editing IDs after training cannot fix a misaligned projection. The managed runner checks both checkpoints for quantization metadata and non-BF16 tensors, then verifies the pinned engine's INFO log. Keep INFO logging enabled. Use [existing services](#existing-services) for other precisions.

For Nano, use the matching BF16 Reasoner and Nano draft in a runtime supporting its multimodal positions. For a non-Cosmos model, first verify support in the installed [vLLM models](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/models), auxiliary feature capture, vocabulary, chat template and processor. Start with one text-only target request. Use only supported modalities. If the architecture lacks a compatible speculative path, test prompt lookup or stay target-only; do not force a Cosmos profile. These are adaptation steps, not validated presets.

## Run a pair

On a B200 with the wheel-only install, append `--attention-backend FLASH_ATTN` inside the quoted `--vllm-args` below for both arms. With that setting, three passes over the six mixed prompts completed without request errors or truncation. Both arms failed the JSON ordering check and the thermostat wording differed. This is a useful example of comparable timing with a failed quality check, not a deployment recommendation.

Choose `kind=text`, `image` or `video` for the requested [bundled slice](assets/README.md). Each produces `outputs/<kind>/{none,dflash}.json`, server logs, `summary.json` and `report.md`. For the **OSS first-request smoke** set `kind=smoke`: it uses the image slice and additionally runs the [real OSS NIM client](../../../nim/examples/first_request.sh) after timing on the DFlash server. It needs `curl` and the matching Framework checkout. It writes `outputs/reasoner_image_caption/{request.json,response.json,response.txt,result.json}`. The helper requires a fresh `outputs` directory in this mode. The server is still native vLLM.

```bash
set -euo pipefail
unset PYTHONPATH
kind=text
s=.agents/skills/cosmos3-optimization-evaluate-specdec
w="$HOME/cosmos-specdec"
site=$("$w/serve/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for patch in edge-dflash-support dflash-mm-scheduler-boundary; do
  git -C "$site" apply --reverse --check "$PWD/nim/patches/vllm/$patch.patch"
done
target="$w/models/dl/cosmos3_vreasoner-edge-bf16-final-v2"
draft="$w/models/dl/cosmos3_vdflash-edge-bf16-v1-export-80000"
case "$kind" in
  text|image|video) args=(--modality "$kind" --out "outputs/$kind") ;;
  smoke) args=(--modality image --out outputs --oss-example nim) ;;
  *) exit 2 ;;
esac
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
"$w/serve/bin/python" "$s/scripts/run_pair.py" \
  --model "$target" --draft "$draft" --gpu "${CUDA_VISIBLE_DEVICES:-0}" \
  --length 7 --repeat 3 --warmup 1 --concurrency 1 --max-tokens 1024 \
  --vllm-args='--enforce-eager --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.75 --mm-processor-cache-gb 0' \
  "${args[@]}"
```

Select exactly one allocated GPU. The [runner](scripts/run_pair.py) starts one loopback server at a time, waits for health and `/v1/models`, measures it and tears down only its own process group. It fixes BF16 weights, compute and KV, disables FlashInfer autotuning and prefix caching, and uses greedy sampling with seed 0. The sampler switch alone does **not** disable autotuning. The example also disables the media processor cache. Pass only trusted common server flags. Use `--trust-remote-code` only for an independently reviewed model that requires it.

1. Inspect `none.log` and `dflash.log` for resolved dtype, KV type, target, method, draft and proposal count. For this Edge draft look for capture indices `4, 16, 28, 40, 52` after scaling, **not** twice-scaled values. Confirm actual activity from counters. A running server alone does not prove the draft is being used.
2. Require no request or warmup errors. Inspect the raw streams' recorded answers, token counts and finish reasons and the [quality checks](#validate-and-tune). For `smoke`, also require successful `result.json` and inspect the caption in `response.txt`. The OSS helper uses the same JPEG (checked byte for byte) but a different question; its request is **outside** the measured interval.
3. Use `--prompts /absolute/path/held-out.jsonl` for one prompt or your own set. Omit `--modality` for a mixed workload. Per-modality request counts and latency are available in `summary.json`; shared counter deltas and aggregate throughput belong to the entire window. Rerun isolated slices for per-modality AL and speedup.

### Test concurrent requests

`--concurrency` sets a client limit, not a batch size. Each measured pass must contain at least that many requests. `--repeat` runs separate passes. Prefer many distinct representative requests. To exercise concurrency 8 with the single bundled video, set `kind=video`, replace `--concurrency 1` with `--concurrency 8 --requests-per-pass 32`, and raise `--max-num-seqs 4` to `--max-num-seqs 8` in the block above. Use a fresh output path.

This explicitly cycles the selected prompts in order for **synthetic load only**. Repeated media can hit caches and does not increase quality coverage. Check unique prompt IDs, requests per pass, measured peak client requests in flight and the server scheduler limit. A peak of eight is not proof of eight simultaneous GPU sequences or sustained load. The comparison withholds speedup if a measured pass misses the requested concurrency.

## OSS NIM

For the actual OSS container, use [the serving skill](../cosmos3-serving/SKILL.md) and [host and storage checks](../../../nim/README.md#prerequisites). The following runs the [official smoke test](../../../nim/README.md#run-a-smoke-test) from source on an idle GPU 0. It requires Docker, Buildx, NVIDIA Container Toolkit, Make and a host-visible writable model cache. Building the engine can take much longer than a wheel install. Skip the build line if this revision's image already exists.

```bash
set -euo pipefail
unset PYTHONPATH
BUILDKIT_PROGRESS=plain make -C nim build
uv run --no-config --with six --script nim/scripts/download_checkpoints.py \
  --root "$HOME/cosmos-specdec/models" --model-type reasoner --variant edge --precision bf16
UV_NO_CONFIG=1 make -C nim reasoner-smoke-e2e \
  RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos-specdec/models" \
  VARIANT=edge PRECISION=bf16 GPUS=0 REASONER_CASE=image_caption \
  EXTRA_RUN_DOCKER_ARGS='-e COSMOS3_SPECULATIVE__METHOD=dflash -e COSMOS3_SPECULATIVE__NUM_SPECULATIVE_TOKENS=7' \
  TEST_OUTPUT_ROOT="$PWD/outputs/oss"
```

Require a grounded `reasoner_image_caption/response.txt` in the printed directory. This tests a request and cleans up its temporary service. It is **not** a measurement pair. For a production-like comparison use the [persistent launch](../../../nim/README.md#2-start-the-server) with `runtime=reasoner`, variant `edge` and precision `bf16`. Start with `COSMOS3_SPECULATIVE__METHOD=none`; restart with `dflash` and seven proposals. Hold `COSMOS3_ACCELERATION__KV_CACHE_DTYPE=bfloat16` fixed. For your own draft use a read-only mount and `COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH` **inside** the container. For released NIM use `NIM_SPECULATIVE_METHOD` instead. See [runtime mapping](references/runtime-mapping.md) before switching launchers.

For a controlled pair also set `COSMOS3_ACCELERATION__ENABLE_FLASHINFER_AUTOTUNE=false` in **both** OSS launches. Otherwise the baseline can autotune while DFlash disables it. If comparing defaults intentionally, label this a deployment comparison and do not attribute the whole change to speculation.

### Compare two temporary OSS containers on one GPU

Use this option on the Docker host after building the image and preparing the stock pair above. The block selects one idle GPU, launches each arm in turn, saves its logs and metadata and removes only the container ID it created. It tests the six bundled prompts with a single measured pass. Use a fresh directory and more passes for tuning. For operator-managed services skip to [existing services](#existing-services).

```bash
set -euo pipefail
s=.agents/skills/cosmos3-optimization-evaluate-specdec
models="$HOME/cosmos-specdec/models"
image=cosmos3-oss:local
out="$PWD/outputs/oss-pair"
mkdir -p "$models/home" "$PWD/outputs"
mkdir "$out"
gpu=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=uuid --format=csv,noheader)
test -n "$gpu" && [[ "$gpu" != *$'\n'* ]] || exit 2
digest=$(docker image inspect "$image" --format '{{.Id}}')
cid=
cleanup() {
  if [ -n "$cid" ]; then
    docker logs "$cid" > "$out/$method.log" 2>&1 || true
    docker rm -f "$cid"
    cid=
  fi
}
trap cleanup EXIT
for method in none dflash; do
  cid=$(docker run -d --gpus "device=$gpu" --ipc host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" -e HOME=/models/home \
    -p 127.0.0.1::8000 -v "$models:/models" \
    -e COSMOS3_MODEL_TYPE=reasoner -e COSMOS3_MODEL__WORKSPACE=/models \
    -e COSMOS3_CORE__MODEL_VARIANT=edge -e COSMOS3_CORE__PRECISION=bf16 \
    -e COSMOS3_SPECULATIVE__METHOD="$method" \
    -e COSMOS3_ACCELERATION__ENABLE_FLASHINFER_AUTOTUNE=false \
    -e COSMOS3_ACCELERATION__KV_CACHE_DTYPE=bfloat16 \
    -e COSMOS3_BATCHING__MAX_NUM_SEQS=4 -e COSMOS3_BATCHING__ENABLE_PREFIX_CACHING=false \
    -e COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION=0.80 "$digest")
  url="http://$(docker port "$cid" 8000/tcp)"
  identity=$(python3 - "$method" "$gpu" "$digest" <<'PY'
import json, sys
method, device, image = sys.argv[1:]
info = dict(model="nvidia/cosmos3-edge-reasoner", target="reasoner-edge-bf16-final-v2",
            precision="bf16", compute_dtype="bfloat16", kv="bfloat16", flashinfer_autotune=False,
            hardware=device, runtime=image, tp=1, max_num_seqs=4)
if method == "dflash":
    info["draft"] = "dflash-edge-bf16-v1-export-80000"
    info["draft_precision"] = "bf16"
print(json.dumps(info))
PY
  )
  python3 "$s/scripts/measure.py" --url "$url" --identity "$identity" \
    --method "$method" --length 7 --repeat 1 --out "$out"
  curl -fsS "$url/v1/metadata" > "$out/$method.metadata.json"
  cleanup
  python3 -B - "$s/scripts" "$out/$method.log" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from measure import verify_engine
verify_engine(Path(sys.argv[2]))
PY
done
python3 "$s/scripts/summarize.py" --input "$out/none.json" "$out/dflash.json" --out "$out"
```

The single-H100 OSS check exercised the official image smoke and a mixed pair. Both services exposed a Reasoner chat endpoint; the DFlash arm reported the expected scaled capture indices and positive draft counts. Check the two `speculative:` log entries against the declared identities and compare `batching:`, `acceleration:` and `streaming:` before accepting a ratio. Persistent video sessions are off in this pair, independent of token streaming. Do not combine these measurements with the eager wheel runs.

## Existing services

Use isolated trusted endpoints with OpenAI-compatible streaming chat and final token usage. The client does not take API keys. Do not put credentials in URLs or identities. Obtain the actual model ID from `/v1/models`, check the resolved engine configuration and supply the exact identities yourself. The script checks declared controls; it cannot discover private server settings. Never relabel a default DFlash deployment as a baseline.

For sequential restarts on the same hardware, run this block **once per arm** with `method=none` then `method=dflash` after the operator restarts the service. Change the URL, hardware, runtime digest, model IDs and other example values to match the observed deployment. Use the same fresh directory for this pair only. `--length` records the observed count, it does not reconfigure an endpoint.

```bash
set -euo pipefail
s=.agents/skills/cosmos3-optimization-evaluate-specdec
method=none
url=http://127.0.0.1:8000
curl -fsS "$url/v1/models"
identity='{"model":"nvidia/cosmos3-edge-reasoner","target":"reasoner-edge-bf16-final-v2","precision":"bf16","compute_dtype":"bfloat16","kv":"bfloat16","flashinfer_autotune":false,"max_num_seqs":4,"hardware":"1x H100 80GB","runtime":"cosmos3-oss:local@301a624","tp":1}'
if [ "$method" = dflash ]; then
  identity=${identity%\}}
  identity+=',"draft":"dflash-edge-bf16-v1-export-80000","draft_precision":"bf16"}'
fi
python3 "$s/scripts/measure.py" --url "$url" --identity "$identity" \
  --method "$method" --length 7 --modality text --out outputs/service
if [ "$method" = dflash ]; then
  python3 "$s/scripts/summarize.py" \
    --input outputs/service/none.json outputs/service/dflash.json --out outputs/service
fi
```

With two already running, isolated replicas, pass `--none-url`, `--none-identity`, `--dflash-url`, `--dflash-identity` and `--out` to `run_pair.py` instead of native flags. Use the same GPU model, placement, engine build, parallelism, load and settings. Disclose separate hosts and repeat with assignments swapped. Neither client stops external services.

## Audit results

Python 3.12 standard library only. The [fixture](eval/fixtures/pair.json) tests arithmetic, **not** GPU performance. [Summarize](scripts/summarize.py) also accepts separate real run JSON files from [measure](scripts/measure.py).

```bash
set -euo pipefail
s=.agents/skills/cosmos3-optimization-evaluate-specdec
python3 "$s/scripts/summarize.py" --input "$s/eval/fixtures/pair.json" --out outputs/audit
python3 -B - "$s" <<'PY'
import json
import sys
from pathlib import Path
skill = Path(sys.argv[1])
sys.path.insert(0, str(skill / "scripts"))
from summarize import compare, summarize

data = json.loads(Path("outputs/audit/summary.json").read_text())
r, c = data["runs"], data["comparisons"]
assert (r[1]["al"], r[1]["ar"], c[0]["speedup"]) == (3, 0.5, 2)
assert c[1]["speedup"] is None and "precision" in c[1]["reason"]
assert r[3]["al"] is None and c[2]["regressions"] == ["a"]
assert c[2]["performance_comparable"] and c[2]["quality_status"] == "regression"
assert r[4]["ar"] is None and all(row["draft_ms"] is None for row in r)
runs = json.loads((skill / "eval/fixtures/pair.json").read_text())["runs"]
assert compare(None, 1, runs, r)["speedup"] is None
runs[1]["after"]["engine0"]["drafts"] = 0
assert summarize(runs[1])["counter_status"] == "counter reset"
PY
```

The fixture has six new drafts, 24 proposals and 12 accepted tokens. vLLM **AL = 1 + 12/6 = 3**, **AR = 12/24 = 0.5**. Output throughput increases from 10 to 20 tokens/s. The FP8 candidate is not comparable. The shorter draft misses the expected answer. Missing counters and zero denominators are unavailable, not zero acceptance. Check `comparisons[].comparable` before quoting any ratio: an offline audit can finish successfully while rejecting input pairs.

For existing [ModelOpt SpecDec Bench](https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench) outputs, use a separate audit directory. Set both input paths to directories containing `timing.json` or `acceptance_rate.json`.

```bash
set -euo pipefail
s=.agents/skills/cosmos3-optimization-evaluate-specdec
python3 "$s/scripts/summarize.py" \
  --modelopt "$HOME/bench/none" "$HOME/bench/dflash" --out outputs/modelopt
```

Both dictionaries and appended lists are supported. Check each record's provenance and controls before dividing candidate `Output TPS` by baseline `Output TPS`; the importer does not guess pairs. `Average_AL` already includes emitted target tokens and weights turns differently. Never add one or merge it with the vLLM series. `Request Generation Step Time` is not draft-only time.

## Validate and tune

Check `performance_comparable` (`comparable` is a legacy alias) **and** `quality_status` before quoting a speedup. The first checks measurement controls, not accuracy. Read [quality and numerical divergence](references/metrics-and-decisions.md#distinguish-task-failures-from-speculative-regressions). Use `--strict-quality` on `run_pair.py` or `summarize.py` to exit nonzero after writing the report on failed answer checks or truncation. It cannot grade unlabeled questions.

1. **Correctness first.** Compare final answers and finish reasons to repeated target-only runs. For this smoke check `COSMOS-417`, 65, parseable JSON with `["blue","green","red"]`, and both heating and cooling examples. Inspect the image and several video frames against both captions. Missing objects, hallucinations or reversed actions are failures even when both arms agree. Substring checks are not a quality score. Investigate greedy divergences; with sampling use task metrics across seeds.
2. **Choose the objective.** Output TPS is measured completion tokens divided by wall time, not the sum of per-request rates. Throughput speedup is candidate TPS / baseline TPS. Latency speedup is baseline / candidate. Compare TTFT, TPOT and p50/p95 end-to-end time against the service budget. Streaming chunks include reasoning and may batch tokens; TTFT and TPOT are client estimates. Use a profiler for draft and verification time, and record peak memory separately.
3. **Change one thing.** At fixed concurrency compare the trained cap with shorter supported counts (for example 3, 5, 7 for block 8). Use `--ngram` to add prompt lookup after DFlash. Default lookup length is 3 with matching spans 2–5. Check each configuration actually ran. Then increase `--concurrency` to production load with enough distinct prompts and a matching scheduler limit. Test other precisions as separate pairs. Do not compare a quantized candidate to a BF16 baseline.
4. **Decide.** Report the exact pair, runtime, load, repeats, errors, quality, counter source, absolute values, ratios and missing evidence. Repeat independent pairs in alternating order using `measure.py`; the managed runner always starts target-only first. Pass-to-pass sample deviation is descriptive, not a confidence interval. If the gain is within noise or quality regresses, keep the known-good configuration. See [decision rules](references/metrics-and-decisions.md#attribute-cost-then-choose).

## Troubleshoot

- **FlashInfer warmup fails before the first request:** on a B200 the baseline tried to compile kernels even with autotuning off. Missing `nvcc` or `ninja`, incompatible CUDA headers and `cannot find -lcudart` are build errors, not evidence of a bad draft. For a native smoke test add `--attention-backend FLASH_ATTN` inside `--vllm-args` for **both** arms. If production requires FlashInfer, provision matching build tools, headers and runtime libraries and rerun the pair on that backend.
- **`Model does not support EAGLE3 interface` on Edge:** an unpatched 0.32.0 wheel can serve the baseline but fail when DFlash loads. The native example uses `git apply --reverse --check` to confirm both patches without changing files. Check the selected interpreter and rebuild the disposable environment if necessary. Never reverse a patch or patch a NIM container in place.
- **DFlash fails at startup with FP8 KV on Ada or RTX Blackwell:** use BF16 KV in both arms. Set `COSMOS3_ACCELERATION__KV_CACHE_DTYPE=bfloat16` (OSS NIM), `NIM_KV_CACHE_DTYPE=bfloat16` (released NIM) or `--kv-cache-dtype bfloat16` (pinned native vLLM). Verify the resolved cache dtype. This does not require changing FP8 target weights. See [runtime guidance](references/runtime-mapping.md).
- **Readiness or CUDA failure:** check the first failure in the method log, free GPU memory, driver, shared memory and local weight paths. `--start-timeout` defaults to 900 seconds; increase only for an otherwise healthy cold load. For OOM reduce the shared context or scheduler limits in both arms, still allowing expanded visual tokens plus generation.
- **HTTP error, missing final answer or truncation:** inspect raw errors and server logs. Check support for the template, streaming usage, clip decoder and context budget. Increase `--max-tokens` consistently if reasoning consumes the answer budget. Never drop failed requests to make a pair look faster.
- **Unavailable or unexpectedly low AL:** check method, draft identity, Edge remap, metrics route, engine labels and isolated traffic. Counter resets, delayed publication or changing workers invalidate a window. Rerun a longer slice after resolving the cause. Do not estimate acceptance from tokens per second.
- **Good AL but little gain:** inspect time in media, prefill, queueing, draft and verification. A shallower draft can lose acceptance without a meaningful speed benefit. First try shorter proposals or target-only; retrain only after ruling out runtime and workload mismatches.
