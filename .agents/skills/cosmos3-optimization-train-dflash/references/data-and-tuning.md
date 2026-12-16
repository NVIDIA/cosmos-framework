# Prepare target completions and tune for acceptance

Skill notes for Step 2 of the [Edge and Nano recipes](recipe-deltas.md). Skip generation for the bundled smoke. For a real draft, **match the deployed target's distribution**, not just the subject matter. Record the target revision, chat template, thinking mode, sampling parameters, any assistant prefix, media preprocessing and prompt source with each dataset version.

## Make a representative split

1. Collect licensed, privacy-reviewed prompts and local media. Cover the languages, multi-turn patterns, answer lengths, image sizes and video durations expected in service. Strip existing answers from prompts for generation. Remove personal information and do not publish raw requests. Split by prompt and media identity **before** generating variants. Do not train on evaluation prompts or score on a benchmark used as a training source.
2. Generate assistant continuations with the **same frozen target**. Compare a single temperature 0.6 dataset with a matched-size mixture of temperature variants; do not conflate extra rows with the effect of temperature. Preserve formatting and emitted reasoning exactly as used by the deployment template. Avoid duplicating thinking delimiters. Keep assistant text, not HTTP envelopes, errors, tool metadata or empty responses.
3. Remove failed, truncated and duplicate generations. Record counts by source, modality, length bucket and temperature, including rejected rows. Group variants of the same context together. Keep a separate, representative held-out set for target-only versus speculative evaluation.

## Generate a text-only pilot

Use an already running, authorized local OpenAI-compatible Reasoner on port 8000 with exactly one served model and speculation disabled. Confirm its served ID and target revision with the operator. Do not start another server on training GPUs. This example assumes ordinary plain-text replies without a separate reasoning field. For native video, images or separate reasoning output, use the recipe branch below.

From the Framework root, put one `{"prompt":"..."}` per line in `$HOME/cosmos-prompts.jsonl`. In the block replace the expected served ID with the one confirmed for **your** target. Use a fresh destination; only the final hard link signals a completed file. Do not submit sensitive data.

```bash
set -eu
python3 - <<'PY'
import json
from pathlib import Path
from urllib.request import Request, urlopen

expected = "nvidia/cosmos3-edge-reasoner"
base = "http://127.0.0.1:8000"
with urlopen(base + "/health", timeout=10) as r:
    assert r.status == 200
with urlopen(base + "/v1/models", timeout=10) as r:
    ids = [item["id"] for item in json.load(r)["data"]]
if ids != [expected]:
    raise ValueError(f"Check the single target before generation: {ids}")
dest = Path.home() / "cosmos-train.jsonl"
partial = dest.with_suffix(".partial")
if dest.exists():
    raise FileExistsError(dest)
seen = set()
with (Path.home() / "cosmos-prompts.jsonl").open() as src, partial.open("x") as out:
    for line in src:
        prompt = json.loads(line)["prompt"].strip()
        if not prompt or prompt in seen:
            continue
        seen.add(prompt)
        messages = [{"role": "user", "content": prompt}]
        body = dict(model=expected, messages=messages, temperature=0.6, max_tokens=2048)
        request = Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=300) as r:
            choice = json.load(r)["choices"][0]
        answer = choice["message"]
        if choice["finish_reason"] != "stop" or answer.get("reasoning") or answer.get("reasoning_content"):
            raise ValueError("Check truncation or use the recipe for reasoning output")
        text = answer.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Missing text completion")
        messages.append({"role": "assistant", "content": text})
        out.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
if not seen:
    raise ValueError("No prompts")
dest.hardlink_to(partial)
partial.unlink()
print(len(seen), dest)
PY
```

Inspect the first replies for target-specific special tokens, reasoning delimiters and correctness before scaling. A partial file is diagnostic only. Use a new destination after investigating failures. Stop or release the generation service before reusing its GPUs.

## Build the notebook mixture

For large multimodal synthesis, follow Step 2 of the [matching notebook](recipe-deltas.md) from the ModelOpt recipes directory with the selected interpreter, dataset access, shared storage, an existing Slurm allocation and compatible container runtime. Set `MODEL_PATH` to your actual local target before both configuration cells. Set separate fresh directories for each source and target. Review generation and resource use before running compute cells; the training wrapper never submits them.

1. Use the notebook's CPU setup cells to download `shi-labs/physical-ai-bench-understanding`, VQA v2 train questions/annotations and COCO train2014, and `default.jsonl` from `nvidia/Speculative-Decoding-Multilingual-Prompt-v2`. Pin revisions and seeds. Run [prepare_multimodal_synthetic_shards.py](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/recipes/prepare_multimodal_synthetic_shards.py) as shown for each source. Keep native media. Check shard counts, nonempty prompts and media visibility on every node. Distribute PAI shards evenly across nodes.
2. Run the matching generation cells using [the generation launcher](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/recipes/run_multimodal_synthetic_generation.sh) with prepared shards, separate output roots and `PREPARE_SHARDS=0`. For Edge use the recipe's vLLM build with remap `146c8c5`, OpenAI mode for multimodal and the specified thinking prefix. Nano uses native SGLang for PAI/VQA and `vllm/vllm-openai:v0.24.0` for multilingual text. `NUM_TEMPERATURES` counts variants; setting it to 1 does **not** select 0.6. For a single-temperature comparison, select only completed 0.6 outputs from each shard or explicitly request 0.6 on the generation endpoint.
3. **Before scaling video generation**, run the [video check](#check-that-the-target-sees-the-video) below. Quarantine outputs that fail it, even if the worker reports success. Use a new output root after changing the backend, client or template.
4. Set `PLAIN_TEXT_INPUT` to reviewed completed conversations or licensed curated Nemotron Chat as described by the notebook. Use [merge_dflash_datasets.py](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/recipes/merge_dflash_datasets.py) with all four named sources and media roots. The notebook uses 0.90 word overlap and 25,000 cached contexts per partition. Worker-local deduplication is not a global leakage check. Inspect retained and dropped counts, then preflight the merged JSONL under the actual training mounts.

### Check that the target sees the video

Use two short clips, one solid red then blue and one blue then red. At temperature 0 ask the **same** question: “Which color fills the screen at the start and at the end, in order?” Require both orders to be correct, then inspect a real clip against its answer. Keep probes out of the training set. HTTP 200, nonempty answers and a `finished` marker do not prove that frames reached the model.

On one B200 with the stock Nano Reasoner and the [ModelOpt worker](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/distributed_generate/worker_multimodal.sh) we found three distinct issues:

- **Decode dependency:** `lmsysorg/sglang:v0.5.3-cu129` lacked `cv2`. If the import fails inside the image, set `export INSTALL_OPENCV_HEADLESS=1` before the generation launcher, or supply the dependency in the image for offline jobs.
- **Vision startup:** for `The 'fa3' backend is not supported on Blackwell GPUs`, set `export SGLANG_EXTRA_ARGS="${SGLANG_EXTRA_ARGS:-} --mm-attention-backend triton_attn"` in that compute cell. This fixed startup. Neither switch is a training flag. See [ModelOpt PR #2205](https://github.com/NVIDIA/Model-Optimizer/pull/2205).
- **Video binding:** after those fixes the native client still logged `More image data items provided than corresponding tokens` and answered “blue, red” for both clips. Stop and check the processor, chat template and media placeholders. Switching only to `API_MODE=openai` on that same image gave HTTP 500 in `video_grid_thw`.

**Tested alternative for a small Nano pilot:** keep the same target and use the [evaluation skill's vLLM 0.32.0 environment](../../cosmos3-optimization-evaluate-specdec/SKILL.md#install-once) on one B200, without a draft. Start the server in one terminal on an idle GPU with port 8000 free:

```bash
set -euo pipefail
unset PYTHONPATH
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
"$HOME/cosmos-specdec/serve/bin/python" -m vllm.entrypoints.cli.main serve "$HOME/cosmos-dflash/nano" \
  --host 127.0.0.1 --port 8000 --served-model-name model --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --enforce-eager --max-model-len 16384 --max-num-seqs 4 --gpu-memory-utilization 0.60 \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 --no-enable-flashinfer-autotune \
  --media-io-kwargs '{"video":{"num_frames":16}}' --attention-backend FLASH_ATTN
```

In a second terminal on that host, set `SHARD` to a small prepared video JSONL and `MEDIA_ROOT` to its media directory. The [ModelOpt client](https://github.com/NVIDIA/Model-Optimizer/blob/a50f34a9678905f4a6ac3efac1f8be72d6b1bf77/examples/speculative_decoding/distributed_generate/server_generate_vlm_sglang.py) sends the clips directly to the local server. Use inline media only for small inputs.

```bash
set -euo pipefail
unset PYTHONPATH
curl -fsS http://127.0.0.1:8000/health
test ! -e pilot.jsonl
"$HOME/cosmos-specdec/serve/bin/python" \
  "$HOME/cosmos-dflash/Model-Optimizer/examples/speculative_decoding/distributed_generate/server_generate_vlm_sglang.py" \
  --api_mode openai --url http://127.0.0.1:8000 --model_name model --media_inline \
  --media_root "${MEDIA_ROOT:?Set MEDIA_ROOT}" --data_path "${SHARD:?Set SHARD}" \
  --output_path "$PWD/pilot.jsonl" --temperature 0 --max_tokens 1024 --num_threads 1 --log_empty_conversations
```

This path distinguished both color orders and returned a caption for the OSS video. Require one complete answer per input, no `generation_error` and the expected reasoning format. Verify frame sampling and answer quality on representative clips before scaling. This is a generation check, not a full PAI run or proof of parity with the original recipe. Stop the pilot server before training.

## Check the contract

Use UTF-8 JSONL, one object per line. Prefer `messages` (`conversations` is a legacy alias), optional nonempty system text, alternating user and assistant turns, ending in a nonempty assistant answer. A turn's `content` is a string or typed parts. User media needs accompanying text and readable **absolute** paths, e.g. `[{"type":"image","image":"/data/frame.jpg"},{"type":"text","text":"What moved?"}]`; video uses `{"type":"video","video":"/data/clip.mp4"}`. Do not use URLs or base64 blobs. For mixed data, normalize content consistently to typed lists if Arrow reports a column changing types.

The wrapper uses the target VLM processor even for text, image root `/`, answer-only **unshifted** labels and the notebook pixel/text limits in [preflight](../scripts/preflight.py). These limits apply before visual expansion. The preflight scans every line and path, collates the first four and samples subsequent modality combinations. `--probe-rows 0` actually decodes and checks every row. If a media path exists but fails decoding, test it with the same processor and codec stack inside the training environment. Do not mask failure by converting the row to text-only.

## Design one-variable trials

- Start with representative text plus some real multimodal traffic. Multimodal-heavy mixtures are not consistently better; compare on held-out text, image and video slices at matched token budgets.
- A short-to-long context curriculum and a deeper draft have helped in Super experiments. Treat both as hypotheses for Edge and Nano, not guaranteed gains or a Super preset. Test depth separately from context and retain the longer phase only if long-request acceptance offsets training cost. A context change is a **new stage**, not an exact resume.
- Start with block 8. A block of 16 can increase draft work and verification overhead faster than acceptance length; evaluate both at the deployed concurrency and response lengths. Measure acceptance by position, accepted tokens per verification, time per output token, throughput and answer quality against the same target-only baseline. A lower training loss is not a speedup.
