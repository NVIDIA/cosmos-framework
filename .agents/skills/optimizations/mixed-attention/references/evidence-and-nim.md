# Evidence and Cosmos NIM deployment

## What the published benchmark measured

The [vLLM-Omni validation report](https://github.com/vllm-project/vllm-omni/pull/8583#issue-article) compares three Cosmos3 Nano policies at revision `edacaf718243`. One GB300 ran them sequentially with BF16, regional `torch.compile`, SeaCache off and seed 42. The workload generated 189 frames at 1280 × 720 over 50 denoising steps. Timing includes decode and ends before video encoding. Each policy had one excluded warmup and three measured runs.

| Generation policy                   |   Median |           Min–max | Speedup | RGB PSNR against dense |
| ----------------------------------- | -------: | ----------------: | ------: | ---------------------: |
| Dense Flash                         | 109.12 s | 109.111–109.345 s |   1.00× |              Reference |
| Flash mixed60                       |  87.61 s |   87.558–87.733 s |   1.25× |               24.61 dB |
| Sparse in all 36 layers from step 0 |  76.03 s |   75.968–76.095 s |   1.44× |               16.70 dB |

The fastest policy deviated most from the dense video. Mixed60 preserved more pixel similarity while saving about 21.5 seconds per generation. The aggressive policy changed both the prefix and the layer mask, so this comparison cannot isolate the effect of any one layer. PSNR measures pixel agreement. It cannot establish semantic quality, physical plausibility or transfer fidelity. Use [paired ablations](calibration-and-ablation.md) for those decisions.

The [original benchmark](https://github.com/vllm-project/vllm-omni/pull/8583) used a longer cutoff.
The video qualified under both policies. Measure shorter requests separately before extrapolating the speedup.

## Check the deployed profile

For the Framework image, follow the [Generator launch instructions](../../../../../nim/README.md#2-start-the-server) with the [attention settings](../SKILL.md#run-in-vllm-omni-or-cosmos-nim); that example launches Nano BF16, so either switch to an eligible FP8/NVFP4 configuration for automatic bundled selection or add the explicit recipe mount. Test the endpoint with the [Generator client](../../../inference/nim-serving/SKILL.md#call-an-existing-endpoint).

For the packaged NIM, check the selected profile before sending a request.

1. Select a [Nano Generator profile](https://docs.nvidia.com/nim/cosmos/latest/configuration.html) with
   `-e NIM_MODEL_TYPE=generator -e NIM_MODEL_VARIANT=nano -e NIM_PERF_PROFILE=latency`.
2. Mount the [same recipe used by vLLM-Omni](../SKILL.md#run-in-vllm-omni-or-cosmos-nim).
   Make the file readable by the container user. Leave `NIM_SPARSE_ATTENTION_MIN_TOKENS` and
   `NIM_TRANSFER_SPARSE_ATTENTION` unset so the file controls both policies.
3. Inspect the resolved generator strategy at startup. Expect `small_request.below_tokens` to be 6144
   and `additional_schedules.transfer` to select the dense layout for every step.
   A profile ID or `DIFFUSION_ATTENTION_BACKEND` alone cannot establish which schedule is active.
4. Record precision, cache settings and parallel degrees. Two GPUs can run separate guidance branches
   without sequence sharding. Check the Ulysses degree explicitly before selecting Sage.

## Run the packaged NIM text-to-video example

Use an existing, authorized Nano Generator endpoint. The [packaged NIM cookbook](../../../cookbooks/cosmos3/nim)
contains the [profile inspector](../../../cookbooks/cosmos3/nim/examples/inspect_profile.py)
and [robot kitchen client](../../../cookbooks/cosmos3/nim/examples/t2v.py).
The client sends the bundled positive and negative prompts to `/v1/infer` at seed 0, 35 steps and guidance 6.
This API is separate from vLLM-Omni's direct video endpoint.

Run the block from the **Cosmos Framework repository root** with Python 3.10+, requests and PyYAML
(the cookbook pins requests 2.34.2 and PyYAML 6.0.3), curl and a writable examples directory.
Set `NIM_URL` to the endpoint base URL if it is not local. The client sends one real generation request.

```bash
set -eu
cd .agents/skills/cookbooks/cosmos3/nim
export NIM_URL="${NIM_URL:-http://localhost:8000}"
export NIM_URL="${NIM_URL%/}"
python3 -c 'import requests, yaml'
curl -fsS --max-time 10 "$NIM_URL/v1/health/ready" >/dev/null
video=examples/outputs/t2v_robot_kitchen.mp4
test ! -e "$video" || { echo "Archive the existing MP4 before continuing" >&2; exit 1; }
python3 examples/inspect_profile.py
python3 - <<'PYTHON'
import os
import requests

response = requests.get(os.environ["NIM_URL"] + "/v1/metadata", timeout=30)
response.raise_for_status()
if response.json().get("model_variant") != "nano":
    raise SystemExit("Expected Nano")
PYTHON
python3 examples/t2v.py
test -s "$video"
```

If readiness fails, wait for the existing service to finish loading. If the profile is wrong, select the correct
endpoint before retrying. Record the printed profile ID, tags and release. From the NIM cookbook directory run
`ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,avg_frame_rate,nb_read_frames examples/outputs/t2v_robot_kitchen.mp4`.
Expect 1280 × 720, 189 frames at 24 fps. Archive the MP4 and profile together before the next run.

## Compare against dense attention

Keep the same prompts, seeds and deployment settings. Change only the attention policy.

- **vLLM-Omni:** use `--diffusion-attention-config '{"default":{"backend":"FLASH_ATTN"}}'` for a Flash reference.
- For the **Framework image**, remove the custom recipe and set `-e COSMOS3_ACCELERATION__ENABLE_SPARSE_ATTENTION=false`. Add `-e COSMOS3_ACCELERATION__ATTENTION_BACKEND=FLASH_ATTN` for a Flash reference.
- **Packaged NIM:** remove the custom recipe and set `-e NIM_ENABLE_SPARSE_ATTENTION=0`. To match the Flash reference,
  also set `-e DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN`. Disabling sparsity alone can leave Sage active.

To isolate the effect of sparsity in the Sage recipe, retain its dense layout for every step in both runtimes.
Compare with the full mixed recipe using the [same evaluation procedure](calibration-and-ablation.md).
