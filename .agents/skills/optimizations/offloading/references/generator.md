# Generator deployment

## Start with packaged NIM

Start with the [Nano launch](../SKILL.md#packaged-cosmos-nim). Pin one mode in both preflight and launch.
Selectors filter existing profiles. Use these checks when comparing trials.

| Trial              | Docker option               | What to inspect                                    |
| ------------------ | --------------------------- | -------------------------------------------------- |
| Resident reference | `-e NIM_OFFLOAD_MODE=none`  | Enough free GPU memory for the full workload       |
| Component (model)  | `-e NIM_OFFLOAD_MODE=model` | Whether the active stack fits with its activations |
| Layer-wise         | `-e NIM_OFFLOAD_MODE=layer` | Repeated copy waits, host memory and VAE peak      |

On integrated GPUs, NIM excludes offload profiles because CPU and GPU share memory.

If no profile matches, inspect precision, visible GPUs, available VRAM and host memory limits.
Remove the selector to inspect automatic selection. Keep the selected profile ID and tags for every run.
Keep both [guardrail selectors](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/configuration.md#advanced-profile-controls)
set to `resident` in preflight and launch so only the weight placement changes.

### Test a packaged NIM

From the Cosmos Framework root, use the [cookbook clients](https://github.com/NVIDIA/cosmos-framework/tree/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/examples)
against a running Nano Generator. Use the cookbook client environment with Python 3.10+, requests and PyYAML.
Set `NIM_URL` to the service base URL if remote. Set `TASK=t2v` for video or leave it unset for an image.
Archive previous output before repeating. Each run submits one generation request.

```bash
set -eu
cd .agents/skills/cookbooks/cosmos3/nim
export NIM_URL="${NIM_URL:-http://localhost:8000}"
case "${TASK:-t2i}" in
  t2i) client=t2i.py; output=examples/outputs/t2i_robot_draping.jpg ;;
  t2v) client=t2v.py; output=examples/outputs/t2v_robot_kitchen.mp4 ;;
  *) echo "Choose t2i or t2v" >&2; exit 1 ;;
esac
test ! -e "$output" || { echo "Archive $output first" >&2; exit 1; }
curl -fsS --max-time 10 "${NIM_URL%/}/v1/health/ready" >/dev/null
python3 examples/inspect_profile.py
python3 "examples/$client"
test -s "$output"
```

Compare the printed `offload` tag with the intended mode. If readiness fails, inspect the existing container
logs before retrying. Open the JPEG to check the robot scene. For video run
`ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=width,height,avg_frame_rate,nb_read_frames examples/outputs/t2v_robot_kitchen.mp4`
from the NIM directory. Expect 1280 × 720, 189 frames and 24 fps. Stop only your own container between trials.

## Reproduce the weight policy in vLLM-Omni

Use the [vLLM-Omni launch](../SKILL.md#vllm-omni). For a resident reference omit the offload flag
and the two loading options. Record startup separately. Check the installed flags with `vllm serve --omni --help`.

In Python use `Omni(model=checkpoint, **plan["omni_kwargs"])` with the corresponding [CPU plan](../SKILL.md#generator-comparison).
Use only one mode. Do not combine legacy flags with `diffusion_offload_config`.
The [Cosmos3 pipeline](https://github.com/vllm-project/vllm-omni/blob/0f4942faead2873238c02f97fd2f8e19a2ee07fb/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py#L1304-L1311)
rejects explicit module selectors because its two decoder stacks share a transformer. Pipeline parallelism is
incompatible with component offloading. For a compatible pipeline that explicitly declares streamable DiT
blocks, the structured layer form is `--diffusion-offload-config '{"mode":"layer","components":["dit"]}'`.

When combining either offload mode with a compiled attention strategy, use
`--diffusion-compile-granularity regional`. The [strategy compiler](https://github.com/vllm-project/vllm-omni/blob/0f4942faead2873238c02f97fd2f8e19a2ee07fb/vllm_omni/diffusion/attention/strategy.py#L395-L401)
rejects full compilation with CPU offload.

## Compare the same video request

From the Cosmos Framework root, run this in a separate shell with the cookbook client dependencies, curl
and ffprobe. Reuse the NIM video client's prompts, seed and dimensions. If you serve a local checkpoint,
set `SERVED_MODEL` to its advertised model ID. Use a fresh output path for each run.

```bash
set -eu
out="${OUTPUT_VIDEO:-outputs/omni_robot_kitchen.mp4}"
test ! -e "$out" || { echo "Archive $out first" >&2; exit 1; }
mkdir -p "$(dirname "$out")"
url=http://127.0.0.1:8000
curl -fsS --max-time 10 "$url/health" >/dev/null
client=.agents/skills/cookbooks/cosmos3/nim/examples
prompt=$(PYTHONPATH="$client" python3 -c 'import t2v; print(t2v.compact_json_file(t2v.PROMPT))')
negative=$(PYTHONPATH="$client" python3 -c 'import t2v; print(t2v.compact_json_file(t2v.NEGATIVE_PROMPT))')
curl -fsS --max-time 1800 "$url/v1/videos/sync" -H 'Accept: video/mp4' \
  --form-string "model=${SERVED_MODEL:-nvidia/Cosmos3-Nano}" \
  --form-string "prompt=$prompt" --form-string "negative_prompt=$negative" \
  -F size=1280x720 -F num_frames=189 -F fps=24 -F seed=0 \
  -F num_inference_steps=35 -F guidance_scale=6.0 -F flow_shift=10.0 \
  -F 'extra_params={"use_resolution_template":false,"use_duration_template":false,"guardrails":true}' \
  -o "$out"
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames "$out"
```

Expect 1280 × 720, 189 frames and 24 fps. If the request times out, check the server's synchronous
video timeout and worker logs. Verify prompt processing and template settings before comparing outputs.

## Run edge-guided Transfer

For Nano FP8 with resident guardrails and 40 GiB of available VRAM, the 38 GiB layer-wise Transfer
floor fits while the 44 GiB component floor exceeds the budget. Use the [NIM launch](../SKILL.md#packaged-cosmos-nim)
with `NIM_OFFLOAD_MODE=layer` and at least 36 GiB of host RAM. To match the client's 60-minute timeout,
add `-e NIM_TRITON_REQUEST_TIMEOUT=3600000000` before the image name. The backend defaults to 30 minutes.

From the Cosmos Framework root, use the same client environment as above. Fetch the edge control with
Git LFS first. Check that the profile inspector reports `offload: layer` before comparing timings.

```bash
set -eu
git lfs pull --include=".agents/skills/cookbooks/cosmos3/generator/transfer/assets/edge/control_edge.mp4"
cd .agents/skills/cookbooks/cosmos3/nim
export NIM_URL="${NIM_URL:-http://localhost:8000}"
output=examples/outputs/transfer_precomputed_edge.mp4
test ! -e "$output" || { echo "Archive $output first" >&2; exit 1; }
curl -fsS --max-time 10 "${NIM_URL%/}/v1/health/ready" >/dev/null
python3 examples/inspect_profile.py
python3 examples/transfer.py --case precomputed_edge
test -s "$output"
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames "$output"
```

Expect 1280 × 720, 121 frames at 30 fps. Compare the generated motion and outlines against
`control_edge.mp4`. The [Transfer client](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/transfer.md#run-the-examples)
uses 50 denoising steps for this case. Keep the control, seed and step count fixed when comparing modes.

## Multiview exception

For the Framework image, `COSMOS3_MEMORY__OFFLOAD_MODE=layer` selects
[DiT layer streaming](../../../../../nim/cosmos3_serving/generator/runtime/diffusion.py#L175-L190)
and enables [VAE tiling](../../../../../nim/cosmos3_serving/configs/generator.py#L215-L216).
The [Multiview defaults](../../../../../nim/cosmos3_serving/configs/generator.py#L53-L62)
also stage camera and LiDAR modules on the GPU for encoding and decoding. Keep the model
variant and camera layout fixed when comparing peak memory.

For the packaged NIM, use the [multiview settings](https://github.com/NVIDIA/cosmos-framework/blob/737df55619877d4a1f0f91e3adcef32b915f3f51/.agents/skills/cookbooks/cosmos3/nim/configuration.md#L197-L231)
for multiview. The layer profile couples DiT streaming to VAE tiling and can also stage camera and LiDAR modules.
Its tensor-parallel profiles and memory floors differ from ordinary Nano. Do not apply the single-GPU table to them.
