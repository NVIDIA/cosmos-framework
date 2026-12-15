# Compare three runs on the open-source Cosmos Reasoner

For the published NGC image, run the three-arm benchmark with its own launch controls and worker-level token counts. [Packaged NIM comparison](packaged-nim.md)

## Where the implementation lives

| Follow one ordinary video request       | Source and what to inspect                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Select the model and engine revision | The framework’s Cosmos3 Reasoner adapter inherits the Qwen3-VL inference implementation and maps checkpoint weights. The OSS serving build pins the vLLM commit that supplies the selectors. Inspect the installed model architecture as well as the engine version. [Cosmos model class](../../../../../packages/vllm-cosmos3/vllm_cosmos3/model.py) · [OSS engine pin](../../../../../nim/engine-base/Dockerfile)                                                                                                                                                                                                                                             |
| 2. Resolve the serving controls         | The OSS Reasoner config reads method and removal rate, clears the method at zero and passes both fields to the engine argument builder. vLLM resolves the active pair via `get_video_pruning_spec`. [Cosmos config](../../../../../nim/cosmos3_serving/configs/reasoner.py) · [Argument mapping](../../../../../nim/cosmos3_serving/commands/vllm_startup.py) · [vLLM config](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/multimodal.py#L751-L759)                                                                                                                                                           |
| 3. Reserve the prompt space             | The Qwen3-VL processor uses grid dimensions and the selected method’s count helper before visual features exist. Both the initial processor path and prompt replacement need the same count. The provisional allocation in the first frame slot is bookkeeping. [Initial processing](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen3_vl.py#L1558-L1585) · [Prompt update](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen3_vl.py#L1696-L1727)                                                                            |
| 4. Select the actual visual rows        | `_postprocess_video_embeds_evs` dispatches **both** methods, applies the per-video Boolean mask and computes the actual count in each time slice. Follow the method module for its precise scoring and budget rules. [Dispatcher](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen3_vl.py#L2565-L2609) · [EVS](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/multimodal/video_prune/evs.py#L16-L93) · [VidCom²](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/multimodal/video_prune/vidcom2.py#L17-L123) |
| 5. Restore the model’s prompt layout    | The model packs timestamp text, markers, selected features, and any DeepStack side features and position metadata. The OSS engine carries a patch covering media anchors and chunk boundaries. [Final embeddings](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/qwen3_vl.py#L2615-L2701) · [Cosmos regression cases](../../../../../nim/tests/test_evs_mrope_patch.py)                                                                                                                                                                                                                          |

## Run the video-caption comparison

From the Framework root, follow the [serving skill](../../../cosmos3-inference/cosmos3-serving/SKILL.md) to check Docker, GPU access, disk space and the sample assets. Build the image once. This example uses `cosmos3-oss:local`, Nano BF16, an idle GPU 0 and the [bundled video request](../../../../../nim/examples/reasoner.py).

Run the following as one Bash block. Use the same image and model directory for all three runs. The example requests 4 FPS and a caption. The Make target starts each server with frame-session support enabled, waits for HTTP 200 on its health route, sends an ordinary video request, and removes its own container afterward.

```bash
(
    set -eu
    cd nim
    test -f Makefile
    if [ "$(file -b --mime-type examples/assets/video_caption.mp4)" != video/mp4 ]; then
        echo 'The caption MP4 is missing or invalid. Check nim/examples/assets/video_caption.mp4 in this checkout.' >&2
        exit 1
    fi
    output_root=$(mktemp -d "${TMPDIR:-/tmp}/cosmos-pruning.XXXXXX")
    echo "Comparison outputs: $output_root"
    for arm in baseline evs vidcom2; do
        rate=0.5
        method=$arm
        if [ "$arm" = baseline ]; then
            rate=0
            method=evs
        fi
        UV_NO_CONFIG=1 make reasoner-smoke-e2e \
            RC=cosmos3-oss:local VARIANT=nano PRECISION=bf16 \
            MODEL_ROOT="${MODEL_ROOT:-$HOME/cosmos3-models}" \
            REASONER_CASE=video_caption TEST_OUTPUT_ROOT="$output_root/$arm" \
            EXTRA_RUN_DOCKER_ARGS="-e COSMOS3_MULTIMODAL__VIDEO_PRUNING_RATE=$rate -e COSMOS3_MULTIMODAL__VIDEO_PRUNING_METHOD=$method"
    done
)
```

Open `reasoner_video_caption/response.txt` and `reasoner_video_caption/result.json` under each arm's printed output directory. Confirm a usable answer and compare prompt usage when available. The duration covers the entire response. To compare TTFT, keep a server warm and time the first content token from a streamed response. Inspect the resolved multimodal settings in the startup log when using the persistent server. At rate zero the wrapper clears the method. [Make target](../../../../../nim/Makefile) · [Optimization example and result files](../../../../../nim/docs/reasoner-optimizations.md)

| Where the model runs                          | Controls at startup                                                                                                                                                                                                  |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Framework OSS image                           | `COSMOS3_MULTIMODAL__VIDEO_PRUNING_RATE` and `COSMOS3_MULTIMODAL__VIDEO_PRUNING_METHOD`. The wrapper defaults to 0.6 and `vidcom2`. Supported end-to-end removal fractions are at least zero and strictly below one. |
| Packaged Cosmos NIM in the framework cookbook | `NIM_VIDEO_PRUNING_RATE` and `NIM_VIDEO_PRUNING_METHOD`. Set the baseline explicitly and consult the configuration for the image tag.                                                                                |
| Upstream vLLM 0.32.0                          | `--video-pruning-rate` and `--video-pruning-method`. EVS is the default method if pruning is enabled. Qwen3-VL supports both.                                                                                        |

The environment and argument names belong to different entry points. The OSS config resolver maps its typed settings into vLLM arguments. [Resolver](../../../../../nim/cosmos3_serving/configs/reasoner.py) · [Argument mapping](../../../../../nim/cosmos3_serving/commands/vllm_startup.py) · [Packaged NIM cookbook](../../../cookbooks/cosmos3/nim/reasoning.md) · [vLLM options](https://docs.vllm.ai/en/v0.32.0/features/multimodal_inputs/#video-token-pruning)
