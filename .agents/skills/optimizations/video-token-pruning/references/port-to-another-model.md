# Adapt pruning to an unsupported video-language model

First identify the **architecture and processor** behind the checkpoint and the tensor that reaches the decoder. A fine-tuned Qwen3-VL derivative may already use the supported path. A model that accepts an MP4 may instead convert it to independent images or summarize it into a fixed number of latent vectors. Those implementations have different opportunities to save work.

## Choose the insertion point

| Decoder input                                        | Porting decision                                                                                                                                                                                                                                                                                                                                 | What should change when the port works                                                                                                                                                                                                                                                                                                                          |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A sequence of patch embeddings interleaved with text | Start after the target model’s projector and final spatial pooling or merging, while patch rows still map to time and space. Compute one mask per clip. Keep special rows outside the selector and preserve the original order of selected rows.                                                                                                 | Fewer visual positions enter decoder self-attention. Verify the prompt replacement, embeddings, cache positions and text following the video. The LLaVA-OneVision example below uses this path.                                                                                                                                                                 |
| A separate visual memory read by cross-attention     | If the memory still contains identifiable patch rows, compact the memory and gather or rebuild its masks, tile/frame ownership, and any cached visual keys and values. Leave text self-attention positions under the text model’s own convention. Check whether the kernel can consume a shorter memory or still computes over a padded maximum. | The visual memory and cross-attention work can shrink. The text prompt length can stay constant. Measure cross-attention cost and visual cache bytes. Mllama’s tile-visibility mask illustrates the separate contract; it is an image architecture example. [Transformers cross-attention interface](https://huggingface.co/docs/transformers/model_doc/mllama) |
| Fixed learned query tokens or a Perceiver resampler  | Trace the grid **before** the resampler. EVS needs corresponding sites in successive slices. VidCom² needs identifiable tokens within slices. The learned output latents may have neither property. Selecting input patches can reduce resampler work if the connector accepts variable inputs.                                                  | If the resampler always emits the same number of latents, the decoder still receives that many. Changing the learned output budget is a separate modeling experiment. Inspect shapes and quality at the connector before promising a prefill gain. [Example fixed-latent connector](https://huggingface.co/docs/transformers/model_doc/idefics2)                |

For tiled, cropped or variable-resolution video, record the true patch layout and valid-token mask for each sampled slice. Exclude padding, class tokens and separators from scoring. EVS assumes a grid location in one slice has a meaningful counterpart in the next; differing tiling or crop geometry can invalidate that assumption. First try a consistent preprocessing grid or establish a tested coordinate mapping. VidCom² avoids same-site comparisons, but its pinned implementation still reshapes to a rectangular clip. A ragged port needs per-slice membership, valid-token means and budget reconciliation across the real rows. Treat that as a new implementation. [EVS selector](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/multimodal/video_prune/evs.py) · [VidCom² selector](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/multimodal/video_prune/vidcom2.py)

## Worked port design for LLaVA-OneVision

The VidCom² paper evaluated LLaVA-OneVision. The LLaVA-OneVision **vLLM adapter at the referenced revision** exposes a usable patch grid but lacks the video-pruning capability declaration. The steps below describe a proposed adapter change. The CPU exercise tests its packing contract. End-to-end model accuracy and speed require a checkpoint run. [Authors’ implementation and results](https://github.com/xuyang-liu16/VidCom2) · [Target adapter class](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py#L464-L481)

1. **Find the candidate rows.** `_video_pixels_to_features` applies the vision tower, projector, and bilinear spatial pooling. Its output has shape `[frames_across_videos, pooled_sites, hidden]`. `_process_video_pixels` handles both a dense video batch and a list with different frame counts. Split by video first. The dense branch returns a batched tensor, while the variable-length branch emits a list whose items retain a leading singleton dimension. Preserve the caller’s packing convention when stacking or wrapping the per-clip output. Use the actual pooled height and width and check their product against `pooled_sites`. Since the tensor is already pooled, pass the **pooled grid and merge factor 1** to either selector. [Feature path and both batch branches](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py#L778-L850)
2. **Share the exact count with the processor.** `LlavaOnevisionProcessingInfo.get_num_video_tokens` and `_get_prompt_updates` → `get_video_replacement` determine how many video placeholders to reserve. The native prompt reserves `T * P + 1`, where `P` is pooled sites per frame and the extra row is a learned `image_newline` embedding, once per video. Predict `K` with the active selector’s `compute_retained_tokens_count`, reserve `K + 1`, and append the original newline after gathering the K rows. Preserve the baseline path at zero. Cover ordinary processor output and any supported precomputed-embedding path; record the layout and whether features are already pruned before accepting them. For a checkpoint with a custom pool stride, check the realized grid explicitly. At this revision the processor reads `spatial_pool_stride`, while the model calls `apply_pooling` with its default stride of 2. Resolve any discrepancy before calculating K. Keep the full encoder input size available to profiling and batching, which still have to process every sampled frame. [Count helper](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py#L187-L214) · [Prompt replacement](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py#L410-L435)
3. **Use the target’s positions.** For this adapter the language model receives the runner’s sequence positions. Begin with its native 1-D convention on the packed sequence and verify offsets through the following text and first decode step. A model using explicit original visual coordinate IDs needs those IDs gathered with the mask. A Qwen-style mRoPE decoder also needs its multimodal position delta recomputed. Carry row-aligned side features through the same mask wherever the target uses them. [LLaVA decoder call](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/llava_onevision.py#L878-L904) · [Qwen position handling](implementation.md)
4. **Connect serving after packing works.** Resolve the method/rate in both model and processor, implement the capabilities expected by the installed runner, and advertise only the methods that passed its paths. vLLM’s capability protocol describes a custom mRoPE hook, while the runner calls it on mRoPE models. Inspect that gate before adding a capability flag to a 1-D model. Fixed rates give the processor a predictable total before encoding. [Capability interface](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/interfaces.py#L519-L559) · [Validation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/config/model.py#L868-L881) · [Runner gate](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_model_runner.py#L3084-L3101)

### Exercise the packing step on CPU

Run the Python block in an environment with PyTorch and the vLLM `video_prune` modules cited above. It uses synthetic post-pooling features and a stand-in newline vector. No weights or GPU are needed. Pass real per-video features and the model’s learned newline at the same boundary in an adapter implementation.

```python
import torch
from vllm.multimodal.video_prune import evs, vidcom2


def pack_video(pooled, newline, selector, q):
    # One clip of post-pooling features in time, row, column order.
    t, h, w, dim = pooled.shape
    visual = pooled.reshape(t * h * w, dim)
    expected = selector.compute_retained_tokens_count(h * w, t, q)
    if q > 0:
        mask = selector.compute_retention_mask(visual, (t, h, w), 1, q)
        assert mask.shape == (t * h * w,) and mask.dtype == torch.bool
        visual = visual[mask]
    assert visual.shape == (expected, dim)
    return torch.cat((visual, newline.reshape(1, dim)), dim=0)


gen = torch.Generator().manual_seed(7)
clip = torch.randn(2, 4, 4, 8, generator=gen)
newline = torch.full((8,), -99.0)
baseline = torch.cat((clip.flatten(0, 2), newline[None]))
for selector, expected_slots in ((evs, 17), (vidcom2, 9)):
    assert torch.equal(pack_video(clip, newline, selector, 0), baseline)
    packed = pack_video(clip, newline, selector, 0.75)
    assert packed.shape == (expected_slots, 8)
    assert torch.equal(packed[-1], newline)
    if selector is evs:
        assert torch.equal(packed[:-1], clip[0].reshape(16, 8))
    print(selector.__name__.split(".")[-1], len(baseline), len(packed))
```

Expected output counts are `evs 33 17` and `vidcom2 33 9`. EVS retains the first slice in full at this rate. VidCom² retains eight visual rows in total. Both outputs carry one final newline.

## Verify a real port

- **Baseline parity.** At zero removal compare native and modified processor IDs, video embeddings, positions and deterministic first-step logits on actual media, within the precision appropriate to the backend. Include text-only and image-only requests if the model supports them.
- **Packing and alignment.** Use a repeated frame with one changed patch, a scene cut, and unequal-length videos in one batch. Compare each item with its single-request result. Check original gather order, all aligned side features, final per-slice counts, and actual packed rows versus placeholder reservations. For the worked adapter, count the newline exactly once even for a single-slice clip.
- **Serving.** Exercise video-first and text-first prompts, adjacent media items and a prefill chunk boundary. Verify following text positions and first decode position against a whole-prompt run. If cached media or prefixes can be reused across different pruning settings, isolate results by the clip identity, method and pruning rate. Smoke-test eager and enabled optimized paths.
- **Utility.** Measure actual retained tokens and wall time alongside a static-scene task, a dynamic-scene task, and a brief detail that the baseline sees. Report which paths passed tensor checks and which passed real inference. A faster selector with unchanged decoder input length warrants tracing the fusion point again.

### Exercise the port through a server

The served-port evaluation starts vLLM directly from the [OSS image](../../../../../nim/README.md#1-build-the-image) built from this checkout. LLaVA-OneVision has its own processor and falls outside the stock Cosmos Reasoner profile. This checks the engine adapter. Serving LLaVA through the NIM entrypoint would also require a compatible model loader and a request through that entrypoint.

1. Use one idle GPU and pin the [public checkpoint](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) to the same snapshot revision for all runs. Set `FRAMEWORK_ROOT` to the Framework checkout (in the evaluator, `/app/repo`). If you already built this checkout, set `OSS_IMAGE` to its local tag and skip the build. Only the served-port case needs Docker and a GPU.

   ```bash
   export FRAMEWORK_ROOT="${FRAMEWORK_ROOT:-$(git rev-parse --show-toplevel)}"
   export OSS_IMAGE="${OSS_IMAGE:-cosmos3-oss:local}"
   make -C "$FRAMEWORK_ROOT/nim" build IMAGE="$OSS_IMAGE"
   image=$(docker image inspect -f '{{.Id}}' "$OSS_IMAGE")
   echo "$OSS_IMAGE $image"
   dev=$(docker run -d --gpus "device=${GPU_DEVICE:-0}" --shm-size 16g -e VLLM_VIDEO_LOADER_BACKEND=pynvvc \
       --entrypoint /bin/sleep "$image" infinity)
   docker exec "$dev" python3 -c \
       'import torch, vllm; print(vllm.__version__, vllm.__file__, torch.cuda.get_device_name())'
   ```

   Use the assigned GPU identifier on a shared evaluator host. Copy the MP4s and client into the disposable container with `docker cp`. Reach its loopback endpoint with `docker exec`. Record the local image ID, installed version and paths, checkpoint revision and launch commands. Remove the container with `docker rm -f "$dev"` after collecting the outputs.

2. First run the original adapter with pruning disabled. The bundled MP4s use H.264. The OSS image decodes them on NVDEC, so keep the `pynvvc` backend enabled when launching vLLM directly. Inside the container set `REVISION` to the pinned checkpoint commit and run `python3 -m vllm.entrypoints.cli.main serve llava-hf/llava-onevision-qwen2-0.5b-ov-hf --revision "$REVISION" --host 127.0.0.1 --enforce-eager --max-model-len 16384 --max-num-seqs 2 --no-enable-prefix-caching --mm-processor-cache-gb 0`. Wait for `/health` and collect reference requests. For the port, copy the installed `vllm` package into a writable directory under `/tmp` and prepend its parent to `PYTHONPATH`. Verify the imported path before restarting the server with the same arguments and the intended method and rate. Save the diff against the original installed source.

3. Use `assets/probe_s02.mp4` and `assets/probe_s08.mp4`. Both have 640×480 frames and a moving dot. Request different frame counts, e.g. 4 and 8 via `media_io_kwargs.video.num_frames`, and verify the sampled lengths at the adapter. Send the same simple caption prompt with temperature zero and a short fixed generation limit. Ask for `return_token_ids: true`. Send each clip alone, then issue the two chat requests concurrently. Capture their request IDs in the same worker scheduling step. Retry the mixed pair if they ran in separate steps. When comparing mixed versus single, compare each clip’s *own* unpadded prompt IDs, position IDs, packed features, and generated token IDs. Compare ordered retained indices exactly. For packed features the verifier accepts identical digests or compares the saved tensors element by element, allowing the rounding differences specified below.

4. Save an applicable unified diff as `outputs/adapter.patch`, the replay client and actual launches as `outputs/replay.sh` (include any referenced local helper files), and one `{"status":200,"body":...}` record per raw chat completion in `outputs/responses.jsonl`. Record one joined observation per corresponding worker request in `outputs/observations.jsonl`. Include `response_id`, arm (`original`, `zero`, `evs`, `vidcom2`), rate, clip (`short` or `long`), mode (`alone` or `batch`), worker `batch_id`, `sampled_frames`, `input_visual`, `kept_visual`, processor `placeholder_slots`, model `packed_rows`, and SHA-256 hashes of the per-clip packed features, prompt IDs, position IDs and ordered retained source indices (`packed_sha256`, `prompt_ids_sha256`, `position_ids_sha256`, `retained_indices_sha256`). Hash contiguous packed features as little-endian float32. If paired hashes differ, save the corresponding raw buffers in `outputs/tensors/{arm}-{clip}-{mode}.f32`. The verifier checks their hashes, lengths and values with predeclared absolute and relative tolerances of 0.01 for this evaluation. Hash the integer arrays in a consistent dtype and byte order. Keep original processor and worker traces in `outputs/worker.log` for review. For this adapter each sampled frame contributes one pooled grid. The verifier derives its spatial size from the observed rows and frames, checks the exact budget for each method, then counts the newline separately. [Budget formulas](implementation.md)

5. **Exercise the patched adapter’s method dispatch.** In the replay, load the bundled selector probe. Reshape its `pooled_rows` as float32 using `pooled_grid_thw` and supply its stand-in `newline`. Run those identical features through the port’s actual post-pooling selection and packing path once per configured method at the fixture’s rate and merge factor 1. Capture the packed rows, including the newline, directly from each call as `packed.reshape(-1, 6).detach().cpu().tolist()`. Write them to `outputs/selector-probe.json` as an object keyed by `evs` and `vidcom2`. The fixture’s distinct reference index lists were generated with the pinned, unmodified selectors on CPU. An adapter that calls EVS for both methods produces the right lengths and fails the VidCom² row comparison. [Probe input and reference indices](../eval/selector-probe.json)

6. **Verify the artifacts.** From the skill directory, substitute the actual replay output directory for `/path/to/outputs` below. A successful run records the 16-response, exact-budget, ordered-index and batch checks in `verification.txt`.

   ```bash
   python3 eval/check_served_port.py /path/to/outputs > /path/to/outputs/verification.txt
   ```

Verify that the patch applies to the original image sources and that the replay can reproduce the worker observations. Use the bundled verifier for cross-record checks. An absent service, missing trace or failed request leaves the integration result unverified. [Served-port verifier](../eval/check_served_port.py)
