# Configure or adapt a streaming session

The [Framework image](../../../../../nim/Dockerfile) applies the [streaming patch](../../../../../nim/patches/vllm/streaming-cosmos3.patch) to [vLLM 0.32.0](../../../../../nim/engine-base/Dockerfile). Keep the patch with its matching engine build.

## Implement a client

1. Create one session per camera with `POST /v1/streaming/sessions` and [this request](../assets/session.json). Save `session_id` and the returned history settings.
2. Send JPEG bytes to `POST /v1/streaming/sessions/{id}/frame`. To add [frame-specific text](prompting.md#put-each-instruction-in-the-right-place), send JSON with `image_b64` and `text` instead. Wait for each answer and check `frame_index` advances by one.
3. Call `DELETE /v1/streaming/sessions/{id}` during cleanup, including on error. Verify the ID and frame count. Route all requests to the worker that holds the session. If it fails, start a fresh session from known inputs.

See the [REST handlers](../../../../../nim/cosmos3_serving/streaming/rest_router.py) or the [WebSocket example](../../../../../nim/examples/streaming_ws.py). For WebSocket, open one connection per camera at `/v1/streaming/ws`. Send `create`, wait for `created`, exchange frames and replies, then send `delete` and wait for `closed`.

## Size a session

Set `COSMOS3_STREAMING__ENABLED=true` before starting the server. The [server defaults](../../../../../nim/cosmos3_serving/configs/reasoner.py) are two sessions and eight recent images each. Change `COSMOS3_STREAMING__MAX_SESSIONS` and `COSMOS3_STREAMING__MAX_VIDEO_SEGMENTS` for the workload. Start with the default 16-bit BF16 cache precision.

**Check what the server accepted.** Omitting `retention` inherits the server window. Sending a partial object without `max_video_segments` selects the engine default of 30. Set the window explicitly when overriding history. Compare `GET /v1/streaming/config` with `events[0].reply.retention` in the replay.

Before opening another camera, check [three independent limits](../../../../../nim/cosmos3_serving/streaming/serving.py).

| Limit                   | Rule                                                                                                                                                        | Example                                                                                                                                      |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Camera slots and images | Require a free slot and twice the sum of all requested windows within `COSMOS3_MULTIMODAL__MAX_IMAGES_PER_PROMPT`.                                          | With 40 images and active windows of 10 and 6, a window of 4 fits. A window of 6 needs 44. Wait for a camera to finish if six are essential. |
| Conversation and reply  | `max_session_tokens + sampling.max_tokens` must be strictly less than `max_model_len`.                                                                      | For a limit of 8,192, the sum 7,168 + 1,024 leaves no room. Try 6,000 + 1,024.                                                               |
| Position range          | `max_session_tokens` must stay strictly below `reprefill_threshold × max_position_embeddings` so a reset can finish without immediately triggering another. | At 0.2 × 32,768 the limit is 6,553.6. A 6,000-token budget fits. Use the engine length when the trained range is unavailable.                |

Start with the default reset threshold of 0.7. Keep it strictly between zero and one. If previous replies dominate current observations, try a smaller `max_text_tokens` budget and recheck ongoing events. It limits removable text independently of the image window.

## Adapt another model

**Fine-tune of a supported model.** Mount the checkpoint in the container, set `COSMOS3_MODEL__MODEL_PATH` to its container path and use `COSMOS3_SPECULATIVE__METHOD=none` to test the model alone. Check [compatibility](../../../../../nim/cosmos3_serving/model/model_source.py), image processing, chat formatting and stop tokens. Compare two successive turns with a fresh request containing the same pictures and first reply before tuning memory.

**Different architecture.** The [scheduler](../../../../../nim/patches/vllm/streaming-cosmos3.patch) assumes synchronous execution, pipeline and data parallel sizes of one, three-axis rotary positions (mRoPE) and one group of layers sharing a cache layout. If any assumption fails, keep the guard in place. Send a bounded list of recent picture–answer pairs as a fresh request while developing the port.

| Model difference                         | Required change                                                                                                                                                                                                                                                                                         |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One position number per token            | Track a single coordinate instead of time, height and width. During [eviction](../../../../../nim/patches/vllm/streaming-cosmos3.patch) preserve surviving positions. At [reset](../../../../../nim/patches/vllm/streaming-cosmos3.patch) rebuild the retained input and recompute the cache from zero. |
| Multiple cache groups                    | Translate each removal into valid whole blocks separately for each group. Update all groups together or roll back.                                                                                                                                                                                      |
| An encoder that processes frames jointly | Check whether appending a picture changes earlier image features. Recompute affected pictures if it does.                                                                                                                                                                                               |

Compare the [upstream scheduler](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/core/sched/scheduler.py#L1650-L1692) with [Cosmos session updates](../../../../../nim/patches/vllm/streaming-cosmos3.patch). Compare the token IDs and image order against a fresh request rendered with the same chat template. Test a removal that crosses block boundaries and [both reset cases](../../../../../nim/patches/vllm/streaming-cosmos3.patch). When the frame already has an answer, discard the extra token produced while rereading. When a queued picture still needs an answer, keep its first token.

Run the [position](../../../../../nim/tests/test_streaming_mrope_tracker.py), [history](../../../../../nim/tests/streaming/test_streaming_reprefill_transcript.py) and [storage](../../../../../nim/tests/streaming/test_streaming_encoder_storage.py) tests with the patched engine. Verify images remain aligned, cameras stay isolated and closing a session releases its memory. Recheck [latency and event quality](benchmark.md#compare-history-windows) under concurrent load.

## If a one-token answer disappears from history

Only investigate this if you change reply limits or engine code and a later question depends on an earlier answer.

The [service](../../../../../nim/cosmos3_serving/streaming/session.py) can send a word as soon as the model chooses it. The model normally reads that word back on the next generation step. If `max_tokens=1` ends generation immediately after a single-token “Yes”, that extra step may never run. In that case the engine leaves the unprocessed final token out of the next input. The client sees “Yes”, but the saved conversation ends before that word.

For the bundled Yes/No tasks, keep the two-token allowance while testing. To diagnose a port, inspect `_fold_keep_end` in the local patch. Compare the generated token IDs with those retained in the next input. Check both a one-token answer and an answer followed by an end marker. The [Framework code](../../../../../nim/patches/vllm/streaming-cosmos3.patch) and [turn-ending tests](../../../../../nim/tests/test_streaming_turn_end_patch.py) show the distinction.
