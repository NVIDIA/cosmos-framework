---
name: video-streaming
description: >-
  Use when a vision-language model should answer successive camera frames,
  retain history in a video session, correct stale captions, tune latency and
  memory, or recover from a cache reset. Includes a REST replay and WebSocket
  guidance for Cosmos3 Reasoner. For token-by-token chat output or video
  generation, use the corresponding inference workflow.
license: OpenMDW-1.1
---

<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Stream video frames to a vision-language model

Open one conversation (a **session**) per camera. Send a picture and wait for the answer. That exchange is one **turn**. Repeat for each new picture. In the [robot video](assets/video_caption.mp4), you can ask for a live caption or track when the green ring on the robot’s wrist disappears.

## When to use this skill

Use a session when each new picture needs an answer and earlier pictures help. The Cosmos3 Reasoner example keeps recent images and replies on the same worker. It reuses image features and the model’s saved attention calculations (the **KV cache**), so you avoid resending and processing overlapping history. This costs GPU memory per camera. Long replies can still dominate latency.

Use independent requests for unrelated images, a video request for one answer about a clip, or [streaming chat output](../../../../nim/examples/reasoner_stream.py) to display a single answer as it arrives.

For another model, [check session support](references/engine.md#adapt-another-model) before using the example client. If the service only supports independent requests, include a bounded history with each new frame.

## Read this first

1. **Choose the task.** Decide whether the answer should describe the latest image, a change or a past observation. This determines both the prompt and how much history to keep.
2. **Set the working directory.** Run each Bash block from the root of the [Cosmos Framework checkout](../../../../nim/README.md). If the skill is installed separately, substitute its absolute path for `.agents/skills/optimizations/video-streaming`. Use a fresh `--out` path per run.
3. **Choose the runtime.** The client reads the bundled VP9 clip on CPU and sends individual JPEG frames to the server. For the client, install [uv](https://docs.astral.sh/uv/getting-started/installation/). The [replay script](scripts/replay.py) pins Python 3.12 and its packages. The first run needs download access or a populated cache. For local serving see [GPU setup and Make preview](references/benchmark.md#test-a-local-server). With only Python and this folder, [practice scoring](references/benchmark.md#score-a-recording).

## Write the prompt for the stream

The model sees your new picture alongside earlier pictures and its own replies. It may repeat a previous caption even after the scene changes. **Explain that each turn adds one image, name the image to answer about and give earlier images a specific purpose.**

For live captions, try the prompt from the [sample request](assets/session.json).

> You are watching a video stream. Each turn adds one image in time order. Focus on the latest image. Use earlier images only to judge motion. Your earlier captions can be wrong. Recheck details before repeating them. After a scene cut, drop details from the old scene. Describe the main action visible now in one short sentence.

Put the lasting task and answer format in `system_prompt`. The [NIM message builder](../../../../nim/cosmos3_serving/streaming/chunking.py) includes `question` with the first picture only. Later pictures can carry new `text` such as a timestamp. Show the desired format from the first turn. An earlier answer can become an example for later ones.

| Task                            | What to tell the model                                               | What to check                                                                                 |
| ------------------------------- | -------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Caption                         | Recheck details in the latest image before repeating them.           | A new scene clears old details. An unchanged scene can have the same caption.                 |
| [Alert](assets/ring.json)       | Say Yes only for a complete green ring. Say No if cropped or absent. | The alert starts and clears at the right time.                                                |
| [Memory](assets/ring_lag3.json) | Answer about the image three observations ago.                       | On the fourth image, answer about the first. A latest-image-only rule would defeat this task. |

See [prompt examples and fixes](references/prompting.md) for motion, reminders and answers that get stuck.

## Try the video client

The [replay](scripts/replay.py) uses the open-source NIM [JPEG sampler](../../../../nim/examples/streaming_ws.py) and [REST loop](../../../../nim/examples/streaming_rest.py). Both commands use the same video and caption prompt. The client opens a session, sends 12 pictures sampled at two frames per second (FPS) and closes it.

**Check the client on CPU.** The fixture simulates server replies. It tests sampling, ordering and cleanup without a model.

```bash
uv run --no-config --python 3.12 --script .agents/skills/optimizations/video-streaming/scripts/replay.py \
    --fixture \
    --out outputs/fixture.json
```

Expect `fixture OK`. In `outputs/fixture.json` check `ok: true`, one session ID, replies numbered 0–11 and a close count of 12.

**Get real captions.** Replace the address below with a running streaming Reasoner’s base URL without `/v1`. Replay requires HTTP 200 from `/health` and `/v1/streaming/config` before it opens the session.

```bash
uv run --no-config --python 3.12 --script .agents/skills/optimizations/video-streaming/scripts/replay.py \
    --url http://127.0.0.1:8000 \
    --out outputs/live.json
```

Expect `live OK`. Compare `reply.text` with the video at `source_time_s`. To adapt the run, pass `--video` for your clip, `--frames` for the observation count and `--config` for your edited copy of the request. Keep one picture in flight per camera.

## Tune memory and response time

1. **Choose what to sample.** Inspect timestamps and image fingerprints (`jpeg_sha256`). On the bundled 4 FPS clip, requesting 3 or 4 FPS selects identical pictures. Try 2 versus 4. More history cannot recover a skipped event.
2. **Set the window.** Start with seconds of useful history × sampled FPS, rounded up. Two seconds at 2 FPS suggests `--window 4`. This sets `retention.max_video_segments`, the target number of recent image turns. A separate budget limits the entire conversation in tokens, the units the model uses to represent images and words.
3. **Fit the workload.** For alerts, try a Yes/No reply before lowering image resolution. A short reply can save generation time while preserving small details in the image. If old captions linger, test a smaller `max_text_tokens` budget. If events disappear too early, check whether the relevant pictures survived. Before adding cameras, check [session slots, image capacity and token limits](references/engine.md#size-a-session).
4. **Change one thing per comparison.** For a new checkpoint, verify the same images and instructions work in a fresh request first. For a new architecture, [check cache and position support](references/engine.md#adapt-another-model). Until supported, resend a bounded set of recent pictures and answers with each request.

## Verify the output

As older pictures leave memory (**eviction**), the remaining inputs keep their original position numbers. Eventually the numbers approach the model’s limit. The server then rebuilds its cache by reading the remaining pictures and text from position zero. This **reset**, called re-prefill, keeps the session open but can delay the next answer.

Consider a traffic camera. Cars are standing still. An earlier reply mentioned a collision. Without that clue, the model may now describe a traffic jam. In development, changing only earlier replies sometimes changed the next alert even with identical pictures.

- **Measure the benefit.** Compare a session with fresh requests containing the same recent pictures and replies. Repeat the unchanged setup first to measure normal variation. At the intended camera count, measure complete reply times, missed deadlines and peak memory. A quicker first word may save little time on a complete alert.
- **Check quality.** [Test current and remembered observations](references/benchmark.md#compare-history-windows). Check when events start, whether ongoing events survive a reset and whether alerts clear. Inspect the first reply after every reset because overall timing can hide a long pause.
- **Decide.** Set accuracy and delay limits in advance. Keep the smaller window only if it improves response time, meets both limits and adds no misses or false alarms. Confirm on unseen videos. If limits or reset evidence are missing, report the trade-off and leave the choice open.

## Troubleshoot a session

| Symptom                       | What to do                                                                                                                                                                                    |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Creation fails                | Check `GET /v1/streaming/config`. Omit `model` or copy its exact value. For capacity errors, verify the [requested window](references/engine.md#size-a-session). Expect HTTP 201 on creation. |
| Captions stick after a change | Try the same image in a fresh session. If that works, [test the prompt](references/prompting.md#fix-a-repeated-answer) before changing memory settings.                                       |
| A frame times out             | A retry could submit it twice. If the last confirmed frame is uncertain, close and restart from known inputs. Verify numbering restarts at zero.                                              |

## Reference files

- [Choose and test a prompt](references/prompting.md)
- [Implement the client, size the server or port another model](references/engine.md)
- [Run a benchmark or score a recording](references/benchmark.md)

## Things not obvious from the docs

The sampling rate selects pictures from the source video. Replay sends each one as soon as the previous answer arrives. To test whether a server can keep up with live cameras, send pictures at their real arrival times and count late or dropped frames.

## Related skills

[OSS serving and host setup](../../inference/nim-serving/SKILL.md) · [Packaged NIM deployment](https://github.com/NVIDIA/cosmos/blob/main/skills/cosmos3-inference-nim/SKILL.md)
