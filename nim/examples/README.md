# Send a request to the OSS container

Use this path when a Generator or Reasoner is already running. Ask the service owner for its runtime and a base URL reachable from your client. The README's local Docker launch publishes `http://127.0.0.1:8000`. Set `COSMOS_URL` to the supplied URL for a remote server, including its port and omitting `/v1`. Run the commands from `nim/`. The client host needs Bash, `curl`, `python3` for Reasoner model discovery, and [uv](https://docs.astral.sh/uv/getting-started/installation/). The helper selects Python 3.12 for the request client. To start a server yourself, see the [one-shot smoke test](../README.md#run-a-smoke-test) or [persistent launch](../README.md#2-start-the-server).

For a remote service, replace the example address with the URL supplied by its owner and export it in the shell that runs the helper.

```bash
export COSMOS_URL=https://cosmos.example.org:8443
```

On first use, uv may download Python 3.12 and the packages for your chosen client. To prepare an offline client, run the matching `uv run` invocation from [the helper](first_request.sh) while connected, replacing the `python -m examples…` portion and its arguments with `python -V`. Keep that interpreter and uv cache on the client host. Subsequent requests can use `UV_OFFLINE=1`.

## Generator

```bash
bash examples/first_request.sh generator
```

The helper prints a fresh attempt directory before checking `/v1/health/ready`. After a successful POST to `/v1/infer`, open `vision.mp4` in that directory. Compare `num_frames` in `request.json` with `video.frames` in `result.json` from the same directory. The bundled request asks for 189 frames. A verified H200 response recorded HTTP 200 and 189 decoded frames. A failed readiness probe leaves `readiness.http` with the status (000 means no HTTP response). For a submitted request, inspect `request.json` and `result.json` for the HTTP status or error.

| Output                                           | Example case IDs                                                           | Where to change the input                                                                                                                                                                                                                                  |
| ------------------------------------------------ | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Video or image                                   | `t2v`, `i2v`, `v2v`, `t2i`                                                 | [Text to video](t2v.py), [image to video](i2v.py), [video to video](v2v.py), [text to image](t2i.py). The runner selects 480p by default and also accepts `--resolution 720`.                                                                              |
| Video guided by a control                        | `transfer_precomputed_edge`, `transfer_multi_edge_depth_seg`               | [Transfer inputs and prompts](transfer.py)                                                                                                                                                                                                                 |
| Predicted motion or actions                      | `action_forward_dynamics_left`, `action_policy`, `action_inverse_dynamics` | [Action requests](action.py). Inspect the returned video or `action.json` according to the case.                                                                                                                                                           |
| Four-step generation or DROID policy             | `t2i-4step`, `i2v-4step`, `edge-droid`, `nano-droid`                       | [Specialist case definitions](generator_cases.py). Use `super-t2i-4step`, `super-i2v-4step`, or the corresponding DROID variant.                                                                                                                           |
| Synchronized camera views, optionally with LiDAR | `multiview`, `multiview-lidar`                                             | Use the `multiview` variant. The [daytime sample guide](assets/multiview/README.md) describes the seven cameras, controls, checksums, and cache. The LiDAR case downloads an additional archive. Each case can run offline once its own inputs are cached. |

Passing `all` runs ordinary Generator cases. Select specialist cases explicitly. The image-to-video and streaming examples use the mountain-road photo from the [NVIDIA Cosmos Cookbook](https://github.com/NVIDIA/cosmos/blob/c2392d18924ac9df26d0d7c3cb6731f9926abcd2/cookbooks/cosmos3/generator/audiovisual/assets/images/image2video/car_driving.jpg).

## Reasoner

```bash
bash examples/first_request.sh reasoner
```

The helper checks `/health`, then gets the served model ID from `/v1/models`. A typical reply contains `{"data":[{"id":"nvidia/cosmos3-nano-reasoner"}]}`. Edge and Super endpoints advertise their own IDs. When you know the served ID, export `COSMOS_MODEL` to use it directly. The helper then skips discovery and its `models.http` diagnostic. If the bundled robot JPEG is a Git LFS pointer, run `git lfs pull --include="nim/examples/assets/*"` from the Framework checkout root and retry.

A successful attempt prints the caption and saves `request.json`, `response.txt`, `response.json`, and `result.json` in the printed directory. A failed probe leaves its status in `readiness.http` or `models.http`. A blank reply or rejected inference request leaves an error in `result.json` and no caption. Set `OUTPUT_DIR` to choose a destination. Each retry gets a fresh case directory, including when you reuse that setting.

When you pass the same `--output-root` to a direct caption or Generator client, a retry replaces the selected case’s output in place. If local media cannot be loaded, the case’s `result.json` records `stage: preparation` and the error. The previous request and response files are cleared, and the result contains no HTTP status because preparation failed before submission. Omit `--output-root` to give each run its own directory, including overlapping runs.

For other cases, the underlying clients accept `--list`, `--url` and `--output-root`. Pass the service URL explicitly when using them directly (their default port is 18000). Use `EXAMPLES_HEALTH_PATH=/health` for the standalone Reasoner. [Generator runner](run_generator.py) · [Reasoner runner](run_reasoner.py)

| Task                                | Case ID                                          | Input and expected result                                                                                                                                |
| ----------------------------------- | ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Caption an image or video           | `image_caption`, `video_caption`                 | [Chat Completions requests](reasoner.py) use bundled media. The video example requests 4 FPS. Read the caption under `reasoner_<case>/response.txt`.     |
| Use the Responses API               | `responses_image_caption`                        | [Image caption request](reasoner_responses.py) with saved text and response JSON.                                                                        |
| Stream one caption token by token   | `streaming_image_caption`                        | [Streaming chat request](reasoner_stream.py). The client prints the answer as it arrives.                                                                |
| Send successive frames to a session | `streaming_frames`, `streaming_frames_with_text` | Start the Reasoner with `COSMOS3_STREAMING__ENABLED=true`. Inspect the per-frame replies in the [session runner](reasoner_streaming.py)'s `result.json`. |

For your own video stream, use the [REST client](streaming_rest.py) or [WebSocket client](streaming_ws.py). WebSocket clients also need the `websockets` package. See [Reasoner optimizations](../docs/reasoner-optimizations.md) for the memory and scheduling effects of enabling frame sessions.
