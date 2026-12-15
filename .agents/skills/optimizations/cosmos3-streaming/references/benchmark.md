# Test streaming quality and latency

Use the [working directory and paths](../SKILL.md#read-this-first) for your checkout. To assess a speedup, use the same model, input pictures, prompt and traffic load. Change only the setting under test.

## Score a recording

With only Python 3 and the skill folder, use the [synthetic example](../assets/paired.csv) to compare two configurations. Run this from the skill folder or the checkout. In each row `truth` is the correct answer, `baseline` the current system and `candidate` the proposed change. One means Yes and zero means No. `first_exposed=1` marks the first answer after the service [reread its remaining history](../SKILL.md#verify-the-output).

```bash
(
    set -eu
    skill=.agents/skills/optimizations/cosmos3-streaming
    [[ -f "$skill/scripts/compare.py" ]] || skill=.
    python3 "$skill/scripts/compare.py" \
        "$skill/assets/paired.csv" \
        --out outputs/comparison.json
)
```

Expect 16 pairs in `outputs/comparison.json`. Check `pre` for differences before the reset. Look up `first_exposed=1` in the CSV to compare the first delay separately from the ordinary median (`other_warm`).

In `first_eight`, compare recall, the fraction of event frames detected. Here the candidate misses two frames of an ongoing event and raises a false alarm. Keep the baseline if recall must hold. On another clip, check which earlier pictures and replies survived the reset before changing the prompt.

## Test a local server

**Preview on CPU.** With Make installed, print the [two-image test](../../../../../nim/Makefile) without starting Docker or downloading weights.

```bash
(
    set -eu
    mkdir -p outputs
    UV_NO_CONFIG=1 make -C nim -n reasoner-smoke-e2e \
        RC=cosmos3-oss:local \
        VARIANT=nano \
        PRECISION=bf16 \
        GPUS=0 \
        MODEL_ROOT="$HOME/cosmos3-models" \
        REASONER_CASE=streaming_frames_with_text \
        TEST_OUTPUT_ROOT="$PWD/outputs/smoke" > outputs/smoke.txt
)
```

Inspect `outputs/smoke.txt` for `COSMOS3_STREAMING__ENABLED=true`, the `/health` wait, `streaming_frames_with_text`, the output path and container cleanup. Stop here for a preview.

**Prepare a GPU for live tests.** Use an idle, allocated NVIDIA GPU on Linux with a CUDA 13-compatible driver, Docker GPU access, Buildx, Make, curl, `file`, Python 3 and uv. Check `nvidia-smi` and the [disk, write, lock and symlink requirements](../../../../../nim/README.md#prerequisites). The examples use GPU 0 and `$HOME/cosmos3-models`. The [Framework guide](../../../../../nim/README.md#model-memory-requirements) lists 23.1 GiB of GPU memory and 24 GiB of host memory for Nano BF16. Leave extra space for concurrent streams, downloads and build files. A cold cache requires access to NVIDIA’s registry.

Check `docker image inspect cosmos3-oss:local`. If the matching image is missing, run `make -C nim build` from the Framework root.

**Run the two-image test.** The [client](../../../../../nim/examples/reasoner_streaming.py) asks about a robot and then a road. The Make target waits up to 1,800 seconds for readiness and removes its own container on exit. On failure inspect `client.log` in the new smoke directory.

```bash
(
    set -euo pipefail
    for photo in robot_153.jpg car_driving.jpg; do
        test "$(file -b --mime-type "nim/examples/assets/$photo")" = image/jpeg
    done
    mkdir -p outputs
    out=$(mktemp -d "$PWD/outputs/smoke.XXXXXX")
    UV_NO_CONFIG=1 make -C nim reasoner-smoke-e2e \
        RC=cosmos3-oss:local \
        VARIANT=nano \
        PRECISION=bf16 \
        GPUS=0 \
        MODEL_ROOT="$HOME/cosmos3-models" \
        REASONER_CASE=streaming_frames_with_text \
        TEST_OUTPUT_ROOT="$out/results" 2>&1 | tee "$out/client.log"
    cat "$out/results/reasoner_streaming_frames_with_text/result.json"
)
```

Check for two nonempty answers indexed 0 and 1, a matching session ID and `closed.frames` equal to 2. The second caption should describe the road.

## Compare history windows

After GPU setup, the [runner](../scripts/run_pair.sh) starts a temporary Nano BF16 Reasoner, waits up to 1,800 seconds for HTTP 200 from `/health`, warms up, replays the same 26 pictures twice and stops its container. Its [diagnostic image](../scripts/instrument.py) forces a reset during the short clip. Use a longer video and natural resets to measure typical reset frequency. Check `engine.log` on failure.

Choose one task. Both use [labels](../assets/ring.csv) for the same 26 pictures. Review the labels before making a deployment decision.

- [Current view](../assets/ring.json) asks whether the complete green ring is visible now. Check that the alert clears at picture 22. The reset follows answer 16.
- [Delayed view](../assets/ring_lag3.json) asks about three observations earlier. The reset follows answer 6, just before the [ring reappears](prompting.md). The first three replies are excluded. Inspect `history_changes` for the seven cases where answering from the latest picture would be wrong.

Run a **control** first. This repeats the four-image window to measure ordinary variation. Replace `lag3` with `current` in both commands for the current view.

```bash
bash .agents/skills/optimizations/cosmos3-streaming/scripts/run_pair.sh --control --task lag3
```

Read `repeatability` in `analysis/report.json`. If an apparent speedup is no larger than normal variation, repeat in reversed order using your own traces. A control makes no recommendation.

Then compare a window of four pictures with a window of two. Replace the illustrative 90% accuracy floor and 250 ms deadline with application requirements. The deadline applies to the first complete reply after each reset. If either limit is unknown, omit it. The scorer will report measurements without selecting a winner.

```bash
bash .agents/skills/optimizations/cosmos3-streaming/scripts/run_pair.sh \
    --task lag3 --min-accuracy 0.90 --max-first-ms 250
```

Read `analysis/paired.csv` and `analysis/report.json` in the printed directory. Require the same reset points and eight replies after each reset. Check accuracy across all scored answers, those first eight replies and, for `lag3`, `history_changes`. If the baseline misses a limit or fails to correctly detect both Yes and No in each group, the comparison is inconclusive.

Advance to unseen clips only if the smaller window meets the limits, adds no misses or false alarms in those groups, reduces the ordinary median and does not raise the overall 95th percentile. Time full HTTP replies with `client_ms`. A single long wait can hide above that percentile.

## Use your own video

1. Adapt the [current](../assets/ring.json) or [delayed](../assets/ring_lag3.json) Yes/No request. Run `bash .agents/skills/optimizations/cosmos3-streaming/scripts/run_pair.sh --build-only`. Use the printed image ID in the [standalone Reasoner launch](../../../../../nim/README.md#2-start-the-server), enable `COSMOS3_STREAMING__ENABLED=true` and leave `COSMOS_SKILL_IDLE_RESET_AFTER` unset to observe natural resets.
2. [Replay](../SKILL.md#try-the-video-client) twice in fresh sessions. Keep `--video`, `--config`, `--frames` and `--task current` or `--task lag3` identical. Keep `--window` identical for a control. To test a smaller window, change only that setting. Save the traces and the server log through both closes. Stop your test container when finished. Label the actual sampled pictures using [these columns](../assets/ring.csv). The scorer applies the delay.
3. Replace the paths below with your files and a fresh output directory. Add the same two acceptance limits to request a decision, or `--control` for equal windows.

```bash
python3 .agents/skills/optimizations/cosmos3-streaming/scripts/benchmark.py \
    --baseline outputs/baseline.json \
    --candidate outputs/candidate.json \
    --labels outputs/labels.csv \
    --log outputs/engine.log \
    --out outputs/analysis
```

The [scorer](../scripts/benchmark.py) matches logs by session. If the reset happened after picture i was answered, check reply i + 1. If picture i was waiting for an answer, check reply i. Ordinary server logs lack this distinction. Never infer it from a latency spike.

## Check the tools on CPU

```bash
uv run --no-config --python 3.12 --script .agents/skills/optimizations/cosmos3-streaming/eval/test_measurement.py -v
```

**Verified on Linux x86-64, 2026-12-14.** The 16 CPU tests with simulated answers, the fixture, scoring example and Make preview passed in the source workflow with Python 3.12 and uv 0.11.25. **Unverified.** The live GPU benchmark and full Cosmos evaluation matrix have yet to run.
