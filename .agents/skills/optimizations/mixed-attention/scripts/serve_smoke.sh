#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# One guarded text-to-video request on four dedicated GPUs.
set -euo pipefail
skill=$(cd "$(dirname "$0")/.." && pwd)
if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash scripts/serve_smoke.sh OUTPUT_DIR [RECIPE.json]" >&2
    exit 2
fi
out=$1
recipe=${2-"$skill/assets/flash.json"}
python3 - "$recipe" <<'CHECK'
import json
import sys

with open(sys.argv[1]) as stream:
    recipe = json.load(stream)
if not isinstance(recipe, dict) or not recipe:
    raise SystemExit("Expected a nonempty attention config object")
CHECK
mkdir -p "$(dirname "$out")"
mkdir "$out"
cp -- "$recipe" "$out/recipe.json"
for tool in python3 vllm curl ffprobe setsid nvidia-smi; do command -v "$tool" >/dev/null; done
: "${HF_TOKEN:?Set a token with access to the guardrail checkpoint}"
processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n $processes ]]; then
    echo "GPU processes detected. Use an idle dedicated node." >&2
    exit 1
fi
python3 - <<'PY'
import inspect
import socket
from importlib.metadata import version

import torch
from huggingface_hub import HfApi
from vllm_omni.diffusion.attention.strategy import AttentionStrategy
from vllm_omni.entrypoints.omni import Omni  # Check engine imports before loading weights.

for name in ("vllm", "torch", "flash-attn-4", "cosmos-guardrail"):
    print(name, version(name))
if "additional_schedules" not in inspect.signature(AttentionStrategy).parameters:
    raise SystemExit("Install a build with named schedules")
if torch.cuda.device_count() != 4 or len({torch.cuda.get_device_name(i) for i in range(4)}) != 1 or any(
    torch.cuda.get_device_capability(i) not in {(9, 0), (10, 0), (10, 3)} for i in range(4)
):
    raise SystemExit("Expose four supported GPUs")
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 8000))
for model in ("nvidia/Cosmos3-Nano", "nvidia/Cosmos-1.0-Guardrail"):
    HfApi().auth_check(repo_id=model, token=True)
PY
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=1800 setsid vllm serve nvidia/Cosmos3-Nano \
    --omni \
    --host 127.0.0.1 \
    --port 8000 \
    --init-timeout 1800 \
    --stage-init-timeout 1800 \
    --cfg-parallel-size 2 \
    --ulysses-degree 2 \
    --diffusion-attention-config "$(cat "$out/recipe.json")" \
    >"$out/server.log" 2>&1 < /dev/null &
pid=$!
cleanup() {
    kill -TERM -- "-$pid" 2>/dev/null || true
    for _ in {1..30}; do
        kill -0 -- "-$pid" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
echo "$pid" > "$out/server.pid"
url=http://127.0.0.1:8000
deadline=$((SECONDS + 1800))
until curl -fs --max-time 3 "$url/health" >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "Server failed or timed out. Inspect $out/server.log" >&2
        exit 1
    fi
    sleep 5
done
curl -fsS --max-time 1830 "$url/v1/videos/sync" \
    -H 'Accept: video/mp4' \
    -F 'model=nvidia/Cosmos3-Nano' \
    -F 'prompt=A red toy train slowly circles a wooden track in a sunny room.' \
    -F 'size=1280x720' \
    -F 'num_frames=189' \
    -F 'fps=24' \
    -F 'num_inference_steps=35' \
    -F 'guidance_scale=6.0' \
    -F 'flow_shift=10.0' \
    -F 'extra_params={"use_resolution_template":false,"use_duration_template":false,"guardrails":true}' \
    -F 'seed=42' \
    -o "$out/video.mp4"
ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=width,height,nb_read_frames,avg_frame_rate -of json \
    "$out/video.mp4" > "$out/probe.json"
python3 - "$out/probe.json" <<'PY'
import json
import sys
from fractions import Fraction

with open(sys.argv[1]) as stream:
    video = json.load(stream)["streams"][0]
if (video["width"], video["height"], int(video["nb_read_frames"]), Fraction(video["avg_frame_rate"])) != (
    1280, 720, 189, 24
):
    raise SystemExit(f"Unexpected video: {video}")
print("PASS 1280x720, 189 frames at 24 fps")
PY
