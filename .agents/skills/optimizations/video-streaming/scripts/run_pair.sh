#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
# Run from the Framework root on the Docker host with an idle GPU.
set -euo pipefail
umask 077
skill=$(cd "$(dirname "$0")/.." && pwd)
if [[ ! -f nim/examples/streaming_rest.py ]]; then
    echo "Run from the Cosmos Framework root." >&2
    exit 1
fi
gpu=${GPU_ID:-0}
if [[ $# == 1 && $1 == --build-only ]]; then
    build_only=true
else
    build_only=false
    options=$(python3 "$skill/scripts/benchmark.py" --check-options "$@")
    read -r task second_window <<<"$options"
    case "$task" in
        current) config=ring.json; probe_after=16 ;;
        lag3) config=ring_lag3.json; probe_after=6 ;;
        *) echo "$options"; exit 0 ;;  # argparse --help
    esac
fi
models=${MODEL_ROOT:-"$HOME/cosmos3-models"}
base=${BASE_IMAGE:-cosmos3-oss:local}
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/window-pair.XXXXXX")
echo "Run directory: $out"
docker image inspect --format '{{.Id}}' "$base" >"$out/base-image.txt"
# Build a separate, untagged diagnostic layer. Leave the source checkout and original image intact.
docker build --load --network=none --build-arg "BASE=$base" --iidfile "$out/image.id" \
    -f - "$skill/scripts" <<'DOCKERFILE'
ARG BASE
FROM ${BASE}
USER root
COPY instrument.py /tmp/instrument.py
RUN python3 /tmp/instrument.py "$(python3 -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent/"v1/core/sched/scheduler.py")')"
USER nvs:1000
DOCKERFILE
if [[ $build_only == true ]]; then
    cat "$out/image.id"
    exit 0
fi
mkdir -p "$models/home"
models=$(cd "$models" && pwd)
uv run --no-config --python 3.12 --script "$skill/scripts/replay.py" --help >/dev/null
docker run --rm --network none --gpus "device=$gpu" --user "$(id -u):$(id -g)" \
    -v "$models:/models" "$base" sh -eu -c '
        nvidia-smi --query-gpu=uuid,name,memory.free --format=csv
        users=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        test -z "$users" || { echo "GPU busy. Use an idle GPU." >&2; exit 1; }
        df -h /models
        test -w /models/home
        python3 - << "PYTHON"
import fcntl, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory(dir="/models") as probe:
    lock = Path(probe, "lock")
    with lock.open("x") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        link = Path(probe, "link")
        link.symlink_to(lock.name)
        assert link.is_file()
PYTHON
    '
cleanup() {
    if [[ -s "$out/cid" ]]; then
        local id
        id=$(cat "$out/cid")
        docker stop -t 30 "$id" >/dev/null || true
        docker logs "$id" >"$out/engine.log" 2>&1 || echo "Log capture failed" >&2
        docker rm "$id" >/dev/null
    fi
}
trap cleanup EXIT
trap 'exit 130' HUP INT TERM
docker run -d --name "cosmos-${out##*/}" --cidfile "$out/cid" \
    --user "$(id -u):$(id -g)" --gpus "device=$gpu" --ipc host \
    --ulimit memlock=-1 --ulimit stack=67108864 -p 127.0.0.1::8000 \
    -v "$models:/models" -e HOME=/models/home -e COSMOS3_MODEL__WORKSPACE=/models \
    -e COSMOS3_MODEL_TYPE=reasoner -e COSMOS3_CORE__MODEL_VARIANT=nano \
    -e COSMOS3_CORE__PRECISION=bf16 -e COSMOS3_SPECULATIVE__METHOD=none \
    -e COSMOS3_STREAMING__ENABLED=true -e COSMOS_SKILL_IDLE_RESET_AFTER="$probe_after" \
    "$(cat "$out/image.id")" >/dev/null
cid=$(cat "$out/cid")
url="http://$(docker port "$cid" 8000/tcp)"
deadline=$((SECONDS + 1800))
until [[ $(curl -s --max-time 5 -o /dev/null -w "%{http_code}" "$url/health") == 200 ]]; do
    if (( SECONDS >= deadline )) || [[ $(docker inspect --format '{{.State.Running}}' "$cid") != true ]]; then
        echo "Reasoner failed readiness. Inspect $out/engine.log." >&2
        exit 1
    fi
    sleep 5
done
for arm in warmup baseline candidate; do
    window=4
    frames=26
    if [[ $arm == warmup ]]; then frames=2; fi
    if [[ $arm == candidate ]]; then window=$second_window; fi
    uv run --no-config --python 3.12 --script "$skill/scripts/replay.py" \
        --url "$url" \
        --task "$task" \
        --config "$skill/assets/$config" \
        --window "$window" \
        --frames "$frames" \
        --out "$out/$arm.json"
done
trap - EXIT
cleanup
python3 "$skill/scripts/benchmark.py" \
    --baseline "$out/baseline.json" \
    --candidate "$out/candidate.json" \
    --expect-probe "$probe_after" \
    --log "$out/engine.log" \
    --out "$out/analysis" "$@"
