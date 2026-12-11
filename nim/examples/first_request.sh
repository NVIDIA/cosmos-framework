#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
# Run from nim/ against an existing endpoint. OUTPUT_DIR is relative to nim/.
set -eu

case "${1:-}" in
    reasoner) case_id=reasoner_image_caption; ready=/health ;;
    generator) case_id=t2v; ready=/v1/health/ready ;;
    *) echo "Usage: bash examples/first_request.sh {reasoner|generator}" >&2; exit 2 ;;
esac
url=${COSMOS_URL:-http://127.0.0.1:8000}
url=${url%/}
root=${OUTPUT_DIR:-examples/outputs}
mkdir -p "$root"
root=$(cd "$root" && pwd)
# Honor an explicit destination on its first use, including a shared parent
# holding unrelated files. Reserve the case atomically for concurrent callers.
if [ -n "${OUTPUT_DIR:-}" ] && mkdir "$root/$case_id" 2>/dev/null; then
    out=$root
else
    out=$(mktemp -d "$root/attempt.XXXXXX")
    mkdir "$out/$case_id"
fi
artifacts=$out/$case_id
echo "Attempt directory: $artifacts"

probe() {
    local route=$1 body=$2 status_file=$3 status
    if ! curl --silent --show-error --max-time 10 --output "$body" \
        --write-out '%{http_code}\n' "$url$route" > "$status_file"; then
        echo "Could not reach $url$route. See $status_file" >&2
        return 1
    fi
    status=$(cat "$status_file")
    if [ "$status" != 200 ]; then
        echo "$url$route returned HTTP $status. See $artifacts" >&2
        return 1
    fi
}

probe "$ready" /dev/null "$artifacts/readiness.http"
if [ "$1" = reasoner ]; then
    model=${COSMOS_MODEL:-}
    if [ -z "$model" ]; then
        probe /v1/models "$artifacts/models.json" "$artifacts/models.http"
        model=$(python3 -c 'import json, sys
with open(sys.argv[1]) as f:
    models = [item["id"] for item in json.load(f)["data"]]
if len(models) != 1:
    sys.exit(f"Set COSMOS_MODEL to a served model ID. Available: {models}")
print(models[0])' "$artifacts/models.json")
    fi
    EXAMPLES_HEALTH_PATH=/health uv run --no-config --no-project --python 3.12 \
        --with openai --with requests python -m examples.run_reasoner image_caption \
        --url "$url" --model "$model" --output-root "$out"
    cat "$artifacts/response.txt"
else
    uv run --no-config --no-project --python 3.12 \
        --with requests --with 'numpy<2' --with av --with safetensors \
        python -m examples.run_generator t2v --url "$url" --output-root "$out"
    test -s "$artifacts/vision.mp4"
    echo "Video: $artifacts/vision.mp4"
fi
