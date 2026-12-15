#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1
# Run from the Docker host. Each arm owns its container and loopback port.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
client="$here/nim_comparison.py"
python=${PYTHON:-python3}
"$python" -c 'import sys; sys.exit("The client requires Python 3.9+") if sys.version_info < (3, 9) else None'
clip=${1:-"$here/../assets/probe_s08.mp4"}
tag=${NIM_IMAGE:-nvcr.io/nim/nvidia/cosmos3:2.2.0}
cache=${LOCAL_NIM_CACHE:?"Set LOCAL_NIM_CACHE to the writable, prepared NIM cache"}
test -d "$cache" && test -r "$clip" || { echo 'Check cache directory and clip path' >&2; exit 1; }
cache=$(cd -- "$cache" && pwd)
if ! docker image inspect "$tag" >/dev/null 2>&1; then docker pull "$tag"; fi
image_id=$(docker image inspect --format '{{.Id}}' "$tag")
root=$(mktemp -d "${TMPDIR:-/tmp}/packaged-nim-pruning.XXXXXX")
echo "Comparison outputs: $root"
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$image_id" > "$root/image.txt"
container=
cleanup() {
    if [[ -n "$container" ]]; then
        docker logs "$container" > "$launch_log" 2>&1 || true
        docker rm -f "$container" >/dev/null
        container=
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launch() {
    container=$(docker run -d --gpus "device=${GPU_DEVICE:-0}" --shm-size 16g \
        --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=65536:65536 \
        -p 127.0.0.1::8000 -e NGC_API_KEY -e NIM_MODEL_TYPE=reasoner \
        -e NIM_MODEL_VARIANT=nano -e NIM_PRECISION=bf16 -e NIM_SPECULATIVE_METHOD=none \
        -e NIM_ENABLE_KV_CACHE_REUSE=false -e NIM_DISABLE_MM_PREPROCESSOR_CACHE=true \
        -e "NIM_VIDEO_PRUNING_METHOD=$method" -e "NIM_VIDEO_PRUNING_RATE=$rate" \
        --mount "type=bind,src=$cache,dst=/opt/nim/.cache" "$@" "$image_id")
    if ! docker exec "$container" sh -c 'test -w /opt/nim/.cache && test -x /opt/nim/.cache'; then
        echo "Check the NIM user's access to $cache on the Docker host and inspect $launch_log" >&2
        return 1
    fi
    local binding deadline
    binding=$(docker port "$container" 8000/tcp)
    url="http://$binding"
    deadline=$((SECONDS + ${READY_TIMEOUT:-1800}))
    until curl -fs --max-time 3 "$url/v1/health/ready" >/dev/null; do
        if (( SECONDS >= deadline )) || [[ $(docker inspect --format '{{.State.Running}}' "$container") != true ]]; then
            docker logs --tail 60 "$container" >&2
            return 1
        fi
        sleep 3
    done
}

for arm in baseline evs vidcom2; do
    method=$arm
    rate=0.5
    if [[ $arm == baseline ]]; then method=evs; rate=0; fi
    dest="$root/$arm"
    mkdir "$dest"
    echo "$arm: measuring stock image" >&2
    launch_log="$dest/timing-server.log"
    launch
    "$python" "$client" measure "$url" "$clip" > "$dest/timing.json"
    if [[ $arm == baseline ]]; then
        module=$(docker exec "$container" /opt/nim/.venv/bin/python -c \
            'from importlib.util import find_spec; from pathlib import Path; print((Path(find_spec("vllm").origin).parent / "model_executor/models/qwen3_vl.py").resolve(strict=True))')
        docker exec "$container" cat "$module" | "$python" "$client" instrument > "$root/qwen3_vl.py"
        docker exec -i "$container" /opt/nim/.venv/bin/python -c 'import sys; compile(sys.stdin.read(), "qwen3_vl.py", "exec")' < "$root/qwen3_vl.py"
        chmod 644 "$root/qwen3_vl.py"
    fi
    cleanup
    echo "$arm: counting visual rows on an untimed request" >&2
    launch_log="$dest/audit-server.log"
    launch -e 'NIM_COMPILATION_CONFIG={"cudagraph_mm_encoder":false,"compile_mm_encoder":false}' \
        --mount "type=bind,src=$root/qwen3_vl.py,dst=$module,readonly"
    docker exec "$container" touch /tmp/cosmos-pruning-shapes.jsonl
    "$python" "$client" measure "$url" "$clip" --warmups 0 --samples 1 > "$dest/audit-request.json"
    docker exec "$container" cat /tmp/cosmos-pruning-shapes.jsonl > "$dest/shapes.jsonl"
    cleanup
done
"$python" "$client" summarize "$root" > "$root/comparison.tmp"
mv "$root/comparison.tmp" "$root/comparison.json"
cat "$root/comparison.json"
