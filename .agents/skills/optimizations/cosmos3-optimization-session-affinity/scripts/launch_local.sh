#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Start one Dynamo frontend and two Cosmos3 Nano Reasoner NIM workers on ONE GPU with Docker,
# round-robin routing plus session affinity. Run as one call; it returns when both workers are
# registered with the frontend, or exits non-zero with the failing container's log tail.
#
# Environment (all optional except NGC_API_KEY):
#   NGC_API_KEY        required; forwarded to the workers by name
#   NIM_IMAGE          default nvcr.io/nim/nvidia/cosmos3:2.2.0
#   LOCAL_NIM_CACHE    default $HOME/.cache/nim/cosmos3 (parent of the shared cosmos3-sa cache)
#   GPU_DEVICE         default 0
#   WORKER_VRAM_GIB    default 30 (vLLM share per worker; two workers must fit on the GPU)
#   AFFINITY_TTL_SECS  default 300
#   MAX_MODEL_LEN      default 32768 (pinned on both workers, see below)
#   FRONTEND_PORT      default 8000; workers use 18100/18101 (NIM HTTP), 18200/18201 (private
#                      frontend), 18300/18301 (Dynamo system port)
set -euo pipefail

: "${NGC_API_KEY:?export NGC_API_KEY first}"
NIM_IMAGE="${NIM_IMAGE:-nvcr.io/nim/nvidia/cosmos3:2.2.0}"
LOCAL_NIM_CACHE="${LOCAL_NIM_CACHE:-$HOME/.cache/nim/cosmos3}"
GPU_DEVICE="${GPU_DEVICE:-0}"
WORKER_VRAM_GIB="${WORKER_VRAM_GIB:-30}"
AFFINITY_TTL_SECS="${AFFINITY_TTL_SECS:-300}"
FRONTEND_PORT="${FRONTEND_PORT:-8000}"
# Every replica must publish the same model card. Left automatic, each worker derives its
# context length from its own free KV memory, the cards differ, and the frontend drops the model.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
PREFIX=cosmos3-sa
DISCOVERY_VOLUME=${PREFIX}-discovery
OWNER_LABEL=org.nvidia.cosmos.session-affinity=demo
READY_DEADLINE_S=2400

for name in ${PREFIX}-frontend ${PREFIX}-worker-0 ${PREFIX}-worker-1; do
  if docker container inspect "$name" >/dev/null 2>&1; then
    echo "Container $name already exists. Check its owner before launching this example." >&2
    exit 1
  fi
done
if docker volume inspect "$DISCOVERY_VOLUME" >/dev/null 2>&1; then
  echo "Volume $DISCOVERY_VOLUME already exists. Check for an earlier run before launching." >&2
  exit 1
fi

echo "$NGC_API_KEY" | docker login nvcr.io --username '$oauthtoken' --password-stdin >/dev/null
docker pull -q "$NIM_IMAGE"

# Check the selected GPU before allocating storage or starting any services.
processes=$(docker run --rm --gpus "device=$GPU_DEVICE" --entrypoint nvidia-smi "$NIM_IMAGE" \
  --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$processes" ]]; then
  echo "GPU $GPU_DEVICE is busy. Select an idle GPU." >&2
  exit 1
fi
total_mib=$(docker run --rm --gpus "device=$GPU_DEVICE" --entrypoint nvidia-smi "$NIM_IMAGE" \
  --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
util=$(awk -v g="$WORKER_VRAM_GIB" -v t="$total_mib" 'BEGIN { printf "%.3f", g * 1024 / t }')
if awk -v u="$util" 'BEGIN { exit !(u * 2 > 0.85) }'; then
  echo "GPU $GPU_DEVICE has ${total_mib} MiB: two workers of ${WORKER_VRAM_GIB} GiB do not fit" >&2
  exit 1
fi
echo "GPU $GPU_DEVICE: ${total_mib} MiB total, NIM_GPU_MEMORY_UTILIZATION=${util} per worker"

# The daemon may create the bind mount as root. Change ownership only on
# creation of our own subdirectory, leaving existing cache permissions intact.
docker run --rm --user 0 --entrypoint /bin/sh -v "$LOCAL_NIM_CACHE:/cache" "$NIM_IMAGE" -ec '
  if [ ! -e /cache/cosmos3-sa ]; then
    mkdir /cache/cosmos3-sa
    chown 1000:1000 /cache/cosmos3-sa
  fi
  test -d /cache/cosmos3-sa && test ! -L /cache/cosmos3-sa
'
LOCAL_NIM_CACHE="$LOCAL_NIM_CACHE/cosmos3-sa"
docker run --rm --entrypoint /bin/sh -v "$LOCAL_NIM_CACHE:/opt/nim/.cache" "$NIM_IMAGE" \
  -ec 'probe=$(mktemp /opt/nim/.cache/.probe.XXXXXX) && rm "$probe"' \
  || { echo "$LOCAL_NIM_CACHE is not writable by uid 1000. Choose a writable cache directory." >&2; exit 1; }

# Only use a fresh, labelled volume. Never clear a pre-existing discovery directory.
docker volume create --label "$OWNER_LABEL" "$DISCOVERY_VOLUME" >/dev/null
docker run --rm --user 0 --entrypoint /bin/sh -v "$DISCOVERY_VOLUME:/dynamo-discovery" "$NIM_IMAGE" \
  -c 'chown 1000:1000 /dynamo-discovery'

dyn_env=(-e DYN_FILE_KV=/dynamo-discovery -e DYN_REQUEST_PLANE=tcp
         -e DYN_TCP_MAX_MESSAGE_SIZE=67108864 -e DYN_MM_ALLOW_INTERNAL=1)

docker run -d --label "$OWNER_LABEL" --name ${PREFIX}-frontend \
  --network host \
  -v "$DISCOVERY_VOLUME:/dynamo-discovery" \
  "${dyn_env[@]}" \
  --entrypoint /opt/nim/.venv/bin/python \
  "$NIM_IMAGE" \
  -m dynamo.frontend \
    --http-port "$FRONTEND_PORT" \
    --discovery-backend file \
    --dyn-chat-processor dynamo \
    --router-mode round-robin \
    --router-session-affinity-ttl-secs "$AFFINITY_TTL_SECS" >/dev/null

generate_instances() {
  curl -fsS --max-time 10 "http://localhost:${FRONTEND_PORT}/health" 2>/dev/null | python3 -c '
import json, sys
try:
    print(sum(1 for i in json.load(sys.stdin).get("instances", []) if i.get("endpoint") == "generate"))
except Exception:
    print(0)
'
}

worker_registered() {  # index
  [ "$(generate_instances)" -ge $(( $1 + 1 )) ] && curl -fsS --max-time 10 "http://localhost:$((18100 + $1))/v1/health/ready"
}

# A worker's own /v1/health/ready can turn ready early: its private frontend shares the
# discovery directory and already sees the other worker. Gate on the shared frontend instead.
wait_ready() {  # container check-command...
  local name=$1 start=$SECONDS
  shift
  until "$@" >/dev/null 2>&1; do
    if ! docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null | grep -q true; then
      echo "$name exited before it became ready" >&2; docker logs --tail 160 "$name" >&2; return 1
    fi
    if (( SECONDS - start > READY_DEADLINE_S )); then
      echo "$name not ready after ${READY_DEADLINE_S}s" >&2; docker logs --tail 160 "$name" >&2; return 1
    fi
    sleep 10
  done
  echo "$name ready after $(( SECONDS - start ))s"
}

wait_ready ${PREFIX}-frontend curl -fsS --max-time 10 "http://localhost:${FRONTEND_PORT}/health"
if [ "$(generate_instances)" != 0 ]; then
  echo "the frontend already lists workers: another Dynamo deployment shares this host network" >&2
  exit 1
fi

# Start the workers one after the other: each sizes its memory share at startup.
for i in 0 1; do
  docker run -d --label "$OWNER_LABEL" --name ${PREFIX}-worker-$i \
    --gpus "device=$GPU_DEVICE" \
    --network host \
    --shm-size 16g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --ulimit nofile=65536:65536 \
    -e NGC_API_KEY \
    -e NIM_MODEL_TYPE=reasoner \
    -e NIM_MODEL_VARIANT=nano \
    -e NIM_PRECISION=fp8 \
    -e NIM_DYNAMO_WORKER=true \
    -e NIM_DISCOVERY_BACKEND=file \
    -e NIM_GPU_MEMORY_UTILIZATION="$util" \
    -e NIM_MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    -e NIM_HTTP_API_PORT=$((18100 + i)) \
    -e NIM_DYNAMO_PROXY_PORT=$((18200 + i)) \
    -e DYN_SYSTEM_PORT=$((18300 + i)) \
    -e DYN_SELF_HOST_METADATA=true \
    "${dyn_env[@]}" \
    -v "$LOCAL_NIM_CACHE:/opt/nim/.cache" \
    -v "$DISCOVERY_VOLUME:/dynamo-discovery" \
    "$NIM_IMAGE" >/dev/null
  wait_ready ${PREFIX}-worker-$i worker_registered "$i"
done

curl -fsS --max-time 10 "http://localhost:${FRONTEND_PORT}/v1/models" | python3 -c '
import json, sys
models = [m["id"] for m in json.load(sys.stdin)["data"]]
print("frontend models:", models)
sys.exit(0 if models else 1)
'
echo "frontend lists $(generate_instances) generate instance(s)"
sleep 20
if [ "$(generate_instances)" -lt 2 ] || ! curl -fsS --max-time 10 "http://localhost:${FRONTEND_PORT}/v1/models" | grep -q '"id"'; then
  echo "the frontend dropped the model after the second worker joined: check that both workers use the same NIM_MAX_MODEL_LEN" >&2
  exit 1
fi
echo "READY: frontend http://localhost:${FRONTEND_PORT}, worker metrics http://localhost:18300/metrics http://localhost:18301/metrics"
