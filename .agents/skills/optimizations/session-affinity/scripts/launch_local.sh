#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Start one Dynamo frontend and two Cosmos3 Nano Reasoner NIM workers on ONE GPU with Docker,
# round-robin routing plus session affinity. Run as one call; it returns when both workers are
# registered with the frontend, or exits non-zero with the failing container's log tail.
#
# Environment (optional):
#   OSS_IMAGE          local image built from nim/ (default cosmos3-oss:local)
#   MODEL_ROOT         writable checkpoint cache on the Docker host
#   GPU_DEVICE         default 0
#   WORKER_VRAM_GIB    default 30 (vLLM share per worker; two workers must fit on the GPU)
#   AFFINITY_TTL_SECS  default 300
#   MAX_MODEL_LEN      default 32768 (pinned on both workers, see below)
#   FRONTEND_PORT      default 8000, workers use 18300/18301 for metrics
set -euo pipefail

OSS_IMAGE="${OSS_IMAGE:-cosmos3-oss:local}"
MODEL_ROOT="${MODEL_ROOT:-/tmp/cosmos3-sa-models-$(id -u)}"
GPU_DEVICE="${GPU_DEVICE:-0}"
WORKER_VRAM_GIB="${WORKER_VRAM_GIB:-30}"
AFFINITY_TTL_SECS="${AFFINITY_TTL_SECS:-300}"
FRONTEND_PORT="${FRONTEND_PORT:-8000}"
# Every replica must publish the same model card. Left automatic, each worker derives its
# context length from its own free KV memory, the cards differ, and the frontend drops the model.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
PREFIX=cosmos3-sa
DISCOVERY_VOLUME=${PREFIX}-discovery
STATE_DIR="${STATE_DIR:-outputs/launches}"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$$-$(od -An -tx1 -N4 /dev/urandom | tr -d ' \n')}"
STATE_FILE="${STATE_FILE:-${STATE_DIR}/${RUN_ID}.env}"
LATEST_STATE="${STATE_DIR}/latest"
OWNER_LABEL="org.nvidia.cosmos.session-affinity=${RUN_ID}"
READY_DEADLINE_S=2400

record_resource() {
  printf '%s=%s\n' "$1" "$2" >> "$STATE_FILE"
}

publish_state() {
  printf 'RUN_ID=%s\nVOLUME=%s\n' "$RUN_ID" "$DISCOVERY_VOLUME" > "$STATE_FILE"
  printf 'Cleanup command for this run: STATE_FILE=%q bash scripts/teardown_local.sh\n' "$STATE_FILE"
  local tmp_latest
  tmp_latest=$(mktemp "${STATE_DIR}/.latest.XXXXXX")
  printf '%s\n' "$STATE_FILE" > "$tmp_latest"
  mv "$tmp_latest" "$LATEST_STATE"
}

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

# Pin all three containers to the same locally built image, even if its tag changes.
image=$(docker image inspect -f '{{.Id}}' "$OSS_IMAGE") || {
  echo "Build $OSS_IMAGE from the Framework checkout with make -C nim build IMAGE=$OSS_IMAGE" >&2
  exit 1
}
echo "Using $OSS_IMAGE ($image)"

# Check the selected GPU before allocating storage or starting any services.
processes=$(docker run --rm --gpus "device=$GPU_DEVICE" --entrypoint nvidia-smi "$image" \
  --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$processes" ]]; then
  echo "GPU $GPU_DEVICE is busy. Select an idle GPU." >&2
  exit 1
fi
total_mib=$(docker run --rm --gpus "device=$GPU_DEVICE" --entrypoint nvidia-smi "$image" \
  --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')
util=$(awk -v g="$WORKER_VRAM_GIB" -v t="$total_mib" 'BEGIN { printf "%.3f", g * 1024 / t }')
if awk -v u="$util" 'BEGIN { exit !(u * 2 > 0.85) }'; then
  echo "GPU $GPU_DEVICE has ${total_mib} MiB: two workers of ${WORKER_VRAM_GIB} GiB do not fit" >&2
  exit 1
fi
echo "GPU $GPU_DEVICE: ${total_mib} MiB total, COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION=${util} per worker"

# Docker may create the bind mount as root. Leave existing cache permissions intact.
docker run --rm --user 0 --entrypoint /bin/sh -v "$MODEL_ROOT:/cache" "$image" -ec '
  if [ ! -e /cache/cosmos3-sa ]; then
    mkdir /cache/cosmos3-sa
    chown 1000:1000 /cache/cosmos3-sa
  fi
  test -d /cache/cosmos3-sa && test ! -L /cache/cosmos3-sa
'
MODEL_ROOT="$MODEL_ROOT/cosmos3-sa"
docker run --rm --entrypoint /bin/sh -v "$MODEL_ROOT:/models" "$image" \
  -ec 'probe=$(mktemp /models/.probe.XXXXXX) && rm "$probe"' \
  || { echo "$MODEL_ROOT must be writable by container uid 1000." >&2; exit 1; }

# Prepare writable state directories before creating any Docker resource.
mkdir -p "$(dirname "$STATE_FILE")" "$STATE_DIR"
if [[ ! -w "$(dirname "$STATE_FILE")" || ! -w "$STATE_DIR" ]]; then
  echo "State directory is not writable: $STATE_DIR" >&2
  exit 1
fi

# Only use a fresh, labelled volume. Never clear a pre-existing discovery directory.
docker volume create --label "$OWNER_LABEL" "$DISCOVERY_VOLUME" >/dev/null
volume_owner=$(docker volume inspect -f '{{index .Labels "org.nvidia.cosmos.session-affinity"}}' "$DISCOVERY_VOLUME")
if [[ "$volume_owner" != "$RUN_ID" ]]; then
  echo "Volume $DISCOVERY_VOLUME is owned by another run." >&2
  exit 1
fi
publish_state
docker run --rm --user 0 --entrypoint /bin/sh -v "$DISCOVERY_VOLUME:/dynamo-discovery" "$image" \
  -c 'chown 1000:1000 /dynamo-discovery'

dyn_env=(-e DYN_FILE_KV=/dynamo-discovery -e DYN_REQUEST_PLANE=tcp
         -e DYN_TCP_MAX_MESSAGE_SIZE=67108864)

record_resource CONTAINER "${PREFIX}-frontend"
docker run -d --label "$OWNER_LABEL" --name ${PREFIX}-frontend \
  --network host \
  -v "$DISCOVERY_VOLUME:/dynamo-discovery" \
  "${dyn_env[@]}" \
  --entrypoint python3 \
  "$image" \
  -m dynamo.frontend \
    --http-host 127.0.0.1 --http-port "$FRONTEND_PORT" \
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

worker_registered() {
  [ "$(generate_instances)" -ge $(( $1 + 1 )) ] &&
    curl -fsS --max-time 10 "http://localhost:$((18300 + $1))/metrics" >/dev/null
}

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
  record_resource CONTAINER "${PREFIX}-worker-$i"
  docker run -d --label "$OWNER_LABEL" --name ${PREFIX}-worker-$i \
    --gpus "device=$GPU_DEVICE" \
    --network host \
    --shm-size 16g \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --ulimit nofile=65536:65536 \
    -e COSMOS3_VERBOSE_VIDEO_LOG=1 \
    -e COSMOS3_MODEL_TYPE=reasoner \
    -e COSMOS3_CORE__MODEL_VARIANT=nano \
    -e COSMOS3_CORE__PRECISION=fp8 \
    -e COSMOS3_DYNAMO__WORKER=true \
    -e COSMOS3_DYNAMO__DISCOVERY_BACKEND=file \
    -e COSMOS3_MEMORY__GPU_MEMORY_UTILIZATION="$util" \
    -e COSMOS3_BATCHING__MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    -e COSMOS3_MODEL__WORKSPACE=/models \
    -e HOME=/models \
    -e DYN_SYSTEM_PORT=$((18300 + i)) \
    -e DYN_SELF_HOST_METADATA=true \
    "${dyn_env[@]}" \
    -v "$MODEL_ROOT:/models" \
    -v "$DISCOVERY_VOLUME:/dynamo-discovery" \
    --entrypoint python3 "$image" -c '
from cosmos3_serving.commands import DynamoWorkerStartupCommand
from cosmos3_serving.configs import parse_config
from cosmos3_serving.launcher import Launcher

# Use only the worker. Both replicas share the frontend started above.
config = parse_config(prepare_checkpoints=True)
raise SystemExit(Launcher(DynamoWorkerStartupCommand.from_config(config)).run())
' >/dev/null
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
  echo "the frontend dropped the model after the second worker joined: check that both workers use the same COSMOS3_BATCHING__MAX_MODEL_LEN" >&2
  exit 1
fi
echo "READY: frontend http://localhost:${FRONTEND_PORT}, worker metrics http://localhost:18300/metrics http://localhost:18301/metrics"
