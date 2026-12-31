#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Stop the containers started by launch_local.sh, saving each container's log first.
# Usage: teardown_local.sh [LOG_DIR]   (default ./outputs/logs)
set -euo pipefail
LOG_DIR="${1:-outputs/logs}"
STATE_DIR="${STATE_DIR:-outputs/launches}"
LATEST_STATE="${STATE_DIR}/latest"
if [[ -z "${STATE_FILE:-}" && -f "$LATEST_STATE" ]]; then
  STATE_FILE=$(<"$LATEST_STATE")
fi

if [[ -z "${STATE_FILE:-}" || ! -f "$STATE_FILE" ]]; then
  echo "No recorded launch state found; nothing to tear down."
  exit 0
fi

cleanup_state() {
  rm -f "$STATE_FILE"
  if [[ -f "$LATEST_STATE" && "$(<"$LATEST_STATE")" == "$STATE_FILE" ]]; then
    rm -f "$LATEST_STATE"
  fi
}

run_id=""
containers=()
volumes=()
while IFS='=' read -r kind value; do
  case "$kind" in
    RUN_ID) run_id="$value" ;;
    CONTAINER) [[ -n "$value" ]] && containers+=("$value") ;;
    VOLUME) [[ -n "$value" ]] && volumes+=("$value") ;;
  esac
done < "$STATE_FILE"

if [[ -z "$run_id" || ( ${#containers[@]} -eq 0 && ${#volumes[@]} -eq 0 ) ]]; then
  cleanup_state
  echo "No resources recorded for launch; nothing to tear down."
  exit 0
fi

docker info >/dev/null
mkdir -p "$LOG_DIR"
for (( idx=${#containers[@]}-1; idx>=0; idx-- )); do
  name="${containers[$idx]}"
  owner=$(docker container inspect -f '{{index .Config.Labels "org.nvidia.cosmos.session-affinity"}}' "$name" 2>/dev/null) || continue
  [[ "$owner" == "$run_id" ]] || { echo "Skipping unrelated container $name" >&2; continue; }
  docker stop -t 30 "$name" >/dev/null
  docker logs "$name" > "$LOG_DIR/$name.log" 2>&1
  docker rm "$name" >/dev/null
  echo "stopped $name, log in $LOG_DIR/$name.log"
done

for (( idx=${#volumes[@]}-1; idx>=0; idx-- )); do
  vol="${volumes[$idx]}"
  owner=$(docker volume inspect -f '{{index .Labels "org.nvidia.cosmos.session-affinity"}}' "$vol" 2>/dev/null) || continue
  [[ "$owner" == "$run_id" ]] || { echo "Skipping unrelated volume $vol" >&2; continue; }
  docker volume rm "$vol" >/dev/null
done

cleanup_state
