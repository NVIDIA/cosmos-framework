#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Native Ray supervisor inside one nonoverlapping, GPU-owning Slurm step per node.
# The same process/container lifetime owns preflight, Ray and the head driver.
set -uo pipefail
: "${SLURM_NODEID:?}" "${NNODES:?}" "${GPUS_PER_NODE:?}" "${NODE_RUN_DIR:?}"
: "${RAY_HEAD_IP:?}" "${RAY_PORT:?}" "${RUN_CMD:?}" "${CONTAINER_WORKDIR:?}"
node="$SLURM_NODEID"
ray_pid="" driver_pid=""
publish() {  # publish <name> <integer>; shared directory is unique per job attempt
  printf '%s\n' "$2" > "$NODE_RUN_DIR/$1.tmp-$node" && mv "$NODE_RUN_DIR/$1.tmp-$node" "$NODE_RUN_DIR/$1"
}
cleanup() {
  local status=$?
  trap - EXIT
  [ -z "$driver_pid" ] || kill "$driver_pid" 2>/dev/null || true
  [ -z "$ray_pid" ] || kill "$ray_pid" 2>/dev/null || true
  publish "exit-$node" "$status" || status=1
  exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
check_peers() {
  local peer status
  for ((peer=0; peer<NNODES; peer++)); do
    if [ -f "$NODE_RUN_DIR/exit-$peer" ]; then
      status=$(cat "$NODE_RUN_DIR/exit-$peer")
      [ "$status" = 0 ] || { echo "ERROR: node $peer exited with status $status" >&2; return 1; }
    fi
  done
}
positive() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: $1 must be positive" >&2; exit 1; }; }
positive NNODES "$NNODES"
positive GPUS_PER_NODE "$GPUS_PER_NODE"
[[ "$node" =~ ^[0-9]+$ ]] && ((node<NNODES)) || { echo 'ERROR: invalid node rank' >&2; exit 1; }
PREFLIGHT_TIMEOUT_SECONDS="${PREFLIGHT_TIMEOUT_SECONDS:-120}"
RAY_READY_ATTEMPTS="${RAY_READY_ATTEMPTS:-60}"
RAY_READY_TIMEOUT_SECONDS="${RAY_READY_TIMEOUT_SECONDS:-15}"
positive PREFLIGHT_TIMEOUT_SECONDS "$PREFLIGHT_TIMEOUT_SECONDS"
positive RAY_READY_ATTEMPTS "$RAY_READY_ATTEMPTS"
positive RAY_READY_TIMEOUT_SECONDS "$RAY_READY_TIMEOUT_SECONDS"
if [ -n "${POSTTRAIN_MOUNT_PROBE:-}" ]; then eval "$POSTTRAIN_MOUNT_PROBE" || exit 1; fi
if [ -n "${VENV_ACTIVATE:-}" ]; then source "$VENV_ACTIVATE" || exit 1; fi
cd "$CONTAINER_WORKDIR" || exit 1
export PYTHONPATH="$CONTAINER_WORKDIR" HF_HOME="${HF_HOME:-$HOME/.cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_$USER}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_$USER}" VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/vllm_$USER}"
# Same trusted fragments and precedence as the existing native Ray launcher.
if [ -n "${RAY_RUNTIME_ENV:-}" ]; then eval "$RAY_RUNTIME_ENV" || exit 1; fi
if [ -n "${POSTTRAIN_RUNTIME_ENV:-}" ]; then eval "$POSTTRAIN_RUNTIME_ENV" || exit 1; fi
if [ "${POSTTRAIN_INSTALL_RUNTIME:-0}" = 1 ]; then
  pip install --no-cache-dir 'ray[default]==2.56.1' transformers accelerate || exit 1
fi
# Operator runtime fragments may define ray() to select the pinned interpreter.
# Export that function for timeout's child shell, never rely on timeout finding it.
if declare -F ray >/dev/null; then export -f ray; fi
if [ -n "${PREFLIGHT_CMD:-}" ]; then
  timeout "$PREFLIGHT_TIMEOUT_SECONDS" bash -c "$PREFLIGHT_CMD" || exit 1
fi
publish "preflight-$node" 0 || exit 1
# All preflights must succeed before any daemon/model starts. Failed peers publish
# an exit marker; Slurm --kill-on-bad-exit additionally stops the entire step.
deadline=$((SECONDS + PREFLIGHT_TIMEOUT_SECONDS + 600))
while true; do
  check_peers || exit 1
  ready=1
  for ((peer=0; peer<NNODES; peer++)); do
    [ -f "$NODE_RUN_DIR/preflight-$peer" ] || ready=0
  done
  [ "$ready" = 0 ] || break
  ((SECONDS<deadline)) || { echo 'ERROR: node preflight barrier timed out' >&2; exit 1; }
  sleep 1
done
addr="$RAY_HEAD_IP:$RAY_PORT"
unset RAY_ADDRESS
ray_args=(--num-gpus="$GPUS_PER_NODE" --block)
[ -z "${RAY_TMPDIR:-}" ] || ray_args+=(--temp-dir="$RAY_TMPDIR")
[ -z "${RAY_PLASMA_DIRECTORY:-}" ] || ray_args+=(--plasma-directory="$RAY_PLASMA_DIRECTORY")
if [ "$node" = 0 ]; then
  ray start --head --node-ip-address="$RAY_HEAD_IP" --port="$RAY_PORT" "${ray_args[@]}" &
  ray_pid=$!
fi
export RAY_ADDRESS="$addr"
ready=0
for ((attempt=1; attempt<=RAY_READY_ATTEMPTS; attempt++)); do
  check_peers || exit 1
  if [ -n "$ray_pid" ] && ! kill -0 "$ray_pid" 2>/dev/null; then
    echo 'ERROR: Ray head exited before readiness' >&2; exit 1
  fi
  if timeout "$RAY_READY_TIMEOUT_SECONDS" bash -c 'ray status --address="$RAY_ADDRESS"' >/dev/null 2>&1; then
    ready=1; break
  fi
  sleep 2
done
[ "$ready" = 1 ] || { echo 'ERROR: Ray head readiness timed out' >&2; exit 1; }
if [ "$node" != 0 ]; then
  ray start --address="$RAY_ADDRESS" "${ray_args[@]}" &
  ray_pid=$!
else
  # Placement groups in the native driver wait for worker resources, as before.
  bash -c "$RUN_CMD" &
  driver_pid=$!
fi
while true; do
  check_peers || exit 1
  kill -0 "$ray_pid" 2>/dev/null || { echo "ERROR: Ray daemon on node $node exited" >&2; exit 1; }
  if [ "$node" = 0 ]; then
    if ! kill -0 "$driver_pid" 2>/dev/null; then
      wait "$driver_pid"; status=$?
      driver_pid=""
      publish driver-status "$status" || exit 1
      exit "$status"
    fi
  elif [ -f "$NODE_RUN_DIR/driver-status" ]; then
    status=$(cat "$NODE_RUN_DIR/driver-status")
    [[ "$status" =~ ^[0-9]+$ ]] || exit 1
    exit "$status"
  fi
  sleep 1
done
