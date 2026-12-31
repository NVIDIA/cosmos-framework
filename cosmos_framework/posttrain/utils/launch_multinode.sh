#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# In-allocation multinode Ray bringup: start a Ray cluster across the job's nodes inside the training
# container, export RAY_ADDRESS so the driver joins it (control.placement._ensure_ray), then run
# RUN_CMD on the head. Cluster teardown = job end. The Python launcher (utils/launch_multinode.py)
# submits the sbatch job and, in waiting mode, backstops it with an sacct timeout + scancel. This stays a
# thin bring-up; Ray-owned startup failures explicitly stop their clients, while normal teardown
# remains owned by the allocation.
#
# Env overrides: REPO_ROOT, CONTAINER_NAME, GPUS_PER_NODE, RAY_PORT, RUN_CMD, VENV_ACTIVATE,
# RAY_RUNTIME_ENV (trusted shell fragment exported before every Ray daemon and the driver),
# PREFLIGHT_CMD (optional command that must pass on every node before any Ray daemon starts),
# RAY_HEAD_EXTRA_ARGS (extra `ray start --head` flags, read in the container after the runtime exports, e.g. the
# client/dashboard/agent/metrics ports so two heads can share a node),
# PREFLIGHT_TIMEOUT_SECONDS, POSTTRAIN_RUNTIME_ENV (launcher-generated literal exports after venv activation),
# POSTTRAIN_NIXL_AUTO=1 (resolve the node's UCX devices after runtime exports, before every command).
# See cosmos_framework/posttrain/docs/howto/multinode.md for the full tutorial.
set -uo pipefail

# Default to the repo root inferred from this script's own location
# The Python launcher can override the checkout root through REPO_ROOT.
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
CONTAINER_WORKDIR="${CONTAINER_WORKDIR:-$REPO_ROOT}"
CONTAINER_NAME="${CONTAINER_NAME:-posttrain_mn}"
container_args=(--container-name "$CONTAINER_NAME")
RAY_OWNS_CONTAINER="${RAY_OWNS_CONTAINER:-0}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
RAY_PORT="${RAY_PORT:-6379}"
RAY_READY_ATTEMPTS="${RAY_READY_ATTEMPTS:-60}"
RAY_READY_TIMEOUT_SECONDS="${RAY_READY_TIMEOUT_SECONDS:-15}"
PREFLIGHT_TIMEOUT_SECONDS="${PREFLIGHT_TIMEOUT_SECONDS:-120}"
# The launcher is entry-agnostic, so there is no sensible default: required, like the torchrun sibling.
RUN_CMD="${RUN_CMD:?set RUN_CMD to the head command, e.g. python -m ...entrypoints.grpo --config <recipe>}"
# Pass host-side helpers as shell text: an immutable CONTAINER_WORKDIR need not contain this
# launcher's revision, and REPO_ROOT need not be mounted at the same path inside the image.
PAYLOAD_RUNNER=$(<"$REPO_ROOT/cosmos_framework/posttrain/utils/run_container_payload.sh") || exit $?
SIGNAL_PATH_PROBE=$(<"$REPO_ROOT/cosmos_framework/posttrain/utils/verify_signal_path.sh") || exit $?
# Optional venv activate script (e.g. /opt/venv/cosmos_rl/bin/activate). Sourced by run() for
# EVERY in-container command — Ray daemons AND the driver must resolve the same `ray`/`python`,
# or the driver fails to join the cluster (Ray version mismatch) / misses deps entirely.
VENV_ACTIVATE="${VENV_ACTIVATE:-}"
PREFLIGHT_CMD="${PREFLIGHT_CMD:-}"
[[ "$RAY_READY_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] || { echo "RAY_READY_ATTEMPTS must be a positive integer" >&2; exit 1; }
[[ "$RAY_READY_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
  echo "RAY_READY_TIMEOUT_SECONDS must be a positive integer" >&2
  exit 1
}
[[ "$PREFLIGHT_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
  echo "PREFLIGHT_TIMEOUT_SECONDS must be a positive integer" >&2
  exit 1
}

nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
n=$(echo "$nodes" | awk 'END { print NR }')
head=$(echo "$nodes" | head -1)
# One routable IPv4 for the head, resolved on the launcher node via DNS (`ip` isn't in the image;
# the first getent record avoids `hostname --ip-address` concatenating addresses).
head_ip=$(getent ahostsv4 "$head" | awk 'NR==1{print $1}')
addr="$head_ip:$RAY_PORT"

run() {  # run <node> <cmd...> in the persistent per-node container (venv sourced if configured)
  local node="$1" probe_command payload_runner="$PAYLOAD_RUNNER"
  shift
  local options=("${container_args[@]}")
  if [ "$RAY_OWNS_CONTAINER" = 1 ] && [ "${RAY_CREATE_CONTAINER:-0}" = 1 ]; then
    options=(--container-image "$CONTAINER_IMAGE" --container-mounts "$CONTAINER_MOUNTS"
             --container-remap-root --container-writable --no-container-mount-home)
    printf -v probe_command 'bash -c %q _ container %q 1 %q %q %q || exit $?\n' \
      "$SIGNAL_PATH_PROBE" "$node" "$POSTTRAIN_SIGNAL_PROBE_DIR" "$POSTTRAIN_SIGNAL_PROBE_TOKEN" \
      "${SIGNAL_PATH_TIMEOUT_SECONDS:-120}"
    # Gate the runner itself: activation, trusted setup and discovery must all wait for visibility.
    if (( GPUS_PER_NODE > 0 )) && [[ -n "${SLURM_JOB_ID:-}" ]]; then
      # Slurm can omit non-SLURM variables under --export=NIL. Pass the job
      # identity with the script only for the long-lived GPU namespace.
      printf -v probe_command '%sposttrain_gpu_job=%q\n' "$probe_command" "$SLURM_JOB_ID"
    fi
    payload_runner="$probe_command$payload_runner"
  fi
  # Compile caches (inductor, triton AND vLLM's) default NODE-LOCAL: shared defaults ($TMPDIR on
  # $HOME/NFS, ~/.triton/cache on $HOME) make ranks on different nodes/jobs race the same
  # cache -> truncated kernels ("ImportError: ....main.so: file too short") or, when a
  # sibling job is cancelled mid-read, "OSError: [Errno 116] Stale file handle"
  # (2026-07-06). vLLM re-points inductor under VLLM_CACHE_ROOT (default
  # ~/.cache/vllm), so it needs its own default: engines on 256 nodes compiling there at once
  # left an entry without its graph -> FXGraphCacheMiss (2026-09-30).
  # Node-local is always coherent.
  local command=(srun ${POSTTRAIN_STEP_WCKEY:+"--wckey=$POSTTRAIN_STEP_WCKEY"} --overlap --nodes=1 --ntasks=1 -w "$node" "${options[@]}"
    bash -c "$payload_runner" _ "$CONTAINER_WORKDIR" "${VENV_ACTIVATE:-}" "$head_ip"
    "${RAY_RUNTIME_ENV:-}" "${POSTTRAIN_RUNTIME_ENV:-}" "$*")
  if [ "$RAY_OWNS_CONTAINER" = 1 ] && [ "${RAY_CREATE_CONTAINER:-0}" = 1 ]; then
    # These calls run in the background: $! must identify srun itself so TERM reaches its step.
    exec "${command[@]}"
  fi
  "${command[@]}"
}

run_timed() {  # run_timed <node> <seconds> <cmd...>; bounds srun/container attach too
  local node="$1" seconds="$2"
  shift 2
  timeout "$seconds" srun ${POSTTRAIN_STEP_WCKEY:+"--wckey=$POSTTRAIN_STEP_WCKEY"} --overlap --nodes=1 --ntasks=1 -w "$node" "${container_args[@]}" \
    bash -c "$PAYLOAD_RUNNER" _ "$CONTAINER_WORKDIR" "${VENV_ACTIVATE:-}" "$head_ip" \
    "${RAY_RUNTIME_ENV:-}" "${POSTTRAIN_RUNTIME_ENV:-}" "$*"
}

if [ -n "$PREFLIGHT_CMD" ]; then
  for node in $nodes; do
    if ! run_timed "$node" "$PREFLIGHT_TIMEOUT_SECONDS" "$PREFLIGHT_CMD"; then
      echo "ERROR: runtime preflight failed on node $node; Ray was not started" >&2
      exit 1
    fi
  done
fi

# The Role path keeps head Ray and driver in ONE container step. Even a named
# attach can re-run Enroot hooks on this cluster and replace a sibling's file mounts.
if [ "$RAY_OWNS_CONTAINER" = 1 ]; then
  stop_owned_steps() {
    local pid
    # Signal every client before waiting for any one client to finish cleanup.
    for pid in "$@"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "$@"; do wait "$pid" 2>/dev/null || true; done
  }
  namespace_ready="$SLURM_LOG_DIR/RAY_CONTAINER_READY"
  printf -v ready_command 'touch %q' "$namespace_ready"
  RAY_CREATE_CONTAINER=1 run "$head" "ray start --head --node-ip-address=$head_ip --port=$RAY_PORT \${RAY_TMPDIR:+--temp-dir=\"\$RAY_TMPDIR\"} \${RAY_PLASMA_DIRECTORY:+--plasma-directory=\"\$RAY_PLASMA_DIRECTORY\"} --num-gpus=$GPUS_PER_NODE \${RAY_HEAD_EXTRA_ARGS:-} && $ready_command && export RAY_ADDRESS=$addr NNODES=$n GPUS_PER_NODE=$GPUS_PER_NODE && $RUN_CMD" &
  head_pid=$!
  step_pids=("$head_pid")
  # Create every actual namespace before the visibility barrier releases any Ray process.
  # Workers wait for the head from inside their own step; no named attach re-runs Enroot hooks.
  printf -v wait_head 'until [ -f %q ]; do sleep 1; done' "$namespace_ready"
  for w in $(echo "$nodes" | tail -n +2); do
    RAY_CREATE_CONTAINER=1 run "$w" "$wait_head; ray start --address=$addr \${RAY_TMPDIR:+--temp-dir=\"\$RAY_TMPDIR\"} \${RAY_PLASMA_DIRECTORY:+--plasma-directory=\"\$RAY_PLASMA_DIRECTORY\"} --num-gpus=$GPUS_PER_NODE --block" &
    step_pids+=("$!")
  done
  if ! bash -c "$SIGNAL_PATH_PROBE" _ release; then
    stop_owned_steps "${step_pids[@]}"
    exit 1
  fi
  ready=0
  for ((attempt = 1; attempt <= RAY_READY_ATTEMPTS; attempt++)); do
    if [ -f "$namespace_ready" ]; then ready=1; break; fi
    if ! kill -0 "$head_pid" 2>/dev/null; then
      wait "$head_pid"
      head_rc=$?
      # The head has already been reaped; only the remaining owned workers need signalling.
      if [ "${#step_pids[@]}" -gt 1 ]; then stop_owned_steps "${step_pids[@]:1}"; fi
      exit "$head_rc"
    fi
    sleep "$RAY_READY_TIMEOUT_SECONDS"
  done
  if [ "$ready" != 1 ]; then
    echo "ERROR: Ray head did not publish readiness" >&2
    stop_owned_steps "${step_pids[@]}"
    exit 1
  fi
  wait "$head_pid"
  exit $?
fi

# Head: --block keeps the srun step (and thus the Ray daemons, under Slurm's cgroup proctrack) alive.
run "$head" "ray start --head --node-ip-address=$head_ip --port=$RAY_PORT \${RAY_TMPDIR:+--temp-dir=\"\$RAY_TMPDIR\"} \${RAY_PLASMA_DIRECTORY:+--plasma-directory=\"\$RAY_PLASMA_DIRECTORY\"} --num-gpus=$GPUS_PER_NODE \${RAY_HEAD_EXTRA_ARGS:-} --block" &
head_pid=$!
# Workers can only connect once the head's GCS is up — the one wait we actually need.
ready=0
for ((attempt = 1; attempt <= RAY_READY_ATTEMPTS; attempt++)); do
  if ! kill -0 "$head_pid" 2>/dev/null; then
    wait "$head_pid"
    head_rc=$?
    echo "ERROR: Ray head exited before becoming ready (rc=$head_rc)" >&2
    exit 1
  fi
  if run_timed "$head" "$RAY_READY_TIMEOUT_SECONDS" "RAY_ADDRESS=$addr ray status" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done
if [ "$ready" != "1" ]; then
  echo "ERROR: Ray head was not ready after $RAY_READY_ATTEMPTS attempts" >&2
  kill "$head_pid" >/dev/null 2>&1 || true
  wait "$head_pid" >/dev/null 2>&1 || true
  exit 1
fi
for w in $(echo "$nodes" | tail -n +2); do
  run "$w" "ray start --address=$addr \${RAY_TMPDIR:+--temp-dir=\"\$RAY_TMPDIR\"} \${RAY_PLASMA_DIRECTORY:+--plasma-directory=\"\$RAY_PLASMA_DIRECTORY\"} --num-gpus=$GPUS_PER_NODE --block" &
done
# No barrier: the driver's placement groups pend until the workers' GPUs register, so Ray does the
# "wait for all nodes" for us. Export NNODES/GPUS_PER_NODE for the entry's detect_mesh().
run "$head" "export RAY_ADDRESS=$addr NNODES=$n GPUS_PER_NODE=$GPUS_PER_NODE; $RUN_CMD"
