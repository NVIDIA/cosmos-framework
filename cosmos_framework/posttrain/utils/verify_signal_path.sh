#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Exchange nonce files between the batch shell, allocated hosts and actual workload namespaces.
# Ray-owned containers check themselves and wait for release; never attach to their unnamed rootfs.
set -uo pipefail
# Only the batch-side commands inherit these values. Container steps may use --export=NIL;
# pass the three non-secret probe values explicitly instead of widening their environment.
if [ "${1:-}" = container ]; then
  probe_dir="${4:?signal probe directory is required}"
  token="${5:?signal probe token is required}"
  SIGNAL_PATH_TIMEOUT_SECONDS="${6:?signal probe timeout is required}"
else
  probe_dir="${POSTTRAIN_SIGNAL_PROBE_DIR:?signal probe directory is required}"
  token="${POSTTRAIN_SIGNAL_PROBE_TOKEN:?signal probe token is required}"
  SIGNAL_PATH_TIMEOUT_SECONDS="${SIGNAL_PATH_TIMEOUT_SECONDS:-120}"
fi
[[ "$SIGNAL_PATH_TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]] || {
  echo "SIGNAL_PATH_TIMEOUT_SECONDS must be a positive integer" >&2
  exit 1
}

fail() {
  printf 'ERROR: preemption signal path visibility failed (stage=%s, node=%s, timeout=%ss, dir=%s): %s; use a shared, mounted --log-dir\n' \
    "${1:-unknown}" "${2:-${HOSTNAME:-unknown}}" "$SIGNAL_PATH_TIMEOUT_SECONDS" "$probe_dir" "${3:-}" >&2
  exit 1
}

case "${1:-}" in
  container)
    node="$2"
    [ "$(cat "$probe_dir/batch_$node" 2>/dev/null)" = "$token" ] || fail batch-to-container "$node"
    [ "$(cat "$probe_dir/host_$node" 2>/dev/null)" = "$token" ] || fail host-to-container "$node"
    printf '%s\n' "$token" >"$probe_dir/container_$node" || fail container-write "$node"
    if [ "$3" = 1 ]; then
      deadline=$((SECONDS + SIGNAL_PATH_TIMEOUT_SECONDS))
      until [ "$(cat "$probe_dir/release" 2>/dev/null)" = "$token" ]; do
        [ "$SECONDS" -lt "$deadline" ] || fail release-wait "$node"
        sleep 1
      done
    fi
    ;;
  prepare|release)
    nodes=$(scontrol show hostnames "${SLURM_JOB_NODELIST:?}") || fail node-discovery
    [ -n "$nodes" ] || fail node-discovery "${SLURM_JOB_NODELIST}" "no allocated nodes"
    if [ "$1" = prepare ]; then
      mkdir "$probe_dir" || fail batch-create
      probe_source=$(<"${BASH_SOURCE[0]}")
      for node in $nodes; do
        printf '%s\n' "$token" >"$probe_dir/batch_$node" || fail batch-write "$node"
        # The remote shell expands its positional arguments, without depending on a mounted helper.
        # Under --export=NIL a host step has no PATH, so slurmstepd cannot resolve a bare `bash`.
        # shellcheck disable=SC2016
        timeout "$SIGNAL_PATH_TIMEOUT_SECONDS" srun ${POSTTRAIN_STEP_WCKEY:+"--wckey=$POSTTRAIN_STEP_WCKEY"} --overlap --nodes=1 --ntasks=1 -w "$node" \
          "$BASH" -c 'test "$(cat "$1/batch_$2")" = "$3" && printf "%s\n" "$3" >"$1/host_$2"' \
          _ "$probe_dir" "$node" "$token" || fail host-step "$node"
        [ "$(cat "$probe_dir/host_$node" 2>/dev/null)" = "$token" ] || fail host-to-batch "$node"
        if [ "$3" = 0 ]; then
          timeout "$SIGNAL_PATH_TIMEOUT_SECONDS" srun ${POSTTRAIN_STEP_WCKEY:+"--wckey=$POSTTRAIN_STEP_WCKEY"} --overlap --nodes=1 --ntasks=1 -w "$node" \
            --container-name "$2" bash -c "$probe_source" _ container "$node" 0 \
            "$probe_dir" "$token" "$SIGNAL_PATH_TIMEOUT_SECONDS" || fail container-step "$node"
          [ "$(cat "$probe_dir/container_$node" 2>/dev/null)" = "$token" ] || fail container-to-batch "$node"
        fi
      done
    else
      deadline=$((SECONDS + SIGNAL_PATH_TIMEOUT_SECONDS))
      for node in $nodes; do
        until [ "$(cat "$probe_dir/container_$node" 2>/dev/null)" = "$token" ]; do
          [ "$SECONDS" -lt "$deadline" ] || fail container-acknowledgement "$node"
          sleep 1
        done
      done
      printf '%s\n' "$token" >"$probe_dir/release" || fail batch-release
    fi
    ;;
  *)
    echo "usage: verify_signal_path.sh prepare <container-name> <ray-owns-container> | container <node> <wait> <dir> <token> <timeout> | release" >&2
    exit 2
    ;;
esac
