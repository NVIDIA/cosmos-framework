#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Execute trusted setup fragments and a payload as separate arguments in the same shell.
# A trailing comment in one fragment cannot consume the next; exports remain visible.
set -uo pipefail

if [ "$#" -ne 6 ]; then
  echo "usage: run_container_payload.sh <workdir> <venv> <head-ip> <ray-env> <runtime-env> <payload>" >&2
  exit 2
fi
workdir="$1"
venv_activate="$2"
head_ip="$3"
ray_env="$4"
runtime_env="$5"
payload="$6"

if [ -n "$venv_activate" ]; then
  # The activate script is operator-supplied and intentionally runs in the payload shell.
  # shellcheck disable=SC1090
  source "$venv_activate" || exit $?
fi
cd "$workdir" || exit $?
export PYTHONPATH="$workdir" POSTTRAIN_HEAD_IP="$head_ip"
export HF_HOME="${HF_HOME:-$HOME/.cache}"
cache_identity="${USER:-uid_$(id -u)}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_$cache_identity}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_$cache_identity}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/vllm_$cache_identity}"

eval "$ray_env" || exit $?
eval "$runtime_env" || exit $?
# Only the Ray-owned GPU steps have a private writable container per node.
if [[ -n "${posttrain_gpu_job:-}" && "${POSTTRAIN_TQ_CACHE_PHYSICAL_CORES:-0}" == 1 ]]; then
  python -m cosmos_framework.posttrain.storage.patch.patch_transfer_queue || exit $?
fi
# Capture discovery before eval: eval alone would hide a failed command substitution.
if [ "${POSTTRAIN_NIXL_AUTO:-0}" = 1 ]; then
  posttrain_nixl_env=$(python -m cosmos_framework.posttrain.utils.ucx_devices) || exit $?
  eval "$posttrain_nixl_env" || exit $?
  unset posttrain_nixl_env
elif [ -z "${POSTTRAIN_NIXL_AUTO:-}" ]; then
  echo "WARNING: POSTTRAIN_NIXL_AUTO is not set. For NIXL workloads, pass --env POSTTRAIN_NIXL_AUTO=1 to discover node-local RDMA devices and avoid TCP fallback; see cosmos_framework/posttrain/docs/howto/multinode.md." >&2
fi
if [[ -n "${posttrain_gpu_job:-}" && -n "${AGENT_GRPO_MODEL_PATH:-}" ]]; then
  [[ "$posttrain_gpu_job" =~ ^[0-9]+$ && "${SLURM_JOB_ID:-$posttrain_gpu_job}" == "$posttrain_gpu_job" ]] || exit 2
  export SLURM_JOB_ID="$posttrain_gpu_job"
  # Activation can set Lustre paths. Install the node workspace after all site
  # overrides, immediately before starting Ray, preserving the site's EXIT trap.
  if exports=$(python -m cosmos_framework.posttrain.utils.compiler_cache enter); then
    (
      eval "$exports" || exit $?
      trap 'python -m cosmos_framework.posttrain.utils.compiler_cache leave' EXIT
      eval "$payload"
    )
    exit $?
  fi
  echo "WARNING: node-local compiler cache unavailable on $(hostname), keeping the original cache roots" >&2
fi
eval "$payload"
