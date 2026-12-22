#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run the repository-owned two-node asymmetric NIXL qualification inside a Slurm allocation.
# The container image must already satisfy the package contract checked by nixl_preflight.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
VLLM_VENV="${VLLM_VENV:-/opt/venv/cosmos_rl}"
PYTHON_BIN="$VLLM_VENV/bin/python"
# This wrapper runs on the Slurm launcher host, while VLLM_VENV exists inside each persistent
# container. Checking it here rejects a valid image before the all-node in-container preflight can
# run; VENV_ACTIVATE/PREFLIGHT_CMD below validate the path on every participating node instead.

# The launcher resolves UCX separately in each node's container; an inherited image or head-node
# NIC list must not reach workers.
RAY_RUNTIME_ENV="export POSTTRAIN_NIXL_AUTO=1 POSTTRAIN_NIXL_RAYLETS_READY=1"
PREFLIGHT_CMD="$PYTHON_BIN -m cosmos_framework.posttrain.utils.nixl_preflight"
TEST_CMD="export POSTTRAIN_NIXL_CROSS_NODE=1; \
$PYTHON_BIN -m pytest -q -rP --L1 --GPU \
cosmos_framework/posttrain/tests/test_workers_nixl_e2e.py::test_probe_buffer_can_be_deregistered_and_reallocated \
cosmos_framework/posttrain/tests/test_workers_nixl_e2e.py::test_second_sync_delivers_new_weights_not_stale_ones \
cosmos_framework/posttrain/tests/test_workers_nixl_e2e.py::test_real_actor_to_actor_value_probe \
cosmos_framework/posttrain/tests/test_workers_nixl_e2e.py::test_forced_cross_node_actor_to_actor_probe \
cosmos_framework/posttrain/tests/test_comm_weight_sync_asym.py::test_vllm_sync_nixl_hsdp2x2_policy4_to_rollout2_selected_actors \
cosmos_framework/posttrain/tests/test_comm_weight_sync_asym.py::test_vllm_sync_nixl_policy2_to_rollout4_direct_actor_fanout \
cosmos_framework/posttrain/tests/test_comm_weight_sync_asym.py::test_vllm_sync_nixl_multi_engine_direct_actor_fanout"

export REPO_ROOT
export CONTAINER_NAME="${CONTAINER_NAME:-posttrain_mn}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
export RAY_PORT="${RAY_PORT:-6380}"
export VENV_ACTIVATE="${VENV_ACTIVATE:-$VLLM_VENV/bin/activate}"
export PREFLIGHT_CMD
export RUN_CMD="$TEST_CMD"
export RAY_RUNTIME_ENV
exec "$REPO_ROOT/cosmos_framework/posttrain/utils/launch_multinode.sh"
