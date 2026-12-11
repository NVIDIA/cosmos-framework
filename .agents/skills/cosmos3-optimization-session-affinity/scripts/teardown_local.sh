#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Stop the containers started by launch_local.sh, saving each container's log first.
# Usage: teardown_local.sh [LOG_DIR]   (default ./outputs/logs)
set -uo pipefail
LOG_DIR="${1:-outputs/logs}"
mkdir -p "$LOG_DIR"
for name in cosmos3-sa-worker-1 cosmos3-sa-worker-0 cosmos3-sa-frontend; do
  docker container inspect "$name" >/dev/null 2>&1 || continue
  docker stop -t 30 "$name" >/dev/null
  docker logs "$name" > "$LOG_DIR/$name.log" 2>&1
  docker rm "$name" >/dev/null
  echo "stopped $name, log in $LOG_DIR/$name.log"
done
docker volume rm cosmos3-sa-discovery >/dev/null 2>&1 || true
