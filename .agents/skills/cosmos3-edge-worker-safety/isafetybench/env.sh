#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# Activate the cosmos-framework venv for this application. Source it, don't run it:
#   source env.sh
#
# COSMOS_FRAMEWORK_DIR must point at a cosmos-framework checkout that has already
# been installed (`uv sync --all-extras --group=cu128-train`, or cu130-train on
# driver r580+).

: "${COSMOS_FRAMEWORK_DIR:?set COSMOS_FRAMEWORK_DIR to your cosmos-framework checkout}"
: "${WORKER_SAFETY_ROOT:=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# shellcheck disable=SC1091
source "$COSMOS_FRAMEWORK_DIR/.venv/bin/activate"

# The setup guide says to clear LD_LIBRARY_PATH so host CUDA libraries don't
# bleed into the venv's PyTorch. Doing that alone breaks torchcodec, whose
# shared objects dlopen libnppicc.so.12 by soname and are not rpath-linked to
# the wheel that provides it (`OSError: libnppicc.so.12: cannot open shared
# object file`, raised for every FFmpeg version in turn). Rebuild the path from
# the venv's own nvidia/* wheels only: host paths stay out, torchcodec resolves.
LD_LIBRARY_PATH="$(python -c 'import glob, os.path, nvidia; print(":".join(sorted(glob.glob(os.path.join(os.path.dirname(nvidia.__file__), "*", "lib")))))')"
export LD_LIBRARY_PATH

# Keep every download for this recipe out of any pre-existing shared cache, so
# runs are reproducible against the pinned revisions rather than whatever a
# previous project happened to leave behind.
export HF_HOME="${HF_HOME:-$WORKER_SAFETY_ROOT/.hf_cache}"
export PYTHONPATH="$WORKER_SAFETY_ROOT${PYTHONPATH:+:$PYTHONPATH}"

echo "cosmos-framework : $COSMOS_FRAMEWORK_DIR"
echo "application root : $WORKER_SAFETY_ROOT"
echo "HF_HOME          : $HF_HOME"
