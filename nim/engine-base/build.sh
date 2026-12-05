#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly script_dir

usage() {
    cat <<'EOF'
Usage: ./build.sh <amd64|arm64> [docker buildx build options]

Examples:
  ./build.sh amd64 --load -t cosmos3-engine-base:dev
  ./build.sh arm64 --push -t "$NATIVE_IMAGE_REF"

The wrapper fixes --platform and TARGETARCH to the same native architecture,
selects the final `cosmos3-engine-base` target, and forwards remaining Buildx options.
EOF
}

if (($# == 0)); then
    usage >&2
    exit 2
fi

architecture="$1"
shift
case "${architecture}" in
    amd64 | arm64) ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        printf 'error: unsupported architecture %q (expected amd64 or arm64)\n' \
            "${architecture}" >&2
        exit 2
        ;;
esac

exec docker buildx build \
    --platform "linux/${architecture}" \
    --build-arg "TARGETARCH=${architecture}" \
    --target cosmos3-engine-base \
    "$@" \
    "${script_dir}"
