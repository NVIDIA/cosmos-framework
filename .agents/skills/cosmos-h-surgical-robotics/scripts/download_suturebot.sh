#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Download and unzip SutureBot tissues from the publisher's Hugging Face dataset at a pinned revision.
#
#   SUTUREBOT_RAW_ROOT=/data/SutureBot_raw bash scripts/download_suturebot.sh 3 10   # two tissues
#   SUTUREBOT_RAW_ROOT=/data/SutureBot_raw bash scripts/download_suturebot.sh        # all ten (221 GB of zips)
#
# The dataset is CC-BY-4.0 (https://huggingface.co/datasets/jchen396/SutureBot).
#
# Each tissue is extracted into a staging directory, checked against the zip's own file list, and only
# then moved to <root>/tissue_<N>/ with a completion marker (.download_complete). A rerun skips tissues
# with the marker and redoes the others, so an interrupted run (job time limit, kill, full disk) is
# completed by running the same command again; an incomplete tissue_<N>/ is replaced only after its new
# copy is verified. The script exits non-zero if a tissue cannot be verified. A zip already in <root>
# is reused if it passes `unzip -t`. Each zip is deleted after a verified unzip unless KEEP_ZIPS=1.

set -euo pipefail

REPO=jchen396/SutureBot
REVISION=59fd8016649d605a041f2b0e4047702d2ea45ac1
MARKER=.download_complete
: "${SUTUREBOT_RAW_ROOT:?set SUTUREBOT_RAW_ROOT to the download directory}"
TISSUES=("$@")
[[ ${#TISSUES[@]} -gt 0 ]] || TISSUES=(1 2 3 4 5 6 7 8 9 10)

mkdir -p "$SUTUREBOT_RAW_ROOT"
for t in "${TISSUES[@]}"; do
    dst="$SUTUREBOT_RAW_ROOT/tissue_$t"
    zip="$SUTUREBOT_RAW_ROOT/tissue_$t.zip"
    staging="$SUTUREBOT_RAW_ROOT/.staging_tissue_$t"
    if [[ -f "$dst/$MARKER" ]]; then
        echo "tissue_$t: complete, skipping"
        continue
    fi
    [[ -e "$dst" ]] && echo "tissue_$t: $dst has no $MARKER (interrupted or older run); redoing it"

    # Reuse a zip left by an earlier run if it passes the archive test; otherwise (re)download it.
    if [[ -f "$zip" ]] && unzip -tqq "$zip" >/dev/null 2>&1; then
        echo "tissue_$t: using the existing $zip (archive test passed)"
    else
        hf download "$REPO" "tissue_$t.zip" --repo-type dataset --revision "$REVISION" --local-dir "$SUTUREBOT_RAW_ROOT"
    fi
    rm -rf "$staging"
    mkdir -p "$staging"
    unzip -q -o "$zip" -d "$staging"

    # Verify against the archive: every file under tissue_<N>/ in the zip must have been extracted.
    expected=$(unzip -Z1 "$zip" | grep "^tissue_$t/" | grep -cv '/$' || true)
    found=$(find "$staging/tissue_$t" -type f 2>/dev/null | wc -l)
    if [[ "$expected" -eq 0 || "$found" -ne "$expected" ]]; then
        echo "ERROR: tissue_$t: extracted $found of $expected files from $zip; keeping the zip, run again" >&2
        exit 1
    fi
    episodes=$(find "$staging/tissue_$t" -name ee_csv.csv | wc -l)

    touch "$staging/tissue_$t/$MARKER"
    rm -rf "$dst"
    mv "$staging/tissue_$t" "$dst"
    rm -rf "$staging"
    [[ "${KEEP_ZIPS:-0}" == 1 ]] || rm -f "$zip"
    echo "tissue_$t: $episodes episodes, $found files, verified"
done
