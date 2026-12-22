#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Fetch the released Edge snapshot or just the tokenizer and processor files for a dry run."""

import sys

from huggingface_hub import snapshot_download

REVISIONS = {
    "nvidia/Cosmos3-Edge": "344d602b128d1bbdacb43b08d0a3626f46343e29",
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "Qwen/Qwen3-VL-32B-Instruct": "0cfaf48183f594c314753d30a4c4974bc75f3ccb",
}


def snapshot(model):
    return snapshot_download(
        repo_id=model,
        revision=REVISIONS[model],
        allow_patterns=None if model == "nvidia/Cosmos3-Edge" else ["*.json", "*.txt", "*.jinja"],
        max_workers=4,
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["edge"]:
        raise SystemExit("Pass edge to download the training snapshot.")
    print(snapshot("nvidia/Cosmos3-Edge"))
