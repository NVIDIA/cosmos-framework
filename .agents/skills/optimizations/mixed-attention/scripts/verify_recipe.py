#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Check a Nano routing report against the expected boundary cases."""

import argparse
import json
from itertools import product
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--backend", choices=["FLASH_ATTN", "SAGE_ATTN"], required=True)
    parser.add_argument("--target", type=float, default=0.6)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if report["target_sparsity"] != args.target:
        parser.error("Wrong sparsity target")
    remaining = set(product(("generation", "transfer"), (6143, 6144), (9, 10)))
    for row in report["routes"]:
        key = (row["mode"], row["tokens"], row["step"])
        if key not in remaining:
            parser.error(f"Unexpected or duplicate case {key}")
        remaining.remove(key)
        mixed = key == ("generation", 6144, 10)
        expected = [1, 2, 22, 31, 32, 33] if mixed else list(range(36))
        if (
            row["layout"] != ("mixed60" if mixed else "dense")
            or row["dense_backend"] != args.backend
            or row["dense_layers"] != expected
            or row["sparse_layers"] != [i for i in range(36) if i not in expected]
            or row["sparse_count"] != 36 - len(expected)
        ):
            parser.error(f"Unexpected routing for {key}")
    if remaining:
        parser.error(f"Missing cases {remaining}")
    print(f"PASS {args.backend} target={args.target:g} cases=8 transfer_sparse=0 mixed_sparse=30")


if __name__ == "__main__":
    main()
