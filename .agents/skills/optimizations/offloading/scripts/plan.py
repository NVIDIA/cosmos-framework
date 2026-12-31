#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Translate standard Nano Generator modes or inspect standalone vLLM layer selection."""

import argparse
import json


def generator(mode):
    kwargs = {}
    flags = []
    if mode != "none":
        kwargs.update(enable_multithread_weight_load=False, num_weight_load_threads=1)
        flags.extend(["--disable-multithread-weight-load", "--num-weight-load-threads", "1"])
    if mode == "model":
        kwargs["enable_cpu_offload"] = True
        flags.append("--enable-cpu-offload")
    elif mode == "layer":
        kwargs["enable_layerwise_offload"] = True
        flags.append("--enable-layerwise-offload")
    return {
        "oss_generator": {"COSMOS3_MEMORY__OFFLOAD_MODE": mode},
        "nim_generator": {"NIM_OFFLOAD_MODE": mode},
        "omni_kwargs": kwargs,
        "omni_flags": flags,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="runtime", required=True)
    gen = sub.add_parser("generator")
    gen.add_argument("mode", choices=("none", "model", "layer"))
    sub.add_parser("nim-reasoner")
    direct = sub.add_parser("vllm")
    direct.add_argument("--layers", type=int, required=True)
    direct.add_argument("--group", type=int, required=True)
    direct.add_argument("--count", type=int, required=True)
    direct.add_argument("--ahead", type=int, default=1)
    args = parser.parse_args()

    if args.runtime == "generator":
        result = generator(args.mode)
    elif args.runtime == "nim-reasoner":
        result = {"nim_reasoner": {"weight_offload_supported": False}, "offload_flags": []}
    else:
        if min(args.layers, args.ahead) < 1 or not 1 <= args.count <= args.group:
            parser.error("Use positive layers and lookahead, with 1 <= count <= group")
        selected = [i for i in range(args.layers) if i % args.group >= args.group - args.count]
        result = {
            "selected_indices": selected,
            "selected_count": len(selected),
            "vllm_flags": [
                "--offload-backend",
                "prefetch",
                "--offload-group-size",
                str(args.group),
                "--offload-num-in-group",
                str(args.count),
                "--offload-prefetch-step",
                str(args.ahead),
            ],
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
