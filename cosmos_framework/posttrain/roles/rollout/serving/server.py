# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run the official vLLM server with the qualified token/media trace extension.

All arguments are forwarded to ``vllm serve``. The caller owns the process and
must configure ``AGENT_MEDIA_ROOT`` on shared storage before starting it.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

from cosmos_framework.posttrain.config.speculative import uses_block_verification
from cosmos_framework.posttrain.roles.rollout.serving.config import R3_OPTIMIZATIONS, speculative_config_argument
from cosmos_framework.posttrain.roles.rollout.serving.runtime.patch_vllm import apply_patch


def main() -> None:
    args = sys.argv[1:]
    if "--tokens-only" in args or "--no-enable-scale-out" in args:
        raise ValueError("Agent serving requires scale-out with official detokenization")
    media_root = Path(os.environ["AGENT_MEDIA_ROOT"]).resolve()
    if any(media_root == root or root in media_root.parents for root in (Path("/tmp"), Path("/dev"))):
        raise ValueError("AGENT_MEDIA_ROOT must use the authorized run directory")
    media_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AGENT_WORKER_ID", f"{socket.gethostname()}:{os.getpid()}")
    apply_patch(
        check=True,
        require_r3_snapshot=any(os.getenv(key) == "1" for key in R3_OPTIMIZATIONS.values()),
        require_block_verification=uses_block_verification(speculative_config_argument(args) or {}),
    )
    if "--enable-scale-out" not in args:
        args.append("--enable-scale-out")
    if os.environ.get("POSTTRAIN_TQ_TRAJECTORY") == "1":
        args.extend(["--middleware", "cosmos_framework.posttrain.roles.rollout.serving.media.CollectionMiddleware"])
    if os.environ.get("VLLM_SERVER_DEV_MODE") == "1":
        args.extend(["--middleware", "cosmos_framework.posttrain.roles.rollout.serving.auth.EngineControlAuth"])
    if os.environ.get("POSTTRAIN_SINGLE_TURN_PROMPTS") == "1":
        args.extend(
            [
                "--middleware",
                "cosmos_framework.posttrain.roles.rollout.serving.prepared_prompt.PreparedPromptMiddleware",
            ]
        )
    if int(os.environ.get("POSTTRAIN_SAMPLER_TOP_K", "0")) > 0:
        args.extend(
            ["--middleware", "cosmos_framework.posttrain.roles.rollout.serving.sampler_head.SamplerHeadMiddleware"]
        )
    if os.environ.get("POSTTRAIN_ENGINE_METRICS") == "1":
        args.extend(
            ["--middleware", "cosmos_framework.posttrain.roles.rollout.serving.engine_metrics.ServingMetricsMiddleware"]
        )
    os.execv(sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", *args])


if __name__ == "__main__":
    main()
