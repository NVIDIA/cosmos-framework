# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run the Generator models in a loopback Triton server."""

import signal
import sys

from pytriton.triton import Triton, TritonConfig, TritonLifecyclePolicy

from ...configs.generator import GeneratorConfig
from .pipeline import Cosmos3


def serve(config: GeneratorConfig) -> None:
    # PyTriton stops only on SIGINT; exit on SIGTERM as well so that `finally`
    # shuts down the vLLM-Omni engines and their worker processes.
    signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    triton = Triton(
        config=TritonConfig(
            exit_timeout_secs=1,
            allow_http=False,
            log_verbose=1,
            grpc_address="127.0.0.1",
            grpc_port=config.server.triton_grpc_port,
            metrics_address="127.0.0.1",
            metrics_port=config.server.triton_metrics_port,
        ),
        triton_lifecycle_policy=TritonLifecyclePolicy(launch_triton_on_startup=False),
    )
    pipeline = Cosmos3(config)
    try:
        with triton:
            pipeline.bind(triton)
            triton.serve()
    finally:
        # PyTriton must finish or cancel its callbacks before the engines go away.
        pipeline.finalize()
