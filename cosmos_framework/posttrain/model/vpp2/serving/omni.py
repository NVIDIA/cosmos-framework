# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native asynchronous Omni diffusion scheduling for VPP2 action requests."""

import logging
import math
import time
from pathlib import Path

from cosmos_framework.posttrain.config.model import ServingTopology
from cosmos_framework.posttrain.model.omni_config import diffusion_stage_configuration
from cosmos_framework.posttrain.model.omni_gateway import OmniGateway

logger = logging.getLogger(__name__)


def stage_configuration(
    model_config: dict, robodojo_root: Path, *, replicas: int, max_batch: int, wait_ms: float
) -> dict:
    """Single logical stage with independently loaded one-GPU replicas."""
    module = "cosmos_framework.posttrain.model.vpp2.serving.omni_pipeline"
    engine_args = {
        "model_class_name": "VPP2Pipeline",
        "dtype": "float32",
        "distributed_executor_backend": "mp",
        "diffusion_load_format": "dummy",
        "enforce_eager": True,
        "cache_backend": "none",
        "enable_sleep_mode": False,
        "max_num_seqs": max_batch,
        "request_batch_max_wait_ms": wait_ms,
        "parallel_config": {"tensor_parallel_size": 1},
        "worker_extension_cls": module + ".VPP2WorkerExtension",
        "custom_pipeline_args": {
            "pipeline_class": module + ".VPP2Pipeline",
            "model_config": dict(model_config),
            "robodojo_root": str(robodojo_root),
        },
    }
    return diffusion_stage_configuration(engine_args, ServingTopology(replicas=replicas))


class OmniModel:
    def __init__(
        self,
        model_config: dict,
        robodojo_root: Path,
        timeout: float = 900,
        max_batch: int = 2,
        wait_ms: float = 10,
        replicas: int = 1,
    ) -> None:
        if type(replicas) is not int or replicas < 1 or type(max_batch) is not int or max_batch < 1:
            raise ValueError("Omni replicas and max_batch must be positive integers")
        if not math.isfinite(wait_ms) or wait_ms < 0 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Omni wait and timeout must be finite and bounded")
        self.gateway = OmniGateway.start(
            stage_configuration(model_config, robodojo_root, replicas=replicas, max_batch=max_batch, wait_ms=wait_ms),
            pipeline="VPP2Pipeline",
            timeout=timeout,
            replicas=replicas,
        )
        try:
            descriptions = self.gateway.collective("vpp2_metadata")
            if any(not item.get("history_frames") for item in descriptions):
                raise RuntimeError("An Omni replica returned invalid VPP2 metadata")
            if any(item != descriptions[0] for item in descriptions):
                raise RuntimeError("Omni replica model descriptions disagree")
            self.metadata = dict(descriptions[0], omni_replicas=replicas, omni_tensor_parallel_size=1)
        except BaseException as error:
            self.gateway.startup_failed(error)
            raise

    @property
    def failed(self) -> bool:
        return self.gateway.failed

    async def close(self) -> None:
        await self.gateway.close()

    def describe(self) -> dict:
        return dict(self.metadata)

    async def predict(self, request: dict) -> list:
        from vllm_omni.inputs.data import OmniDiffusionSamplingParams

        params = OmniDiffusionSamplingParams(seed=request["action_seed"], extra_args={"vpp2": request})
        started = time.monotonic()
        request_id, result = await self.gateway.generate(
            prompt=request["instruction"], params=params, result_key="actions"
        )
        logger.info(
            "Omni action request id=%s seed=%s worker=%s devices=%s batch=%s wall_s=%.6f",
            request_id,
            request["action_seed"],
            result.get("worker_pid"),
            result.get("worker_devices"),
            result.get("request_batch_size"),
            time.monotonic() - started,
        )
        return result["actions"]
