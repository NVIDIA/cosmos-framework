# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native VPP2 request-batch pipeline for the pinned Omni diffusion engine."""

import os
import sys
from pathlib import Path

import torch
from vllm.logger import init_logger
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.worker.diffusion_worker import CustomPipelineWorkerExtension
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from cosmos_framework.posttrain.model.vpp2.serving.inference import StatelessModel, decode_request
from cosmos_framework.posttrain.model.vpp2.serving.kernels import reference_attention

logger = init_logger(__name__)


class VPP2Pipeline(torch.nn.Module):
    supports_request_batch = True

    def __init__(self, od_config: OmniDiffusionConfig):
        super().__init__()
        options = od_config.custom_pipeline_args
        root = Path(options["robodojo_root"])
        sys.path[:0] = [str(root), str(root / "XPolicyLab")]
        with torch.device("cpu"):
            self.policy = StatelessModel(dict(options["model_config"]))
        self.weights_sources = []

    def load_weights(self, weights):
        for _ in weights:
            raise ValueError("The VPP2 constructor owns paired checkpoint loading")
        return set()

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch) -> list[DiffusionOutput]:
        if req.is_dummy_run():
            return [DiffusionOutput(output={"actions": []}) for _ in req.requests]
        requests = [decode_request(item.sampling_params.extra_args["vpp2"]) for item in req.requests]
        logger.info("VPP2 native request batch: size=%d", len(requests))
        with reference_attention():
            actions = self.policy.predict_batch(requests)
        return [
            DiffusionOutput(
                output={"actions": action},
                custom_output={
                    "action_only_output": True,
                    "actions": action,
                    "request_batch_size": len(requests),
                    "worker_pid": os.getpid(),
                    "worker_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                },
            )
            for action in actions
        ]


class VPP2WorkerExtension(CustomPipelineWorkerExtension):
    def vpp2_metadata(self) -> dict:
        with reference_attention():
            metadata = self.model_runner.pipeline.policy.describe()
        # Multi-replica RPC uses a strict codec that rejects TorchVersion subclasses.
        metadata["runtime"]["torch"] = str(metadata["runtime"]["torch"])
        return metadata
