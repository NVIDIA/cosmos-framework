# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preserve 1x1 LiDAR projection weights when warm-starting 1x2 patches."""

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor, distribute_tensor

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.checkpoint.storage.s3_filesystem import S3StorageReader
from cosmos_framework.data.sequence_packing.common.spatial_patch import normalize_spatial_patch_hw
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.pipelines.base import PipelineBase


def expand_lidar_projection(name: str, tensor: torch.Tensor) -> torch.Tensor:  # tensor: [H,C], [C,H], [H] or [C]
    """Average paired input embeddings and duplicate each predicted latent pixel.

    Patchification orders a 1x2 patch as [left channels, right channels]. The
    input thus starts as (W*x_left + W*x_right)/2 + b; the output predicts the
    old head's channels at both angular positions. This retains the learned
    projections while allowing the two positions to specialize during training.
    """
    if name.endswith("lidar2llm.weight"):
        return tensor.repeat(1, 2) / 2  # [H,2*C]
    if name.endswith("llm2lidar.weight"):
        return tensor.repeat(2, 1)  # [2*C,H]
    if name.endswith("llm2lidar.bias"):
        return tensor.repeat(2)  # [2*C]
    if name.endswith("lidar2llm.bias"):
        return tensor.clone()  # [H]
    raise ValueError(f"Not a LiDAR projection parameter: {name}")


class LidarPatchWarmStart(Callback):
    """Adapt only the named source checkpoint; resumed 1x2 weights stay intact."""

    def __init__(self, source_checkpoint: str, credential_path: str) -> None:
        self.source_checkpoint: str = source_checkpoint.rstrip("/")
        self.credential_path: str = credential_path

    @torch.no_grad()
    def on_load_checkpoint_end(
        self, model: PipelineBase, iteration: int = 0, checkpoint_path: str | None = None
    ) -> None:
        if checkpoint_path is None:
            return
        if checkpoint_path.rstrip("/") != self.source_checkpoint:
            if iteration == 0:
                raise ValueError(
                    f"LiDAR patch warm-start source mismatch: loaded {checkpoint_path!r}, "
                    f"but the adapter expects {self.source_checkpoint!r}. "
                    "Set checkpoint.load_path and the adapter's source_checkpoint to the same 1x1 checkpoint; "
                    "otherwise the skipped LiDAR projection heads remain randomly initialized."
                )
            return
        if iteration != 0:
            raise ValueError("LiDAR patch adaptation requires a fresh optimizer warm start")
        config = model.config.diffusion_expert_config
        if normalize_spatial_patch_hw(config.lidar_patch_spatial_hw) != (1, 2):
            raise ValueError("This adapter is specifically for 1x1 to 1x2 LiDAR patches")
        networks = ("net", "net_ema") if model.config.ema.enabled else ("net",)
        parameters = {
            f"{network}.{head}.{name}": parameter
            for network in networks
            for head in ("lidar2llm", "llm2lidar")
            for name, parameter in getattr(getattr(model, network), head).named_parameters()
        }  # dict[str, Tensor[H,C], Tensor[C,H], Tensor[H] or Tensor[C]]
        rank = dist.get_rank() if dist.is_initialized() else 0
        adapted: dict[str, torch.Tensor] = {}
        load_error: BaseException | None = None
        error_message: list[str | None] = [None]
        if rank == 0:
            try:
                reader = S3StorageReader(self.credential_path, self.source_checkpoint + "/model")
                metadata = reader.read_metadata()
                source = {
                    name: torch.empty(
                        metadata.state_dict_metadata[name].size,
                        dtype=metadata.state_dict_metadata[name].properties.dtype,
                    )
                    for name in parameters
                }  # dict[str, Tensor[H,C], Tensor[C,H], Tensor[H] or Tensor[C]]
                dcp.load(source, storage_reader=reader, no_dist=True)
                for name, parameter in parameters.items():
                    value = expand_lidar_projection(name, source[name]).to(
                        device=parameter.device, dtype=parameter.dtype
                    )  # [*parameter.shape]
                    if value.shape != parameter.shape:
                        raise ValueError(f"Adapted {name} shape {value.shape} != {parameter.shape}")
                    adapted[name] = value  # [*parameter.shape]
            # DCP wraps storage failures in CheckpointException, a BaseException subclass.
            except (Exception, dcp.CheckpointException) as error:
                load_error = error
                error_message[0] = (
                    f"LiDAR patch adaptation failed for {self.source_checkpoint!r}: {type(error).__name__}: {error}"
                )
        # All ranks receive the outcome before entering any projection-weight collective.
        if dist.is_initialized():
            dist.broadcast_object_list(error_message, src=0, device=next(iter(parameters.values())).device)
        if error_message[0] is not None:
            raise RuntimeError(error_message[0]) from load_error
        for name, parameter in parameters.items():
            if rank == 0:
                value = adapted[name]  # [*parameter.shape]
            else:
                value = torch.empty(
                    parameter.shape, device=parameter.device, dtype=parameter.dtype
                )  # [*parameter.shape]
            if dist.is_initialized():
                dist.broadcast(value, src=0)
            if isinstance(parameter, DTensor):
                value = distribute_tensor(
                    value, parameter.device_mesh, parameter.placements
                )  # DTensor[*parameter.shape]
            parameter.copy_(value)
        log.info(f"Adapted {len(parameters)} regular/EMA LiDAR projection tensors from 1x1 to 1x2 patches")
