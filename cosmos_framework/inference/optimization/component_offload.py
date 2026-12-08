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

"""Phase interface for inference weight offload between the reasoner and generator towers.

Ported from the legacy ``OmniMoTModel._NoOpOffloader`` (tracked change, 2ff48110434). A resident model
keeps the no-op default; an offloading frontend replaces the pipeline's ``_component_offloader``.
"""

import torch


class NoOpComponentOffloader:
    """Default phase interface for a model whose weights remain resident."""

    def activate(self, name: str) -> None:
        """Make the named component (``"reasoner"`` or ``"generator"``) resident; no-op here."""

    def offload(self) -> None:
        """Release every offloadable component; no-op here."""


NO_OP_COMPONENT_OFFLOADER = NoOpComponentOffloader()


def materialize_inference_net_on_cpu(
    net: torch.nn.Module, *, buffer_device: torch.device = torch.device("cpu")
) -> None:
    """Materialize a meta-built network on CPU for an offloading inference frontend.

    Ported from the legacy ``omni_mot_model._materialize_inference_net_on_cpu`` (tracked change).
    """
    # Initialize nonpersistent buffers while parameters are still meta;
    # the complete checkpoint supplies weights, so do not randomize them.
    # Match resident initialization arithmetic (notably RoPE frequencies).
    # Only small buffers use the execution device; parameters remain meta.
    net.init_weights(buffer_device=buffer_device)
    net._apply(lambda tensor: torch.empty_like(tensor, device="cpu") if tensor.is_meta else tensor.cpu())


def install_text_prefill(pipeline, setup, device) -> None:
    """Bind the requested staging policy after its checkpoint weights have been loaded."""
    pipeline._prefill_text_kv = True
    if setup.enable_layerwise_offload:
        from cosmos_framework.inference.optimization.layerwise_offloading import (
            Cosmos3LayerwiseOffload,
        )

        pipeline._component_offloader = Cosmos3LayerwiseOffload(pipeline.net, torch.device(device))
    elif setup.enable_cpu_offload:
        from cosmos_framework.inference.optimization.component_offloading import Cosmos3CPUOffload

        pipeline._component_offloader = Cosmos3CPUOffload(pipeline.net, torch.device(device))
    if setup.enable_cpu_offload or setup.enable_layerwise_offload:
        # The HF factory binds these tensor constructors while the network is still on CPU.
        pipeline.tensor_kwargs["device"] = torch.device(device)
        pipeline.tensor_kwargs_fp32["device"] = torch.device(device)
