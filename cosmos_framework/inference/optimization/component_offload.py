# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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


def reject_unsupported_offload_network(net: torch.nn.Module | None) -> None:
    """Raise for a network that CPU component offload, layerwise offload and text K/V prefill cannot serve.

    The offloaders collect each MoT layer's own und-tower modules (``input_layernorm``, ``self_attn.q_proj``,
    ...) and both prefill text K/V. A language model whose layers keep the und tower elsewhere (a nested
    layer with a fused QKV projection, say) and opt out of text K/V reuse declares
    ``supports_component_offload = False`` on its ``model``.
    """
    language_model = getattr(net, "language_model", None)
    if not getattr(getattr(language_model, "model", None), "supports_component_offload", True):
        raise ValueError(
            "CPU component offload, layerwise offload and text K/V prefill are not supported with "
            f"{type(language_model).__name__}; run it resident, without enable_cpu_offload, "
            "enable_layerwise_offload or prefill_text_kv."
        )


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
    # Every caller reaches this with one of the three options set, also for a network it did not build.
    reject_unsupported_offload_network(getattr(pipeline, "net", None))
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
