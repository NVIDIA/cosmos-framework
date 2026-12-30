# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The original setup's compile switches on the standalone route."""

from __future__ import annotations

from typing import Any

import attrs
import torch

from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.inference.preprocessing.requests import ARPostSaturationMode
from cosmos_framework.runtime.backends.torch import warn_if_triton_ptxas_unsupported
from cosmos_framework.runtime.logging import log

CUDA_GRAPH_SCOPES = ("block", "forward")
COMPILED_REGIONS = ("all", "language")
_COMPILED_AR_MODES = ("static-compile", "cuda-graph")


def validate_compile_switches(cuda_graph_scope: str, compiled_region: str) -> None:
    """Reject the two literal switches before anything is written or loaded."""
    if cuda_graph_scope not in CUDA_GRAPH_SCOPES:
        raise ValueError(f"cuda_graph_scope must be one of {CUDA_GRAPH_SCOPES}, got {cuda_graph_scope!r}")
    if compiled_region not in COMPILED_REGIONS:
        raise ValueError(f"compiled_region must be one of {COMPILED_REGIONS}, got {compiled_region!r}")


def apply_triton_ptxas_compile_fallback(
    compile_config: CompileConfig,
    *,
    device: torch.device | str | int | None = None,
) -> CompileConfig:
    """Disable inference ``torch.compile`` paths when Triton's ``ptxas`` cannot target ``device``."""
    if not (compile_config.enabled or compile_config.ar_post_saturation_mode in _COMPILED_AR_MODES):
        return compile_config
    if warn_if_triton_ptxas_unsupported(device, scope="torch.compile for inference"):
        return compile_config
    return attrs.evolve(
        compile_config,
        enabled=False,
        use_cuda_graphs=False,
        ar_post_saturation_mode="default",
    )


def compile_config_from_switches(
    *,
    use_torch_compile: bool,
    use_cuda_graphs: bool,
    cuda_graph_scope: str,
    compiled_region: str,
    compile_dynamic: bool,
    dp_shard_size: int,
    cp_size: int,
    cfgp_size: int,
    ep_size: int = 1,
    ar_post_saturation_mode: ARPostSaturationMode = "default",
    device: torch.device | str | int | None = None,
) -> CompileConfig:
    """Translate the setup switches as the original ``OmniInference._get_compile_config`` did."""
    single_rank_mesh = dp_shard_size * cp_size * cfgp_size * ep_size == 1
    if use_cuda_graphs and not single_rank_mesh:
        log.warning(
            "CUDA graphs were requested but are disabled: they require dp_shard_size * cp_size * cfgp_size * ep_size == 1 "
            f"(resolved dp_shard_size={dp_shard_size}, cp_size={cp_size}, cfgp_size={cfgp_size}, ep_size={ep_size}); "
            "the run proceeds without CUDA graphs, as the original setup did silently."
        )
    config = CompileConfig(
        enabled=use_torch_compile,
        use_cuda_graphs=use_cuda_graphs and single_rank_mesh,
        cuda_graph_scope=cuda_graph_scope,
        compiled_region=compiled_region,
        compile_dynamic=compile_dynamic,
        ar_post_saturation_mode=ar_post_saturation_mode,
    )
    if device is None:
        return config
    return apply_triton_ptxas_compile_fallback(config, device=device)


def apply_original_compiler_settings() -> None:
    """Set the process-wide Dynamo state the original inference entry ran its network under."""
    import torch._dynamo.config
    import torch.fx.experimental._config

    # legacy: packages/cosmos3/cosmos3/model.py:Cosmos3OmniModel.before_load_model
    torch._dynamo.config.recompile_limit = 8
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    torch.fx.experimental._config.use_duck_shape = False


def apply_causal_multiview_compiler_settings(config: Any) -> None:
    """Restore the causal multiview inference budget after checkpoint loading."""
    from cosmos_framework.data.generator.processors.multiview import is_causal_multiview_config

    if is_causal_multiview_config(config):
        import torch._dynamo.config
        import torch.fx.experimental._config

        # Preserve the standalone attention budget from the former causal entry.
        torch._dynamo.config.recompile_limit = 512
        torch.fx.experimental._config.use_duck_shape = False
        torch._dynamo.config.accumulated_recompile_limit = 4096
