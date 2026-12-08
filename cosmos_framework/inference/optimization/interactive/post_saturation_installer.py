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

"""Installation entry point for interactive AR post-saturation modes."""

from typing import Any

from loguru import logger as log

from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    AR_POST_SATURATION_CUDA_GRAPH_MODE,
    AR_POST_SATURATION_STATIC_COMPILE_MODES,
    ARPostSaturationRuntime,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_static_compile import (
    apply_ar_post_saturation_static_compile,
)


def install_ar_post_saturation_mode(model: Any) -> None:
    """Install optional AR post-saturation routing after checkpoint load."""
    mode = model.pipeline.config.compile.ar_post_saturation_mode
    if mode == "default":
        return
    implementation = getattr(model.pipeline.config, "teacher_forcing_kv_implementation", None)
    # Reject multiview Flex explicitly rather than falling through to the single-view installer.
    if implementation == "multiview_flex_kv":
        raise ValueError(
            "Multiview FlexAttention does not support post-saturation modes. "
            "Use --ar-post-saturation-mode default or bounded multiview_maskless_kv inference."
        )
    if implementation == "multiview_maskless_kv":
        if mode != "static-compile":
            raise ValueError("Causal multiview post-saturation inference supports only static-compile.")
        if model.pipeline.config.rolling_kv_cache_chunks is None or not model.pipeline.net.teacher_forcing_maskless:
            raise ValueError("Multiview post-saturation static compile requires bounded rolling maskless inference.")
        if model.pipeline.config.compile.enabled or model.pipeline.config.compile.use_cuda_graphs:
            raise ValueError(
                "Multiview post-saturation static compile requires --no-use-torch-compile and --no-use-cuda-graphs."
            )
        if model.pipeline.parallel_dims is not None and model.pipeline.parallel_dims.dp_enabled:
            raise ValueError("Multiview post-saturation static compile requires dp_shard_size=1.")
        # The rolling sampler installs precision-preserving layer routers once,
        # and selects them only for saturated noisy reads. Do not install the
        # single-view routers here: doing so would bypass the rolling options.
        return
    if mode not in AR_POST_SATURATION_STATIC_COMPILE_MODES:
        raise ValueError(f"Unsupported ar_post_saturation_mode={mode!r}")
    if getattr(model, "_ar_post_saturation_static_compile_installed", False):
        return

    if mode == AR_POST_SATURATION_CUDA_GRAPH_MODE and model.pipeline.config.compile.enabled:
        raise ValueError(
            "ar_post_saturation_mode='cuda-graph' installs its own fixed-shape decoder compilation "
            "inside explicitly captured coarse graphs. Hence global torch.compile must be disabled in this mode. "
            "Use --no-use-torch-compile with --ar-post-saturation-mode cuda-graph."
        )
    if mode == AR_POST_SATURATION_CUDA_GRAPH_MODE and model.pipeline.config.compile.use_cuda_graphs:
        raise ValueError(
            "ar_post_saturation_mode='cuda-graph' explicitly owns its capture stream, graph pool, and "
            "fixed-address input buffers. Hence global use_cuda_graphs must be disabled in this mode. "
            "Use --no-use-cuda-graphs with --ar-post-saturation-mode cuda-graph."
        )

    if model.pipeline.parallel_dims is not None and model.pipeline.parallel_dims.dp_enabled:
        raise ValueError(
            f"ar_post_saturation_mode={mode!r} has not been validated with FSDP/HSDP sharded "
            "decoder layers. Use dp_shard_size=1 for this mode."
        )

    if mode == AR_POST_SATURATION_CUDA_GRAPH_MODE:
        parallel_dims = model.pipeline.parallel_dims
        enabled_parallelisms = [
            name
            for name in ("dp", "cp", "cfgp")
            if parallel_dims is not None and getattr(parallel_dims, f"{name}_enabled", False)
        ]
        if enabled_parallelisms:
            raise ValueError(
                f"ar_post_saturation_mode={mode!r} currently requires dp/CP/CFGP=1; enabled: "
                + ", ".join(enabled_parallelisms)
            )
        if model.pipeline.config.kv_cache_dtype is not None:
            raise ValueError(
                f"ar_post_saturation_mode={mode!r} currently stages refresh writes and rebuilds fixed-address "
                "history using the uncompressed KV-cache representation. Compressed KV backends have not been "
                "integrated with that capture/replay lifecycle. Use kv_cache_dtype=None."
            )

    apply_ar_post_saturation_static_compile(model.pipeline.net.language_model, model.pipeline.config.compile)
    model._ar_post_saturation_static_compile_installed = True
    if mode == AR_POST_SATURATION_CUDA_GRAPH_MODE:
        model._ar_post_saturation_runtime = ARPostSaturationRuntime()
        log.info("[AR inference] installed post-saturation static compile with coarse CUDA Graph capture")
    else:
        log.info("[AR inference] installed post-saturation static torch.compile routing")
