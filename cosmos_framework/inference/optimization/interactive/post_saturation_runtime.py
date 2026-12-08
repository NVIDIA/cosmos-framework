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

"""Runtime facade for interactive AR post-saturation optimizations."""

from typing import Any

from cosmos_framework.data.sequence_packing import PackedSequence
from cosmos_framework.inference.optimization.interactive.post_saturation_cuda_graph import (
    ARPostSaturationCUDAGraphManager,
)

AR_POST_SATURATION_CUDA_GRAPH_MODE = "cuda-graph"
AR_POST_SATURATION_STATIC_COMPILE_MODES = frozenset({"static-compile", AR_POST_SATURATION_CUDA_GRAPH_MODE})


class ARPostSaturationRuntime:
    """Own coarse CUDA Graph state for an installed post-saturation mode."""

    def __init__(self) -> None:
        self._cuda_graph_manager: ARPostSaturationCUDAGraphManager = ARPostSaturationCUDAGraphManager()

    def reset_for_new_generation(self) -> None:
        """Discard graph runners bound to the preceding generation's KV caches."""
        self._cuda_graph_manager.reset_for_new_generation()

    def run_cuda_graph(
        self,
        *,
        model: Any,
        kind: str,
        branch: str,
        packed_seq: PackedSequence,
        memory_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Capture or replay one coarse post-saturation graph."""
        return self._cuda_graph_manager.run(
            model=model,
            kind=kind,
            branch=branch,
            packed_seq=packed_seq,
            memory_info=memory_info,
        )


def get_ar_post_saturation_runtime(model: Any) -> ARPostSaturationRuntime:
    """Return the runtime installed for coarse post-saturation CUDA Graphs."""
    runtime = getattr(model, "_ar_post_saturation_runtime", None)
    if not isinstance(runtime, ARPostSaturationRuntime):
        raise RuntimeError("AR post-saturation CUDA Graph runtime was not installed")
    return runtime


def uses_ar_post_saturation_static_compile(model: Any) -> bool:
    """Return whether the configured mode uses static post-saturation layers."""
    return model.pipeline.config.compile.ar_post_saturation_mode in AR_POST_SATURATION_STATIC_COMPILE_MODES


def is_ar_post_saturation_static_compile_frame(model: Any, frame_idx: int) -> bool:
    """Return whether this frame uses the static post-saturation memory path."""
    if not uses_ar_post_saturation_static_compile(model):
        return False
    return _is_post_saturation_static_compile_frame(frame_idx, model.pipeline.config.kv_cache_inference_size)


def is_ar_post_saturation_cuda_graph_frame(model: Any, frame_idx: int) -> bool:
    """Return whether this frame uses coarse post-saturation CUDA Graph execution."""
    return (
        model.pipeline.config.compile.ar_post_saturation_mode == AR_POST_SATURATION_CUDA_GRAPH_MODE
        and is_ar_post_saturation_static_compile_frame(model, frame_idx)
    )


def reset_ar_post_saturation_runtime_for_generation(model: Any) -> None:
    """Reset installed coarse graphs; default and static-compile modes are no-ops."""
    if model.pipeline.config.compile.ar_post_saturation_mode != AR_POST_SATURATION_CUDA_GRAPH_MODE:
        return
    get_ar_post_saturation_runtime(model).reset_for_new_generation()


def run_ar_post_saturation_cuda_graph(
    model: Any,
    *,
    kind: str,
    branch: str,
    packed_seq: PackedSequence,
    memory_info: dict[str, Any],
) -> dict[str, Any]:
    """Capture or replay one installed coarse post-saturation graph."""
    return get_ar_post_saturation_runtime(model).run_cuda_graph(
        model=model,
        kind=kind,
        branch=branch,
        packed_seq=packed_seq,
        memory_info=memory_info,
    )


def uses_ar_forward_cuda_graph(model: Any) -> bool:
    """Whether AR frames on the static-shape path replay one explicit CUDA graph per whole forward.

    ``compile.cuda_graph_scope == "forward"`` compiles the decoder blocks without inductor's
    per-block CUDA-graph trees (see ``apply_compile``) and instead captures ``denoise`` for
    cache index >= 1 through :class:`ARPostSaturationRuntime`; the machinery is the one the
    post-saturation ``"cuda-graph"`` mode uses, so the two are mutually exclusive.
    """
    compile_config = model.pipeline.config.compile
    return bool(
        compile_config.enabled
        and compile_config.use_cuda_graphs
        and compile_config.cuda_graph_scope == "forward"
        and compile_config.ar_post_saturation_mode == "default"
    )


def get_ar_forward_cuda_graph_runtime(model: Any) -> ARPostSaturationRuntime:
    """Return the model-owned coarse-graph runtime for ``cuda_graph_scope="forward"`` (created lazily)."""
    runtime = getattr(model, "_ar_forward_cuda_graph_runtime", None)
    if not isinstance(runtime, ARPostSaturationRuntime):
        runtime = ARPostSaturationRuntime()
        model._ar_forward_cuda_graph_runtime = runtime
    return runtime


def run_ar_forward_cuda_graph(
    model: Any,
    *,
    kind: str,
    branch: str,
    packed_seq: PackedSequence,
    memory_info: dict[str, Any],
) -> dict[str, Any]:
    """Capture on first use, then replay, one whole-forward CUDA graph keyed by ``(kind, branch)``."""
    return get_ar_forward_cuda_graph_runtime(model).run_cuda_graph(
        model=model,
        kind=kind,
        branch=branch,
        packed_seq=packed_seq,
        memory_info=memory_info,
    )


def _is_post_saturation_static_compile_frame(frame_idx: int, kv_cache_inference_size: int | None) -> bool:
    """Return whether AR has reached the fixed-size rolling KV history phase."""
    if kv_cache_inference_size is None:
        raise ValueError("A static post-saturation mode requires kv_cache_inference_size to be set.")
    if kv_cache_inference_size < 2:
        raise ValueError(f"kv_cache_inference_size must be >= 2, got {kv_cache_inference_size}")
    return frame_idx >= kv_cache_inference_size - 1
