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

"""Autoregressive (causal) single-view video driver of the standalone inference route (RF-032-4 T4a; OWNERSHIP_MAP M-4.4).

Legacy source at T (f29a23915ed): ``projects/cosmos3/cosmos3/models/omni_mot_causal_model.py`` --
``OmniMoTCausalModel.iter_samples_from_batch_autoregressive`` (:1917-2804) moved whole as :func:`iter_ar_latents`, the module
validators ``_validate_kv_cache_dtype_supports_cuda_graphs`` (:350-371) and ``_validate_attention_sink_config`` (:430-443), and
``omni_mot_model._broadcast_seed`` (:7861-7868). The loop is the outer driver the 2026-10-27 boundary ruling assigns to inference:
it owns chunking, the KV caches, the clean-frame refresh order and the per-frame yields; the Pipeline stays the atomic single-step
denoiser and the Executor hosts the per-step helpers it calls (D-A, G6, G11: ``generate_next_frame``, ``_seed_frame_into_kv_cache``,
``build_memory_state``, the KV buffer pool and the CUDA-graph runtime reset).

Declared adaptations (task record RF-032-4 section T4a; no numerics change on the single-view branches):
- A1 host: the legacy ``self`` (``OmniMoTCausalModel``) is the executor ``host``; pipeline state is read through ``host.pipeline``
  (``config``, ``net``, ``tensor_kwargs``, ``llm_special_tokens``, ``tokenizer_vision_gen``, ``parallel_dims``, the two teacher-forcing
  policy readers). The port text is plan section 12 (``ARVideoExecutorPort`` / ``ARVideoPipelineSurface``).
- A2 inputs: the original prepared its own data inside the loop (``get_data_and_condition`` :2114-2119 / :2198-2203,
  ``_release_inference_raw_vision``, ``_get_inference_text_tokens`` :2181-2182 / :2266, ``condition_frame_indexes_vision_from_batch``
  :2195-2197). On the route the executor's shared generation prep produces the same objects once; the loop receives them as
  :class:`ARGenerationInputs` (``cosmos_framework.contracts.inference``; the prep takes plain values, :func:`request_prep_kwargs`
  maps the request onto them). The text-token semantics are unchanged: the unconditional list is the empty caption unless a negative
  prompt was supplied (the original's ``has_negative_prompt`` switch moved with the prep).
- A3 dispatch: the multiview replay iterator (:2083-2101) dispatches to ``ar_multiview_transfer.iter_multiview_transfer_ar`` (T4c-A)
  with the keywords the original forwarded; the call sites' data preparation is the executor prep's (A2). The robot multiview
  action iterator (:2045-2082) was removed with the separate-camera multiview action conditioning layout.
- A4 frustum KV retrieval (:2029-2040, :2118-2125 and the selector branches): the request's loaded geometry
  (``ARRequest.frustum_geometry``, ``preprocessing/frustum_geometry.py``) reaches the loop as ``frustum_geometry`` under the
  original's guards (single-view image2video / forward_dynamics, eager, unbounded archive).
- A5 ``_iter_ar_chunk_ranges`` is imported from ``cosmos_framework.generation.autoregressive.chunk_ranges`` (G12; the legacy spelling is kept
  because the Self-Forcing rollout bodies that call it are pinned to T); the action batch helpers from
  ``data/generator/causal/batch_ops.py`` (their landed home); ``validate_ar_static_und_cache_lengths`` from the post-saturation
  static-compile module of this leaf.
- A6 ``_broadcast_seed`` takes the device from the pipeline instead of the legacy module-global ``DEVICE``.
- A7 logging goes through ``cosmos_framework.runtime.logging.log``.
- A8 entry: the inferencer's hand-off (block 2, ``inference/ar_dispatch.py``) calls :func:`iter_ar_video` with the admitted
  ``ARRequest``; it maps the request to the legacy call-site keywords (``inference.py:4224-4236`` / ``transfer.py:1409-1419``:
  mode, guidance, seed, num_steps, shift, normalize_cfg, sampler_mode -- nothing else was passed) and asks the executor for the
  prepared inputs (``prepare_generation_inputs``). The Transfer path decoded each clean chunk through the ``on_clean_vision_chunk``
  callback (``transfer.py:1382-1418``) while the generic path decoded each yielded frame (``inference.py:280-292``); with no
  callback from the caller, the ``video_transfer`` entry forwards every clean chunk on the first payload yielded after it under
  :data:`AR_CLEAN_CHUNK_KEY`, so ``ar_outputs`` keeps the chunk cadence (same tensors, same decoder calls, after the yield instead
  of before it -- the decoder and the KV refresh share no state).
- A9 (round-2 sync, main 53114a57bb5): the legacy per-request marker ``data_batch["_preserve_transfer_numerics"]`` (the RGB-control
  frontend's opt-in; the loop no longer sees a data batch, A2) arrives as the ``preserve_transfer_numerics_marker`` keyword, read
  with the same ``is_transfer and ... is True`` rule. The T..T' merge (StreamedActionChunk chunk streaming, the KV-history
  snapshots, physical view ids, the request-scoped cache reset) is otherwise verbatim (task record RF-056-SYNC2-TRAIN2 part 4).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Generator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist

from cosmos_framework.contracts.inference import (
    ARGenerationInputs,  # block 1 S2: the executor prep's return type (D-T4-14)
)
from cosmos_framework.data.generator.causal.batch_ops import ARActionBatchOps
from cosmos_framework.data.reasoner.processors.qwen3_vl import (
    _SYSTEM_PROMPT_TRANSFER,  # the inferencer's Transfer system prompt
)
from cosmos_framework.data.sequence_packing.common.modality import compute_text_split_length
from cosmos_framework.data.sequence_packing.interactive.packers import (
    pack_input_sequence_autoregressive,
)
from cosmos_framework.inference.optimization.interactive.frustum_retrieval import (
    FrustumHistorySelector,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_runtime import (
    reset_ar_post_saturation_runtime_for_generation,
    uses_ar_post_saturation_static_compile,
)
from cosmos_framework.inference.optimization.interactive.post_saturation_static_compile import (
    validate_ar_static_und_cache_lengths,
)
from cosmos_framework.inference.pipelines.action_stream import ARHistorySnapshot, StreamedActionChunk
from cosmos_framework.inference.preprocessing.control_chunks import transfer_prompt_args
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.control_requests import append_control_emphasis
from cosmos_framework.inference.preprocessing.omni_requests import TransferHintKey
from cosmos_framework.inference.preprocessing.prompts import _get_prompt_sample_data
from cosmos_framework.model.mot.causal.kv_cache import (
    DualKVCache,  # exact import (refactor_rules [special.inference_exact_imports])
)
from cosmos_framework.model.mot.causal.kv_storage_backend import (
    validate_kv_cache_dtype,  # exact import (same row)
)
from cosmos_framework.runtime.logging import log

try:  # G12: the pure chunk partition lands in generation/autoregressive with block 1 (legacy spelling kept, A 2026-10-29).
    from cosmos_framework.generation.autoregressive.chunk_ranges import _iter_ar_chunk_ranges
except ImportError:  # pragma: no cover - exercised only before block 1 lands
    _iter_ar_chunk_ranges = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from cosmos_framework.contracts.inference import (
        ARVideoExecutorPort,  # block 1 S1 (type-only, plan section 12)
    )

__all__ = [
    "AR_CLEAN_CHUNK_KEY",
    "AR_MULTIVIEW_META_KEY",
    "AR_VALID_MODES",
    "ARGenerationInputs",
    "ARVideoHost",
    "iter_ar_latents",
    "iter_ar_latents_from_batch",
    "iter_ar_video",
    "iter_ar_video_from_batch",
    "request_loop_kwargs",
    "request_prep_kwargs",
    "transfer_ar_prompts",
    "transfer_control_norm",
]

AR_CLEAN_CHUNK_KEY = "clean_vision_chunk"
# T4c-A: the causal multiview entry yields ONE leading payload carrying what the outputs module needs from the executor prep
# (``caption_chunks`` = the consumed caption-segment metadata, ``rolling_prompt_schedule``) -- the dispatch never holds the prep.
AR_MULTIVIEW_META_KEY = "multiview_meta"
"""Payload key under which :func:`iter_ar_video` forwards a clean latent chunk ``[1,C,T_chunk,H,W]`` on the ``video_transfer``
path when the caller supplied no ``on_clean_vision_chunk`` (adaptation A8); absent on every other payload."""

AR_VALID_MODES: tuple[str, ...] = (
    "text2image",
    "text2video",
    "image2video",
    "forward_dynamics",
    "text2video_action_conditioned",
    "video_transfer",
)


class ARVideoHost(Protocol):
    """The executor surface the loop calls: ``contracts.inference.ARVideoExecutorPort`` (block 1 S1) plus the four members block 1 S2
    hoists onto ``InteractiveMoTExecutor`` (``pipeline``, ``prepare_generation_inputs``, the KV buffer pool, the CUDA-graph runtime reset).

    ``pipeline`` carries the pipeline-side state the original read on ``self``: ``config``, ``net``, ``tensor_kwargs``,
    ``llm_special_tokens``, ``tokenizer_vision_gen``, ``parallel_dims``, ``device``, ``_get_teacher_forcing_replay_policy`` and
    ``_uses_multiview_replay_kv``.
    """

    pipeline: Any

    def prepare_generation_inputs(
        self,
        prompt: str,
        *,
        height: int,
        width: int,
        num_frames: int,
        fps: float,
        negative_prompt: str | None = None,
        system_prompt: str | None = None,
        conditioning_image: torch.Tensor | None = None,
        condition_frame_indexes_vision: Sequence[int] | None = None,
        control: Mapping[str, Any] | None = None,
    ) -> ARGenerationInputs:
        """The executor's shared generation prep (block 1 S2, ``InteractiveMoTExecutor.prepare_generation_inputs``): plain values,
        because the trainer layer imports no inference type; :func:`request_prep_kwargs` maps the admitted request onto them."""
        ...

    def generate_next_frame(self, **kwargs: Any) -> torch.Tensor: ...

    def _seed_frame_into_kv_cache(self, **kwargs: Any) -> None: ...

    def _ar_kv_buffer_pool_for_generation(self) -> Any: ...

    def _reset_ar_forward_cuda_graph_runtime_for_generation(self) -> None: ...

    def prepare_single_view_ar_batch(
        self, data_batch: dict[str, Any], mode: str, prefix_frame_count: int | None
    ) -> tuple[list[int], Any]: ...

    def prepare_multiview_transfer_ar_batch(
        self, data_batch: dict[str, Any]
    ) -> tuple[list[Any], list[list[str]], Any]: ...


def _validate_kv_cache_dtype_supports_cuda_graphs(kv_cache_dtype: str | None, cuda_graph_path_active: bool) -> None:
    """Reject FP8 KV cache when the cuda-graph AR path is effectively active.

    The FP8 KV cache backend is only supported on the dynamic AR read path;
    the static cuda-graph path does not support it, so this guard rejects the
    combination instead of silently producing wrong results.
    ``cuda_graph_path_active`` must be the effective flag (compile.enabled and
    compile.use_cuda_graphs): with compile disabled the run falls back to the
    dynamic path, which is FP8-safe and must not be blocked. Kept as a
    module-level function so the guard is unit-testable on CPU without the GPU
    AR inference path.
    """
    validate_kv_cache_dtype(kv_cache_dtype)
    if kv_cache_dtype is not None and cuda_graph_path_active:
        raise NotImplementedError(
            f"kv_cache_dtype={kv_cache_dtype!r} is not supported together with cuda graphs "
            "(compile.enabled and compile.use_cuda_graphs). The FP8 KV cache "
            "is only supported on the dynamic AR read path. Set "
            "kv_cache_dtype=None or disable cuda graphs."
        )


def _validate_attention_sink_config(kv_cache_inference_size: int | None, attention_sink_size: int) -> None:
    """Validate AR-inference attention-sink cache settings."""
    if attention_sink_size < 0:
        raise ValueError(f"attention_sink_size must be >= 0, got {attention_sink_size}")
    if kv_cache_inference_size is None:
        if attention_sink_size != 0:
            raise ValueError("attention_sink_size must be 0 when kv_cache_inference_size is None")
    elif attention_sink_size >= kv_cache_inference_size:
        raise ValueError(
            "attention_sink_size must be less than kv_cache_inference_size, "
            f"got {attention_sink_size}>={kv_cache_inference_size}"
        )


def _broadcast_seed(seed: list[int], group: Any, rank: int, *, device: torch.device | str) -> list[int]:
    """``omni_mot_model._broadcast_seed`` (T :7861-7868); the device comes from the pipeline (adaptation A6)."""
    if rank == 0:
        seed_tensor = torch.tensor(seed, dtype=torch.int64, device=device)  # [len(seed)]
    else:
        seed_tensor = torch.zeros(len(seed), dtype=torch.int64, device=device)  # [len(seed)]

    dist.broadcast(seed_tensor, group=group, group_src=0)
    return seed_tensor.tolist()


def _chunk_ranges(start_frame: int, num_frames: int, chunk_size: int):
    if _iter_ar_chunk_ranges is None:
        raise ImportError(
            "cosmos_framework.generation.autoregressive.chunk_ranges is not on this tree yet (T4 block 1, G12); the AR driver needs it."
        )
    return _iter_ar_chunk_ranges(start_frame, num_frames, chunk_size)


# The transfer module imports the helpers above; bind the module without reading unfinished symbols.
from cosmos_framework.inference.pipelines.interactive import ar_multiview_transfer  # noqa: E402


def _validate_ar_mode_and_sampler(
    mode: str,
    sampler_mode: str,
    on_kv_cache_update: Callable[[ARHistorySnapshot], None] | None,
    frustum_geometry: dict[str, Any] | None,
) -> None:
    valid_modes = [
        "text2image",
        "text2video",
        "image2video",
        "forward_dynamics",
        "text2video_action_conditioned",
        "video_transfer",
    ]
    assert mode in valid_modes, (
        f"Invalid mode: {mode}. Must be one of: text2image, text2video, image2video, "
        "forward_dynamics, text2video_action_conditioned, video_transfer"
    )
    if sampler_mode not in ("rf", "distilled"):
        raise ValueError(f"sampler_mode must be 'rf' or 'distilled', got {sampler_mode!r}")
    if on_kv_cache_update is not None and (mode != "forward_dynamics" or frustum_geometry is not None):
        raise ValueError("KV history instrumentation requires forward_dynamics without frustum retrieval")


def _validate_ar_frustum(host: ARVideoHost, mode: str, frustum_geometry: dict[str, Any] | None) -> None:
    if frustum_geometry is not None:
        if mode not in ("image2video", "forward_dynamics"):
            raise ValueError("Frustum retrieval supports single-view image2video/forward_dynamics only")
        if (
            host.pipeline.config.compile.enabled
            or host.pipeline.config.compile.use_cuda_graphs
            or host.pipeline.config.compile.ar_post_saturation_mode != "default"
        ):
            raise ValueError("Frustum retrieval requires eager inference without CUDA graphs or static compile")
        if host.pipeline.config.kv_cache_inference_size is not None or host.pipeline.config.attention_sink_size != 0:
            raise ValueError(
                "Frustum retrieval requires kv_cache_inference_size=null and attention_sink_size=0 for the "
                "archive; its read policy independently configures sink/retrieved/recent frames"
            )


def _reset_ar_generation_runtime(host: ARVideoHost) -> None:
    host._reset_ar_forward_cuda_graph_runtime_for_generation()
    reset_ar_post_saturation_runtime_for_generation(host)


def _validate_ar_vision_inputs(
    pipeline: Any,
    data_batch: dict[str, Any],
    gen_data_clean: Any,
    mode: str,
    max_num_frames: int | None,
    sync_num_frames_across_ranks: bool,
    sync_process_group: Any | None,
) -> tuple[int, list[torch.Tensor], list[torch.Tensor] | None, bool, bool, int, int]:
    batch_size = gen_data_clean.batch_size
    vision_items = gen_data_clean.x0_tokens_vision
    if vision_items is None:
        raise ValueError(f"{mode} AR inference requires vision latents")
    physical_view_ids = getattr(gen_data_clean, "vision_view_ids", None)
    is_transfer = mode == "video_transfer"
    # The RGB-control frontend sets this per-request marker after validating
    # edge/blur/depth/seg. Other modes and multiview dispatch never opt in.
    preserve_transfer_numerics = is_transfer and data_batch.get("_preserve_transfer_numerics", False) is True
    generation_vision_item_idx = 0
    if is_transfer:
        replay_policy = pipeline._get_teacher_forcing_replay_policy()
        if (
            replay_policy.control_visibility != "causal"
            or not replay_policy.controls_read_strict_past_clean_rgb
            or replay_policy.clean_pass_causality != "frame"
        ):
            raise ValueError(
                "Single-view video_transfer AR requires "
                "teacher_forcing_replay_policy.control_visibility='causal' and "
                "controls_read_strict_past_clean_rgb=True and "
                "clean_pass_causality='frame'."
            )
        if pipeline.parallel_dims is not None and getattr(pipeline.parallel_dims, "cp_enabled", False):
            raise ValueError(
                "video_transfer AR inference does not support context parallelism; use context_parallel_size=1."
            )
        if gen_data_clean.num_vision_items_per_sample != [2] or len(vision_items) != 2:
            raise ValueError(
                "video_transfer AR inference requires one logical sample with [control, target] vision items; "
                f"got num_vision_items_per_sample={gen_data_clean.num_vision_items_per_sample} and "
                f"{len(vision_items)} flattened items."
            )
        if vision_items[0].shape != vision_items[1].shape:
            raise ValueError(
                "video_transfer AR inference requires aligned control and target latent shapes; "
                f"got {tuple(vision_items[0].shape)} and {tuple(vision_items[1].shape)}."
            )
        if gen_data_clean.x0_tokens_action is not None:
            raise ValueError("video_transfer AR inference does not support action tokens")
        generation_vision_item_idx = 1

    num_frames = vision_items[generation_vision_item_idx].shape[2]
    if max_num_frames is not None:
        if max_num_frames < 1:
            raise ValueError(f"max_num_frames must be >= 1, got {max_num_frames}")
        num_frames = min(num_frames, max_num_frames)
    if sync_num_frames_across_ranks and dist.is_available() and dist.is_initialized():
        frame_count = torch.tensor(
            [num_frames],
            dtype=torch.long,
            device=vision_items[generation_vision_item_idx].device,
        )  # [1]
        dist.all_reduce(frame_count, op=dist.ReduceOp.MIN, group=sync_process_group)
        synced_num_frames = int(frame_count.item())
        if synced_num_frames < 1:
            raise ValueError(f"Synchronized AR frame count must be >= 1, got {synced_num_frames}")
        if synced_num_frames != num_frames:
            log.info(f"[AR inference] truncating local latent frames {num_frames} -> {synced_num_frames}")
        num_frames = synced_num_frames

    assert batch_size == 1, "AR generation currently only supports batch_size=1"
    return (
        batch_size,
        vision_items,
        physical_view_ids,
        is_transfer,
        preserve_transfer_numerics,
        generation_vision_item_idx,
        num_frames,
    )


def _tokenize_raw_ar_batch(
    pipeline: Any,
    data_batch: dict[str, Any],
    has_negative_prompt: bool,
    is_transfer: bool,
) -> tuple[bool, list[list[int]], list[list[int]]]:
    has_negative_prompt = has_negative_prompt or (is_transfer and f"neg_{pipeline.input_caption_key}" in data_batch)
    cond_text_tokens, uncond_text_tokens = pipeline._get_inference_text_tokens(data_batch, has_negative_prompt)
    return has_negative_prompt, cond_text_tokens, uncond_text_tokens


@torch.no_grad()
def iter_ar_latents(
    host: ARVideoHost,
    inputs: ARGenerationInputs,
    *,
    # "text2image", "text2video", "image2video", "forward_dynamics",
    # "text2video_action_conditioned", or "video_transfer".
    mode: str,
    guidance: float = 1.5,
    seed: int = 1,
    num_steps: int = 35,
    shift: float = 5.0,
    normalize_cfg: bool = False,
    sampler_mode: str = "rf",
    distilled_num_steps: int | None = None,
    sync_num_frames_across_ranks: bool = False,
    sync_process_group: Any | None = None,
    prefix_frame_count: int | None = None,
    max_num_frames: int | None = None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None = None,
    frustum_geometry: dict[str, Any] | None = None,
    on_kv_cache_update: Callable[[ARHistorySnapshot], None] | None = None,
    preserve_transfer_numerics_marker: Any = False,
) -> Generator[dict[str, Any], torch.Tensor | StreamedActionChunk | None, None]:
    """
    Generate video frames autoregressively (AR) with KV caching.

    Each latent frame is denoised independently.  After denoising, the frame's
    K/V projections are stored in ``DualKVCache`` so subsequent frames can attend
    to the full temporal history without recomputing it.

    **batch_size constraint**: This function asserts ``batch_size == 1``.
    One ``DualKVCache`` is allocated per transformer layer; all
    internal text-token and action accesses are hardcoded to index ``[0]``.
    Multi-sample generation is achieved by calling this function once per sample
    (with ``seed + i``) from the inference script.

    **KV cache seeding**:
    - ``text2image`` / ``text2video`` (``start_frame=0``): text K/V are stored during
      the first AR iteration (``frame_idx=0``), which includes text tokens in its pack.
    - ``image2video`` / ``forward_dynamics`` (``start_frame=1``): a prefill
      ``denoise`` call at ``frame_idx=0`` seeds the cache with text K/V and the
      conditioned frame 0 vision K/V *before* the AR loop begins.

    Supported modes
    ---------------
    ``text2image``
        Sequence: ``[text] [v0_noisy]``  Single frame denoised (text2video with 1 frame).
    ``text2video``
        Sequence: ``[text] [v0_noisy] [v1_noisy] ...``  All frames denoised.
    ``image2video``
        Sequence: ``[text] [v0*] [v1_noisy] ...``  Frame 0 conditioned.
    ``text2video_action_conditioned``
        Sequence: ``[text] [a_null* v0_noisy] [a0* v1_noisy] ...``  Frame 0
        is generated from text, then actions control later transitions.
    ``forward_dynamics``
        Sequence: ``[text] [v0*] [a0* v1_noisy] [a1* v2_noisy] ...``
        Action ``a{i}`` (shape ``(tcf, D)``) guides the transition ``v{i} → v{i+1}``.
    ``video_transfer``
        Sequence: ``[text] [control_chunk0*] [target_chunk0] ...``. Single-view
        transfer uses the rolling AR cache. Camera-major multiview transfer
        generates synchronized target chunks with the replayed teacher-forcing
        FlexAttention mask.

    Args:
        host: The executor (plan section 12 port); ``host.pipeline`` carries the pipeline state.
        inputs: The prepared generation inputs (adaptation A2).
        mode: Generation mode — ``"text2image"``, ``"text2video"``, ``"image2video"``,
            ``"forward_dynamics"``, ``"text2video_action_conditioned"``, or ``"video_transfer"``.
        guidance: CFG guidance weight. When ``guidance == 1.0``, the
            unconditional branch is skipped (no extra forward pass).
        seed: Base random seed; each latent frame uses ``seed + frame_idx``.
        num_steps: Number of denoising steps per latent frame.
        shift: Time-shift parameter for the flow scheduler.
        normalize_cfg: Use normalized CFG interpolation instead of standard.
        sampler_mode: ``"rf"`` uses the configured RF sampler; ``"distilled"`` uses
            the configured few-step schedule directly for causal distillation.
        distilled_num_steps: Optional debug truncation for distilled schedules.
        sync_num_frames_across_ranks: Truncate to the distributed minimum latent
            frame count so all ranks issue the same FSDP forward sequence.
        sync_process_group: Optional process group used for rank synchronization.
        prefix_frame_count: Optional fixed number of clean prefix frames for
            ``image2video`` callback sampling.
        max_num_frames: Optional local cap on latent frames to generate.
        on_clean_vision_chunk: Optional callback invoked exactly once for each clean
            output chunk of shape ``[1,C,T,H,W]``, including conditioned prefixes,
            in temporal order.
        frustum_geometry: Optional RGB-frame OpenCV camera geometry. Enables
            eager frustum-IoU retrieval (single-view image2video / forward_dynamics).
        on_kv_cache_update: Optional KV-history observer (see below).
        preserve_transfer_numerics_marker: The legacy per-request ``data_batch["_preserve_transfer_numerics"]``
            marker (adaptation A9).

    Yields:
        dict payloads with:
            - ``"vision"``: one logical latent frame, shape ``(1, C, 1, H, W)`` for
              single-view generation or ``(1, C, V, H, W)`` for multiview transfer.
            - ``"action"``: action latents (``forward_dynamics`` only).

        In ``forward_dynamics``, resume the conditioned-prefix yield with
        ``.send(actions)`` to stream controls instead of using preloaded actions.
        Each control tensor must have shape ``(chunk_size * tcf, D)``. Streaming
        yields the complete generated chunk, ``(1, C, chunk_size, H, W)``, so
        the caller observes its result before sending the next control chunk.
        Close the iterator to end the stream and release its KV allocations.
        A ``StreamedActionChunk`` additionally supplies scalar or per-action-row
        domain IDs for this chunk, independent of the preloaded clip length.

        ``on_kv_cache_update`` receives populated history frame IDs after
        clean-cache refresh. It inspects actual K/V entries, not output counts.
    """
    pipeline = host.pipeline
    config = pipeline.config
    tensor_kwargs = pipeline.tensor_kwargs
    assert mode in AR_VALID_MODES, (
        f"Invalid mode: {mode}. Must be one of: text2image, text2video, image2video, "
        "forward_dynamics, text2video_action_conditioned, video_transfer"
    )
    if sampler_mode not in ("rf", "distilled"):
        raise ValueError(f"sampler_mode must be 'rf' or 'distilled', got {sampler_mode!r}")
    if on_kv_cache_update is not None and (mode != "forward_dynamics" or frustum_geometry is not None):
        raise ValueError("KV history instrumentation requires forward_dynamics without frustum retrieval")
    _validate_ar_frustum(host, mode, frustum_geometry)
    host._reset_ar_forward_cuda_graph_runtime_for_generation()
    reset_ar_post_saturation_runtime_for_generation(host)

    if mode == "video_transfer" and pipeline._uses_multiview_replay_kv():
        if config.compile.enabled:
            raise ValueError("Multiview transfer AR requires eager attention; run with --no-use-torch-compile.")
        # Adaptation A3 (T4c-A): the multiview replay iterator (T :2083-2101 -> multiview_ar.py:1887-2165) lives in
        # ``ar_multiview_transfer.py``; imported lazily as the original did (:1904) because that module imports this one's helpers.
        from cosmos_framework.inference.pipelines.interactive.ar_multiview_transfer import (
            iter_multiview_transfer_ar,
        )

        yield from iter_multiview_transfer_ar(
            host,
            inputs,
            guidance=guidance,
            seed=seed,
            num_steps=num_steps,
            shift=shift,
            normalize_cfg=normalize_cfg,
            sampler_mode=sampler_mode,
            distilled_num_steps=distilled_num_steps,
            sync_num_frames_across_ranks=sync_num_frames_across_ranks,
            sync_process_group=sync_process_group,
            max_num_frames=max_num_frames,
            on_clean_vision_chunk=on_clean_vision_chunk,
        )
        return

    # Step 1: Prepare data and build sequence plans
    condition_frame_indexes: list[int] = []
    if mode == "image2video":
        if prefix_frame_count is not None:
            if prefix_frame_count < 1:
                raise ValueError(f"prefix_frame_count must be >= 1, got {prefix_frame_count}")
            condition_frame_indexes = list(range(prefix_frame_count))
        else:
            condition_frame_indexes = list(inputs.condition_frame_indexes_vision) or [0]
    elif mode == "forward_dynamics":
        condition_frame_indexes = list(inputs.condition_frame_indexes_vision)
    gen_data_clean = inputs.gen_data_clean  # adaptation A2: the executor prep already encoded the clip

    batch_size = gen_data_clean.batch_size
    vision_items = gen_data_clean.x0_tokens_vision
    if vision_items is None:
        raise ValueError(f"{mode} AR inference requires vision latents")
    physical_view_ids = getattr(gen_data_clean, "vision_view_ids", None)
    is_transfer = mode == "video_transfer"
    # The RGB-control frontend sets this per-request marker after validating
    # edge/blur/depth/seg. Other modes and multiview dispatch never opt in.
    preserve_transfer_numerics = is_transfer and preserve_transfer_numerics_marker is True
    generation_vision_item_idx = 0
    if is_transfer:
        replay_policy = pipeline._get_teacher_forcing_replay_policy()
        if (
            replay_policy.control_visibility != "causal"
            or not replay_policy.controls_read_strict_past_clean_rgb
            or replay_policy.clean_pass_causality != "frame"
        ):
            raise ValueError(
                "Single-view video_transfer AR requires "
                "teacher_forcing_replay_policy.control_visibility='causal' and "
                "controls_read_strict_past_clean_rgb=True and "
                "clean_pass_causality='frame'."
            )
        if pipeline.parallel_dims is not None and getattr(pipeline.parallel_dims, "cp_enabled", False):
            raise ValueError(
                "video_transfer AR inference does not support context parallelism; use context_parallel_size=1."
            )
        if gen_data_clean.num_vision_items_per_sample != [2] or len(vision_items) != 2:
            raise ValueError(
                "video_transfer AR inference requires one logical sample with [control, target] vision items; "
                f"got num_vision_items_per_sample={gen_data_clean.num_vision_items_per_sample} and "
                f"{len(vision_items)} flattened items."
            )
        if vision_items[0].shape != vision_items[1].shape:
            raise ValueError(
                "video_transfer AR inference requires aligned control and target latent shapes; "
                f"got {tuple(vision_items[0].shape)} and {tuple(vision_items[1].shape)}."
            )
        if gen_data_clean.x0_tokens_action is not None:
            raise ValueError("video_transfer AR inference does not support action tokens")
        generation_vision_item_idx = 1

    num_frames = vision_items[generation_vision_item_idx].shape[2]
    if max_num_frames is not None:
        if max_num_frames < 1:
            raise ValueError(f"max_num_frames must be >= 1, got {max_num_frames}")
        num_frames = min(num_frames, max_num_frames)
    if sync_num_frames_across_ranks and dist.is_available() and dist.is_initialized():
        frame_count = torch.tensor(
            [num_frames],
            dtype=torch.long,
            device=vision_items[generation_vision_item_idx].device,
        )  # [1]
        dist.all_reduce(frame_count, op=dist.ReduceOp.MIN, group=sync_process_group)
        synced_num_frames = int(frame_count.item())
        if synced_num_frames < 1:
            raise ValueError(f"Synchronized AR frame count must be >= 1, got {synced_num_frames}")
        if synced_num_frames != num_frames:
            log.info(f"[AR inference] truncating local latent frames {num_frames} -> {synced_num_frames}")
        num_frames = synced_num_frames

    assert batch_size == 1, "AR generation currently only supports batch_size=1"

    # Step 2: Tokenize text once (conditional + unconditional for CFG) -- adaptation A2: tokens arrive prepared.
    cond_text_tokens, uncond_text_tokens = inputs.cond_text_tokens, inputs.uncond_text_tokens

    yield from _iter_single_view_ar_tail(
        host,
        mode=mode,
        guidance=guidance,
        seed=seed,
        num_steps=num_steps,
        shift=shift,
        normalize_cfg=normalize_cfg,
        sampler_mode=sampler_mode,
        distilled_num_steps=distilled_num_steps,
        prefix_frame_count=prefix_frame_count,
        on_clean_vision_chunk=on_clean_vision_chunk,
        frustum_geometry=frustum_geometry,
        condition_frame_indexes=condition_frame_indexes,
        gen_data_clean=gen_data_clean,
        vision_items=vision_items,
        is_transfer=is_transfer,
        generation_vision_item_idx=generation_vision_item_idx,
        num_frames=num_frames,
        cond_text_tokens=cond_text_tokens,
        uncond_text_tokens=uncond_text_tokens,
        physical_view_ids=physical_view_ids,
        preserve_transfer_numerics=preserve_transfer_numerics,
        on_kv_cache_update=on_kv_cache_update,
    )


def _iter_single_view_ar_tail(
    host: ARVideoHost,
    mode: str,
    guidance: float,
    seed: int,
    num_steps: int,
    shift: float,
    normalize_cfg: bool,
    sampler_mode: str,
    distilled_num_steps: int | None,
    prefix_frame_count: int | None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None,
    frustum_geometry: dict[str, Any] | None,
    condition_frame_indexes: list[int],
    gen_data_clean: Any,
    vision_items: list[torch.Tensor],
    is_transfer: bool,
    generation_vision_item_idx: int,
    num_frames: int,
    cond_text_tokens: list[list[int]] | None,
    uncond_text_tokens: list[list[int]] | None,
    physical_view_ids: list[torch.Tensor] | None,
    preserve_transfer_numerics: bool,
    on_kv_cache_update: Callable[[ARHistorySnapshot], None] | None,
) -> Generator[dict[str, Any], torch.Tensor | StreamedActionChunk | None, None]:
    # Frames N>=1 skip text (cached in und_cache), so they must pre-seed the mRoPE offset
    # that frame 0 reached right before packing vision. We pass the raw cached text length
    # here; ``pack_input_sequence_autoregressive`` adds the modality margin internally so
    # the convention is uniform across frames. Cond and uncond captions differ in length,
    # so compute both.
    _margin = host.pipeline.config.diffusion_expert_config.unified_3d_mrope_temporal_modality_margin
    cond_cached_text_offset = compute_text_split_length(
        len(cond_text_tokens[0]) if cond_text_tokens is not None else 0,
        host.pipeline.llm_special_tokens,
        has_generation=True,
    )
    uncond_cached_text_offset = compute_text_split_length(
        len(uncond_text_tokens[0]) if uncond_text_tokens is not None else 0,
        host.pipeline.llm_special_tokens,
        has_generation=True,
    )

    # Broadcast seed across CFGP group so both ranks sample the same noise each frame.
    cfgp_enabled = host.pipeline.parallel_dims is not None and host.pipeline.parallel_dims.cfgp_enabled
    if cfgp_enabled:
        seed = _broadcast_seed(
            [seed],
            host.pipeline.parallel_dims.cfgp_mesh.get_group(),
            host.pipeline.parallel_dims.cfgp_rank,
            device=host.pipeline.tensor_kwargs["device"],
        )[0]

    # CFG is active whenever guidance != 1.0 (the uncond branch contributes)
    # or CFGP is enabled (rank 1 always runs the uncond branch).
    cfg_active = guidance != 1.0 or cfgp_enabled
    if uses_ar_post_saturation_static_compile(host):
        validate_ar_static_und_cache_lengths(
            cond_text_tokens=cond_text_tokens[0] if cond_text_tokens else None,
            uncond_text_tokens=uncond_text_tokens[0] if uncond_text_tokens else None,
            cfg_active=cfg_active,
            special_tokens=host.pipeline.llm_special_tokens,
            max_s_und=host.pipeline.config.ar_static_und_cache_max_len,
        )

    # Step 3: Initialize KV caches.
    # With CFGP: each rank owns one cache (rank 0 = cond, rank 1 = uncond); dual_kv_cache_uncond unused.
    # Without CFGP: allocate a second cache for the sequential uncond branch when CFG is active.
    num_layers: int = host.pipeline.net.num_hidden_layers  # type: ignore
    # When ``torch.compile`` + CUDA graphs is enabled, the AR loop
    # at frame >= 1 reads cached gen K/V via the static-shape path
    # (``ARMemoryState(for_cuda_graphs=True)`` →
    # ``gen_cache.fetch_kv_padded``) so a single CUDA graph can be
    # captured for the rest of the video.  The captured
    # ``attention_AR_gen_only`` calls ``attention()`` with pre-built
    # varlen offsets (``cu_seqlens_q_t`` / ``cu_seqlens_kv_t``) so
    # the K tensor shape stays static at the padded max while only
    # ``cu_seqlens_kv_t[1]``'s *value* changes per frame.
    # Frame 0 — whether the i2v/forward_dynamics prefill or the
    # t2v/t2i first AR step — always runs eagerly via the
    # dynamic-shape ``ARMemoryState`` so the und cache is populated
    # cheaply.  In eager and compile-only mode (no CG) frame >= 1
    # also runs the dynamic-shape path: text tokens are dropped
    # after frame 0 and ``attention_AR_gen_only`` is a single
    # ``cat``-based dense ``attention()`` call (no varlen kwargs).
    # ``use_ar_rolling_path`` enables the static-shape AR path
    # (``ARMemoryState(for_cuda_graphs=True)``) at frame >= 1; gated
    # by the velocity_fn on ``frame_idx > 0`` so frame 0 stays on
    # the dynamic-shape branch.  Single-view video_transfer uses the
    # same path from cache idx 1 (first target denoise) onward; its
    # sink/recent history limits are applied per cache entry inside
    # ``ARMemoryState.init`` so the padded buffer's real prefix equals
    # the dynamic branch's sliced history.
    use_ar_rolling_path = (
        host.pipeline.config.compile.enabled
        and host.pipeline.config.compile.use_cuda_graphs
        and host.pipeline.config.compile.ar_post_saturation_mode == "default"
    )
    _validate_kv_cache_dtype_supports_cuda_graphs(host.pipeline.config.kv_cache_dtype, use_ar_rolling_path)

    # Chunkwise AR: generate ``chunk_size`` latent frames jointly per AR step
    # (chunk_size == 1 is the original framewise path). Must match the
    # chunkwise teacher-forcing training value so inference attends with the
    # same receptive field it was trained for.
    chunk_size = host.pipeline.config.teacher_forcing_frames_per_chunk
    if chunk_size > 1 and use_ar_rolling_path:
        raise ValueError(
            "Chunkwise AR inference (teacher_forcing_frames_per_chunk > 1) is only supported on the "
            "eager dynamic-shape path; run with --no-use-torch-compile (compile.use_cuda_graphs off)."
        )
    if is_transfer and chunk_size > 1 and ((num_frames - 1) % chunk_size != 0 or num_frames < 1 + chunk_size):
        raise ValueError(
            "video_transfer AR inference must exactly match the teacher-forcing latent partition "
            "[1, C, C, ...]: require (T - 1) % C == 0 and T >= 1 + C, got "
            f"T={num_frames}, C={chunk_size}. Adjust the input pixel-frame count."
        )

    # The static-shape compile-safe path reads via ``fetch_kv_padded``
    # / ``get_padded``, which pad to a fixed size derived from
    # ``gen_cache_size``.  That size must be finite and large enough
    # to hold the entire video.  When the config leaves it unset
    # (None = "unbounded" in eager mode), default to num_frames — but
    # only when the compile-safe path is actually in use.
    _validate_attention_sink_config(
        host.pipeline.config.kv_cache_inference_size, host.pipeline.config.attention_sink_size
    )
    transfer_sliding_window_size = host.pipeline.config.kv_cache_inference_size if is_transfer else None
    if transfer_sliding_window_size is not None:
        if chunk_size != 1:
            raise ValueError(
                "finite causal_control_with_rgb_history KV windows require teacher_forcing_frames_per_chunk=1"
            )
        if transfer_sliding_window_size < 1:
            raise ValueError("finite causal_control_with_rgb_history KV windows require kv_cache_inference_size >= 1")
    if is_transfer and host.pipeline.config.kv_cache_dtype is not None:
        raise ValueError("video_transfer AR inference requires kv_cache_dtype=None for BF16 cache storage.")
    if transfer_sliding_window_size is not None:
        # Every logical Transfer frame contributes one control and one RGB
        # cache entry. The current target has not been stored yet, so 2 * W
        # physical slots expose W controls and W - 1 RGB frames.
        gen_cache_size = 2 * transfer_sliding_window_size
        physical_attention_sink_size = 2 * host.pipeline.config.attention_sink_size
    elif is_transfer:
        gen_cache_size = 2 * num_frames + 1
        physical_attention_sink_size = 0
    else:
        gen_cache_size = host.pipeline.config.kv_cache_inference_size
        physical_attention_sink_size = host.pipeline.config.attention_sink_size
    if gen_cache_size is None and use_ar_rolling_path:
        gen_cache_size = num_frames
    # Large per-layer workspaces (in-place K/V rings and the CUDA-graph
    # static history buffers) come from a model-owned pool so they keep
    # their addresses across generations; see ``KVBufferPool``.  Rings need
    # a finite cache; unbounded caches keep the lazily grown clone storage.
    kv_buffer_pool = host._ar_kv_buffer_pool_for_generation()
    preallocate_ring = gen_cache_size is not None and chunk_size == 1  # rings need uniform entry sizes
    dual_kv_cache = [
        DualKVCache(
            gen_cache_size=gen_cache_size,
            kv_cache_dtype=host.pipeline.config.kv_cache_dtype,
            kv_cache_kernel_impl=host.pipeline.config.kv_cache_kernel_impl,
            attention_sink_size=physical_attention_sink_size,
            buffer_pool=kv_buffer_pool,
            pool_slot=layer_idx,
            preallocate_ring=preallocate_ring,
        )
        for layer_idx in range(num_layers)
    ]
    dual_kv_cache_uncond = (
        [
            DualKVCache(
                gen_cache_size=gen_cache_size,
                kv_cache_dtype=host.pipeline.config.kv_cache_dtype,
                kv_cache_kernel_impl=host.pipeline.config.kv_cache_kernel_impl,
                attention_sink_size=physical_attention_sink_size,
                buffer_pool=kv_buffer_pool,
                pool_slot=num_layers + layer_idx,
                preallocate_ring=preallocate_ring,
            )
            for layer_idx in range(num_layers)
        ]
        if cfg_active and not cfgp_enabled
        else None
    )

    try:
        # Step 4: Convert FPS tensors to list[float] for packing functions
        fps_vision_list = gen_data_clean.fps_vision.tolist() if gen_data_clean.fps_vision is not None else [24.0]
        fps_action_list = gen_data_clean.fps_action.tolist() if gen_data_clean.fps_action is not None else [24.0]
        action_domain_id = ARActionBatchOps._first_action_domain_id(gen_data_clean)
        raw_action_dim = ARActionBatchOps._first_raw_action_dim(gen_data_clean)

        # Step 5: Initialize storage for generated frames
        packed_seq = None  # Will be created for frame 0
        packed_seq_uncond = None  # Will be created when cfg_active
        next_streamed_action: torch.Tensor | StreamedActionChunk | None = None

        # Step 6: Determine starting frame and initial vision latent based on mode.
        prefix_vision_latents: list[tuple[int, torch.Tensor]] = []
        if mode in ("text2image", "text2video"):
            start_frame = 0
            has_action = False
            initial_vision_latent = None  # No vision yet
        elif mode == "text2video_action_conditioned":
            start_frame = 0
            has_action = True
            initial_vision_latent = None  # Frame 0 is generated with null action slots.
        elif mode == "video_transfer":
            start_frame = 0
            has_action = False
            initial_vision_latent = None  # Target frame 0 is generated after control chunk 0 is cached.
        elif mode == "image2video":
            has_action = False
            if prefix_frame_count is not None:
                condition_frame_indexes = condition_frame_indexes[:num_frames]
            expected_prefix = list(range(len(condition_frame_indexes)))
            if condition_frame_indexes != expected_prefix:
                raise ValueError(
                    "image2video AR inference only supports contiguous prefix conditioning from frame 0; "
                    f"got condition_frame_indexes_vision={condition_frame_indexes}."
                )
            if condition_frame_indexes[-1] >= num_frames:
                raise ValueError(
                    f"condition_frame_indexes_vision={condition_frame_indexes} exceeds latent frame count {num_frames}."
                )
            start_frame = len(condition_frame_indexes)
            for prefix_frame_idx in condition_frame_indexes:
                prefix_vision_latent = gen_data_clean.x0_tokens_vision[0][
                    :, :, prefix_frame_idx : prefix_frame_idx + 1
                ].to(**host.pipeline.tensor_kwargs)  # [1,C,1,H,W]
                prefix_vision_latents.append((prefix_frame_idx, prefix_vision_latent))
                if on_clean_vision_chunk is not None:
                    on_clean_vision_chunk(prefix_vision_latent)
                yield {"vision": prefix_vision_latent}  # Emit conditioned prefix frames immediately for streaming
            initial_vision_latent = prefix_vision_latents[0][1]  # [1,C,1,H,W]
        elif mode == "forward_dynamics":
            start_frame = 1
            has_action = True
            initial_vision_latent = gen_data_clean.x0_tokens_vision[0][:, :, 0:1, :, :].to(
                **host.pipeline.tensor_kwargs
            )  # [1,C,1,H,W]
            prefix_vision_latents.append((0, initial_vision_latent))
            if on_clean_vision_chunk is not None:
                on_clean_vision_chunk(initial_vision_latent)
            # Emit conditioned frame 0 immediately. If the caller resumes with
            # .send(action), this switches to streaming; if it resumes with
            # next()/.send(None), the preloaded action file is used.
            next_streamed_action = yield {"vision": initial_vision_latent}
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # next() resumes this yield with None, so None means "use preloaded
        # actions"; only an actual sent tensor switches the generator to
        # indefinite streaming.
        streaming_actions = next_streamed_action is not None
        if has_action and not streaming_actions and gen_data_clean.x0_tokens_action is None:
            raise ValueError(
                "forward_dynamics and text2video_action_conditioned modes require either preloaded action data "
                "or sent action tensors"
            )

        # Common packing params (reused across all pack_input_sequence_autoregressive calls)
        _tcf: int = host.pipeline.tokenizer_vision_gen.temporal_compression_factor or 4
        frustum_selector: FrustumHistorySelector | None = None
        retrieval_caches = dual_kv_cache + (dual_kv_cache_uncond or [])
        if frustum_geometry is not None:
            if streaming_actions:
                raise ValueError("Frustum retrieval requires a preloaded camera trajectory, not streamed actions")
            frustum_selector = FrustumHistorySelector.from_rgb_geometry(
                frustum_geometry, num_frames, _tcf, fps_vision_list[0]
            )
        _patch_size: int = host.pipeline.config.diffusion_expert_config.patch_spatial
        _action_dim: int = host.pipeline.config.max_action_dim
        _video_tc: bool = host.pipeline.config.video_temporal_causal
        _enable_fps_mod: bool = host.pipeline.config.diffusion_expert_config.enable_fps_modulation
        _base_fps: float = float(host.pipeline.config.diffusion_expert_config.base_fps)
        transfer_history_sink_tokens = 0
        transfer_history_control_max_tokens: int | None = None
        transfer_history_target_max_tokens: int | None = None
        if transfer_sliding_window_size is not None:
            transfer_latent_h = vision_items[0].shape[-2]
            transfer_latent_w = vision_items[0].shape[-1]
            # Cosmos3VFMNetwork zero-pads non-divisible latent grids before
            # patchifying. Count those padding patches because they occupy KV
            # sequence positions (720p: 45x80 latents -> 23x40 patches).
            transfer_patch_h = (transfer_latent_h + _patch_size - 1) // _patch_size
            transfer_patch_w = (transfer_latent_w + _patch_size - 1) // _patch_size
            transfer_tokens_per_frame = transfer_patch_h * transfer_patch_w
            recent_past_frames = transfer_sliding_window_size - host.pipeline.config.attention_sink_size - 1
            transfer_history_sink_tokens = 2 * host.pipeline.config.attention_sink_size * transfer_tokens_per_frame
            # Before C_t is cached, retain complete recent (C_j, R_j) pairs.
            transfer_history_control_max_tokens = 2 * recent_past_frames * transfer_tokens_per_frame
            # R_t additionally sees its aligned current control C_t.
            transfer_history_target_max_tokens = (2 * recent_past_frames + 1) * transfer_tokens_per_frame
        transfer_history_cache_idx = 0

        # Step 7: Prefill KV cache with text + conditioned prefix frames (image2video / forward_dynamics only).
        # For text2video (start_frame=0) the AR loop seeds the cache at frame_idx=0.
        # For modes where start_frame>0, the AR loop never sees the clean prefix, so we must run
        # forward passes here to store text K/V and prefix vision K/V before the loop begins.
        # The prefill always takes the dynamic-shape ``ARMemoryState`` path.
        # The compile + CG region is the AR loop at frame >= 1, which uses the
        # static-shape ``ARMemoryState(for_cuda_graphs=True)``.  Frame 0 is
        # one-shot, so static-shape constraints aren't needed
        if mode in ("image2video", "forward_dynamics"):
            assert initial_vision_latent is not None
            for prefix_frame_idx, prefix_vision_latent in prefix_vision_latents:
                if frustum_selector is not None:
                    prefix_history = frustum_selector.select(prefix_frame_idx)
                    for cache in retrieval_caches:
                        cache.gen_cache.select_history(prefix_frame_idx, prefix_history)
                include_text = prefix_frame_idx == 0
                host._seed_frame_into_kv_cache(
                    frame_latent=prefix_vision_latent,
                    vision_view_ids=physical_view_ids[0] if physical_view_ids is not None else None,
                    frame_idx=prefix_frame_idx,
                    use_ar_rolling_path=use_ar_rolling_path,
                    preserve_transfer_numerics=preserve_transfer_numerics,
                    dual_kv_cache=dual_kv_cache,
                    dual_kv_cache_uncond=dual_kv_cache_uncond,
                    cond_text_tokens=cond_text_tokens[0] if (cond_text_tokens and include_text) else None,
                    uncond_text_tokens=uncond_text_tokens[0] if (uncond_text_tokens and include_text) else None,
                    cond_cached_text_offset=cond_cached_text_offset,
                    uncond_cached_text_offset=uncond_cached_text_offset,
                    curr_action_latent=None,
                    action_domain_id=(
                        ARActionBatchOps._null_action_domain_id(action_domain_id) if has_action else None
                    ),
                    gen_data_clean=gen_data_clean,
                    fps_vision_list=fps_vision_list,
                    fps_action_list=fps_action_list,
                    seed=seed,
                    cfg_active=cfg_active,
                    cfgp_enabled=cfgp_enabled,
                    tcf=_tcf,
                    patch_size=_patch_size,
                    action_dim=_action_dim,
                    video_tc=_video_tc,
                    enable_fps_mod=_enable_fps_mod,
                    base_fps=_base_fps,
                    modality_margin=_margin,
                )

        def report_history(next_frame_idx: int) -> None:
            if on_kv_cache_update is not None:
                on_kv_cache_update(
                    ARHistorySnapshot(
                        next_frame_idx=next_frame_idx,
                        conditional=tuple(c.gen_cache.retained_frame_indices(next_frame_idx) for c in dual_kv_cache),
                        unconditional=tuple(
                            c.gen_cache.retained_frame_indices(next_frame_idx) for c in dual_kv_cache_uncond or []
                        ),
                    )
                )

        report_history(start_frame)

        # Step 8: AR Generation Loop (chunkwise; chunk_size == 1 is framewise).
        # Chunks follow the training partition [1, C, C, ...] in absolute latent-
        # frame index: frame 0 is its own singleton chunk, then C-frame chunks.
        # Each chunk's frames are denoised jointly -- attention_AR_gen_only uses
        # is_causal=False over the current unit, so the chunk's tokens attend
        # bidirectionally among themselves and fully to all previously generated
        # clean frames in the KV cache (strictly-earlier chunks), matching the
        # chunkwise teacher-forcing receptive field.
        # Streaming runs until the caller closes the generator. Receive one
        # complete control chunk for each jointly denoised generation unit.
        chunk_iter = (
            ((_f, _f + chunk_size) for _f in itertools.count(start_frame, chunk_size))
            if streaming_actions and has_action
            else _chunk_ranges(start_frame, num_frames, chunk_size)
        )
        for chunk_start, chunk_end in chunk_iter:
            chunk_len = chunk_end - chunk_start
            retrieved_history: list[int] = []
            if frustum_selector is not None:
                # Score once per chunk, then reuse across layers, CFG branches,
                # and all denoising steps. Positions remain absolute frame IDs.
                retrieved_history = frustum_selector.select(chunk_start, chunk_end)
                for cache in retrieval_caches:
                    cache.gen_cache.select_history(chunk_start, retrieved_history)
                if not dist.is_initialized() or dist.get_rank() == 0:
                    log.info(f"[Frustum KV] frames [{chunk_start}, {chunk_end}): history={retrieved_history}")
            if is_transfer:
                include_text = transfer_history_cache_idx == 0
                control_latent = vision_items[0][:, :, chunk_start:chunk_end].to(
                    **host.pipeline.tensor_kwargs
                )  # [1,C,chunk_len,H,W]
                host._seed_frame_into_kv_cache(
                    frame_latent=control_latent,
                    frame_idx=transfer_history_cache_idx,
                    position_frame_idx=chunk_start,
                    vision_view_ids=physical_view_ids[0] if physical_view_ids is not None else None,
                    dual_kv_cache=dual_kv_cache,
                    dual_kv_cache_uncond=dual_kv_cache_uncond,
                    cond_text_tokens=cond_text_tokens[0] if (cond_text_tokens and include_text) else None,
                    uncond_text_tokens=uncond_text_tokens[0] if (uncond_text_tokens and include_text) else None,
                    cond_cached_text_offset=cond_cached_text_offset,
                    uncond_cached_text_offset=uncond_cached_text_offset,
                    curr_action_latent=None,
                    action_domain_id=None,
                    gen_data_clean=gen_data_clean,
                    fps_vision_list=fps_vision_list,
                    fps_action_list=fps_action_list,
                    seed=seed,
                    cfg_active=cfg_active,
                    cfgp_enabled=cfgp_enabled,
                    tcf=_tcf,
                    patch_size=_patch_size,
                    action_dim=_action_dim,
                    video_tc=_video_tc,
                    enable_fps_mod=_enable_fps_mod,
                    base_fps=_base_fps,
                    modality_margin=_margin,
                    # Cache idx 0 (text + first control) stays dynamic inside the
                    # seed; every later control seed shares the static-shape path.
                    use_ar_rolling_path=use_ar_rolling_path,
                    preserve_transfer_numerics=preserve_transfer_numerics,
                    condition_frame_indexes_vision=list(range(chunk_len)),
                    transfer_history_sink_tokens=transfer_history_sink_tokens,
                    transfer_history_max_tokens=transfer_history_control_max_tokens,
                )
                transfer_history_cache_idx += 1
            if not dist.is_initialized() or dist.get_rank() == 0:
                log.info(f"[AR inference] frames [{chunk_start}, {chunk_end}) / {num_frames}")
            # Action prefix for the chunk (forward_dynamics): latent frame f is
            # driven by action a_{f-1}, so concatenate a_{chunk_start-1}..a_{chunk_end-2}
            # (tcf tokens each) into one (chunk_len*tcf, D) prefix.
            if has_action and chunk_start > 0:
                streamed_domains = None
                if streaming_actions:
                    if next_streamed_action is None:
                        raise ValueError(f"Missing streamed action tensor for frame_idx={chunk_start}")
                    if isinstance(next_streamed_action, StreamedActionChunk):
                        streamed_action = next_streamed_action.actions
                        streamed_domains = next_streamed_action.domain_ids
                        if streamed_domains.dtype != torch.long or (
                            streamed_domains.ndim != 0 and tuple(streamed_domains.shape) != (chunk_len * _tcf,)
                        ):
                            raise ValueError("Streamed domain IDs must be int64 scalar or one ID per action row")
                        if bool((streamed_domains < 0).any()) or bool(
                            (streamed_domains >= host.pipeline.config.num_embodiment_domains).any()
                        ):
                            raise ValueError("Streamed domain ID is outside the model's embedding range")
                    else:
                        streamed_action = next_streamed_action
                    if tuple(streamed_action.shape) != (chunk_len * _tcf, _action_dim):
                        raise ValueError(
                            f"Expected streamed action tensor shape {(chunk_len * _tcf, _action_dim)}, "
                            f"got {tuple(streamed_action.shape)}"
                        )
                    curr_action_latent = streamed_action.to(
                        device=host.pipeline.tensor_kwargs["device"],
                        dtype=torch.float32,
                    )  # [chunk_len*tcf,D]
                else:
                    assert gen_data_clean.x0_tokens_action is not None
                    # x0_tokens_action is a dense list; batch_size==1 so take the single entry and slice.
                    curr_action_latent = gen_data_clean.x0_tokens_action[0][
                        (chunk_start - 1) * _tcf : (chunk_end - 1) * _tcf, :
                    ].to(**host.pipeline.tensor_kwargs)  # a_{chunk_start-1}..a_{chunk_end-2}; [chunk_len*tcf, D]
                curr_action_domain_id = (
                    streamed_domains.to(device=host.pipeline.tensor_kwargs["device"])
                    if streamed_domains is not None
                    else ARActionBatchOps._slice_action_domain_id(
                        action_domain_id,
                        (chunk_start - 1) * _tcf,
                        (chunk_end - 1) * _tcf,
                    )
                )
            else:
                curr_action_latent = None
                curr_action_domain_id = (
                    ARActionBatchOps._null_action_domain_id(action_domain_id) if has_action else None
                )

            # Initialize the whole chunk with noise: [1, C, chunk_len, H, W].
            _ref0 = vision_items[generation_vision_item_idx][:, :, 0:1, :, :].to(
                **host.pipeline.tensor_kwargs
            )  # [1,C,1,H,W]
            _g = torch.Generator(device=_ref0.device).manual_seed(seed + chunk_start)
            curr_vision_latent = torch.empty(
                (1, _ref0.shape[1], chunk_len, _ref0.shape[3], _ref0.shape[4]),
                device=_ref0.device,
                dtype=_ref0.dtype,
            ).normal_(generator=_g)  # [1,C,chunk_len,H,W]

            # Per-frame pack: only project Q/K/V for the new frame, not the whole
            # history.  Drop caption tokens for every frame >= 1 — the
            # dynamic-shape ``ARMemoryState`` (eager / compile-no-CG) and the
            # static-shape ``ARMemoryState(for_cuda_graphs=True)`` (compile + CG)
            # both read und K/V from the cache populated at frame 0.  Removing
            # the und tokens from the pack at frame >= 1 also keeps the und
            # length at 0 inside the gen-only branch of
            # ``MoTDecoderLayer.forward``, so RoPE shapes stay constant across
            # frames.  When text is omitted, pre-seed the mRoPE offset
            # (cached_text_offset) so vision Q matches the cached und K; when
            # text is in the pack (frame 0), pass None so the pack itself
            # advances the offset through text + margin.
            include_text_in_pack = chunk_start == 0 and not is_transfer
            _cond_pack_text = cond_text_tokens[0] if (cond_text_tokens and include_text_in_pack) else None
            packed_seq = pack_input_sequence_autoregressive(
                vision_latent=curr_vision_latent,
                vision_view_ids=(
                    physical_view_ids[generation_vision_item_idx] if physical_view_ids is not None else None
                ),
                action_latent=curr_action_latent,
                text_tokens=_cond_pack_text,
                timestep=0.0,
                fps_vision=fps_vision_list,
                fps_action=fps_action_list if curr_action_latent is not None else None,
                special_tokens=host.pipeline.llm_special_tokens,
                latent_patch_size=_patch_size,
                condition_frame_indexes_vision=[],
                condition_frame_indexes_action=[],
                frame_idx=chunk_start,
                temporal_compression_factor=_tcf,
                video_temporal_causal=_video_tc,
                action_dim=_action_dim,
                enable_fps_modulation=_enable_fps_mod,
                base_fps=_base_fps,
                cached_text_offset=None if _cond_pack_text is not None else cond_cached_text_offset,
                unified_3d_mrope_temporal_modality_margin=_margin,
                force_action_tokens=_video_tc and host.pipeline.config.action_gen,
                action_domain_id=curr_action_domain_id,
                raw_action_dim=raw_action_dim,
            )

            # Pack unconditional frame when CFG is active. Same text_tokens gating
            # as the conditional pack above.
            if cfg_active:
                _uncond_pack_text = uncond_text_tokens[0] if (uncond_text_tokens and include_text_in_pack) else None
                packed_seq_uncond = pack_input_sequence_autoregressive(
                    vision_latent=curr_vision_latent,
                    vision_view_ids=(
                        physical_view_ids[generation_vision_item_idx] if physical_view_ids is not None else None
                    ),
                    action_latent=curr_action_latent,
                    text_tokens=_uncond_pack_text,
                    timestep=0.0,
                    fps_vision=fps_vision_list,
                    fps_action=fps_action_list if curr_action_latent is not None else None,
                    special_tokens=host.pipeline.llm_special_tokens,
                    latent_patch_size=_patch_size,
                    condition_frame_indexes_vision=[],
                    condition_frame_indexes_action=[],
                    frame_idx=chunk_start,
                    temporal_compression_factor=_tcf,
                    video_temporal_causal=_video_tc,
                    action_dim=_action_dim,
                    enable_fps_modulation=_enable_fps_mod,
                    base_fps=_base_fps,
                    cached_text_offset=None if _uncond_pack_text is not None else uncond_cached_text_offset,
                    unified_3d_mrope_temporal_modality_margin=_margin,
                    force_action_tokens=_video_tc and host.pipeline.config.action_gen,
                    action_domain_id=curr_action_domain_id,
                    raw_action_dim=raw_action_dim,
                )

            # Denoise the whole chunk jointly.
            assert packed_seq is not None
            denoised_chunk = host.generate_next_frame(
                packed_seq=packed_seq,
                packed_seq_uncond=packed_seq_uncond,
                curr_vision_latent=curr_vision_latent,
                curr_action_latent=curr_action_latent,
                cond_text_tokens=cond_text_tokens[0] if cond_text_tokens else [],
                uncond_text_tokens=uncond_text_tokens[0] if uncond_text_tokens else [],
                gen_data_clean=gen_data_clean,
                dual_kv_cache=dual_kv_cache,
                dual_kv_cache_uncond=dual_kv_cache_uncond,
                frame_idx=chunk_start,
                cache_frame_idx=transfer_history_cache_idx if is_transfer else chunk_start,
                num_frames=num_frames,
                guidance=guidance,
                num_steps=num_steps,
                shift=shift,
                seed=seed,
                normalize_cfg=normalize_cfg,
                sampler_mode=sampler_mode,
                distilled_num_steps=distilled_num_steps,
                fps_vision_list=fps_vision_list,
                fps_action_list=fps_action_list,
                use_ar_rolling_path=use_ar_rolling_path,
                preserve_transfer_numerics=preserve_transfer_numerics,
                transfer_history_sink_tokens=transfer_history_sink_tokens,
                transfer_history_max_tokens=transfer_history_target_max_tokens,
            )
            if on_clean_vision_chunk is not None:
                on_clean_vision_chunk(denoised_chunk)

            # Refresh the KV cache with each clean denoised frame of the chunk so
            # subsequent chunks attend through in-distribution K/V. The sampler left
            # the cache holding proj(x_{t_final}) + time_embed(t_final), which training
            # never saw on a context frame; without this refresh downstream chunks
            # would attend through a perturbed v_N and collapse to noise.
            # K/V are token-wise projections (independent of attention), so a
            # per-frame seed forward over a single clean frame stores the correct
            # per-frame K/V; seed in increasing frame order. Under TF/none the seed
            # uses the clean frame with σ=0 condition-mask semantics; under DF it
            # injects σ_small noise (matching the denoise-loop K/V layout).
            # Skip the global last frame (no downstream reader). For
            # image2video / forward_dynamics, the singleton prefix frames are
            # seeded by the Step 7 prefill and the loop starts past them.
            for _local_i in range(chunk_len):
                _f = chunk_start + _local_i
                if not (streaming_actions or _f < num_frames - 1):
                    continue
                # Sampler returns fp32; cast to bf16 so vae2llm matches the model graph.
                _frame_latent = denoised_chunk[:, :, _local_i : _local_i + 1].to(
                    **host.pipeline.tensor_kwargs
                )  # [1,C,1,H,W]
                _seed_action: torch.Tensor | None = None
                _seed_action_domain_id: torch.Tensor | None = None
                if has_action and _f > 0:
                    if streaming_actions:
                        _seed_action = curr_action_latent[_local_i * _tcf : (_local_i + 1) * _tcf]
                    else:
                        assert gen_data_clean.x0_tokens_action is not None
                        _seed_action = gen_data_clean.x0_tokens_action[0][(_f - 1) * _tcf : _f * _tcf, :].to(
                            **host.pipeline.tensor_kwargs
                        )  # a_{_f-1}; [tcf,D]
                    _seed_action_domain_id = ARActionBatchOps._slice_action_domain_id(
                        curr_action_domain_id if streaming_actions else action_domain_id,
                        _local_i * _tcf if streaming_actions else (_f - 1) * _tcf,
                        (_local_i + 1) * _tcf if streaming_actions else _f * _tcf,
                    )
                elif has_action:
                    _seed_action_domain_id = ARActionBatchOps._null_action_domain_id(action_domain_id)
                if frustum_selector is not None:
                    # Refresh is framewise even for chunk2 denoising. Include
                    # already-finalized frames of this chunk, never future ones.
                    refresh_history = retrieved_history + list(range(chunk_start, _f))
                    for cache in retrieval_caches:
                        cache.gen_cache.select_history(_f, refresh_history)
                host._seed_frame_into_kv_cache(
                    frame_latent=_frame_latent,
                    vision_view_ids=(
                        physical_view_ids[generation_vision_item_idx] if physical_view_ids is not None else None
                    ),
                    frame_idx=transfer_history_cache_idx if is_transfer else _f,
                    position_frame_idx=_f,
                    dual_kv_cache=dual_kv_cache,
                    dual_kv_cache_uncond=dual_kv_cache_uncond,
                    cond_text_tokens=(
                        cond_text_tokens[0] if (cond_text_tokens and _f == 0 and not is_transfer) else None
                    ),
                    uncond_text_tokens=(
                        uncond_text_tokens[0] if (uncond_text_tokens and _f == 0 and not is_transfer) else None
                    ),
                    cond_cached_text_offset=cond_cached_text_offset,
                    uncond_cached_text_offset=uncond_cached_text_offset,
                    curr_action_latent=_seed_action,
                    action_domain_id=_seed_action_domain_id,
                    gen_data_clean=gen_data_clean,
                    fps_vision_list=fps_vision_list,
                    fps_action_list=fps_action_list,
                    seed=seed,
                    cfg_active=cfg_active,
                    cfgp_enabled=cfgp_enabled,
                    tcf=_tcf,
                    patch_size=_patch_size,
                    action_dim=_action_dim,
                    video_tc=_video_tc,
                    enable_fps_mod=_enable_fps_mod,
                    base_fps=_base_fps,
                    modality_margin=_margin,
                    use_ar_rolling_path=use_ar_rolling_path,
                    preserve_transfer_numerics=preserve_transfer_numerics,
                    transfer_history_sink_tokens=transfer_history_sink_tokens,
                    transfer_history_max_tokens=transfer_history_target_max_tokens,
                )
                if is_transfer:
                    transfer_history_cache_idx += 1

            report_history(chunk_end)
            if streaming_actions and has_action:
                # A send resumes generation, so yield only at the boundary
                # where the next control chunk can actually take effect.
                next_streamed_action = yield {"vision": denoised_chunk, "action": curr_action_latent}
                continue

            # Yield each latent frame of the chunk individually so the caller can
            # decode and offload it incrementally instead of materializing the full
            # latent video on GPU first.
            for _local_i in range(chunk_len):
                _f = chunk_start + _local_i
                _frame_out = denoised_chunk[:, :, _local_i : _local_i + 1]  # [1,C,1,H,W]
                if has_action:
                    if _f > 0:
                        assert gen_data_clean.x0_tokens_action is not None
                        _action_out = gen_data_clean.x0_tokens_action[0][(_f - 1) * _tcf : _f * _tcf, :].to(
                            **host.pipeline.tensor_kwargs
                        )
                    else:
                        _action_out = None
                    payload = {"vision": _frame_out, "action": _action_out}
                else:
                    payload = {"vision": _frame_out}
                yield payload
    finally:
        # Request lifetime, not Python object lifetime, owns pooled KV slots.
        # Compiler hooks or exception tracebacks can retain the cache objects.
        # Keep pooled storage addresses stable, but release this request's
        # claims on exhaustion, close(), or a failed generation.
        for caches in (dual_kv_cache, dual_kv_cache_uncond or []):
            for cache in caches:
                cache.reset()


@torch.no_grad()
def iter_ar_latents_from_batch(
    host: ARVideoHost,
    data_batch: dict[str, Any],
    *,
    mode: str,
    guidance: float = 1.5,
    seed: int = 1,
    num_steps: int = 35,
    shift: float = 5.0,
    normalize_cfg: bool = False,
    sampler_mode: str = "rf",
    distilled_num_steps: int | None = None,
    sync_num_frames_across_ranks: bool = False,
    sync_process_group: Any | None = None,
    prefix_frame_count: int | None = None,
    max_num_frames: int | None = None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None = None,
    has_negative_prompt: bool = False,
    frustum_geometry: dict[str, Any] | None = None,
    on_kv_cache_update: Callable[[ARHistorySnapshot], None] | None = None,
    **kwargs: Any,
) -> Generator[dict[str, Any], torch.Tensor | StreamedActionChunk | None, None]:
    """
    Generate video frames autoregressively (AR) with KV caching.

    Each latent frame is denoised independently.  After denoising, the frame's
    K/V projections are stored in ``DualKVCache`` so subsequent frames can attend
    to the full temporal history without recomputing it.

    **batch_size constraint**: This function asserts ``batch_size == 1``.
    One ``DualKVCache`` is allocated per transformer layer; all
    internal text-token and action accesses are hardcoded to index ``[0]``.
    Multi-sample generation is achieved by calling this function once per sample
    (with ``seed + i``) from the inference script.

    **KV cache seeding**:
    - ``text2image`` / ``text2video`` (``start_frame=0``): text K/V are stored during
      the first AR iteration (``frame_idx=0``), which includes text tokens in its pack.
    - ``image2video`` / ``forward_dynamics`` (``start_frame=1``): a prefill
      ``denoise`` call at ``frame_idx=0`` seeds the cache with text K/V and the
      conditioned frame 0 vision K/V *before* the AR loop begins.

    Supported modes
    ---------------
    ``text2image``
        Sequence: ``[text] [v0_noisy]``  Single frame denoised (text2video with 1 frame).
    ``text2video``
        Sequence: ``[text] [v0_noisy] [v1_noisy] ...``  All frames denoised.
    ``image2video``
        Sequence: ``[text] [v0*] [v1_noisy] ...``  Frame 0 conditioned.
    ``text2video_action_conditioned``
        Sequence: ``[text] [a_null* v0_noisy] [a0* v1_noisy] ...``  Frame 0
        is generated from text, then actions control later transitions.
    ``forward_dynamics``
        Sequence: ``[text] [v0*] [a0* v1_noisy] [a1* v2_noisy] ...``
        Action ``a{i}`` (shape ``(tcf, D)``) guides the transition ``v{i} → v{i+1}``.
    ``video_transfer``
        Sequence: ``[text] [control_chunk0*] [target_chunk0] ...``. Single-view
        transfer uses the rolling AR cache. Camera-major multiview transfer
        generates synchronized target chunks with the replayed teacher-forcing
        FlexAttention mask.

    Args:
        data_batch: Raw data batch from dataloader.
        mode: Generation mode — ``"text2image"``, ``"text2video"``, ``"image2video"``,
            ``"forward_dynamics"``, ``"text2video_action_conditioned"``, or ``"video_transfer"``.
        guidance: CFG guidance weight. When ``guidance == 1.0``, the
            unconditional branch is skipped (no extra forward pass).
        seed: Base random seed; each latent frame uses ``seed + frame_idx``.
        num_steps: Number of denoising steps per latent frame.
        shift: Time-shift parameter for the flow scheduler.
        normalize_cfg: Use normalized CFG interpolation instead of standard.
        sampler_mode: ``"rf"`` uses the configured RF sampler; ``"distilled"`` uses
            the configured few-step schedule directly for causal distillation.
        distilled_num_steps: Optional debug truncation for distilled schedules.
        sync_num_frames_across_ranks: Truncate to the distributed minimum latent
            frame count so all ranks issue the same FSDP forward sequence.
        sync_process_group: Optional process group used for rank synchronization.
        prefix_frame_count: Optional fixed number of clean prefix frames for
            ``image2video`` callback sampling.
        max_num_frames: Optional local cap on latent frames to generate.
        on_clean_vision_chunk: Optional callback invoked exactly once for each clean
            output chunk of shape ``[1,C,T,H,W]``, including conditioned prefixes,
            in temporal order.
        has_negative_prompt: Use ``neg_<caption_key>`` from ``data_batch`` for the
            unconditional CFG branch instead of an empty caption.
        frustum_geometry: Optional RGB-frame OpenCV camera geometry. Enables
            configurable sink/retrieved/recent history (default 8/32/32).
            Requires eager single-view inference with an unbounded archive;
            see ``docs/inference_bimanual.md`` for the JSON contract.

    Yields:
        dict payloads with:
            - ``"vision"``: one logical latent frame, shape ``(1, C, 1, H, W)`` for
              single-view generation or ``(1, C, V, H, W)`` for multiview transfer.
            - ``"action"``: action latents (``forward_dynamics`` only).

        In ``forward_dynamics``, resume the conditioned-prefix yield with
        ``.send(actions)`` to stream controls instead of using preloaded actions.
        Each control tensor must have shape ``(chunk_size * tcf, D)``. Streaming
        yields the complete generated chunk, ``(1, C, chunk_size, H, W)``, so
        the caller observes its result before sending the next control chunk.
        Close the iterator to end the stream and release its KV allocations.
        A ``StreamedActionChunk`` additionally supplies scalar or per-action-row
        domain IDs for this chunk, independent of the preloaded clip length.

        ``on_kv_cache_update`` receives populated history frame IDs after
        clean-cache refresh. It inspects actual K/V entries, not output counts.
    """
    _validate_ar_mode_and_sampler(mode, sampler_mode, on_kv_cache_update, frustum_geometry)
    _validate_ar_frustum(host, mode, frustum_geometry)
    _reset_ar_generation_runtime(host)

    if mode == "video_transfer" and host.pipeline._uses_multiview_replay_kv():
        if host.pipeline.config.compile.enabled:
            raise ValueError("Multiview transfer AR requires eager attention; run with --no-use-torch-compile.")
        yield from ar_multiview_transfer.iter_multiview_transfer_ar_from_batch(
            host,
            data_batch=data_batch,
            guidance=guidance,
            seed=seed,
            num_steps=num_steps,
            shift=shift,
            normalize_cfg=normalize_cfg,
            sampler_mode=sampler_mode,
            distilled_num_steps=distilled_num_steps,
            sync_num_frames_across_ranks=sync_num_frames_across_ranks,
            sync_process_group=sync_process_group,
            max_num_frames=max_num_frames,
            on_clean_vision_chunk=on_clean_vision_chunk,
            has_negative_prompt=has_negative_prompt,
        )
        return

    # Step 1: Prepare data and build sequence plans
    condition_frame_indexes, gen_data_clean = host.prepare_single_view_ar_batch(data_batch, mode, prefix_frame_count)
    (
        batch_size,
        vision_items,
        physical_view_ids,
        is_transfer,
        preserve_transfer_numerics,
        generation_vision_item_idx,
        num_frames,
    ) = _validate_ar_vision_inputs(
        host.pipeline,
        data_batch,
        gen_data_clean,
        mode,
        max_num_frames,
        sync_num_frames_across_ranks,
        sync_process_group,
    )

    # Step 2: Tokenize text once (conditional + unconditional for CFG)
    has_negative_prompt, cond_text_tokens, uncond_text_tokens = _tokenize_raw_ar_batch(
        host.pipeline, data_batch, has_negative_prompt, is_transfer
    )

    yield from _iter_single_view_ar_tail(
        host,
        mode=mode,
        guidance=guidance,
        seed=seed,
        num_steps=num_steps,
        shift=shift,
        normalize_cfg=normalize_cfg,
        sampler_mode=sampler_mode,
        distilled_num_steps=distilled_num_steps,
        prefix_frame_count=prefix_frame_count,
        on_clean_vision_chunk=on_clean_vision_chunk,
        frustum_geometry=frustum_geometry,
        condition_frame_indexes=condition_frame_indexes,
        gen_data_clean=gen_data_clean,
        vision_items=vision_items,
        is_transfer=is_transfer,
        generation_vision_item_idx=generation_vision_item_idx,
        num_frames=num_frames,
        cond_text_tokens=cond_text_tokens,
        uncond_text_tokens=uncond_text_tokens,
        physical_view_ids=physical_view_ids,
        preserve_transfer_numerics=preserve_transfer_numerics,
        on_kv_cache_update=on_kv_cache_update,
    )


# --- block-2 entry (adaptation A8) --------------------------------------------------------------------------------------------


def transfer_control_norm(request: Any) -> tuple[TransferHintKey, torch.Tensor]:
    """The causal Transfer control clip as the original normalised it before building the batch (``transfer.py:1303-1340``):
    exactly one hint, trimmed to ``total_frames``, float32 under ``direct_resize`` (a directly resized depth control keeps
    training's fractional pixels), bf16 otherwise. Shared by the prep mapping and ``ar_outputs.decoder_for_request``."""
    control = request.control
    if control is None or len(control.hints) != 1:
        hints = sorted(k.value for k in control.hints) if control is not None else []
        raise ValueError(f"Causal Transfer takes exactly one control hint; got {hints}.")
    ((hint_key, frames),) = control.hints.items()  # [3,T,H,W]
    dtype = (
        torch.float32
        if getattr(request.sample, "transfer_resize_mode", "center_crop") == "direct_resize"
        else torch.bfloat16
    )
    return hint_key, uint8_to_normalized_float(frames[:, : request.total_frames], dtype=dtype)


def transfer_ar_prompts(request: Any, control: Any, prompt_port: Any | None) -> tuple[str, str | None]:
    """The causal Transfer caption pair exactly as the original built it (``transfer.py:2111-2134``, parity bisect F6, 2026-10-29).

    The prompt is formatted from a copy of the sample with ``num_frames = total_frames`` (the autoregressive arm), ``fps = round(output_fps)``
    and ``autoregressive = False`` -- so the duration / FPS / resolution sentences of Transfer training are appended in a "Meta:" paragraph ("<caption>\\n\\nMeta: The
    video is 1.4 seconds long and is of 24 FPS. This video is of 480x832 resolution.") -- through the route's ``_get_prompt_sample_data`` (``control_chunks.
    transfer_prompt_args`` is the same rule the chunked arm uses with the chunk length); the negative prompt comes from the same data
    (``negative_metadata_mode``), ``None`` when absent; ``emphasize_control_in_prompt`` appends the original's emphasis sentence last.
    ``prompt_port`` carries ``input_caption_key`` (the pipeline); ``None`` (unit tests without a pipeline) means the raw caption, which is
    NOT the legacy string -- the entry always passes the pipeline.
    """
    sample = request.sample
    if prompt_port is None:
        return sample.prompt, (sample.negative_prompt if request.has_negative_prompt else None)
    prompt_args = transfer_prompt_args(
        sample, chunk_frames=int(request.total_frames), output_fps=float(control.output_fps)
    )
    data = _get_prompt_sample_data(prompt_args, prompt_port, h=int(control.height), w=int(control.width), device="cpu")
    key = prompt_port.input_caption_key
    prompt = data[key][0]
    negative_prompt = data.get("neg_" + key, [None])[0]
    if getattr(sample, "emphasize_control_in_prompt", False):
        prompt = append_control_emphasis(prompt, list(control.hints))
    return prompt, negative_prompt


def request_prep_kwargs(request: Any, control: Any | None, *, prompt_port: Any | None = None) -> dict[str, Any]:
    """The plain values ``prepare_generation_inputs`` takes, from the admitted ``ARRequest`` (adaptation A2, block 1 S2 form).

    ``video_transfer`` follows ``build_transfer_batch``'s call in the causal path (``transfer.py:1342-1356``): the single
    normalised hint as the one control item with weight 1.0, a zero target of the same shape, no conditioned frames,
    ``share_vision_temporal_positions=True``, the media stage's model geometry and output fps, the Transfer system prompt
    (``transfer.py:894`` / ``inferencer.py`` Transfer arm). ``control_guidance`` / ``control_guidance_interval`` are the T2
    request keys the prep validates; the AR loop's CFG is its own ``guidance``. The other modes take the sample's geometry
    (``vision_size``), the request's fps and conditioned prefix, and the conditioning clip the inferencer loaded
    (``request.conditioning_image``, block 2 slice 5; ``None`` on T4a, where no prefix mode is admitted). ``forward_dynamics`` (T4b) takes the
    action arm's geometry (``request.action.height / width / num_frames``, ``preprocessing/action.ActionSampleInputs``) and hands
    ``action=[request.action.batch]`` -- the legacy ``get_action_sample_data`` batch, batch size 1 -- to the prep, which consumes it as
    ``generate_latents`` does (``action_generation.action_batch`` → ``x0_tokens_action`` / ``fps_action`` / ``action_domain_id`` /
    ``raw_action_dim``); the key is absent for every other request so the prep's signature without ``action`` keeps working. ``negative_prompt`` is passed only when
    the request carries one (the prep tokenizes the empty caption otherwise, as ``_get_inference_text_tokens`` did).
    """
    sample = request.sample
    negative_prompt = sample.negative_prompt if request.has_negative_prompt else None
    multiview = getattr(request, "multiview", None)
    if (
        multiview is not None
    ):  # T4c-A: the causal multiview arm (C's ARRequest.multiview, A's prep ``multiview=`` / ``control=``)
        entries = multiview.entries
        chunk = getattr(
            entries, "chunk", None
        )  # the consumed caption chunk: the schedule receipt's source window + seed (SIM:434-441)
        caption_chunk: dict[str, Any] | None = {
            "frame_start": 0,
            "frame_end": int(request.total_frames),
            "seed": int(request.seed),
        }
        if chunk is not None:
            caption_chunk = {
                "frame_start": int(chunk.frame_start),
                "frame_end": int(chunk.frame_end),
                "seed": int(request.seed),
            }
            segments = getattr(entries, "rolling_segments", None)
            if segments is not None:  # every consumed chunk of a segmented rolling student (SIM:388-447)
                caption_chunk["segments"] = [dict(segment) for segment in segments]
        if entries.captions is None:
            negative_prompt = entries.prompt_data.get("neg_" + prompt_port.input_caption_key, [None])[0]
        return {
            "caption_chunk": caption_chunk,
            "prompt": sample.prompt
            if entries.captions is not None
            else entries.prompt_data[prompt_port.input_caption_key][0],
            "height": int(entries.inputs.height),
            "width": int(entries.inputs.width),
            "num_frames": int(request.total_frames),
            "fps": float(request.fps),
            "negative_prompt": negative_prompt,
            "system_prompt": entries.system_prompt,
            "condition_frame_indexes_vision": list(multiview.condition_frame_indexes_vision),
            "multiview": entries.multiview,
            "control": entries.control,
        }
    if control is not None:
        prompt, negative_prompt = transfer_ar_prompts(request, control, prompt_port)
        _, control_norm = transfer_control_norm(request)  # [3,T,H,W]
        mapping = {
            "items": [control_norm],
            "weights": [1.0],
            "target": torch.zeros_like(control_norm),
            "condition_frame_indexes": [],
            "share_vision_temporal_positions": True,
            "control_guidance": 1.0,
            "control_guidance_interval": None,
        }
        return {
            "prompt": prompt,
            "height": int(control.height),
            "width": int(control.width),
            "num_frames": int(request.total_frames),
            "fps": float(control.output_fps),
            "negative_prompt": negative_prompt,
            "system_prompt": _SYSTEM_PROMPT_TRANSFER,
            "control": mapping,
        }
    action = getattr(request, "action", None)
    if action is not None:  # forward_dynamics (T4b): the action arm's geometry and its legacy-shaped data batch
        # a camera-trajectory sample hands its batch's caption (legacy interactive.py:169-174, the templates appended)
        caption = getattr(request, "caption", None)
        values = {
            "prompt": sample.prompt if caption is None else caption,
            "height": int(action.height),
            "width": int(action.width),
            "num_frames": int(action.num_frames),
            "fps": float(request.fps),
            "negative_prompt": negative_prompt,
            "system_prompt": sample.system_prompt,
            # the action batch carries the clip and the sequence plan (legacy get_action_sample_data -> the loop's
            # condition_frame_indexes_vision_from_batch); the prep takes the conditioned prefix from that plan and refuses a separate
            # conditioning image / prefix next to an action batch (parity F8, Bimanual S1 first run)
            "conditioning_image": None,
            "condition_frame_indexes_vision": None,
            "action": [action.batch],
        }
        return values
    width, height = sample.vision_size
    # the plain modes tokenize the inferencer's FORMATTED caption / negative when the request carries them (legacy's generic
    # batch, inference.py:2320: JSON metadata rewritten, the resolution sentence on the negative); the raw request fields otherwise
    caption = getattr(request, "caption", None)
    formatted_negative = getattr(request, "negative_caption", None)
    if formatted_negative is not None:
        negative_prompt = formatted_negative or None
    return {
        "prompt": sample.prompt if caption is None else caption,
        "height": int(height),
        "width": int(width),
        "num_frames": int(request.total_frames),
        "fps": float(request.fps),
        "negative_prompt": negative_prompt,
        "system_prompt": sample.system_prompt,
        "conditioning_image": request.conditioning_image,
        "condition_frame_indexes_vision": list(request.condition_frame_indexes_vision),
    }


def request_loop_kwargs(request: Any) -> dict[str, Any]:
    """The legacy call-site keywords of ``iter_samples_from_batch_autoregressive`` from an admitted ``ARRequest``.

    ``inference.py:4224-4236`` and ``transfer.py:1409-1419`` passed exactly: ``mode``, ``guidance``, ``seed``, ``num_steps``,
    ``shift``, ``normalize_cfg``, ``sampler_mode`` (+ ``has_negative_prompt``, which moved into the prep, A2). ``distilled_num_steps``
    is the student's debug truncation (``None`` unless set). ``frustum_geometry`` is the single-view call site's keyword
    (``inference.py:4592``; None unless the request carries ``kv_cache_frustum_path``). Nothing else was passed:
    ``prefix_frame_count`` / ``max_num_frames`` / the rank sync stay at their defaults.
    """
    return {
        "mode": request.mode,
        "guidance": float(request.guidance),
        "seed": int(request.seed),
        "num_steps": int(request.num_steps),
        "shift": float(request.shift),
        "normalize_cfg": bool(request.normalize_cfg),
        "sampler_mode": request.student.sampler_mode,
        "distilled_num_steps": request.student.distilled_num_steps,
        "frustum_geometry": getattr(request, "frustum_geometry", None),
    }


class _HostWithPipeline:
    """An executor without a ``pipeline`` attribute, bound to the pipeline the dispatch resolved (block 2 passes both)."""

    def __init__(self, executor: Any, pipeline: Any) -> None:
        self._executor = executor
        self.pipeline = pipeline

    def __getattr__(self, name: str) -> Any:
        return getattr(self._executor, name)


def _bind_host(executor: Any, pipeline: Any | None) -> Any:
    if pipeline is None:
        return executor
    own = getattr(executor, "pipeline", None)
    if own is pipeline or (own is None and executor is pipeline):
        return executor
    if own is None:
        return _HostWithPipeline(executor, pipeline)
    raise ValueError(
        "iter_ar_video: the executor's pipeline and the pipeline argument differ; pass the executor's own pipeline "
        "(block 2 resolves it with getattr(executor, 'pipeline', executor))."
    )


class _CleanChunkRelay:
    """Collects the clean chunks the loop reports so the entry can forward them on the next yielded payload."""

    def __init__(self) -> None:
        self._pending: list[torch.Tensor] = []

    def __call__(self, chunk: torch.Tensor) -> None:
        self._pending.append(chunk)

    def take(self) -> torch.Tensor | None:
        if not self._pending:
            return None
        if len(self._pending) > 1:  # the loop reports one chunk, then yields that chunk's frames (:878 -> :968)
            raise RuntimeError("iter_ar_video: more than one clean chunk reported before the next yielded frame.")
        return self._pending.pop()


def iter_ar_video(
    request: Any,
    *,
    executor: ARVideoExecutorPort,
    pipeline: Any | None = None,
    control: Any | None = None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None = None,
) -> Generator[dict[str, Any], torch.Tensor | None, None]:
    """Run one admitted ``ARRequest`` (plan section 12.1; the signature block 2 calls).

    Yields the loop's payloads (``{"vision": [1,C,1,H,W]}`` per latent frame, ``"action"`` on the action modes). On the
    ``video_transfer`` path with no caller callback each clean chunk is additionally forwarded under :data:`AR_CLEAN_CHUNK_KEY`
    on the first payload yielded after it (adaptation A8); ``ar_outputs.run`` decodes those instead of the single frames. A caller
    callback (the separate-VAE-GPU case) owns the decode exactly as in the original, and nothing is forwarded. A causal multiview
    request (T4c-A) first yields one :data:`AR_MULTIVIEW_META_KEY` payload with the prep's caption-chunk metadata and prompt schedule,
    then the loop's logical frames (``{"vision": [1,C,V,H,W]}``) without any relay.
    """
    host = _bind_host(executor, pipeline)
    prepare = getattr(host, "prepare_generation_inputs", None)
    if not callable(prepare):
        raise NotImplementedError(
            "iter_ar_video: the executor offers no prepare_generation_inputs(prompt, *, height, width, num_frames, fps, ...) "
            "-> ARGenerationInputs (block 1 S2, the shared generation prep of the Interactive executor)."
        )
    inputs = prepare(
        **request_prep_kwargs(request, control if control is not None else request.control, prompt_port=host.pipeline)
    )
    kwargs = request_loop_kwargs(request)
    if getattr(getattr(request, "multiview", None), "lidar", None) is not None:
        # T4d: a joint camera + LiDAR request is sampled by ``ar_multiview_joint.sample_joint_ar_video`` (the original's separate
        # ``generate_joint_samples_from_batch_autoregressive`` entry); the streaming camera loop would drop the LiDAR target silently.
        raise ValueError(
            "iter_ar_video: a joint camera + LiDAR request takes ar_multiview_joint.sample_joint_ar_video (RF-032-4 T4d), not the "
            "streaming camera loop."
        )
    if getattr(request, "multiview", None) is not None:
        # T4c-A: the causal multiview path decodes every yielded logical frame (legacy generate_rgb_chunk), so no clean-chunk
        # relay; the outputs module peels the leading metadata payload (what the prep produced for the receipts).
        yield {
            AR_MULTIVIEW_META_KEY: {
                "caption_chunks": getattr(inputs, "caption_chunk_metadata", None),
                "rolling_prompt_schedule": getattr(inputs, "rolling_prompt_schedule", None),
            }
        }
        yield from iter_ar_latents(host, inputs, on_clean_vision_chunk=on_clean_vision_chunk, **kwargs)
        return
    if on_clean_vision_chunk is not None or request.mode != "video_transfer":
        yield from iter_ar_latents(host, inputs, on_clean_vision_chunk=on_clean_vision_chunk, **kwargs)
        return
    relay = _CleanChunkRelay()
    for payload in iter_ar_latents(
        host, inputs, on_clean_vision_chunk=relay, **kwargs
    ):  # no streamed actions on this path
        chunk = relay.take()
        yield payload if chunk is None else {**payload, AR_CLEAN_CHUNK_KEY: chunk}
    if relay.take() is not None:
        raise RuntimeError("iter_ar_video: the loop reported a clean chunk after its last yielded frame.")


def iter_ar_video_from_batch(
    request: Any,
    data_batch: dict[str, Any],
    *,
    executor: ARVideoExecutorPort,
    pipeline: Any | None = None,
    on_clean_vision_chunk: Callable[[torch.Tensor], None] | None = None,
) -> Generator[dict[str, Any], torch.Tensor | None, None]:
    """Run one admitted ``ARRequest`` on the caller's own raw batch (``ar_requests.SuppliedARBatch``).

    legacy ``inference.py:4422-4434``: ``generate_batch`` handed its supplied ``data_batch`` to
    ``iter_samples_from_batch_autoregressive`` with the sample's loop keywords and ``has_negative_prompt`` read off the batch.
    Yields the loop's payloads as :func:`iter_ar_video` does for the single-view modes.
    """
    host = _bind_host(executor, pipeline)
    yield from iter_ar_latents_from_batch(
        host,
        data_batch,
        on_clean_vision_chunk=on_clean_vision_chunk,
        has_negative_prompt=f"neg_{host.pipeline.input_caption_key}" in data_batch,
        **request_loop_kwargs(request),
    )
