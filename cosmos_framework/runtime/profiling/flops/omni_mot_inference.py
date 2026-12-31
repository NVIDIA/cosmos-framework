# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Forward-only FLOP accounting for OmniMoT generation inference (VAE encoder, denoiser, VAE decoder).

The denoiser FLOPs reuse :func:`compute_omni_mot_flops_per_batch` (the training
estimator) with ``backwardpass_ratio=0.0`` and ``use_activation_checkpointing=False``.
One record is added per *executed* denoiser invocation, with the shapes of that
invocation's packed sequence. This gives, without extra factors:

* a batched cond+uncond call counts once, because its packed sequence already
  holds both branches;
* separate cond and uncond calls count separately;
* a call whose text K/V is read from the request-local cache counts only the
  generation-side work plus the attention of generation tokens to the cached keys
  (``reasoner_kv_cached=True``);
* ranks in CFG-parallel count only the branch they run.

The Wan 2.2 VAE encoder and decoder are counted per executed chunk, with the shapes
the chunk actually ran (padding included; the decoder's first latent frame is cheaper).
Work in components without an estimator (sound, LiDAR, radar tokenizers, the prompt
upsampler, a replaced VAE decoder) marks the result unsupported instead of being dropped.

The request-scoped :class:`GenerationFlopStats` is installed with
:func:`generation_flop_scope` and found by the denoiser and the VAE through a context
variable, so no counter lives on the model or the executor.

``denoiser_flops_approx`` is ``2 * N * D`` over the same invocations. ``N`` is the
number of non-embedding transformer parameters that process one token of the
pathway (text = understanding pathway, vision/action/sound = generation pathway,
active MoE experts only). ``D`` is the number of tokens computed in that pathway,
so cached text tokens are not charged again. The value is per device with the
same context-parallel division the detailed estimate applies to the transformer.

Under sequence-sharded context parallelism each rank projects only the rows it owns,
so the modality projections are divided by the CP size too; timestep embeddings are not.
LiDAR and radar generation tokens are not covered: the denoiser hook marks such packs
unsupported instead of reporting partial totals.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import torch

from cosmos_framework.runtime.profiling.flops.omni_mot import (
    OmniMoTModelDescriptor,
    compute_omni_mot_flops_per_batch,
)
from cosmos_framework.runtime.profiling.flops.wan_vae import (
    compute_wan_vae_decoder_chunk_flops,
    compute_wan_vae_encoder_flops,
)
from cosmos_framework.runtime.transforms.applied_quantization import applied_quantization_labels

# Bump when the counting rules below change.
ESTIMATOR_VERSION = "omni_mot_fwd_v2"

APPROX_CONVENTION = (
    "2*N*D; N = non-embedding transformer parameters active per token of the pathway "
    "(text=reasoner, vision/action/sound=generator; active MoE experts, router and shared expert included); "
    "D = tokens computed in that pathway (cached text not recomputed); per device (CP divides D)"
)


def active_params_per_token(cfg: OmniMoTModelDescriptor) -> tuple[int, int]:
    """Return ``(reasoner, generator)`` non-embedding parameters active per token.

    Attention Q/K/V/O projections and the MLP (dense SwiGLU or the active MoE
    experts plus router, plus the generation shared expert) summed over layers.
    Modality embedding projections, timestep MLPs, norms and the text head are
    excluded, as in the usual ``2ND`` convention.
    """
    d = cfg.hidden_size
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    gen_kv_dim = cfg.gen_kv_heads * cfg.head_dim
    reasoner_attn = d * q_dim + 2 * d * kv_dim + q_dim * d
    generator_attn = d * q_dim + 2 * d * gen_kv_dim + q_dim * d
    reasoner_top_k = cfg.num_experts_per_tok
    generator_top_k = cfg.gen_moe_top_k or cfg.num_experts_per_tok

    reasoner_total = 0
    generator_total = 0
    for layer_idx in range(cfg.num_hidden_layers):
        is_moe_layer = (
            cfg.use_moe
            and cfg.num_experts > 0
            and layer_idx not in cfg.mlp_only_layers
            and (layer_idx + 1) % cfg.decoder_sparse_step == 0
        )
        if is_moe_layer:
            router = d * cfg.num_experts
            expert = 3 * d * cfg.moe_intermediate_size
            reasoner_mlp = router + reasoner_top_k * expert
            generator_mlpb = router + generator_top_k * expert
            if cfg.gen_moe_shared_expert:
                generator_mlpb += 3 * d * cfg.moe_intermediate_size * cfg.gen_moe_shared_expert_intermediate_scale
        else:
            reasoner_mlp = generator_mlpb = 3 * d * cfg.intermediate_size
        reasoner_total += reasoner_attn + reasoner_mlp
        generator_total += generator_attn + generator_mlpb
    return reasoner_total, generator_total


class _Span:
    """Elapsed time over one or more segments; CUDA events, no host sync until read.

    A segment runs from its first ``start`` to the latest ``end`` in it. :meth:`new_segment` closes the
    current one, so work between segments (saving between generation passes) is not counted, while gaps
    inside a segment are.
    """

    def __init__(self, use_cuda: bool) -> None:
        self._cuda = use_cuda
        # [start, end, start_device, end_device]; end is None until the first ``end``
        self._segments: list[list[Any]] = []
        self._open = False
        self.cross_device = False

    def _event(self, device: torch.device | None) -> tuple[Any, int | None] | None:
        """Record an event on the current stream of ``device`` (this process's current device when ``None``).

        Returns ``None`` while a CUDA graph is being captured: an event with timing cannot be recorded there, and the
        captured work is replayed later without passing through the recorder.
        """
        if self._cuda:
            if torch.cuda.is_current_stream_capturing():
                return None
            event = torch.cuda.Event(enable_timing=True)
            target = torch.device("cuda", torch.cuda.current_device()) if device is None else device
            event.record(torch.cuda.current_stream(target))
            return event, target.index
        return time.perf_counter(), None

    def start(self, device: torch.device | None = None) -> None:
        if self._open:
            return
        marker = self._event(device)
        if marker is None:
            return
        self._segments.append([marker[0], None, marker[1], None])
        self._open = True

    def end(self, device: torch.device | None = None) -> None:
        if self._segments and self._open:
            marker = self._event(device)
            if marker is not None:
                self._segments[-1][1], self._segments[-1][3] = marker

    def new_segment(self) -> None:
        self._open = False

    def seconds(self) -> float | None:
        measured = [
            (start, end, start_device, end_device)
            for start, end, start_device, end_device in self._segments
            if end is not None
        ]
        if not measured:
            return None
        total = 0.0
        for start, end, start_device, end_device in measured:
            if start_device != end_device:
                # Events of two devices have no common clock: ``elapsed_time`` would raise, and a wall-clock guess
                # would hide the gap. The span is unavailable.
                self.cross_device = True
                return None
            if self._cuda:
                end.synchronize()
                total += float(start.elapsed_time(end)) / 1000.0
            else:
                total += float(end - start)
        return total

    @property
    def segment_count(self) -> int:
        return sum(1 for segment in self._segments if segment[1] is not None)


# Components that carry their own FLOP total. Anything else that cannot be counted (for example the
# sound tokenizer) affects only the generation total.
COMPONENTS = ("vae_encoder", "denoiser", "vae_decoder")

# Pathway split of the denoiser FLOPs (see ``compute_omni_mot_flops_per_batch``, ``breakdown``). The values sum to
# ``denoiser_flops``. ``reasoner`` is the understanding (text) pathway.
DENOISER_BREAKDOWN_KEYS = ("reasoner", "generator_gemm", "generator_attention", "generator_norms")


@dataclass
class GenerationFlopStats:
    """Request/batch-scoped denoiser FLOP totals for one rank (per-device FLOPs)."""

    descriptor: OmniMoTModelDescriptor
    context_parallel_size: int = 1
    forward_calls: int = 0
    cached_reasoner_forward_calls: int = 0
    text_prefill_calls: int = 0
    reasoner_tokens_computed: int = 0
    generator_tokens_computed: int = 0
    denoiser_flops: Decimal = field(default_factory=lambda: Decimal(0))
    denoiser_flops_approx: Decimal = field(default_factory=lambda: Decimal(0))
    denoiser_flops_breakdown: dict[str, Decimal] = field(
        default_factory=lambda: {key: Decimal(0) for key in DENOISER_BREAKDOWN_KEYS}
    )
    vae_encoder_flops: Decimal = field(default_factory=lambda: Decimal(0))
    vae_decoder_flops: Decimal = field(default_factory=lambda: Decimal(0))
    vae_encoder_chunks: int = 0
    vae_decoder_chunks: int = 0
    unsupported_reasons: dict[str, str] = field(default_factory=dict)
    use_cuda_events: bool = True

    def __post_init__(self) -> None:
        self._reasoner_params, self._generator_params = active_params_per_token(self.descriptor)
        cuda = self.use_cuda_events and torch.cuda.is_available()
        self._denoise_span = _Span(cuda)
        self._generation_span = _Span(cuda)
        self._vae_encoder_span = _Span(cuda)
        self._vae_decoder_span = _Span(cuda)
        self._reason_component: dict[str, str] = {}
        # CUDA indices of VAE codec GPUs other than the denoiser's, as observed where VAE chunks actually ran.
        self._spare_vae_gpus: set[int] = set()
        # The inference device, read where the recorder is created (not inside a spare-GPU stream context).
        self._denoiser_device_index: int | None = (
            torch.cuda.current_device() if cuda and torch.cuda.is_initialized() else None
        )

    def mark_forward_start(self) -> None:
        """Open the denoising span (and the generation span) at the first denoiser invocation."""
        self._denoise_span.start()
        self._generation_span.start()

    def mark_forward_end(self) -> None:
        """Move the end of both spans to the end of the latest denoiser invocation."""
        self._denoise_span.end()
        self._generation_span.end()

    def start_generation_pass(self) -> None:
        """Begin a new generation pass: close the current span segments.

        Whatever runs between two passes (saving, warm-up bookkeeping) falls outside both spans, while gaps
        inside a pass are kept. Without pass markers, everything is one segment.
        """
        self._denoise_span.new_segment()
        self._generation_span.new_segment()
        self._vae_encoder_span.new_segment()
        self._vae_decoder_span.new_segment()

    def _vae_span(self, component: str | None) -> _Span | None:
        return {"vae_encoder": self._vae_encoder_span, "vae_decoder": self._vae_decoder_span}.get(component or "")

    def mark_vae_start(self, component: str | None = None, device: torch.device | None = None) -> None:
        """Open the generation span, and the ``component`` (``vae_encoder``/``vae_decoder``) span, at a VAE chunk.

        ``device`` is the device the chunk runs on; its stream carries the event. A chunk on another device than the
        denoiser (a spare VAE GPU) makes that component unsupported: its FLOPs belong to a GPU outside the replica
        group's device count and the spans cross two devices.
        """
        self.note_vae_device(component, device)
        self._generation_span.start(device)
        span = self._vae_span(component)
        if span is not None:
            span.start(device)

    def mark_vae_end(self, component: str | None = None, device: torch.device | None = None) -> None:
        """Move the end of the generation span, and of the ``component`` span, to the end of the latest chunk."""
        self._generation_span.end(device)
        span = self._vae_span(component)
        if span is not None:
            span.end(device)

    def note_vae_device(self, component: str | None, device: torch.device | None) -> None:
        if component is None or device is None or device.index is None:
            return
        if self._denoiser_device_index is not None and device.index != self._denoiser_device_index:
            self._spare_vae_gpus.add(int(device.index))
            self.mark_unsupported(
                f"{component}_separate_gpu",
                f"the {component} runs on a spare GPU (cuda:{device.index}) that the replica group's GPU count and "
                "timing spans do not cover",
                component,
            )

    def vae_encoder_span_seconds(self) -> float | None:
        """Seconds from the first VAE encoder chunk start to the last chunk end, or ``None`` if none ran."""
        return self._vae_encoder_span.seconds()

    def vae_decoder_span_seconds(self) -> float | None:
        """Seconds from the first VAE decoder chunk start to the last chunk end, or ``None`` if none ran."""
        return self._vae_decoder_span.seconds()

    def denoise_span_seconds(self) -> float | None:
        """Seconds from the first denoiser start to the last denoiser end, or ``None`` if none ran.

        Includes sampler work between invocations; excludes encoding, decoding and saving.
        One device synchronization happens here, when the span is read.
        """
        return self._denoise_span.seconds()

    def generation_span_seconds(self) -> float | None:
        """Seconds of whole-generation time (encoding through decoding), summed over generation passes, or ``None``.

        Each pass runs from its first VAE encoder or denoiser start to its last VAE decoder or denoiser end. Sampler and host
        work between components inside a pass is kept; saving between passes is excluded. One device
        synchronization happens here, when the span is read.
        """
        return self._generation_span.seconds()

    def record_forward(
        self,
        *,
        reasoner_tokens: int,
        vision_tokens: int,
        action_tokens: int = 0,
        sound_tokens: int = 0,
        vision_pred_tokens: int | None = None,
        action_pred_tokens: int | None = None,
        sound_pred_tokens: int | None = None,
        timestep_embedding_rows: int | None = None,
        split_lens: list[int] | None = None,
        attn_modes: list[str] | None = None,
        reasoner_kv_cached: bool = False,
    ) -> None:
        """Add one executed denoiser invocation with the shapes it was run with.

        Args:
            reasoner_tokens: Text (understanding) tokens in the packed sequence. When
                ``reasoner_kv_cached`` the full text length is still given: generation
                tokens attend to those cached keys.
            vision_tokens: Vision generation tokens in the packed sequence.
            action_tokens: Action generation tokens.
            sound_tokens: Sound generation tokens.
            vision_pred_tokens: Noisy vision rows that go through the output projection
                (conditioning rows excluded). ``None`` means all vision tokens.
            action_pred_tokens: Same, for action.
            sound_pred_tokens: Same, for sound.
            timestep_embedding_rows: Rows the timestep embedder ran over, summed over the modalities, when the noisy
                rows carry different timesteps. ``None`` means one shared timestep per modality (one row each).
            split_lens: Packed per-split lengths (``[reasoner_0, generator_0, ...]``).
            attn_modes: Attention mode of each split.
            reasoner_kv_cached: Text K/V of this invocation comes from the request cache.
        """
        breakdown: dict[str, Decimal] = {}
        flops = compute_omni_mot_flops_per_batch(
            cfg=self.descriptor,
            B=1,
            text_tokens=reasoner_tokens,
            vision_tokens=vision_tokens,
            action_tokens=action_tokens,
            sound_tokens=sound_tokens,
            vision_gen=vision_tokens > 0,
            action_gen=action_tokens > 0,
            sound_gen=sound_tokens > 0,
            backwardpass_ratio=0.0,
            split_lens=split_lens,
            attn_modes=attn_modes,
            include_padding=False,
            use_activation_checkpointing=False,
            context_parallel_size=self.context_parallel_size,
            reasoner_kv_cached=reasoner_kv_cached,
            local_projection_ownership=True,
            vision_pred_tokens=vision_pred_tokens,
            action_pred_tokens=action_pred_tokens,
            sound_pred_tokens=sound_pred_tokens,
            timestep_embedding_rows=timestep_embedding_rows,
            breakdown=breakdown,
        )
        generator_tokens = vision_tokens + action_tokens + sound_tokens
        reasoner_computed = 0 if reasoner_kv_cached else reasoner_tokens
        approx = Decimal(
            2 * (self._reasoner_params * reasoner_computed + self._generator_params * generator_tokens)
        ) / Decimal(self.context_parallel_size)

        self.forward_calls += 1
        self.cached_reasoner_forward_calls += int(reasoner_kv_cached)
        self.reasoner_tokens_computed += reasoner_computed
        self.generator_tokens_computed += generator_tokens
        self.denoiser_flops += flops
        self.denoiser_flops_approx += approx
        for key in DENOISER_BREAKDOWN_KEYS:
            self.denoiser_flops_breakdown[key] += breakdown[key]

    def record_text_prefill(
        self,
        *,
        reasoner_tokens: int,
        split_lens: list[int] | None = None,
        attn_modes: list[str] | None = None,
    ) -> None:
        """Add one executed text K/V prefill: the reasoner pathway over the text tokens, no generation tokens.

        Under component offload (``prefill_text_kv``) the first generation forward fills the text K/V caches of every
        CFG branch before the denoiser runs, so the later forwards see cached text and skip it. Without this record
        that reasoner work would be in no total. It is not a denoiser invocation: ``forward_calls`` is unchanged.

        Args:
            reasoner_tokens: Text tokens of the prefilled pack (padding excluded).
            split_lens: Packed per-split lengths of the pack the prefill ran over.
            attn_modes: Attention mode of each split. Only the causal text split of each ``(causal, full)`` pair is
                kept: the prefill attends over text only.
        """
        if reasoner_tokens <= 0:
            return
        text_splits: list[int] | None = None
        text_modes: list[str] | None = None
        if split_lens is not None and attn_modes is not None:
            text_splits = []
            text_modes = []
            index = 0
            while index < len(split_lens):
                if index + 1 < len(split_lens) and attn_modes[index] == "causal" and attn_modes[index + 1] == "full":
                    # A zero-length generation split keeps the pair shape the estimator expects and adds no
                    # generation attention.
                    text_splits.extend([split_lens[index], 0])
                    text_modes.extend(["causal", "full"])
                    index += 2
                else:
                    index += 1
        breakdown: dict[str, Decimal] = {}
        flops = compute_omni_mot_flops_per_batch(
            cfg=self.descriptor,
            B=1,
            text_tokens=reasoner_tokens,
            vision_tokens=0,
            vision_gen=False,
            backwardpass_ratio=0.0,
            split_lens=text_splits,
            attn_modes=text_modes,
            include_padding=False,
            use_activation_checkpointing=False,
            context_parallel_size=self.context_parallel_size,
            local_projection_ownership=True,
            breakdown=breakdown,
        )
        self.text_prefill_calls += 1
        self.reasoner_tokens_computed += reasoner_tokens
        self.denoiser_flops += flops
        self.denoiser_flops_approx += Decimal(2 * self._reasoner_params * reasoner_tokens) / Decimal(
            self.context_parallel_size
        )
        for key in DENOISER_BREAKDOWN_KEYS:
            self.denoiser_flops_breakdown[key] += breakdown[key]

    def record_wan_vae_encode_chunk(
        self,
        *,
        batch: int,
        frames: int,
        height: int,
        width: int,
        prime: bool,
        dim: int,
        z_dim: int,
        dim_mult: list[int],
        num_res_blocks: int,
        temperal_downsample: list[bool],
    ) -> None:
        """Add one executed Wan VAE encoder chunk (pixel-space ``frames`` x ``height`` x ``width``, padding included)."""
        self.vae_encoder_flops += compute_wan_vae_encoder_flops(
            batch,
            frames,
            height,
            width,
            dim=dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_downsample=temperal_downsample,
            prime_chunk=prime,
        )
        self.vae_encoder_chunks += 1

    def record_wan_vae_decode_chunk(
        self,
        *,
        batch: int,
        height_latent: int,
        width_latent: int,
        first_chunk: bool,
        dim: int,
        z_dim: int,
        dim_mult: list[int],
        num_res_blocks: int,
        temperal_upsample: list[bool],
    ) -> None:
        """Add one executed Wan VAE decoder chunk (one latent frame)."""
        self.vae_decoder_flops += compute_wan_vae_decoder_chunk_flops(
            batch,
            height_latent,
            width_latent,
            first_chunk=first_chunk,
            dim=dim,
            z_dim=z_dim,
            dim_mult=dim_mult,
            num_res_blocks=num_res_blocks,
            temperal_upsample=temperal_upsample,
        )
        self.vae_decoder_chunks += 1

    def chunk_count(self, component: str) -> int:
        """Number of recorded VAE chunks of ``"vae_encoder"`` or ``"vae_decoder"``."""
        return self.vae_encoder_chunks if component == "vae_encoder" else self.vae_decoder_chunks

    def mark_unsupported(self, key: str, reason: str, component: str = "denoiser") -> None:
        """Declare that executed work is not (or not correctly) counted; the affected totals become unavailable.

        Args:
            key: Short name of the cause (``diffusion_cache``, ``vae_decoder``, ...).
            reason: One sentence for the record.
            component: ``vae_encoder``, ``denoiser`` or ``vae_decoder`` when that component's own FLOPs are
                affected; any other value (``other``) affects only the generation total.
        """
        self.unsupported_reasons.setdefault(key, reason)
        self._reason_component.setdefault(key, component)

    def component_supported(self, component: str) -> bool:
        return all(c != component for c in self._reason_component.values())

    @property
    def supported(self) -> bool:
        return not self.unsupported_reasons

    @property
    def approx_relative_difference(self) -> float | None:
        """``(approx - detailed) / detailed``; negative means the approximation underestimates."""
        if not self.component_supported("denoiser") or self.denoiser_flops <= 0:
            return None
        return float((self.denoiser_flops_approx - self.denoiser_flops) / self.denoiser_flops)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe raw inputs and derived values; FLOPs are per-device floats.

        A component whose work is partly unsupported reports ``None`` (unavailable, not zero) and
        ``unsupported_reasons`` says why. ``total_flops`` is ``None`` unless every component and every
        other executed piece of work is counted. A component that did not run reports 0.0.
        """
        den_ok, enc_ok, dec_ok = (self.component_supported(c) for c in ("denoiser", "vae_encoder", "vae_decoder"))
        total_ok = self.supported
        enc = float(self.vae_encoder_flops) if enc_ok else None
        den = float(self.denoiser_flops) if den_ok else None
        dec = float(self.vae_decoder_flops) if dec_ok else None
        total = float(self.vae_encoder_flops + self.denoiser_flops + self.vae_decoder_flops) if total_ok else None
        return {
            "estimator_version": ESTIMATOR_VERSION,
            "approx_convention": APPROX_CONVENTION,
            "context_parallel_size": self.context_parallel_size,
            "denoiser_forward_calls": self.forward_calls,
            "denoiser_cached_reasoner_forward_calls": self.cached_reasoner_forward_calls,
            "denoiser_reasoner_tokens_computed": self.reasoner_tokens_computed,
            "denoiser_generator_tokens_computed": self.generator_tokens_computed,
            "vae_encoder_chunks": self.vae_encoder_chunks,
            "vae_decoder_chunks": self.vae_decoder_chunks,
            "vae_encoder_flops": enc,
            "denoiser_flops": den,
            "vae_decoder_flops": dec,
            "total_flops": total,
            "denoiser_flops_approx": float(self.denoiser_flops_approx) if den_ok else None,
            "denoiser_flops_breakdown": (
                {key: float(value) for key, value in self.denoiser_flops_breakdown.items()} if den_ok else None
            ),
            "vae_encoder_span_s": self.vae_encoder_span_seconds(),
            "vae_decoder_span_s": self.vae_decoder_span_seconds(),
            "spare_vae_gpus": sorted(self._spare_vae_gpus),
            "unsupported_reasons": dict(self.unsupported_reasons),
            "unsupported_components": dict(self._reason_component),
            "denoiser_flops_approx_relative_difference": self.approx_relative_difference,
            "denoiser_span_s": self.denoise_span_seconds(),
            "generation_span_s": self.generation_span_seconds(),
            "generation_passes": self._generation_span.segment_count,
        }


_ACTIVE_STATS: ContextVar[GenerationFlopStats | None] = ContextVar("omni_mot_generation_flop_stats", default=None)


@contextmanager
def generation_flop_scope(stats: GenerationFlopStats) -> Iterator[GenerationFlopStats]:
    """Install ``stats`` as the request-scoped recorder for denoiser, encoder and decoder work."""
    token = _ACTIVE_STATS.set(stats)
    try:
        yield stats
    finally:
        _ACTIVE_STATS.reset(token)


def active_generation_flop_stats() -> GenerationFlopStats | None:
    """Return the recorder installed by :func:`generation_flop_scope`, if any."""
    return _ACTIVE_STATS.get()


@contextmanager
def vae_component_guard(component: str) -> Iterator[None]:
    """Mark ``vae_encoder``/``vae_decoder`` unsupported if the wrapped call ran without recording any VAE chunk.

    Wraps the pipeline-level ``encode``/``decode``. A replaced decoder or a tokenizer other than
    Wan 2.2 does not pass through the instrumented chunk functions, so its work would otherwise be
    silently missing from the totals. No-op without a recorder.
    """
    stats = _ACTIVE_STATS.get()
    if stats is None:
        yield
        return
    before = stats.chunk_count(component)
    yield
    if stats.chunk_count(component) == before:
        stats.mark_unsupported(
            component,
            f"the {component} that ran is not instrumented (a replaced VAE decoder or a tokenizer other than Wan 2.2)",
            component,
        )


def note_vae_codec_device(component: str, device: torch.device) -> None:
    """Record the device a pipeline-level VAE call is executing on. No-op without a recorder.

    The spare-GPU placement (``vae_placement.py``) calls this where it sends the work to the spare device, for any
    tokenizer: the spare GPU is counted from work that actually ran there, and a device other than the denoiser's makes
    that component unsupported. Wan 2.2 chunks report the same device themselves; the set of devices counts it once.
    """
    stats = _ACTIVE_STATS.get()
    if stats is not None:
        stats.note_vae_device(component, device)


def applied_quantization(model: Any) -> tuple[str, ...]:
    """Name the quantizations the loaded pipeline ``model`` really runs with (empty: unquantized weights).

    Read from the markers the quantizing transforms set after they succeeded (runtime PTQ, published ModelOpt FP8, the
    interactive NVFP4 conversion, NVFP4 MoE experts), not from ``config``, which none of those paths update.
    """
    return applied_quantization_labels(model)


def is_inference_text_kv_memory(memory: Any) -> bool:
    """Whether ``memory`` is the request-local text K/V state of ``text_kv_reuse`` (the only memory this estimator models).

    Any other memory (an autoregressive KV history) carries attention the estimator does not see. The memory module
    imports this one for the prefill record, so it is imported here at call time.
    """
    from cosmos_framework.model.mot.inference_text_kv_memory import InferenceTextKVMemoryState

    return isinstance(memory, InferenceTextKVMemoryState)


def start_generation_pass() -> None:
    """Mark the start of one generation pass (one run of encoding, denoising and decoding). No-op without a recorder."""
    stats = _ACTIVE_STATS.get()
    if stats is not None:
        stats.start_generation_pass()


def record_uncounted_work(key: str, reason: str) -> None:
    """Declare executed work that has no FLOP estimator (sound/LiDAR/radar tokenizers, the prompt upsampler).

    The generation total becomes unavailable; the per-component totals are unaffected. No-op without a recorder.
    """
    stats = _ACTIVE_STATS.get()
    if stats is not None:
        stats.mark_unsupported(key, reason, "other")


def generation_flop_stats_for_model(model: Any) -> GenerationFlopStats:
    """Create a recorder for a loaded ``OmniMoTModel`` (the pipeline held by ``OmniInference.model``).

    The architecture descriptor is read the way the training MFU callback reads it.
    Two inference-specific choices are made here:

    * ``predict_text_tokens`` is switched off: diffusion inference computes no text
      logits (the language head only runs on the cross-entropy positions, which an
      inference pack does not have), so counting it would overstate the work.
    * ``context_parallel_size`` follows the callback: it is the CP degree only when the
      attention I/O layout is sequence-sharded and CP is enabled, otherwise 1.
    """
    # Imported here: the cost model imports this package, so a module-level import would be circular. The module comes
    # from this module's own namespace (``cosmos_framework`` or ``cosmos_framework``): importing the
    # other one would load a second copy of the package.
    root = __name__.rpartition(".runtime.profiling.flops.")[0]
    descriptor_from_model = importlib.import_module(f"{root}.data.generator.cost_model.estimator").descriptor_from_model

    descriptor, _flags = descriptor_from_model(model)
    descriptor = descriptor._replace(predict_text_tokens=False)
    parallel_dims = getattr(model, "parallel_dims", None)
    attention_io_layout = getattr(getattr(model, "config", None), "attention_io_layout", "sequence_sharded")
    cp_size = 1
    cp_enabled = parallel_dims is not None and bool(getattr(parallel_dims, "cp_enabled", False))
    if attention_io_layout == "sequence_sharded" and cp_enabled:
        cp_size = max(1, int(parallel_dims.cp_size))
    stats = GenerationFlopStats(descriptor, context_parallel_size=cp_size)
    if cp_enabled and int(parallel_dims.cp_size) > 1 and cp_size == 1:
        # Replicated I/O: every context-parallel rank holds the full sequence, so the per-device FLOPs are not the
        # divided shares that the replica group scaling assumes.
        stats.mark_unsupported(
            "cp_replicated_io",
            f"context parallelism with the {attention_io_layout} attention layout is not modeled",
        )
    return stats
