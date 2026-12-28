# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Request-driven multiview inference using one loaded Interactive executor."""

import threading
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from typing import Any, cast

import torch

from cosmos_framework.configs.base.defaults.interactive_replay_attention import (
    canonical_teacher_forcing_kv_implementation,
)
from cosmos_framework.contracts.inference import ARGenerationInputs
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.generator.conditioning.replica_partition import (
    ReplicaPartitioner,
    WorkUnit,
)
from cosmos_framework.data.generator.conditioning.sensor_encoder import normalize_uint8_item
from cosmos_framework.inference.codecs.wan import CodecCacheState, WanVideoCodec
from cosmos_framework.inference.pipelines.interactive.ar_multiview_rolling import (
    iter_rolling_transfer_ar,
)
from cosmos_framework.inference.pipelines.interactive.ar_multiview_rolling_packs import (
    rolling_buffer_slot,
)
from cosmos_framework.inference.postprocessing.ar_multiview_outputs import (
    decode_rgb_chunk,
)
from cosmos_framework.inference.preprocessing.causal_view_captions import per_view_captions
from cosmos_framework.inference.preprocessing.multiview import multiview_sample_inputs
from cosmos_framework.inference.preprocessing.multiview_captions import (
    SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER,
)
from cosmos_framework.inference.preprocessing.multiview_entries import control_entry, multiview_entry
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.parallelism.context import context_parallel_broadcast_tensor_list
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface
from cosmos_framework.trainer.pipelines.interactive.ar_rolling_prompts import rolling_prompt_schedule
from cosmos_framework.trainer.pipelines.interactive.config import OmniMoTCausalModelConfig
from cosmos_framework.trainer.pipelines.interactive.executor import InteractiveMoTExecutor
from cosmos_framework.trainer.pipelines.interactive.pipeline import InteractiveMoTPipeline

# Prompt-schedule span of an unbounded session. The fixed caption has one
# segment per camera, so the span only bounds which times may query it.
_UNBOUNDED_PROMPT_FRAMES: int = 2**62


def _codec_idle(codec: WanVideoCodec) -> bool:
    """Whether no cached encoder or decoder scope is live on ``codec``."""
    return not (codec.encoder_cache_enabled or codec.decoder_cache_enabled or codec.decoder_scope_active)


@dataclass(frozen=True)
class SimulationChunk:
    """Outputs in input camera order; RGB is float [0, 1], on CPU unless the session keeps it on the device."""

    rgb: torch.Tensor  # [V,3,F,H,W]; the first step also includes the opening frame.
    latent: torch.Tensor  # [1,C,V*T,h,w]; latents this step generated, excluding the opening frame.


class SimulationSession:
    """Advance a loaded multiview model with fresh conditioning per request.

    Supports RGB-only distilled multiview rolling inference in one process or
    in one context-parallel group that spans every process (see below). Each
    scene has exactly one transfer hint and a fixed caption per camera. Pass
    an opening image for each camera or let start() generate the images from
    the captions and first controls. Editing, CFG parallelism and sharded
    weights are unsupported. The resolved
    sample supplies camera IDs, sampling settings and the frame limit;
    unbounded=True removes the limit, so step() never completes the rollout.
    caption_frames optionally sets the caption-formatting span independently;
    omitting it uses sample.num_frames. The fixed caption remains active for
    the full rollout. The caller supplies control images in the checkpoint's
    conditioning format on CPU or the model CUDA device before each
    step. KV and causal encoder/decoder state survive calls to step(). Backing
    latent buffers hold the opening latent and one chunk per camera, whatever
    the frame limit; chunk sizes follow the model configuration.
    CUDA inputs must be ready on the current CUDA stream when start() or step()
    is called; callers must synchronize producers that use another stream.

    By default each step() generates one whole chunk from that chunk's
    controls. With emit_latents smaller than the chunk size (a divisor of it,
    WanVideoCodec only), each step() instead takes the current chunk's controls
    again, redrawn, and returns the next emit_latents latents of that chunk:
    the session re-encodes controls from the first latent whose pixels changed,
    and the latents kept by earlier steps stay fixed. Controls of latents an
    earlier step returned follow redraws too, so the KV commit stores the
    chunk's latest controls. The chunk's KV commit is
    then deferred: it runs at the start of the next step() or in settle().

    With a WanVideoCodec tokenizer, several sessions may share one executor:
    start(), step(), settle() and close() each install their session's codec
    history and cache flags on the shared codec, save them back when they
    return, and leave the codec idle. Calls on every session of one executor
    must come from one thread; a sharing session refuses calls from a thread
    other than the one that started it. No other inference may use this model or its
    tokenizer while any session is open, including encode/decode calls
    between steps. Sessions share the codec only on an inference-route
    executor whose modules are all in eval mode when they start; otherwise,
    and with a Wan2pt2VAEInterface tokenizer, at most one session may be
    open. start() replaces the previous scene. close() releases scene state but leaves
    model weights loaded and is safe to call repeatedly; it drops a deferred KV
    commit without running it.

    With context parallelism (the executor's ``parallel_dims.cp_size`` equal to
    the world size), every rank holds its own session and must make the same
    calls, in the same order, with equal arguments: the transformer's
    collectives run inside start(), step() and settle(). By default each rank
    encodes and decodes every camera and the CP group's first rank broadcasts
    its control latents, so every shard reads the same conditioning and the
    session returns the same frames as on one process. With split_codec=True
    and the pipeline's replica partitioner, the cameras' control encodes and
    decodes are split over the ranks as the batch multiview route splits its
    decode: rank r encodes and decodes cameras r, r + n, ... of the n ranks,
    keeping their causal codec histories, and every rank receives every
    camera's result. That is faster, but the smaller codec batches round
    differently, so frames match one process only to within that rounding,
    which the autoregressive rollout then compounds. Every rank returns the
    same frames either way.

    step() returns RGB on the CPU; with host_rgb=False it stays on the model
    device, for callers that post-process frames there. The values are equal.
    """

    def __init__(
        self,
        executor: InteractiveMoTExecutor,
        sample: OmniSampleArgs,
        *,
        caption_frames: int | None = None,
        unbounded: bool = False,
        emit_latents: int | None = None,
        split_codec: bool = False,
        host_rgb: bool = True,
    ) -> None:
        pipeline = cast(InteractiveMoTPipeline, executor.pipeline)
        config = cast(OmniMoTCausalModelConfig, pipeline.config)
        if (
            sample.multiview is None
            or sample.multiview.is_view_completion
            or sample.joint_generation
            or not sample.autoregressive
            or sample.num_conditional_frames != 1
            or len(sample.transfer_hints) != 1
            or sample.multiview.has_editing_instructions
        ):
            raise ValueError(
                "Sessions require RGB-only multiview AR transfer inference with exactly one transfer hint, "
                "num_conditional_frames=1 (an opening frame per camera, supplied or generated) and no editing "
                "instructions."
            )
        if (
            canonical_teacher_forcing_kv_implementation(config.teacher_forcing_kv_implementation) != "multiview_flex_kv"
            or config.rolling_kv_cache_chunks is None
            or config.rolling_prompt_policy != "segmented"
            or config.fixed_step_sampler_config is None
            or config.compile.enabled
            or sample.guidance != 1.0
            or sample.control_guidance != 1.0
            or sample.ar_use_text_cache
        ):
            raise ValueError(
                "Sessions require eager distilled rolling multiview_flex_kv replay inference with "
                "guidance=1 and no text cache."
            )
        # The rolling loop also refuses this, but only after start() has replaced the scene.
        if unbounded and config.compile.ar_post_saturation_mode != "default":
            raise ValueError("unbounded=True requires compile.ar_post_saturation_mode='default'.")
        if sample.seed is None:
            raise ValueError("Supply an explicit session seed.")
        parallel_dims = getattr(pipeline, "parallel_dims", None)
        cp_size = parallel_dims.cp_size if parallel_dims is not None else 1
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        if world_size != cp_size or (
            parallel_dims is not None and (parallel_dims.cfgp_enabled or parallel_dims.dp_shard_enabled)
        ):
            raise ValueError(
                "SimulationSession supports one process, or one context-parallel group spanning every process "
                f"without CFG parallelism or sharded weights; got world_size={world_size}, cp_size={cp_size}."
            )
        tokenizer = pipeline.tokenizer_vision_gen
        if not isinstance(tokenizer, (Wan2pt2VAEInterface, WanVideoCodec)):
            raise ValueError("SimulationSession currently requires a causal Wan2.2 video tokenizer.")
        self._tokenizer: Wan2pt2VAEInterface | WanVideoCodec = tokenizer
        self.executor: InteractiveMoTExecutor = executor
        self.pipeline: InteractiveMoTPipeline = pipeline
        # The CP group whose first rank's encoded latents every rank reads; None in one process.
        self._parallel_dims: ParallelDims | None = parallel_dims if cp_size > 1 else None
        # Splits camera encodes and decodes over the CP group's ranks; None unless split_codec asks for it.
        partitioner: ReplicaPartitioner | None = getattr(pipeline, "replica_partitioner", None)
        self._partitioner: ReplicaPartitioner | None = (
            partitioner
            if split_codec and cp_size > 1 and partitioner is not None and partitioner.group_size > 1
            else None
        )
        # Whether step() returns RGB on the CPU; False leaves it on the model device.
        self._host_rgb: bool = host_rgb
        self.sample: OmniSampleArgs = sample.model_copy(deep=True)
        self.num_views: int = len(sample.multiview.views)
        device = torch.device(pipeline.tensor_kwargs["device"])
        self._per_view_codec = (
            tokenizer
            if self.num_views > 1
            and isinstance(tokenizer, WanVideoCodec)
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device) == (8, 9)
            and tokenizer.supports_encoder_state(1)
            else None
        )
        self._view_states: list[tuple[Any, Any]] = []
        self.temporal_factor: int = int(tokenizer.temporal_compression_factor)
        if sample.num_frames <= 1 or (sample.num_frames - 1) % self.temporal_factor:
            raise ValueError("The frame limit must contain 1 + temporal_factor * N frames, with N > 0.")
        if caption_frames is not None and caption_frames <= 0:
            raise ValueError("caption_frames must be positive.")
        self._caption_frames: int = sample.num_frames if caption_frames is None else caption_frames
        # Latent horizon, or None without a frame limit.
        self.horizon: int | None = None if unbounded else 1 + (sample.num_frames - 1) // self.temporal_factor
        self.chunk_size: int = int(config.teacher_forcing_frames_per_chunk)
        self.emit_latents: int = self.chunk_size if emit_latents is None else emit_latents
        if self.emit_latents < 1 or self.chunk_size % self.emit_latents:
            raise ValueError(f"emit_latents must divide the chunk size {self.chunk_size}.")
        if self.emit_latents < self.chunk_size:
            if not isinstance(tokenizer, WanVideoCodec):
                raise ValueError("Emitting part of a chunk requires the WanVideoCodec tokenizer's encoder snapshots.")
            if not tokenizer.supports_encoder_state(self.num_views):
                raise ValueError("Emitting part of a chunk with one camera requires the eager encode path.")
        self._iterator: Generator[dict[str, Any], None, None] | None = None
        self._pending_commit: Callable[[], None] | None = None
        # Emit steps: the current chunk's start latent, its previous controls on
        # the model device, and the encoder state before each of its latents.
        self._redraw_start: int | None = None
        self._redraw_pixels: torch.Tensor | None = None  # [V,3,F,H,W] uint8
        self._encoder_states: list[Any] = []
        self._scopes: ExitStack | None = None
        # This session's codec history and flags between calls; None while it holds none.
        self._codec_state: CodecCacheState | None = None
        self._in_call: bool = False
        # Whether this session's calls swap codec state; decided by start().
        self._swaps: bool = False
        # The thread that started this session; a swapping session refuses calls from any other.
        self._thread: int | None = None
        self._data: GenerationDataClean | None = None
        self._opening_rgb: torch.Tensor | None = None
        self._next_latent: int = 1

    @property
    def next_control_frames(self) -> int:
        """Control frames per camera the next step takes; zero after completion/close.

        These are the current chunk's frames: new frames for a whole-chunk step,
        and every frame of the chunk, redrawn, for each emit step.
        """
        if self._iterator is None or (self.horizon is not None and self._next_latent >= self.horizon):
            return 0
        start = self._chunk_start
        # Chunks start at 1 + k * chunk_size (joint_ar_chunks); only the last may be short.
        latents = self.chunk_size if self.horizon is None else min(self.chunk_size, self.horizon - start)
        return latents * self.temporal_factor

    @property
    def _chunk_start(self) -> int:
        return 1 + (self._next_latent - 1) // self.chunk_size * self.chunk_size

    @contextmanager
    def _codec(self) -> Iterator[None]:
        """Install this session's codec state for one public call, then save it and leave the codec idle.

        A session without state starts from an empty idle codec. Nested calls,
        such as close() inside step(), run in the outer call's scope. Whether
        a session swaps is fixed when it starts (``_swaps``); one that does not
        keeps its state on the codec, which allows one open session.

        Raises:
            RuntimeError: The call comes from a thread other than the one that
                started this session, the codec holds another caller's cached
                scope, or a different decoder than this session's saved state.
        """
        tokenizer = self._tokenizer
        if not self._swaps:
            yield
            return
        self._check_thread()
        if self._in_call:
            yield
            return
        assert isinstance(tokenizer, WanVideoCodec)
        # Swapping sessions leave the codec idle, so a live flag belongs to a
        # session that does not swap, or to other inference.
        if not _codec_idle(tokenizer):
            raise RuntimeError("Another session is already using this model's tokenizer caches.")
        if self._codec_state is None:
            tokenizer.clear_cache_state()
        else:
            tokenizer.restore_cache_state(self._codec_state)
        self._in_call = True
        try:
            yield
        finally:
            self._in_call = False
            try:
                # A closed session's scopes have exited, leaving nothing to keep.
                self._codec_state = None if self._scopes is None else tokenizer.cache_state()
            finally:
                tokenizer.clear_cache_state()

    def _check_thread(self) -> None:
        """Refuse a call on a swapping session from a thread other than the one that started it."""
        if threading.get_ident() != self._thread:
            raise RuntimeError("Call a session that shares its executor from the thread that started it.")

    def _encode_redrawn(self, pixels: torch.Tensor, count: int) -> None:  # pixels: [V,3,F,H,W] uint8
        # Re-encode the chunk's controls from the first latent whose pixels changed,
        # restoring the encoder state saved before that latent.
        start = self._chunk_start
        pixels = pixels.to(self._data.x0_tokens_vision[0].device)  # type: ignore[union-attr]  # [V,3,F,H,W]
        tf = self.temporal_factor
        if self._redraw_start != start or self._redraw_pixels is None:
            self._redraw_start, first = start, 0
            self._encoder_states = [self._control_state()]
        else:
            previous = self._redraw_pixels
            changed = [
                g
                for g in range(count)
                if not torch.equal(pixels[:, :, g * tf : (g + 1) * tf], previous[:, :, g * tf : (g + 1) * tf])
            ]
            if not changed:
                return
            first = changed[0]
            if not self._encodes_cameras:
                pass  # this rank encodes no camera, so it holds no encoder history to restore
            elif self._per_view_codec is None:
                self._tokenizer.restore_encoder_state(self._encoder_states[first])  # type: ignore[union-attr]
            else:
                # Release the superseded GPU histories before allocating their replacements.
                self._per_view_codec.model.clear_encoder_cache()
                self._view_states.clear()
                self._view_states = self._copy_view_states(self._encoder_states[first], self._per_view_codec.device)
            del self._encoder_states[first + 1 :]
        self._redraw_pixels = None
        for g in range(first, count):
            self._encode_controls(pixels[:, :, g * tf : (g + 1) * tf], start + g, 1)  # [V,3,tf,H,W]
            if g + 1 < count:
                self._encoder_states.append(self._control_state())
        # Keep a copy: callers may redraw a reused buffer in place.
        self._redraw_pixels = pixels.clone()

    def _check_pixels(self, pixels: torch.Tensor, count: int) -> None:
        width, height = self.sample.vision_size
        expected = (self.num_views, 3, count, height, width)
        model_device = torch.device(self.pipeline.tensor_kwargs["device"])
        if model_device.type == "cuda" and model_device.index is None:
            model_device = torch.device("cuda", torch.cuda.current_device())
        valid_device = pixels.device.type == "cpu" or (pixels.device.type == "cuda" and pixels.device == model_device)
        if tuple(pixels.shape) != expected or pixels.dtype != torch.uint8 or not valid_device:
            raise ValueError(
                f"Expected uint8 pixels {expected} on CPU or model device {model_device}; "
                f"got {pixels.shape}, {pixels.dtype}, {pixels.device}."
            )

    @staticmethod
    def _copy_view_states(states: list[tuple[Any, Any]], device: torch.device) -> list[tuple[Any, Any]]:
        # The stream shape records the execution device even while the cached activations live on CPU.
        return [
            ([t.to(device=device, copy=True) if t is not None else None for t in cache], stream_shape)
            for cache, stream_shape in states
        ]

    @property
    def _encodes_cameras(self) -> bool:
        """Whether this rank encodes any camera's controls: only ranks beyond the camera count of a partition do not."""
        return self._partitioner is None or self._partitioner.group_rank < self.num_views

    def _control_state(self) -> Any:
        if not self._encodes_cameras:
            return None
        if self._per_view_codec is not None:
            return self._copy_view_states(self._view_states, torch.device("cpu"))
        return self._tokenizer.encoder_state()  # type: ignore[union-attr]

    def _encode_control_views(self, pixels: torch.Tensor) -> torch.Tensor:  # pixels: [V,3,F,H,W] uint8
        partitioner = self._partitioner
        if partitioner is None:
            return self._encode_camera_batch(pixels)
        # Rank r encodes cameras r, r + n, ... in one batch, which keeps their causal encoder
        # histories in fixed slots; ranks beyond the camera count only receive.
        stride = partitioner.group_size
        encoded: list[torch.Tensor | None] = [None] * min(stride, self.num_views)

        def collect(owner: int, latent: torch.Tensor) -> None:  # latent: [V_local,C,T,h,w]
            encoded[owner] = latent

        units = [
            WorkUnit(run=lambda owner=owner: self._encode_camera_batch(pixels[owner::stride].contiguous()))
            for owner in range(len(encoded))
        ]
        partitioner.run(units, collect_on=None, on_collected=collect, label="streaming control encode")
        first = encoded[0]
        assert first is not None
        merged = first.new_empty((self.num_views, *first.shape[1:]))  # [V,C,T,h,w]
        for owner, latent in enumerate(encoded):
            assert latent is not None
            merged[owner::stride] = latent
        return merged

    def _encode_camera_batch(self, pixels: torch.Tensor) -> torch.Tensor:  # pixels: [V_local,3,F,H,W] uint8
        kwargs = self.pipeline.tensor_kwargs_fp32
        codec = self._per_view_codec
        if codec is None:
            return self.pipeline.encode(normalize_uint8_item(pixels, kwargs))

        # Keep each view's causal history, but allocate Wan's intermediate activations for only one view.
        prime = not self._view_states
        latents = []
        for view, clip in enumerate(pixels.split(1)):
            if prime:
                codec.model.clear_encoder_cache()
            else:
                codec.restore_encoder_state(self._view_states[view])
            latents.append(self.pipeline.encode(normalize_uint8_item(clip, kwargs)))
            state = codec.encoder_state()
            if prime:
                self._view_states.append(state)
            else:
                self._view_states[view] = state
        return torch.cat(latents, dim=0)

    def _encode_controls(self, pixels: torch.Tensor, start: int, count: int) -> None:
        assert self._data is not None and self._data.x0_tokens_vision is not None
        encoded = self._encode_control_views(pixels)
        if encoded.shape[0] != self.num_views or encoded.shape[2] != count:
            raise RuntimeError(f"Unexpected encoded control shape: {encoded.shape}.")
        if self._partitioner is None:
            # Every CP shard reads the first rank's latents, even when local VAE results differ.
            encoded = encoded.contiguous()
            context_parallel_broadcast_tensor_list([encoded], self._parallel_dims)  # [V,C,count,h,w]
        destination = self._data.x0_tokens_vision[0]
        slot = rolling_buffer_slot(start, self.chunk_size)
        assert slot + count <= 1 + self.chunk_size, (start, count)  # a chunk never wraps the ring
        # Fill the next chunk's slots before advancing iter_rolling_transfer_ar;
        # its docstring defines when callers may update this shared buffer.
        for view in range(self.num_views):
            offset = view * (1 + self.chunk_size) + slot
            destination[:, :, offset : offset + count] = encoded[view : view + 1]

    @torch.no_grad()
    def start(
        self,
        opening_frames: Sequence[torch.Tensor] | None,  # one uint8 [3,1,H,W] image per camera, on one shared device
        initial_controls: torch.Tensor,  # uint8 [V,3,1,H,W], on CPU or the model CUDA device
        *,
        view_prompts: Sequence[str],
    ) -> None:
        """Validate inputs, then replace the scene and prefill from the opening inputs.

        Opening frames must share one device; controls may use CPU or the model
        CUDA device independently. With opening_frames=None the model generates
        the opening frames, so this call runs one denoising step. Tensor and
        count validation errors leave the current scene unchanged.
        """
        self._check_pixels(initial_controls, 1)
        if opening_frames is not None:
            if len(opening_frames) != self.num_views:
                raise ValueError("Supply one opening frame per camera, or none.")
            self._check_pixels(torch.stack(list(opening_frames)), 1)
        if len(view_prompts) != self.num_views:
            raise ValueError("Supply one caption per camera in the input camera order.")
        self.close()
        tokenizer = self._tokenizer
        # Sessions that swap leave the codec idle between calls, so a cached
        # scope here belongs to an open non-swapping session or other inference.
        if tokenizer.encoder_cache_enabled or tokenizer.decoder_scope_active:
            raise RuntimeError("Another session is already using this model's tokenizer caches.")

        # The native batch entry can leave this flag enabled on a reused pipeline.
        self.pipeline.ar_use_text_cache = False

        # Each session's sampling scope restores the train/eval flags it saw at
        # entry, so sessions may close in any order only when that restore is a
        # no-op: on the inference route with every module already in eval.
        self._swaps = (
            isinstance(tokenizer, WanVideoCodec)
            and tokenizer.supports_cache_state(self.num_views)
            and self.executor.inference_mode
            and not any(module.training for module in self.pipeline.modules())
        )
        self._thread = threading.get_ident()
        with self._codec():
            self._start(tokenizer, opening_frames, initial_controls, view_prompts)

    def _start(
        self,
        tokenizer: Wan2pt2VAEInterface | WanVideoCodec,
        opening_frames: Sequence[torch.Tensor] | None,
        initial_controls: torch.Tensor,
        view_prompts: Sequence[str],
    ) -> None:
        try:
            self._scopes = ExitStack()
            self._scopes.enter_context(self.executor.sampling_scope())
            prepared = self._prepare_inputs(opening_frames, initial_controls, view_prompts)
            prefix = prepared.gen_data_clean
            if prefix.x0_tokens_vision is None or len(prefix.x0_tokens_vision) != 2:
                raise RuntimeError("Expected native [control, target] prefix latents.")
            # As the batch multiview route does, every CP shard reads the first rank's opening latents.
            context_parallel_broadcast_tensor_list(prefix.x0_tokens_vision, self._parallel_dims)  # each [1,C,V,h,w]

            # Rolling backing buffers: slot 0 holds the opening latent (encoded, or
            # generated by the first native step when there is no opening frame),
            # slots 1..R one chunk. Each step's controls overwrite their chunk's
            # slots before it runs.
            slots = 1 + self.chunk_size
            expanded: list[torch.Tensor] = []
            for item in prefix.x0_tokens_vision:  # each [1,C,V,h,w]
                if item.shape[2] != self.num_views:
                    raise RuntimeError(f"Expected one latent per camera in prefix: {item.shape}.")
                ring = item.new_zeros(
                    (item.shape[0], item.shape[1], self.num_views * slots, *item.shape[3:])
                )  # [1,C,V*(1+R),h,w]
                for view in range(self.num_views):
                    ring[:, :, view * slots : view * slots + 1] = item[:, :, view : view + 1]  # [1,C,1,h,w]
                expanded.append(ring)
            self._data = replace(
                prefix,
                x0_tokens_vision=expanded,
                raw_state_vision=None,
                is_image_batch=False,
                sample_is_image=[False],
            )
            self._scopes.enter_context(tokenizer.use_cached_encoder())
            self._scopes.enter_context(tokenizer.use_cached_decoder())
            # Prefix preparation encoded controls without a persistent cache.
            # Prime the causal control encoder again so later chunks continue it.
            self._encode_controls(initial_controls, start=0, count=1)
            assert prepared.sequence_plans is not None and prepared.cond_text_tokens is not None
            self._iterator = cast(
                Generator[dict[str, torch.Tensor], None, None],
                iter_rolling_transfer_ar(
                    self.executor,
                    plans=prepared.sequence_plans,
                    data=self._data,
                    conditional_text=prepared.cond_text_tokens,
                    unconditional_text=prepared.uncond_text_tokens,
                    guidance=1.0,
                    seed=cast(int, self.sample.seed),
                    num_steps=self.sample.num_steps,
                    shift=self.sample.shift,
                    sampler_mode="distilled",
                    output_frames=self.horizon,
                    prompt_schedule=prepared.rolling_prompt_schedule,
                    rolling_buffers=True,
                    emit_latents=self.emit_latents,
                ),
            )
            opening = next(self._iterator)
            # Without opening frames, latent 0 is generated, and in emit mode its
            # chunk yields a KV commit; step() settles it before advancing.
            self._pending_commit = opening.get("commit")
            self._opening_rgb = self._decode(opening["vision"])
        except BaseException:
            self.close()
            raise

    def _prepare_inputs(
        self,
        opening_frames: Sequence[torch.Tensor] | None,
        initial_controls: torch.Tensor,
        view_prompts: Sequence[str],
    ) -> ARGenerationInputs:
        # Build only a one-frame prefix through the native input path. No future
        # control video or future target pixels are submitted for VAE encoding.
        # Mark the supplied opening frame as observed in every camera view, or
        # none of them when the opening frame is to be generated.
        condition = [0] if opening_frames is not None else []
        prefix_sample = self.sample.model_copy(update={"num_frames": 1, "condition_frame_indexes_vision": condition})
        pipeline = self.pipeline
        pixels = multiview_sample_inputs(
            prefix_sample,
            condition_frames=opening_frames if opening_frames is not None else [None] * self.num_views,
            control_frames=list(initial_controls.unbind(0)),
            num_view_embeddings=pipeline.config.diffusion_expert_config.num_view_embeddings,
            device=pipeline.tensor_kwargs["device"],
        )
        # Reuse native duration/FPS/camera formatting with one fixed caption per
        # camera. Its formatting span is independent of the rollout horizon.
        captions = per_view_captions(
            self.sample,
            view_prompts,
            h=pixels.height,
            w=pixels.width,
            num_frames=self._caption_frames,
            system_prompt=SYSTEM_PROMPT_AV_MULTIVIEW_TRANSFER
            if self.sample.transfer_hints
            else self.sample.system_prompt,
        )
        caption_chunk = {"frame_start": 0, "frame_end": self._caption_frames, "seed": self.sample.seed}
        prepared = self.executor.prepare_generation_inputs(
            prompt=self.sample.prompt,
            height=pixels.height,
            width=pixels.width,
            num_frames=1,
            fps=float(self.sample.fps),
            system_prompt=captions.system_prompt,
            condition_frame_indexes_vision=pixels.condition_frame_indexes_vision,
            control=control_entry(pixels, prefix_sample),
            multiview=multiview_entry(pixels, frames_per_view=1, captions=captions),
            caption_chunk=caption_chunk,
        )
        assert prepared.cond_text_tokens is not None
        schedule, metadata = rolling_prompt_schedule(
            pipeline,
            prepared.cond_text_tokens,
            num_views=self.num_views,
            fps=float(self.sample.fps),
            num_frames=self.sample.num_frames if self.horizon is not None else _UNBOUNDED_PROMPT_FRAMES,
            prompt=list(captions.captions),
            caption_chunk=caption_chunk,
            per_view_captions=True,
        )
        return replace(prepared, rolling_prompt_schedule=schedule, caption_chunk_metadata=metadata)

    def _decode(self, latent: torch.Tensor) -> torch.Tensor:  # latent: [1,C,V*T,h,w]; returns [V,3,F,H,W]
        return decode_rgb_chunk(
            self.pipeline.decode,
            latent,
            num_views=self.num_views,
            output_range=self._tokenizer.get_output_range(),
            partitioner=self._partitioner,
            to_host=self._host_rgb,
        )

    @torch.no_grad()
    def step(self, controls: torch.Tensor) -> SimulationChunk:
        """Encode this step's controls, then generate and decode the next latents.

        controls holds next_control_frames frames per camera: a whole chunk's
        new controls, or with emit_latents the current chunk's controls redrawn.
        Controls may be on CPU or the model CUDA device on each call.
        Wrong input shapes leave the session usable. A failure after encoding
        begins, or in a deferred KV commit, closes the session; start a new scene
        rather than retrying it.
        A completed rollout raises StopIteration without advancing.
        An unexpectedly exhausted sampler closes the scene and raises RuntimeError.
        """
        if self._iterator is None:
            raise RuntimeError("Start the session before stepping.")
        if self.horizon is not None and self._next_latent >= self.horizon:
            raise StopIteration("The finite rollout is complete.")
        self._check_pixels(controls, self.next_control_frames)
        count = self.next_control_frames // self.temporal_factor
        # Latents this step returns: the rest of the chunk, at most emit_latents.
        emitted = min(self.emit_latents, self._chunk_start + count - self._next_latent)
        with self._codec():
            return self._step(controls, count, emitted)

    def _step(self, controls: torch.Tensor, count: int, emitted: int) -> SimulationChunk:
        self.settle()
        try:
            if self.emit_latents == self.chunk_size:
                self._encode_controls(controls, self._next_latent, count)
            else:
                self._encode_redrawn(controls, count)
            try:
                result = next(self._iterator)
            except StopIteration as error:
                raise RuntimeError("The native sampler ended before the finite rollout was complete.") from error
            latent = result["vision"]
            if latent.shape[2] != self.num_views * emitted:
                raise RuntimeError(f"Unexpected native generation chunk: {latent.shape}.")
            self._pending_commit = result.get("commit")
            rgb = self._decode(latent)
            if self._opening_rgb is not None:
                rgb = torch.cat((self._opening_rgb, rgb), dim=2)
                self._opening_rgb = None
            self._next_latent += emitted
            return SimulationChunk(rgb=rgb, latent=latent.detach().to("cpu", copy=True))
        except BaseException:
            self.close()
            raise

    @torch.no_grad()
    def settle(self) -> None:
        """Run a finished chunk's deferred KV commit; do nothing when none is pending.

        A commit is pending only after an emit step that finished a chunk, including
        start(None) in emit mode, which generates chunk 0, until the next step() or
        settle(). A commit that raises closes the session and propagates; later steps
        then raise. A call refused because another caller holds the codec keeps the
        commit pending, so it can be retried.
        """
        if self._pending_commit is None:
            return
        with self._codec():
            commit, self._pending_commit = self._pending_commit, None
            assert commit is not None
            try:
                commit()
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        """Release the scene's iterator and codec caches, keeping the model loaded.

        Only this session's codec history is released, whatever the order in
        which sessions sharing the executor close.

        Raises:
            RuntimeError: A swapping session is closed from a thread other
                than the one that started it.
        """
        if self._swaps:
            self._check_thread()
        try:
            with self._codec():
                self._close()
        except BaseException:
            # Installing the saved codec state failed, as when the decoder was
            # replaced while the session was open. On an idle codec, release
            # the scene anyway; a busy codec holds another caller's history,
            # which releasing this scene's scopes would clear.
            if self._swaps and _codec_idle(cast(WanVideoCodec, self._tokenizer)):
                self._codec_state = None
                self._close()
            raise

    def _close(self) -> None:
        iterator, self._iterator = self._iterator, None
        scopes, self._scopes = self._scopes, None
        try:
            if iterator is not None:
                iterator.close()
        finally:
            try:
                if scopes is not None:
                    scopes.close()
            finally:
                self._data = None
                self._opening_rgb = None
                self._next_latent = 1
                self._pending_commit = None
                self._redraw_start = None
                self._redraw_pixels = None
                self._encoder_states = []
                self._view_states.clear()
                # Holding nothing, a closed session no longer swaps or checks the codec.
                self._swaps = False
