# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The inferencer's hand-off of an admitted autoregressive sample to the Interactive driver (T4 block 2 -> block 3).

One sample at a time (the setup contract pins ``max_num_seqs=1``): the resolved sample becomes an ``ARRequest``
(``preprocessing/ar_requests``), the driver ``inference.pipelines.interactive.ar_video.iter_ar_video`` yields latent frames,
and ``inference.postprocessing.ar_outputs.run`` decodes / assembles / saves them with T3's file layout. Both block-3 modules
are imported here only, when a student was recognised (D-T4-10: discovered with ``find_spec`` by the admission, never imported
from the shared inferencer code).

The dispatch also enters the cached causal decoder around the generation (G13; the original call sites' ``with
model.tokenizer_vision_gen.use_cached_decoder()``), and types the executor with block 1's ``ARVideoExecutorPort`` (type-only).

Entry signatures as frozen with Session D (2026-10-29, plan §12):
``iter_ar_video(request, *, executor, pipeline, control, on_clean_vision_chunk=None)`` -> generator of ``{"vision": [1,C,1,H,W]}``
(+ ``"action"``) per latent frame; ``ar_outputs.run(request, frames=..., decode=pipeline.decode, writer=<rank gate>, debug=,
content=, guardrail=)`` -> the files written (T3-shaped: ``vision.mp4``, ``control_<hint>.mp4``, ``--debug`` ``output.*`` dumps).
"""

from __future__ import annotations

import importlib
from collections.abc import Generator, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

import torch

from cosmos_framework.inference.postprocessing.media import decoded_vision_range
from cosmos_framework.inference.preprocessing import (
    ar_requests,
    lidar_ar_requests,
    multiview_ar_requests,
)
from cosmos_framework.inference.preprocessing.requests import SampleOutput, SampleOutputs
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:  # type-only (A, 2026-10-29): the AR executor port lands with block 1 S1
    from cosmos_framework.contracts.inference import ARVideoExecutorPort

AR_OUTPUTS_MODULE = "cosmos_framework.inference.postprocessing.ar_outputs"
AR_MULTIVIEW_OUTPUTS_MODULE = "cosmos_framework.inference.postprocessing.ar_multiview_outputs"
AR_JOINT_DRIVER_MODULE = "cosmos_framework.inference.pipelines.interactive.ar_multiview_joint"
AR_MULTIVIEW_JOINT_OUTPUTS_MODULE = (
    "cosmos_framework.inference.postprocessing.ar_multiview_joint_outputs"
)
AR_MULTIVIEW_CHUNKING_MODULE = "cosmos_framework.inference.pipelines.interactive.ar_multiview_chunking"


def _driver_modules(*, multiview: bool = False, joint: bool = False) -> tuple[Any, Any]:
    """The driver and the writer of the sample: T3's single-view writer, or the multiview twin (T4c, D's A4) for a multiview sample;
    for a joint camera + LiDAR sample (T4d J5) the non-streaming entry ``ar_multiview_joint.sample_joint_ar_video`` and D's joint writer."""
    driver_module = AR_JOINT_DRIVER_MODULE if joint else ar_requests.AR_DRIVER_MODULE
    outputs_module = (
        AR_MULTIVIEW_JOINT_OUTPUTS_MODULE if joint else AR_MULTIVIEW_OUTPUTS_MODULE if multiview else AR_OUTPUTS_MODULE
    )
    try:
        return importlib.import_module(driver_module), importlib.import_module(outputs_module)
    except ModuleNotFoundError as exc:  # the admission gate said present; a partial install still fails loudly
        raise ValueError(ar_requests.AR_DRIVER_ABSENT) from exc


def _nested_scope(active: Callable[[], AbstractContextManager[Any]]) -> Callable[[], AbstractContextManager[Any]]:
    """Return ``active`` as a scope that enters and leaves it only at the outermost level.

    ``active`` may end with a device barrier. Inner scopes would add one barrier per yielded latent frame and per decode
    call inside the measured window, so only the outermost scope enters ``active``.
    """
    depth = 0

    @contextmanager
    def scope() -> Iterator[None]:
        nonlocal depth
        depth += 1
        try:
            if depth == 1:
                with active():
                    yield
            else:
                yield
        finally:
            depth -= 1

    return scope


def _active_frames(
    frames: Iterable[Any], active: Callable[[], AbstractContextManager[Any]]
) -> Generator[Any, None, None]:
    """Yield ``frames`` inside one ``active`` scope that stays open from the first frame to the last.

    The writers decode each frame while they consume the iterator, and write files only after it is exhausted, so one
    scope per iterator covers generation and decoding (a single barrier at its end, none per frame) and leaves the
    writing outside.
    """
    with active():
        yield from frames


def _active_call(function: Callable[..., Any], active: Callable[[], AbstractContextManager[Any]]) -> Callable[..., Any]:
    """Return ``function`` run inside ``active``."""

    def call(*args: Any, **kwargs: Any) -> Any:
        with active():
            return function(*args, **kwargs)

    return call


def run_autoregressive_sample(
    sample: Any,
    *,
    student: ar_requests.CausalStudent,
    setup: ar_requests.ARSetupContract,
    settings: Any,
    executor: ARVideoExecutorPort,
    control: Any | None,
    seed: int,
    saving: bool,
    timer: Callable[[str], Any],
    active: Callable[[], AbstractContextManager[Any]] | None = None,
    debug: bool = False,
    video_guardrail: Callable[[torch.Tensor], torch.Tensor] | None = None,
    conditioning_image: torch.Tensor | None = None,
    action: Any | None = None,
    multiview: Any | None = None,
    text_guardrail: Callable[[str, str], None] | None = None,
    interactive_clock: Any | None = None,
    caption: str | None = None,
    negative_caption: str | None = None,
) -> SampleOutputs:
    """Admit the sample, run the driver, and return the receipt the inferencer records for it.

    ``active`` opens an inference-active scope (goodput). It encloses the model iterator and the decode calls only,
    never the writer, the guardrails or the saving that ``ar_outputs.run`` does between them.

    ``debug`` is the run's ``--debug`` (the writer dumps ``output.*`` per frame like the bidirectional save block);
    ``video_guardrail`` is the inferencer's video guardrail bound to its runners and label (None when ``--guardrails`` is
    off); ``conditioning_image`` is the generic modes' loaded conditioning clip from the prepare loop (``images[i]``), None
    for Transfer / text2video; ``action`` is the action arm's ``ActionSampleInputs`` (``preprocessing/action``) of a
    forward_dynamics sample (T4b), None otherwise; ``multiview`` is the chunk-0 ``MultiviewEntries`` of a multiview sample
    (T4c: the inferencer's multiview branch built them), None otherwise -- a camera-only student without segmented prompts runs
    them and the chunks after them through ``pipelines/interactive/ar_multiview_chunking`` (legacy inference_simulation.py:302-386); ``text_guardrail`` is the inferencer's text guardrail bound to
    its runners (``(label, text)``), None when ``--guardrails`` is off -- the multiview writer (and the joint writer, T4d J5) runs it on every consumed camera caption
    after the generation, as legacy's causal entry did (``inference_simulation.py:822-825``).
    The text guardrail already ran in the inferencer's prepare loop; the writer applies the video guardrail to the
    assembled generic-mode clip before the save (``inference.py:4403`` order) and never on Transfer (D-T2-5).
    ``interactive_clock`` is the inferencer's ``--benchmark`` clock for a single-view autoregressive sample
    (``pipelines/interactive/benchmark_timers.InteractiveARClock``), None otherwise: the generic arm wraps the driver's
    frames with its observer so legacy's interactive timers (TTFG, steady-state window / counts; inference.py:4485-4595)
    are recorded; the multiview / joint arms never measured them (legacy returned before the clock started).
    """
    temporal_compression_factor = int(settings.tokenizer.temporal_compression_factor)
    lidar = None
    if multiview is not None:
        # T4c: legacy's in-iterator refusals and the route's declared narrowings, before the model (note §3.3)
        multiview_ar_requests.refuse_multiview_ar_request(sample, student=student, settings=settings, entries=multiview)
        if getattr(sample, "is_joint_cam_lidar_transfer", False):
            # T4d J4: the causal entry's LiDAR control read + checks (inference_simulation.py:561-600), on the CPU
            lidar = lidar_ar_requests.lidar_ar_inputs(
                sample,
                settings=settings,
                total_frames=int(multiview.inputs.num_frames_per_view),
                camera_fps=float(sample.fps),
                snapshot=getattr(executor, "snapshot", None),
            )
    request = ar_requests.admit_ar_request(
        sample,
        student=student,
        setup=setup,
        temporal_compression_factor=temporal_compression_factor,
        control=control,
        seed=seed,
        conditioning_image=conditioning_image,
        action=action,
        multiview=multiview,
        lidar=lidar,
        caption=caption,
        negative_caption=negative_caption,
    )
    if request.horizon_warning is not None:
        log.warning(request.horizon_warning)
    joint = request.multiview is not None and request.multiview.lidar is not None
    multiview_kind = request.multiview is not None
    ar_video, ar_outputs = _driver_modules(multiview=multiview_kind, joint=joint)
    pipeline = getattr(executor, "pipeline", executor)
    # legacy inference.py:3948-3949, inference_simulation.py:195: the writers normalize by the active decoder's declared range.
    # Theirs defaults to the Wan range, so only another decoder's (--use-taehv-super-decoder) is forwarded.
    output_range = decoded_vision_range(pipeline)
    range_keywords = {} if output_range == "[-1,1]" else {"output_range": output_range}
    scope = _nested_scope(active if active is not None else nullcontext)
    decode = _active_call(pipeline.decode, scope)
    content: dict[str, Any] = {}  # the receipt dict; the Transfer writer adds the T1c transfer_geometry keys (D-T4-18)
    # G13: the caller enters the cached causal decoder around the whole generation, as the original call sites did
    # (transfer.py:1408, inference.py:4194 `with model.tokenizer_vision_gen.use_cached_decoder():`) -- not the driver, not
    # the executor's generate path; the switch is the route's existing one (codecs/wan.py:246, wan_vae/adapters.py:272).
    if request.multiview is not None:
        # legacy inference_simulation.py:286 `model.ar_use_text_cache = sample.ar_use_text_cache` before the generation (D's pack
        # builder reads it on the pipeline); the single-view loops never read it
        pipeline.ar_use_text_cache = bool(request.ar_use_text_cache)
    if joint:
        # T4d J5: the joint camera + LiDAR sample does not stream -- D's entry runs A's joint prep (the LiDAR inputs ride their own
        # ``lidar=`` prep keyword) and the joint sampler and returns both target latents (legacy generate_joint_chunk, SIM:643-687);
        # D's joint writer decodes both sensors on every rank and saves legacy's LiDAR file set on the writing rank (SIM:708-740).
        # F16 (D's LiDAR GPU row, 2026-10-30): NO cached-decoder scope here -- legacy's joint path decodes every camera view through
        # ``model.decode`` inside ``_decode_joint_outputs`` (transfer.py:3154-3230) with no ``use_cached_decoder``; SIM:250's scope
        # belongs to ``generate_rgb_chunk``'s streaming RGB decode only. A shared scope made views 1-6 differ (view 0 bit-equal).
        lidar = request.multiview.lidar
        with timer("OmniMoTModel.generate_joint_samples_from_batch_autoregressive"):
            with scope():
                joint_sample = ar_video.sample_joint_ar_video(request, executor=executor, pipeline=pipeline)
            files = ar_outputs.run(
                request,
                vision_latent=joint_sample.vision_latent,
                lidar_latent=joint_sample.lidar_latent,
                lidar_control=joint_sample.lidar_control,
                decode=decode,
                decode_lidar=_active_call(pipeline.decode_lidar, scope),
                range_projection=lidar.range_projection,
                lidar_fps=float(lidar.lidar_fps),
                writer=saving,
                caption_chunks=joint_sample.caption_chunks,
                rolling_prompt_schedule=joint_sample.rolling_prompt_schedule,
                content=content,
                run_text_guardrail=text_guardrail,
                **range_keywords,
            )
        return SampleOutputs(
            args=sample.model_dump(mode="json"),
            outputs=[SampleOutput(content=content, files=[Path(path) for path in files])],
        )
    if (
        request.multiview is not None
        and multiview_ar_requests.runs_caption_chunk_loop(settings)
        and multiview.plan is not None
    ):
        # tracked change follow-up 3c: a camera-only student without segmented prompts generates its kept caption chunks one causal sample
        # after another, each on the previous chunk's decoded tail (legacy inference_simulation.py:302-386); the loop opens one
        # cached-decoder scope per chunk (:250) and writes the per-chunk receipt, so the single-sample arm below is not entered
        try:
            chunking = importlib.import_module(AR_MULTIVIEW_CHUNKING_MODULE)
        except ModuleNotFoundError as exc:
            raise ValueError(ar_requests.AR_DRIVER_ABSENT) from exc

        def admit_chunk(entries: Any) -> ar_requests.ARRequest:
            # every chunk is its own causal sample (the chunk sample: its frames, feedback prefix and seed, inference.py:2097-2106)
            # and passes the iterator's refusals like the first
            multiview_ar_requests.refuse_multiview_ar_request(
                entries.sample, student=student, settings=settings, entries=entries
            )
            return ar_requests.admit_ar_request(
                entries.sample,
                student=student,
                setup=setup,
                temporal_compression_factor=temporal_compression_factor,
                seed=entries.sample.seed,
                multiview=entries,
            )

        opened: list[Generator[Any, None, None]] = []

        def chunk_frames(chunk_request: Any) -> Generator[Any, None, None]:
            frames = _active_frames(
                ar_video.iter_ar_video(
                    chunk_request, executor=executor, pipeline=pipeline, control=None, on_clean_vision_chunk=None
                ),
                scope,
            )
            opened.append(frames)
            return frames

        with timer("OmniMoTModel.generate_samples_from_batch"):
            try:
                files = chunking.run_caption_chunks(
                    sample,
                    multiview,
                    admit=admit_chunk,
                    iter_frames=chunk_frames,
                    decode=decode,
                    cached_decoder=pipeline.tokenizer_vision_gen.use_cached_decoder,
                    prompt_port=SimpleNamespace(input_caption_key=settings.input_caption_key),
                    device=executor.device,
                    writer=saving,
                    content=content,
                    run_text_guardrail=text_guardrail,
                    partitioner=getattr(pipeline, "replica_partitioner", None),
                    **range_keywords,
                )
            finally:
                # A consumer that failed leaves its iterator suspended inside the active scope, and the traceback keeps
                # it alive: close it here so the failed interval ends now, with its device barrier.
                for opened_frames in opened:
                    opened_frames.close()
        return SampleOutputs(
            args=sample.model_dump(mode="json"),
            outputs=[SampleOutput(content=content, files=[Path(path) for path in files])],
        )
    # a prepared-batch call's own forward_dynamics / camera-geometry batch (legacy generate_batch's data_batch)
    supplied = request.action if isinstance(request.action, ar_requests.SuppliedARBatch) else None
    sigma_diffusion_forcing = getattr(sample, "sigma_diffusion_forcing", None)
    if sigma_diffusion_forcing is not None and not multiview_kind and control is None:
        # legacy inference.py:4377-4383: generate_batch's autoregressive branch (generic, action and supplied batches; not
        # Transfer's loop, not the simulation entry) sets the sample's value on the model config before the loop and leaves it
        # there; the K/V seeding pass reads it (trainer/pipelines/interactive/ar_generation.py)
        previous = pipeline.config.sigma_diffusion_forcing
        pipeline.config.sigma_diffusion_forcing = sigma_diffusion_forcing
        log.info(
            f"Overriding sigma_diffusion_forcing: {previous} -> {sigma_diffusion_forcing} "
            f"(used only when causal_training_strategy='diffusion_forcing')"
        )
    benchmark = (
        None
        if interactive_clock is None or multiview_kind
        else interactive_clock.for_request(
            request,
            chunk_size=int(pipeline.config.teacher_forcing_frames_per_chunk),
            # legacy inference.py:4407 counts the request's num_frames, which a camera-trajectory sample's
            # camera_num_frames and a supplied batch's clip do not change
            latent_frame_count=(
                None
                if getattr(sample, "camera_trajectory", None) is None and supplied is None
                else 1 + (int(sample.num_frames) - 1) // temporal_compression_factor
            ),
        )
    )
    with timer("OmniMoTModel.generate_samples_from_batch"), pipeline.tokenizer_vision_gen.use_cached_decoder():
        if supplied is not None:
            # legacy inference.py:4422-4434: the supplied batch runs the loop as the caller built it
            model_frames = ar_video.iter_ar_video_from_batch(
                request, supplied.batch, executor=executor, pipeline=pipeline
            )
        else:
            model_frames = ar_video.iter_ar_video(
                request, executor=executor, pipeline=pipeline, control=control, on_clean_vision_chunk=None
            )
        active_frames = _active_frames(model_frames, scope)
        frames: Iterable[Any] = active_frames
        if benchmark is not None:
            frames = benchmark.observe(frames)
        try:
            if multiview_kind:
                # D's A4 writer peels the leading AR_MULTIVIEW_META_KEY payload itself (caption chunks, prompt schedule); the
                # cached-decoder scope stays here; per-view videos + the sample / caption_chunks / rolling_prompt jsons (B's oracle set).
                # Row 11 (retirement item 1): legacy's streaming RGB decode shards the camera views over the replica partitioner
                # (inference_simulation.py:215 ``getattr(model, "replica_partitioner", None)``: rank r decodes views r, r + cp, ...);
                # without it every rank decoded all views and the cp output reproduced the single-rank bytes (A3 F2).
                files = ar_outputs.run(
                    request,
                    frames=frames,
                    decode=decode,
                    writer=saving,
                    content=content,
                    run_text_guardrail=text_guardrail,
                    partitioner=getattr(pipeline, "replica_partitioner", None),
                    **range_keywords,
                )
            else:
                files = ar_outputs.run(
                    request,
                    frames=frames,
                    decode=decode,
                    writer=saving,
                    debug=debug,
                    content=content,
                    guardrail=video_guardrail,
                    **range_keywords,
                )
        finally:
            # A consumer that failed leaves the iterator suspended inside the active scope, and the traceback keeps it
            # alive: close it here so the failed interval ends now, with its device barrier.
            active_frames.close()
        if benchmark is not None:
            benchmark.finish()
    return SampleOutputs(
        args=sample.model_dump(mode="json"),
        outputs=[SampleOutput(content=content, files=[Path(path) for path in files])],
    )
