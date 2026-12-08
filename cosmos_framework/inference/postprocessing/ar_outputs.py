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

"""Output side of the autoregressive (causal) driver on the standalone route (RF-032-4 T4a; plan section 12.1).

Legacy at T (f29a23915ed), ``packages/cosmos3/cosmos3``:
- ``transfer.py:1360-1448`` (``_generate_causal_transfer_sample``): the per-chunk decode of every clean latent chunk through the
  causal decoder (``decode_clean_chunk``), the host copy, the trim to ``total_frames``, the streaming callback with the control /
  input panels of that chunk, the final ``torch.cat(dim=2)[:, :, :total_frames]`` and the panelled clip + control dict result;
- ``inference.py:280-292`` (``_consume_ar_outputs``): the generic single-view path decodes each yielded latent frame unless the
  decode is callback-owned (the separate-VAE-GPU case), and ``inference.py:254-277`` concatenates the decoded chunks along time.

The driver keeps the two legacy decode cadences behind one object: :class:`ARDecoder.on_clean_vision_chunk` is the chunk-wise
callback the Transfer path hands to the loop (decode before the KV refresh, as the original), :meth:`ARDecoder.consume` decodes
the clean chunks ``iter_ar_video`` forwards under ``AR_CLEAN_CHUNK_KEY`` (the same chunk cadence, after the yield; ``ar_video``
adaptation A8) and, failing both, each yielded frame (the generic path). Panels and the saved file layout are T3's
(``transfer_outputs.with_panels``, ``TransferChunkOutput``), so the Transfer writers and the ``inference_e2e`` comparers reuse.

:func:`run` is the block-2 entry (``inference/ar_dispatch.py``): it builds the decoder from the admitted ``ARRequest``
(:func:`decoder_for_request` -- the control clip normalised as ``transfer.py:1333-1340`` did, the panel flags of the sample),
drains the driver and writes the files the inferencer's save block writes for the same sample kind (``inferencer.py``: the
``--debug`` ``output`` dump, ``save_transfer_rgb`` + ``save_control_videos`` for Transfer, ``_save_vision`` otherwise).
``sample.save_latents`` is declared by the original (``args.py``) and acted on by its causal multiview entry only
(``latents.pt``: ``ar_multiview_outputs`` / ``ar_multiview_joint_outputs``); the single-view loops here ignore it, as the original.

Declared adaptations: the pinned asynchronous device-to-host copy (``to_host_async`` :1363-1380, a CPU-stall optimisation with no
effect on values) is a plain ``.cpu()``; the chunk's decoded pixels are ``clamp(-1, 1)`` exactly as the original. The per-view decode
of camera-major multiview chunks (``inference.py:224-277``) lands with T4c.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import torch

from cosmos_framework.inference.pipelines.interactive.ar_video import (
    AR_CLEAN_CHUNK_KEY,
    transfer_control_norm,
)
from cosmos_framework.inference.pipelines.transfer_chunking import TransferChunkOutput
from cosmos_framework.inference.postprocessing import transfer_outputs
from cosmos_framework.inference.postprocessing.action_outputs import output_dump_payload
from cosmos_framework.inference.postprocessing.debug_data import save_data
from cosmos_framework.inference.postprocessing.media import _save_vision
from cosmos_framework.inference.postprocessing.transfer_outputs import with_panels
from cosmos_framework.inference.preprocessing.control_media import uint8_to_normalized_float
from cosmos_framework.inference.preprocessing.omni_requests import TransferHintKey

__all__ = ["ARDecodedVideo", "ARDecoder", "decode_ar_video", "decoder_for_request", "run"]

_DecodeOwner = Literal["callback", "chunk", "frame"]


@dataclasses.dataclass(frozen=True)
class ARDecodedVideo:
    """The decoded result of one AR generation: ``output_video`` ``[1,3,T,H,W]`` on the host -- ``[-1, 1]`` for Transfer (normalised
    at save, as the original), ``[0, 1]`` for the generic modes (normalised per chunk, as the original's ``_decode_vision_latent``) --
    and for Transfer the control clips ``{hint: [1,3,T,H,W]}`` (empty for the other modes)."""

    output_video: torch.Tensor
    control_videos: dict[TransferHintKey, torch.Tensor]

    def transfer_output(self) -> TransferChunkOutput:
        """The T3 output shape, so the Transfer writers (``save_transfer_rgb`` / ``save_control_videos`` / ``transfer_output_payload``) reuse."""
        return TransferChunkOutput(output_video=self.output_video, control_videos=self.control_videos)


class ARDecoder:
    """Decode the AR driver's clean latent chunks as the original did, then assemble the clip.

    Args:
        decode: the pipeline's latent → pixel decode (``pipeline.decode``); the caller enters the causal decoder's cached mode
            around the generation when the tokenizer offers it, as ``transfer.py:1408`` / ``inference.py:4194`` did.
        total_frames: pixel frames to keep (the request's frame count after the Transfer caps).
        control_norm: Transfer only -- the model-side control clip ``[3,T,H,W]`` in ``[-1, 1]`` (one hint on this path).
        hint_key: Transfer only -- the hint the control clip belongs to.
        input_frames: the PADDED uint8 ``[3,T,H,W]`` clip of ``vision_path`` for the input panel, or ``None``.
        show_control_condition / show_input: the request's panel flags.
        on_output_video_chunk: streaming consumer; receives each decoded chunk with the same panels as the saved clip
            (``transfer.py:1394-1404``).
    """

    def __init__(
        self,
        *,
        decode: Callable[[torch.Tensor], torch.Tensor],
        total_frames: int,
        control_norm: torch.Tensor | None = None,
        hint_key: TransferHintKey | None = None,
        input_frames: torch.Tensor | None = None,
        show_control_condition: bool = False,
        show_input: bool = False,
        on_output_video_chunk: Callable[[torch.Tensor], None] | None = None,
        normalize_chunks: bool = False,
        output_range: str = "[-1,1]",
    ) -> None:
        if total_frames < 1:
            raise ValueError(f"total_frames must be >= 1, got {total_frames}")
        if (control_norm is None) != (hint_key is None):
            raise ValueError("control_norm and hint_key must be given together")
        self._decode = decode
        self._total_frames = total_frames
        self._control_norm = control_norm
        self._hint_key = hint_key
        self._input_frames = input_frames
        self._show_control_condition = show_control_condition
        self._show_input = show_input
        self._on_output_video_chunk = on_output_video_chunk
        # The generic modes normalise EACH decoded chunk to [0, 1] in the chunk's own dtype before the concatenation (legacy
        # inference.py:3599-3609 ``normalize_decoded_vision`` inside ``_decode_vision_latent``, F9): with the distilled sampler the
        # prefix chunk is bf16 and the generated chunks fp32, so normalising after ``torch.cat`` (fp32) moves the prefix frame by a
        # bf16 ulp. The Transfer path keeps ``clamp(-1, 1)`` chunks and normalises at save (transfer.py:1384, inference.py:4716).
        if output_range not in ("[-1,1]", "[0,1]"):
            raise ValueError(f"Unsupported vision decoder output range: {output_range}")
        self._normalize_chunks = normalize_chunks
        self._output_range = output_range
        self._decoded_chunks: list[torch.Tensor] = []
        self._decoded_frame_count = 0
        self._decode_owner: _DecodeOwner | None = None

    @property
    def decoded_frame_count(self) -> int:
        return self._decoded_frame_count

    def _claim(self, owner: _DecodeOwner) -> None:
        if self._decode_owner is None:
            self._decode_owner = owner
        elif self._decode_owner != owner:
            raise RuntimeError(
                f"ARDecoder: decode already owned by the {self._decode_owner} path; got a {owner} decode."
            )

    # ``decode_clean_chunk`` (transfer.py:1382-1404)
    def on_clean_vision_chunk(self, vision_latent: torch.Tensor) -> None:  # vision_latent: [1,C,T_lat,H_lat,W_lat]
        """Decode one clean latent chunk; the Transfer path hands this to the loop so decode precedes the KV refresh."""
        self._claim("callback")
        self._decode_chunk(vision_latent)

    # ``_consume_ar_outputs`` (inference.py:280-292); the forwarded chunks are ``decode_clean_chunk``'s input (A8)
    def consume(self, frames: Iterable[Mapping[str, Any]]) -> ARDecodedVideo:
        """Drain the driver: decode the forwarded clean chunks when present, else each yielded latent frame, unless
        :meth:`on_clean_vision_chunk` owns the decode."""
        for payload in frames:
            chunk = payload.get(AR_CLEAN_CHUNK_KEY)
            if chunk is not None:
                self._claim("chunk")
                self._decode_chunk(chunk)
            elif self._decode_owner in (None, "frame"):
                self._claim("frame")
                self._decode_chunk(payload["vision"])
        return self.finish()

    def _decode_chunk(self, vision_latent: torch.Tensor) -> None:
        raw = self._decode(vision_latent)  # [1,3,T_pixel,H,W], the decoder's range, the latent's dtype
        if self._normalize_chunks:  # legacy normalize_decoded_vision: [0, 1] in the chunk's dtype, no prior clamp
            decoded = (raw if self._output_range == "[0,1]" else ((1.0 + raw) / 2).clamp(0, 1)).cpu()
        else:  # Transfer: transfer.py:1384 ``decode(...).clamp(-1, 1)`` before the host copy
            decoded = raw.clamp(-1, 1).cpu()
        frame_start = self._decoded_frame_count
        remaining_frames = self._total_frames - self._decoded_frame_count
        decoded = decoded[:, :, :remaining_frames]  # [1,3,T_stream,H,W]
        if decoded.shape[2] == 0:
            return
        self._decoded_chunks.append(decoded)
        self._decoded_frame_count += decoded.shape[2]
        if self._on_output_video_chunk is not None:
            output_chunk = decoded
            if self._show_control_condition and self._control_norm is not None:
                control_chunk = (
                    self._control_norm[:, frame_start : self._decoded_frame_count].unsqueeze(0).cpu()
                )  # [1,3,T,H,W]
                output_chunk = torch.cat([control_chunk, output_chunk], dim=-1)  # [1,3,T,H,2W]
            if self._show_input and self._input_frames is not None:
                input_chunk = uint8_to_normalized_float(  # [1,3,T,H,W]
                    self._input_frames[:, frame_start : self._decoded_frame_count], dtype=torch.float32
                ).unsqueeze(0)
                output_chunk = torch.cat([input_chunk.cpu(), output_chunk], dim=-1)  # [1,3,T,H,W_out]
            self._on_output_video_chunk(output_chunk)

    # transfer.py:1430-1448 / inference.py:254-277
    def finish(self) -> ARDecodedVideo:
        if not self._decoded_chunks:
            raise RuntimeError("Autoregressive generation produced no decoded vision chunks.")
        full_output = torch.cat(self._decoded_chunks, dim=2)[:, :, : self._total_frames]  # [1,3,T,H,W]
        control_videos: dict[TransferHintKey, torch.Tensor] = {}
        if self._control_norm is not None and self._hint_key is not None:
            control_videos = {self._hint_key: self._control_norm.unsqueeze(0).cpu()}  # {hint: [1,3,T,H,W]}
            full_output = with_panels(
                full_output,
                control_videos,
                self._input_frames,
                show_control_condition=self._show_control_condition,
                show_input=self._show_input,
                total_frames=self._total_frames,
            )
        return ARDecodedVideo(output_video=full_output, control_videos=control_videos)


def decode_ar_video(
    frames: Iterable[Mapping[str, Any]],
    *,
    decode: Callable[[torch.Tensor], torch.Tensor],
    total_frames: int,
    output_range: str = "[-1,1]",
) -> ARDecodedVideo:
    """The generic single-view path in one call: decode every yielded latent frame, normalise each chunk to ``[0, 1]`` in its own
    dtype (legacy ``_decode_vision_latent``) and assemble the clip."""
    return ARDecoder(
        decode=decode, total_frames=total_frames, normalize_chunks=True, output_range=output_range
    ).consume(frames)


# --- block-2 entry -------------------------------------------------------------------------------------------------------------


def decoder_for_request(
    request: Any, *, decode: Callable[[torch.Tensor], torch.Tensor], output_range: str = "[-1,1]"
) -> ARDecoder:
    """The decoder of one admitted ``ARRequest``: plain for the generic modes; for ``video_transfer`` with the single hint's clip
    normalised as the original did before building the batch (``transfer.py:1333-1340``: trimmed to ``total_frames``, float32 under
    ``direct_resize`` so a directly resized depth control keeps training's fractional pixels, bf16 otherwise), the padded input clip
    and the sample's panel flags."""
    control = request.control
    if control is None:  # generic modes: legacy normalised each decoded chunk to [0, 1] in its own dtype (F9)
        return ARDecoder(
            decode=decode, total_frames=request.total_frames, normalize_chunks=True, output_range=output_range
        )
    hint_key, control_norm = transfer_control_norm(request)  # [3,T,H,W]; the same clip the prep mapping feeds the model
    sample = request.sample
    return ARDecoder(
        decode=decode,
        total_frames=request.total_frames,
        control_norm=control_norm,
        hint_key=hint_key,
        input_frames=control.input_frames,
        show_control_condition=bool(sample.show_control_condition),
        show_input=bool(sample.show_input),
    )


def run(
    request: Any,
    *,
    frames: Iterable[Mapping[str, Any]],
    decode: Callable[[torch.Tensor], torch.Tensor],
    writer: bool,
    debug: bool = False,
    content: dict[str, Any] | None = None,
    guardrail: Callable[[torch.Tensor], torch.Tensor] | None = None,
    output_range: str = "[-1,1]",
) -> list[Path]:
    """Decode, assemble and save one admitted ``ARRequest`` (the signature block 2 calls); returns the files written.

    ``writer`` is the inferencer's rank gate (``saving``): every rank decodes (the driver already ran on all of them), only the
    writing rank touches the disk and gets a non-empty list. ``content`` is the sample's receipt dict; ``save_transfer_rgb`` adds
    the ``transfer_geometry`` keys to it (T1c), so pass the dict the receipt is built from. The files are the inferencer's for the
    same sample kind (``inferencer.py`` save block): ``output.*`` under ``--debug``, then ``vision<ext>`` (+ the restored
    source-size clip under ``transfer_output_size="original"``, + the preview) and ``control_<hint><ext>`` for Transfer.
    ``guardrail`` is the inferencer's video guardrail (``_run_video_guardrail`` bound to its runners and label): the original ran
    it on the generic modes' assembled ``[C,T,H,W]`` clip in ``[0, 1]`` before the debug dump and the save (``inference.py:4403``)
    and none on the Transfer save path (D-T2-5), so it is applied to the generic modes only, on the writing rank.
    """
    decoded = decoder_for_request(request, decode=decode, output_range=output_range).consume(frames)
    if not writer:
        return []
    sample = request.sample
    assert sample.output_dir is not None
    files: list[Path] = []
    if request.control is None:
        vision = decoded.output_video.squeeze(
            0
        )  # [C,T,H,W] already in [0, 1] (per-chunk, legacy _decode_vision_latent)
    else:
        vision = ((1.0 + decoded.output_video.squeeze(0)) / 2).clamp(
            0, 1
        )  # [C,T,H,W_out] in [0, 1] (inference.py:4716)
    if guardrail is not None and request.control is None:  # inference.py:4403; the Transfer save path ran none (D-T2-5)
        vision = guardrail(vision)
    if debug:
        if request.control is None:
            payload = output_dump_payload(vision, None)
        else:  # legacy inference.py:4683-4694: the panelled [-1, 1] clip and every control clip
            payload = transfer_outputs.transfer_output_payload(decoded.output_video, decoded.control_videos)
        files.extend(save_data(payload, output_dir=sample.output_dir, output_name="output"))
    fps = float(request.fps)
    if request.control is None:
        return files + _save_vision(
            vision, sample.output_dir / f"vision{sample.vision_extension}", fps=fps, sample_args=sample
        )
    model_control = next(iter(decoded.control_videos.values()))  # [1,3,T,Hm,Wm]
    files += transfer_outputs.save_transfer_rgb(
        vision,
        original_hw=tuple(request.control.original_hw),
        model_hw=(model_control.shape[-2], model_control.shape[-1]),
        fps=fps,
        sample=sample,
        content={} if content is None else content,
    )
    files += transfer_outputs.save_control_videos(
        decoded.control_videos, output_dir=sample.output_dir, fps=fps, sample=sample, vision_frames=vision.shape[1]
    )
    return files
