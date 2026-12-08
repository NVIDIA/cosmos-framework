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

"""Image/video artifacts with local encoding and URI-aware uploads."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch import Tensor

from cosmos_framework.inference.preprocessing.omni_requests import ModelMode, OmniSampleArgs
from cosmos_framework.runtime.io import easy_io
from cosmos_framework.runtime.io.video_writer import write_video as _write_video

# Elements of a float sample converted to uint8 at a time (256 MB of float32 temporaries).
_WRITER_CHUNK_ELEMENTS = 2**26


def decoded_vision_range(pipeline: Any) -> str:
    """The pixel range the pipeline's active vision decoder declares; the Wan ``[-1,1]`` when it declares none."""
    # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference._decode_vision_latent
    get_output_range = getattr(getattr(pipeline, "tokenizer_vision_gen", None), "get_output_range", None)
    return get_output_range() if callable(get_output_range) else "[-1,1]"


def normalize_decoded_vision(vision: Tensor, output_range: str) -> Tensor:  # [...,C,F,H,W] -> [...,C,F,H,W] in [0, 1]
    """Bring decoded pixels from the decoder's declared range to the display range ``[0, 1]``."""
    # legacy: packages/cosmos3/cosmos3/inference.py:OmniInference._decode_vision_latent
    if output_range == "[0,1]":
        return vision
    if output_range == "[-1,1]":
        return ((1.0 + vision) / 2).clamp(0, 1)
    raise ValueError(f"Unsupported vision decoder output range: {output_range}")


def _to_writer_uint8(sample: Tensor, pattern: str) -> np.ndarray:
    """Lay a display tensor out as the contiguous uint8 array the writers consume.

    A uint8 sample already carries display levels, so it is only transposed. The float
    round trip it used to take -- up-converted to [0, 1] here, multiplied by 255 again a
    few lines later -- cost two copies of the whole clip, which is the difference between
    hundreds of megabytes and tens of gigabytes for a tiled multiview grid. That round
    trip also lost a level: 1/127.5 is not exact in binary, so truncating the reconstructed
    float darkened each pixel by up to one step.

    A float sample is clamped to [0, 1], scaled by 255 in float32 and truncated -- the same
    bytes as before -- a slice of the writer's leading axis at a time, into one torch uint8
    array. Converting it whole kept a clamped copy and a float32 copy of the clip (29.6 GB
    each for a 297-frame 4K preview), and NumPy marks arrays that large MADV_HUGEPAGE, which
    can stall for minutes in kernel compaction on a host whose memory is mostly page cache.
    """
    writer_layout = rearrange(sample, pattern)  # [T,H,W,C] or [H,W,C], a view of sample
    if sample.dtype == torch.uint8:
        return writer_layout.cpu().contiguous().numpy()
    pixels = torch.empty(writer_layout.shape, dtype=torch.uint8)  # [T,H,W,C] or [H,W,C]
    step = max(1, _WRITER_CHUNK_ELEMENTS // writer_layout[0].numel())
    for start in range(0, writer_layout.shape[0], step):
        chunk = writer_layout[start : start + step].cpu().clamp(0, 1).float()  # [t,H,W,C] or [h,W,C]
        pixels[start : start + step] = chunk * 255
    return pixels.numpy()


def save_img_or_video(
    sample: Tensor,
    save_fp_wo_ext: str,
    fps: float = 24,
    quality: int | None = None,
    *,
    backend_key: str | None = None,
    **kwargs: Any,
) -> None:
    """Encode locally, then upload S3 outputs through the configured storage backend."""
    assert sample.ndim == 4, "Only support 4D tensor"
    if save_fp_wo_ext.startswith("s3://"):
        # Encoders require local files; keep URI aliases such as s3://rundir intact for storage resolution.
        with TemporaryDirectory(prefix="cosmos-media-") as temporary_dir:
            local_base = str(Path(temporary_dir) / "sample")
            save_img_or_video(sample, local_base, fps=fps, quality=quality, **kwargs)
            extension = ".jpg" if sample.shape[1] == 1 else ".mp4"
            easy_io.copyfile_from_local(local_base + extension, save_fp_wo_ext + extension, backend_key=backend_key)
        return
    # _to_writer_uint8 clamps a float sample to [0, 1] a slice at a time, without a full-size clamped copy.
    if not torch.is_floating_point(sample):
        assert sample.dtype == torch.uint8, "Only support uint8 tensor"
    if sample.shape[1] == 1:
        image = Image.fromarray(_to_writer_uint8(sample, "c 1 h w -> h w c"), mode="RGB")
        image.save(f"{save_fp_wo_ext}.jpg", format="JPEG", quality=85 if quality is None else quality, **kwargs)
    else:
        writer_args = dict(kwargs)
        if quality is not None:
            writer_args["quality"] = quality
        with Path(f"{save_fp_wo_ext}.mp4").open("wb") as handle:
            _write_video(_to_writer_uint8(sample, "c t h w -> t h w c"), handle, format="mp4", fps=fps, **writer_args)


def _save_vision(
    vision_cthw: torch.Tensor,
    vision_file: Path,
    *,
    fps: float,
    sample_args: OmniSampleArgs,
    encoder_threads: int | None = None,
) -> list[Path]:
    """Save a ``[C, T, H, W]`` vision tensor (image or video) and return all files written.

    The full-quality output is ``vision.mp4`` (qscale ``video_save_quality``). For multi-frame video,
    when ``save_preview`` is enabled, a same-resolution but CRF-encoded ``*_preview.mp4`` is also
    written — far smaller and quick to download. Regular single-frame image outputs use
    ``image_save_quality``. Image-edit outputs are saved losslessly as PNG so benchmark metrics are not
    affected by JPEG compression.
    """
    is_video = vision_cthw.shape[1] > 1
    if not is_video and sample_args.model_mode == ModelMode.IMAGE2IMAGE:
        vision_file = vision_file.with_suffix(".png")
        vision_chw = vision_cthw.squeeze(1).clamp(0, 1)  # [C,H,W]
        vision_hwc = (vision_chw.permute(1, 2, 0).cpu().float().numpy() * 255).astype("uint8")  # [H,W,C]
        Image.fromarray(vision_hwc, mode="RGB").save(vision_file)
        return [vision_file]

    base = str(vision_file.with_suffix(""))
    written: list[Path] = [vision_file]

    quality = sample_args.video_save_quality if is_video else sample_args.image_save_quality
    ffmpeg_params = None if not is_video or encoder_threads is None else ["-threads", str(encoder_threads)]
    save_img_or_video(
        vision_cthw,
        base,
        fps=fps,
        quality=quality,
        ffmpeg_params=ffmpeg_params,
    )

    if is_video and sample_args.save_preview:
        preview_file = vision_file.with_name(f"{vision_file.stem}_preview{vision_file.suffix}")
        save_img_or_video(
            vision_cthw,
            str(preview_file.with_suffix("")),
            fps=fps,
            quality=None,
            crf=sample_args.preview_crf,
            preset=sample_args.preview_preset,
            ffmpeg_params=ffmpeg_params,
        )
        written.append(preview_file)

    return written
