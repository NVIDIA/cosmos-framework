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

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import torch

from cosmos_framework.data.generator.conditioning.replica_partition import (
    ReplicaPartitioner,
    WorkUnit,
    run_units_locally,
)
from cosmos_framework.runtime.device import host_threads_per_local_rank, torch_host_threads


def is_causal_multiview_config(config: Any) -> bool:
    """Select multiview replay, leaving single-view Sim runtimes untouched."""
    return bool(getattr(config, "video_temporal_causal", False)) and getattr(
        config, "teacher_forcing_kv_implementation", None
    ) in {"multiview_flex_kv", "multiview_maskless_kv"}


def safe_multiview_camera_name(camera_key: str, view_index: int) -> str:
    safe_camera_key = "".join(ch if ch.isalnum() else "_" for ch in camera_key).strip("_")
    return f"view{view_index:02d}_{safe_camera_key or 'camera'}"


def split_multiview_tensor_by_view(
    tensor: torch.Tensor,
    sample_n_views: int,
    num_video_frames_per_view: int,
) -> torch.Tensor | None:  # tensor: [B,C,V*F,H,W] or [C,V*F,H,W], returns [V,C,F,H,W] or None
    if tensor.dim() == 5:
        if tensor.shape[0] != 1:
            return None
        view_tensor = tensor[0]  # [C,V*F,H,W]
    elif tensor.dim() == 4:
        view_tensor = tensor  # [C,V*F,H,W]
    else:
        return None

    expected_num_frames = sample_n_views * num_video_frames_per_view
    if view_tensor.shape[1] != expected_num_frames:
        return None

    view_tensor = view_tensor.reshape(
        view_tensor.shape[0],
        sample_n_views,
        num_video_frames_per_view,
        view_tensor.shape[2],
        view_tensor.shape[3],
    )  # [C,V,F,H,W]
    return view_tensor.permute(1, 0, 2, 3, 4).contiguous()  # [V,C,F,H,W]


def require_multiview_tensor_by_view(
    tensor: torch.Tensor,
    sample_n_views: int,
    num_video_frames_per_view: int,
) -> torch.Tensor:  # tensor: [B,C,V*F,H,W] or [C,V*F,H,W], returns [V,C,F,H,W]
    video_by_view = split_multiview_tensor_by_view(
        tensor,
        sample_n_views,
        num_video_frames_per_view,
    )  # [V,C,F,H,W] or None
    if video_by_view is None:
        raise ValueError(
            "Expected multiview tensor shape [B,C,V*F,H,W] with B=1 or [C,V*F,H,W], "
            f"got shape={tuple(tensor.shape)}, sample_n_views={sample_n_views}, "
            f"num_video_frames_per_view={num_video_frames_per_view}."
        )
    return video_by_view


def split_multiview_video_by_view(
    video: torch.Tensor,
    *,
    sample_n_views: int,
    num_video_frames_per_view: int,
) -> list[torch.Tensor]:  # video: [B,C,V*F,H,W] or [C,V*F,H,W], returns list[[C,F,H,W]]
    video_by_view = require_multiview_tensor_by_view(
        video,
        sample_n_views,
        num_video_frames_per_view,
    )  # [V,C,F,H,W]
    return [video_by_view[view_idx].contiguous() for view_idx in range(sample_n_views)]  # list[[C,F,H,W]]


def iter_multiview_video_by_view(
    video: torch.Tensor,
    *,
    sample_n_views: int,
    num_video_frames_per_view: int,
) -> Iterator[torch.Tensor]:  # video: [B,C,V*F,H,W] or [C,V*F,H,W], yields [C,F,H,W]
    """Yield camera views without materializing a contiguous copy of the full video."""
    if sample_n_views <= 0 or num_video_frames_per_view <= 0:
        raise ValueError(
            "Expected positive sample_n_views and num_video_frames_per_view, "
            f"got sample_n_views={sample_n_views}, "
            f"num_video_frames_per_view={num_video_frames_per_view}."
        )
    if video.dim() == 5:
        if video.shape[0] != 1:
            raise ValueError(
                "Expected multiview tensor shape [B,C,V*F,H,W] with B=1 or [C,V*F,H,W], "
                f"got shape={tuple(video.shape)}, sample_n_views={sample_n_views}, "
                f"num_video_frames_per_view={num_video_frames_per_view}."
            )
        video_cthw = video[0]  # [C,V*F,H,W]
    elif video.dim() == 4:
        video_cthw = video  # [C,V*F,H,W]
    else:
        raise ValueError(
            "Expected multiview tensor shape [B,C,V*F,H,W] with B=1 or [C,V*F,H,W], "
            f"got shape={tuple(video.shape)}, sample_n_views={sample_n_views}, "
            f"num_video_frames_per_view={num_video_frames_per_view}."
        )

    expected_num_frames = sample_n_views * num_video_frames_per_view
    if video_cthw.shape[1] != expected_num_frames:
        raise ValueError(
            "Expected multiview tensor shape [B,C,V*F,H,W] with B=1 or [C,V*F,H,W], "
            f"got shape={tuple(video.shape)}, sample_n_views={sample_n_views}, "
            f"num_video_frames_per_view={num_video_frames_per_view}."
        )

    for view_index in range(sample_n_views):
        frame_start = view_index * num_video_frames_per_view
        frame_end = frame_start + num_video_frames_per_view
        yield video_cthw[:, frame_start:frame_end]  # [C,F,H,W]


def resident_host_tensor(shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    """A CPU tensor whose pages are already resident, for large device-to-host copies.

    A copy into freshly allocated pageable memory faults its pages in one at a time: on a GB200
    node, assembling 11 decoded 297x480x832 fp32 views into a fresh buffer took ~2.4 s, and
    ~0.2 s once this rank's host threads had touched the pages first (a ~0.07 s ``zero_``).
    """
    tensor = torch.empty(tuple(shape), dtype=dtype, device="cpu")  # [*shape]
    with torch_host_threads(host_threads_per_local_rank()):
        tensor.zero_()  # [*shape]
    return tensor


@dataclass
class MultiviewDecode:
    """Per-camera decode units and their ordered assembly, shared by camera and joint generation.

    The caller chooses local execution, broadcast, or collection on one rank, and can schedule
    additional sensor decodes beside ``units``. ``result()`` is None on ranks receiving no views.
    """

    decode: Callable[[torch.Tensor], torch.Tensor]
    latent: torch.Tensor  # [B,C,V*T_latent,H,W] or [C,V*T_latent,H,W]
    sample_n_views: int
    num_video_frames_per_view: int
    assemble_on_cpu: bool = False
    _temporal_dim: int = field(init=False)
    _latent_frames_per_view: int = field(init=False)
    _decoded_views: list[torch.Tensor] = field(default_factory=list, init=False)  # each [B,C,F,H,W] or [C,F,H,W]
    _decoded_output: torch.Tensor | None = field(default=None, init=False)  # [B,C,V*F,H,W] or [C,V*F,H,W]

    def __post_init__(self) -> None:
        if self.latent.ndim not in (4, 5):
            raise ValueError(
                f"Multiview latents must have shape [B,C,T,H,W] or [C,T,H,W], got shape {tuple(self.latent.shape)}."
            )
        self._temporal_dim = self.latent.ndim - 3
        num_latent_frames = int(self.latent.shape[self._temporal_dim])
        if num_latent_frames % self.sample_n_views != 0:
            raise ValueError(
                "Multiview latent length must be divisible by sample_n_views: "
                f"got T={num_latent_frames}, sample_n_views={self.sample_n_views}."
            )
        self._latent_frames_per_view = num_latent_frames // self.sample_n_views

    @property
    def units(self) -> list[WorkUnit]:
        return [WorkUnit(run=partial(self._decode_view, index)) for index in range(self.sample_n_views)]

    def _decode_view(self, view_idx: int) -> torch.Tensor:  # returns [B,C,F,H,W] or [C,F,H,W]
        view_latent = self.latent.narrow(  # [B,C,T_latent,H,W] or [C,T_latent,H,W]
            self._temporal_dim,
            view_idx * self._latent_frames_per_view,
            self._latent_frames_per_view,
        )
        decoded_view = self.decode(view_latent)  # [B,C,F,H_pixel,W_pixel] or [C,F,H_pixel,W_pixel]
        # Checked where the view is decoded, so a bad clip fails its unit, which every rank of
        # the replica hears about, rather than only the output rank's assembly.
        if decoded_view.ndim != self.latent.ndim:
            raise ValueError(
                "Decoded multiview tensors must preserve the latent rank: "
                f"got latent shape {tuple(view_latent.shape)} and decoded shape {tuple(decoded_view.shape)}."
            )
        if decoded_view.shape[self._temporal_dim] != self.num_video_frames_per_view:
            raise ValueError(
                "Decoded camera clip length must match num_video_frames_per_view: "
                f"got T={decoded_view.shape[self._temporal_dim]}, expected {self.num_video_frames_per_view}."
            )
        return decoded_view

    def collect(
        self,
        view_idx: int,
        decoded_view: torch.Tensor,  # [B,C,F,H_pixel,W_pixel] or [C,F,H_pixel,W_pixel]
    ) -> None:
        if self.assemble_on_cpu:
            if self._decoded_output is None:
                output_shape = list(decoded_view.shape)
                output_shape[self._temporal_dim] = self.sample_n_views * self.num_video_frames_per_view
                self._decoded_output = resident_host_tensor(
                    output_shape, decoded_view.dtype
                )  # [B,C,V*F,H,W] or [C,V*F,H,W]
            output_view = self._decoded_output.narrow(  # [B,C,F,H_pixel,W_pixel] or [C,F,H_pixel,W_pixel]
                self._temporal_dim,
                view_idx * self.num_video_frames_per_view,
                self.num_video_frames_per_view,
            )
            # One copy per (batch, channel) plane: each is a single contiguous block of the camera-major
            # output, so it lands with one device-to-host transfer and no host staging tensor.
            source_batches = decoded_view.unsqueeze(0) if decoded_view.ndim == 4 else decoded_view  # [B,C,F,H,W]
            target_batches = output_view.unsqueeze(0) if output_view.ndim == 4 else output_view  # [B,C,F,H,W]
            for target_batch, source_batch in zip(target_batches, source_batches, strict=True):  # each [C,F,H,W]
                for target_plane, source_plane in zip(target_batch, source_batch, strict=True):  # each [F,H,W]
                    target_plane.copy_(source_plane)  # [F,H,W]
            del decoded_view
        else:
            self._decoded_views.append(decoded_view)

    def result(self) -> torch.Tensor | None:  # returns [B,C,V*F,H,W] or [C,V*F,H,W] or None
        if self._decoded_views:
            return torch.cat(self._decoded_views, dim=self._temporal_dim)  # [B,C,V*F,H,W] or [C,V*F,H,W]
        return self._decoded_output


def decode_multiview_latent_per_view(
    decode: Callable[[torch.Tensor], torch.Tensor],
    latent: torch.Tensor,
    sample_n_views: int,
    num_video_frames_per_view: int,
    *,
    assemble_on_cpu: bool = False,
    partitioner: ReplicaPartitioner | None = None,
) -> torch.Tensor:  # latent: [B,C,V*T_latent,H,W] or [C,V*T_latent,H,W], returns same rank with T=V*F
    """Decode camera-major views locally or once across a replica, returning all views on every rank.

    A partitioner requires every replica rank to call with the same views. Results are broadcast
    and assembled one view at a time so caption continuations retain their conditioning frames.
    """
    camera = MultiviewDecode(decode, latent, sample_n_views, num_video_frames_per_view, assemble_on_cpu)

    if partitioner is None:
        for index, unit in enumerate(camera.units):
            camera.collect(index, unit.run())
    else:
        partitioner.run(camera.units, on_collected=camera.collect, label="multiview decode")
    output = camera.result()  # [B,C,V*F,H,W] or [C,V*F,H,W]
    assert output is not None, "every rank must receive every camera view"
    return output


def load_multiview_media_units(
    units: list[WorkUnit],
    *,
    partitioner: ReplicaPartitioner | None = None,
    keep_on_host: bool = True,
    label: str = "camera media load",
) -> list[torch.Tensor]:  # each unit returns [3,T,H,W]
    """Load each camera clip once across a replica, delivering ordered pixels to every rank.

    Every replica rank must submit the same units. Clips are assigned round-robin in unit order.
    Broadcast clips arrive on the replica's communication device; ``keep_on_host`` returns them
    to CPU for callers that assemble raw camera pixels there. Without a partitioner, load locally.
    """
    clips: list[torch.Tensor | None] = [None] * len(units)

    def keep_clip(index: int, clip: torch.Tensor) -> None:  # clip: [3,T,H,W]
        clips[index] = clip.cpu() if keep_on_host else clip  # [3,T,H,W]

    if partitioner is None:
        run_units_locally(units, keep_clip)
    else:
        partitioner.run(units, on_collected=keep_clip, label=label)
    assert all(clip is not None for clip in clips), "every rank must receive every camera clip"
    return cast(list[torch.Tensor], clips)


def load_multiview_media_pixels(
    path: Path,
    *,
    target_h: int,
    target_w: int,
    max_frames: int,
    keep: str = "first",
    video_loader: Callable[..., torch.Tensor],
    image_loader: Callable[..., torch.Tensor],
    video_extensions: frozenset[str],
    image_extensions: frozenset[str],
) -> torch.Tensor:  # returns [3,T,H,W]
    suffix = path.suffix.lower()
    if suffix in video_extensions:
        frames_normalized = video_loader(
            path,
            target_h=target_h,
            target_w=target_w,
            max_frames=max_frames,
            keep=cast(Literal["first", "last"], keep),
        )  # [3,T,H,W]
        with torch_host_threads(host_threads_per_local_rank()):
            frames_uint8 = ((frames_normalized + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)  # [3,T,H,W]
        return frames_uint8
    if suffix not in image_extensions:
        raise ValueError(f"Unsupported multiview media extension: {path.suffix!r} ({path}).")
    image_uint8 = image_loader(path, target_h=target_h, target_w=target_w)  # [3,H,W]
    return image_uint8.unsqueeze(1)  # [3,1,H,W]


def pad_multiview_view_video(
    frames: torch.Tensor | None,
    *,
    num_frames: int,
    height: int,
    width: int,
) -> torch.Tensor:  # frames: [3,T,H,W] or None, returns [3,F,H,W]
    # Pad where the frames already are, so GPU-resident frames never round-trip through the host.
    device = frames.device if frames is not None else torch.device("cpu")
    video = torch.full((3, num_frames, height, width), 128, dtype=torch.uint8, device=device)  # [3,F,H,W]
    if frames is None:
        return video
    if (
        frames.dim() != 4
        or int(frames.shape[0]) != 3
        or int(frames.shape[2]) != height
        or int(frames.shape[3]) != width
    ):
        raise ValueError(
            "Expected multiview frames shape [3,T,H,W] matching the requested output size, "
            f"got {tuple(frames.shape)} for H={height}, W={width}."
        )
    t_fill = min(int(frames.shape[1]), num_frames)
    if t_fill <= 0:
        return video
    video[:, :t_fill] = frames[:, :t_fill]  # [3,t_fill,H,W]
    if t_fill < num_frames:
        video[:, t_fill:] = video[:, t_fill - 1 : t_fill].expand(
            -1,
            num_frames - t_fill,
            -1,
            -1,
        )  # [3,F-t_fill,H,W]
    return video


def build_camera_major_video(view_videos: list[torch.Tensor], *, device: Any) -> torch.Tensor:  # returns [1,3,V*F,H,W]
    if not view_videos:
        raise ValueError("Multiview inference requires at least one camera view.")
    camera_major_video = torch.cat(view_videos, dim=1).unsqueeze(0).to(device=device)  # [1,3,V*F,H,W]
    return camera_major_video


def normalize_multiview_control_weights(weights: list[float]) -> list[float]:
    """Return normalized per-control weights for the multiview transfer batch."""
    if not weights:
        raise ValueError("Multiview transfer inference requires an explicit transfer hint such as wsm={}.")
    if any(weight < 0 for weight in weights):
        raise ValueError(f"control_weights must all be non-negative, got {weights}.")
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError(f"control_weights must have a positive sum, got {weights}.")
    return [weight / total_weight for weight in weights]


def slice_camera_major_frames(
    clip: torch.Tensor,  # [C,V*T,H,W] or [B,C,V*T,H,W]
    n_views: int,
    start: int,
    length: int,
    stride: int = 1,
) -> torch.Tensor:  # [C,V*length,H,W] or [B,C,V*length,H,W]
    """Trim the same temporal window from every camera-major view slice.

    ``stride`` keeps every ``stride``-th frame from ``start``, so ``length`` counts the frames kept:
    ``start, start + stride, ..., start + (length - 1) * stride`` of each view.
    """
    if stride < 1:
        raise ValueError(f"stride must be positive, got {stride}")
    *leading, total_frames, height, width = clip.shape
    frames_per_view = total_frames // n_views
    clip = clip.reshape(*leading, n_views, frames_per_view, height, width)  # [...,V,T,H,W]
    stop = start + (length - 1) * stride + 1 if length > 0 else start
    clip = clip[..., start:stop:stride, :, :]  # [...,V,length,H,W]
    return clip.reshape(*leading, n_views * length, height, width)  # [...,V*length,H,W]


def slice_multiview_view_frames(
    frames: torch.Tensor,
    *,
    start_frame: int,
    end_frame: int,
) -> torch.Tensor:  # frames: [3,T,H,W], returns [3,T_slice,H,W]
    if start_frame < 0 or end_frame <= start_frame:
        raise ValueError(f"Invalid multiview frame slice [{start_frame}, {end_frame}).")
    total_frames = int(frames.shape[1])
    if start_frame >= total_frames:
        raise ValueError(
            f"Caption frame_range starts at frame {start_frame}, but the multiview media has only {total_frames} frames."
        )
    clipped_end_frame = min(end_frame, total_frames)
    return frames[:, start_frame:clipped_end_frame]  # [3,T_slice,H,W]


def generated_multiview_condition_frames(
    view_videos: list[torch.Tensor],
    *,
    num_condition_frames: int,
) -> list[torch.Tensor | None]:  # view_videos: list[[3,F,H,W]], returns list[[3,F_cond,H,W]]
    """Convert decoded generated pixels in [0, 1] into uint8 feedback condition frames."""
    if num_condition_frames <= 0:
        return [None for _ in view_videos]
    condition_frames: list[torch.Tensor | None] = []
    for view_video in view_videos:
        tail = view_video[:, -num_condition_frames:]  # [3,F_cond,H,W]
        condition = (tail * 255.0).round().clamp(0, 255).to(torch.uint8)  # [3,F_cond,H,W], [0,1] -> uint8
        condition_frames.append(condition)
    return condition_frames
