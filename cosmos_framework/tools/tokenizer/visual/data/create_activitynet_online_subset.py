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

"""Create the fixed 50-video ActivityNet online-validation subset.

The online tokenizer probe should be cheap to start but still expose temporal
boundary dips. This script turns the long ActivityNet benchmark source into a
small deterministic preclipped dataset:

- sorted-prefix selection, matching the existing ActivityNet evaluator
- 50 clips by default
- 400 frames per clip, starting at source frame 100
- shortest side resized to 480 and dimensions aligned to 16
- manifest-backed output under ``activitynet_online_400f_v1/``
"""

from __future__ import annotations  # noqa: I001

import argparse
import json
import os
from pathlib import Path
from typing import Any

import boto3
import torch
import torch.nn.functional as F
from torchcodec.encoders import VideoEncoder

from cosmos_framework.evaluation.tokenizer.visual.offline import (
    ACTIVITYNET_BUCKET,
    ACTIVITYNET_CREDENTIALS,
    ACTIVITYNET_ONLINE_PREFIX,
    ACTIVITYNET_PREFIX,
    list_activitynet_video_keys,
    select_activitynet_eval_keys,
)
from cosmos_framework.evaluation.tokenizer.visual.offline.activitynet import (
    _activitynet_local_video_path,
)
from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video


def _load_s3_client(credential_path: str) -> Any:
    """Return an S3-compatible client for benchmark buckets."""
    with open(credential_path, encoding="utf-8") as f:
        creds = json.load(f)
    return boto3.client("s3", **creds)


def _resize_frames(frames: torch.Tensor, target_short_side: int, size_factor: int) -> torch.Tensor:
    """Resize uint8 frames to a target short side and aligned dimensions."""
    _, height, width, _ = frames.shape
    if height <= width:
        new_height = target_short_side
        new_width = max(size_factor, round(width * target_short_side / height / size_factor) * size_factor)
    else:
        new_width = target_short_side
        new_height = max(size_factor, round(height * target_short_side / width / size_factor) * size_factor)
    frames_chw = frames.permute(0, 3, 1, 2).float()  # [T,C,H,W]
    frames_chw = F.interpolate(frames_chw, size=(new_height, new_width), mode="bilinear", align_corners=False)
    return frames_chw.permute(0, 2, 3, 1).clamp(0, 255).byte()  # [T,H,W,C]


def _resolve_source_path(source_cache_dir: str | None, source_key: str) -> str | None:
    """Return the local source path when the long ActivityNet cache is present."""
    if source_cache_dir is None:
        return None
    local_path = _activitynet_local_video_path(source_cache_dir, source_key, ACTIVITYNET_PREFIX)
    return local_path if os.path.isfile(local_path) else None


def _write_clip(
    *,
    source_path: str,
    output_path: str,
    start_frame: int,
    num_frames: int,
    short_side: int,
    size_factor: int,
    output_fps: int,
) -> dict[str, int]:
    """Write one fixed-window resized clip and return its output shape metadata."""
    metadata = probe_video(source_path)
    total_frames = metadata.num_frames
    if total_frames < start_frame + num_frames:
        raise ValueError(
            f"Source {source_path} has {total_frames} frames, fewer than required {start_frame + num_frames}"
        )
    frame_indices = list(range(start_frame, start_frame + num_frames))
    frames_np, _ = decode_frames_nhwc_uint8(source_path, frame_indices)  # [T,H,W,C]
    frames = torch.from_numpy(frames_np)  # [T,H,W,C]
    frames = _resize_frames(frames, short_side, size_factor)  # [T,H,W,C]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    frames_tchw = frames.permute(0, 3, 1, 2).contiguous()  # [T,C,H,W]
    VideoEncoder(frames_tchw, frame_rate=float(output_fps)).to_file(output_path)
    return {
        "frames": int(frames.shape[0]),
        "height": int(frames.shape[1]),
        "width": int(frames.shape[2]),
        "source_total_frames": int(total_frames),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credential", default=ACTIVITYNET_CREDENTIALS, help="S3 credential JSON path.")
    parser.add_argument("--bucket", default=ACTIVITYNET_BUCKET, help="Destination/source bucket.")
    parser.add_argument("--source_prefix", default=ACTIVITYNET_PREFIX, help="Source long ActivityNet prefix.")
    parser.add_argument("--dest_prefix", default=ACTIVITYNET_ONLINE_PREFIX, help="Destination preclipped prefix.")
    parser.add_argument("--output_dir", default="/tmp/activitynet_online_400f_v1", help="Local output directory.")
    parser.add_argument(
        "--source_cache_dir", default="/tmp/activitynet_cache", help="Optional long-video source cache."
    )
    parser.add_argument("--num_videos", type=int, default=50, help="Number of deterministic clips to create.")
    parser.add_argument("--start_frame", type=int, default=100, help="Source start frame for every clip.")
    parser.add_argument("--num_frames", type=int, default=400, help="Frames per output clip.")
    parser.add_argument("--short_side", type=int, default=480, help="Output short side before 16-pixel alignment.")
    parser.add_argument("--size_factor", type=int, default=16, help="Spatial alignment factor.")
    parser.add_argument("--output_fps", type=int, default=16, help="FPS written to output MP4s.")
    parser.add_argument("--upload", action="store_true", help="Upload clips and manifest to the destination prefix.")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite local clips even when present.")
    return parser.parse_args()


def main() -> None:
    """Create the deterministic online ActivityNet subset."""
    args = parse_args()
    if args.num_videos <= 0:
        raise ValueError("--num_videos must be positive.")
    if args.num_frames <= 0:
        raise ValueError("--num_frames must be positive.")

    s3_client = _load_s3_client(args.credential)
    all_keys = list_activitynet_video_keys(s3_client, bucket=args.bucket, prefix=args.source_prefix)
    selected_keys = select_activitynet_eval_keys(all_keys, args.num_videos)
    output_root = Path(args.output_dir)
    video_dir = output_root / "videos"
    records: list[dict[str, Any]] = []

    for index, source_key in enumerate(selected_keys):
        source_path = _resolve_source_path(args.source_cache_dir, source_key)
        if source_path is None:
            raise FileNotFoundError(
                f"Missing local source for {source_key}; populate --source_cache_dir before creating clips."
            )

        source_stem = Path(source_key).stem
        output_filename = f"{index:04d}_{source_stem}_s{args.start_frame:04d}_f{args.num_frames:04d}.mp4"
        output_path = video_dir / output_filename
        if args.overwrite or not output_path.is_file():
            shape_info = _write_clip(
                source_path=source_path,
                output_path=str(output_path),
                start_frame=args.start_frame,
                num_frames=args.num_frames,
                short_side=args.short_side,
                size_factor=args.size_factor,
                output_fps=args.output_fps,
            )
        else:
            metadata = probe_video(str(output_path), include_dimensions=True)
            height, width = metadata.height, metadata.width
            if height is None or width is None:
                raise ValueError("Video metadata missing dimensions.")
            shape_info = {
                "frames": int(metadata.num_frames),
                "height": int(height),
                "width": int(width),
                "source_total_frames": -1,
            }

        dest_key = f"{args.dest_prefix.rstrip('/')}/videos/{output_filename}"
        record = {
            "index": index,
            "key": dest_key,
            "source_key": source_key,
            "source_start_frame": args.start_frame,
            "fps": args.output_fps,
            **shape_info,
        }
        records.append(record)
        print(
            f"[{index + 1}/{len(selected_keys)}] {dest_key} "
            f"frames={record['frames']} size={record['width']}x{record['height']}",
            flush=True,
        )

    manifest = {
        "dataset": "activitynet_online_400f_v1",
        "bucket": args.bucket,
        "source_prefix": args.source_prefix,
        "dest_prefix": args.dest_prefix,
        "num_videos": len(records),
        "frames_per_clip": args.num_frames,
        "source_start_frame": args.start_frame,
        "short_side": args.short_side,
        "size_factor": args.size_factor,
        "records": records,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}", flush=True)

    if args.upload:
        manifest_key = f"{args.dest_prefix.rstrip('/')}/manifest.json"
        for record in records:
            local_path = video_dir / Path(str(record["key"])).name
            s3_client.upload_file(str(local_path), args.bucket, str(record["key"]))
        s3_client.upload_file(str(manifest_path), args.bucket, manifest_key)
        print(f"Uploaded manifest: s3://{args.bucket}/{manifest_key}", flush=True)


if __name__ == "__main__":
    main()
