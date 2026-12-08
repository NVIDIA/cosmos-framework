#!/usr/bin/env python3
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

"""Reconstruct videos and save side-by-side visualization (original | reconstruction).

Usage:
    # From S3 directory (downloads videos first):
    torchrun --nproc_per_node=1 -m cosmos_framework.tools.tokenizer.visual.visualize_video_recon \
        --config projects/cosmos3/tokenizer/uniae/configs/experiment/uniae_s1_siglip2_so400m_singledec_l48_video_32node_gcp.py \
        --checkpoint /path/to/tokenizer-checkpoint.pt \
        --video_dir /path/to/evaluation/videos/ \
        --output_dir /path/to/the internal repository-cache/video_vis/ \
        --fps 16 \
        --short_size 480 \
        --output_mode recon_only
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger as logging
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../../../.."))

from cosmos_framework.runtime.io.tokenizer.uniae_paths import (  # noqa: I001 - preserve source import order
    configure_hf_cache_env,
    resolve_repo_root,
    resolve_tokenbench_cache_root,
)
from cosmos_framework.data.decoders.torchcodec_video import decode_frames_nhwc_uint8, probe_video


def setup_environment(user: str | None = None) -> None:
    configure_hf_cache_env(user)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video reconstruction visualization")
    parser.add_argument("--config", type=str, required=True, help="Experiment config path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path (local or s3://)")
    parser.add_argument("--video_dir", type=str, required=True, help="Video directory (local path or s3:// URL)")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for rendered videos")
    parser.add_argument("--max_videos", type=int, default=None, help="Max videos to process")
    parser.add_argument(
        "--short_size",
        type=int,
        default=480,
        help=(
            "Resize the input video by short side with the tokenizer preprocessing path before reconstruction. "
            "The result is then spatially padded to a multiple of 16."
        ),
    )
    parser.add_argument(
        "--downsample_strategy",
        type=str,
        default=None,
        choices=["single_pass", "multi_stage"],
        help=(
            "Spatial downsampling strategy for tokenizer preprocessing. "
            "Defaults to the video_rec config value when available, otherwise multi_stage."
        ),
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=16,
        help="Output video FPS. The source video is also resampled to this FPS before reconstruction.",
    )
    parser.add_argument(
        "--output_mode",
        type=str,
        default="side_by_side",
        choices=["side_by_side", "recon_only"],
        help="Render side-by-side comparison or only the reconstruction video.",
    )
    parser.add_argument("--precision", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--use_ema", action="store_true", help="Use EMA weights")
    parser.add_argument("--discrete", action="store_true", help="Visualize discrete decoder (instead of VAE)")
    parser.add_argument("--user", type=str, default=None)
    parser.add_argument("--s3_credential", type=str, default=None)
    return parser.parse_args()


def download_s3_videos(
    s3_dir: str,
    local_dir: str,
    credential_path: str | None = None,
    max_videos: int | None = None,
) -> list[str]:
    """Download MP4 videos from S3 directory to local cache."""
    import boto3

    if credential_path is None:
        credential_path = os.path.join(resolve_repo_root(), "credentials", "gcp_training.secret")

    with open(credential_path, "r") as f:
        creds = json.load(f)

    client = boto3.client(
        "s3",
        endpoint_url=creds.get("endpoint_url"),
        aws_access_key_id=creds.get("aws_access_key_id"),
        aws_secret_access_key=creds.get("aws_secret_access_key"),
    )

    # Parse bucket and prefix from s3:// URL
    path = s3_dir.replace("s3://", "")
    bucket, prefix = path.split("/", 1)
    if not prefix.endswith("/"):
        prefix += "/"

    # List objects
    logging.info(f"Listing videos in s3://{bucket}/{prefix}")
    response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
    video_keys = [obj["Key"] for obj in response.get("Contents", []) if obj["Key"].endswith(".mp4")]

    if max_videos is not None:
        video_keys = video_keys[:max_videos]

    logging.info(f"Found {len(video_keys)} videos")

    os.makedirs(local_dir, exist_ok=True)
    local_paths = []
    for key in tqdm(video_keys, desc="Downloading videos"):
        filename = os.path.basename(key)
        local_path = os.path.join(local_dir, filename)
        if not os.path.exists(local_path):
            client.download_file(bucket, key, local_path)
        local_paths.append(local_path)

    return sorted(local_paths)


def compute_resampled_frame_indices(total_frames: int, input_fps: float, target_fps: int) -> list[int]:
    """Return frame indices for FPS resampling over the full video timeline."""
    if total_frames <= 0:
        raise ValueError(f"Expected positive total_frames, got {total_frames}")
    if target_fps <= 0:
        raise ValueError(f"Expected positive target_fps, got {target_fps}")

    if not np.isfinite(input_fps) or input_fps <= 0:
        return list(range(total_frames))

    if abs(float(target_fps) - float(input_fps)) < 1e-6:
        return list(range(total_frames))

    resampled_frame_count = max(1, int(round(total_frames * float(target_fps) / float(input_fps))))
    source_positions = np.arange(resampled_frame_count, dtype=np.float64) * (float(input_fps) / float(target_fps))
    frame_indices = np.clip(np.round(source_positions).astype(np.int64), 0, total_frames - 1)

    return frame_indices.tolist()


def load_video_as_tensor(video_path: str, target_fps: int) -> torch.Tensor:
    """Load video file, resample to target FPS, and return (T, H, W, C) uint8."""
    metadata = probe_video(video_path)
    total_frames = metadata.num_frames
    input_fps = metadata.average_fps
    frame_indices = compute_resampled_frame_indices(
        total_frames=total_frames,
        input_fps=input_fps,
        target_fps=target_fps,
    )
    frames, _ = decode_frames_nhwc_uint8(video_path, frame_indices)  # [T,H,W,C]
    return torch.from_numpy(frames)  # [T,H,W,C]


def resize_video_for_tokenizer_comparison(
    video_tensor: torch.Tensor,
    short_size: int,
    downsample_strategy: str = "single_pass",
    spatial_align: int = 16,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Resize with tokenizer preprocessing semantics, then pad to alignment."""
    if video_tensor.ndim != 4:
        raise ValueError(f"Expected video tensor with shape (T, H, W, C), got {tuple(video_tensor.shape)}")
    if short_size <= 0:
        raise ValueError(f"short_size must be positive, got {short_size}")

    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import _resize_spatial_tensor

    height, width = video_tensor.shape[1:3]
    if height <= width:
        target_height = short_size
        target_width = int(width * short_size / height + 0.5)
        target_width = target_width if target_width % 2 == 0 else target_width + 1
    else:
        target_height = int(height * short_size / width + 0.5)
        target_width = short_size
        target_height = target_height if target_height % 2 == 0 else target_height + 1

    resized_video = _resize_spatial_tensor(
        image=video_tensor.permute(0, 3, 1, 2),
        target_size=(target_height, target_width),
        downsample_strategy=downsample_strategy,
    )
    resized_video = resized_video.round().clamp(0.0, 255.0).to(dtype=video_tensor.dtype)

    height_to_pad = (spatial_align - target_height % spatial_align) if target_height % spatial_align != 0 else 0
    width_to_pad = (spatial_align - target_width % spatial_align) if target_width % spatial_align != 0 else 0
    padded_video = F.pad(
        resized_video,
        (
            width_to_pad >> 1,
            width_to_pad - (width_to_pad >> 1),
            height_to_pad >> 1,
            height_to_pad - (height_to_pad >> 1),
        ),
        mode="constant",
        value=0.0,
    )
    output_tensor = padded_video.permute(0, 2, 3, 1).contiguous()
    output_height, output_width = int(output_tensor.shape[1]), int(output_tensor.shape[2])
    return output_tensor, (output_height, output_width)


def _config_get(config: Any, *path: str) -> Any:
    """Safely traverse dict-like or attribute-based configs."""
    current = config
    for key in path:
        if current is None:
            return None
        if isinstance(current, dict):
            current = current.get(key)
            continue
        if hasattr(current, key):
            current = getattr(current, key)
            continue
        try:
            current = current[key]
        except Exception:
            return None
    return current


def resolve_video_downsample_strategy(config: Any) -> str:
    """Read the video_rec downsample strategy from config when available."""
    strategy = _config_get(config, "dataloader", "train", "video_rec_p16", "sparse_config", "downsample_strategy")
    if isinstance(strategy, str):
        return strategy
    return "multi_stage"


def save_video_mp4(frames: np.ndarray, output_path: str, fps: int = 24) -> None:
    """Save numpy video (T, H, W, C) uint8 as MP4 using a playback-friendly codec."""
    import shutil
    import subprocess

    h, w = frames.shape[1], frames.shape[2]

    # Prefer a standards-friendly H.264 export so common players do not mangle the side-by-side output.
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "10",
            "-preset",
            "slow",
            "-movflags",
            "+faststart",
            output_path,
        ]
        proc = subprocess.run(
            cmd,
            input=frames.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode == 0:
            return

    # Fallback: imageio
    try:
        import imageio

        imageio.mimwrite(output_path, frames, fps=fps, codec="libx264", quality=10)
    except ImportError:
        raise RuntimeError("Neither ffmpeg nor imageio available for video saving")


@torch.no_grad()
def reconstruct_video(
    model: Any, video_tensor: torch.Tensor, args: argparse.Namespace
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct a video through the model.

    Args:
        model: The tokenizer model.
        video_tensor: (T, H, W, C) in [0, 255] uint8.
        args: Command line args.

    Returns:
        Tuple of (original, reconstruction) tensors, each (T, C, H, W) in [0, 1].
    """
    from cosmos_framework.configs.base.experiment.tokenizer.visual.base.data import VIDEO_PATCH_SIZE  # noqa: I001 - preserve source import order
    from cosmos_framework.data.tokenizer.visual.sparse_preprocessors import process_image
    from cosmos_framework.model.tokenizer.visual.uniae.models.modules.sparse_tensor import SparseTensor
    from cosmos_framework.model.tokenizer.visual.uniae.models.sparse_autoencoder import (
        DiagonalGaussianDistribution,
    )
    from cosmos_framework.data.tokenizer.visual.model_batch import crop_tensors_to_match
    from cosmos_framework.model.tokenizer.visual.uniae.sparse_conversion import sparse_to_img_list

    device = next(model.network.parameters()).device
    dtype = torch.bfloat16 if args.precision == "bfloat16" else torch.float32
    if args.precision == "float16":
        dtype = torch.float16

    patch_size = tuple(VIDEO_PATCH_SIZE)
    video_tensor, resized_shape = resize_video_for_tokenizer_comparison(
        video_tensor,
        short_size=args.short_size,
        downsample_strategy=args.downsample_strategy,
    )
    min_res = resized_shape
    max_res = resized_shape

    # Convert video to sparse tensor
    feats, coords = process_image(
        video_tensor,
        patch_size,
        min_resolution=min_res,
        max_resolution=max_res,
        square_image_length=None,
        size_factor=16,
        random_crop=False,
        random_time=0,
        patch_sample_ratio=1.0,
        padding_type="zero",
        temporal_padding_to=patch_size[0],
        random_resolution=False,
    )

    # Add batch index (0) as first column of coords for SparseTensor
    batch_idx = torch.zeros(coords.shape[0], 1, dtype=coords.dtype)
    coords = torch.cat([batch_idx, coords], dim=1)  # (N, 5): [batch, t, h, w, z]

    coords = coords.to(device).int()
    vis_feats = feats.to(device=device, dtype=torch.float32)
    model_feats = vis_feats.to(dtype=dtype)

    x_vis = SparseTensor(feats=vis_feats, coords=coords)
    x = SparseTensor(feats=model_feats, coords=coords)

    # Encode
    z, _, _ = model.network.encode(x, normalize=True)

    # Handle CLS token
    if x.has_cls_token():
        _, x = x.extract_first_token()

    # Decode
    posterior = DiagonalGaussianDistribution(z)
    latent = z.replace(posterior.mode())

    use_dual_latent = getattr(model.network, "use_dual_latent", False)

    if getattr(model.network, "use_quantizer", False):
        quantizer = model.network.quantizer
        quantizer_dim = getattr(model.network, "quantizer_feature_dim", 32)
        quantized, _, _ = quantizer(z.feats[:, :quantizer_dim])

        if use_dual_latent and args.discrete:
            # Discrete decoder reconstruction
            discrete_latent = z.replace(quantized)
            rec = model.network.decode(discrete_latent, training=False, discrete_decoder=True).sample
        elif use_dual_latent:
            # VAE decoder reconstruction
            rec = model.network.decode(latent, training=False).sample
        else:
            # Single decoder with quantized latent
            latent = latent.replace(quantized)
            rec = model.network.decode(latent, training=False).sample
    else:
        rec = model.network.decode(latent, training=False).sample

    # Convert to image lists
    orig_list = sparse_to_img_list(x_vis, patch_size, task_type="video_rec")
    rec_list = sparse_to_img_list(rec, patch_size, task_type="video_rec")
    rec_list = crop_tensors_to_match(rec_list, orig_list)

    # Get first (and only) batch element: (T, C, H, W) in [-1, 1]
    orig = orig_list[0]
    recon = rec_list[0]

    # Normalize to [0, 1]
    orig = (orig.clamp(-1.0, 1.0).float() + 1.0) / 2.0
    recon = (recon.clamp(-1.0, 1.0).float() + 1.0) / 2.0

    return orig, recon


def make_side_by_side(orig: torch.Tensor, recon: torch.Tensor) -> np.ndarray:
    """Create side-by-side video: [original | reconstruction].

    Args:
        orig: (T, C, H, W) in [0, 1].
        recon: (T, C, H, W) in [0, 1].

    Returns:
        numpy array (T, H, W*2, C) in [0, 255] uint8.
    """
    # Concatenate horizontally along width
    combined = torch.cat([orig, recon], dim=-1)  # (T, C, H, W*2)

    # Convert to numpy uint8: (T, C, H, W*2) -> (T, H, W*2, C)
    combined = combined.permute(0, 2, 3, 1).cpu().numpy()
    combined = np.rint(combined * 255.0).clip(0, 255).astype(np.uint8)

    return combined


def video_tensor_to_uint8(video: torch.Tensor) -> np.ndarray:
    """Convert a normalized video tensor (T, C, H, W) in [0, 1] to uint8 frames."""
    frames = video.permute(0, 2, 3, 1).cpu().numpy()
    return np.rint(frames * 255.0).clip(0, 255).astype(np.uint8)


def main() -> None:
    args = parse_args()
    setup_environment(args.user)

    # Load model
    from cosmos_framework.evaluation.tokenizer.model_runners import load_uniae_model

    device = torch.device("cuda")
    model, config = load_uniae_model(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        use_ema=args.use_ema,
        precision=args.precision,
        device=device,
        s3_credential=args.s3_credential,
    )
    if args.downsample_strategy is None:
        args.downsample_strategy = resolve_video_downsample_strategy(config)
    logging.info(f"Using downsample_strategy={args.downsample_strategy}")

    # Get video paths
    if args.video_dir.startswith("s3://"):
        cache_dir = str(resolve_tokenbench_cache_root(args.user))
        video_paths = download_s3_videos(
            args.video_dir,
            cache_dir,
            credential_path=args.s3_credential,
            max_videos=args.max_videos,
        )
    else:
        video_paths = sorted(glob.glob(os.path.join(args.video_dir, "*.mp4")))
        if args.max_videos is not None:
            video_paths = video_paths[: args.max_videos]

    # Append date and checkpoint info to output dir
    from datetime import datetime

    ckpt_stem = os.path.splitext(os.path.basename(args.checkpoint))[0]
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir = os.path.join(args.output_dir, f"{date_str}_{ckpt_stem}")

    logging.info(f"Processing {len(video_paths)} videos")
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each video
    saved = 0
    skipped = 0
    for video_path in tqdm(video_paths, desc="Reconstructing"):
        video_name = os.path.splitext(os.path.basename(video_path))[0]

        try:
            # Load video
            video_tensor = load_video_as_tensor(video_path, args.fps)
            logging.info(f"  {video_name}: {video_tensor.shape} ({video_tensor.shape[0]} frames)")

            # Reconstruct
            orig, recon = reconstruct_video(model, video_tensor, args)

            suffix = "_discrete" if args.discrete else "_vae"
            if args.output_mode == "side_by_side":
                rendered_video = make_side_by_side(orig, recon)
                output_name = f"{video_name}{suffix}_sidebyside.mp4"
            else:
                rendered_video = video_tensor_to_uint8(recon)
                output_name = f"{video_name}{suffix}_recon.mp4"

            output_path = os.path.join(args.output_dir, output_name)
            save_video_mp4(rendered_video, output_path, fps=args.fps)
            logging.info(f"  Saved: {output_path}")
            saved += 1
        except Exception as e:
            logging.warning(f"  Skipping {video_name}: {e}")
            skipped += 1

    logging.info(f"Done! {saved} videos saved, {skipped} skipped. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
