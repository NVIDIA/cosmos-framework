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

"""Provision private local fixtures for LiDAR tokenizer reconstruction tests."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

TOKENIZER_RUN = "transformer_vae_16x16x1_z128_kl_pts_mask_latet_mid3d_framedrop_20260609_213324"
# Published object-store layout (preferred for tests / visualization):
#   s3://bucket/lidar/tokenizer/{checkpoints/ckpt.pt,latent_stats.pt}
#   s3://bucket/lidar/data/{lidar,hdmap,metadata}/
# Local provisioning requires --checkpoint-root / --data-root or the env vars below.
LOCAL_ROOT = Path(__file__).resolve().parent / "test_data" / "local"


def _place(source: Path, destination: Path, *, materialize: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        destination.unlink()
    if materialize:
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve())


def _resolve_flat_tokenizer_root(root: Path) -> Path | None:
    ckpt = root / "checkpoints" / "ckpt.pt"
    stats = root / "latent_stats.pt"
    if ckpt.is_file() and stats.is_file():
        return root
    ema = root / "checkpoints" / "ckpt__ema_model.pt"
    if ema.is_file() and stats.is_file():
        return root
    return None


def _resolve_run_root(checkpoint_root: Path) -> Path | None:
    flat = _resolve_flat_tokenizer_root(checkpoint_root)
    if flat is not None:
        return flat
    candidates = (
        checkpoint_root / TOKENIZER_RUN,
        checkpoint_root / "video_lidar_tokenizer" / "transformer_vae_tokenizer" / TOKENIZER_RUN,
    )
    for candidate in candidates:
        if (candidate / "checkpoints" / "ckpt.pt").is_file() and (candidate / "latent_stats.pt").is_file():
            return candidate
        if (candidate / "checkpoints" / "ckpt__ema_model.pt").is_file() and (candidate / "latent_stats.pt").is_file():
            return candidate
    return None


def _resolve_first_run_root(checkpoint_roots: list[Path]) -> Path:
    tried: list[str] = []
    for root in checkpoint_roots:
        tried.append(str(root))
        found = _resolve_run_root(root)
        if found is not None:
            return found
    raise FileNotFoundError(
        "Could not locate ckpt.pt/ckpt__ema_model.pt and latent_stats.pt beneath "
        f"{tried}; expected flat lidar_tokenizer/ or run {TOKENIZER_RUN}"
    )


def _sample_tars(data_root: Path, count: int) -> list[Path]:
    lidar_root = data_root / "lidar"
    search_root = lidar_root if lidar_root.is_dir() else data_root
    samples = sorted(search_root.glob("*.tar"))
    if len(samples) < count:
        samples = sorted(path for path in search_root.glob("*/*.tar"))
    if len(samples) < count:
        raise FileNotFoundError(f"Requested {count} samples but found {len(samples)} tar files under {data_root}")
    return samples[:count]


def _sample_rangeview_prefixes(data_root: Path, count: int) -> list[str]:
    rangeview = data_root / "rangeview"
    search_root = rangeview if rangeview.is_dir() else data_root
    row_files = sorted(search_root.glob("*.lidar_row.npz"))
    if len(row_files) < count:
        raise FileNotFoundError(f"Requested {count} rangeview frames but found {len(row_files)} under {search_root}")
    return [path.name.removesuffix(".lidar_row.npz") for path in row_files[:count]]


def _resolve_data_root(data_roots: list[Path]) -> Path:
    for root in data_roots:
        if root.is_dir():
            return root
    raise FileNotFoundError(f"None of the LiDAR data roots exist: {data_roots}")


def provision(
    checkpoint_roots: list[Path],
    data_roots: list[Path],
    *,
    count: int,
    materialize: bool,
) -> None:
    """Provision the checkpoint pair and deterministic sample frames or tars."""
    run_root = _resolve_first_run_root(checkpoint_roots)
    ckpt = run_root / "checkpoints" / "ckpt.pt"
    if not ckpt.is_file():
        ckpt = run_root / "checkpoints" / "ckpt__ema_model.pt"
    _place(ckpt, LOCAL_ROOT / "ckpt.pt", materialize=materialize)
    _place(run_root / "latent_stats.pt", LOCAL_ROOT / "latent_stats.pt", materialize=materialize)

    data_root = _resolve_data_root(data_roots)
    sample_keys: list[str] = []
    rangeview = data_root / "rangeview"
    if rangeview.is_dir() and any(rangeview.glob("*.lidar_row.npz")):
        for prefix in _sample_rangeview_prefixes(data_root, count):
            sample_keys.append(prefix)
            for suffix in ("lidar_row.npz", "lidar_col.npz", "lidar_range.npz", "lidar_intensity.npz"):
                source = rangeview / f"{prefix}.{suffix}"
                if source.is_file():
                    _place(source, LOCAL_ROOT / "rangeview" / source.name, materialize=materialize)
    else:
        for source_tar in _sample_tars(data_root, count):
            key = source_tar.stem
            sample_keys.append(key)
            _place(source_tar, LOCAL_ROOT / "lidar" / source_tar.name, materialize=materialize)
            metadata = data_root / "metadata" / f"{key}.npz"
            if metadata.is_file():
                _place(metadata, LOCAL_ROOT / "metadata" / metadata.name, materialize=materialize)
    (LOCAL_ROOT / "samples.txt").write_text("".join(f"{key}\n" for key in sample_keys))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        action="append",
        default=None,
        help="Tokenizer root containing checkpoints/ckpt.pt and latent_stats.pt.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
        default=None,
        help="LiDAR data root containing rangeview/ or LidarGEN tars.",
    )
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--materialize", action="store_true", help="Copy files instead of creating local symlinks")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count < 1:
        raise ValueError("--count must be positive")
    env_ckpt = os.environ.get("LIDAR_TOKENIZER_CHECKPOINT_ROOT")
    env_data = os.environ.get("LIDAR_TOKENIZER_DATA_ROOT")
    if args.checkpoint_root:
        checkpoint_roots = [path.expanduser() for path in args.checkpoint_root]
    elif env_ckpt:
        checkpoint_roots = [Path(env_ckpt).expanduser()]
    else:
        raise SystemExit(
            "Provide --checkpoint-root or set LIDAR_TOKENIZER_CHECKPOINT_ROOT "
            "(prefer S3 assets for tests; this helper only copies local files)."
        )
    if args.data_root:
        data_roots = [path.expanduser() for path in args.data_root]
    elif env_data:
        data_roots = [Path(env_data).expanduser()]
    else:
        raise SystemExit(
            "Provide --data-root or set LIDAR_TOKENIZER_DATA_ROOT "
            "(prefer S3 assets for tests; this helper only copies local files)."
        )
    provision(
        checkpoint_roots,
        data_roots,
        count=args.count,
        materialize=args.materialize,
    )
    mode = "copied" if args.materialize else "linked"
    print(f"Provisioned {args.count} LiDAR samples and tokenizer artifacts ({mode}) under {LOCAL_ROOT}")


if __name__ == "__main__":
    main()
