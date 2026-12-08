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

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from cosmos_framework.configs.base.defaults.tokenizer_assets import (
    DEFAULT_CHECKPOINT,
    DEFAULT_LATENT_STATS,
)
from cosmos_framework.data.tokenizer.lidar.preprocessing import (
    TOKENIZER_SAMPLE_FRAMES,
    find_lidar_samples,
    load_lidar_sample,
    prepare_lidar_video,
    unnormalize_range_map,
)
from cosmos_framework.data.tokenizer.lidar.preprocessing_test import (
    LOCAL_TEST_DATA,
    _backend_args,
    _resolve_data_root,
)
from cosmos_framework.runtime.io.tokenizer.lidar_paths import (
    DEFAULT_CREDENTIAL_PATH,
    DEFAULT_DATA_ROOT,
    is_remote_uri,
    resolve_credential_path,
)

# The released checkpoint reconstructs this clip at ~0.007 normalized / ~0.32 m MAE.
# These bounds leave headroom for hardware nondeterminism while still catching a
# broken preprocessing chain (wrong resize, range constants, or frame ordering),
# which degrades the error by an order of magnitude.
MAX_NORMALIZED_RECON_MAE = 0.02
MAX_METRIC_RECON_MAE_METERS = 1.0


def _local_path_if_exists(path: str | Path) -> Path | None:
    candidate = Path(path)
    return candidate if candidate.exists() else None


def _resolve_reconstruction_assets() -> tuple[str, str, str] | None:
    """Resolve checkpoint, latent stats, and one LiDAR sample for GPU tests."""
    env_ckpt = os.environ.get("LIDAR_TOKENIZER_CKPT")
    env_stats = os.environ.get("LIDAR_TOKENIZER_LATENT_STATS")
    data_root = _resolve_data_root()
    if data_root is None:
        return None
    backend_args = _backend_args()
    samples = find_lidar_samples(data_root, backend_args=backend_args if is_remote_uri(data_root) else None)
    if not samples:
        return None

    checkpoint_pairs: list[tuple[str, str]] = []
    if env_ckpt and env_stats:
        checkpoint_pairs.append((env_ckpt, env_stats))
    if backend_args is not None:
        checkpoint_pairs.append((DEFAULT_CHECKPOINT, DEFAULT_LATENT_STATS))
    checkpoint_pairs.append((str(LOCAL_TEST_DATA / "ckpt.pt"), str(LOCAL_TEST_DATA / "latent_stats.pt")))
    if (DEFAULT_CHECKPOINT, DEFAULT_LATENT_STATS) not in checkpoint_pairs:
        checkpoint_pairs.append((DEFAULT_CHECKPOINT, DEFAULT_LATENT_STATS))

    for checkpoint, latent_stats in checkpoint_pairs:
        if is_remote_uri(checkpoint) and is_remote_uri(latent_stats):
            if backend_args is None:
                continue
            return checkpoint, latent_stats, samples[0]
        local_ckpt = _local_path_if_exists(checkpoint)
        local_stats = _local_path_if_exists(latent_stats)
        if local_ckpt is not None and local_stats is not None:
            return str(local_ckpt), str(local_stats), samples[0]
    return None


def _credential_path_for_uri(path: str) -> str | None:
    if not is_remote_uri(path):
        return None
    return resolve_credential_path()


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_checkpoint_reconstruction() -> None:
    """Load real checkpoint + LiDAR sample, encode/decode, assert recon MAE."""
    # Opt-out for hosts that see the assets but should not pull a multi-GB checkpoint.
    if os.getenv("SKIP_LIDAR_RECONSTRUCTION_TEST") == "1":
        pytest.skip("SKIP_LIDAR_RECONSTRUCTION_TEST=1")
    pytest.importorskip("natten")
    assets = _resolve_reconstruction_assets()
    if assets is None:
        pytest.skip(
            "LiDAR fixtures are absent; expected "
            f"{DEFAULT_CHECKPOINT}, {DEFAULT_LATENT_STATS}, {DEFAULT_DATA_ROOT} "
            f"(credential {DEFAULT_CREDENTIAL_PATH}) or provisioned test_data/local assets"
        )
    checkpoint, latent_stats, sample_path = assets
    backend_args = _backend_args() if is_remote_uri(sample_path) or is_remote_uri(checkpoint) else None
    if (is_remote_uri(checkpoint) or is_remote_uri(sample_path)) and backend_args is None:
        pytest.skip(f"S3 credentials missing; expected {DEFAULT_CREDENTIAL_PATH}")

    from cosmos_framework.runtime.manifests.lidar_tokenizer_v0 import LidarTokenizerV0Interface

    raw_frames = load_lidar_sample(sample_path, backend_args=backend_args)  # [8,128,3600]
    video = prepare_lidar_video(raw_frames).unsqueeze(0).cuda()  # [1,1,9,128,1024]
    num_frames = video.shape[2]
    assert num_frames == TOKENIZER_SAMPLE_FRAMES + 1
    tokenizer = LidarTokenizerV0Interface(
        checkpoint,
        latent_stats,
        object_store_credential_path_pretrained=_credential_path_for_uri(checkpoint),
        device="cuda",
        sample_posterior=False,
    )
    latent = tokenizer.encode(video)  # [1,128,T,8,64]
    repeated_latent = tokenizer.encode(video)  # [1,128,T,8,64]
    # `video` is in network space, so the normalized view is what compares against it;
    # `decode` reports the same clip in metres.
    normalized, validity = tokenizer.decode_normalized(latent, return_validity=True, apply_mask=False)
    reconstruction = tokenizer.decode(latent, apply_mask=False)  # [1,3,T,H,W] metric

    assert latent.shape == (1, 128, num_frames, 8, 64)
    assert normalized.shape == (1, 3, *video.shape[2:])
    assert reconstruction.shape == (1, 3, *video.shape[2:])
    assert validity is not None and validity.shape == video.shape
    assert torch.isfinite(latent).all()
    assert torch.isfinite(reconstruction).all()
    assert torch.all((validity >= 0) & (validity <= 1))
    torch.testing.assert_close(repeated_latent, latent, rtol=1e-5, atol=1e-5)
    # V0 predicts no intensity: the absent fill normalized, zero in metres.
    torch.testing.assert_close(normalized[:, 1], torch.full_like(normalized[:, 1], -1.0))
    torch.testing.assert_close(reconstruction[:, 1], torch.zeros_like(reconstruction[:, 1]))

    # Score only rays the encoder itself treats as real returns.
    threshold = tokenizer.model.mask_input_min_value + tokenizer.model.mask_input_eps
    input_valid = video > threshold  # [1,1,T,128,1024]
    assert input_valid.any(), "expected at least one valid lidar ray in the sample"
    range_recon = normalized[:, :1]
    normalized_mae = (range_recon - video).abs()[input_valid].mean().item()
    assert normalized_mae < MAX_NORMALIZED_RECON_MAE, f"normalized MAE={normalized_mae}"

    metric_input, _ = unnormalize_range_map(video, valid_mask=input_valid)  # [1,1,T,128,1024]
    metric_recon = reconstruction[:, :1]  # already metres, straight out of decode
    metric_mae = (metric_recon - metric_input).abs()[input_valid].mean().item()
    assert metric_mae < MAX_METRIC_RECON_MAE_METERS, f"metric MAE={metric_mae} m"

    print(
        f"reconstruction_error normalized_mae={normalized_mae:.6f} "
        f"metric_mae_m={metric_mae:.6f} frames={num_frames} "
        f"valid_rays={int(input_valid.sum().item())}"
    )
