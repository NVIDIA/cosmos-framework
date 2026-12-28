# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The inference KPI dumps read back with the fixed-clip scorer's own readers (``score_dit_radar``)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cosmos_framework.inference.pipelines.joint_sensor_transfer import (
    JointCamLidarRadarGenerationOutput,
    JointCamRadarGenerationOutput,
)
from cosmos_framework.inference.postprocessing import sensor_kpi_dumps
from cosmos_framework.inference.postprocessing.radar_bench_clips import ReferenceScans
from cosmos_framework.inference.preprocessing import joint_sensor_requests as joint
from cosmos_framework.tools.tokenizer.radar.score_dit_radar import dense, rows_by_role

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

T, HH, WW = 4, 6, 5


def _radar_clip(seed: int) -> torch.Tensor:  # [6,T,H,W], mask channel binary
    generator = torch.Generator().manual_seed(seed)
    clip = torch.randn(6, T, HH, WW, generator=generator)
    clip[5] = (torch.rand(T, HH, WW, generator=generator) > 0.7).float()
    return clip


@pytest.mark.parametrize("tri_sensor", [False, True], ids=["camera-radar", "camera-lidar-radar"])
@pytest.mark.parametrize("measured", [False, True], ids=["grid-timed", "measured-times"])
def test_the_radar_dump_reads_back_with_the_scorers_roles_and_dense_rows(
    tmp_path: Path, monkeypatch: Any, measured: bool, tri_sensor: bool
) -> None:
    real, control, generated, clean = (_radar_clip(seed) for seed in range(4))
    monkeypatch.setattr(
        sensor_kpi_dumps,
        "load_reference_scans",
        lambda path, ids: ReferenceScans(
            grids=[real[:, t].numpy() for t in range(T)],
            doppler_ambiguity=np.full(T, 21.0),
            ego_speed_mps=np.arange(T, dtype=np.float64),
            scan_files=[f"{t}.npz" for t in range(T)],
        ),
    )
    encoded: dict[str, Any] = {}

    def encode_radar(state: torch.Tensor, doppler_ambiguity: torch.Tensor, role: str) -> torch.Tensor:
        encoded.update(state=state, a=doppler_ambiguity, role=role)
        return torch.full((1, 4, T, 2, 2), 0.25)  # [1,C,T,h,w] clean latent

    pipeline = SimpleNamespace(
        device="cpu",
        encode_radar=encode_radar,
        decode_radar=lambda latent: clean.unsqueeze(0),
        decoded_radar_ambiguity=lambda decoded: torch.full((1, T), 20.5),
        _require_radar_tokenizer=lambda: SimpleNamespace(
            latent_stats=lambda role: (torch.zeros(1, 4), torch.ones(1, 4))
        ),
    )
    sample = SimpleNamespace(
        name="clipA",
        guidance=3.0,
        radar=SimpleNamespace(
            control_path="s3://bucket/radar/front_radar_ars620.tar", write_kpi_dump=True, rig_path=None
        ),
        multiview=SimpleNamespace(camera_given=True),
    )
    fields: dict[str, Any] = dict(
        prompt="",
        output_video=torch.zeros(1),
        output_radar=generated.unsqueeze(0),
        control_video=torch.zeros(1),
        control_radar=control.unsqueeze(0),
        fps=30.0,
        radar_fps=20.0,
        original_hw=(8, 8),
        sample_n_views=1,
        num_video_frames_per_view=7,
        radar_frame_ids=torch.tensor([0, 2, 3, 5]),
        doppler_ambiguity=None,
        radar_latent=torch.full((1, 4, T, 2, 2), -0.5),
        generated_a_hat=torch.full((T,), 19.0),
        radar_scan_seconds=torch.tensor([0.0125, 0.0667, 0.1, 0.1667]) if measured else None,
    )
    output: Any = (
        JointCamLidarRadarGenerationOutput(
            output_lidar=torch.zeros(1), control_lidar=torch.zeros(1), lidar_fps=10.0, lidar_frame_ids=None, **fields
        ).as_cam_radar()
        if tri_sensor
        else JointCamRadarGenerationOutput(**fields)
    )
    entries, files = sensor_kpi_dumps.save_radar_kpi_dump(sample, output, pipeline=pipeline, output_dir=tmp_path)
    (path,) = files
    assert path == tmp_path / "Iter000000000" / "clipA_ReplicateID0000_Sample_Iter000000000_radar_kpi.npz"
    assert entries == {"radar_kpi_dump": str(path)}
    # The tokenizer ceiling encodes the measured scans with their true A as the radar target.
    torch.testing.assert_close(encoded["state"][0], real)
    assert encoded["role"] == "radar" and torch.equal(encoded["a"], torch.full((T,), 21.0))
    npz = np.load(path)
    roles = rows_by_role([str(label) for label in npz["labels"]])
    assert roles == {"control": [0], "real": [1], "clean": [2], "generated": [3]}
    assert (
        tuple(npz["shape"]) == (T, HH, WW) and str(npz["key"]) == "clipA"
    )  # a generic archive name: the sample name keys the clip
    assert list(npz["radar_frame_indices"]) == [0, 2, 3, 5] and list(npz["radar_ego_speed"]) == [0, 1, 2, 3]
    assert list(npz["true_a"]) == [21.0] * T and list(npz["condition_frames"]) == []
    assert list(npz["clean_a_hat"]) == [20.5] * T and list(npz["generated0_a_hat"]) == [19.0] * T
    # The front's measured scan times, one per scan id, as the sampler's dump writes them; absent for grid timing.
    if measured:
        assert npz["radar_scan_seconds"].dtype == np.float32 and npz["radar_scan_seconds"].shape == (T,)
        np.testing.assert_array_equal(npz["radar_scan_seconds"], fields["radar_scan_seconds"].numpy())
    else:
        assert "radar_scan_seconds" not in npz.files
    # The latents the scorer re-decodes at its calibrated cutoff, in the sampler's keys and layout.
    assert npz["latent_clean"].dtype == np.float16 and npz["latent_clean"].shape == (4, T, 2, 2)
    assert float(npz["latent_clean"].max()) == 0.25 and float(npz["latent_generated0"].min()) == -0.5
    assert list(npz["latent_raw_mean"]) == [0.0] * 4 and list(npz["latent_raw_std"]) == [1.0] * 4
    for row, clip in enumerate((control, real, clean, generated)):
        expected = clip.clone()
        expected[:5] = expected[:5].half().float() * expected[5]  # float16 storage, empty cells zero
        np.testing.assert_array_equal(dense(npz, row, npz["shape"]), expected.numpy())


def test_no_dump_unless_requested(tmp_path: Path) -> None:
    sample = SimpleNamespace(name="x", radar=SimpleNamespace(write_kpi_dump=False), lidar=None)
    assert sensor_kpi_dumps.save_radar_kpi_dump(sample, None, pipeline=None, output_dir=tmp_path) == ({}, [])  # type: ignore[arg-type]
    assert sensor_kpi_dumps.save_lidar_kpi_dump(sample, None, pipeline=None, output_dir=tmp_path) == ({}, [])  # type: ignore[arg-type]
    assert not list(tmp_path.iterdir())


def test_the_lidar_payload_keeps_the_samplers_row_order() -> None:
    real, clean, generated = (torch.full((3, 2, 4, 6), float(i)) for i in range(3))
    payload = sensor_kpi_dumps.lidar_kpi_payload(
        real=real, clean=clean, generated=generated.unsqueeze(0), guidance=1.0, condition_frames=[], key="k", url="u"
    )
    assert list(payload["labels"]) == ["real LiDAR", "decoded clean tokens", "generated LiDAR (guidance 1.0)"]
    for index in range(3):
        assert payload[f"rows_{index}"].dtype == np.float16 and payload[f"rows_{index}"].shape == (3, 2, 4, 6)
        assert float(payload[f"rows_{index}"].max()) == index


def test_the_clip_key_is_the_archive_stem_only_when_it_is_a_mads_clip_key() -> None:
    key = "00000000-0000-4000-8000-000000000001_4692706802_4702706802"
    assert sensor_kpi_dumps.clip_key_of(f"/x/{key}.tar", "other") == key
    assert sensor_kpi_dumps.clip_key_of("/x/front_radar_ars620.tar", f"{key}__camgen") == key


def test_the_rangemap_clip_key_is_read_from_the_tar_members(tmp_path: Path) -> None:
    import io
    import tarfile

    key = "00000000-0000-4000-8000-000000000001_4692706802_4702706802"
    path = tmp_path / "lidar_rangemap.tar"
    with tarfile.open(path, "w") as tar:
        for name in (f"{key}.000000.lidar_range.npz", f"{key}.000003.lidar_range.npz"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    assert joint.rangemap_clip_key(str(path)) == key
    assert joint.rangemap_clip_key(str(tmp_path / "missing.tar")) is None
