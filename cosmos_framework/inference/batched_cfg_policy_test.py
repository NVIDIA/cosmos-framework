# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for the batched-CFG ``auto`` policy.

The measured sweeps below are the evidence for ``MAX_GEN_TOKENS_PER_GPU``. They
are deliberately kept as data so that changing the ceiling or the token
accounting fails here, against real speedups, rather than silently.

Speedup is the diffusion-time ratio sequential / batched, so values above 1.0
mean batched CFG is faster.
"""

from types import SimpleNamespace
from typing import NamedTuple

import pydantic
import pytest

from cosmos_framework.inference.batched_cfg_policy import (
    CALIBRATED_DEVICE_MARKERS,
    MAX_GEN_TOKENS_PER_GPU,
    BatchedCfgModeField,
    gen_tokens_per_gpu,
    resolve_batched_cfg,
)
from cosmos_framework.inference.preprocessing.batching import vision_token_count
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode

_SPATIAL_COMPRESSION_FACTOR = 16
_PATCH_SPATIAL = 2
_TEMPORAL_COMPRESSION_FACTOR = 4

_REGRESSION_BELOW = 0.99
_WIN_AT_OR_ABOVE = 1.10
_WORST_ENABLED_SPEEDUP = 0.97
"""Slowest measured cell the policy is allowed to enable (3% slower)."""

_DEVICE_NAMES = {"H100": "NVIDIA H100 80GB HBM3", "GB200": "NVIDIA GB200"}


class Cell(NamedTuple):
    device: str
    model: str
    workload: str
    width: int
    height: int
    num_frames: int
    cp_size: int
    speedup: float

    @property
    def label(self) -> str:
        return (
            f"{self.device}/{self.model}/{self.workload}/{self.width}x{self.height}x{self.num_frames}f/cp{self.cp_size}"
        )


# H100 80GB SXM, cosmos-framework, BF16, throughput preset (3 measured
# iterations per cell, so differences within +-2% are noise). T2I uses the 1:1
# image sizes, T2V the 16:9 video sizes at the default 189 frames. Policy/WAM cells
# run at guidance 1.0 and Super does not fit one 80 GB GPU, so neither appears.
_H100_T2I_SIZE = {"256": (336, 336), "480": (640, 640), "720": (960, 960)}
_H100_T2V_SIZE = {"256": (448, 256), "480": (832, 480), "720": (1280, 720)}
_H100_ROWS = (
    # (model, workload, resolution, num_gpus (== cp_size), speedup)
    ("Edge 2B", "T2I", "256", 1, 1.656),
    ("Edge 2B", "T2I", "480", 1, 1.636),
    ("Edge 2B", "T2I", "720", 1, 1.605),
    ("Edge 2B", "T2V", "256", 1, 1.067),
    ("Edge 2B", "T2V", "480", 1, 0.978),
    ("Edge 2B", "T2V", "720", 1, 0.946),
    ("Nano 8B", "T2I", "256", 1, 1.660),
    ("Nano 8B", "T2I", "480", 1, 1.537),
    ("Nano 8B", "T2I", "720", 1, 1.043),
    ("Nano 8B", "T2V", "256", 1, 0.997),
    ("Nano 8B", "T2V", "480", 1, 0.944),
    ("Nano 8B", "T2V", "720", 1, 0.944),
    ("Nano 8B", "T2I", "256", 8, 1.907),
    ("Nano 8B", "T2I", "480", 8, 1.902),
    ("Nano 8B", "T2I", "720", 8, 1.880),
    ("Nano 8B", "T2V", "256", 8, 1.717),
    ("Nano 8B", "T2V", "480", 8, 1.292),
    ("Nano 8B", "T2V", "720", 8, 1.021),
    ("Super 32B", "T2I", "256", 8, 1.978),
    ("Super 32B", "T2I", "480", 8, 1.987),
    ("Super 32B", "T2I", "720", 8, 1.958),
    ("Super 32B", "T2V", "256", 8, 1.838),
    ("Super 32B", "T2V", "480", 8, 1.223),
    ("Super 32B", "T2V", "720", 8, 1.023),
)

# GB200, BF16, torch.compile, diffusion cache off, 1 GPU.
_GB200_SIZE = {"256": (320, 192), "480": (832, 480), "720": (1280, 720)}
_GB200_ROWS = (
    # (workload, resolution, num_frames, (2B, 8B, 32B) speedups)
    ("T2I", "256", 1, (1.74, 1.77, 1.87)),
    ("WAM", "256", 17, (1.47, 1.56, 1.71)),
    ("T2I", "480", 1, (1.77, 1.72, 1.77)),
    ("T2V", "256", 25, (1.65, 1.73, 1.68)),
    ("T2I", "720", 1, (1.72, 1.74, 1.09)),
    ("WAM", "480", 17, (1.25, 1.31, 1.05)),
    ("T2V", "480", 25, (1.44, 1.02, 0.97)),
    ("WAM", "720", 17, (1.29, 1.29, 1.05)),
    ("T2V", "720", 25, (0.97, 0.96, 1.01)),
    ("I2V", "480", 189, (0.95, 0.99, 0.96)),
    ("I2V", "720", 189, (1.01, 1.00, 0.94)),
)


def _build_cells() -> list[Cell]:
    cells: list[Cell] = []
    for model, workload, resolution, gpus, speedup in _H100_ROWS:
        width, height = (_H100_T2I_SIZE if workload == "T2I" else _H100_T2V_SIZE)[resolution]
        num_frames = 1 if workload == "T2I" else 189
        cells.append(Cell("H100", model, workload, width, height, num_frames, gpus, speedup))
    for workload, resolution, num_frames, speedups in _GB200_ROWS:
        width, height = _GB200_SIZE[resolution]
        for model, speedup in zip(("Edge 2B", "Nano 8B", "Super 32B"), speedups, strict=True):
            cells.append(Cell("GB200", model, workload, width, height, num_frames, 1, speedup))
    return cells


CELLS = _build_cells()


def _vision_tokens(width: int, height: int, num_frames: int) -> int:
    """One sample's vision tokens, from the framework's own packing counter."""
    sample = SimpleNamespace(
        model_mode=ModelMode.TEXT2VIDEO,
        editing_instruction=None,
        num_frames=num_frames,
        vision_size=(width, height),
        vision_tokenizer_resolution=None,
        multiview=None,
    )
    return vision_token_count(
        sample,
        spatial_compression_factor=_SPATIAL_COMPRESSION_FACTOR,
        temporal_compression_factor=_TEMPORAL_COMPRESSION_FACTOR,
        patch_spatial=_PATCH_SPATIAL,
    )


def _tokens(cell: Cell) -> int:
    return gen_tokens_per_gpu(_vision_tokens(cell.width, cell.height, cell.num_frames), cell.cp_size)


def _auto_enabled(cell: Cell) -> bool:
    return resolve_batched_cfg(
        "auto",
        guidance=6.0,
        gen_tokens=_tokens(cell),
        device_name=_DEVICE_NAMES[cell.device],
    ).enabled


def _ids(cells: list[Cell]) -> list[str]:
    return [c.label for c in cells]


_REGRESSIONS = [c for c in CELLS if c.speedup < _REGRESSION_BELOW]
_WINS = [c for c in CELLS if c.speedup >= _WIN_AT_OR_ABOVE]


@pytest.mark.L0
@pytest.mark.CPU
def test_sweep_covers_both_calibrated_devices() -> None:
    assert len(CELLS) == 57
    assert sum(c.device == "H100" for c in CELLS) == 24
    assert sum(c.device == "GB200" for c in CELLS) == 33
    # Every device in the sweep is recognised by exactly one marker, and every marker is backed by data.
    swept_names = {_DEVICE_NAMES[c.device] for c in CELLS}
    assert all(sum(m in name for m in CALIBRATED_DEVICE_MARKERS) == 1 for name in swept_names)
    assert {m for m in CALIBRATED_DEVICE_MARKERS if any(m in name for name in swept_names)} == set(
        CALIBRATED_DEVICE_MARKERS
    )
    # The sweep must actually exercise both regimes the policy separates.
    assert _REGRESSIONS
    assert _WINS


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("cell", _WINS, ids=_ids(_WINS))
def test_policy_captures_every_measured_win(cell: Cell) -> None:
    assert _auto_enabled(cell), f"{cell.label}: {cell.speedup}x win at {_tokens(cell)} tokens/GPU was declined"


@pytest.mark.L0
@pytest.mark.CPU
def test_policy_never_enables_a_material_regression() -> None:
    enabled = [c for c in CELLS if _auto_enabled(c)]
    worst = min(c.speedup for c in enabled)
    assert worst >= _WORST_ENABLED_SPEEDUP, f"enabled a {worst}x cell"


@pytest.mark.L0
@pytest.mark.CPU
def test_the_only_enabled_regression_is_one_known_gb200_cell() -> None:
    enabled_regressions = [c for c in _REGRESSIONS if _auto_enabled(c)]
    assert [(c.device, c.model, c.workload, c.num_frames, c.speedup) for c in enabled_regressions] == [
        ("GB200", "Super 32B", "T2V", 25, 0.97)
    ]


@pytest.mark.L0
@pytest.mark.CPU
def test_ceiling_sits_on_a_plateau_of_ties() -> None:
    """Every measured cell between 5,000 and 6,000 tokens/GPU is a tie (within
    noise of 1.0x), so moving the ceiling anywhere in that range changes no win
    and no regression; it only flips cells that were never worth deciding."""
    assert MAX_GEN_TOKENS_PER_GPU == 5_000
    plateau = [c for c in CELLS if 5_000 < _tokens(c) <= 6_000]
    assert plateau
    assert all(_REGRESSION_BELOW <= c.speedup < _WIN_AT_OR_ABOVE for c in plateau)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("width", "height", "num_frames", "cp_size", "expected"),
    [
        # One 720p image: 22 x 40 patches.
        (1280, 720, 1, 1, 880),
        # 189-frame 256p video on one GPU: 112 tokens/frame x 48 latent frames.
        (448, 256, 189, 1, 5376),
        # 480p / 720p video under CP=8 (the H100 8-GPU cells).
        (832, 480, 189, 8, 2340),
        (1280, 720, 189, 8, 5280),
        # 25-frame 480p clip: 390 tokens/frame x 7 latent frames.
        (832, 480, 25, 1, 2730),
    ],
)
def test_measured_cells_token_counts(width: int, height: int, num_frames: int, cp_size: int, expected: int) -> None:
    assert gen_tokens_per_gpu(_vision_tokens(width, height, num_frames), cp_size) == expected


@pytest.mark.L0
@pytest.mark.CPU
def test_context_parallelism_counts_tokens_per_rank() -> None:
    """The same sample is declined on one GPU and enabled at CP=8 (H100 Nano T2V
    480p: ~1.0x vs 1.29x), so the count must be per rank, not per sample."""
    total = _vision_tokens(832, 480, 189)
    one_gpu = gen_tokens_per_gpu(total)
    cp8 = gen_tokens_per_gpu(total, 8)
    assert one_gpu > MAX_GEN_TOKENS_PER_GPU >= cp8
    assert cp8 == -(-one_gpu // 8)


@pytest.mark.L0
@pytest.mark.CPU
def test_a_mixed_batch_is_counted_by_its_summed_tokens() -> None:
    """A 60-token image, a 880-token image and a 4,400-token clip carry 5,340 tokens, not 3 x 60."""
    sizes = [(320, 192, 1), (1280, 720, 1), (1280, 720, 17)]
    total = sum(_vision_tokens(*size) for size in sizes)
    assert total == 60 + 880 + 4_400
    assert gen_tokens_per_gpu(total) == 5_340
    assert not resolve_batched_cfg(
        "auto", guidance=6.0, gen_tokens=gen_tokens_per_gpu(total), device_name=_DEVICE_NAMES["GB200"]
    ).enabled


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["auto", "on"])
def test_guidance_one_is_never_batched(mode: str) -> None:
    decision = resolve_batched_cfg(mode, guidance=1.0, gen_tokens=100, device_name=_DEVICE_NAMES["H100"])
    assert not decision.enabled
    assert "guidance" in decision.reason


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["auto", "on"])
def test_cfgp_takes_precedence(mode: str) -> None:
    decision = resolve_batched_cfg(
        mode, guidance=6.0, gen_tokens=100, cfgp_enabled=True, device_name=_DEVICE_NAMES["H100"]
    )
    assert not decision.enabled
    assert "CFG parallelism" in decision.reason


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("mode", ["auto", "on"])
def test_velocity_postprocess_blocks_batching(mode: str) -> None:
    decision = resolve_batched_cfg(
        mode, guidance=6.0, gen_tokens=100, has_velocity_postprocess=True, device_name=_DEVICE_NAMES["H100"]
    )
    assert not decision.enabled
    assert "velocity postprocess" in decision.reason


@pytest.mark.L0
@pytest.mark.CPU
def test_off_mode_declines_even_for_a_favorable_workload() -> None:
    decision = resolve_batched_cfg("off", guidance=6.0, gen_tokens=100, device_name=_DEVICE_NAMES["H100"])
    assert not decision.enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_on_mode_ignores_the_ceiling_and_the_hardware_gate() -> None:
    assert resolve_batched_cfg("on", guidance=6.0, gen_tokens=10 * MAX_GEN_TOKENS_PER_GPU, device_name=None).enabled


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "device_name",
    [
        None,
        "",
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA L40S",
        "NVIDIA Thor",
        # Same silicon as the measured H100 but different memory systems; never benchmarked.
        "NVIDIA H100 PCIe",
        "NVIDIA H100 NVL",
        "NVIDIA H200",
    ],
)
def test_auto_declines_on_hardware_the_ceiling_was_not_measured_on(device_name: str | None) -> None:
    decision = resolve_batched_cfg("auto", guidance=6.0, gen_tokens=100, device_name=device_name)
    assert not decision.enabled
    assert "calibrated" in decision.reason


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("marker", CALIBRATED_DEVICE_MARKERS)
def test_every_calibrated_marker_is_accepted(marker: str) -> None:
    decision = resolve_batched_cfg("auto", guidance=6.0, gen_tokens=100, device_name=f"NVIDIA {marker}")
    assert decision.enabled


@pytest.mark.L0
@pytest.mark.CPU
def test_auto_declines_without_a_token_count() -> None:
    decision = resolve_batched_cfg("auto", guidance=6.0, gen_tokens=None, device_name=_DEVICE_NAMES["H100"])
    assert not decision.enabled
    assert "token count" in decision.reason


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("gen_tokens", "expected"),
    [(MAX_GEN_TOKENS_PER_GPU - 1, True), (MAX_GEN_TOKENS_PER_GPU, True), (MAX_GEN_TOKENS_PER_GPU + 1, False)],
)
def test_ceiling_is_inclusive(gen_tokens: int, expected: bool) -> None:
    decision = resolve_batched_cfg("auto", guidance=6.0, gen_tokens=gen_tokens, device_name=_DEVICE_NAMES["GB200"])
    assert decision.enabled is expected


class _ModeHolder(pydantic.BaseModel):
    mode: BatchedCfgModeField = "auto"


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("auto", "auto"),
        ("on", "on"),
        ("off", "off"),
        # Serialized configs and callers from before ``auto`` existed carry booleans.
        (True, "on"),
        (False, "off"),
    ],
)
def test_mode_field_accepts_modes_and_legacy_bools(value: object, expected: str) -> None:
    assert _ModeHolder(mode=value).mode == expected  # type: ignore[arg-type]


@pytest.mark.L0
@pytest.mark.CPU
def test_mode_field_rejects_unknown_values() -> None:
    with pytest.raises(pydantic.ValidationError):
        _ModeHolder(mode="sometimes")  # type: ignore[arg-type]


@pytest.mark.L0
@pytest.mark.CPU
def test_mode_field_defaults_to_auto() -> None:
    assert _ModeHolder().mode == "auto"
