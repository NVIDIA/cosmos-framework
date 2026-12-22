# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Batched-CFG mode selection for diffusion inference.

Batched CFG runs the conditional and unconditional guidance branches as one
``B=2N`` forward instead of two sequential ``B=N`` forwards. It does not reduce
CFG FLOPs, so it only pays off while one ``B=N`` branch still leaves the GPU
underutilized: there the ``2N`` forward is nearly as cheap as the ``N`` forward
and the per-forward launch and dispatch cost is paid once instead of twice. Once
a branch saturates compute or memory bandwidth, the ``2N`` forward costs a full
2x and the larger working set can make it slightly *worse* than sequential.

How much work one forward does is captured by the number of generated tokens it
carries *per GPU*. Context parallelism shards the sequence across ranks, so the
count is divided by ``cp_size``: the same sample is ~1.0x on one GPU and saves
42-46% at CP=8, because each rank holds an eighth of the tokens.

The count is the batch's vision tokens as ``preprocessing.batching.vision_token_count``
reports them (the same counter that packs batches by ``max_model_len``), summed over
every sample so a mixed batch is not under-counted. The cell token counts in
``batched_cfg_policy_test.py`` come from that counter too, so a change to it fails
there against the measured speedups.

``MAX_GEN_TOKENS_PER_GPU`` is a *ceiling*, not a tuned optimum. It is the token
count above which no measured configuration gained anything, on either
calibrated device. Below it the gain still varies with hardware and model size
(1.0x-2.0x), but enabling batching there was neutral-to-large in every cell we
measured except one at 0.97x. Evidence (57 cells, diffusion-time ratio
sequential / batched, BF16):

* H100 80GB SXM, cosmos-framework, T2I + T2V, 1 GPU and CP=8, Edge/Nano/Super
  (3 measured iterations per cell, so +-2% is noise).
* GB200, T2I/T2V/WAM/I2V, 1 GPU, 2B/8B/32B.

Against those cells this policy enables nothing that regressed by more than 3%
and captures every cell that gained 1.10x or more.

The ceiling is only validated on the devices in ``CALIBRATED_DEVICE_MARKERS``.
Saturation depends on SM count, FLOP/s to bandwidth ratio and interconnect, so
``auto`` declines on any other GPU rather than applying a number measured
elsewhere. Extend the tuple after measuring a new device; ``on`` and ``off``
always override.
"""

import math
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import pydantic

__all__ = [
    "BatchedCfgMode",
    "BatchedCfgModeField",
    "BatchedCfgDecision",
    "CALIBRATED_DEVICE_MARKERS",
    "MAX_GEN_TOKENS_PER_GPU",
    "coerce_batched_cfg_mode",
    "gen_tokens_per_gpu",
    "resolve_batched_cfg",
]

BatchedCfgMode = Literal["auto", "on", "off"]
"""Batched-CFG policy. ``auto`` defers to :func:`resolve_batched_cfg`."""


def coerce_batched_cfg_mode(value: Any) -> Any:
    """Accept the pre-``auto`` boolean spelling of this setting.

    ``use_batched_cfg`` shipped as a plain ``bool``, so serialized setup configs
    and Python callers from that era carry ``True`` / ``False``. Map them onto
    the explicit modes rather than failing validation, which keeps older run
    manifests loadable. The CLI translates legacy switches separately.
    """
    if isinstance(value, bool):
        return "on" if value else "off"
    return value


BatchedCfgModeField = Annotated[BatchedCfgMode, pydantic.BeforeValidator(coerce_batched_cfg_mode)]
"""``BatchedCfgMode`` for pydantic model fields, tolerating the legacy booleans."""

MAX_GEN_TOKENS_PER_GPU = 5_000
"""Generated tokens per GPU, per ``B=N`` forward, at or below which ``auto`` batches.

Every measured cell above ~5.4k tokens/GPU was within noise of 1.0x or slower,
and the first clear regressions start at 6.4k. Every measured cell between 5,000
and 6,000 is a tie, so anywhere in that range yields the same wins and
regressions; 5,000 sits inside that plateau."""

CALIBRATED_DEVICE_MARKERS = ("H100 80GB HBM3", "GB200")
"""Substrings of GPU names the ceiling above was measured on.

``auto`` declines on a device whose name contains none of these. The H100 marker is
the full NVML name of the SXM part that was benchmarked, so H100 PCIe and H100 NVL,
which have different memory bandwidth and were not measured, stay off."""


@dataclass(frozen=True)
class BatchedCfgDecision:
    """Resolved batched-CFG decision and the reason behind it."""

    enabled: bool
    reason: str


def gen_tokens_per_gpu(total_tokens: int, cp_size: int = 1) -> int:
    """Return the generated tokens one device carries for a forward of ``total_tokens``.

    ``total_tokens`` is the whole packed batch's vision-token count for one CFG
    branch (the sum of every sample's own count, so mixed sizes in a batch are
    not under-counted). Context parallelism shards that sequence across
    ``cp_size`` ranks, and the ceiling this feeds is the point at which one
    *device* stops gaining, which a CP rank reaches at its own share of the
    tokens rather than the whole batch's.
    """
    return math.ceil(total_tokens / max(cp_size, 1))


def resolve_batched_cfg(
    mode: BatchedCfgMode,
    *,
    guidance: float,
    gen_tokens: int | None,
    cfgp_enabled: bool = False,
    has_velocity_postprocess: bool = False,
    device_name: str | None = None,
) -> BatchedCfgDecision:
    """Resolve ``mode`` into a concrete batched-CFG choice for one request.

    ``gen_tokens`` and ``device_name`` may be ``None`` when the workload
    geometry or GPU cannot be determined; ``auto`` then declines rather than
    guessing. The gates below mirror constraints that
    ``OmniMoTModel.generate_samples_from_batch`` enforces authoritatively, and
    are repeated here only so ``auto`` reports an accurate reason instead of
    claiming a path that is vetoed downstream.
    """
    if mode == "off":
        return BatchedCfgDecision(False, "disabled by --use-batched-cfg off")
    if cfgp_enabled:
        return BatchedCfgDecision(False, "CFG parallelism takes precedence over batched CFG")
    if guidance == 1.0:
        # Distilled and dynamics models pin guidance to 1.0. The unconditional
        # branch is never evaluated, so there is nothing to batch and a 2N
        # forward would double compute for an identical result.
        return BatchedCfgDecision(False, "guidance == 1.0 runs a single forward per step")
    if has_velocity_postprocess:
        return BatchedCfgDecision(False, "control-CFG velocity postprocess requires sequential branches")
    if mode == "on":
        return BatchedCfgDecision(True, "enabled by --use-batched-cfg on")

    if gen_tokens is None:
        return BatchedCfgDecision(False, "auto: the workload token count is unavailable")
    if not any(marker in (device_name or "") for marker in CALIBRATED_DEVICE_MARKERS):
        return BatchedCfgDecision(
            False,
            f"auto: the token ceiling is calibrated for {', '.join(CALIBRATED_DEVICE_MARKERS)}, "
            f"not for {device_name or 'an unidentified device'}",
        )
    if gen_tokens <= MAX_GEN_TOKENS_PER_GPU:
        return BatchedCfgDecision(
            True, f"auto: {gen_tokens} gen tokens/GPU is within the {MAX_GEN_TOKENS_PER_GPU}-token ceiling"
        )
    return BatchedCfgDecision(
        False, f"auto: {gen_tokens} gen tokens/GPU exceeds the {MAX_GEN_TOKENS_PER_GPU}-token ceiling"
    )
