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

"""Training-free "DiT-ability" statistics of normalised tokenizer latents (Tier 0).

All functions take normalised latents ``z`` as float tensors ``[N, C, H, W]`` (scans) or clip
sequences ``[T, C, H, W]``; they are accumulated in float64.

* channel statistics: per-channel mean / std (should be ~0 / ~1 after the checkpoint's EMA
  normalisation), dead (std < 0.1) / hot (std > 3) channels, max |z|, excess kurtosis;
* channel PCA: participation ratio and components for 90 / 99 % of the variance;
* spatial spectrum: fraction of power above half the Nyquist radius (high-frequency content is
  harder to diffuse);
* temporal predictability: mean per-channel lag-1 correlation and the held-out R^2 of a ridge
  one-step predictor (per-position channel vector ``z_t -> z_{t+1}``);
* denoising ease: normalised MMSE of the linear (Wiener) denoiser of ``p x p`` patch tokens under the
  rectified-flow corruption ``x_t = (1 - t) x + t n`` -- closed form from the token covariance
  spectrum: ``sum_i lam_i t^2 / ((1 - t)^2 lam_i + t^2) / sum_i lam_i``.

Statistics that are undefined for fully collapsed (zero-variance) latents -- the PCA summaries, the Wiener NMSE, an
R^2 against a constant target -- are ``None`` rather than NaN or a misleading number.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

DEAD_STD = 0.1
HOT_STD = 3.0


class MomentAccumulator:
    """Running per-feature first/second/fourth moments and the feature covariance of ``[M, D]`` rows."""

    def __init__(self, dim: int, covariance: bool = True, device: str | torch.device = "cpu") -> None:
        self.n = 0
        self.device = torch.device(device)
        zeros = {"dtype": torch.float64, "device": self.device}
        self.sum = torch.zeros(dim, **zeros)
        self.sq = torch.zeros(dim, **zeros)
        self.cube = torch.zeros(dim, **zeros)
        self.fourth = torch.zeros(dim, **zeros)
        self.cross = torch.zeros(dim, dim, **zeros) if covariance else None
        self.max_abs = 0.0

    def add(self, rows: torch.Tensor) -> None:
        rows = rows.to(device=self.device, dtype=torch.float64)
        self.n += rows.shape[0]
        self.sum += rows.sum(0)
        self.sq += (rows**2).sum(0)
        self.cube += (rows**3).sum(0)
        self.fourth += (rows**4).sum(0)
        if self.cross is not None:
            self.cross += rows.T @ rows
        self.max_abs = max(self.max_abs, float(rows.abs().max()))

    def mean(self) -> torch.Tensor:
        return self.sum / self.n

    def var(self) -> torch.Tensor:
        return (self.sq / self.n - self.mean() ** 2).clamp_min(0)

    def kurtosis(self) -> torch.Tensor:
        """Excess kurtosis from the raw moments: E[(x-m)^4] = E4 - 4 m E3 + 6 m^2 E2 - 3 m^4."""
        m = self.mean()
        e2, e3, e4 = self.sq / self.n, self.cube / self.n, self.fourth / self.n
        central4 = e4 - 4 * m * e3 + 6 * m**2 * e2 - 3 * m**4
        return central4 / self.var().clamp_min(1e-12) ** 2 - 3.0

    def covariance(self) -> torch.Tensor:
        if self.cross is None:
            raise ValueError("covariance not accumulated")
        m = self.mean()
        return self.cross / self.n - torch.outer(m, m)


def channel_rows(z: torch.Tensor) -> torch.Tensor:
    """``[N, C, H, W]`` -> ``[N*H*W, C]``."""
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])


def patch_tokens(z: torch.Tensor, patch: int) -> torch.Tensor:
    """``[N, C, H, W]`` -> ``[N*(H/p)*(W/p), C*p*p]`` (the DiT's token vectors)."""
    n, c, h, w = z.shape
    z = z.reshape(n, c, h // patch, patch, w // patch, patch).permute(0, 2, 4, 1, 3, 5)
    return z.reshape(-1, c * patch * patch)


def spectrum_summary(eigenvalues: torch.Tensor) -> dict[str, float | int | None]:
    """Participation ratio and components for 90 / 99 % of the variance (``None`` when there is no variance)."""
    lam = eigenvalues.clamp_min(0).sort(descending=True).values
    total = float(lam.sum())
    if total <= 0:
        return {
            "participation_ratio": None,
            "components_90": None,
            "components_99": None,
            "dimension": int(lam.numel()),
        }
    cumulative = torch.cumsum(lam, 0) / total
    return {
        "participation_ratio": float(lam.sum() ** 2 / (lam**2).sum()),
        "components_90": int((cumulative < 0.90).sum()) + 1,
        "components_99": int((cumulative < 0.99).sum()) + 1,
        "dimension": int(lam.numel()),
    }


def wiener_nmse(eigenvalues: torch.Tensor, t: float) -> float | None:
    """Normalised MMSE of the linear denoiser of ``x_t = (1-t) x + t n`` for a covariance spectrum (``None`` when
    there is no variance to recover)."""
    lam = eigenvalues.clamp_min(0).to(torch.float64)
    if float(lam.sum()) <= 0:
        return None
    mmse = lam * t**2 / ((1 - t) ** 2 * lam + t**2)
    return float(mmse.sum() / lam.sum())


def high_frequency_fraction(z: torch.Tensor, cutoff: float = 0.5) -> float:
    """Fraction of spatial power (mean removed per map) above ``cutoff`` x the Nyquist radius."""
    n, c, h, w = z.shape
    x = z.to(torch.float64)
    x = x - x.mean(dim=(2, 3), keepdim=True)
    power = torch.fft.fft2(x).abs() ** 2  # [N, C, H, W]
    fy = torch.fft.fftfreq(h, dtype=torch.float64, device=x.device)[:, None]
    fx = torch.fft.fftfreq(w, dtype=torch.float64, device=x.device)[None, :]
    radius = torch.sqrt(fy**2 + fx**2) / 0.5  # 1.0 = Nyquist along an axis
    high = (radius > cutoff).to(torch.float64)
    total = power.sum()
    return float((power * high).sum() / total) if total > 0 else 0.0


def ridge_fit(x: torch.Tensor, y: torch.Tensor, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Least squares ``y ~ x W + b`` with an L2 penalty (float64)."""
    x, y = x.to(torch.float64), y.to(torch.float64)
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    gram = xc.T @ xc + ridge * x.shape[0] * torch.eye(x.shape[1], dtype=torch.float64)
    weight = torch.linalg.solve(gram, xc.T @ yc)
    return weight, my - mx @ weight


def r2_score(y: torch.Tensor, prediction: torch.Tensor) -> float | None:
    """Coefficient of determination (``None`` for a constant target, where it is undefined)."""
    y, prediction = y.to(torch.float64), prediction.to(torch.float64)
    residual = ((y - prediction) ** 2).sum()
    total = ((y - y.mean(0)) ** 2).sum()
    return float(1 - residual / total) if total > 0 else None


class LatentStats:
    """Accumulates Tier-0 statistics over cached clips ``[T, C, H, W]`` of one candidate."""

    def __init__(
        self,
        channels: int,
        patch: int = 2,
        max_pairs_per_clip: int = 4096,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.channels = channels
        self.patch = patch
        self.device = torch.device(device)
        self.channel = MomentAccumulator(channels, device=self.device)
        self.tokens = MomentAccumulator(channels * patch * patch, device=self.device)
        self.lag1_xy = torch.zeros(channels, dtype=torch.float64, device=self.device)
        self.lag1_moments = MomentAccumulator(channels, covariance=False, device=self.device)
        self.lag1_next = MomentAccumulator(channels, covariance=False, device=self.device)
        self.hf_power: list[float] = []
        self.pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.max_pairs_per_clip = max_pairs_per_clip
        self.generator = torch.Generator().manual_seed(seed)

    def add_clip(self, clip: torch.Tensor) -> None:
        clip = clip.to(device=self.device, dtype=torch.float32)
        if clip.ndim != 4 or clip.shape[1] != self.channels:
            raise ValueError(f"expected [T, {self.channels}, H, W], got {tuple(clip.shape)}")
        self.channel.add(channel_rows(clip))
        self.tokens.add(patch_tokens(clip, self.patch))
        self.hf_power.append(high_frequency_fraction(clip))
        if clip.shape[0] > 1:
            current, following = channel_rows(clip[:-1]), channel_rows(clip[1:])
            self.lag1_moments.add(current)
            self.lag1_next.add(following)
            self.lag1_xy += (current.to(torch.float64) * following.to(torch.float64)).sum(0)
            pick = torch.randperm(current.shape[0], generator=self.generator)[: self.max_pairs_per_clip]
            self.pairs.append((current[pick.to(self.device)].cpu(), following[pick.to(self.device)].cpu()))

    def summary(self, ridge: float = 1e-3, wiener_times: Sequence[float] = (0.25, 0.5, 0.75)) -> dict[str, Any]:
        std = self.channel.var().sqrt().cpu()
        mean = self.channel.mean().cpu()
        kurt = self.channel.kurtosis().cpu()
        out: dict[str, Any] = {
            "scans_rows": self.channel.n,
            "channel_mean_abs_max": float(mean.abs().max()),
            "channel_std_min": float(std.min()),
            "channel_std_median": float(std.median()),
            "channel_std_max": float(std.max()),
            "dead_channels": int((std < DEAD_STD).sum()),
            "hot_channels": int((std > HOT_STD).sum()),
            "max_abs": self.channel.max_abs,
            "excess_kurtosis_median": float(kurt.median()),
            "excess_kurtosis_max": float(kurt.max()),
            "channel_pca": spectrum_summary(torch.linalg.eigvalsh(self.channel.covariance().cpu())),
            "high_frequency_fraction": float(torch.tensor(self.hf_power).mean()) if self.hf_power else None,
        }
        token_eigen = torch.linalg.eigvalsh(self.tokens.covariance().cpu())
        out["token_pca"] = spectrum_summary(token_eigen)
        out["wiener_nmse"] = {f"t{t:g}": wiener_nmse(token_eigen, t) for t in wiener_times}
        if self.lag1_moments.n:
            n = self.lag1_moments.n
            cov = self.lag1_xy / n - self.lag1_moments.mean() * self.lag1_next.mean()
            corr = (cov / (self.lag1_moments.var().sqrt() * self.lag1_next.var().sqrt()).clamp_min(1e-12)).cpu()
            out["lag1_correlation_mean"] = float(corr.mean())
            out["lag1_correlation_min"] = float(corr.min())
        if len(self.pairs) >= 2:
            split = max(1, len(self.pairs) // 5)
            train, test = self.pairs[split:], self.pairs[:split]
            x = torch.cat([p[0] for p in train])
            y = torch.cat([p[1] for p in train])
            weight, bias = ridge_fit(x, y, ridge)
            xt = torch.cat([p[0] for p in test]).to(torch.float64)
            yt = torch.cat([p[1] for p in test])
            out["one_step_ridge_r2"] = r2_score(yt, xt @ weight + bias)
            out["one_step_copy_r2"] = r2_score(yt, xt)
        return out
