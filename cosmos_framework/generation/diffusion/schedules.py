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

# ---- projects/cosmos3/cosmos3/diffusion/rectified_flow.py: imports + TrainTimeSampler ----

import torch
import torch.distributed


class TrainTimeSampler:
    _WAVER_MODE_S = 1.29
    # 99.9th and 0.5th percentiles of the standard normal, used for ltx2 stretching.
    _LTX2_NORMAL_999_PCTILE = 3.0902
    _LTX2_NORMAL_005_PCTILE = -2.5758
    _LTX2_UNIFORM_PROB = 0.1

    def __init__(
        self,
        distribution: str = "uniform",
    ):
        self.distribution = distribution

    @torch.no_grad()
    def __call__(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
        shifts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Sample sigma ∈ [0, 1] for training.

        Args:
            batch_size: Number of samples.
            device: Target device.
            dtype: Target dtype.
            shifts: Optional 1-D per-sample shift values, shape ``(batch_size,)``.  For non-ltx2
                distributions, the raw sample ``t`` is warped through
                ``sigma = shift * t / (1 + (shift-1) * t)``.  For ``ltx2``, ``shifts`` is
                required and used as the per-sample logit-normal mean.

        Returns:
            torch.Tensor: sigma ∈ [0, 1], shape (batch_size,).
        """
        if self.distribution == "uniform":
            t = torch.rand((batch_size,), generator=generator).to(device=device, dtype=dtype)  # [B]
        elif self.distribution == "logitnormal":
            t = torch.sigmoid(torch.randn((batch_size,), generator=generator)).to(device=device, dtype=dtype)  # [B]
        elif self.distribution == "waver":
            u = torch.rand((batch_size,), dtype=torch.float32, generator=generator)  # [B]
            t = 1.0 - u - self._WAVER_MODE_S * (torch.cos(torch.pi / 2.0 * u) ** 2 - 1 + u)  # [B]
            t = t.to(device=device, dtype=dtype)  # [B]
        elif self.distribution == "ltx2":
            # Shifted logit-normal with percentile-based stretching and 10% uniform fallback.
            assert shifts is not None, "'ltx2' distribution requires per-sample shifts."
            # shift(sigmoid(t), s) = sigmoid(t + ln(s))
            mu = torch.log(shifts.to(device=torch.device("cpu"), dtype=torch.float32))  # [B]
            std = 1.0
            eps = 1e-3

            normal_samples = torch.randn((batch_size,), dtype=torch.float32, generator=generator) * std + mu  # [B]
            logitnormal_samples = torch.sigmoid(normal_samples)  # [B]

            percentile_999 = torch.sigmoid(mu + self._LTX2_NORMAL_999_PCTILE * std)  # [B]
            percentile_005 = torch.sigmoid(mu + self._LTX2_NORMAL_005_PCTILE * std)  # [B]

            zero_terminal_raw = (logitnormal_samples - percentile_005) / (percentile_999 - percentile_005)
            stretched = torch.where(
                zero_terminal_raw >= eps,
                zero_terminal_raw,
                2 * eps - zero_terminal_raw,
            )
            stretched = torch.clamp(stretched, 0, 1)

            uniform = (1 - eps) * torch.rand((batch_size,), dtype=torch.float32, generator=generator) + eps
            prob = torch.rand((batch_size,), dtype=torch.float32, generator=generator)
            t = torch.where(prob > self._LTX2_UNIFORM_PROB, stretched, uniform).to(device=device, dtype=dtype)

            return t  # skip post-shift
        else:
            raise NotImplementedError(f"Time distribution '{self.distribution}' is not implemented.")

        if shifts is not None:
            shifts = shifts.to(device=device, dtype=dtype)  # [B]
            t = shifts * t / (1 + (shifts - 1) * t)  # [B], sigma ∈ [0,1]

        return t  # [B]


# ---- projects/cosmos3/cosmos3/algorithm/loss/time_weight.py ----
import torch


class TrainTimeWeight:
    def __init__(
        self,
        noise_scheduler,
        weight: str = "uniform",
    ):
        # Map reweighting -> uniform to support inference for existing checkpoints.
        if weight == "reweighting":
            weight = "uniform"

        self.weight = weight
        self.noise_scheduler = noise_scheduler

        assert self.weight == "uniform", "Only uniform loss weight is supported in RF"

    def __call__(self, t, tensor_kwargs) -> torch.Tensor:  # t: [B], returns [B]
        if self.weight == "uniform":
            wts = torch.ones_like(t)  # [B]
        else:
            raise NotImplementedError(f"Time weight '{self.weight}' is not implemented.")

        return wts
