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

"""LiDAR V1.2: symmetric 16x16 compression plus the LiDARGen geometric losses.

Range view: native 128x3600 is nearest-return pooled to 128x1800, then circular
padded to 128x1808 -- 1800 does not divide by 16, and 1808 is 113x16. Padding
wraps the azimuth canvas, so every bin keeps its native angular width.

Deltas from V1.1 (``lidar_v1_r105_b1800_symmetric``, published at
``tokenizer/v1p1``), which is symmetric 8x8 on a 1800-wide canvas:

  * a fourth encoder level (``depths`` 3 -> 4 entries) takes compression from
    8x8 to 16x16 while keeping V1.1's 2x2 patch, so the extra factor comes from
    a merge rather than a coarser patch embedding. Latent: 8x113 per frame.
  * the objective moves onto LiDARGen's: the metric point and multi-scale
    gradient terms switch on, reconstruction reduces per ray rather than per
    valid ray, and validity BCE carries unit weight. See below for the range
    weight, which is the one setting that is not read directly off the source.
  * the schedule is 30k iterations rather than 300k, which the warm start is
    what affords, and the weights are power-EMA averaged.
  * the learning rate is a tenth of the ablations' 1e-4, because this run
    continues a converged network rather than training one. See
    ``learning_rate`` below.

Everything else -- the 5-100 m span, 1800 azimuth bins, (5, 45) attention
window, and 1x temporal compression -- is V1.1's.

Weights now start from this recipe's own published checkpoint, so the run
continues V1.2 rather than re-deriving it from V0. That pointer rolls forward
as the recipe publishes: each launch continues the current published iterate
rather than a pinned one. See ``init_from_checkpoint`` below.
"""

from cosmos_framework.configs.base.config import Config
from cosmos_framework.configs.base.experiment.tokenizer.lidar._lidar_range_bin import (
    build_lidar_range_bin_config,
)
from cosmos_framework.runtime.io.tokenizer.lidar_paths import R105_B1800_V1P2_CHECKPOINT


def make_config() -> Config:
    return build_lidar_range_bin_config(
        semantic_width=1800,
        model_width=1808,
        max_range=100.0,
        job_name="lidar_v1p2_r105_b1800",
        window_width=45,
        patch_size=(2, 2),
        depths=(3, 3, 3, 3),
        num_heads=(4, 4, 8, 8),
        point_weight=1.0,
        gradient_weight=1.0,
        # LiDARGen masks the error and then averages over every ray, so its
        # reconstruction term scales with the returned fraction. The geometric
        # terms carry that same reduction, so the reconstruction term has to as
        # well or their relative strength drifts with ray drop.
        recon_reduction="masked_mean_all_rays",
        validity_weight=1.0,
        # The loss blends the two channels as
        # ``(range * w_r + intensity * w_i) / (w_r + w_i)``, which at equal
        # weights halves each. LiDARGen's network emits range only, and its
        # color term carries unit weight, so 2.0 here restores range to that
        # weight; intensity then rides alongside at the same strength, which
        # parity says nothing about because the source has no such channel.
        recon_weight=2.0,
        # Per GPU. Two rather than four because float32 doubles every stored
        # activation and four ran out of memory; the fourth encoder level and
        # the 1808-wide canvas leave less headroom here than in the V1
        # ablations. Raise this first if the recipe ever moves off float32.
        batch_size=2,
        # This recipe's own published weights, so every tensor lands: same
        # patch (2,2), same four levels, same 1808 canvas, same [range,
        # intensity, mask] channel layout. Nothing is resampled across azimuth
        # and nothing starts fresh, which is what earlier runs from V0 spent
        # their first several thousand iterations on -- V0 differs in azimuth
        # (1024) and in channels, so it left the patch embedding and output
        # head randomly initialized.
        #
        # Latent statistics are not carried over: they are model buffers rather
        # than network weights, so this run re-accumulates its own against the
        # weights it actually trains and embeds those in its checkpoints.
        init_from_checkpoint=R105_B1800_V1P2_CHECKPOINT,
        # Float16 sent this recipe to NaN and kept it there. The trainer runs
        # without a gradient scaler, so nothing detects a non-finite gradient
        # and skips the step; the first overflow is permanent. This network is
        # more exposed than the V1 ablations -- the bottleneck is 1024 wide
        # rather than 512. Full float32 rather than bf16 because that is what
        # the objective was verified in, and because the encoder is handed
        # range in metres.
        precision="float32",
        # Averaged weights are what a tokenizer gets published from: the
        # reconstruction objective keeps improving long after the iterate
        # starts bouncing between minibatches, and the geometric terms make
        # that bounce worse because a handful of far returns move the point
        # term much more than the range term.
        #
        # The rate is a power-EMA relative width, not a fixed decay. This
        # recipe first ran at beta 0.9999 -- a 10k-step window held from the
        # first update, on a 64k schedule warm started from V0 -- and that
        # average measured worse than the live weights at 30k, 40k, 50k and
        # 60k, which is why the published checkpoint is the live iterate. A
        # window that grows with the step count instead starts short enough to
        # follow the warm start being adapted and widens as that settles.
        ema_enabled=True,
        ema_rate=0.1,
        # Short of the V1 ablations' 300k, and short of this recipe's own first
        # 64k run. The warm start is what affords it: starting from the
        # published iterate -- 0.18 m range error for the 60k one this first
        # continued -- the network arrives with nothing left to initialize, so
        # these iterations refine rather than converge.
        # Also sets the LR decay horizon, so the ramp to end_lr compresses to
        # fit -- which is the point here, since the previous run spent its last
        # several thousand iterations at a rate already near end_lr.
        max_iter=30_000,
        # Halved with the schedule, so the run still offers six iterates to
        # measure and publish from rather than three.
        save_iter=5_000,
        # A tenth of the V1 ablations' 1e-4, because this recipe no longer
        # trains a network towards a minimum -- it continues one already at
        # one. Gradient clipping makes this value the entire step size:
        # max_grad_norm 1.0 is saturated here (clip_coef ~0.014, so raw norms
        # run ~70x the threshold), so every update is a unit-norm step scaled
        # by exactly this. At 1e-4 that step walks the warm start off its
        # minimum, tracking the warmup ramp on the way up -- recon loss 0.095
        # at 5e-6, 0.106 at 4.5e-5, 0.133 at 8.5e-5, and 0.230 once the ramp
        # reached 1e-4 -- and it settled around 0.14, worse than the 0.095 it
        # started from, without ever recovering. Drift is visible from about
        # 2.5e-5, so this sits below that.
        #
        # Nothing overflows at either rate; this is step size, not numerics.
        # Note the batch-size argument for a *larger* rate has lost here twice
        # now: square-root scaling to 2.8e-4 for the 16-node launch diverged
        # outright (0.35 at iteration 2900, 5.3 at 3050, still 1.2 nearly 3k
        # iterations later).
        learning_rate=1e-5,
        end_lr=1e-6,
        group="lidar_v1p2",
    )
