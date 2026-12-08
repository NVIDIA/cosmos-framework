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
"""The finite set of cosmos_framework.trainer modules the inference route shares with training (RF-030 shared runtime).

One registry for three consumers: the wheel probe configs/core/package_test.py (installs the inference surface
and imports it in a fresh interpreter that rejects every other cosmos_framework.trainer import) and the two shadow-side
parity recorders (parity_check/inference_e2e/run_current.py, run_current_multirank.py, whose import guard
rejects the same). Adding a shared module (RF-031-b's sampling_batches, RF-032-3's action_generation) is one
edit here plus the VTC row of the item that adds it; the RF-030 shared-runtime gate pins the two shared files'
training projections separately.
"""

from __future__ import annotations

# The shared-execution modules proper: imported at module level by the shared files pipeline.py / executor.py.
RF030_SHARED_EXECUTION: tuple[str, ...] = (
    "cosmos_framework.trainer.pipelines.mot.pipeline",
    "cosmos_framework.trainer.pipelines.mot.executor",
    # RF-031-b: the sampling-batch helpers of generate_latents (VTC-008 of the inference sync 1 record).
    "cosmos_framework.trainer.pipelines.mot.sampling_batches",
    # RF-032-3: the action stream helpers pipeline.py / executor.py import at module level (VTC-006 of its record).
    "cosmos_framework.trainer.pipelines.mot.action_generation",
    # RF-033-2 B: the request-local text K/V reuse policy executor.py imports at module level (VTC-004 of its record).
    "cosmos_framework.trainer.pipelines.mot.text_kv_reuse",
    # RF-033-2 C: the request-local packed-sequence templates executor.py and pipeline.py import at module level.
    "cosmos_framework.trainer.pipelines.mot.pack_templates",
    "cosmos_framework.trainer.pipelines.mot.sound_generation",
    # RF-032-4 T2: the control conditioning helpers executor.py imports at module level (VTC row of its record).
    "cosmos_framework.trainer.pipelines.mot.control_generation",
    # RF-032-MV MV3: the multiview item helpers executor.py imports at module level (VTC row of its record).
    "cosmos_framework.trainer.pipelines.mot.multiview_generation",
    # RF-056 sync 3 (main 86f74b32dd8): the CP batch transport, parallel noise and ragged interpolation helpers
    # executor.py imports at module level, as legacy omni_mot_model.py does (VTC SYNC3-CTL-VTC-63).
    "cosmos_framework.trainer.pipelines.mot.batch_transport",
    "cosmos_framework.trainer.pipelines.mot.parallel_noise",
    "cosmos_framework.trainer.pipelines.mot.ragged_interpolation",
    # The torch-only MoE callback-statistics snapshot/restore that executor.py's _sampling_scope imports at module
    # level (shared with posttrain's validation scope).
    "cosmos_framework.trainer.pipelines.mot.moe_callback_statistics",
)
# The package levels and the config module the shared files import; admitted alongside.
RF030_SHARED_PACKAGE_LEVELS: tuple[str, ...] = (
    "cosmos_framework.trainer",
    "cosmos_framework.trainer.executor",
    "cosmos_framework.trainer.pipelines",
    "cosmos_framework.trainer.pipelines.base",
    "cosmos_framework.trainer.pipelines.mot",
    "cosmos_framework.trainer.pipelines.mot.config",
)


def shared_runtime_allowlist() -> frozenset[str]:
    """Every cosmos_framework.trainer module the inference route may import: the two tuples above."""
    return frozenset(RF030_SHARED_PACKAGE_LEVELS) | frozenset(RF030_SHARED_EXECUTION)
