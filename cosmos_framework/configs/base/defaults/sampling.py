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

"""Sampling presets for the canonical ``EveryNDrawSample`` callback."""

from cosmos_framework.callbacks.dit_image_sample import DiTImageSampleCallback
from cosmos_framework.callbacks.every_n_draw_sample import EveryNDrawSample
from cosmos_framework.configs.core import LazyCall as L

VIZ_ONLINE_SAMPLING_CALLBACKS = dict(
    every_n_sample_reg=L(EveryNDrawSample)(
        every_n=5000,
        save_s3=True,
        do_x0_prediction=False,
    ),
    every_n_sample_ema=L(EveryNDrawSample)(
        every_n=5000,
        is_ema=True,
        save_s3=True,
        do_x0_prediction=False,
    ),
)

DIT_IMAGE_SAMPLING_CALLBACKS = dict(
    dit_image_sample_ema=L(DiTImageSampleCallback)(
        every_n=5000,
        class_ids=[0, 1, 2, 3],
        cfg_scales=[1.0, 1.25, 1.5, 2.0],
        num_steps=50,
        seed=0,
        is_ema=True,
    ),
)
