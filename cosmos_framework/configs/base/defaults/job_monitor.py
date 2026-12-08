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


"""Job monitoring shared by VLM and VFM without importing either model stack."""

from cosmos_framework.callbacks.device_monitor import DeviceMonitor
from cosmos_framework.callbacks.heart_beat import HeartBeat
from cosmos_framework.callbacks.termination import StopOnTermination
from cosmos_framework.callbacks.wall_clock_checkpoint import WallClockCheckpoint
from cosmos_framework.configs.core import LazyCall as L

JOB_MONITOR_CALLBACKS = dict(
    heart_beat=L(HeartBeat)(
        every_n=200,
        update_interval_in_minute=20,
        save_s3="${upload_reproducible_setup}",
    ),
    device_monitor=L(DeviceMonitor)(
        every_n=200,
        save_s3="${upload_reproducible_setup}",
        upload_every_n_mul=5,
    ),
    # Interval comes from the environment, so submitting to a cluster that enforces a
    # wall-clock bound turns this on without every experiment config opting in.
    wall_clock_checkpoint=L(WallClockCheckpoint)(),
    # A Slurm timeout/preemption signal (sentinel from the batch script's trap, or SIGUSR1/SIGTERM directly) stops the
    # loop at the next step boundary so the train-end save is the emergency checkpoint. Idle unless a trigger arrives.
    stop_on_termination=L(StopOnTermination)(),
)
