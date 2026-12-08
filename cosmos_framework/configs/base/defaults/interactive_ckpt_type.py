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

from typing import Dict

from hydra.core.config_store import ConfigStore

# DCP checkpointer optimized for Cosmos3
from cosmos_framework.checkpoint.dcp import DistributedCheckpointer as DistributedCheckpointerCosmos3
from cosmos_framework.checkpoint.dcp import DummyCheckpointer
from cosmos_framework.checkpoint.interactive.distill import (
    DistributedCheckpointer as DistillCheckpointer,  # noqa: F401 - release-only checkpointer binding
)
from cosmos_framework.configs.core import LazyCall as L


DUMMY_CHECKPOINTER: Dict[str, str] = L(DummyCheckpointer)()
DISTRIBUTED_CHECKPOINTER_COSMOS3: Dict[str, str] = L(DistributedCheckpointerCosmos3)()
DISTRIBUTED_CHECKPOINTER_DISTILL_COSMOS3: Dict[str, str] = L(DistillCheckpointer)()


def register_distill_ckpt_type() -> None:
    cs = ConfigStore.instance()
    cs.store(group="ckpt_type", package="checkpoint.type", name="dummy", node=DUMMY_CHECKPOINTER)
    cs.store(group="ckpt_type", package="checkpoint.type", name="dcp_cosmos3", node=DISTRIBUTED_CHECKPOINTER_COSMOS3)
    cs.store(
        group="ckpt_type",
        package="checkpoint.type",
        name="dcp_distill_cosmos3",
        node=DISTRIBUTED_CHECKPOINTER_DISTILL_COSMOS3,
    )
