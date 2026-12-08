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


from __future__ import annotations

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.trainer.pipelines.base import PipelineBase


class LoadPretrained(Callback):
    """Load HF understanding-pathway weights after DCP resume, gated by checkpoint state.

    Decision table (config flags are *intent*; the runtime probes here decide):
      * Latest checkpoint exists in load dir → DCP loaded the full model. Skip HF load.
      * No latest checkpoint, ``load_path`` set → DCP loaded full model from warm-start.
        Reload HF understanding pathway (e.g. swap Qwen3-VL → Cosmos-Reason) but skip
        the understanding→generation copy.
      * Neither → fresh init: full HF load + understanding→generation copy.

    Reads ``self.config.checkpoint`` / ``self.config.job`` (injected by
    ``CallBackGroup`` after instantiate) to build a probe checkpointer.
    """

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        from cosmos_framework.checkpoint.dcp import DistributedCheckpointer

        probe = DistributedCheckpointer(self.config.checkpoint, self.config.job, callbacks=None, disable_async=True)
        model.load_pretrained_model_if_needed(
            has_resumable_checkpoint=probe.has_resumable_checkpoint(),
            has_load_path=probe.load_path is not None,
        )
