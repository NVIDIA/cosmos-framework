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

"""FireRed-owned synchronous adapter checkpointing, outside shared utilities."""

from typing import Any

import torch

from cosmos_framework.checkpoint.ddp import Checkpointer
from cosmos_framework.parallelism import context as distributed
from cosmos_framework.runtime.io import easy_io


class FireRedLoRACheckpointer(Checkpointer):
    def save(self, model: Any, optimizer: Any, scheduler: Any, grad_scaler: Any, iteration: int) -> None:
        """Publish latest only after all checkpoint parts have been uploaded.

        Propagate upload failures to every rank rather than silently continuing a
        run with no resumable checkpoint. No full backbone weights are saved.
        """
        self.callbacks.on_save_checkpoint_start(model, iteration)
        filename = self.format_checkpoint_filename(model, iteration)
        state = self.generate_save_state_dict(model, optimizer, scheduler, grad_scaler, iteration)
        error: list[str | None] = [None]
        if distributed.get_rank() == 0:
            try:
                for item in self._map_state_dict_path_during_save(state, filename, model).values():
                    easy_io.dump(
                        item.state_dict, item.save_path, fast_backend=True, backend_key=self.save_s3_backend_key
                    )
                self._write_latest_checkpoint_file(filename)
            except Exception as exception:
                error[0] = f"{type(exception).__name__}: {exception}"
        if torch.distributed.is_initialized():
            torch.distributed.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(f"FireRed checkpoint upload failed: {error[0]}")
        self.callbacks.on_save_checkpoint_end(model=None, iteration=iteration)
        self.callbacks.on_save_checkpoint_success(iteration=iteration)
