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

"""Bound HTTP range reads while restoring PyTorch distributed checkpoints."""

from collections import defaultdict
from dataclasses import replace

from torch.distributed.checkpoint._fsspec_filesystem import FsspecReader
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.futures import Future

from cosmos_framework.runtime.logging import log


class HTTPStorageReader(FsspecReader):
    def __init__(self, path: str) -> None:
        # torch.load seeks between a serialized tensor's ZIP footer and data. Keep nearby blocks
        # through those seeks instead of re-fetching them. Cache memory is bounded per open shard.
        super().__init__(path, block_size=16 << 20, cache_type="blockcache", cache_options={"maxblocks": 4})

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        per_file: dict[str, list[ReadItem]] = defaultdict(list)
        for item in plan.items:
            per_file[self.storage_data[item.storage_index].relative_path].append(item)

        for index, (filename, items) in enumerate(per_file.items(), start=1):
            # Preserve the planner's target slices and the rank's file order. Reading source offsets
            # in ascending order lets consecutive tensors reuse the same cached HTTP blocks.
            items.sort(key=lambda item: self.storage_data[item.storage_index].offset)
            super().read_data(replace(plan, items=items), planner).wait()
            log.info(f"Restored HTTP DCP shard {index}/{len(per_file)} ({filename})", rank0_only=False)

        finished: Future[None] = Future()
        finished.set_result(None)
        return finished
