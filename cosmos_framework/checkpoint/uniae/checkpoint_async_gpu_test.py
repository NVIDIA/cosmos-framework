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

"""CUDA regressions for tokenizer asynchronous checkpoint staging."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.distributed._state_dict_utils import _create_cpu_state_dict

from cosmos_framework.checkpoint.dcp import AsyncMode
from cosmos_framework.checkpoint.uniae.checkpointer import TokenizerDistributedCheckpointer

pytestmark = [pytest.mark.L1, pytest.mark.GPU]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for asynchronous staging tests.")
def test_async_checkpoint_staging_waits_for_training_stream() -> None:
    """Pinned staging must capture updates still queued on the training stream."""
    device = torch.device("cuda", torch.cuda.current_device())
    training_stream = torch.cuda.current_stream()
    staging_stream = torch.cuda.Stream()
    source = torch.zeros(16_000_000, device=device)  # [N]
    state_dict: dict[str, tuple[Any, str]] = {"model": ({"weight": source}, "/unused")}
    cpu_state_dict = _create_cpu_state_dict(state_dict, pin_memory=True, share_memory=True)
    torch.cuda.synchronize()

    checkpointer = object.__new__(TokenizerDistributedCheckpointer)
    checkpointer.async_mode = AsyncMode.ASYNC_WITH_PINNED_MEM
    checkpointer.cpu_offload_state_dict = cpu_state_dict
    checkpointer.staging_ckpt_file = None
    checkpointer.staging_stream = staging_stream
    checkpointer.checkpoint_in_progress = False
    queued_payloads: list[Any] = []
    checkpointer.mp_queue_send = SimpleNamespace(put_nowait=queued_payloads.append)

    try:
        torch.cuda._sleep(500_000_000)
        source.fill_(1.0)  # [N]
        assert not training_stream.query(), "The regression requires a pending training-stream update."

        checkpointer._checkpoint_async_with_pinned_memory("iter_000000001", state_dict)

        host_weight = checkpointer.cpu_offload_state_dict["model"][0]["weight"]  # [N]
        expected_host_weight = torch.ones_like(host_weight)  # [N]
        torch.testing.assert_close(host_weight, expected_host_weight, rtol=0, atol=0)
        assert len(queued_payloads) == 1
        assert checkpointer.checkpoint_in_progress is True
    finally:
        training_stream.synchronize()
