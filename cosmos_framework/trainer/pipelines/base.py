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

"""Base class for pipelines: the nn.Module that owns parameters, EMA copy, codecs and parallel dims.

A pipeline has no training methods. The training step and the update hooks belong to the Executor
(cosmos_framework.trainer.executor). This training base supplies no inference API. The only thing
inherited from the legacy ImaginaireModel base is the parallel_dims attribute, which the trainer reads
for context-parallel data fetching and which the pipeline itself assigns during construction.
"""

import torch


class PipelineBase(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.parallel_dims = None
