# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
