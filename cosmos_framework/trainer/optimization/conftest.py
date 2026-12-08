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

"""Pytest configuration for Cosmos3 unit tests."""

from argparse import BooleanOptionalAction

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register options for the opt-in configuration-aligned DION2 optimizer test."""
    parser.addoption(
        "--dion2-model-config",
        default=None,
        help="Config path for the opt-in four-GPU configuration-aligned DION2 optimizer smoke test",
    )
    parser.addoption(
        "--dion2-model-override",
        action="append",
        default=[],
        help="Repeatable Hydra-style override for the configuration-aligned DION2 optimizer smoke test",
    )
    parser.addoption(
        "--dion2-model-steps",
        type=int,
        default=2,
        help="Number of synthetic-gradient DION2 optimizer steps (minimum: 2)",
    )
    parser.addoption(
        "--dion2-trace-backend",
        choices=("none", "torch", "nsys", "both"),
        default="none",
        help="Optional profiler backend for the configuration-aligned DION2 optimizer smoke test",
    )
    parser.addoption(
        "--dion2-trace-ranks",
        default="0",
        help="Comma-separated ranks that emit DION2 optimizer traces",
    )
    parser.addoption(
        "--dion2-trace-dir",
        default=None,
        help="DION2 optimizer trace directory (defaults to a temporary directory)",
    )
    parser.addoption(
        "--dion2-trace-activities",
        choices=("cpu", "cuda", "both"),
        default="both",
        help="Torch Profiler activities to capture",
    )
    parser.addoption(
        "--dion2-trace-record-shapes",
        action=BooleanOptionalAction,
        default=True,
        help="Record operator input shapes in Torch Profiler traces",
    )
    parser.addoption(
        "--dion2-trace-profile-memory",
        action=BooleanOptionalAction,
        default=False,
        help="Record tensor memory allocations in Torch Profiler traces",
    )
    parser.addoption(
        "--dion2-trace-with-stack",
        action=BooleanOptionalAction,
        default=False,
        help="Record Python source stacks in Torch Profiler traces",
    )
    parser.addoption(
        "--dion2-trace-with-flops",
        action=BooleanOptionalAction,
        default=False,
        help="Estimate supported operator FLOPs in Torch Profiler traces",
    )
    parser.addoption(
        "--dion2-trace-with-modules",
        action=BooleanOptionalAction,
        default=True,
        help="Record module hierarchy in Torch Profiler traces",
    )
    parser.addoption(
        "--dion2-trace-export-stacks",
        choices=("none", "cpu", "cuda", "both"),
        default="none",
        help="Export collapsed CPU and/or CUDA stack files (also enables stack capture)",
    )
    parser.addoption(
        "--dion2-trace-wait-steps",
        type=int,
        default=0,
        help="Torch Profiler schedule wait steps",
    )
    parser.addoption(
        "--dion2-trace-warmup-steps",
        type=int,
        default=1,
        help="Torch Profiler schedule warmup steps",
    )
    parser.addoption(
        "--dion2-trace-active-steps",
        type=int,
        default=1,
        help="Torch Profiler schedule active capture steps",
    )
