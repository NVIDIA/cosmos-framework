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

"""Construction scope for inspecting model architecture during checkpoint conversion."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_architecture_only: ContextVar[bool] = ContextVar("architecture_only_model_construction", default=False)


def is_architecture_only_model_construction() -> bool:
    """Whether construction may skip execution-backend availability checks."""
    return _architecture_only.get()


@contextmanager
def architecture_only_model_construction() -> Iterator[None]:
    """Skip runtime backend checks for architecture inspection, without changing model config.

    Callers must separately arrange empty-weight construction and must not execute
    the resulting model. Normal training and inference must keep backend validation.
    """
    token = _architecture_only.set(True)
    try:
        yield
    finally:
        _architecture_only.reset(token)
