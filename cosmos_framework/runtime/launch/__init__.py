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

"""Process-level launch: runtime init (extracted from ImaginaireTrainer.__init__), seeding, watchdog, compile options."""

from importlib import import_module as _import_module
from typing import Any as _Any

_PROCESS_EXPORTS = frozenset(
    {
        "inspect",
        "os",
        "random",
        "np",
        "torch",
        "dist",
        "INTERNAL",
        "LazyConfig",
        "distributed",
        "distributed_init",
        "initialize_one_logger_from_imaginaire_config",
        "log",
        "Color",
        "parallel_state",
        "USE_MEGATRON",
        "print_environ_variables",
        "set_random_seed",
        "timeout_handler",
        "set_torch_compile_options",
        "init_runtime",
    }
)


def __getattr__(name: str) -> _Any:
    if name == "__all__":
        process = _import_module("cosmos_framework.runtime.launch.process")
        return [key for key in vars(process) if not key.startswith("_")]
    if name not in _PROCESS_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_import_module("cosmos_framework.runtime.launch.process"), name)
