# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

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
