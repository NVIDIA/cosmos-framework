# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Persisted UniAE U0 experiment-module identities (SPEC CP-4b, I-4f).

Every U0 manifest stores ``metadata.experiment_module``, the dotted path of the legacy experiment that
materialized it. ``checkpoint/uniae/u0_checkpoint.py`` compares that stored value with the expected one and
admits exactly one legacy package move: a value under ``legacy`` matches the same experiment under ``current``.
The values are compared as strings only; nothing imports, locates or instantiates them.
"""

__all__ = ["UNIAE_U0_EXPERIMENT_MODULE_PREFIXES"]

UNIAE_U0_EXPERIMENT_MODULE_PREFIXES = {
    "legacy": "projects.cosmos3.tokenizer.configs.experiment.",
    "current": "projects.cosmos3.tokenizer.uniae.configs.experiment.",
}
