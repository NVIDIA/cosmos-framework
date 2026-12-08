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
