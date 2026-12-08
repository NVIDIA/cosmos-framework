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

"""Supplemental radar reconstruction KPIs.

Every module here is pure numpy/scipy over point arrays, cell arrays, or grids
and imports nothing from the tokenizer package, so the functions can move into
RadarBench unchanged. Tokenizer decoding and file loading live in
``tools/evaluate_native.py``. Existing training metrics and RadarBench KPIs are
not modified; the one-to-one matching here is deliberately distinct from
RadarBench's nearest-neighbour ``return_precision``/``return_recall``.
"""
