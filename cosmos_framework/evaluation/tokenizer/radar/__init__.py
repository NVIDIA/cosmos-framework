# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Supplemental radar reconstruction KPIs.

Every module here is pure numpy/scipy over point arrays, cell arrays, or grids
and imports nothing from the tokenizer package, so the functions can move into
RadarBench unchanged. Tokenizer decoding and file loading live in
``tools/evaluate_native.py``. Existing training metrics and RadarBench KPIs are
not modified; the one-to-one matching here is deliberately distinct from
RadarBench's nearest-neighbour ``return_precision``/``return_recall``.
"""
