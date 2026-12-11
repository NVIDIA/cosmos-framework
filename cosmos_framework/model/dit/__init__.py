# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""LLM-backbone DiT models.

Keep this package import-light: Hydra config registration imports parent
packages during test collection, and heavy optional dependencies are loaded by
the concrete model module only when needed.
"""
