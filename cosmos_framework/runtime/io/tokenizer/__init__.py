# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tokenizer utility helpers."""

# Keep this initializer dependency-light. Launcher scripts import
# ``cosmos_framework.runtime.io.tokenizer.uniae_paths`` before training dependencies such
# as Torch are installed, so utility symbols should be imported from their
# concrete submodules instead of re-exported here.
