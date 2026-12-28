# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Runtime backends.

Collect tests as package modules so pytest does not prepend this directory
to sys.path, where torch.py would shadow PyTorch in spawned workers.
"""
