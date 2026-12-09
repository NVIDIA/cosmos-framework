# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Local DCP metadata decoding: allow-listed unpickling, across the Python 3.13 pathlib module move."""

from cosmos_framework.checkpoint.safe_dcp import SafeFileSystemReader


class FileSystemReader(SafeFileSystemReader):
    """Keep the native reader while accepting Python 3.13 PosixPath metadata and refusing other globals."""
