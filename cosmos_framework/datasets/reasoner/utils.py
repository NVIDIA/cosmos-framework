# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import attr


@attr.define(slots=False)
class DataSource:
    """DataSource configuration for Eagle datasets."""

    wdinfo_path: dict[str, str]
    text_keys: list[str]
    media_keys: list[str] | None = None
    bucket_name: str | None = None
    text_only: bool = False
    total_key_count: int = 1
    num_urls: int | None = None
