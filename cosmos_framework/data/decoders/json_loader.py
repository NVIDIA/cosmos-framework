# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import re
from typing import Optional


def json_decoder(key: str, data: bytes) -> Optional[dict]:
    r"""
    Function to decode a json file.
    Args:
        key: Data key.
        data: Data dict.
    """
    extension = re.sub(r".*[.]", "", key)
    if extension == "json":
        data_dict = json.loads(data)
        return data_dict
    else:
        return None
