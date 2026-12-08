# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pickle
import re
from typing import Optional


def pkl_decoder(key: str, data: bytes) -> Optional[dict]:
    r"""
    Function to decode a pkl file.
    Args:
        key: Data key.
        data: Data dict.
    """
    extension = re.sub(r".*[.]", "", key)
    if extension == "pkl" or extension == "pickle":
        data_dict = pickle.loads(data)
        return data_dict
    else:
        return None
