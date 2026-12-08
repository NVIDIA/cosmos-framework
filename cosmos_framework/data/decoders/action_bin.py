# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import re

import numpy as np

from cosmos_framework.data.generator.action.action_binary import decode_action_bin


def action_bin_decoder(key: str, data: bytes) -> dict[str, np.ndarray] | None:
    r"""Decode a self-describing ``ACT2`` action-binary member (``.bin``).

    Mirrors :func:`imaginaire.datasets.webdataset.decoders.pickle.pkl_decoder`:
    returns the decoded dict for a matching extension, otherwise ``None`` so the
    WebDataset decoder chain can try the next handler.

    Args:
        key: Data key (WebDataset member name, e.g. ``"<uuid>.bin"``).
        data: Raw member bytes.
    """
    extension = re.sub(r".*[.]", "", key)
    if extension == "bin":
        return decode_action_bin(data)
    return None
