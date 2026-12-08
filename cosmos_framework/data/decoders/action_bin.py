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
