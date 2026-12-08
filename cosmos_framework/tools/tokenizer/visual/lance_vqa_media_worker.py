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
"""Isolated exact-range transport for tokenizer Lance VQA media.

The unified tokenizer initializes CUDA, NCCL, and a large model before its
first VQA sample. Both botocore and a second in-process Rust HTTP runtime can
then stop making progress even though the same request is healthy from a clean
process. This deliberately small worker owns no CUDA or distributed state. It
uses the Rust object-store implementation already used by Lance and exchanges
validated requests with the trainer over a private inherited socket.
"""

from __future__ import annotations

import argparse
from multiprocessing.connection import Connection
from pathlib import Path

from cosmos_framework.data.tokenizer.visual.lance_vqa_media_worker import serve_vqa_media_requests


def _parse_args() -> argparse.Namespace:
    """Parse the private worker command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection-fd", required=True, type=int)
    parser.add_argument("--credential-path", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    """Attach to the inherited socket and serve exact media requests."""
    args = _parse_args()
    if args.connection_fd < 0:
        raise ValueError("--connection-fd must be nonnegative.")
    serve_vqa_media_requests(Connection(args.connection_fd), args.credential_path)


if __name__ == "__main__":
    main()
