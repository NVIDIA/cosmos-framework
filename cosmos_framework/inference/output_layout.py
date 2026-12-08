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
"""Where one sample's artifacts live under ``<output_dir>/<name>``.

A single-output sample writes directly into its sample directory (``<name>/vision.*``, the layout the public
CLI documents); a ``num_outputs > 1`` sample writes one ``<name>/<i>/`` directory per output
(``preprocessing/samples.py``). Every directory a sample is written to holds its ``sample_args.json`` receipt
(``inferencer.py``), which names the sample and the directory it was written to, so the receipt tells a sample
directory from an output-index directory. Readers that want "the" output of a sample use
:func:`single_output_dir`, which also accepts the earlier ``<name>/0/`` layout of single-output runs."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

SAMPLE_RECEIPT = "sample_args.json"


def output_dirs(sample_dir: Path) -> list[Path]:
    """Every output directory of a sample, in output-index order; the sample directory itself for a single output."""
    indexed = sorted((p for p in sample_dir.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    return indexed or [sample_dir]


def single_output_dir(sample_dir: Path) -> Path:
    """The directory holding a single-output sample's artifacts: ``<name>/`` or, for an older run, ``<name>/0/``.

    A run of the current layout leaves its receipt in ``<name>/`` and does not clear a ``<name>/0/`` that an earlier
    or multi-output run left in the same place, so the sample directory wins whenever it holds a receipt.
    """
    indexed = sample_dir / "0"
    if (sample_dir / SAMPLE_RECEIPT).is_file() or not indexed.is_dir():
        return sample_dir
    return indexed


def is_output_index_dir(directory: Path) -> bool:
    """Whether a numerically named ``directory`` is one output of a sample (``<name>/<i>/``) rather than a sample.

    Sample names may be numeric (``t2v/123/vision.mp4``), so the name alone does not decide. The receipt does: an
    output-index directory was written as ``<...>/<name>/<i>``, a sample directory as ``<...>/<name>``. A directory
    without a readable receipt (media copied on its own) keeps the reading of the earlier layout, an output index.
    """
    if not directory.name.isdigit():
        return False
    try:
        receipt = json.loads((directory / SAMPLE_RECEIPT).read_text())
    except (OSError, ValueError):
        return True
    name, written_to = receipt.get("name"), receipt.get("output_dir")
    if not isinstance(name, str) or not isinstance(written_to, str):
        return True
    name_parts = PurePosixPath(name).parts
    written_parts = Path(written_to).parts
    as_sample = written_parts[-len(name_parts) :] == name_parts
    as_output = written_parts[-len(name_parts) - 1 : -1] == name_parts
    return as_output or not as_sample
