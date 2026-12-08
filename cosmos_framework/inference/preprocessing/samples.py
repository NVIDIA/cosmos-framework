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

"""Original output indexing and stable fallback seed behavior."""

import hashlib
from collections.abc import Sequence

from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs


def _fallback_seed(sample_args: OmniSampleArgs) -> int:
    """Stable per-sample fallback seed used when ``sample_args.seed is None``.

    We derive the seed deterministically from the sample's identity
    (``name`` + ``output_dir``) instead of calling ``random.randint``, because
    each rank of a CP / CFG-parallel replica must agree on the seed: the
    sampler uses it to draw the initial noise, and divergent noise across
    ranks corrupts the collective denoising loop.  Independent calls to
    Python's global ``random`` module (which is what the previous code did)
    return different values on different ranks unless the user has separately
    seeded it identically everywhere, which is easy to forget.

    The returned int fits in 31 bits so it's safe to pass to any downstream
    API expecting a non-negative ``int32`` seed.
    """
    identity = f"{sample_args.name}|{sample_args.output_dir}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(identity).digest()[:4], "big") & 0x7FFFFFFF


def _finalize_sample_args_list(sample_args_list: Sequence[OmniSampleArgs]) -> list[OmniSampleArgs]:
    """Validate and output-index a list of sample args.

    Behavior is per-sample, so adding samples to (or removing them from) the
    input list never changes how the *other* samples are handled:

    - ``num_outputs == 1`` samples are passed through unchanged: their
      artifacts live directly under ``output_dir`` (``<output_dir>/<name>/vision.*``),
      the layout the public CLI documents and downstream tools read. This also
      covers non-writing samples such as distributed padding.
    - ``num_outputs > 1`` samples with an ``output_dir`` are expanded into
      ``num_outputs`` fresh deep-copies. Each copy gets ``num_outputs = 1``, a
      unique ``output_dir = original / "{i}"``, and a per-output seed
      (``original_seed + i`` if a base seed was provided, else ``None``).

    Args:
        sample_args_list: Input samples; may freely mix ``num_outputs == 1``
            and ``num_outputs > 1`` entries.

    Returns:
        New list of ``OmniSampleArgs`` in input order. Expanded multi-output
        entries are fresh deep-copies; single-output entries are the originals.

    Raises:
        ValueError: If any sample has ``num_outputs > 1`` but no
            ``output_dir`` (we can't form per-output subdirectories without
            one).
    """
    finalized_sample_args_list: list[OmniSampleArgs] = []
    for sample_args in sample_args_list:
        seed = sample_args.seed
        num_outputs = sample_args.num_outputs
        output_dir = sample_args.output_dir

        if num_outputs == 1:
            finalized_sample_args_list.append(sample_args)
            continue
        if output_dir is None:
            raise ValueError(
                f"num_outputs={num_outputs} requires output_dir to be set "
                f"(sample name={sample_args.name!r}); cannot create "
                "per-output subdirectories"
            )

        for i in range(num_outputs):
            sample_args_i = sample_args.model_copy(deep=True)
            sample_args_i.seed = (seed + i) if seed is not None else None
            sample_args_i.num_outputs = 1
            sample_args_i.output_dir = output_dir / f"{i}"
            finalized_sample_args_list.append(sample_args_i)

    return finalized_sample_args_list
