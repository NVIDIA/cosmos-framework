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

"""Per-sample random-number isolation for Lance augmentation pipelines."""

import hashlib
import json
import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch

LANCE_SAMPLE_RNG_SEED_KEY = "_lance_sample_rng_seed"
LANCE_SAMPLE_RESUME_CURSOR_KEY = "_lance_sample_resume_cursor"
# Where a replayed row sits: (logical worker, workers, pass index, row position in the pass); see lance_multiview_replay.
LANCE_REPLAY_POSITION_KEY = "__lance_replay_position__"
_TORCH_SEED_MASK = (1 << 63) - 1
_NUMPY_SEED_MODULUS = 1 << 32


def derive_order_pass_sample_seed(*, order_seed: int, pass_index: int, sample_id: object) -> int:
    """The augmentation seed of a sample of the seeded ``wds_shard`` order: ``sha256("<seed>:<pass>:<sample id>")``.

    The rule of tracked change's ``LanceDeterministicOrder.sample_seed`` and main's Sync 7 radar reader, so a run of that order
    draws the same augmentations for the same row and pass whichever of the two readers built it, and a checkpoint of
    either continues with the same draws.
    """
    digest = hashlib.sha256(f"{int(order_seed)}:{int(pass_index)}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & _TORCH_SEED_MASK


def derive_lance_sample_seed(
    *,
    base_seed: int,
    pass_index: int,
    slot: int,
    source_name: str,
    source_variant: str,
    sample_id: object,
) -> int:
    """Derive a stable augmentation seed from one sample's Lance stream identity."""
    if base_seed < 0:
        raise ValueError(f"base_seed must be non-negative, got {base_seed}.")
    if pass_index < 0:
        raise ValueError(f"pass_index must be non-negative, got {pass_index}.")
    if slot < 0:
        raise ValueError(f"slot must be non-negative, got {slot}.")

    payload = json.dumps(
        [base_seed, pass_index, slot, source_name, source_variant, str(sample_id)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & _TORCH_SEED_MASK


def attach_lance_sample_seed(
    sample: dict,
    *,
    base_seed: int,
    pass_index: int,
    slot: int,
    source_name: str,
    source_variant: str,
) -> dict:
    """Attach the private deterministic augmentation seed consumed by the Lance provider."""
    sample[LANCE_SAMPLE_RNG_SEED_KEY] = derive_lance_sample_seed(
        base_seed=base_seed,
        pass_index=pass_index,
        slot=slot,
        source_name=source_name,
        source_variant=source_variant,
        sample_id=sample.get("__key__", ""),
    )
    return sample


@contextmanager
def isolated_sample_rng(seed: int) -> Iterator[None]:
    """Temporarily seed Python, NumPy, and Torch CPU RNGs for one sample."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}.")

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()  # [N_rng_state]
    try:
        random.seed(seed)
        np.random.seed(seed % _NUMPY_SEED_MODULUS)
        torch.random.default_generator.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
