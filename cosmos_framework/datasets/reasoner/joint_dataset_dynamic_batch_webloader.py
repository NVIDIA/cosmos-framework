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

"""
A joint dataloader that mixes multiple webdataset datasets on-the-fly
using sampling ratios, while relying on the normal `webdataset.WebLoader`
so that all the existing features (prefetch, persistent workers, etc.)
continue to work.

Example
-------
>>> dataloader_cfg = {
...     "understanding": {"dataset": understanding_dataset_cfg, "ratio": 1},
...     "reasoning":     {"dataset": reasoning_dataset_cfg,     "ratio": 3},
... }
>>> loader = JointDatasetWebLoader(dataloader_cfg, batch_size=4, num_workers=12)

This replaces the previous `IterativeJointDataLoaderFloatRatio`, avoiding
nested DataLoaders and therefore the extra IPC overhead.
"""

from __future__ import annotations

import os
import random
from collections import deque
from enum import Enum
from typing import Deque, Dict, List, Optional, Union

import torch
import webdataset
from transformers import AutoConfig

from cosmos_framework.checkpoint.formats.huggingface_vlm import (
    maybe_download_hf_model_from_s3,
    resolve_hf_model_store,
)
from cosmos_framework.configs.core import instantiate
from cosmos_framework.data.reasoner.batching.legacy_flop_calculator import FlopCalculator
from cosmos_framework.datasets.reasoner.collate_fn import custom_collate
from cosmos_framework.runtime.logging import log


def _tok_len(s: Dict, key: str = "input_ids") -> int:
    return len(s[key])


# enum for modality
class Modality(Enum):
    IMAGE = "image"
    VIDEO = "video"
    TEXT = "text"


class _JointIterableDataset(torch.utils.data.IterableDataset):
    """An ``IterableDataset`` that interleaves several underlying datasets.

    Parameters
    ----------
    datasets_cfg : Dict[str, Dict[str, Union[int, object]]]
        Mapping from a logical dataset name to a dictionary with keys::

            {
                "dataset": <Hydra-config or already constructed dataset>,
                "ratio":   <int | float sampling weight>
            }

        The *dataset* entry can be one of:
            • a Hydra/omegaconf config that builds an
              ``cosmos_framework.data.webdataset.webdataset.Dataset``;
            • an already instantiated ``Dataset`` object;
            • a plain ``webdataset.WebDataset``;
            • *optionally* a ``torch.utils.data.DataLoader`` – in that case we
              fall back to its ``.dataset`` attribute.
    """

    def __init__(
        self,
        datasets_cfg: Dict[str, Dict[str, Union[int, object]]],
        max_batch_size: int = 8,  # cap if desired (e.g., 64)
        pool_size: int = 16,
        max_tokens_in_batch: int = 16_000,
        long_threshold: int = 6400,  # >= this => emit as singleton
        length_key: str = "input_ids",
        batching_strategy: str = "prefer_closest",  # "prefer_first" or "prefer_closest"
        # FLOP-based batching parameters
        enable_flop_based_batching: bool = False,
        target_runtime_seconds: float = 3.0,
        model_name_or_path=None,  # Qwen3VLConfig for FLOP calculation
        credentials="credentials/s3_training.secret",
        bucket="bucket",
        fitted_slope: float = 5.078355e-12,  # ms/FLOP from fitted curve
        fitted_intercept: float = 133.88,  # ms from fitted curve
        max_flops: Optional[float] = None,  # If None, computed from target_runtime_seconds
    ):
        super().__init__()

        credentials, bucket = resolve_hf_model_store(credentials, bucket)
        if model_name_or_path:
            if os.path.isdir(model_name_or_path):
                model_name_or_path_local = model_name_or_path
            else:
                model_name_or_path_local = maybe_download_hf_model_from_s3(
                    model_name_or_path, credentials, bucket, include_model_weights=False
                )
            self.model_name_or_path_local = model_name_or_path_local

        model_config = AutoConfig.from_pretrained(model_name_or_path_local, trust_remote_code=True)

        self.max_tokens_in_batch = max_tokens_in_batch
        self.pool_size = pool_size
        self.long_threshold = long_threshold
        self.max_batch_size = max_batch_size
        self.length_key = length_key
        self.batching_strategy = batching_strategy

        # FLOP-based batching
        self.enable_flop_based_batching = enable_flop_based_batching
        self.flop_calculator = None

        if enable_flop_based_batching:
            assert model_config is not None, "model_config is required for FLOP-based batching"

            self.flop_calculator = FlopCalculator(
                config=model_config,
                batch_multiplier=3.0,
                fitted_slope=fitted_slope,
                fitted_intercept=fitted_intercept,
            )

            # Compute max_flops if not provided
            if max_flops is None:
                self.max_flops = self.flop_calculator.compute_max_flops_for_runtime(target_runtime_seconds)
            else:
                self.max_flops = max_flops

            log.info(f"FLOP-based batching enabled:")
            log.info(f"  Target runtime: {target_runtime_seconds}s")
            log.info(f"  Max FLOPs: {self.max_flops:.2e}")
            log.info(f"  Fitted curve: runtime_ms = {fitted_slope:.2e} * flops + {fitted_intercept:.2f}")
        else:
            self.max_flops = None
            log.info(f"Token-based batching enabled: max_tokens_in_batch={max_tokens_in_batch}")

        assert batching_strategy in ["prefer_first", "prefer_closest"], (
            f"batching_strategy must be 'prefer_first' or 'prefer_closest', got {batching_strategy}"
        )

        self._pool: Deque[Dict] = deque()

        self._dataset_names: List[str] = []
        self._ratios: List[float] = []
        self._datasets: List[torch.utils.data.IterableDataset] = []

        for name, cfg in datasets_cfg.items():
            assert {
                "ratio",
                "dataset",
            } <= cfg.keys(), f"Each entry must have 'dataset' and 'ratio' keys: {name} -> {cfg.keys()}"

            ratio = cfg["ratio"]
            if ratio == 0:
                log.info(f"Skipping dataset {name} with ratio {ratio}")
                continue
            dataset_cfg = cfg["dataset"]

            # Build / unwrap the dataset
            ds = (
                instantiate(dataset_cfg)
                if not isinstance(dataset_cfg, (torch.utils.data.IterableDataset, torch.utils.data.DataLoader))
                else dataset_cfg
            )  # type: ignore[arg-type]

            # If we accidentally instantiated a DataLoader, unwrap its dataset
            if isinstance(ds, torch.utils.data.DataLoader):
                ds = ds.dataset  # unwrap – but warn user this is sub-optimal

            # imaginaire Dataset wrapper has build_dataset(); call it to get a WebDataset object
            log.info(f"Building dataset {name}")
            if hasattr(ds, "build_dataset") and callable(getattr(ds, "build_dataset")):
                ds = ds.build_dataset()

            assert isinstance(ds, torch.utils.data.IterableDataset), (
                f"Expected an IterableDataset, got type {type(ds)} for {name}"
            )

            self._dataset_names.append(name)
            self._ratios.append(float(ratio))
            self._datasets.append(ds)
            log.info(f"Added dataset {name} with ratio {ratio}")
        log.info(f"added data: {datasets_cfg.keys()}")
        assert len(self._datasets) > 0, "No datasets added"

        # Length is approximate – just for tqdm / len(loader)
        self._data_len: int = sum(int(getattr(ds, "total_images", 0)) for ds in self._datasets)
        if self._data_len == 0:
            # Fallback: make up a large number so __len__ does not raise
            self._data_len = 10**12
        self.iterators = [iter(ds) for ds in self._datasets]

    def _max_tokens_in_batch(self, cur_max):
        if cur_max < 1000:
            max_tokens_in_batch = self.max_tokens_in_batch
        else:
            max_tokens_in_batch = self.max_tokens_in_batch // 2
        return max_tokens_in_batch

    # ---------------------------------------------------------------------
    # PyTorch Dataset API
    # ---------------------------------------------------------------------
    def __len__(self) -> int:  # type: ignore[override]
        return self._data_len

    def get_seq_length(self, sample: dict) -> int:
        """Get the sequence length of a sample."""
        return len(sample["input_ids"])

    def _get_next_sample(self) -> dict:
        """Get the next sample from dataloaders or cache."""

        # Otherwise get from dataloaders
        index_id = random.choices(range(len(self.iterators)), weights=self._ratios, k=1)[0]
        curr_dataset = self.iterators[index_id]
        # output = next(curr_dataset)

        try:
            output = next(curr_dataset)
        except StopIteration:
            # The iterable exhausted – refresh iterator and continue
            log.critical(f"dataset {self._dataset_names[index_id]} exhausted")
            log.info(f"!!!!! dataset {self._dataset_names[index_id]} exhausted")
            self.iterators[index_id] = iter(self._datasets[index_id])
            output = next(curr_dataset)
        return output

    def _fill_pool(self):
        while len(self._pool) < self.pool_size:
            self._pool.append(self._get_next_sample())

    def _padded_cost(self, cur_max: int, k: int) -> int:
        # total padded tokens for k samples at current max length
        return cur_max * k

    def _get_modality(self, sample: Dict) -> Modality:
        if "pixel_values" in sample:
            return Modality.IMAGE
        elif "pixel_values_videos" in sample:
            return Modality.VIDEO
        else:
            return Modality.TEXT

    def _best_fit_batch(self) -> List[Dict]:
        """
        Build one batch using the specified batching strategy.

        Strategies:
        - prefer_first: Seed with oldest item (FIFO), then add candidates that minimize padding
        - prefer_closest: Among all valid items, pick the one with minimal padding increase

        Batching mode:
        - Token-based: Uses max_tokens_in_batch budget
        - FLOP-based: Uses max_flops budget
        """
        self._fill_pool()
        seed = self._pool.popleft()
        seed_modality = self._get_modality(seed)
        L0 = _tok_len(seed, self.length_key)

        if self.enable_flop_based_batching:
            # FLOP-based batching logic
            seed_flops = self.flop_calculator.compute_single_sample_flops(seed)

            # Check if seed alone exceeds FLOP budget OR token budget (to avoid OOM)
            if seed_flops >= self.max_flops or L0 >= self.long_threshold or L0 >= self._max_tokens_in_batch(L0):
                if seed_flops >= self.max_flops:
                    log.debug(f"Single sample exceeds FLOP budget: {seed_flops:.2e} >= {self.max_flops:.2e}")
                if L0 >= self._max_tokens_in_batch(L0):
                    log.debug(f"Single sample exceeds token budget: {L0} >= {self._max_tokens_in_batch(L0)}")
                return [seed]

            chosen = [seed]
            cur_flops = seed_flops
            cur_max = L0  # Track max token length for constraint checking
        else:
            # Token-based batching logic (original)
            # Very long? Emit alone (or truncate upstream if you prefer)
            if L0 >= self.long_threshold or L0 >= self._max_tokens_in_batch(L0):
                return [seed]

            chosen = [seed]
            cur_max = L0
            cur_tokens = self._padded_cost(cur_max, len(chosen))

        # log all length in the pool
        msg = "item length:"
        for item in self._pool:
            msg += f" {_tok_len(item, self.length_key)} "

        # Greedy best-fit: pick item that minimally increases cost
        while self._pool:
            # Optionally stop if you hit a batch-size cap
            if self.max_batch_size and len(chosen) >= self.max_batch_size:
                break

            if self.enable_flop_based_batching:
                # FLOP-based: find best candidate based on FLOP budget AND token budget
                best_idx = self._find_best_candidate_flop(chosen, seed_modality, cur_max)
            else:
                # Token-based: use original logic
                best_idx = self._find_best_candidate(cur_max, len(chosen), seed_modality)

            # No candidate fits within budget
            if best_idx is None:
                break

            # Take the best-fitting candidate and remove from pool
            cand = self._remove_from_pool(best_idx)
            chosen.append(cand)

            if self.enable_flop_based_batching:
                cur_flops = self.flop_calculator.compute_batch_flops(chosen)
                cur_max = max(cur_max, _tok_len(cand, self.length_key))  # Update max length
            else:
                cur_max = max(cur_max, _tok_len(cand, self.length_key))
                cur_tokens = self._padded_cost(cur_max, len(chosen))

        msg += "chosen length:"
        for item in chosen:
            msg += f" {_tok_len(item, self.length_key)} "

        if self.enable_flop_based_batching:
            batch_flops = self.flop_calculator.compute_batch_flops(chosen)
            estimated_runtime_ms = self.flop_calculator.estimate_runtime_ms(batch_flops)
            log.debug(
                f"{msg} | {len(chosen)} samples, {batch_flops:.2e} FLOPs, "
                f"~{estimated_runtime_ms:.0f}ms ({estimated_runtime_ms / 1000:.2f}s)"
            )
        else:
            log.debug(msg)

        return chosen

    def _find_best_candidate(self, cur_max: int, num_chosen: int, seed_modality: Modality) -> Optional[int]:
        """
        Find the best candidate index based on the batching strategy.

        Parameters
        ----------
        cur_max : int
            Current maximum sequence length in the batch
        num_chosen : int
            Number of items already chosen

        Returns
        -------
        Optional[int]
            Index of best candidate in pool, or None if no candidate fits
        """
        if self.batching_strategy == "prefer_first":
            return self._find_best_candidate_prefer_first(cur_max, num_chosen, seed_modality)
        else:  # prefer_closest
            return self._find_best_candidate_prefer_closest(cur_max, num_chosen, seed_modality)

    def _find_best_candidate_prefer_first(
        self, cur_max: int, num_chosen: int, seed_modality: Modality
    ) -> Optional[int]:
        """
        Find best candidate by iterating from first to last in pool.
        Returns the first candidate that fits within budget and minimizes padding.
        """
        best_idx = None
        best_new_tokens = None

        for idx, cand in enumerate(self._pool):
            # if the modality is different from the seed, skip
            if self._get_modality(cand) != seed_modality:
                continue
            L = _tok_len(cand, self.length_key)
            new_max = max(cur_max, L)
            new_tokens = self._padded_cost(new_max, num_chosen + 1)

            if new_tokens <= self._max_tokens_in_batch(cur_max):
                if best_new_tokens is None or new_tokens < best_new_tokens:
                    best_new_tokens = new_tokens
                    best_idx = idx

        return best_idx

    def _find_best_candidate_prefer_closest(
        self, cur_max: int, num_chosen: int, seed_modality: Modality
    ) -> Optional[int]:
        """
        Find best candidate by selecting the one with closest length to current max.
        Among valid candidates, picks the one that minimizes padding waste.
        """
        best_idx = None
        best_new_tokens = None
        smallest_length_diff = None

        for idx, cand in enumerate(self._pool):
            # if the modality is different from the seed, skip
            if self._get_modality(cand) != seed_modality:
                continue
            L = _tok_len(cand, self.length_key)
            new_max = max(cur_max, L)
            new_tokens = self._padded_cost(new_max, num_chosen + 1)

            if new_tokens <= self._max_tokens_in_batch(cur_max):
                length_diff = abs(L - cur_max)
                # Prefer candidates with closer length to current max
                if (
                    best_new_tokens is None
                    or new_tokens < best_new_tokens
                    or (new_tokens == best_new_tokens and length_diff < smallest_length_diff)
                ):
                    best_new_tokens = new_tokens
                    best_idx = idx
                    smallest_length_diff = length_diff

        return best_idx

    def _find_best_candidate_flop(self, chosen: List[Dict], seed_modality: Modality, cur_max: int) -> Optional[int]:
        """
        Find best candidate that fits within FLOP budget AND token budget.

        Args:
            chosen: Current chosen samples in batch
            seed_modality: Modality of seed sample
            cur_max: Current maximum token length in batch

        Returns:
            Index of best candidate in pool, or None if no candidate fits
        """
        best_idx = None
        best_flops = None
        smallest_len_diff = None

        chosen_max_len = max(len(s["input_ids"]) for s in chosen)

        for idx, cand in enumerate(self._pool):
            # Match modality
            if self._get_modality(cand) != seed_modality:
                continue

            cand_len = len(cand["input_ids"])
            new_max = max(cur_max, cand_len)
            new_tokens = self._padded_cost(new_max, len(chosen) + 1)

            # Check token constraint first (avoid OOM)
            if new_tokens > self._max_tokens_in_batch(cur_max):
                continue

            # Compute FLOPs if we add this candidate
            test_batch = chosen + [cand]
            new_flops = self.flop_calculator.compute_batch_flops(test_batch)

            # Check if fits in FLOP budget
            if new_flops <= self.max_flops:
                len_diff = abs(cand_len - chosen_max_len)

                if self.batching_strategy == "prefer_closest":
                    # Prefer candidates with similar length (minimize padding)
                    if best_idx is None or len_diff < smallest_len_diff:
                        best_idx = idx
                        best_flops = new_flops
                        smallest_len_diff = len_diff
                else:  # prefer_first
                    # Take first candidate that fits
                    if best_idx is None:
                        best_idx = idx
                        best_flops = new_flops
                        break

        return best_idx

    def _remove_from_pool(self, idx: int) -> Dict:
        """
        Efficiently remove item at index from pool.

        Parameters
        ----------
        idx : int
            Index of item to remove

        Returns
        -------
        Dict
            Removed item
        """
        if idx == 0:
            return self._pool.popleft()
        elif idx == len(self._pool) - 1:
            return self._pool.pop()
        else:
            # rotate trick for O(1) pops from either end
            self._pool.rotate(-idx)
            item = self._pool.popleft()
            self._pool.rotate(idx)
            return item

    def __iter__(self):
        while True:
            batch = self._best_fit_batch()
            batch = custom_collate(batch)
            yield batch


class JointDatasetDynamicBatchingWebLoader(webdataset.WebLoader):
    """A :class:`webdataset.WebLoader` that mixes multiple datasets without nesting.
    Dynamic batching is used to batch the data based on the sequence length.

    Notes
    -----
    • Inherits all keyword arguments from :class:`webdataset.WebLoader`.
    • ``__len__`` returns the (approximate) combined size so that frameworks
      expecting a length (e.g. Lightning, Imaginaire Trainer) continue to work.
    """

    def __init__(
        self,
        datasets_cfg: Dict[str, Dict[str, Union[int, object]]],
        max_tokens_in_batch: int = 16000,
        batching_strategy: str = "prefer_closest",
        pool_size: int = 32,
        max_batch_size: int = 1,
        length_key: str = "input_ids",
        long_threshold: int = 6400,
        # FLOP-based batching parameters
        enable_flop_based_batching: bool = False,
        target_runtime_seconds: float = 3.0,
        model_name_or_path=None,
        fitted_slope: float = 5.078355e-12,
        fitted_intercept: float = 133.88,
        max_flops: Optional[float] = None,
        *args,
        **kwargs,
    ):
        # Extract credentials and bucket from kwargs (needed for _JointIterableDataset but not WebLoader)
        credentials = kwargs.pop("credentials", "credentials/s3_training.secret")
        bucket = kwargs.pop("bucket", "bucket")
        # Remove 'dataloaders' if present - it's meant for IterativeJointDataLoader, not this class
        kwargs.pop("dataloaders", None)

        joint_dataset = _JointIterableDataset(
            datasets_cfg,
            max_tokens_in_batch=max_tokens_in_batch,
            pool_size=pool_size,
            max_batch_size=max_batch_size,
            length_key=length_key,
            long_threshold=long_threshold,
            batching_strategy=batching_strategy,
            # Pass FLOP-based batching parameters
            enable_flop_based_batching=enable_flop_based_batching,
            target_runtime_seconds=target_runtime_seconds,
            model_name_or_path=model_name_or_path,
            fitted_slope=fitted_slope,
            fitted_intercept=fitted_intercept,
            max_flops=max_flops,
            # Pass credentials and bucket to dataset
            credentials=credentials,
            bucket=bucket,
        )
        self._data_len = len(joint_dataset)
        super().__init__(joint_dataset, *args, **kwargs)

    # Train-loop helper ---------------------------------------------------
    def __len__(self) -> int:  # type: ignore[override]
        return self._data_len
