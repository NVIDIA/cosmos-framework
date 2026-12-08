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

"""Evaluation dataloader for cosmos3 tokenizer.

Provides a dataloader that iterates through multiple evaluation datasets,
yielding (dataset_name, batch_iterator) tuples for each dataset.

Example usage with LazyCall:
    ```python
    from imaginaire.lazy_config import LazyCall as L
    from projects.cosmos3.tokenizer.uniae.datasets import (
        EvaluateDataloader,
        create_webdataset_dataloader,
    )

    eval_dataloader = L(EvaluateDataloader)(
        dataloaders={
            "image_text_p16": L(create_webdataset_dataloader)(
                data_sources=[...],
                batch_size=64,
            ),
            "image_rec_p16": L(create_webdataset_dataloader)(
                data_sources=[...],
                batch_size=64,
            ),
        },
        eval_order=["image_text_p16", "image_rec_p16"],
        max_batches_per_dataset=10,  # 10 batches per dataset
    )
    ```
"""

from __future__ import annotations

from typing import Any, Iterator

from cosmos_framework.configs.core import LazyDict, instantiate


class EvaluateDataloader:
    """A dataloader for evaluation that iterates through multiple datasets.

    This dataloader allows iterating through multiple evaluation datasets
    sequentially. Each dataset yields up to `max_batches_per_dataset` batches
    before moving to the next dataset.

    Args:
        dataloaders: Dictionary mapping dataset names to dataloader configs
            (LazyDict) or instantiated dataloaders.
        eval_order: Optional list specifying evaluation order. If None,
            uses dictionary order.
        max_batches_per_dataset: Maximum number of batches per dataset. Pass
            an int to use one cap for every dataset, or a dict keyed by dataset
            name with an optional "*" fallback. If None, uses the full
            dataloader length.
    """

    def __init__(
        self,
        dataloaders: dict[str, Any],
        eval_order: list[str] | None = None,
        max_batches_per_dataset: int | dict[str, int] | None = None,
    ) -> None:
        """Initialize the evaluation dataloader.

        Args:
            dataloaders: Dictionary of dataloader configs or instances.
            eval_order: Order to iterate through dataloaders.
            max_batches_per_dataset: Maximum batches per dataset.
        """
        # Instantiate dataloaders from LazyDict configs if needed
        self.dataloaders = {}
        for name, dl_config in dataloaders.items():
            if isinstance(dl_config, LazyDict):
                # LazyDict config - instantiate it
                dataloader = instantiate(dl_config)
            else:
                # Already instantiated dataloader
                dataloader = dl_config

            # Handle wrapper classes that have a .dataloader attribute
            if hasattr(dataloader, "dataloader"):
                self.dataloaders[name] = dataloader.dataloader
            else:
                self.dataloaders[name] = dataloader

        # Set evaluation order
        if eval_order is None:
            self.eval_order = list(self.dataloaders.keys())
        else:
            # Validate that all names in eval_order exist
            for name in eval_order:
                if name not in self.dataloaders:
                    raise ValueError(
                        f"Dataloader '{name}' specified in eval_order not found. "
                        f"Available: {list(self.dataloaders.keys())}"
                    )
            self.eval_order = eval_order

        self.max_batches_per_dataset = max_batches_per_dataset

        # Store dataset reference for compatibility
        first_dl = next(iter(self.dataloaders.values()))
        if hasattr(first_dl, "dataset"):
            self.dataset = first_dl.dataset
        else:
            self.dataset = first_dl

        # Get minimum batch size
        self.batch_size = self._get_min_batch_size()

    def _get_min_batch_size(self) -> int:
        """Get the minimum batch size across all dataloaders."""
        batch_sizes = []
        for dl in self.dataloaders.values():
            if hasattr(dl, "batch_size"):
                batch_sizes.append(dl.batch_size)
            elif hasattr(dl, "dataset") and hasattr(dl.dataset, "batch_size"):
                batch_sizes.append(dl.dataset.batch_size)
        return min(batch_sizes) if batch_sizes else 1

    def _get_max_batches_for_dataset(self, name: str) -> int | None:
        """Return the configured max-batch cap for one dataset."""
        if isinstance(self.max_batches_per_dataset, dict):
            max_batches = self.max_batches_per_dataset.get(name, self.max_batches_per_dataset.get("*"))
            return None if max_batches is None else int(max_batches)
        return self.max_batches_per_dataset

    def __iter__(self) -> "SequentialBatchIterator":
        """Return iterator that yields batches directly with task_type included."""
        return SequentialBatchIterator(self)

    def iter_datasets(self) -> "DatasetIterator":
        """Return iterator over datasets (for custom evaluation loops)."""
        return DatasetIterator(self)

    def _get_dataloader_length(self, name: str, dl: Any) -> int:
        """Get the length of a dataloader, handling WebDatasets without len().

        Args:
            name: Dataset name for context.
            dl: The dataloader.

        Returns:
            Number of batches, or max_batches_per_dataset if length is unknown.
        """
        try:
            length = len(dl)
            # Apply max_batches limit if set
            max_batches = self._get_max_batches_for_dataset(name)
            if max_batches is not None:
                # Skip limit for retrieval datasets
                if "retrieval" not in name.lower():
                    length = min(length, max_batches)
            return length
        except TypeError:
            # WebDataset or other iterable without len()
            max_batches = self._get_max_batches_for_dataset(name)
            if max_batches is not None:
                return max_batches
            # Return a default estimate for WebDatasets
            return 1000

    def __len__(self) -> int:
        """Return total number of batches across all dataloaders."""
        return sum(self._get_dataloader_length(name, dl) for name, dl in self.dataloaders.items())

    def get_batch_size(self) -> int:
        """Return the minimum batch size."""
        return self.batch_size

    def get_dataloader_lengths(self) -> dict[str, int]:
        """Return dictionary of dataloader lengths."""
        return {name: self._get_dataloader_length(name, dl) for name, dl in self.dataloaders.items()}


class SequentialBatchIterator:
    """Iterator that yields batches from dataloaders sequentially (one dataset at a time).

    Each dataset yields up to max_batches_per_dataset batches before moving to the next.
    """

    def __init__(self, evaluate_dataloader: EvaluateDataloader) -> None:
        """Initialize sequential batch iterator.

        Args:
            evaluate_dataloader: The parent EvaluateDataloader instance.
        """
        self.evaluate_dataloader = evaluate_dataloader
        self.current_dataset_idx = 0
        self.current_batch_iterator: Iterator | None = None
        self.current_dataset_name: str | None = None
        self.current_batch_count = 0
        self._advance_to_next_dataset()

    def _advance_to_next_dataset(self) -> bool:
        """Advance to the next dataset. Returns True if successful."""
        while self.current_dataset_idx < len(self.evaluate_dataloader.eval_order):
            dataset_name = self.evaluate_dataloader.eval_order[self.current_dataset_idx]
            self.current_dataset_idx += 1
            self.current_dataset_name = dataset_name
            self.current_batch_iterator = iter(self.evaluate_dataloader.dataloaders[dataset_name])
            self.current_batch_count = 0
            return True
        return False

    def __iter__(self) -> "SequentialBatchIterator":
        return self

    def __next__(self) -> dict[str, Any]:
        """Return the next batch with task_type information added."""
        while True:
            if self.current_batch_iterator is None:
                raise StopIteration

            # Check if we've hit the per-dataset limit
            # Bypass limit for retrieval datasets
            is_retrieval = self.current_dataset_name and "retrieval" in self.current_dataset_name.lower()
            max_batches = (
                self.evaluate_dataloader._get_max_batches_for_dataset(self.current_dataset_name)
                if self.current_dataset_name is not None
                else None
            )
            if max_batches is not None and not is_retrieval and self.current_batch_count >= max_batches:
                if not self._advance_to_next_dataset():
                    raise StopIteration
                continue

            try:
                batch = next(self.current_batch_iterator)
                self.current_batch_count += 1
                # Add task type to batch
                if isinstance(batch, dict):
                    batch["task_type"] = self.current_dataset_name
                    return batch
                else:
                    return {"task_type": self.current_dataset_name, "data": batch}
            except StopIteration:
                # Current dataset exhausted, try next
                if not self._advance_to_next_dataset():
                    raise StopIteration


class DatasetIterator:
    """Iterator for datasets that returns a BatchIterator for each dataset."""

    def __init__(self, evaluate_dataloader: EvaluateDataloader) -> None:
        """Initialize dataset iterator.

        Args:
            evaluate_dataloader: The parent EvaluateDataloader instance.
        """
        self.evaluate_dataloader = evaluate_dataloader
        self.current_idx = 0

    def __iter__(self) -> "DatasetIterator":
        return self

    def __next__(self) -> tuple[str, "BatchIterator"]:
        """Return the next dataset as a tuple (dataset_name, batch_iterator)."""
        if self.current_idx >= len(self.evaluate_dataloader.eval_order):
            raise StopIteration

        dataset_name = self.evaluate_dataloader.eval_order[self.current_idx]
        self.current_idx += 1

        return dataset_name, BatchIterator(
            dataset_name,
            self.evaluate_dataloader.dataloaders[dataset_name],
        )


class BatchIterator:
    """Iterator for batches within a specific dataset."""

    def __init__(self, dataset_name: str, dataloader: Any) -> None:
        """Initialize batch iterator.

        Args:
            dataset_name: Name of the dataset (used as task_type).
            dataloader: The dataloader to iterate over.
        """
        self.dataset_name = dataset_name
        self.dataloader = dataloader
        self.iterator = iter(dataloader)

    def __iter__(self) -> "BatchIterator":
        return self

    def __next__(self) -> dict[str, Any]:
        """Return the next batch with task_type information added."""
        batch = next(self.iterator)

        # Add task type to batch
        if isinstance(batch, dict):
            batch["task_type"] = self.dataset_name
            return batch
        else:
            return {"task_type": self.dataset_name, "data": batch}

    def __len__(self) -> int:
        """Return the number of batches in this dataloader."""
        try:
            return len(self.dataloader)
        except TypeError:
            # WebDataset or other iterable without len()
            return 1000
