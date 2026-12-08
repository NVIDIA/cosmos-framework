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

"""Process-local cache for dataloader processor LazyCall configs.

:func:`get_cached_processor` is opt-in: a config uses it by wrapping a processor LazyCall with an explicit cache key.
:func:`share_dataloader_tokenizer_configs` is applied by the training entry point to every dataloader
``tokenizer_config`` that builds a processor directly, and wraps it in :class:`SharedTextProcessor`.
"""

import hashlib
import os
import threading
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

from cosmos_framework.configs.core import LazyCall as L
from cosmos_framework.configs.core import instantiate


@dataclass(frozen=True)
class _ProcessorCacheEntry:
    processor: Any
    config_fingerprint: Hashable


_PROCESSOR_CACHE: dict[tuple[int, str], _ProcessorCacheEntry] = {}
_PROCESSOR_CACHE_LOCK = threading.Lock()


def _config_fingerprint(value: Any) -> Hashable:
    """Return a stable, hashable representation of one processor config."""
    if isinstance(value, (DictConfig, ListConfig)):
        value = OmegaConf.to_container(value, resolve=False)
    if isinstance(value, Mapping):
        return (
            "mapping",
            tuple(sorted((str(key), _config_fingerprint(item)) for key, item in value.items())),
        )
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_config_fingerprint(item) for item in value))
    if isinstance(value, set):
        return ("set", tuple(sorted((_config_fingerprint(item) for item in value), key=repr)))
    if isinstance(value, Hashable):
        return (type(value).__module__, type(value).__qualname__, value)
    return (type(value).__module__, type(value).__qualname__, repr(value))


def get_cached_processor(*, cache_key: str, processor_config: Any) -> Any:
    """Instantiate ``processor_config`` once for one explicit process-local key.

    This helper is intentionally opt-in: callers must wrap a processor LazyCall
    and provide a cache key. Direct processor instantiation, including model
    processor construction, remains independent of this cache.
    """
    if not cache_key:
        raise ValueError("cache_key must not be empty.")
    process_cache_key = (os.getpid(), cache_key)
    config_fingerprint = _config_fingerprint(processor_config)
    with _PROCESSOR_CACHE_LOCK:
        entry = _PROCESSOR_CACHE.get(process_cache_key)
        if entry is not None:
            if entry.config_fingerprint != config_fingerprint:
                raise ValueError(
                    f"cache_key {cache_key!r} is already bound to a different processor_config "
                    f"in process {process_cache_key[0]}."
                )
            return entry.processor

        processor = instantiate(processor_config)
        _PROCESSOR_CACHE[process_cache_key] = _ProcessorCacheEntry(
            processor=processor,
            config_fingerprint=config_fingerprint,
        )
        return processor


class SharedTextProcessor:
    """Share one processor for ``tokenize_text`` and give any other use a private processor.

    Many dataloader sources take the same tokenizer config, and building one processor per source is slow. Each
    source gets its own wrapper, but every wrapper built from equal configs in a process shares one cached
    processor for ``tokenize_text``, which applies the chat template without truncation or padding and leaves the
    processor unchanged. Any other attribute read, write or delete (for example ``.tokenizer`` to add special
    tokens) switches that wrapper alone to a private processor built from the same config, which then serves all of
    its calls, including ``tokenize_text``. Changes therefore never reach the shared processor.

    The cache key is derived from the resolved config, so different tokenizers in one process get different
    entries.

    The wrapper is not a full proxy. Python looks up special methods on the type, so calls such as ``wrapper(...)``,
    ``len(wrapper)`` or ``wrapper[...]`` are not forwarded, and ``isinstance(wrapper, ProcessorClass)`` is false.
    Consumers must call methods and attributes by name.
    """

    _shared: Any
    _processor_config: Any
    _private: Any

    def __init__(self, processor_config: Any) -> None:
        # Detach from the experiment config tree so pickling a wrapper does not pull in the whole config.
        if isinstance(processor_config, DictConfig):
            processor_config = OmegaConf.create(
                OmegaConf.to_container(processor_config, resolve=True), flags={"allow_objects": True}
            )
        object.__setattr__(self, "_processor_config", processor_config)
        object.__setattr__(
            self,
            "_shared",
            get_cached_processor(
                cache_key=_shared_text_processor_cache_key(processor_config), processor_config=processor_config
            ),
        )
        object.__setattr__(self, "_private", None)

    def _own(self) -> Any:
        """Return this wrapper's private processor, building it on first use."""
        if self._private is None:
            object.__setattr__(self, "_private", instantiate(self._processor_config))
        return self._private

    def tokenize_text(
        self,
        caption: str,
        is_video: bool = False,
        use_system_prompt: bool = False,
        system_prompt: str | None = None,
    ) -> list[int]:
        """Tokenize ``caption`` with the private processor if this wrapper has one, else the shared one."""
        processor = self._private if self._private is not None else self._shared
        return processor.tokenize_text(
            caption,
            is_video=is_video,
            use_system_prompt=use_system_prompt,
            system_prompt=system_prompt,
        )

    def __getattr__(self, name: str) -> Any:
        # Only called for names not found on the wrapper. Unpickling probes private and dunder names before the
        # wrapper's fields exist; forwarding those would recurse.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._own(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._own(), name, value)

    def __delattr__(self, name: str) -> None:
        delattr(self._own(), name)


def _shared_text_processor_cache_key(processor_config: Any) -> str:
    """Return a readable process-local key that differs for different processor configs."""
    digest = hashlib.sha1(repr(_config_fingerprint(processor_config)).encode()).hexdigest()
    name = processor_config.get("tokenizer_type") if isinstance(processor_config, Mapping) else None
    return f"text_tokenizer:{name or 'unnamed'}:{digest}"


def build_shared_text_processor_config(processor_config: Any) -> DictConfig:
    """Return a :class:`SharedTextProcessor` LazyCall over ``processor_config``."""
    return L(SharedTextProcessor)(
        processor_config=processor_config,
        # Pass the processor LazyCall itself; the wrapper decides when to build it.
        _recursive_=False,
    )


def _is_unshared_processor_config(node: DictConfig) -> bool:
    """Return whether ``node`` builds a processor directly rather than through a processor cache."""
    if "_target_" not in node:
        return False
    target = node._get_node("_target_")._value()  # type: ignore[union-attr]
    name = target if isinstance(target, str) else f"{target.__module__}.{target.__qualname__}"
    return not name.endswith((".get_cached_processor", ".SharedTextProcessor"))


def share_dataloader_tokenizer_configs(config: Any) -> int:
    """Wrap every uncached ``tokenizer_config`` processor config in ``config`` in :class:`SharedTextProcessor`.

    Recursive instantiation builds each ``tokenizer_config`` into a separate processor before its dataset factory
    runs, so a recipe with hundreds of sources loads the same tokenizer hundreds of times. This replaces every
    ``tokenizer_config`` that is a processor LazyCall with :func:`build_shared_text_processor_config`, so sources
    with equal configs share one processor per process for ``tokenize_text`` while any other use gets a private one.
    Call it on a resolved config, as returned by ``load_config``. Interpolations are not followed, and values that
    already go through :func:`get_cached_processor` or :class:`SharedTextProcessor` are left unchanged.

    Args:
        config: Dataloader config tree, edited in place. Anything other than a ``DictConfig``/``ListConfig`` (for
            example a disabled or already-built dataloader) is left unchanged.

    Returns:
        The number of values replaced.
    """
    if not isinstance(config, (DictConfig, ListConfig)):
        return 0
    replaced = 0
    # List keys are indices, so only DictConfig keys can match "tokenizer_config".
    keys = list(config.keys()) if isinstance(config, DictConfig) else list(range(len(config)))
    for key in keys:
        if OmegaConf.is_interpolation(config, key):
            continue
        node = config._get_node(key)
        if key == "tokenizer_config" and isinstance(node, DictConfig):
            if _is_unshared_processor_config(node):
                config[key] = build_shared_text_processor_config(node)
                replaced += 1
        elif isinstance(node, (DictConfig, ListConfig)):
            replaced += share_dataloader_tokenizer_configs(node)
    return replaced


def clear_processor_cache() -> None:
    """Clear all process-keyed entries, primarily for isolated tests."""
    with _PROCESSOR_CACHE_LOCK:
        _PROCESSOR_CACHE.clear()
