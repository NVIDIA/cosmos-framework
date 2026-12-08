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

"""Input/output word-embedding tie for Hugging Face models after FSDP materialization.

The tie statements of ``HFModel.tie_embeddings`` (``model/reasoner/hf_model.py``), as a module-level
function that imports nothing beyond ``torch``, ``dataclasses`` and ``typing``: ``hf_model.py`` registers
model families with the Transformers Auto classes on import, which a caller that owns its own HF model
wrapper must not inherit. The function does not log; it returns what it tied, and each caller emits its
own log lines from that outcome.
"""

from dataclasses import dataclass
from typing import Any

import torch.nn as nn


@dataclass(frozen=True)
class EmbeddingTieOutcome:
    """What :func:`tie_word_embeddings` did.

    Attributes:
        output_embeddings_tied: ``get_output_embeddings()`` returned a module and its weight was tied.
        fallback_keys: Every ``_tied_weights_keys`` entry the fallback walked, in walk order, paired with
            True when its module path resolved and the key was tied, False when it was left untied.
    """

    output_embeddings_tied: bool = False
    fallback_keys: tuple[tuple[str, bool], ...] = ()

    @property
    def tied_keys(self) -> tuple[str, ...]:
        """The fallback keys that were tied, in walk order."""
        return tuple(key for key, tied in self.fallback_keys if tied)

    @property
    def unresolved_keys(self) -> tuple[str, ...]:
        """The fallback keys whose module path did not resolve, in walk order."""
        return tuple(key for key, tied in self.fallback_keys if not tied)


def tie_word_embeddings(model: nn.Module, hf_config: Any) -> EmbeddingTieOutcome:
    """Tie output embedding weight to input embedding, matching post_to_empty_hook behavior.

    Must be called AFTER ``parallelize()`` and AFTER the explicit
    meta-tensor materialization step (FSDP2 does not auto-materialize —
    see ``vlm_model._init_vlm`` step e), and BEFORE ``load_weights()`` so
    the tied pointer survives weight loading.

    Two strategies, matching the HF API split:
    1. ``get_output_embeddings()`` path — standard for most HF models.
    2. ``_tied_weights_keys`` fallback — some VLMs (notably
       ``Qwen3VLForConditionalGeneration``) define ``lm_head`` and
       ``_tied_weights_keys = ["lm_head.weight"]`` but do NOT override
       ``get_output_embeddings``.  For those, walk the dotted key to the
       owning module and assign its ``.weight`` directly.  See spec §8.3.

    A key whose module path does not resolve is left untied and reported in the outcome.

    Args:
        model: The Hugging Face model whose embeddings to tie.
        hf_config: Its config; nothing is tied unless ``tie_word_embeddings`` is set. This is the only
            check of that flag on the caller's path.

    Returns:
        What was tied; an empty outcome when nothing was.
    """
    if not getattr(hf_config, "tie_word_embeddings", False):
        return EmbeddingTieOutcome()
    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None:
        return EmbeddingTieOutcome()
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is not None:
        output_embeddings.weight = input_embeddings.weight
        return EmbeddingTieOutcome(output_embeddings_tied=True)
    # Fallback: HF models that use _tied_weights_keys instead of
    # overriding get_output_embeddings (e.g. Qwen3VLForConditionalGeneration
    # defines _tied_weights_keys = ["lm_head.weight"] but returns None
    # from the default get_output_embeddings).  Walk the dotted key to
    # the owning module and assign the Parameter directly.
    tied_keys = getattr(model, "_tied_weights_keys", None) or ()
    if not tied_keys:
        return EmbeddingTieOutcome()
    fallback_keys: list[tuple[str, bool]] = []
    for key in tied_keys:
        parts = key.split(".")
        *mod_path, attr = parts
        target = model
        for name in mod_path:
            target = getattr(target, name, None)
            if target is None:
                fallback_keys.append((key, False))
                break
        else:
            setattr(target, attr, input_embeddings.weight)
            fallback_keys.append((key, True))
    return EmbeddingTieOutcome(fallback_keys=tuple(fallback_keys))
