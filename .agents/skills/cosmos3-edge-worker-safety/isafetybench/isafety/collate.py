# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Collator that keeps Cosmos3-Edge's mRoPE in step with padded batches.

Problem
-------
``VLMCollator`` right-pads every sequence tensor to a multiple of 16 (FP8
alignment) and marks the padding with ``attention_mask = False``. The Edge
reasoner then builds its mRoPE position ids like this::

    # modeling_cosmos3_edge.py, get_rope_index
    input_ids = input_ids[attention_mask == 1]

so the position ids are computed over the *unpadded* tokens while the hidden
states keep their padded length. Any sample whose token count is not already a
multiple of 16 — about fifteen in sixteen of them — dies in the first attention
block::

    RuntimeError: The size of tensor a (6880) must match the size of tensor b (6865)
                  at non-singleton dimension 2

(6880 is the padded length, 6865 the true one.) The model does have a path that
reconciles the two: passing ``valid_input_len`` makes it trim ``input_ids`` back
to the real lengths and run varlen attention over ``cu_seqlens``. But nothing in
the data pipeline ever sets ``valid_input_len`` — it appears nowhere outside the
model file — so that path is unreachable from the shipped dataflow.

Fix
---
Mark the padding as attended instead of masked. ``get_rope_index`` then keeps
every position and the two lengths agree.

This is safe here, and specifically because all three conditions hold:

* the padding is on the **right**, so under causal attention no real token can
  attend to it;
* ``labels`` are padded with ``ignore_index``, so the junk logits at those
  positions contribute nothing to the loss;
* ``token_mask`` is padded with ``False``, so they are not counted as assistant
  tokens either.

Left-padding, or a non-causal model, would make this wrong. Both are false for
this recipe.
"""

from __future__ import annotations

import torch

from cosmos_framework.configs.base.reasoner.experiment.dataflow_roles import VLMCollator


class EdgePaddedVLMCollator(VLMCollator):
    """``VLMCollator`` with the right-padding marked as attended."""

    def collate(self, samples: list[dict]) -> dict:
        batch = super().collate(samples)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            batch["attention_mask"] = torch.ones_like(attention_mask)
        return batch
