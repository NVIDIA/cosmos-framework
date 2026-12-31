# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Keep Edge mRoPE positions aligned with the causal, right-padded VideoPhy-2 batch."""

from cosmos_framework.configs.base.reasoner.experiment.dataflow_roles import VLMCollator


class EdgeCollator(VLMCollator):
    """Apply the Edge right-padding rule also used by the worker safety recipe."""

    def collate(self, samples):
        batch = super().collate(samples)
        # Edge drops masked tokens from position IDs but keeps the padded hidden states.
        # Attend to right padding only. No real token can see these later positions and
        # the original ignore-index labels and assistant mask exclude them from loss.
        if any(sample.get("collated") or not sample["attention_mask"].all() for sample in samples):
            raise ValueError("Edge expects unpadded, unmasked samples before right padding")
        batch["attention_mask"].fill_(True)
        return batch


def check_padding():
    """Guard the smoke adapter against upstream changes to masking and collation."""
    import torch

    def sample(length):
        ids = torch.arange(length)
        assistant = ids == length - 1
        return dict(
            input_ids=ids,
            token_mask=assistant,
            attention_mask=torch.ones_like(assistant),
            labels=ids.masked_fill(~assistant, -100),
            pad_token_id=0,
            ignore_index=-100,
        )

    items = [sample(15), sample(16)]
    original = VLMCollator().collate(items)
    padded = EdgeCollator().collate(items)
    if not padded["attention_mask"].all() or padded["input_ids"].shape != (2, 16):
        raise ValueError("Unexpected Edge padding shape or attention mask")
    for key in ("labels", "input_ids", "token_mask"):
        if not original[key].equal(padded[key]):
            raise ValueError(f"Edge adaptation changed {key}")
    if padded["token_mask"][0, -1] or padded["labels"][0, -1] != -100:
        raise ValueError("Padded token supervised")
    items[0]["attention_mask"][0] = False
    try:
        EdgeCollator().collate(items)
    except ValueError:
        return
    raise ValueError("Already masked sample passed Edge right-padding guard")
