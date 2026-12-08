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

import torch
from torch.utils.data import Dataset
from transformers.models.auto.processing_auto import AutoProcessor

from cosmos_framework.contracts.training import IGNORE_INDEX
from cosmos_framework.data.reasoner.processors.constants import PROCESSOR_KEYS_TO_ADD
from cosmos_framework.datasets.reasoner.video_decoder_qwen import token_to_pixels
from cosmos_framework.runtime.logging import log


def create_debug_input(tokenizer, seq_len, image_token_len, padding, num_images=1):
    image_dict = {
        "type": "image",
        "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
    }

    if image_token_len is not None:  # enforce a token length for debugging
        max_total_pixels = token_to_pixels(
            image_token_len,
            patch_size=tokenizer.patch_size,
            temporal_patch_size=1,  # Because this is image, not video
        )
        max_total_pixels = max_total_pixels // num_images
        image_dict["max_pixels"] = max_total_pixels

    messages = [
        {
            "role": "user",
            "content": [image_dict] * num_images + [{"type": "text", "text": "Describe the image with long caption."}],
        },
        {
            "role": "assistant",
            "content": "The image captures a serene and joyful moment on a sandy beach at sunset. The sky is a soft gradient of warm colors, transitioning from a pale blue at the horizon to a deeper, golden hue near the horizon line. The ocean waves gently roll onto the shore, creating a tranquil and picturesque backdrop.\nIn the foreground, a person is sitting on the sand, facing a light-colored dog, likely a Labrador Retriever. The person is dressed in a plaid shirt and dark pants, with their legs crossed and one hand resting on their knee. The dog is wearing a harness with a colorful collar and is sitting on its haunches, facing the person. The dog's tail is wagging, and it appears to be engaged in a playful interaction with the person, possibly giving a high-five or pawing at their hand.",
        },
    ]

    # Preparation for inference
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)

    input_ids = inputs["input_ids"]
    token_mask = tokenizer.add_assistant_tokens_mask(input_ids)
    inputs_dict = {
        "input_ids": input_ids,
        "token_mask": token_mask,
        "dialog_str": str(messages),

        "raw_image": torch.rand(3, 1, 256, 256).to(torch.uint8),
    }

    for key in PROCESSOR_KEYS_TO_ADD:
        if key in inputs:
            inputs_dict[key] = inputs[key]
            if isinstance(inputs_dict[key], torch.Tensor):
                log.info(f"{key} shape: {inputs_dict[key].shape}")

    # Padding
    assert tokenizer.pad_id is not None, "pad_id is not set in the tokenizer."
    pad_id = tokenizer.pad_id
    if padding:
        # Pad the sequence till seq_len
        # If larger than seq_len, truncate the sequence from the left
        assert seq_len is not None and seq_len > 0, f"seq_len should be greater than 0, received: {seq_len}"

    tokens = inputs_dict["input_ids"]
    padding_mask = [False] * len(tokens)
    inputs_dict["padding_mask"] = torch.BoolTensor(padding_mask)  # [N_token]
    attention_mask = inputs_dict["attention_mask"]
    original_len = len(tokens)
    inputs_dict["labels"] = tokens.clone()  # [N_token]
    if padding:
        num_visual_tokens = (tokens == tokenizer.image_token_id).sum() + (tokens == tokenizer.video_token_id).sum()
        assert num_visual_tokens < seq_len, f"num_visual_tokens {num_visual_tokens} is greater than seq_len {seq_len}"
        # Now pad the sequence
        if len(tokens) < seq_len:
            tokens = tokens.tolist() + [pad_id] * (seq_len - len(tokens))
            tokens = torch.LongTensor(tokens)  # [seq_len]
            token_mask = token_mask.tolist() + [False] * (seq_len - len(token_mask))
            token_mask = torch.BoolTensor(token_mask)  # [seq_len]
            padding_mask = padding_mask + [True] * (seq_len - len(padding_mask))

            attention_mask_pad = torch.zeros(seq_len - len(attention_mask), dtype=attention_mask.dtype)  # [pad_len]
            attention_mask = torch.cat([attention_mask, attention_mask_pad], dim=0)  # [seq_len]

        tokens = tokens[:seq_len]
        token_mask = token_mask[:seq_len]
        padding_mask = padding_mask[:seq_len]
        attention_mask = attention_mask[:seq_len]

        inputs_dict["input_ids"] = tokens
        inputs_dict["token_mask"] = token_mask
        inputs_dict["padding_mask"] = torch.BoolTensor(padding_mask)  # [seq_len]
        inputs_dict["attention_mask"] = attention_mask
        inputs_dict["labels"] = tokens.clone()  # [seq_len]
        inputs_dict["labels"][~token_mask] = IGNORE_INDEX
        # For collate_fn
        inputs_dict["pad_token_id"] = pad_id
        inputs_dict["ignore_index"] = IGNORE_INDEX
        if tokenizer.vision_end_id is not None and tokenizer.vision_end_id not in tokens.tolist():
            raise ValueError(
                f"vision_end_id {tokenizer.vision_end_id} not found in input_ids, perhaps max_length {seq_len} is too small or image too large; original len: {original_len}"
            )
        if tokens.tolist()[-1] == tokenizer.image_token_id or tokens.tolist()[-1] == tokenizer.video_token_id:
            raise ValueError(
                f"image or video token found at the end of the sequence, perhaps max_length {seq_len} is too small or image too large; original len: {original_len}"
            )

    return inputs_dict


class DebugQwenDataset(Dataset):
    def __init__(
        self,
        tokenizer: AutoProcessor,
        seq_len: int,
        image_token_len: int | None = None,
        padding=True,
        num_images=0,
        loss_on_completion_only=True,
        example_id=0,
    ):
        self.inputs = create_debug_input(tokenizer, seq_len, image_token_len, padding, num_images=num_images)
        self._sample_idx = 0
        self._all_tokens = [0]

    def __iter__(self):
        while True:
            yield self.inputs

    def __len__(self):
        return 100_000

    def __getitem__(self, idx):
        return self.inputs


if __name__ == "__main__":
    """
    PYTHONPATH=. python3 cosmos_framework/datasets/reasoner/debug_data_qwen.py
    """
    from cosmos_framework.data.reasoner.processors.standalone.qwen3vl_processor import Qwen3VLProcessor

    tokenizer = Qwen3VLProcessor("Qwen/Qwen3-VL-2B-Init")
    data = create_debug_input(tokenizer, 16384, 8192, False, 1)
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            print(k, v.shape)
        else:
            print(k, v)
