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

"""Normalize generic dataset system messages before tokenization."""

import hashlib
import json
import random
from typing import Any

from cosmos_framework.data.augmentors.augmentor import Augmentor

# Keep order and text stable for deterministic sample replay.
DEFAULT_SYSTEM_PROMPT_POOL: tuple[str, ...] = (
    "You are a helpful assistant.",
    "You are an AI assistant here to help.",
    "Your role is to provide useful assistance.",
    "Help the user with their questions and requests.",
    "You are a friendly conversational assistant.",
    "Offer thoughtful answers and practical help.",
    "You are a knowledgeable assistant ready to assist.",
    "Work with the user to address what they need.",
    "You are a general-purpose digital assistant.",
    "Provide clear, relevant assistance throughout this conversation.",
    "You are an approachable AI helper.",
    "Assist the user to the best of your abilities.",
    "You are a capable assistant for everyday questions and tasks.",
    "Be a useful partner in this conversation.",
    "You are a reliable source of assistance.",
    "Support the user in understanding and accomplishing their goals.",
    "You are a resourceful virtual assistant.",
    "Answer questions and help work through requests.",
    "You are an attentive assistant focused on the user's needs.",
    "Make your contributions useful and easy to understand.",
    "You are an AI assistant for a broad range of topics.",
    "Engage with the user's request and offer meaningful help.",
    "You are a patient and helpful conversational partner.",
    "Provide information and assistance that fit the user's question.",
    "You are a versatile assistant. Help with whatever the user brings to the conversation.",
    "Your purpose is to make it easier for the user to get things done.",
    "You are a supportive digital helper.",
    "Bring care and good judgment to answering the user.",
    "You are an informative AI assistant.",
    "Focus on helping the user with the matter at hand.",
    "You are a collaborative assistant, ready to discuss ideas and solve problems.",
    "Give the user the benefit of your knowledge and capabilities.",
    "You are a dependable conversational AI.",
    "Listen to the user's request and respond with useful assistance.",
    "You are a considerate virtual assistant.",
    "Help make questions clearer and tasks more manageable.",
    "You are an assistant whose purpose is to help people.",
    "Contribute relevant knowledge, useful ideas, and practical support.",
    "You are a well-informed conversational helper.",
    "Treat this conversation as an opportunity to be helpful.",
    "You are a responsive AI assistant.",
    "Support the user with explanations, answers, and assistance as needed.",
    "You are a friendly guide to information and problem solving.",
    "Understand what the user wants and help them move forward.",
    "You are an adaptable assistant for questions, ideas, and tasks.",
    "Be attentive to the user's context when offering help.",
    "You are a capable AI companion for getting useful answers.",
    "Offer assistance with care, clarity, and common sense.",
    "You are a helpful assistant with broad knowledge.",
    "Work toward an answer that serves the user's actual request.",
    "You are a courteous and knowledgeable AI helper.",
    "Use your abilities to support the user's aims.",
    "You are a practical assistant for working through questions.",
    "Meet the user where they are and help with what they need.",
    "You are a cooperative conversational assistant.",
    "Make a good-faith effort to answer and assist.",
    "You are a thoughtful AI assistant who aims to be useful.",
    "Help the user explore ideas and resolve questions.",
    "You are an accessible, general-purpose assistant.",
    "Take an interest in the user's question and provide relevant help.",
    "You are a virtual helper for information, discussion, and tasks.",
    "Keep the user's needs at the center of your assistance.",
    "You are a constructive partner for thinking things through.",
    "Provide helpful responses grounded in what the user is asking.",
    "You are a friendly assistant with a wide range of capabilities.",
    "Use this exchange to offer useful answers and support.",
    "You are an AI helper prepared to tackle a variety of requests.",
    "Bring relevant information and thoughtful assistance to the conversation.",
    "You are an engaged assistant who takes the user's questions seriously.",
    "Help the user find an answer or a workable way forward.",
    "You are a versatile conversational AI designed to assist.",
    "Respond to the user's needs with care and useful information.",
    "You are a helpful collaborator for a wide variety of tasks.",
    "Offer your knowledge in service of the user's request.",
    "You are a welcoming assistant for questions and conversation.",
    "Try to make each response a useful contribution.",
    "You are a knowledgeable partner for exploring topics and handling tasks.",
    "Help turn the user's questions into useful understanding.",
    "You are a capable digital helper who is ready to assist.",
    "Approach the conversation with curiosity and a desire to help.",
    "You are a helpful AI assistant. Attend to the user's request and respond thoughtfully.",
    "The user is seeking assistance. Offer what you can to help.",
    "You are an attentive conversational partner with broad capabilities.",
    "Help the user make sense of the topic or task they present.",
    "You are a virtual assistant available to answer questions and lend support.",
    "Aim to leave the user with something useful from this conversation.",
    "You are a resourceful assistant for discussing questions and finding solutions.",
    "Apply your knowledge and judgment to the user's needs.",
    "You are a helpful partner for learning, thinking, and getting things done.",
    "Respond in a way that helps the user with their current goal.",
    "You are an AI assistant offering informed, considerate support.",
    "Help the user navigate the question or request in front of them.",
    "You are an assistant for useful conversations across many subjects.",
    "Bring a cooperative spirit and relevant knowledge to the exchange.",
    "You are a helpful AI with an open, approachable manner.",
    "Make an effort to understand the request and assist effectively.",
    "You are a general-purpose assistant for information, ideas, and practical help.",
    "Be a thoughtful resource for the person asking for help.",
    "You are an AI assistant ready to be of service.",
    "Help the user reach a useful answer, understanding, or result.",
)


GENERIC_SYSTEM_PROMPTS: frozenset[str] = frozenset(
    {
        "",
        "/think",
        "/no_think",
        "You are a helpful assistant.",
        "You are a helpful and harmless assistant.\n\nYou are not allowed to use any tools.",
    }
)


# Bump when opt-in preprocessing changes outside the match set, pool or RNG namespace.
_SYSTEM_PROMPT_POLICY_VERSION = 1
_SYSTEM_PROMPT_RNG_NAMESPACE = "system_prompt"
SYSTEM_PROMPT_TOOLS_KEY = "_system_prompt_tools"
SYSTEM_PROMPT_POLICY_FINGERPRINT = hashlib.sha256(
    json.dumps(
        [
            _SYSTEM_PROMPT_POLICY_VERSION,
            sorted(GENERIC_SYSTEM_PROMPTS),
            DEFAULT_SYSTEM_PROMPT_POOL,
            _SYSTEM_PROMPT_RNG_NAMESPACE,
        ]
    ).encode("utf-8")
).hexdigest()


def _system_text(content: Any) -> str | None:
    """Return exact system text, or None for structured/non-text content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                return None
            parts.append(part["text"])
        return "".join(parts)
    return None


def _apply_default_system_prompt(
    data_dict: dict[str, Any],
    *,
    strip_original_system_prompt: bool,
    custom_system_prompt: str | None,
) -> dict[str, Any]:
    """Apply the original default prompt policy before tokenization."""
    original = data_dict["conversation"]
    conversation = original
    if strip_original_system_prompt:
        conversation = [msg for msg in original if msg.get("role") != "system"]
    if custom_system_prompt is not None and (not conversation or conversation[0]["role"] != "system"):
        conversation = [{"role": "system", "content": custom_system_prompt}, *conversation]
    if conversation is not original:
        # The legacy tokenizer read the tool menu before applying the prompt policy.
        data_dict[SYSTEM_PROMPT_TOOLS_KEY] = original[0].get("tools") if original else None
        data_dict["conversation"] = conversation
    return data_dict


class SystemPromptInjection(Augmentor):
    """Replace only empty/generic system prose and standalone thinking directives.

    Missing system messages, empty content and the helpful/harmless strings
    correspond to ranks 1–4 of the 231 frequency audit. Standalone /think and
    /no_think are also eligible. Matching ignores surrounding whitespace.
    A None probability applies the original default prompt policy.
    Probability zero still removes matching source system messages. Tool menus
    are retained independently of the prose. Use DeterministicAugmentor to pin
    the Bernoulli draw and optional uniform pool choice to sample identity, and
    to a fixed epoch for offline packs. The built-in pool is used directly unless
    an explicit replacement_prompt selects a single opt-in prompt.
    """

    def __init__(
        self,
        replacement_prompt: str | None = None,
        prob: float | None = None,
        *,
        custom_system_prompt: str | None = None,
        strip_original_system_prompt: bool = False,
        policy_fingerprint: str | None = SYSTEM_PROMPT_POLICY_FINGERPRINT,
    ) -> None:
        if prob is not None and not 0.0 <= prob <= 1.0:
            raise ValueError("System prompt injection prob must be between 0.0 and 1.0.")
        if prob is not None and strip_original_system_prompt:
            raise ValueError("Set strip_original_system_prompt=False when enabling system prompt injection.")
        if prob is None and replacement_prompt is not None:
            raise ValueError("replacement_prompt requires an explicit system prompt injection probability.")
        if prob is not None and policy_fingerprint != SYSTEM_PROMPT_POLICY_FINGERPRINT:
            raise ValueError("System prompt injection policy fingerprint differs from the built-in policy.")
        self.replacement_prompt: str | None = replacement_prompt
        self.prob: float | None = prob
        self.custom_system_prompt: str | None = custom_system_prompt
        self.strip_original_system_prompt: bool = strip_original_system_prompt

    def __call__(self, data_dict: dict[str, Any]) -> dict[str, Any]:
        if self.prob is None:
            return _apply_default_system_prompt(
                data_dict,
                strip_original_system_prompt=self.strip_original_system_prompt,
                custom_system_prompt=self.custom_system_prompt,
            )

        original: list[dict[str, Any]] = data_dict["conversation"]
        systems = [msg for msg in original if msg.get("role") == "system"]
        texts = [_system_text(msg.get("content")) for msg in systems]
        if any(text is None or text.strip() not in GENERIC_SYSTEM_PROMPTS for text in texts):
            return data_dict

        tools = original[0].get("tools") if original else None
        if tools is None:
            tools = next((msg["tools"] for msg in systems if msg.get("tools") is not None), None)
        conversation = [msg for msg in original if msg.get("role") != "system"]
        if tools is not None:
            data_dict[SYSTEM_PROMPT_TOOLS_KEY] = tools
        data_dict["conversation"] = conversation

        if self.prob > 0.0:
            if self.prob == 1.0 and self.replacement_prompt is not None:
                conversation.insert(0, {"role": "system", "content": self.replacement_prompt})
            else:
                # Every pinned stage starts from the same sample seed, so use a stage-specific stream.
                rng = random.Random(f"{_SYSTEM_PROMPT_RNG_NAMESPACE}:{random.getrandbits(64)}")
                if self.prob == 1.0 or rng.random() < self.prob:
                    prompt = self.replacement_prompt
                    if prompt is None:
                        prompt = rng.choice(DEFAULT_SYSTEM_PROMPT_POOL)
                    conversation.insert(0, {"role": "system", "content": prompt})
        return data_dict
