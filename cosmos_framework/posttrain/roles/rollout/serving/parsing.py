# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Official vLLM reasoning/tool parsing over already decoded Engine deltas."""

from __future__ import annotations

import copy
import json
from typing import TYPE_CHECKING

from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject, JsonValue

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike

    from cosmos_framework.posttrain.roles.rollout.serving.families import ModelFamily
    from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest


def _bound_tool_grammar(serialized: str) -> str:
    """Limit structural indentation, never the contents of string arguments.

    XGrammar's default unbounded separator whitespace lets greedy decoding loop
    on tabs for a forced, empty Qwen function. Sixteen characters retain normal
    indentation while bounding each formatting run. Tighter limits are retained.
    """
    grammar = json.loads(serialized)

    def visit(value: JsonValue) -> None:
        if isinstance(value, dict):
            if value.get("type") == "json_schema":
                if value.get("style") == "qwen_xml":
                    bound = value.get("max_whitespace_cnt")
                    if bound is None or bound > 16:
                        value["max_whitespace_cnt"] = 16
                return
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(grammar)
    return json.dumps(grammar, ensure_ascii=False)


def bound_tool_sampling(params: JsonObject) -> JsonObject:
    """Apply the same policy after the official renderer readjusts the request."""
    result = copy.deepcopy(params)
    structured = result.get("structured_outputs")
    if isinstance(structured, dict) and isinstance(structured.get("structural_tag"), str):
        structured["structural_tag"] = _bound_tool_grammar(structured["structural_tag"])
    return result


class OutputParser:
    """One official parser per generation; no tokenizer.decode calls here.

    Reasoning and content are parsed chunk by chunk as they stream. From the chunk that opens a tool call
    (``family.tool_call_start``) to the generation's end, chunks are held and parsed in one call when it finishes:
    vLLM's streaming tool parsers re-read the arguments generated so far on every chunk, which grows with the square
    of a call's length. A generation that ends without finishing (cancelled, failed) parses nothing it held. With
    ``tool_choice`` "none", or a family without ``tool_call_start``, every chunk is parsed as it arrives.
    """

    def __init__(self, request: NormalizedRequest, tokenizer: TokenizerLike, family: ModelFamily) -> None:
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.parser import ParserManager

        self.request = ChatCompletionRequest.model_validate(request.chat)
        # tool_choice "none" parses no tool calls (see normalize_request): vLLM's tool parser would
        # parse and then discard them, leaving generated tokens absent from the reply.
        tools_enabled = self.request.tool_choice != "none"
        parser_cls = ParserManager.get_parser(
            tool_parser_name=family.tool_parser if tools_enabled else None,
            reasoning_parser_name=family.reasoning_parser,
            enable_auto_tools=tools_enabled,
            model_name=self.request.model,
        )
        self.parser = None
        if parser_cls is not None:
            self.parser = parser_cls(
                tokenizer, self.request.tools, chat_template_kwargs=self.request.chat_template_kwargs
            )
            self.request = self.parser.adjust_request(self.request)
        elif tools_enabled:
            raise ValueError("single-turn serving does not parse tool calls")
        if self.request.structured_outputs is not None and self.request.structured_outputs.structural_tag is not None:
            self.request.structured_outputs.structural_tag = _bound_tool_grammar(
                self.request.structured_outputs.structural_tag
            )
        self.chat_request: JsonObject = self.request.model_dump(mode="json", exclude_none=True)
        self._tool_call_start = family.tool_call_start if tools_enabled else None
        self._held: tuple[list[str], list[int]] | None = None

    def feed(
        self,
        text: str,
        token_ids: list[int],
        prompt_ids: list[int],
        *,
        finished: bool = False,
    ) -> JsonObject:
        if self.parser is None:
            return {"content": text} if text else {}
        if self._held is None and self._tool_call_start is not None and self._tool_call_start in text:
            self._held = ([], [])
        if self._held is not None:
            self._held[0].append(text)
            self._held[1].extend(token_ids)
            if not finished:
                return {}
            text, token_ids = "".join(self._held[0]), self._held[1]
        delta = self.parser.parse_delta(
            delta_text=text,
            delta_token_ids=token_ids,
            request=self.request,
            prompt_token_ids=prompt_ids,
            finished=finished,
        )
        return {} if delta is None else delta.model_dump(mode="json", exclude_none=True)
