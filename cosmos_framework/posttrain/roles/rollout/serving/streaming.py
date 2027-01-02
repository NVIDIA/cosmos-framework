# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Incremental client SSE formatting; generated token records live in TITO."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field

from cosmos_framework.posttrain.roles.rollout.serving.protocols import (
    NormalizedRequest,
    ToolBinding,
    _array,
    _object,
    _string,
    tool_arguments,
)
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject


class RefusedOutput(ValueError):
    """The model's own output breaks the request's tool contract (an undeclared tool, arguments that
    are not a JSON object); the proxy refuses the generation, which stays a trainable failure."""


def _sanitize_tool_name(name: str, declared: set[str], *, prefix: str = "_undeclared_") -> str:
    """Prefix an undeclared or malformed tool name so handlers (including permissive or dormant ones) never
    dispatch it onto any declared tool, and avoid collisions with any declared tool name."""
    cleaned = re.sub(r"[\s<>]+", "_", name) or "tool"
    candidate = f"{prefix}{cleaned}"[:128]
    suffix = 1
    while candidate in declared:
        suffix += 1
        candidate = f"{prefix}{suffix}_{cleaned}"[:128]
    return candidate


_XML_RESERVED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"<\s*parameter\s*="), "[parameter="),
    (re.compile(r"<\s*/\s*parameter\s*>"), "[/parameter]"),
    (re.compile(r"<\s*function\s*="), "[function:"),
    (re.compile(r"<\s*/\s*function\s*>"), "[/function]"),
    (re.compile(r"function="), "function:"),
    (re.compile(r"/function>"), "/function]"),
)


def _sanitize_xml_reserved(raw: str) -> str:
    out = raw
    for pat, repl in _XML_RESERVED_PATTERNS:
        out = pat.sub(repl, out)
    return out


@dataclass
class _Item:
    kind: str
    index: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    text: str = ""
    arguments: str = ""
    call_id: str = ""
    binding: ToolBinding | None = None
    signature: str = field(default_factory=lambda: uuid.uuid4().hex)
    held: bool = False


class ProtocolStream:
    """Produce SSE immediately from parsed deltas and retain the visible reply.

    ``finish`` prepares terminal events; the caller validates the generation before yielding them
    and records it once they were sent. A failed validation substitutes ``error`` events instead.
    Freeform tool strings are incrementally unwrapped from the model's JSON function argument.
    ``replay`` re-sends a finished reply, or its items a retry lacks, with its own identities.
    """

    def __init__(self, request: NormalizedRequest, *, recover_tool_errors: bool = False) -> None:
        self.request = request
        self.recover_tool_errors = recover_tool_errors
        self.model = _string(request.chat["model"], "model")
        prefix = {"responses": "resp_", "anthropic": "msg_", "chat": "chatcmpl-"}[request.protocol]
        self.response_id = prefix + uuid.uuid4().hex
        self.created = int(time.time())
        self.items: list[_Item] = []
        self.tools: dict[int, _Item] = {}
        self.sequence = 0
        self.closed = False
        self.errored = False
        self.recovered_tool_error = False
        self._holding = False
        self._deferred: list[tuple] = []
        self.response: JsonObject | None = None

    def _declared_tool_names(self) -> set[str]:
        return {b.name for b in self.request.tool_bindings} | {b.client_name for b in self.request.tool_bindings}

    def _event(self, name: str | None, payload: JsonObject) -> bytes:
        if self.request.protocol == "responses":
            payload["type"] = name
            payload["sequence_number"] = self.sequence
            self.sequence += 1
        elif self.request.protocol == "anthropic":
            payload["type"] = name
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return ((f"event: {name}\n" if name else "") + f"data: {data}\n\n").encode()

    def _chat(self, delta: JsonObject, finish_reason: str | None = None) -> JsonObject:
        return {
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    def _responses(self, status: str = "in_progress") -> JsonObject:
        return {
            "id": self.response_id,
            "object": "response",
            "created_at": self.created,
            "status": status,
            "model": self.model,
            "output": [],
            "error": None,
            "incomplete_details": None,
            "parallel_tool_calls": self.request.chat.get("parallel_tool_calls", True),
            "tool_choice": self.request.chat.get("tool_choice", "auto"),
            "tools": [],
            "metadata": {},
        }

    def start(self) -> list[bytes]:
        if self.request.protocol == "chat":
            return [self._event(None, self._chat({"role": "assistant", "content": ""}))]
        if self.request.protocol == "responses":
            return [
                self._event(name, {"response": self._responses()})
                for name in ("response.created", "response.in_progress")
            ]
        return [
            self._event(
                "message_start",
                {
                    "message": {
                        "id": self.response_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    }
                },
            )
        ]

    def _response_item(self, item: _Item, *, completed: bool, incomplete: bool = False) -> JsonObject:
        status = "incomplete" if incomplete else "completed" if completed else "in_progress"
        if item.kind == "text":
            return {
                "id": item.id,
                "type": "message",
                "role": "assistant",
                "status": status,
                "content": [{"type": "output_text", "text": item.text, "annotations": [], "logprobs": []}]
                if completed
                else [],
            }
        if item.kind == "reasoning":
            return {
                "id": item.id,
                "type": "reasoning",
                "status": status,
                "summary": [{"type": "summary_text", "text": item.text}] if completed else [],
            }
        binding = item.binding
        assert binding is not None
        result: JsonObject = {
            "id": item.id,
            "type": "custom_tool_call" if binding.custom else "function_call",
            "status": status,
            "call_id": item.call_id,
            "name": binding.client_name,
        }
        if binding.namespace:
            result["namespace"] = binding.namespace
        result["input" if binding.custom else "arguments"] = (
            (item.text if binding.custom else item.arguments) if completed else ""
        )
        return result

    def _anthropic_block(self, item: _Item, *, completed: bool) -> JsonObject:
        if item.kind == "text":
            return {"type": "text", "text": item.text if completed else ""}
        if item.kind == "reasoning":
            block: JsonObject = {"type": "thinking", "thinking": item.text if completed else ""}
            if completed:
                block["signature"] = item.signature
            return block
        binding = item.binding
        assert binding is not None
        return {
            "type": "tool_use",
            "id": item.call_id,
            "name": binding.client_name,
            "input": tool_arguments(item.arguments) if completed else {},
        }

    def _open(self, item: _Item) -> list[bytes]:
        if self.request.protocol == "chat":
            return []
        if self.request.protocol == "anthropic":
            return [
                self._event(
                    "content_block_start",
                    {"index": item.index, "content_block": self._anthropic_block(item, completed=False)},
                )
            ]
        events = [
            self._event(
                "response.output_item.added",
                {"output_index": item.index, "item": self._response_item(item, completed=False)},
            )
        ]
        if item.kind in ("text", "reasoning"):
            reasoning = item.kind == "reasoning"
            events.append(
                self._event(
                    "response.reasoning_summary_part.added" if reasoning else "response.content_part.added",
                    {
                        "item_id": item.id,
                        "output_index": item.index,
                        "summary_index" if reasoning else "content_index": 0,
                        "part": {
                            "type": "summary_text" if reasoning else "output_text",
                            "text": "",
                            **({} if reasoning else {"annotations": [], "logprobs": []}),
                        },
                    },
                )
            )
        return events

    def _emit_text_delta(self, item: _Item, text: str) -> bytes:
        kind = item.kind
        if self.request.protocol == "chat":
            return self._event(None, self._chat({"reasoning" if kind == "reasoning" else "content": text}))
        if self.request.protocol == "anthropic":
            return self._event(
                "content_block_delta",
                {
                    "index": item.index,
                    "delta": {
                        "type": "thinking_delta" if kind == "reasoning" else "text_delta",
                        "thinking" if kind == "reasoning" else "text": text,
                    },
                },
            )
        return self._event(
            "response.reasoning_summary_text.delta" if kind == "reasoning" else "response.output_text.delta",
            {
                "item_id": item.id,
                "output_index": item.index,
                "summary_index" if kind == "reasoning" else "content_index": 0,
                "delta": text,
            },
        )

    def _text(self, kind: str, text: str) -> list[bytes]:
        if not text:
            return []
        events: list[bytes] = []
        if not self.items or self.items[-1].kind != kind:
            item = _Item(kind, len(self.items))
            self.items.append(item)
            if self._holding:
                self._deferred.append(("open", item))
            else:
                events.extend(self._open(item))
        item = self.items[-1]
        item.text += text
        if self._holding:
            self._deferred.append(("text", item, text))
        else:
            events.append(self._emit_text_delta(item, text))
        return events

    def _custom_delta(self, item: _Item) -> str:
        from partial_json_parser import Allow, loads
        from partial_json_parser.core.exceptions import MalformedJSON

        try:
            partial = loads(item.arguments, Allow.STR | Allow.OBJ)
        except MalformedJSON:
            return ""
        if not isinstance(partial, dict) or "input" not in partial:
            return ""
        text = _string(partial["input"], "tool.arguments.input")
        if not text.startswith(item.text):
            raise RefusedOutput("custom tool input changed an already streamed prefix")
        delta = text[len(item.text) :]
        item.text = text
        return delta

    def feed(self, delta: JsonObject) -> list[bytes]:
        if self.closed:
            raise RuntimeError("cannot write to a closed protocol stream")
        events = self._text("reasoning", _string(delta.get("reasoning", ""), "delta.reasoning"))
        events.extend(self._text("text", _string(delta.get("content", ""), "delta.content")))
        for raw in _array(delta.get("tool_calls", []), "delta.tool_calls"):
            call = _object(raw, "delta.tool_calls[]")
            index = call.get("index")
            if not isinstance(index, int):
                raise ValueError("delta.tool_calls[].index: expected integer")
            fn = _object(call.get("function"), "delta.tool_calls[].function")
            first = index not in self.tools
            if first:
                name = _string(fn.get("name"), "delta.tool_calls[].function.name")
                binding = next((b for b in self.request.tool_bindings if b.name == name), None)
                if binding is None:
                    if not self.recover_tool_errors:
                        raise RefusedOutput(f"model emitted undeclared tool {name!r}")
                    safe_name = _sanitize_tool_name(name, self._declared_tool_names(), prefix="_undeclared_")
                    binding = ToolBinding(name=safe_name, client_name=safe_name, custom=False)
                    self.recovered_tool_error = True
                item = _Item(
                    "tool",
                    len(self.items),
                    call_id=_string(call.get("id", "call_" + uuid.uuid4().hex), "tool.id"),
                    binding=binding,
                    held=self.recover_tool_errors and not binding.custom,
                )
                self.items.append(item)
                self.tools[index] = item
                if item.held:
                    self._holding = True
                    self._deferred.append(("tool", index))
                elif self._holding:
                    self._deferred.append(("open", item))
                else:
                    events.extend(self._open(item))
            arguments = _string(fn.get("arguments", ""), "delta.tool.arguments")
            item = self.tools[index]
            if item.held:
                item.arguments += arguments
            elif self._holding:
                # Preserve immediate custom-tool prefix-change refusal during feed(), while deferring wire emission
                # so Responses output_index and sequence_number ordering stays identical to arrival and replay order.
                item.arguments += arguments
                assert item.binding is not None
                if item.binding.custom:
                    fragment = self._custom_delta(item)
                    if fragment:
                        self._deferred.append(("custom_delta", item, fragment))
                else:
                    self._deferred.append(("tool_delta", index, arguments, first))
            else:
                events.extend(self._tool_delta(index, arguments, first))
        return events

    def _flush_deferred(self) -> list[bytes]:
        events: list[bytes] = []
        for op in self._deferred:
            kind = op[0]
            if kind == "open":
                events.extend(self._open(op[1]))
            elif kind == "text":
                events.append(self._emit_text_delta(op[1], op[2]))
            elif kind == "tool":
                index = op[1]
                item = self.tools[index]
                events.extend(self._open(item))
                events.extend(self._emit_tool_delta(index, item.arguments, first=True))
            elif kind == "custom_delta":
                item, fragment = op[1], op[2]
                events.append(
                    self._event(
                        "response.custom_tool_call_input.delta",
                        {"item_id": item.id, "output_index": item.index, "delta": fragment},
                    )
                )
            elif kind == "tool_delta":
                events.extend(self._emit_tool_delta(op[1], op[2], op[3]))
        self._deferred.clear()
        self._holding = False
        return events

    def _tool_delta(self, index: int, arguments: str, first: bool) -> list[bytes]:
        self.tools[index].arguments += arguments
        return self._emit_tool_delta(index, arguments, first)

    def _emit_tool_delta(self, index: int, arguments: str, first: bool) -> list[bytes]:
        item = self.tools[index]
        binding = item.binding
        assert binding is not None
        if self.request.protocol == "chat":
            tool_delta: JsonObject = {"index": index, "function": {"arguments": arguments}}
            if first:
                tool_delta.update(
                    {
                        "id": item.call_id,
                        "type": "function",
                        "function": {"name": binding.client_name, "arguments": arguments},
                    }
                )
            return [self._event(None, self._chat({"tool_calls": [tool_delta]}))]
        if self.request.protocol == "anthropic":
            if not arguments:
                return []
            return [
                self._event(
                    "content_block_delta",
                    {"index": item.index, "delta": {"type": "input_json_delta", "partial_json": arguments}},
                )
            ]
        fragment = self._custom_delta(item) if binding.custom else arguments
        if not fragment:
            return []
        return [
            self._event(
                "response.custom_tool_call_input.delta" if binding.custom else "response.function_call_arguments.delta",
                {"item_id": item.id, "output_index": item.index, "delta": fragment},
            )
        ]

    def replay(
        self, source: ProtocolStream, prompt_tokens: int, completion_tokens: int, finish_reason: str, skip: int = 0
    ) -> list[bytes]:
        """The events of ``source``'s finished reply from its item ``skip`` on, with its response, item,
        signature and tool call identities: the client's retry receives the reply the session recorded,
        less the items it already holds, and its next request then matches that reply's history."""
        self.response_id, self.created = source.response_id, source.created
        events = self.start()
        for item in source.items[skip:]:
            clone = _Item(
                item.kind,
                len(self.items),
                id=item.id,
                call_id=item.call_id,
                binding=item.binding,
                signature=item.signature,
            )
            self.items.append(clone)
            events.extend(self._open(clone))
            if item.kind == "tool":
                index = len(self.tools)
                self.tools[index] = clone
                events.extend(self._tool_delta(index, item.arguments, first=True))
            else:
                events.extend(self._text(item.kind, item.text))
        events.extend(self.finish(prompt_tokens, completion_tokens, finish_reason))
        return events

    @property
    def message(self) -> JsonObject:
        """Canonical assistant representation for matching the next request."""
        result: JsonObject = {
            "role": "assistant",
            "content": "".join(item.text for item in self.items if item.kind == "text") or None,
        }
        reasoning = "".join(item.text for item in self.items if item.kind == "reasoning")
        if reasoning:
            result["reasoning"] = reasoning
        if self.tools:
            result["tool_calls"] = [
                {
                    "id": item.call_id,
                    "type": "function",
                    "function": {"name": item.binding.name, "arguments": item.arguments},
                }
                for item in self.tools.values()
                if item.binding is not None
            ]
        return result

    def finish(self, prompt_tokens: int, completion_tokens: int, finish_reason: str = "stop") -> list[bytes]:
        if self.closed:
            raise RuntimeError("protocol stream already closed")
        if finish_reason not in ("stop", "length", "tool_calls"):
            raise ValueError(f"generation did not complete normally: {finish_reason}")
        # A length terminal owns exact partial evidence, but does not claim a complete tool call.
        incomplete_tools = set()
        declared: set[str] | None = None
        for item in self.tools.values():
            arguments = tool_arguments(item.arguments)
            if arguments is None:
                if finish_reason != "length":
                    if self.recover_tool_errors and not (item.binding is not None and item.binding.custom):
                        item.arguments = json.dumps(
                            {"_malformed_arguments": _sanitize_xml_reserved(item.arguments)}, ensure_ascii=False
                        )
                        arguments = tool_arguments(item.arguments)
                        if declared is None:
                            declared = self._declared_tool_names()
                        if (
                            item.binding is None
                            or item.binding.name in declared
                            or item.binding.client_name in declared
                        ):
                            raw_name = item.binding.client_name if item.binding is not None else "tool"
                            safe_name = _sanitize_tool_name(raw_name, declared, prefix="_malformed_")
                            item.binding = ToolBinding(name=safe_name, client_name=safe_name, custom=False)
                        self.recovered_tool_error = True
                    else:
                        raise RefusedOutput("complete tool arguments must be a JSON object")
                else:
                    incomplete_tools.add(item.index)
                    continue
            if item.binding is not None and item.binding.custom:
                text = _string(arguments.get("input"), "custom_tool.input")
                if text != item.text:
                    raise RefusedOutput("custom tool stream differs from final input")
        events = self._flush_deferred()
        has_tools = bool(self.tools)
        reason = "length" if finish_reason == "length" else "tool_calls" if has_tools else "stop"
        usage: JsonObject = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        if self.request.protocol == "chat":
            events.append(self._event(None, self._chat({}, reason)))
            events.append(
                self._event(
                    None,
                    {
                        "id": self.response_id,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model,
                        "choices": [],
                        "usage": usage,
                    },
                )
            )
            events.append(b"data: [DONE]\n\n")
            self.response = {
                "id": self.response_id,
                "object": "chat.completion",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "message": self.message, "finish_reason": reason}],
                "usage": usage,
            }
        elif self.request.protocol == "anthropic":
            for item in self.items:
                if item.kind == "reasoning":
                    events.append(
                        self._event(
                            "content_block_delta",
                            {"index": item.index, "delta": {"type": "signature_delta", "signature": item.signature}},
                        )
                    )
                events.append(self._event("content_block_stop", {"index": item.index}))
            stop = "max_tokens" if reason == "length" else "tool_use" if has_tools else "end_turn"
            anthropic_usage: JsonObject = {"input_tokens": prompt_tokens, "output_tokens": completion_tokens}
            events.append(
                self._event(
                    "message_delta", {"delta": {"stop_reason": stop, "stop_sequence": None}, "usage": anthropic_usage}
                )
            )
            events.append(self._event("message_stop", {}))
            self.response = {
                "id": self.response_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [
                    self._anthropic_block(item, completed=True)
                    for item in self.items
                    if item.index not in incomplete_tools
                ]
                or [{"type": "text", "text": ""}],
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": anthropic_usage,
            }
        else:
            for item in self.items:
                common: JsonObject = {"item_id": item.id, "output_index": item.index}
                if item.kind in ("text", "reasoning"):
                    reasoning = item.kind == "reasoning"
                    common["summary_index" if reasoning else "content_index"] = 0
                    events.append(
                        self._event(
                            "response.reasoning_summary_text.done" if reasoning else "response.output_text.done",
                            {**common, "text": item.text},
                        )
                    )
                    events.append(
                        self._event(
                            "response.reasoning_summary_part.done" if reasoning else "response.content_part.done",
                            {
                                **common,
                                "part": {
                                    "type": "summary_text" if reasoning else "output_text",
                                    "text": item.text,
                                    **({} if reasoning else {"annotations": [], "logprobs": []}),
                                },
                            },
                        )
                    )
                else:
                    assert item.binding is not None
                    custom = item.binding.custom
                    events.append(
                        self._event(
                            "response.custom_tool_call_input.done"
                            if custom
                            else "response.function_call_arguments.done",
                            {
                                **common,
                                "input" if custom else "arguments": item.text if custom else item.arguments,
                                "name": item.binding.client_name,
                            },
                        )
                    )
                events.append(
                    self._event(
                        "response.output_item.done",
                        {
                            "output_index": item.index,
                            "item": self._response_item(
                                item, completed=True, incomplete=item.index in incomplete_tools
                            ),
                        },
                    )
                )
            self.response = self._responses("incomplete" if reason == "length" else "completed")
            self.response["output"] = [
                self._response_item(item, completed=True, incomplete=item.index in incomplete_tools)
                for item in self.items
            ]
            self.response["usage"] = {
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
            if reason == "length":
                self.response["incomplete_details"] = {"reason": "max_output_tokens"}
            events.append(
                self._event(
                    "response.incomplete" if reason == "length" else "response.completed", {"response": self.response}
                )
            )
        self.closed = True
        return events

    def error(self, message: str, fields: JsonObject | None = None) -> list[bytes]:
        """The failure event; ``fields`` (the proxy's ``reason``, ``upstream_status``, ``committed``) join its error."""
        if self.errored:
            return []
        self.closed = True
        self.errored = True
        kind = "invalid_request_error" if fields and fields.get("retryable") is False else "server_error"
        error: JsonObject = {"type": kind, "message": message, **(fields or {})}
        if self.request.protocol == "responses":
            self.response = self._responses("failed")
            self.response["error"] = {"code": kind, "message": message, **(fields or {})}
            return [self._event("response.failed", {"response": self.response})]
        return [self._event("error" if self.request.protocol == "anthropic" else None, {"error": error})]
