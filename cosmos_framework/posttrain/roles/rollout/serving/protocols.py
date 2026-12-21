# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Client protocols at the independent serving boundary.

Normalization preserves media blocks and tool-result ownership. Generation facts
belong to Session/TITO; this module only owns the client-visible representation.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass

from cosmos_framework.posttrain.roles.rollout.serving.types import ClientProtocol, JsonObject, JsonValue


@dataclass(frozen=True)
class ToolBinding:
    name: str
    client_name: str
    namespace: str | None = None
    custom: bool = False


@dataclass(frozen=True)
class NormalizedRequest:
    protocol: ClientProtocol
    chat: JsonObject
    stream: bool
    tool_bindings: tuple[ToolBinding, ...]
    previous_response_id: str | None = None
    origin: JsonObject | None = None


def _object(value: JsonValue, key: str) -> JsonObject:
    if not isinstance(value, dict):
        raise ValueError(f"{key}: expected an object")
    return value


def _array(value: JsonValue, key: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise ValueError(f"{key}: expected an array")
    return value


def _string(value: JsonValue, key: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{key}: expected a string")
    return value


def tool_arguments(value: str) -> JsonObject | None:
    """Return complete object arguments, without repairing partial model output."""
    try:
        arguments = json.loads(value)
    except json.JSONDecodeError:
        return None
    return arguments if isinstance(arguments, dict) else None


def reasoning_text(message: JsonObject, path: str = "message") -> str:
    """One meaning for the supported reasoning aliases, including explicit clears."""
    values = [
        "" if message[key] is None else _string(message[key], f"{path}.{key}")
        for key in ("reasoning", "reasoning_content")
        if key in message
    ]
    if len(values) == 2 and values[0] != values[1]:
        raise ValueError(f"{path}.reasoning and {path}.reasoning_content: conflicting values")
    return values[0] if values else ""


def _name(name: str, namespace: str | None) -> str:
    return f"{namespace}__{name}" if namespace else name


def _content(value: JsonValue, key: str, *, preserve_text_blocks: bool = False) -> JsonValue:
    """Convert protocol media spelling without relocating it to another role."""
    if isinstance(value, str) or value is None:
        return value
    parts: list[JsonValue] = []
    for index, raw in enumerate(_array(value, key)):
        path = f"{key}[{index}]"
        block = _object(raw, path)
        kind = block.get("type")
        if kind in ("text", "input_text", "output_text"):
            parts.append({"type": "text", "text": _string(block.get("text"), path + ".text")})
        elif kind == "input_image":
            image: JsonObject = {"url": _string(block.get("image_url"), path + ".image_url")}
            if block.get("detail") is not None:
                image["detail"] = block["detail"]
            parts.append({"type": "image_url", "image_url": image})
        elif kind in ("image_url", "video_url"):
            _object(block.get(str(kind)), path + "." + str(kind))
            parts.append(copy.deepcopy(block))
        elif kind in ("image", "video"):
            source = _object(block.get("source"), path + ".source")
            if source.get("type") == "url":
                url = _string(source.get("url"), path + ".source.url")
            elif source.get("type") == "base64":
                mime = _string(source.get("media_type"), path + ".source.media_type")
                data = _string(source.get("data"), path + ".source.data")
                url = f"data:{mime};base64,{data}"
            else:
                raise ValueError(f"{path}.source.type: unsupported media source")
            media_key = f"{kind}_url"
            parts.append({"type": media_key, media_key: {"url": url}})
        elif kind == "input_video":
            parts.append(
                {"type": "video_url", "video_url": {"url": _string(block.get("video_url"), path + ".video_url")}}
            )
        else:
            raise ValueError(f"{path}.type: unsupported content {kind!r}")
    if not preserve_text_blocks and all(isinstance(part, dict) and part.get("type") == "text" for part in parts):
        return "".join(_string(_object(part, key)["text"], key) for part in parts)
    return parts


def _tools(value: JsonValue, protocol: ClientProtocol) -> tuple[list[JsonValue], tuple[ToolBinding, ...]]:
    tools: list[JsonValue] = []
    bindings: list[ToolBinding] = []

    def add(raw: JsonValue, path: str, namespace: str | None = None) -> None:
        tool = _object(raw, path)
        kind = tool.get("type", "function")
        if kind == "namespace":
            if namespace is not None:
                raise ValueError(f"{path}: nested tool namespaces are unsupported")
            namespace = _string(tool.get("name"), path + ".name")
            for i, child in enumerate(_array(tool.get("tools"), path + ".tools")):
                add(child, f"{path}.tools[{i}]", namespace)
            return
        if kind not in ("function", "custom"):
            raise ValueError(f"{path}.type: server-side tool {kind!r} is unsupported")
        custom = protocol == "responses" and kind == "custom"
        fn = _object(tool.get("function"), path + ".function") if protocol == "chat" else tool
        client_name = _string(fn.get("name"), path + ".name")
        name = _name(client_name, namespace)
        if any(binding.name == name for binding in bindings):
            raise ValueError(f"{path}.name: duplicate or colliding tool {name!r}")
        description = _string(fn.get("description", ""), path + ".description")
        if custom:
            parameters: JsonObject = {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            }
            fmt = fn.get("format")
            if fmt is not None:
                description += "\nThe input string must satisfy this format:\n" + json.dumps(fmt, ensure_ascii=False)
        else:
            schema_key = "input_schema" if protocol == "anthropic" else "parameters"
            parameters = _object(fn.get(schema_key, {"type": "object", "properties": {}}), path + "." + schema_key)
        definition: JsonObject = {"name": name, "description": description, "parameters": parameters}
        if fn.get("strict") is not None:
            definition["strict"] = fn["strict"]
        tools.append({"type": "function", "function": definition})
        bindings.append(ToolBinding(name, client_name, namespace, custom))

    for i, tool in enumerate(_array(value, "tools")):
        add(tool, f"tools[{i}]")
    return tools, tuple(bindings)


def _assistant(messages: list[JsonValue]) -> JsonObject:
    if messages and isinstance(messages[-1], dict) and messages[-1].get("role") == "assistant":
        return messages[-1]
    message: JsonObject = {"role": "assistant", "content": None}
    messages.append(message)
    return message


def _responses_messages(payload: JsonObject) -> list[JsonValue]:
    messages: list[JsonValue] = []
    if payload.get("instructions"):
        messages.append({"role": "system", "content": _string(payload["instructions"], "instructions")})
    items = payload.get("input", [])
    if isinstance(items, str):
        messages.append({"role": "user", "content": items})
        return messages
    for i, raw in enumerate(_array(items, "input")):
        path = f"input[{i}]"
        item = _object(raw, path)
        kind = item.get("type", "message")
        if kind == "message":
            role = _string(item.get("role"), path + ".role")
            content = _content(item.get("content"), path + ".content")
            if role == "assistant":
                previous = _assistant(messages)
                existing = previous.get("content")
                # Responses can interleave text items and parallel tool calls in
                # one turn; their item boundaries are not Chat turn boundaries.
                if existing is None:
                    previous["content"] = content
                elif content is not None:
                    if isinstance(existing, str) and isinstance(content, str):
                        previous["content"] = existing + content
                    else:
                        previous["content"] = [
                            *([{"type": "text", "text": existing}] if isinstance(existing, str) else existing),
                            *([{"type": "text", "text": content}] if isinstance(content, str) else content),
                        ]
            else:
                messages.append({"role": role, "content": content})
        elif kind == "reasoning":
            if item.get("encrypted_content"):
                raise ValueError(f"{path}.encrypted_content: opaque reasoning cannot be reconstructed")
            blocks = item.get("content") or item.get("summary") or []
            reasoning = "".join(
                _string(_object(block, path).get("text"), path + ".text") for block in _array(blocks, path)
            )
            _assistant(messages)["reasoning"] = reasoning
        elif kind in ("function_call", "custom_tool_call"):
            namespace = item.get("namespace")
            name = _name(
                _string(item.get("name"), path + ".name"),
                _string(namespace, path + ".namespace") if namespace is not None else None,
            )
            arguments = (
                json.dumps({"input": _string(item.get("input"), path + ".input")}, ensure_ascii=False)
                if kind == "custom_tool_call"
                else _string(item.get("arguments"), path + ".arguments")
            )
            call: JsonObject = {
                "id": _string(item.get("call_id"), path + ".call_id"),
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            assistant = _assistant(messages)
            calls = _array(assistant.setdefault("tool_calls", []), path + ".tool_calls")
            calls.append(call)
        elif kind in ("function_call_output", "custom_tool_call_output"):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _string(item.get("call_id"), path + ".call_id"),
                    "content": _content(item.get("output"), path + ".output", preserve_text_blocks=True),
                }
            )
        else:
            raise ValueError(f"{path}.type: unsupported Responses item {kind!r}")
    return messages


def _system_parts(value: JsonValue, key: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        texts = [value]
    else:
        texts = []
        for index, raw in enumerate(_array(value, key)):
            block = _object(raw, f"{key}[{index}]")
            if block.get("type") != "text":
                raise ValueError(f"{key}[{index}].type: system content must be text")
            texts.append(_string(block.get("text"), f"{key}[{index}].text"))
    # Match native vLLM attribution handling; the changing hash is not an instruction.
    return [text for text in texts if not text.startswith("x-anthropic-billing-header")]


def _anthropic_messages(payload: JsonObject) -> list[JsonValue]:
    messages: list[JsonValue] = []
    system_parts = _system_parts(payload.get("system"), "system")
    for i, raw in enumerate(_array(payload.get("messages"), "messages")):
        path = f"messages[{i}]"
        msg = _object(raw, path)
        role = _string(msg.get("role"), path + ".role")
        content = msg.get("content")
        if role == "system":
            system_parts.extend(_system_parts(content, path + ".content"))
            continue
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        pending: JsonObject = {"role": role, "content": []}
        for j, raw_block in enumerate(_array(content, path + ".content")):
            block_path = f"{path}.content[{j}]"
            block = _object(raw_block, block_path)
            kind = block.get("type")
            if kind == "tool_result":
                if role != "user":
                    raise ValueError(f"{block_path}: tool_result requires user role")
                if pending["content"]:
                    pending["content"] = _content(pending["content"], block_path)
                    messages.append(pending)
                    pending = {"role": role, "content": []}
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": _string(block.get("tool_use_id"), block_path + ".tool_use_id"),
                        "content": _content(
                            block.get("content", ""), block_path + ".content", preserve_text_blocks=True
                        ),
                    }
                )
            elif kind == "tool_use":
                if role != "assistant":
                    raise ValueError(f"{block_path}: tool_use requires assistant role")
                calls = _array(pending.setdefault("tool_calls", []), block_path)
                calls.append(
                    {
                        "id": _string(block.get("id"), block_path + ".id"),
                        "type": "function",
                        "function": {
                            "name": _string(block.get("name"), block_path + ".name"),
                            "arguments": json.dumps(
                                _object(block.get("input"), block_path + ".input"), ensure_ascii=False
                            ),
                        },
                    }
                )
            elif kind == "thinking":
                pending["reasoning"] = _string(pending.get("reasoning", ""), block_path) + _string(
                    block.get("thinking"), block_path + ".thinking"
                )
            else:
                converted = _content([block], block_path)
                if isinstance(converted, str):
                    _array(pending["content"], block_path).append({"type": "text", "text": converted})
                else:
                    _array(pending["content"], block_path).extend(_array(converted, block_path))
        if pending["content"] or pending.get("tool_calls") or pending.get("reasoning"):
            pending["content"] = _content(pending["content"], path + ".content") or None
            messages.append(pending)
    if system_parts:
        # Like native vLLM merge_inline_system, satisfy the Qwen system-first
        # contract. Paragraph separators preserve original text-block boundaries.
        messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return messages


def _consistent_string(name: str, *entries: tuple[str, JsonValue]) -> str | None:
    values = {text for path, value in entries if value is not None and (text := _string(value, path).strip())}
    if len(values) > 1:
        raise ValueError(f"client_metadata.{name}: conflicting values")
    return next(iter(values), None)


def _request_origin(
    protocol: ClientProtocol, payload: JsonObject, headers: Mapping[str, str] | None
) -> JsonObject | None:
    """Extract native caller attribution without letting it enter the model prompt.

    Empty optional fields are absent, including for retry matching. Never emit a kind without caller evidence.
    """
    origin: JsonObject = {}
    if protocol == "anthropic":
        lowered = {str(key).lower(): value for key, value in (headers or {}).items()}
        for name, header in (("session_id", "x-claude-code-session-id"), ("agent_id", "x-claude-code-agent-id")):
            raw = lowered.get(header)
            if raw is not None and (text := _string(raw, header).strip()):
                origin[name] = text
        return {"kind": "claude-code", **origin} if origin else None
    if protocol != "responses" or payload.get("client_metadata") is None:
        return None
    meta = _object(payload["client_metadata"], "client_metadata")
    raw_turn = meta.get("x-codex-turn-metadata")
    if raw_turn is None or (isinstance(raw_turn, str) and not raw_turn.strip()):
        turn_meta: JsonObject = {}
    elif isinstance(raw_turn, str):
        try:
            parsed = json.loads(raw_turn)
        except json.JSONDecodeError as error:
            raise ValueError("client_metadata.x-codex-turn-metadata: invalid JSON") from error
        turn_meta = _object(parsed, "client_metadata.x-codex-turn-metadata")
    else:
        turn_meta = _object(raw_turn, "client_metadata.x-codex-turn-metadata")

    for name in ("thread_id", "parent_thread_id", "request_kind", "subagent_kind"):
        entries = [
            (f"client_metadata.x-codex-turn-metadata.{name}", turn_meta.get(name)),
            (f"client_metadata.{name}", meta.get(name)),
        ]
        if name == "parent_thread_id":
            entries.append(("client_metadata.x-codex-parent-thread-id", meta.get("x-codex-parent-thread-id")))
        if value := _consistent_string(name, *entries):
            origin["subagent" if name == "subagent_kind" else name] = value
    # The turn's native kind is more specific than the transport label (e.g. thread_spawn vs collab_spawn).
    header_kind = _consistent_string(
        "subagent",
        ("client_metadata.x-openai-subagent", meta.get("x-openai-subagent")),
        ("client_metadata.subagent", meta.get("subagent")),
    )
    if header_kind is not None:
        origin.setdefault("subagent", header_kind)
    for path, source in (
        ("client_metadata.x-codex-turn-metadata.thread_source", turn_meta.get("thread_source")),
        ("client_metadata.thread_source", meta.get("thread_source")),
        ("client_metadata.session_source", meta.get("session_source")),
        ("client_metadata.source", meta.get("source")),
    ):
        if source is None:
            continue
        if isinstance(source, str):
            source = source.strip()
            if not source:
                continue
        elif not isinstance(source, dict):
            raise ValueError(f"{path}: expected a string or object")
        origin["source"] = copy.deepcopy(source)
        break
    return {"kind": "codex", **origin} if origin else None


def normalize_request(
    protocol: ClientProtocol,
    payload: JsonObject,
    *,
    template_defaults: JsonObject | None = None,
    headers: Mapping[str, str] | None = None,
) -> NormalizedRequest:
    """Validate client input before it can mutate a session or invoke the model.

    ``template_defaults`` are the served model family's chat template kwargs, which the client may override.
    """
    if protocol not in ("chat", "responses", "anthropic"):
        raise ValueError(f"protocol: unsupported {protocol!r}")
    common = {
        "model",
        "stream",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "seed",
        "tools",
        "tool_choice",
        "metadata",
        "user",
        "stream_options",
        "service_tier",
    }
    allowed = (
        common
        | {
            "chat": {
                "messages",
                "max_tokens",
                "max_completion_tokens",
                "stop",
                "n",
                "parallel_tool_calls",
                "logprobs",
                "top_logprobs",
                "chat_template_kwargs",
                "reasoning_effort",
                "thinking_token_budget",
                "response_format",
            },
            "responses": {
                "input",
                "instructions",
                "max_output_tokens",
                "previous_response_id",
                "store",
                "include",
                "reasoning",
                "text",
                "parallel_tool_calls",
                "truncation",
                "prompt_cache_key",
                "prompt_cache_retention",
                "safety_identifier",
                "background",
                "client_metadata",
                "access_programs",
            },
            "anthropic": {
                "messages",
                "system",
                "max_tokens",
                "stop_sequences",
                "thinking",
                "output_config",
                "context_management",
                "cache_control",
            },
        }[protocol]
    )
    unknown = payload.keys() - allowed
    if unknown:
        raise ValueError("unsupported request field(s): " + ", ".join(sorted(unknown)))
    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream: expected boolean")
    if payload.get("background"):
        raise ValueError("background: asynchronous stored responses are unsupported")
    if payload.get("access_programs"):
        raise ValueError("access_programs: provider access programs are unavailable on this local model")
    if payload.get("n", 1) != 1:
        raise ValueError("n: one generation per request is required for lineage")
    if payload.get("truncation", "disabled") != "disabled":
        raise ValueError("truncation: automatic history truncation is unsupported")
    if payload.get("context_management") is not None:
        management = _object(payload["context_management"], "context_management")
        if management.keys() - {"edits"}:
            raise ValueError("context_management: only edits is supported")
        for index, raw in enumerate(_array(management.get("edits", []), "context_management.edits")):
            key = f"context_management.edits[{index}]"
            edit = _object(raw, key)
            # Claude Code 2.1.280 explicitly asks the server to retain thinking.
            # The independent TITO and the preserve_thinking default honor this request.
            if edit != {"type": "clear_thinking_20251015", "keep": "all"}:
                raise ValueError(f"{key}: only clear_thinking_20251015 with keep='all' is supported")
    if payload.get("logprobs") or payload.get("top_logprobs"):
        raise ValueError("logprobs: exact logprobs are exported in the session trace, not client text events")
    chat: JsonObject = {"model": _string(payload.get("model"), "model"), "stream": True}
    if protocol == "responses":
        chat["messages"] = _responses_messages(payload)
    elif protocol == "anthropic":
        chat["messages"] = _anthropic_messages(payload)
    else:
        messages = copy.deepcopy(_array(payload.get("messages"), "messages"))
        for i, raw in enumerate(messages):
            msg = _object(raw, f"messages[{i}]")
            _string(msg.get("role"), f"messages[{i}].role")
            msg["content"] = _content(
                msg.get("content"), f"messages[{i}].content", preserve_text_blocks=msg["role"] == "tool"
            )
        chat["messages"] = messages
    for index, raw in enumerate(chat["messages"]):
        message = _object(raw, f"messages[{index}]")
        if "reasoning" in message or "reasoning_content" in message:
            reasoning = reasoning_text(message, f"messages[{index}]")
            message.pop("reasoning_content", None)
            message["reasoning"] = reasoning
    if not chat["messages"] and not (protocol == "responses" and payload.get("previous_response_id")):
        raise ValueError("messages/input: at least one message is required")
    tools, bindings = _tools(payload.get("tools") or [], protocol)
    if tools:
        chat["tools"] = tools
    for key in (
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "seed",
        "parallel_tool_calls",
        "reasoning_effort",
        "thinking_token_budget",
    ):
        if payload.get(key) is not None:
            chat[key] = payload[key]
    max_tokens = next(
        (
            payload[key]
            for key in ("max_completion_tokens", "max_output_tokens", "max_tokens")
            if payload.get(key) is not None
        ),
        None,
    )
    if max_tokens is not None:
        chat["max_tokens"] = max_tokens
    if payload.get("stop", payload.get("stop_sequences")) is not None:
        chat["stop"] = payload.get("stop", payload.get("stop_sequences"))
    choice = payload.get("tool_choice") or ("auto" if tools else "none")
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind in ("auto", "any", "none"):
            chat["parallel_tool_calls"] = not choice.get("disable_parallel_tool_use", False)
            choice = "required" if kind == "any" else kind
        else:
            fn = _object(choice["function"], "tool_choice.function") if "function" in choice else choice
            namespace = fn.get("namespace")
            name = _name(
                _string(fn.get("name"), "tool_choice.name"),
                _string(namespace, "tool_choice.namespace") if namespace is not None else None,
            )
            if not any(binding.name == name for binding in bindings):
                raise ValueError(f"tool_choice.name: unknown tool {name!r}")
            choice = {"type": "function", "function": {"name": name}}
    if not isinstance(choice, dict) and choice not in ("auto", "required", "none"):
        raise ValueError("tool_choice: unsupported choice")
    chat["tool_choice"] = choice
    if choice == "none":
        # As SGLang and verl do: no tool definitions are rendered, and OutputParser parses no tool
        # calls, so any call markup stays visible text. Unmodified vLLM renders the tools and drops
        # parsed calls, leaving tokens the client never sees. Moving between turns with tools and
        # "none" changes the rendered prompt, which TITO splits as conditioning_changed.
        chat.pop("tools", None)
    kwargs = copy.deepcopy(_object(payload.get("chat_template_kwargs", {}), "chat_template_kwargs"))
    # Thinking follows the client and defaults on; TITO's condition key keeps the modes apart.
    kwargs.setdefault("enable_thinking", True)
    if type(kwargs["enable_thinking"]) is not bool:
        raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")
    # The served model family's defaults (Qwen: historical thinking on); the client's values win.
    for key, value in (template_defaults or {}).items():
        kwargs.setdefault(key, copy.deepcopy(value))
    if "preserve_thinking" in kwargs and type(kwargs["preserve_thinking"]) is not bool:
        raise ValueError("chat_template_kwargs.preserve_thinking must be a boolean")
    reasoning = _object(payload.get("reasoning") or {}, "reasoning")
    if reasoning.get("effort") is not None:
        chat["reasoning_effort"] = reasoning["effort"]
        kwargs["enable_thinking"] = reasoning["effort"] != "none"
    thinking = payload.get("thinking")
    if thinking is not None:
        thinking = _object(thinking, "thinking")
        if thinking.get("type") not in ("enabled", "disabled", "adaptive"):
            raise ValueError("thinking.type: unsupported mode")
        kwargs["enable_thinking"] = thinking["type"] != "disabled"
        if thinking.get("budget_tokens") is not None:
            chat["thinking_token_budget"] = thinking["budget_tokens"]
    chat["chat_template_kwargs"] = kwargs
    text = _object(payload.get("text") or {}, "text")
    fmt = text.get("format")
    output = _object(payload.get("output_config") or {}, "output_config")
    if output.get("effort") is not None:
        chat["reasoning_effort"] = output["effort"]
    if fmt is None:
        fmt = output.get("format")
    if fmt is not None:
        fmt = _object(fmt, "format")
        if fmt.get("type") == "json_schema":
            chat["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("name", "response"),
                    "schema": fmt.get("schema", fmt.get("json_schema")),
                    "strict": fmt.get("strict", False),
                },
            }
        elif fmt.get("type") in ("text", "json_object"):
            chat["response_format"] = {"type": fmt["type"]}
        else:
            raise ValueError("format.type: unsupported output format")
    if payload.get("response_format") is not None:
        chat["response_format"] = payload["response_format"]
    origin = _request_origin(protocol, payload, headers)
    previous = payload.get("previous_response_id")
    return NormalizedRequest(
        protocol,
        chat,
        stream,
        bindings,
        _string(previous, "previous_response_id") if previous is not None else None,
        origin=origin,
    )
