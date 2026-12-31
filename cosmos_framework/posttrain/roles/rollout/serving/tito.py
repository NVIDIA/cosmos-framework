# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Continuation over actual Engine IDs, independent of training packers.

A completed request is an immutable ancestry snapshot. A request whose submitted history (an assistant turn's
content and reasoning as the served family's ``history_content`` and ``history_reasoning`` read them; with
``call_ids``, an assistant turn that called tools by its call ids alone, since the client may re-serialize its
arguments, text or reasoning while its context stays the model's tokens; a length-truncated reply exactly) and
conditioning equal a snapshot's continues it: only the new messages are rendered, after a short dummy
conversation whose last turn stands in for the generated one (the served family's ``continuation_prefix``,
as Miles' TITO tokenizer does), and their tokens attach to the snapshot's actual tokens (``continuation``).
The history is never rendered again and its media are never processed again. A continuation the dummy
render cannot express exactly is refused, never re-rendered in full. Any other request starts a segment
from one full render. Segment loss_mask is token-aligned and unshifted. Prefix copies in a branch are
context; their original generation records keep sole ownership of those actions.
"""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Literal, Protocol
from uuid import uuid4

from cosmos_framework.posttrain.checkpoint.manifest import json_bytes, sha256
from cosmos_framework.posttrain.roles.rollout.serving.media import MediaOccurrence, RenderedPrompt, render
from cosmos_framework.posttrain.roles.rollout.serving.protocols import reasoning_text
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject, JsonValue

if TYPE_CHECKING:
    from cosmos_framework.posttrain.roles.rollout.serving.media import RenderTransport
    from cosmos_framework.posttrain.roles.rollout.serving.vision import VisionIssue, VisionValidator


def _visible_call(raw: JsonObject) -> JsonObject:
    call = {key: value for key, value in raw.items() if key != "index"}
    arguments = call.get("function", {}).get("arguments")
    if isinstance(arguments, str):
        try:
            call["function"] = {**call["function"], "arguments": json.loads(arguments)}
        except json.JSONDecodeError:
            pass  # Partial visible arguments are unequal unless byte-identical.
    return call


def _call_ids(message: JsonObject) -> list[str] | None:
    """The call ids of an assistant turn that called tools, when every call has one; else None."""
    calls = message.get("tool_calls")
    if message.get("role") != "assistant" or not isinstance(calls, list) or not calls:
        return None
    ids = [call.get("id") if isinstance(call, dict) else None for call in calls]
    return ids if all(isinstance(i, str) and i for i in ids) else None


def _visible(raw: JsonValue, family: ContinuationFamily, call_ids: bool) -> JsonObject:
    if not isinstance(raw, dict):
        raise ValueError("messages must contain objects")
    # With ``call_ids`` a turn that called tools is identified by its call ids alone, as LEGO-RL's proxy anchors
    # it: clients re-serialize the rest of a turn they echo (Claude Code drops a leading `cd <cwd> &&` from Bash,
    # writes Edit's default replace_all, trims text), while its context stays the tokens the model generated.
    if call_ids and (ids := _call_ids(raw)) is not None:
        return {"role": "assistant", "tool_call_ids": ids}
    return _visible_text(raw, family)


def _visible_text(raw: JsonObject, family: ContinuationFamily) -> JsonObject:
    # Visible history only locates ancestry candidates. Full reasoning must
    # match separately before any snapshot tokens may be inherited.
    message = {key: value for key, value in raw.items() if key not in ("reasoning", "reasoning_content")}
    content = message.get("content")
    if content is None:
        message["content"] = ""
    elif isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        # The pinned renderer joins tool-result blocks with newlines before the Qwen template.
        separator = "\n" if message.get("role") == "tool" else ""
        message["content"] = separator.join(str(p["text"]) for p in content)
    if message.get("role") == "assistant" and isinstance(message["content"], str):
        message["content"] = family.history_content(message["content"])
    if "tool_calls" in message:
        message["tool_calls"] = [_visible_call(call) for call in message["tool_calls"]]
    return message


def history_chain(messages: list[JsonValue], family: ContinuationFamily, call_ids: bool = False) -> list[str]:
    """``chain[k]`` keys the visible history ``messages[:k]``: each entry hashes the one before it with the next
    message, so one pass keys every prefix and each message is read once."""
    chain = [sha256(b"")]
    for message in messages:
        chain.append(sha256((chain[-1] + sha256(json_bytes(_visible(message, family, call_ids)))).encode()))
    return chain


def history_key(messages: list[JsonValue], family: ContinuationFamily, call_ids: bool = False) -> str:
    return history_chain(messages, family, call_ids)[-1]


def _same_reasoning(
    current: list[JsonValue], previous: list[JsonValue], family: ContinuationFamily, call_ids: bool = False
) -> bool:
    """Whether ``current`` repeats the reasoning of every message of ``previous``, which it extends visibly, as
    the served family's ``history_reasoning`` reads it; with ``call_ids`` a turn that called tools is its call ids
    (``_visible``), whatever reasoning the client echoes."""
    return all(
        family.history_reasoning(reasoning_text(incoming)) == family.history_reasoning(reasoning_text(recorded))
        for incoming, recorded in zip(current, previous)
        if not call_ids or _call_ids(recorded) is None
    )


def _same_turn(incoming: JsonObject, recorded: JsonObject, family: ContinuationFamily) -> bool:
    """Whether ``incoming`` repeats ``recorded`` exactly, as the served family reads history: visible text, tool
    calls and reasoning."""
    same_text = json_bytes(_visible_text(incoming, family)) == json_bytes(_visible_text(recorded, family))
    return same_text and family.history_reasoning(reasoning_text(incoming)) == family.history_reasoning(
        reasoning_text(recorded)
    )


def history_matches(
    current: list[JsonValue], previous: list[JsonValue], family: ContinuationFamily, call_ids: bool = False
) -> bool:
    return history_key(current, family, call_ids) == history_key(previous, family, call_ids) and _same_reasoning(
        current, previous, family, call_ids
    )


def condition_key(chat: JsonObject, consistent: tuple[str, ...] = ()) -> str:
    """What a continued turn must share with its parent: tools and the processing kwargs, except the template
    kwargs a continuation keeps from its parent (``consistent``, ``ModelFamily.consistent_kwargs``)."""
    kwargs = chat.get("chat_template_kwargs")
    if kwargs is not None:
        kwargs = {key: value for key, value in kwargs.items() if key not in consistent}
    return sha256(
        json_bytes(
            {
                "tools": chat.get("tools"),
                "chat_template_kwargs": kwargs,
                "mm_processor_kwargs": chat.get("mm_processor_kwargs"),
                "media_io_kwargs": chat.get("media_io_kwargs"),
            }
        )
    )


class ContinuationFamily(Protocol):
    """The served family's continuation rules (``families.ModelFamily``)."""

    append_roles: frozenset[str]
    consistent_kwargs: tuple[str, ...]

    def continuation(self, parent: tuple[int, ...], base: tuple[int, ...], suffix: tuple[int, ...]) -> tuple[int, ...]:
        """The tokens after ``parent`` when the render ``base`` continues as ``base + suffix``."""
        ...

    def continuation_prefix(self, reply: JsonObject) -> list[JsonObject]:
        """The dummy conversation new messages render after, ending in a turn standing in for ``reply``."""
        ...

    def history_content(self, content: str) -> str:
        """An assistant turn's text content as history matching compares it."""
        ...

    def history_reasoning(self, reasoning: str) -> str:
        """An assistant turn's reasoning as history matching compares it."""
        ...


class ContinuationError(RuntimeError):
    """The engine's render of a continuation contradicts the dummy it was asked for: a server-side fault."""


@dataclass(frozen=True, slots=True, eq=False)
class _TokenPrefix:
    """One immutable block per turn. Branches can still select any older snapshot."""

    previous: _TokenPrefix | None
    delta: tuple[int, ...]

    def materialize(self) -> tuple[int, ...]:
        if self.previous is None:
            return self.delta
        blocks: list[tuple[int, ...]] = []
        current: _TokenPrefix | None = self
        while current is not None:
            blocks.append(current.delta)
            current = current.previous
        return tuple(chain.from_iterable(reversed(blocks)))


@dataclass(frozen=True)
class Snapshot:
    request_id: str
    response_id: str
    segment_id: str
    history: list[JsonValue]
    condition: str
    # The template kwargs the turn was rendered with: a continuation keeps the family's consistent ones.
    template_kwargs: JsonObject
    token_ids: tuple[int, ...] | _TokenPrefix
    features: JsonObject | None
    media: tuple[MediaOccurrence, ...]
    finish_reason: str | None
    # The served family, whose ``history_content`` the keys read, and whether they read a turn that called tools
    # as its call ids (``Tito.call_ids``).
    family: ContinuationFamily = field(repr=False, compare=False)
    call_ids: bool = field(default=False, repr=False, compare=False)
    # The visible-history keys (``history_chain``) of the whole history and of the history before the reply.
    key: str = field(init=False, repr=False, compare=False)
    prompt_key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        chain = history_chain(self.history, self.family, self.call_ids)
        object.__setattr__(self, "key", chain[-1])
        object.__setattr__(self, "prompt_key", chain[-2])

    def tokens(self) -> tuple[int, ...]:
        return self.token_ids.materialize() if isinstance(self.token_ids, _TokenPrefix) else self.token_ids

    def require_extendable(self) -> None:
        if self.finish_reason == "length":
            raise ValueError(
                "a length-truncated response cannot be continued; retry from history before the truncation"
            )


@dataclass(frozen=True)
class PreparedPrompt:
    request_id: str
    segment_id: str
    parent_request_id: str | None
    reason: str
    token_ids: tuple[int, ...]
    context_delta: tuple[int, ...]
    features: JsonObject | None
    # The whole prepared input: every token, media occurrence and feature, with the render's sampling params.
    rendered: RenderedPrompt
    chat: JsonObject
    condition: str
    continued: bool
    validation_scope: Literal["FULL", "DELTA"] = "FULL"


@dataclass
class _Validation:
    prompt: PreparedPrompt
    generated: int = 0


_FEATURE_LISTS = ("mm_hashes", "mm_placeholders", "kwargs_refs", "kwargs_data", "mm_metadata")


def _media_parts(messages: list[JsonValue]) -> int:
    return sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") in ("image_url", "video_url")
    )


def _joined_features(history: JsonObject | None, new: JsonObject | None, shift: int) -> JsonObject | None:
    """The parent's features followed by the new items, whose placeholders move by ``shift`` tokens."""
    if not new:
        return copy.deepcopy(history)
    new = copy.deepcopy(new)
    for spans in new["mm_placeholders"].values():
        for span in spans:
            span["offset"] += shift
    if not history:
        return new
    counts = {
        modality: (len(history["mm_hashes"].get(modality, [])), len(new["mm_hashes"].get(modality, [])))
        for modality in {*history["mm_hashes"], *new["mm_hashes"]}
    }
    joined: JsonObject = {}
    for key in _FEATURE_LISTS:
        if key not in history and key not in new:
            continue
        if history.get(key) is None and new.get(key) is None:
            joined[key] = None
            continue
        joined[key] = {
            modality: [
                *copy.deepcopy((history.get(key) or {}).get(modality, [None] * before)),
                *(new.get(key) or {}).get(modality, [None] * after),
            ]
            for modality, (before, after) in counts.items()
        }
    return joined


class Tito:
    def __init__(
        self, family: ContinuationFamily, *, call_ids: bool = False, vision: VisionValidator | None = None
    ) -> None:
        self.vision = vision
        self._validated: dict[str, _Validation] = {}
        self.family = family
        # An assistant turn that called tools matches history by its call ids alone (``_visible``).
        self.call_ids = call_ids
        self.snapshots: list[Snapshot] = []
        # Snapshots by ``Snapshot.key``: a request finds its longest visible ancestry from its own history chain,
        # without keying any snapshot's history again.
        self.by_key: dict[str, list[Snapshot]] = {}
        self.leaves: dict[str, Snapshot] = {}
        self.busy: set[str] = set()

    def clear(self) -> None:
        self.snapshots.clear()
        self.by_key.clear()
        self.leaves.clear()
        self.busy.clear()
        self._validated.clear()

    def validate_prompt(self, prepared: PreparedPrompt) -> VisionIssue | None:
        """Only a checked prompt and a fully checked output may become a trusted leaf."""
        if self.vision is None:
            return None
        if prepared.validation_scope == "DELTA":
            issue = self.vision.validate_prompt_tokens(prepared.context_delta)
        else:
            issue = prepared.rendered.validate_vision(self.vision)
        if issue is None:
            self._validated[prepared.request_id] = _Validation(prepared)
        return issue

    def validate_generated_tokens(self, prepared: PreparedPrompt, delta_ids: list[int]) -> VisionIssue | None:
        if self.vision is None:
            return None
        issue = self.vision.validate_generated_tokens(delta_ids)
        if issue is None:
            self._validated[prepared.request_id].generated += len(delta_ids)
        return issue

    def require_validated(self, prepared: PreparedPrompt, generated: int) -> None:
        if self.vision is not None:
            checked = self._validated.get(prepared.request_id)
            if checked is None or checked.prompt is not prepared or checked.generated != generated:
                raise ContinuationError("TITO cannot commit an unchecked prompt or generation")

    def response(self, response_id: str) -> Snapshot:
        matches = [s for s in self.snapshots if s.response_id == response_id]
        if len(matches) != 1:
            raise ValueError("previous_response_id does not identify this session's completed response")
        matches[0].require_extendable()
        return matches[0]

    def prepare_single_turn(
        self, chat: JsonObject, token_ids: list[int], features: JsonObject | None = None
    ) -> PreparedPrompt:
        """Use the exact model input and native sampling parameters for a standalone draw."""
        sampling = {
            key: chat[key]
            for key in (
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "presence_penalty",
                "frequency_penalty",
                "repetition_penalty",
                "seed",
                "stop",
            )
            if key in chat
        }
        if sampling.get("top_k") == 0:
            sampling["top_k"] = -1
        ids = tuple(token_ids)
        rendered = RenderedPrompt(ids, features, sampling, ())
        return self._prepared(
            None,
            "initial",
            uuid4().hex,
            ids,
            ids,
            rendered,
            chat,
            condition_key(chat, self.family.consistent_kwargs),
            False,
        )

    async def prepare(
        self, client: RenderTransport, chat: JsonObject, parent_request_id: str | None = None
    ) -> PreparedPrompt:
        messages = chat["messages"]
        if not isinstance(messages, list):
            raise ValueError("messages must be an array")
        condition = condition_key(chat, self.family.consistent_kwargs)
        chain = history_chain(messages, self.family, self.call_ids)
        matches = next(
            (list(self.by_key[chain[n]]) for n in range(len(messages), 0, -1) if chain[n] in self.by_key), []
        )
        # A truncated reply is a closed leaf only its exact echo names: one the client rewrote (Claude Code echoes
        # a cut-off call as empty arguments) is edited history, rendered independently below.
        matches = [
            s
            for s in matches
            if s.finish_reason != "length" or _same_turn(messages[len(s.history) - 1], s.history[-1], self.family)
        ]
        # A reasoning edit to the longest visible ancestry must not fall back
        # to a shorter snapshot that would turn the edit into a continuation.
        compatible = [
            s
            for s in matches
            if _same_reasoning(messages, s.history, self.family, self.call_ids)
            and s.condition == condition
            and s.finish_reason != "length"
        ]
        parent = compatible[0] if len(compatible) == 1 else matches[0] if len(matches) == 1 else None
        if parent_request_id is not None:
            parent = next(s for s in self.snapshots if s.request_id == parent_request_id)
            parent.require_extendable()
        # A matching completed retry wins over a closed sibling with identical visible history.
        # An explicit safe parent also disambiguates equal-length snapshots, but cannot bypass a
        # longer closed checkpoint with no compatible completed retry.
        for candidate in matches:
            if not compatible and (parent_request_id is None or len(candidate.history) > len(parent.history)):
                if _same_reasoning(messages, candidate.history, self.family, self.call_ids):
                    candidate.require_extendable()
        # Editing a truncated reply must render the actual submitted history independently,
        # even if a shorter, otherwise safe ancestor matches. A later valid branch still wins.
        for candidate in self.snapshots:
            if (
                candidate.finish_reason == "length"
                and len(messages) >= len(candidate.history)
                and (parent is None or len(parent.history) < len(candidate.history))
                and chain[len(candidate.history) - 1] == candidate.prompt_key
                and _same_reasoning(messages, candidate.history[:-1], self.family, self.call_ids)
            ):
                parent = None
                break
        inherited = (
            parent is not None
            and len(parent.history) <= len(messages)
            and chain[len(parent.history)] == parent.key
            and _same_reasoning(messages, parent.history, self.family, self.call_ids)
        )
        if inherited and parent.condition == condition:
            return await self._continue(client, chat, parent, condition)
        reason = "initial" if not self.snapshots else "conditioning_changed" if inherited else "history_changed"
        full = await render(client, chat)
        return self._prepared(parent, reason, uuid4().hex, full.token_ids, full.token_ids, full, chat, condition, False)

    async def _continue(
        self, client: RenderTransport, chat: JsonObject, parent: Snapshot, condition: str
    ) -> PreparedPrompt:
        """Render only ``chat``'s messages after ``parent``'s history, behind the family's dummy conversation."""
        messages = chat["messages"]
        new = messages[len(parent.history) :]
        for index, message in enumerate(new, start=len(parent.history)):
            if message.get("role") not in self.family.append_roles:
                raise ValueError(
                    f"messages[{index}].role {message.get('role')!r} cannot follow a generated turn for this model "
                    f"family (allowed: {sorted(self.family.append_roles)})"
                )
        # Template kwargs the family keeps across a session take the parent's value, or its absence.
        requested = chat.get("chat_template_kwargs") or {}
        kwargs = {key: value for key, value in requested.items() if key not in self.family.consistent_kwargs}
        kwargs.update(
            {key: parent.template_kwargs[key] for key in self.family.consistent_kwargs if key in parent.template_kwargs}
        )
        effective = chat if kwargs == requested else {**chat, "chat_template_kwargs": kwargs}
        dummy = self.family.continuation_prefix(messages[len(parent.history) - 1])
        calls = (
            asyncio.create_task(render(client, {**effective, "messages": dummy, "add_generation_prompt": False})),
            asyncio.create_task(render(client, {**effective, "messages": [*dummy, *new]})),
        )
        try:
            base, rendered = await asyncio.gather(*calls)
        except BaseException:
            # Do not let a sibling keep retrying after the session releases this request.
            for task in calls:
                task.cancel()
            await asyncio.gather(*calls, return_exceptions=True)
            raise
        if rendered.token_ids[: len(base.token_ids)] != base.token_ids:
            raise ValueError(
                "the chat template renders the conversation before the new messages differently once they follow "
                f"(template kwargs {kwargs}): this continuation cannot be prepared from the generated tokens"
            )
        suffix = rendered.token_ids[len(base.token_ids) :]
        parent_ids = parent.tokens()
        try:
            appended = self.family.continuation(parent_ids, base.token_ids, suffix)
        except ValueError as error:
            raise ContinuationError(f"dummy render: {error}") from error
        ids = parent_ids + appended
        # The render placed the suffix at len(base); in the prepared input it starts here.
        shift = len(ids) - len(suffix) - len(base.token_ids)
        for spans in ((rendered.features or {}).get("mm_placeholders") or {}).values():
            if any(span["offset"] < len(base.token_ids) for span in spans):
                raise ContinuationError("dummy render placed media inside the dummy conversation")
        if len(rendered.media) != _media_parts(new):
            raise ContinuationError(
                f"dummy render returned {len(rendered.media)} media items for {_media_parts(new)} new media parts"
            )
        # Only this exact live leaf was admitted by complete(). Decide from this turn's
        # unmerged render; an inherited image does not turn a text delta into a media render.
        continued = self.leaves.get(parent.segment_id) is parent and parent.segment_id not in self.busy
        delta_only = continued and self.vision is not None and not rendered.media and not rendered.features
        media = parent.media + tuple(
            MediaOccurrence(
                occurrence.message_index - len(dummy) + len(parent.history),
                occurrence.part_index,
                occurrence.modality,
                occurrence.source_digest,
                occurrence.semantic_sha256,
                occurrence.artifacts,
            )
            for occurrence in rendered.media
        )
        features = parent.features if delta_only else _joined_features(parent.features, rendered.features, shift)
        whole = RenderedPrompt(ids, features, rendered.sampling_params, media)
        segment_id = parent.segment_id if continued else uuid4().hex
        return self._prepared(
            parent,
            "append" if continued else "branch",
            segment_id,
            ids,
            appended if continued else ids,
            whole,
            effective,
            condition,
            continued,
            validation_scope="DELTA" if delta_only else "FULL",
        )

    def _prepared(
        self,
        parent: Snapshot | None,
        reason: str,
        segment_id: str,
        ids: tuple[int, ...],
        delta: tuple[int, ...],
        rendered: RenderedPrompt,
        chat: JsonObject,
        condition: str,
        continued: bool,
        *,
        validation_scope: Literal["FULL", "DELTA"] = "FULL",
    ) -> PreparedPrompt:
        if self.vision is not None and validation_scope == "FULL":
            rendered = rendered.freeze_media()
        self.busy.add(segment_id)
        return PreparedPrompt(
            uuid4().hex,
            segment_id,
            parent.request_id if parent else None,
            reason,
            ids,
            delta,
            rendered.features,
            rendered,
            copy.deepcopy(chat),
            condition,
            continued,
            validation_scope,
        )

    def complete(
        self,
        prepared: PreparedPrompt,
        reply: JsonObject,
        output_ids: tuple[int, ...],
        response_id: str,
        *,
        finish_reason: str | None,
        owned_messages: list[JsonValue] | None = None,
    ) -> None:
        self.require_validated(prepared, len(output_ids))
        # Sessions already own detached, read-only messages. Only the list we
        # append to must be private. Standalone callers still own their inputs.
        tokens: tuple[int, ...] | _TokenPrefix
        if owned_messages is None:
            messages = prepared.chat["messages"]
            assert isinstance(messages, list)
            history = copy.deepcopy(messages)
            tokens = prepared.token_ids + output_ids
        else:
            history = list(owned_messages)
            parent = self.leaves.get(prepared.segment_id)
            if (
                prepared.continued
                and parent is not None
                and parent.request_id == prepared.parent_request_id
                and isinstance(parent.token_ids, _TokenPrefix)
            ):
                tokens = _TokenPrefix(parent.token_ids, prepared.context_delta + output_ids)
            else:
                # New segments (including branches) own their full initial context.
                tokens = _TokenPrefix(None, prepared.token_ids + output_ids)
        history.append(copy.deepcopy(reply))
        snapshot = Snapshot(
            prepared.request_id,
            response_id,
            prepared.segment_id,
            history,
            prepared.condition,
            copy.deepcopy(prepared.chat.get("chat_template_kwargs") or {}),
            tokens,
            copy.deepcopy(prepared.features),
            prepared.rendered.media,
            finish_reason,
            self.family,
            self.call_ids,
        )
        self.snapshots.append(snapshot)
        self.by_key.setdefault(snapshot.key, []).append(snapshot)
        self.leaves[prepared.segment_id] = snapshot
        self._release(prepared)

    def abort(self, prepared: PreparedPrompt) -> None:
        self._release(prepared)

    def _release(self, prepared: PreparedPrompt) -> None:
        self._validated.pop(prepared.request_id, None)
        self.busy.discard(prepared.segment_id)
