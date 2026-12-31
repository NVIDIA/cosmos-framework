# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Model families: what the agent proxy and its vLLM engines know about one model's chat format.

The serving configuration names one family by its key in ``FAMILIES`` (``proxy.model_family``, the class's import
path ``module:Class``). A family is a ``ModelFamily`` subclass in this source tree, registered in ``FAMILIES``; its
module and parser plugins lie in the tree too. The one shared framework SFT template is explicitly included in
evaluation snapshots, so the run freezes every file a family loads. The family is the one owner of:

- the official vLLM tool and reasoning parsers, by name. The engines are launched with them and the proxy
  parses every generation with them. ``tool_parser_plugin`` / ``reasoning_parser_plugin`` name vLLM parser
  plugin files (vLLM's own ``--*-parser-plugin`` format) that register further names; both processes load them;
- an optional chat template file the engines use instead of the model's own. The proxy renders through the
  engines, so one template serves rendering and generation;
- the chat template kwargs the proxy defaults on every request (``template_defaults``). Thinking itself
  (``enable_thinking``) is the request's choice and defaults on: the proxy serves reasoning models only, not
  instruct models without thinking;
- how history matching reads an assistant turn's content and reasoning (``history_content``,
  ``history_reasoning``): a client may send back a reply without what the template itself strips from it;
- the TITO boundary (``continuation``): how the tokens the template renders for the messages after a generated
  assistant turn attach to the tokens that turn actually generated;
- how a continued turn is rendered without the history (``continuation_prefix``, ``append_roles``,
  ``consistent_kwargs``): new messages render after a short dummy conversation whose last turn stands in for
  the generated one, as Miles' TITO tokenizer does (``tito.Tito``).

This module imports no vLLM at module level: the configuration loads it in any interpreter.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from cosmos_framework.posttrain.roles.rollout.serving.sampling import TRAINING_LOGPROBS_MODE
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject
from cosmos_framework.posttrain.roles.rollout.serving.vision import VisionValidator

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike

DEFAULT_FAMILY = "cosmos_framework.posttrain.roles.rollout.serving.families:Qwen36"
FRAMEWORK_EMPTY_THINKING_TEMPLATE = (
    Path(__file__).resolve().parents[4]
    / "cosmos_framework/data/reasoner/processors/qwen3vl_presets/chat_templates/qwen3_vl_with_empty_thinking.jinja"
)


@dataclass(frozen=True)
class EndBoundary:
    """A template that closes every assistant turn with ``end``, whose first token is the model's stop token.

    The engine stops at that token (or at another stop token before it), so the rest of ``end`` (Qwen: the
    ``\\n`` after ``<|im_end|>``) is never generated. A continuation inserts the part of ``end`` the generation
    lacks, then the tokens the template renders after it.
    """

    end: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.end:
            raise ValueError("the template has no assistant end boundary")

    def continuation(self, parent: tuple[int, ...], base: tuple[int, ...], suffix: tuple[int, ...]) -> tuple[int, ...]:
        if base[-len(self.end) :] != self.end:
            raise ValueError("the template's assistant boundary changed")
        overlap = max(n for n in range(len(self.end) + 1) if n == 0 or parent[-n:] == self.end[:n])
        return self.end[overlap:] + suffix


class ModelFamily:
    """One model's chat format; subclasses set the class attributes and implement ``continuation``.

    The class attributes are read where the engines are launched; an instance is bound to the served tokenizer
    in the proxy and refuses one it cannot describe.
    """

    tool_parser: ClassVar[str | None] = None
    reasoning_parser: ClassVar[str | None] = None
    training_logprobs_mode: ClassVar[str] = TRAINING_LOGPROBS_MODE
    tool_parser_plugin: ClassVar[str | None] = None
    reasoning_parser_plugin: ClassVar[str | None] = None
    chat_template: ClassVar[str | None] = None
    template_defaults: ClassVar[JsonObject] = {}
    # The roles a continued turn may append after the generated turn, and the template kwargs a continued turn
    # keeps from the turn it continues (Miles ``FixedTemplate.allowed_append_roles``/``consistant_kwargs``).
    append_roles: ClassVar[frozenset[str]] = frozenset({"system", "user", "assistant", "tool"})
    consistent_kwargs: ClassVar[tuple[str, ...]] = ()
    # The generated text that opens a tool call, a token of its own: the proxy holds a generation's output from it
    # to the end and parses the call once (``parsing.OutputParser``). None parses every chunk as it streams.
    tool_call_start: ClassVar[str | None] = None

    # Checkpoint tensors this family's engines do not load beyond ``weights.UNSERVED_CHECKPOINT_PREFIXES``: the weight
    # stream must cover the served checkpoint without them.
    unserved_checkpoint_prefixes: ClassVar[tuple[str, ...]] = ()
    fp32_buffer_suffixes: ClassVar[tuple[str, ...]] = ()
    # Source category and TP eligibility, independent of whether the native planner could trace the layer.
    tp_weight_layout: ClassVar[Callable[[str], tuple[str, bool]] | None] = None

    def history_content(self, content: str) -> str:
        """An assistant turn's text content as history matching compares it (``tito.history_chain``).

        The reply keeps what the parser returned; a continued turn reuses the generated tokens, never this text.
        The default compares the content exactly.
        """
        return content

    def history_reasoning(self, reasoning: str) -> str:
        """An assistant turn's reasoning as history matching compares it (``tito._same_reasoning``); as
        ``history_content``, only differences the template does not render may be dropped. The default is exact."""
        return reasoning

    @classmethod
    def validate_artifact(cls, model_path: str) -> None:
        """Validate the selected family's model artifact before starting its engines."""

    @classmethod
    def vision_validator(cls, identity: JsonObject) -> VisionValidator | None:
        """Bind a model's token rules once the engines agree on their live configuration."""
        return None

    def continuation_prefix(self, reply: JsonObject) -> list[JsonObject]:
        """The dummy conversation a continued turn's new messages render after: Miles' generic
        ``[dummy system, dummy assistant]``, the assistant keeping the generated ``reply``'s tool calls."""
        return [
            {"role": "system", "content": "dummy system"},
            {"role": "assistant", "content": "", "reasoning": " ", "tool_calls": reply.get("tool_calls") or []},
        ]

    def __init__(self, tokenizer: TokenizerLike) -> None:
        del tokenizer

    def continuation(self, parent: tuple[int, ...], base: tuple[int, ...], suffix: tuple[int, ...]) -> tuple[int, ...]:
        """The tokens that follow ``parent`` (a completed request's prompt plus generated output).

        ``base`` renders the history through that request's reply, and ``base + suffix`` renders the history
        the client sends next. Raises when ``base`` does not end as this family's template closes a turn.
        """
        raise NotImplementedError

    @classmethod
    def files(cls) -> tuple[str, ...]:
        """The family's own files: its module, chat template and parser plugins."""
        paths = (inspect.getfile(cls), cls.chat_template, cls.tool_parser_plugin, cls.reasoning_parser_plugin)
        return tuple(path for path in paths if path is not None)

    @classmethod
    def file_digests(cls) -> dict[str, str]:
        """Content digests of ``files()``, so a serving identity tells a changed family file apart."""
        return {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in cls.files()}

    @classmethod
    def engine_arguments(cls) -> list[str]:
        """The ``vllm serve`` arguments that give an engine this family's parsers and template."""
        arguments: list[str] = []
        if cls.reasoning_parser is not None:
            arguments += ["--reasoning-parser", cls.reasoning_parser]
        if cls.tool_parser is not None:
            arguments += ["--enable-auto-tool-choice", "--tool-call-parser", cls.tool_parser]
        if cls.tool_parser_plugin is not None:
            arguments += ["--tool-parser-plugin", cls.tool_parser_plugin]
        if cls.reasoning_parser_plugin is not None:
            arguments += ["--reasoning-parser-plugin", cls.reasoning_parser_plugin]
        if cls.chat_template is not None:
            arguments += ["--chat-template", cls.chat_template]
        return arguments

    @classmethod
    def load_parsers(cls) -> None:
        """Load the parser plugins into this process and refuse parser names vLLM does not know."""
        from vllm.parser import ParserManager
        from vllm.reasoning import ReasoningParserManager
        from vllm.tool_parsers import ToolParserManager

        if cls.tool_parser_plugin is not None:
            ToolParserManager.import_tool_parser(cls.tool_parser_plugin)
        if cls.reasoning_parser_plugin is not None:
            ReasoningParserManager.import_reasoning_parser(cls.reasoning_parser_plugin)
        # vLLM logs and skips a plugin file that fails to import; its names are then unknown here.
        ParserManager.get_parser(
            tool_parser_name=cls.tool_parser, reasoning_parser_name=cls.reasoning_parser, enable_auto_tools=True
        )


class SingleTurn(ModelFamily):
    """Use the checkpoint's native chat template and preserve generated text for the GRPO reward provider."""

    training_logprobs_mode = "raw_logprobs"

    @classmethod
    def logprobs_mode(cls, sampler_top_k: int) -> str:
        """Centering uses the post-temperature distribution for both the sampled token and the head."""
        return TRAINING_LOGPROBS_MODE if sampler_top_k else cls.training_logprobs_mode

    def continuation(self, parent: tuple[int, ...], base: tuple[int, ...], suffix: tuple[int, ...]) -> tuple[int, ...]:
        raise ValueError("single-turn GRPO opens a new training session for each generation")


class QwenChatMLFamily(ModelFamily):
    """Shared ChatML turn boundary, independent of the tool syntax and history a template renders."""

    reasoning_parser: ClassVar[str | None] = "qwen3"
    boundary: EndBoundary

    def __init__(self, tokenizer: TokenizerLike) -> None:
        end = tuple(tokenizer.encode("<|im_end|>\n", add_special_tokens=False))
        if not end or tokenizer.convert_tokens_to_ids("<|im_end|>") != end[0]:
            raise ValueError(f"{type(self).__name__} requires a tokenizer with the Qwen boundary token <|im_end|>")
        self.boundary = EndBoundary(end)

    def continuation(self, parent: tuple[int, ...], base: tuple[int, ...], suffix: tuple[int, ...]) -> tuple[int, ...]:
        return self.boundary.continuation(parent, base, suffix)


class Qwen36(QwenChatMLFamily):
    """Qwen3.5/3.6: XML tool calls, ``<think>`` reasoning, turns closed by ``<|im_end|>\\n``.

    ``templates/qwen3.6.jinja`` is Miles' ``qwen3.6_fixed.jinja``: the model's own chat template (Qwen/Qwen3.6-35B-A3B,
    Apache-2.0) without its refusal of a conversation that holds no user query, so a continued turn renders behind
    Miles' generic dummy conversation. Every conversation with a user query renders as with the model's template.
    """

    tool_parser: ClassVar[str | None] = "qwen3_coder"
    chat_template: ClassVar[str | None] = str(Path(__file__).with_name("templates") / "qwen3.6.jinja")
    # Historical thinking defaults on: otherwise the template drops it before the last user query, and agents
    # add user turns mid-task (dsh tool images, Terminus-2 tool output). An explicit false keeps the template's
    # own rule.
    template_defaults: ClassVar[JsonObject] = {"preserve_thinking": True}
    # Miles ``Qwen36TITOTokenizer``: no mid-conversation system message; image numbering keeps its session value.
    # The dummy has no user query, so it renders the same when one follows: with ``preserve_thinking`` false a
    # continuation keeps the generated thinking (Miles forces ``preserve_thinking`` on instead).
    append_roles: ClassVar[frozenset[str]] = frozenset({"user", "assistant", "tool"})
    consistent_kwargs: ClassVar[tuple[str, ...]] = ("add_vision_id",)
    # Reasoning has ended when a call opens, so the held call parsed once gives the reply the streamed parse gives.
    tool_call_start: ClassVar[str | None] = "<tool_call>"


def _qwen3_content(content: str) -> str:
    # vLLM's hermes parser returns the template's separator after </think> as content, so a tool call's turn
    # reads "\n\n", which a client may send back as null (dsh drops whitespace-only text). The template
    # renders an assistant turn as ``... '\n</think>\n\n' + content.lstrip('\n')``, as the Qwen3-VL Thinking
    # template does: leading newlines are not the turn's content.
    return content.lstrip("\n")


def _empty_thinking_content(content: str) -> str:
    return content.strip("\n")


def _vision_reasoning(reasoning: str) -> str:
    # These templates read ``reasoning_content`` only when it is not blank (``| trim | length > 0``), so any
    # whitespace-only reasoning renders as none.
    return reasoning.strip("\n") if reasoning.strip() else ""


def _validate_qwen3_vl(family: type[ModelFamily], model_path: str) -> None:
    config = json.loads((Path(model_path) / "config.json").read_text())
    if config.get("model_type") not in {"qwen3_vl", "qwen3_vl_moe"}:
        raise ValueError(
            f"{family.__name__} requires a Qwen3-VL dense or MoE artifact at {model_path!r}; "
            f"the selected serving template is {family.chat_template!r}"
        )
    # --chat-template selects this source file; tokenizer/processor template copies are not rendered.


class Qwen3(QwenChatMLFamily):
    """Qwen3: JSON tool calls in ``<tool_call>`` (vLLM ``hermes``), same reasoning and turn boundary as Qwen3.6.

    ``templates/qwen3.jinja`` is the official Qwen3 chat template (Qwen/Qwen3-8B) with the two changes Miles'
    ``qwen3_fixed.jinja`` makes, both templates Apache-2.0. ``preserve_thinking`` (Qwen3.6's switch, where Miles
    has the inverse ``clear_thinking``) keeps every historical assistant turn's thinking. An assistant turn
    renders its think block whether or not another message follows it, so a turn's render does not change once
    the conversation continues. Without the switch, thinking before the last user query is dropped as in the
    official template.
    """

    tool_parser: ClassVar[str | None] = "hermes"
    chat_template: ClassVar[str | None] = str(Path(__file__).with_name("templates") / "qwen3.jinja")
    template_defaults: ClassVar[JsonObject] = {"preserve_thinking": True}
    # Held parsing is measured against the streamed parse for ``qwen3_coder`` only.
    tool_call_start: ClassVar[str | None] = None
    # Miles ``Qwen3TITOTokenizer`` uses the defaults: every role; its template has no image numbering.

    def history_content(self, content: str) -> str:
        return _qwen3_content(content)

    def history_reasoning(self, reasoning: str) -> str:
        # vLLM's qwen3 reasoning parser keeps every newline between <think> and </think>, so a turn with no
        # thought reads as newlines only, which a client may drop (dsh drops whitespace-only thinking). The
        # template renders ``'<think>\n' + reasoning_content.strip('\n') + '\n</think>'``.
        return reasoning.strip("\n")


class Qwen3VLThinking(QwenChatMLFamily):
    """Qwen3-VL Thinking: Qwen3's tool calls, reasoning and turn boundary, with a vision template.

    Qwen3-VL Thinking uses the bundled ``templates/qwen3_vl_thinking.jinja`` in place of the
    checkpoint's chat template. The serving identity records the template bytes in ``file_digests``.

    Every assistant turn renders its think block, empty when the turn has no reasoning, so a turn's render does
    not change once the conversation continues. Images and videos render in user and tool messages; system and
    assistant messages render their text only. A system
    message renders only as the first message: one later in the conversation renders nothing, whether the
    history is rendered whole or a continuation renders it behind the dummy. ``enable_thinking`` (the proxy's
    default is true) opens ``<think>`` in the generation prompt; false closes an empty one there.
    """

    tool_parser: ClassVar[str | None] = "hermes"
    chat_template: ClassVar[str | None] = str(Path(__file__).with_name("templates") / "qwen3_vl_thinking.jinja")
    # ``add_vision_id`` is pinned off, as the template's own default: with it on, each image's placeholder
    # carries a running ``Picture N:`` counter over the whole history, which renumbers a turn once the history
    # grows and so rewrites it.
    template_defaults: ClassVar[JsonObject] = {"add_vision_id": False}
    # As Qwen3.6, whose template numbers images too: a continuation keeps the session's numbering rather than
    # restarting it behind the dummy conversation. A client that overrides the default is held to it.
    consistent_kwargs: ClassVar[tuple[str, ...]] = ("add_vision_id",)

    @classmethod
    def validate_artifact(cls, model_path: str) -> None:
        _validate_qwen3_vl(cls, model_path)

    def history_content(self, content: str) -> str:
        return _qwen3_content(content)

    def history_reasoning(self, reasoning: str) -> str:
        return _vision_reasoning(reasoning)


class Qwen3VLEmptyThinking(QwenChatMLFamily):
    """Qwen3-VL with the framework's canonical agentic-SFT template.

    The source snapshot includes this shared resource and the family digest binds its bytes.
    Unlike Qwen3VLThinking, its historical assistant content strips trailing newlines too.
    """

    tool_parser: ClassVar[str | None] = "hermes"
    chat_template: ClassVar[str | None] = str(FRAMEWORK_EMPTY_THINKING_TEMPLATE)
    template_defaults: ClassVar[JsonObject] = {"add_vision_id": False}
    consistent_kwargs: ClassVar[tuple[str, ...]] = ("add_vision_id",)

    @classmethod
    def validate_artifact(cls, model_path: str) -> None:
        _validate_qwen3_vl(cls, model_path)

    def history_content(self, content: str) -> str:
        return _empty_thinking_content(content)

    def history_reasoning(self, reasoning: str) -> str:
        return _vision_reasoning(reasoning)




FAMILIES: dict[str, type[ModelFamily]] = {
    f"{__name__}:{family.__name__}": family
    for family in (Qwen36, Qwen3, Qwen3VLThinking, Qwen3VLEmptyThinking, SingleTurn)
}

# The posttrain tree: the launcher freezes it into every run's source snapshot, and a run's processes import it from
# there, so a family's files inside it are the bytes every process of the run loads.
SOURCE_ROOT = Path(__file__).resolve().parents[3]


def uses_shared_engine_load(
    family: type[ModelFamily],
    *,
    direct_group_affinity: bool = False,
    multi_turn_session_routing: str = "consistent_hash",
    multi_turn_eval_session_routing: str = "consistent_hash",
    replicas: int | None = None,
) -> bool:
    """Return whether serving needs ``SharedEngineLoad`` tracking and worker-0 KV polling."""
    return (
        family is SingleTurn
        or direct_group_affinity
        or (
            (replicas is None or replicas > 1)
            and "least_load" in (multi_turn_session_routing, multi_turn_eval_session_routing)
        )
    )


def load_family(path: str) -> type[ModelFamily]:
    """The registered family ``path`` names, its own files checked; raises naming the key on any other value."""
    family = FAMILIES.get(path) if isinstance(path, str) else None
    if family is None:
        raise ValueError(f"proxy.model_family must be one of {sorted(FAMILIES)}, not {path!r}")
    for key in ("tool_parser", "reasoning_parser"):
        if family is not SingleTurn and (not isinstance(getattr(family, key, None), str) or not getattr(family, key)):
            raise ValueError(f"proxy.model_family {path!r}: {key} must be a nonempty vLLM parser name")
    files = {key: getattr(family, key) for key in ("chat_template", "tool_parser_plugin", "reasoning_parser_plugin")}
    files["module"] = inspect.getfile(family)
    for key, value in files.items():
        # Resolved, so a symlink in the tree cannot name a file outside it.
        if value is not None and not (
            Path(value).is_absolute()
            and Path(value).is_file()
            and (
                Path(value).resolve().is_relative_to(SOURCE_ROOT)
                or (key == "chat_template" and Path(value).resolve() == FRAMEWORK_EMPTY_THINKING_TEMPLATE)
            )
        ):
            raise ValueError(f"proxy.model_family {path!r}: {key} {value} must be an existing file in {SOURCE_ROOT}")
    return family
