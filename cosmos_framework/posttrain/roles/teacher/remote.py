# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""An external stock-vLLM server standing in for the in-process engine of :class:`VLLMTeacher`.

The teacher keeps its own request preparation, validation, retries and commit; this facade only
answers ``generate(requests, sampling_params)`` over HTTP. Each request posts the student's exact
token ids to vLLM's token-in endpoint ``/inference/v1/generate`` (no template, no BOS, no truncation;
``vllm serve ... --enable-scale-out`` serves it) with ``prompt_logprobs`` and ``return_token_ids``, so the
server echoes the ids it scored and the teacher refuses any mismatch. A request's images go with it as
``content_parts``: lossless PNG data URLs of the pixels the in-process engine would receive, each with its
content UUID, which the server attaches to the same token ids (``TokensPrompt`` plus ``multi_modal_data``).
Nothing here starts, sleeps, wakes or stops the server, and no local teacher weights or tokenizer are read.

What the facade can and cannot prove (vLLM 0.30, read from the image's source and measured):

* Position alignment is proven per request by the echoed ``prompt_token_ids``; for a request with images
  these are the ids after the server expanded each image marker, which the teacher compares with the
  recorded sequence.
* Vocabulary and template compatibility have only limited evidence: ``/tokenize`` of the student's
  rendered probe texts and ``/detokenize`` of sampled ids must agree with the student tokenizer.
* ``content_parts`` carries images only and no processor keywords, so other media or
  ``mm_processor_kwargs`` are refused here rather than scored differently from an in-process engine.
* The server writes ``-inf`` logprobs as ``-9999.0`` (``clamp_prompt_logprobs``); they are mapped
  back to ``-inf`` so the teacher's finiteness checks see what an in-process engine returns.
* The served weights are identified only by ``served_model_name``, the declared revision and the
  probe digest: replacing the weights behind an unchanged declaration is not detectable.
"""

from __future__ import annotations

import base64
import io
import json
import math
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cosmos_framework.posttrain.roles.teacher.base import TeacherContractError
from cosmos_framework.posttrain.utils.identity import canonical_json_sha256

# vLLM's JSON stand-in for a -inf logprob (vllm/entrypoints/generate/base/serving.py::clamp_prompt_logprobs).
VLLM_NEG_INF_SENTINEL = -9999.0
# vLLM's token-in endpoint (vllm/entrypoints/scale_out/token_in_token_out), served under --enable-scale-out.
GENERATE_PATH = "/inference/v1/generate"


def _content_parts(request: dict[str, Any]) -> list[dict[str, str]]:
    """A request's images as ``content_parts``: PNG data URLs of the same pixels, in order, with their UUIDs."""
    media = request.get("multi_modal_data") or {}
    if set(media) - {"image"}:
        raise TeacherContractError(f"the external teacher sends images only, this request has {sorted(media)}")
    if request.get("mm_processor_kwargs"):
        raise TeacherContractError("the external teacher's content_parts carry no mm_processor_kwargs")
    images = list(media.get("image") or [])
    named = (request.get("multi_modal_uuids") or {}).get("image")
    uuids = [None] * len(images) if named is None else list(named)
    if len(uuids) != len(images):
        raise TeacherContractError(f"{len(images)} images but {len(uuids)} multi_modal_uuids")
    parts = []
    for image, uuid in zip(images, uuids):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")  # lossless: the server decodes the pixels the request holds
        part = {"type": "image_url", "url": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}
        if uuid is not None:
            part["uuid"] = uuid
        parts.append(part)
    return parts


@dataclass(frozen=True)
class RemoteOutput:
    """The fields of a vLLM ``RequestOutput`` that :class:`VLLMTeacher` reads."""

    prompt_token_ids: list[int]
    prompt_logprobs: list[dict[int, dict[str, float]] | None]


class RemoteVLLMEngine:
    """``generate`` over a stock vLLM token-in endpoint, plus capability and vocabulary probes.

    Args:
        base_url: The server root, e.g. ``http://host:8000``.
        served_model_name: The model name the server serves (``/v1/models``).
        declared_revision: The revision the operator declares the server loaded.
        credential_path: A file holding a bearer token, or ``""`` for none.
        timeout_s: Per-request timeout.
        max_concurrency: Requests in flight at once.
    """

    def __init__(
        self,
        base_url: str,
        served_model_name: str,
        declared_revision: str,
        *,
        credential_path: str = "",
        timeout_s: float = 300.0,
        max_concurrency: int = 16,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.served_model_name = served_model_name
        self.declared_revision = declared_revision
        self.timeout_s = float(timeout_s)
        self.max_concurrency = int(max_concurrency)
        self._token = Path(credential_path).read_text().strip() if credential_path else ""
        self.probe_record: dict[str, Any] = {}

    def _call(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        request = urllib.request.Request(
            self.base_url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers=headers,
            method="GET" if payload is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            if error.code == 404 and path == GENERATE_PATH:
                detail += " (start the server with --enable-scale-out)"
            raise TeacherContractError(f"teacher server {path} returned HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise TeacherContractError(f"teacher server {path} is unreachable: {error}") from error

    def probe(self, *, top_k: int, max_model_len: int) -> dict[str, Any]:
        """Check the served model, its context length and that it returns ``top_k`` prompt logprobs."""
        models = self._call("/v1/models")
        entries = {entry.get("id"): entry for entry in models.get("data", [])}
        if self.served_model_name not in entries:
            raise TeacherContractError(
                f"teacher server serves {sorted(entries)}, not the declared {self.served_model_name!r}"
            )
        served_len = entries[self.served_model_name].get("max_model_len")
        if not isinstance(served_len, int) or served_len < max_model_len:
            raise TeacherContractError(
                f"teacher server max_model_len {served_len!r} is below the run's {max_model_len}"
            )
        probe_ids = [0, 1, 2, 3]
        output = self._score_one({"prompt_token_ids": probe_ids}, prompt_logprobs=top_k)
        widths = {len(entry) for entry in output.prompt_logprobs[1:] if entry is not None}
        if not widths or min(widths) < top_k:
            raise TeacherContractError(f"teacher server returned {sorted(widths)} candidates, the run needs {top_k}")
        self.probe_record = {
            "served_model_name": self.served_model_name,
            "declared_revision": self.declared_revision,
            "root": entries[self.served_model_name].get("root"),
            "max_model_len": served_len,
            "top_k": top_k,
        }
        return self.probe_record

    def shared_vocab_bound(self, student_tokenizer: Any) -> int:
        """Limited evidence of a shared vocabulary and template; returns the student's id bound.

        The server's ``/tokenize`` of the probe texts (a chat rendered by the student's template with
        thinking on and off, plus plain text) must equal the student tokenizer's ids, and its
        ``/detokenize`` of the student's special ids must return the same text. This covers the probes
        only; it is not a proof that every token id maps identically.
        """
        vocab = student_tokenizer.get_vocab()
        special_ids = sorted(set(getattr(student_tokenizer, "all_special_ids", []) or []))
        conversation = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2 + 3?"},
            {"role": "assistant", "content": "2 + 3 = 5."},
        ]
        probe_texts = ['Plain text with JSON {"a": [1, 2]} and a newline.\n']
        if getattr(student_tokenizer, "chat_template", None):
            probe_texts += [
                student_tokenizer.apply_chat_template(conversation, tokenize=False, enable_thinking=thinking)
                for thinking in (True, False)
            ]
        records = []
        for text in probe_texts:
            student_ids = student_tokenizer(text, add_special_tokens=False).input_ids
            served = self._call(
                "/tokenize", {"model": self.served_model_name, "prompt": text, "add_special_tokens": False}
            )
            if served.get("tokens") != student_ids:
                raise TeacherContractError("teacher server /tokenize disagrees with the student tokenizer on a probe")
            records.append(student_ids)
        if special_ids:
            decoded = self._call("/detokenize", {"model": self.served_model_name, "tokens": special_ids}).get("prompt")
            if decoded != student_tokenizer.decode(special_ids):
                raise TeacherContractError("teacher server /detokenize disagrees with the student on special tokens")
        self.probe_record["vocab_probe_sha256"] = canonical_json_sha256(
            {"probes": records, "special_ids": special_ids}, context="external teacher vocabulary probe"
        )
        return max(vocab.values(), default=-1) + 1

    def _score_one(self, request: dict[str, Any], *, prompt_logprobs: int) -> RemoteOutput:
        payload: dict[str, Any] = {
            "model": self.served_model_name,
            "token_ids": list(request["prompt_token_ids"]),
            "sampling_params": {
                "max_tokens": 1,
                "temperature": 1.0,
                "top_p": 1.0,
                "prompt_logprobs": prompt_logprobs,
                "detokenize": True,
            },
            "return_token_ids": True,
            "stream": False,
        }
        parts = _content_parts(request)
        if parts:
            payload["content_parts"] = parts
        body = self._call(GENERATE_PATH, payload)
        entries: list[dict[int, dict[str, float]] | None] = []
        for entry in body.get("prompt_logprobs") or []:
            if entry is None:
                entries.append(None)
                continue
            mapped = {}
            for token, record in entry.items():
                value = float(record["logprob"])
                mapped[int(token)] = {"logprob": -math.inf if value == VLLM_NEG_INF_SENTINEL else value}
            entries.append(mapped)
        return RemoteOutput(prompt_token_ids=list(body.get("prompt_token_ids") or []), prompt_logprobs=entries)

    def generate(self, requests: list[dict[str, Any]], sampling_params: Any) -> list[RemoteOutput]:
        """Score every request with the server; ordered like ``requests``."""
        if int(getattr(sampling_params, "max_tokens", 1)) != 1:
            raise TeacherContractError("the external teacher only scores forced sequences (max_tokens=1)")
        width = int(sampling_params.prompt_logprobs)
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            return list(pool.map(lambda request: self._score_one(request, prompt_logprobs=width), requests))
