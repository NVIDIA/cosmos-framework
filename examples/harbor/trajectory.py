# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Record one local policy's text actions in the public Posttrain session formats.

One process owns the policy until the whole group is sealed. Each turn is one
categorical action in the policy's fixed action space, with its original token ID.
The caller owns the task, final verifier decision, version counter and training.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from transformers import AutoTokenizer

from cosmos_framework.posttrain.algorithm.primitives.policy_forward import (
    forward_policy,
    policy_logits,
    prepare_policy_capability,
)
from cosmos_framework.posttrain.roles.rollout.serving.families import ModelFamily
from cosmos_framework.posttrain.roles.rollout.serving.identity import tokenizer_files_digest
from cosmos_framework.posttrain.roles.rollout.serving.media import RenderedPrompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import NormalizedRequest
from cosmos_framework.posttrain.roles.rollout.serving.sampling import (
    SESSION_PURPOSES,
    TRAINING_LOGPROBS_MODE,
    SamplingContract,
)
from cosmos_framework.posttrain.roles.rollout.serving.sessions import Session
from cosmos_framework.posttrain.roles.rollout.serving.tito import PreparedPrompt, condition_key

AGENT = "harbor-discrete-policy"
SAMPLING = SamplingContract(temperature=1.0)


def weights_digest(net: torch.nn.Module) -> str:
    """Hash the live state, including persistent buffers, without casting its values."""
    digest = hashlib.sha256()
    for key, value in sorted(net.state_dict().items()):
        digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _versions(net: torch.nn.Module) -> list[tuple]:
    # Detect normal in-place updates and tensor replacement between draws. Rehash
    # the full state once more before the update, not per token of a large model.
    return [(k, id(v), v.data_ptr(), v._version) for k, v in net.state_dict(keep_vars=True).items()]


def _template_digest(template: str) -> str:
    # Use the same serialization as serving.identity.engine_identity.
    return hashlib.sha256(json.dumps(template, sort_keys=True).encode()).hexdigest()


class PolicySnapshot:
    """Bind a single in-process update counter to the actual policy and tokenizer."""

    def __init__(
        self,
        policy: Any,
        *,
        weight_version: int,
        model_id: str,
        action_ids: Sequence[int],
        tokenizer_dir: Path,
        chat_template: str,
    ):
        if type(weight_version) is not int or weight_version < 0:
            raise ValueError("Expected a nonnegative optimizer step")
        if not model_id.strip() or not chat_template.strip() or not (tokenizer_dir / "tokenizer.json").is_file():
            raise ValueError("Expected a named policy, local tokenizer and deployment template")
        self.policy = policy
        self.net = getattr(policy, "net", policy)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        self.tokenizer.chat_template = chat_template
        if (
            len(action_ids) < 2
            or any(type(i) is not int or not 0 <= i < len(self.tokenizer) for i in action_ids)
            or len(set(action_ids)) != len(action_ids)
        ):
            raise ValueError("Expected distinct vocabulary token IDs for the actions")
        self._tokenizer_dir = tokenizer_dir
        self._versions = _versions(self.net)
        self._identity = {
            "model": model_id,
            "weight_version": weight_version,
            "weights_sha256": weights_digest(self.net),
            "tokenizer_sha256": tokenizer_files_digest(str(tokenizer_dir)),
            "chat_template_sha256": _template_digest(chat_template),
            "logprobs_mode": TRAINING_LOGPROBS_MODE,
            "action_ids": list(action_ids),
        }
        self._episodes: set[str] = set()

    @property
    def resource_identity(self) -> dict:
        return copy.deepcopy(self._identity)

    def _check_live(self) -> None:
        if (
            getattr(self.policy, "net", self.policy) is not self.net
            or any(module.training for module in self.net.modules())
            or _versions(self.net) != self._versions
            or _template_digest(self.tokenizer.chat_template) != self._identity["chat_template_sha256"]
        ):
            raise ValueError("Expected the unchanged policy in eval mode and the recorded deployment template")

    def check(self) -> None:
        """Call before training the group, while the behavior policy is still loaded."""
        self._check_live()
        if (
            weights_digest(self.net) != self._identity["weights_sha256"]
            or tokenizer_files_digest(str(self._tokenizer_dir)) != self._identity["tokenizer_sha256"]
        ):
            raise ValueError("Weights or tokenizer files changed during rollout")

    def episode(self, *, episode_id: str, group_id: str, purpose: str = "training") -> EpisodeRecorder:
        self._check_live()
        if not episode_id.strip() or episode_id in self._episodes or not group_id.strip():
            raise ValueError("Expected a unique episode and a nonempty group")
        episode = EpisodeRecorder(self, episode_id, group_id, purpose)
        self._episodes.add(episode_id)
        return episode

    @torch.no_grad()
    def _draw(self, ids: tuple[int, ...], generator: torch.Generator) -> tuple[int, float]:
        self._check_live()
        tokens = torch.tensor([ids], dtype=torch.long)
        batch = {
            "input_ids": tokens,
            "attention_mask": torch.ones_like(tokens),
            "logits_to_keep": torch.tensor([len(ids) - 1]),
        }
        prepared = prepare_policy_capability(self.policy, batch)
        logits = policy_logits(forward_policy(self.policy, self.net, prepared))
        self._check_live()
        if logits.ndim != 3 or logits.shape[:2] != (1, 1):
            raise ValueError("Policy must return one position with original vocabulary indices")
        scores = logits[0, 0].float()
        actions = self._identity["action_ids"]
        if (
            max(actions) >= scores.numel()
            or not torch.isfinite(scores[actions]).all()
            or torch.isneginf(scores).sum() != scores.numel() - len(actions)
        ):
            raise ValueError("Policy logits must be finite exactly on the fixed action space and -inf elsewhere")
        # Match the recorded objective's fp32 log-softmax. No top-k, top-p or
        # other decoding filters. Log the probability at the moment of sampling.
        logp = torch.log_softmax(scores / SAMPLING.temperature, dim=-1)
        sampled = torch.multinomial(logp.exp().to(generator.device), 1, generator=generator).item()
        return sampled, logp[sampled].item()


class EpisodeRecorder:
    """An unbranched sequence of real model decisions and text observations."""

    def __init__(self, snapshot: PolicySnapshot, episode_id: str, group_id: str, purpose: str):
        if purpose not in SESSION_PURPOSES:
            raise ValueError("Expected training or evaluation")
        self._snapshot = snapshot
        identity = snapshot.resource_identity
        self._session = Session(
            {
                "agent": AGENT,
                "purpose": purpose,
                "episode_id": episode_id,
                "group_id": group_id,
                "resource_identity": identity,
                "weight_version": identity["weight_version"],
                "weight_update_mode": "session_drain",
            },
            ModelFamily(snapshot.tokenizer),
            identity["model"],
        )
        self._segment = uuid4().hex
        self._parent: str | None = None
        self._prefix: tuple[int, ...] = ()
        self._history: list[dict] = []
        self._saved = False

    @property
    def session_id(self) -> str:
        return self._session.id

    def sample(self, prompt_ids: Sequence[int], *, messages: list[dict[str, str]], generator: torch.Generator) -> int:
        """Take one action on the full, unpadded input, keeping every prior action verbatim."""
        if self._session.state != "OPEN":
            raise ValueError("Closed episode")
        if not messages or any(
            set(m) != {"role", "content"} or not isinstance(m["content"], str) or not m["content"].strip()
            for m in messages
        ):
            raise ValueError("Expected text messages only")
        if self._history:
            if messages[:-1] != self._history or messages[-1]["role"] != "user":
                raise ValueError("Expected the exact action history followed by one observation")
        elif [m["role"] for m in messages] not in (["user"], ["system", "user"]):
            raise ValueError("Expected an optional system message and the initial instruction")
        tokenizer = self._snapshot.tokenizer
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=False
        )
        ids = tuple(prompt_ids)
        offset = len(self._prefix)
        if (
            len(ids) <= offset
            or ids[:offset] != self._prefix
            or any(type(i) is not int or i < 0 for i in ids)
            or ids != tuple(rendered)
        ):
            raise ValueError("Prompt IDs must match the deployment template and extend the previous action")
        sampling = {**asdict(SAMPLING), "top_k": -1, "max_tokens": 1}
        chat = {"messages": copy.deepcopy(messages), "chat_template_kwargs": {"enable_thinking": False}}
        request = PreparedPrompt(
            request_id=uuid4().hex,
            segment_id=self._segment,
            parent_request_id=self._parent,
            reason="append" if self._parent else "initial",
            token_ids=ids,
            context_delta=ids[offset:],
            features=None,
            rendered=RenderedPrompt(ids, None, sampling, ()),
            chat=chat,
            condition=condition_key(chat),
            continued=self._parent is not None,
        )
        session = self._session
        session.begin(request, chat, NormalizedRequest("chat", chat, False, ()))
        session.requests[request.request_id]["effective_sampling"] = sampling
        token, probability = self._snapshot._draw(ids, generator)
        reply = {
            "role": "assistant",
            "content": tokenizer.decode([token], skip_special_tokens=False, clean_up_tokenization_spaces=False),
        }
        span = {"start": 0, "end": 1, "weight_version": session.metadata["weight_version"]}
        session.chunk(
            request.request_id,
            {
                "request_id": request.request_id,
                "prompt_token_ids": list(ids),
                "choices": [{"token_ids": [token], "logprobs": [probability], "weight_version_spans": [span]}],
            },
        )
        session.finish(request, [token], [probability], reply, uuid4().hex, "stop", weight_version_spans=[span])
        self._parent = request.request_id
        self._prefix = ids + (token,)
        self._history = [*chat["messages"], reply]
        return token

    def seal(self, directory: Path) -> dict:
        """Publish the recorded RL trace once, for both zero and positive outcomes."""
        self._snapshot._check_live()
        if self._saved or not self._session.summary()["complete"]:
            raise ValueError("Expected a complete, unpublished episode")
        files = asyncio.run(self._publish(directory, "rl"))
        self._saved = True
        return files

    def save_sft(self, collection: Path) -> dict:
        """After a successful verdict, retain an independent snapshot from the same sealed session."""
        if not self._saved or self._session.metadata["purpose"] != "training":
            raise ValueError("Only sealed training episodes may be saved for SFT")
        folder = collection / "sft_trajectories" / self.session_id
        files = asyncio.run(self._publish(folder, "sft"))
        trace = json.loads((folder / "trace.json").read_bytes())
        return {
            **{k: trace[k] for k in ("protocol", "session_id", "state", "complete")},
            "status": "saved",
            "parts": ["sft"],
            "attempts": 1,
            "files": files,
            "directory": folder.relative_to(collection).as_posix(),
        }

    async def _publish(self, directory: Path, part: str) -> dict:
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        await self._session.seal()
        stream = io.BytesIO()
        async for block in self._session.trajectory((part,)):
            stream.write(block)
        stream.seek(0)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
            folder = Path(staging) / "trace"
            with tarfile.open(fileobj=stream, mode="r:") as archive:
                archive.extractall(folder, filter="data")
                files = {}
                for name in archive.getnames():
                    data = (folder / name).read_bytes()
                    files[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            if "trace.json" not in files:
                raise ValueError("Incomplete session stream")
            folder.rename(directory)
        return files
