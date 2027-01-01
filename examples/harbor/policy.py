# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local Qwen3 policy for a bounded two-action environment."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from examples.harbor.trajectory import PolicySnapshot, weights_digest

TEMPLATE = Path(__file__).with_name("chat.jinja")
ACTIONS = ("A", "B")


def action_ids(model: Path) -> tuple[int, ...]:
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    ids = [tokenizer.encode(value, add_special_tokens=False) for value in ACTIONS]
    if any(len(tokens) != 1 or tokenizer.decode(tokens) != value for tokens, value in zip(ids, ACTIONS, strict=True)):
        raise ValueError("Actions must be distinct single tokens")
    return tuple(tokens[0] for tokens in ids)


class Policy(torch.nn.Module):
    """The sampler and recorded objective use the same two-action policy.

    The independent supervised objective uses the ordinary full vocabulary,
    including the template's end-of-turn marker.
    """

    def __init__(self, model: Path, device: str):
        super().__init__()
        self.net = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=torch.float32,
            attn_implementation="eager",
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
        ).to(device)
        if self.net.config.model_type != "qwen3" or self.net.config.attention_dropout != 0:
            raise ValueError("Expected a dense Qwen3 model with attention dropout disabled")
        self.net.requires_grad_(False)
        self.net.model.norm.weight.requires_grad_(True)
        self.ids = action_ids(model)
        self.eval()

    def prepare_policy_batch(self, batch: dict) -> dict:
        return {k: v.to(self.net.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    def forward_policy_batch(self, batch: dict):
        if "logits_to_keep" not in batch:
            return self.net(**batch, use_cache=False)
        # Rollout scores one last position on each prompt prefix. Reproduce those
        # shapes in both the admission check and the differentiable GRPO forward.
        # A single full-sequence pass can select different CUDA kernels even with
        # a causal mask. Only this two-decision text example uses the prefix path.
        if set(batch) != {"input_ids", "attention_mask", "logits_to_keep"}:
            raise ValueError("Expected a text-only action batch")
        ids, mask, positions = (batch[k] for k in ("input_ids", "attention_mask", "logits_to_keep"))
        if (
            ids.ndim != 2
            or ids.size(0) != 1
            or mask.shape != ids.shape
            or positions.ndim != 1
            or positions.dtype != torch.long
            or not 1 <= positions.numel() <= 2
        ):
            raise ValueError("Expected one prompt and one or two action positions")
        parts = []
        for pos in positions.tolist():
            if not 0 <= pos < ids.size(1):
                raise ValueError("Action position outside prompt")
            out = self.net(
                input_ids=ids[:, : pos + 1],
                attention_mask=mask[:, : pos + 1],
                logits_to_keep=1,
                use_cache=False,
            )
            parts.append(out.logits)
        logits = torch.cat(parts, dim=1).float()  # [1,K,V]
        masked = torch.full_like(logits, -torch.inf)
        masked[..., list(self.ids)] = logits[..., list(self.ids)]
        return SimpleNamespace(logits=masked)

    def replica(self) -> Policy:
        other = copy.deepcopy(self).requires_grad_(False).eval()
        if other.net.model.norm.weight.data_ptr() == self.net.model.norm.weight.data_ptr():
            raise RuntimeError("Rollout must use an independent copy")
        return other

    def publish(self, replica: Policy, version: int, model: Path) -> PolicySnapshot:
        if replica is self or replica.ids != self.ids:
            raise ValueError("Invalid serving replica")
        replica.load_state_dict(self.state_dict(), strict=True)
        snapshot = PolicySnapshot(
            replica.eval(),
            weight_version=version,
            model_id="qwen3-local",
            action_ids=self.ids,
            tokenizer_dir=model,
            chat_template=TEMPLATE.read_text(),
        )
        if snapshot.resource_identity["weights_sha256"] != weights_digest(self.net):
            raise RuntimeError("Replica failed parameter verification")
        return snapshot


def optimizer(policy: Policy):
    return torch.optim.AdamW([policy.net.model.norm.weight], lr=1.0e-3, weight_decay=0.0)


def save_step(policy: Policy, opt: torch.optim.Optimizer, initial: torch.Tensor, path: Path) -> dict:
    weight = policy.net.model.norm.weight
    state = opt.state[weight]
    if int(state["step"]) != 1 or torch.equal(weight, initial) or not torch.isfinite(weight).all():
        raise RuntimeError("Expected exactly one finite update")
    norm = float(torch.linalg.vector_norm(state["exp_avg"]) / (1 - opt.param_groups[0]["betas"][0]))
    if not 0 < norm < float("inf"):
        raise RuntimeError("Invalid first-step gradient")
    # Store the only trainable tensor and AdamW state. Reload against the same frozen base.
    torch.save({"model.norm.weight": weight.detach().cpu(), "optimizer": opt.state_dict()}, path)
    restored = torch.load(path, weights_only=True, map_location="cpu")
    if not torch.equal(restored["model.norm.weight"], weight.detach().cpu()):
        raise RuntimeError("Checkpoint readback mismatch")
    return dict(
        gradient_norm=norm,
        step=1,
        delta_norm=float(torch.linalg.vector_norm(weight.detach() - initial)),
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
