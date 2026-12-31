# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Custom in-place LoRA injection for MoT-style models.

The key design choice is to subclass ``nn.Linear`` (``LoraInjectedLinear``)
rather than wrap it (as PEFT's ``LoraLayer`` does). The wrapped weight stays
at ``<path>.weight`` so checkpoints saved from a LoRA-trained model load
cleanly into either a LoRA or non-LoRA model — no key rename and no loader
alias needed. ``lora_A`` and ``lora_B`` are sibling submodules, producing
the state-dict keys ``<path>.lora_A.weight`` and ``<path>.lora_B.weight``.

Routed MoE experts are stacked parameters rather than ``nn.Linear`` modules. A
path-qualified target that names an experts module (e.g. ``mlp_moe_gen.experts``)
attaches per-expert adapters through the module's own ``add_expert_lora``,
producing the keys ``<path>.lora_{A,B}_gate_up`` and ``<path>.lora_{A,B}_down``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cosmos_framework.model.mot.complementary_kv import ComplementaryKVLinear
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.runtime.logging import log


class LoraInjectedLinear(nn.Linear):
    """nn.Linear with sibling lora_A and lora_B that preserves the original ``.weight`` key.

    State-dict keys for a module at ``<path>``:
      ``<path>.weight``        — original Linear weight (unchanged key)
      ``<path>.bias``          — original Linear bias (if present)
      ``<path>.lora_A.weight`` — low-rank down-projection
      ``<path>.lora_B.weight`` — low-rank up-projection

    Forward computes ``y = base(x) + (alpha / r) * lora_B(lora_A(x))``.
    """

    allow_inplace_merge: bool = True

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        *,
        dropout: float = 0.0,
        use_rslora: bool = False,
        adapter_dtype: torch.dtype | None = None,
    ) -> None:
        # Reuse base's geometry. Inherit nn.Linear so ``super().forward(x)``
        # dispatches to the standard F.linear path.
        super().__init__(
            base.in_features,
            base.out_features,
            bias=base.bias is not None,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        # Replace nn.Linear's freshly-allocated parameters with the base's
        # existing ones. On meta device this is a no-op for memory; on a
        # real device this preserves the pretrained weight identity.
        self.weight = base.weight
        if base.bias is not None:
            self.bias = base.bias
        # Sibling submodules. Using bias=False nn.Linear gives us a single
        # ``weight`` parameter and a clean ``.lora_A.weight`` state-dict key.
        adapter_dtype = adapter_dtype or base.weight.dtype
        self.lora_A = nn.Linear(
            base.in_features,
            rank,
            bias=False,
            device=base.weight.device,
            dtype=adapter_dtype,
        )
        self.lora_B = nn.Linear(
            rank,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=adapter_dtype,
        )
        self.lora_dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self._lora_rank = int(rank)
        self._lora_alpha = float(alpha)
        self._lora_use_rslora = bool(use_rslora)

    @property
    def _lora_scale(self) -> float:
        denominator = math.sqrt(self._lora_rank) if self._lora_use_rslora else self._lora_rank
        return self._lora_alpha / denominator

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self._base_forward(x)  # [..., out_features]
        adapter_input = self.lora_dropout(x).to(dtype=self.lora_A.weight.dtype)  # [..., in_features]
        lora_out = self.lora_B(self.lora_A(adapter_input)).to(dtype=base_out.dtype)  # [..., out_features]
        return base_out + self._lora_scale * lora_out  # [..., out_features]

    def _base_forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)  # [..., out_features]

    @torch.no_grad()
    def merged_weight(
        self,
        base: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return a dense weight without changing the base or adapter parameters.

        Callers exporting sharded models must gather all three tensors first.
        Accumulate in at least FP32 and cast only the completed merge, including
        when FP32 adapters are trained alongside a BF16 base. Disable TF32 as
        well as autocast so CUDA matmuls preserve FP32 input precision. This is the
        automatic-export policy; the existing in-place/offline merge retains
        its delta rounding and ambient autocast behavior in ``merge_adapter_``.
        """
        accumulation_dtype = torch.float64 if base.dtype == torch.float64 else torch.float32
        previous_precision = torch.get_float32_matmul_precision() if base.is_cuda else None
        try:
            if previous_precision is not None:
                torch.set_float32_matmul_precision("highest")
            with torch.autocast(device_type=base.device.type, enabled=False):
                delta = lora_b.to(accumulation_dtype) @ lora_a.to(accumulation_dtype)
                return (base.to(accumulation_dtype) + self._lora_scale * delta).to(dtype=dtype or base.dtype)
        finally:
            if previous_precision is not None:
                torch.set_float32_matmul_precision(previous_precision)

    @torch.no_grad()
    def merge_adapter_(self) -> None:
        """Merge the adapter update into the base weight in place."""
        if not self.allow_inplace_merge:
            raise ValueError("Cannot merge into a frozen BF16 base in place; use merged_weight for dense export")
        delta = self.lora_B.weight.float() @ self.lora_A.weight.float()
        self.weight.add_(delta.to(dtype=self.weight.dtype), alpha=self._lora_scale)


class LoraInjectedComplementaryKVLinear(LoraInjectedLinear):
    """Keep a pretrained complementary K/V projection and its state keys while adding LoRA."""

    delta_a: nn.Linear
    delta_b: nn.Linear
    delta_lambda: float
    delta_rank: int
    head_dim: int

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        *,
        dropout: float = 0.0,
        use_rslora: bool = False,
        adapter_dtype: torch.dtype | None = None,
    ) -> None:
        if not isinstance(base, ComplementaryKVLinear):
            raise TypeError("Complementary K/V LoRA requires a ComplementaryKVLinear base")
        super().__init__(base, rank, alpha, dropout=dropout, use_rslora=use_rslora, adapter_dtype=adapter_dtype)
        self.delta_a = base.delta_a
        self.delta_b = base.delta_b
        self.delta_lambda = base.delta_lambda
        self.delta_rank = base.delta_rank
        self.head_dim = base.head_dim

    def _base_forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.delta_a.weight @ self.delta_b.weight  # [out_features, in_features]
        effective_weight = self.weight + self.delta_lambda * delta  # [out_features, in_features]
        return F.linear(x, effective_weight, self.bias)  # [..., out_features]


def _target_matches(full_child_path: str, child_name: str, target: str) -> bool:
    """Return True if ``target`` selects the child at ``full_child_path``.

    Two matching modes, chosen by whether ``target`` contains a ``.``:

    * Plain leaf name (e.g. ``q_proj_moe_gen``): matches when the child's own
      name equals ``target``. Leaf names like ``*_moe_gen`` are unique to the
      generation tower, so this cleanly selects gen-only modules.
    * Path-qualified suffix (e.g. ``mlp_moe_gen.up_proj``): matches when the
      child's full dotted path equals ``target`` or ends with ``.`` + ``target``.
      This disambiguates leaf names that are shared across towers — e.g. the
      dense-FFN ``up_proj`` / ``down_proj`` exist under BOTH the understanding
      ``mlp`` and the generation ``mlp_moe_gen``; ``mlp_moe_gen.up_proj``
      targets only the generation-tower copy.
    """
    if "." in target:
        return full_child_path == target or full_child_path.endswith("." + target)
    return child_name == target


def _inject_lora_inplace(
    network: nn.Module,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float = 0.0,
    use_rslora: bool = False,
    adapter_dtype: torch.dtype | None = None,
    expert_rank: int = 0,
    expert_alpha: float = 0.0,
) -> int:
    """Replace each targeted ``nn.Linear`` child in-place with ``LoraInjectedLinear``.

    Targets are matched by :func:`_target_matches`: plain leaf names match by
    exact child name; names containing a ``.`` match by full-path suffix so
    tower-shared leaf names (e.g. ``mlp_moe_gen.up_proj``) can be selected
    without also wrapping the understanding tower's ``mlp.up_proj``.

    A routed-experts child (``native.NativeMoEExperts``) is adapted only by a
    path-qualified target, because both towers name theirs ``experts``. It
    keeps its module and gets per-expert adapters of ``expert_rank`` and
    ``expert_alpha``, which are separate from the Linear rank and alpha.

    Snapshots ``named_modules()`` before mutating the tree so newly-inserted
    LoRA submodules are not re-visited.
    """
    replaced = 0
    for parent_name, parent in list(network.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_child_path = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, native.NativeMoEExperts):
                if any("." in t and _target_matches(full_child_path, child_name, t) for t in target_modules):
                    if expert_rank <= 0 or expert_alpha <= 0:
                        raise ValueError(
                            f"LoRA target {full_child_path!r} is a routed-experts module: "
                            "set lora_expert_rank and lora_expert_alpha"
                        )
                    child.add_expert_lora(expert_rank, expert_alpha)
                    replaced += 1
                continue
            if not isinstance(child, nn.Linear):
                continue
            if any(_target_matches(full_child_path, child_name, t) for t in target_modules):
                linear_type = (
                    LoraInjectedComplementaryKVLinear
                    if isinstance(child, ComplementaryKVLinear)
                    else LoraInjectedLinear
                )
                setattr(
                    parent,
                    child_name,
                    linear_type(
                        child,
                        rank,
                        alpha,
                        dropout=dropout,
                        use_rslora=use_rslora,
                        adapter_dtype=adapter_dtype,
                    ),
                )
                replaced += 1
    return replaced


def _has_expert_lora(module: nn.Module) -> bool:
    """Whether ``module`` is a routed-experts module with per-expert LoRA adapters attached."""
    return isinstance(module, native.NativeMoEExperts) and module.lora_rank > 0


def apply_lora_trainable_scope(
    network: torch.nn.Module,
    *,
    lora_target_modules: str,
    lora_bias: str = "none",
    lora_modules_to_save: str = "",
) -> dict[str, object]:
    """Reapply and report the logical LoRA trainable scope.

    The scope must be restored after model materialization/FSDP transforms,
    which may recreate parameters with ``requires_grad=True``.
    """
    target_modules = [item.strip() for item in lora_target_modules.split(",") if item.strip()]
    modules_to_save = {item.strip() for item in lora_modules_to_save.split(",") if item.strip()}
    trainable_parameters = 0
    frozen_parameters = 0
    trainable_parameter_tensors = 0
    for name, parameter in network.named_parameters():
        module_name = name.rsplit(".", 1)[0]
        parent_name = module_name.rsplit(".", 1)[0]
        is_module_to_save = any(
            module_name == suffix
            or module_name.endswith(f".{suffix}")
            or parent_name == suffix
            or parent_name.endswith(f".{suffix}")
            for suffix in modules_to_save
        )
        is_target_bias = name.endswith(".bias") and any(f".{target}." in f".{name}" for target in target_modules)
        is_trainable_bias = lora_bias == "all" and name.endswith(".bias")
        trainable = (
            "lora_" in name or is_module_to_save or is_trainable_bias or (lora_bias == "lora_only" and is_target_bias)
        )
        parameter.requires_grad_(trainable)
        if trainable:
            trainable_parameters += parameter.numel()
            trainable_parameter_tensors += 1
        else:
            frozen_parameters += parameter.numel()

    adapter_modules = sorted(
        name
        for name, module in network.named_modules()
        if isinstance(module, LoraInjectedLinear) or _has_expert_lora(module)
    )
    summary: dict[str, object] = {
        "training_mode": "peft",
        "trainable_parameters": trainable_parameters,
        "total_parameters": trainable_parameters + frozen_parameters,
        "frozen_parameters": frozen_parameters,
        "trainable_parameter_tensors": trainable_parameter_tensors,
        "adapter_module_count": len(adapter_modules),
        "adapter_modules": adapter_modules,
    }
    network._cosmos_peft_parameter_summary = summary
    return summary


def inject_lora_pre_fsdp(
    network: torch.nn.Module,
    *,
    lora_rank: int,
    lora_alpha: float,
    lora_target_modules: str,
    lora_dropout: float = 0.0,
    lora_bias: str = "none",
    lora_use_rslora: bool = False,
    lora_modules_to_save: str = "",
    lora_precision: str | None = None,
    lora_expert_rank: int = 0,
    lora_expert_alpha: float = 0.0,
) -> torch.nn.Module:
    """Inject LoRA adapters into ``network`` BEFORE FSDP wrap on meta device.

    Must be called on the meta-device network (pre-FSDP) so the injector sees
    unsharded weight shapes; injecting after FSDP causes ``lora_B`` to be
    constructed with the per-rank shard size (e.g., 8192/8=1024) and triggers
    a shape mismatch at forward time.

    ``lora_A`` and ``lora_B`` parameters are left uninitialized on meta;
    the caller must initialize them AFTER
    ``to_empty(device="cuda") + init_weights(buffer_device="cuda")``
    via ``init_lora_weights_post_materialization``.

    Also freezes every non-LoRA parameter so the optimizer's
    ``keys_to_select=["lora_"]`` filter trains adapters only.

    ``lora_expert_rank`` and ``lora_expert_alpha`` apply to routed-experts
    modules named by a path-qualified target (e.g. ``mlp_moe_gen.experts``);
    their adapters keep the experts' own dtype, whatever ``lora_precision`` is.
    """
    assert network is not None, "Network is not initialized"

    if lora_rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {lora_rank}")
    if lora_alpha <= 0:
        raise ValueError(f"LoRA alpha must be positive, got {lora_alpha}")
    if not 0.0 <= lora_dropout < 1.0:
        raise ValueError(f"LoRA dropout must be in [0, 1), got {lora_dropout}")
    if lora_bias not in {"none", "all", "lora_only"}:
        raise ValueError(f"Unsupported LoRA bias mode: {lora_bias!r}")
    if lora_precision not in {None, "float32", "float16", "bfloat16"}:
        raise ValueError(f"Unsupported LoRA precision: {lora_precision!r}")

    target_modules_list = [m.strip() for m in lora_target_modules.split(",") if m.strip()]
    if not target_modules_list:
        raise ValueError("LoRA target_modules cannot be empty")

    all_module_paths = [name for name, _ in network.named_modules()]
    leaf_names = {p.split(".")[-1] for p in all_module_paths}

    def _target_exists(t: str) -> bool:
        # Path-qualified targets (e.g. "mlp_moe_gen.up_proj") match by full-path
        # suffix; plain leaf targets match against the set of leaf names.
        if "." in t:
            return any(p == t or p.endswith("." + t) for p in all_module_paths)
        return t in leaf_names

    invalid_modules = [t for t in target_modules_list if not _target_exists(t)]
    if invalid_modules:
        log.warning(f"LoRA target modules not found in model: {invalid_modules}")

    modules_to_save = {m.strip() for m in lora_modules_to_save.split(",") if m.strip()}
    adapter_dtype = getattr(torch, lora_precision) if lora_precision else None
    log.info(
        "Injecting LoRA before FSDP: "
        f"rank={lora_rank}, alpha={lora_alpha}, dropout={lora_dropout}, "
        f"rslora={lora_use_rslora}, bias={lora_bias}, targets={target_modules_list}, "
        f"modules_to_save={sorted(modules_to_save)}, "
        f"expert_rank={lora_expert_rank}, expert_alpha={lora_expert_alpha}"
    )

    try:
        replaced = _inject_lora_inplace(
            network,
            target_modules_list,
            lora_rank,
            lora_alpha,
            dropout=lora_dropout,
            use_rslora=lora_use_rslora,
            adapter_dtype=adapter_dtype,
            expert_rank=lora_expert_rank,
            expert_alpha=lora_expert_alpha,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to inject LoRA adapters into model: {e}") from e

    if replaced == 0:
        raise ValueError(f"LoRA injection replaced 0 modules; check lora_target_modules={lora_target_modules!r}")
    if not any(isinstance(module, LoraInjectedLinear) for module in network.modules()):
        # extract_lora_metadata describes a network by its Linear adapters and records the per-expert ones beside
        # them: a save of per-expert adapters alone would carry no rank or alpha to check a later load against.
        raise ValueError(
            "LoRA targets select routed-experts modules only; per-expert adapters need at least one Linear "
            f"target beside them, got lora_target_modules={lora_target_modules!r}"
        )

    summary = apply_lora_trainable_scope(
        network,
        lora_target_modules=lora_target_modules,
        lora_bias=lora_bias,
        lora_modules_to_save=lora_modules_to_save,
    )
    trainable_parameters = int(summary["trainable_parameters"])
    frozen_parameters = int(summary["frozen_parameters"])
    total_parameters = int(summary["total_parameters"])

    log.info(
        f"LoRA injection successful: {replaced} modules wrapped, "
        f"{trainable_parameters:,} trainable LoRA params, "
        f"{frozen_parameters:,} frozen base params "
        f"({100 * trainable_parameters / max(1, total_parameters):.3f}% trainable)"
    )
    return network


def init_lora_weights_post_materialization(network: torch.nn.Module) -> None:
    """Initialize LoRA params after ``to_empty + init_weights`` materializes them.

    The custom injector leaves lora_A/lora_B as uninitialized meta-device
    parameters. After ``to_empty(device=DEVICE)``, they have allocated but
    uninitialized memory. Init in-place (``lora_A ~ kaiming_uniform_(a=sqrt(5))``,
    ``lora_B = zeros``) and cast each pair to its wrapped base weight's dtype
    so ``F.linear(x, lora_A.weight)`` sees matching dtypes whether the base
    runs in fp32, bf16, or fp16.

    Per-expert adapters of routed experts initialize themselves the same way
    (``lora_A_*`` as ``nn.Linear`` does, ``lora_B_*`` zero).
    """
    for module in network.modules():
        if _has_expert_lora(module):
            module.init_expert_lora_weights()
            continue
        if not isinstance(module, LoraInjectedLinear):
            continue
        adapter_dtype = module.lora_A.weight.dtype
        torch.nn.init.kaiming_uniform_(module.lora_A.weight, a=math.sqrt(5))
        module.lora_A.weight.data = module.lora_A.weight.data.to(adapter_dtype)
        torch.nn.init.zeros_(module.lora_B.weight)
        module.lora_B.weight.data = module.lora_B.weight.data.to(adapter_dtype)


@torch.no_grad()
def merge_lora_adapters_(network: torch.nn.Module) -> int:
    """Merge every injected adapter and return the number merged.

    The modules remain present so a DCP state dict keeps the same exact keys;
    callers exporting to a dense Hugging Face model should copy only base
    parameters after this operation.
    """
    merged = 0
    for module in network.modules():
        if isinstance(module, LoraInjectedLinear):
            module.merge_adapter_()
            merged += 1
        elif _has_expert_lora(module):
            module.merge_expert_lora_()
            merged += 1
    return merged


@torch.no_grad()
def merge_and_strip_lora_adapters_(network: torch.nn.Module) -> int:
    """Merge adapters and restore plain ``nn.Linear`` modules for HF export.

    Routed experts keep their module and lose their per-expert adapters.
    """
    merged = 0
    for parent in list(network.modules()):
        for child_name, child in list(parent.named_children()):
            if _has_expert_lora(child):
                child.merge_expert_lora_(strip=True)
                merged += 1
                continue
            if not isinstance(child, LoraInjectedLinear):
                continue
            child.merge_adapter_()
            if isinstance(child, LoraInjectedComplementaryKVLinear):
                with torch.device("meta"):
                    dense: nn.Linear = ComplementaryKVLinear(
                        child.in_features,
                        child.out_features,
                        head_dim=child.head_dim,
                        rank=child.delta_rank,
                        delta_lambda=child.delta_lambda,
                        bias=child.bias is not None,
                    )
                dense.delta_a = child.delta_a
                dense.delta_b = child.delta_b
            else:
                dense = nn.Linear(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
            dense.weight = child.weight
            if child.bias is not None:
                dense.bias = child.bias
            setattr(parent, child_name, dense)
            merged += 1
    return merged


def extract_lora_metadata(network: torch.nn.Module) -> dict[str, Any] | None:
    """Summarize injected ``LoraInjectedLinear`` adapter configuration for checkpoint metadata.

    Returns ``None`` when ``network`` contains no ``LoraInjectedLinear`` modules. Raises
    ``ValueError`` if injected modules disagree on ``rank``, ``alpha``, or ``use_rslora`` so
    heterogeneous adapter geometry cannot be misrepresented by one scalar summary.

    Per-expert adapters of routed experts have their own rank and alpha. They are recorded
    beside the Linear adapters under ``expert_rank``, ``expert_alpha`` and
    ``expert_adapter_modules`` (absent when the network has none), with the same uniformity rule.
    """
    adapter_modules: list[str] = []
    leaf_names: set[str] = set()
    configs: set[tuple[int, float, bool]] = set()
    expert_modules: list[str] = []
    expert_configs: set[tuple[int, float]] = set()
    for name, module in network.named_modules():
        if _has_expert_lora(module):
            expert_modules.append(name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", ""))
            expert_configs.add((int(module.lora_rank), float(module.lora_alpha)))
            continue
        if not isinstance(module, LoraInjectedLinear):
            continue
        clean_name = name.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
        adapter_modules.append(clean_name)
        leaf_names.add(clean_name.rsplit(".", 1)[-1])
        configs.add((int(module._lora_rank), float(module._lora_alpha), bool(module._lora_use_rslora)))

    if not adapter_modules:
        return None
    if len(configs) != 1:
        raise ValueError(
            f"Heterogeneous LoRA adapter configs in network cannot be summarized uniformly: {sorted(configs)}"
        )
    rank, alpha, use_rslora = next(iter(configs))
    adapter_modules.sort()
    metadata: dict[str, Any] = {
        "rank": rank,
        "alpha": alpha,
        "use_rslora": use_rslora,
        "target_leaf_modules": sorted(leaf_names),
        "adapter_modules": adapter_modules,
        "adapter_module_count": len(adapter_modules),
    }
    if expert_modules:
        if len(expert_configs) != 1:
            raise ValueError(
                f"Heterogeneous per-expert LoRA configs in network cannot be summarized uniformly: {sorted(expert_configs)}"
            )
        expert_rank, expert_alpha = next(iter(expert_configs))
        expert_modules.sort()
        metadata.update(
            expert_rank=expert_rank,
            expert_alpha=expert_alpha,
            expert_adapter_modules=expert_modules,
            expert_adapter_module_count=len(expert_modules),
        )
    return metadata


def count_lora_modules(network: torch.nn.Module) -> int:
    """Return the number of adapted modules in ``network``: ``LoraInjectedLinear`` and routed experts with adapters."""
    return sum(1 for module in network.modules() if isinstance(module, LoraInjectedLinear) or _has_expert_lora(module))


@torch.no_grad()
def lora_b_l2_norm(network: torch.nn.Module) -> float:
    """Compute the topology-independent global L2 norm of all ``lora_B`` parameters.

    For sharded ``DTensor`` parameters, gathers each small adapter tensor with ``full_tensor()`` so
    the returned norm does not depend on ``dp_replicate`` or ``dp_shard`` degrees. The per-expert
    factors of routed experts (``lora_B_gate_up``, ``lora_B_down``) are included.
    """
    total_sq = 0.0
    for name, parameter in network.named_parameters():
        if ".lora_B." not in f".{name}." and ".lora_B_" not in f".{name}":
            continue
        tensor: Any = parameter.detach()
        full_tensor = getattr(tensor, "full_tensor", None)
        if callable(full_tensor):
            tensor = full_tensor()
        total_sq += float(tensor.to(dtype=torch.float64).pow(2).sum().item())
    return math.sqrt(max(total_sq, 0.0))
