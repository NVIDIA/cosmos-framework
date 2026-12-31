# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Routed experts with canonical parameters and optional inference kernels.

Native PyTorch remains the training and unavailable-backend fallback. Accelerated backends
operate on local, materialized BF16 experts. Call ``prepare_moe`` after loading
weights and before torch.compile / CUDA graph capture. Workspaces are specific
to the token count; packed weights are reused across eager shape changes. Compiled
inference treats weights as immutable: after direct in-place weight edits, prepare again and recapture any CUDA graphs. Scratch is
owned by each prepared layer and must not be shared by concurrent executions.
Hopper MegaMoE is only an explicit inference-loader choice, never ``auto``: after
loading canonical weights, the loaders call ``MoEExperts.reconfigure_moe_backend``,
which for Hopper reorders the expert's ``gate_up_proj`` in place into the kernel's row
order, so FSDP gathers kernel-ordered rows and forward never repacks. Such experts are
inference-only: they are never trained, saved or reloaded.
"""

import dataclasses
import importlib.util
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts import native
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.backends import (
    backend_candidates,
    pack_weights,
    validate_accelerated_weights,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.contracts import (
    BackendUnavailable,
    MoEBackendConfig,
    PackedMoE,
    PreparedMoE,
)
from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.quack_grouped_mm import require_sm100
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.transforms.applied_quantization import mark_applied_quantization

if TYPE_CHECKING:
    from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer_hopper import (
        HopperRuntime,
    )

_HOPPER_ROWS_INFERENCE_ONLY = "Experts holding the Hopper MegaMoE row order are inference-only"


class MoEExperts(native.NativeMoEExperts):
    """Parameter-compatible replacement for the Qwen grouped-MM experts.

    The backend consumes already-selected routes without normalization. Padding is
    inert even when its input contains NaNs. Real tokens must have distinct top-k
    IDs. Native grouped MM additionally skips padding compute. Counts describe
    real assignments only, excluding masked rows.
    """

    backend_config: MoEBackendConfig
    selected_backend: str
    fallback_reason: str | None
    _prepared: PreparedMoE | None
    _prepared_tokens: int | None
    _packed: PackedMoE | None
    _packed_config: MoEBackendConfig | None
    _weight_state: tuple[tuple[int, int, torch.device, torch.dtype], ...] | None
    _requires_native: bool
    _hopper: "HopperRuntime | None"  # set while gate_up_proj holds the Hopper row order

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        activation: str = "silu",
        backend_config: MoEBackendConfig | None = None,
    ) -> None:
        super().__init__(hidden_size, intermediate_size, num_experts, top_k, activation)
        self.backend_config = backend_config or MoEBackendConfig()
        if self.backend_config.precision == "nvfp4":
            # Construction validates that NVFP4 needs the explicit flash_infer_cutlass backend, which raises instead of
            # falling back, so an NVFP4 expert layer always computes in NVFP4.
            mark_applied_quantization(self, "nvfp4_moe")
        self.selected_backend = "native"
        self.fallback_reason = None
        self._prepared = None
        self._prepared_tokens = None
        self._packed = None
        self._packed_config = None
        self._weight_state = None
        self._requires_native = False
        self._hopper = None
        self.register_load_state_dict_post_hook(_invalidate_loaded_weights)

    def init_weights(self, buffer_device: torch.device) -> None:
        self.close()
        self._hopper = None  # fresh canonical values replace any Hopper row order
        super().init_weights(buffer_device)

    def _close_workspace(self) -> None:
        if self._prepared is not None:
            self._prepared.close()
        self._prepared = None
        self._prepared_tokens = None
        self.selected_backend = "native"

    def close(self) -> None:
        """Release weights and scratch after all uses, including captured graph replays, finish."""
        if self._hopper is not None:
            self._hopper.close()  # shared workspaces only; the loaded row order stays
        self._close_workspace()
        self._packed = None
        self._packed_config = None
        self._weight_state = None
        self._requires_native = False

    def reconfigure_moe_backend(self, config: MoEBackendConfig, *, use_cuda_graphs: bool = False) -> bool:
        """Apply an inference backend once canonical weights are loaded; return whether ``gate_up_proj`` was reordered.

        Every backend but Hopper MegaMoE only records the choice and prepares lazily on the first forward. Hopper
        MegaMoE hands the loaded weights to ``flash_infer_hopper.reorder_loaded_experts``, which owns its checks and row
        order. Training-mode experts keep canonical rows, and so do experts with attached LoRA adapters: those run
        on the native path, which reads canonical rows (merged and stripped adapters are reordered like any expert).
        A reordered expert is inference-only: there is no inverse permutation for saving or training.
        """
        if self._hopper is not None:
            raise RuntimeError("gate_up_proj already holds Hopper rows; a second permutation would scramble them")
        self.close()
        self.backend_config = config
        if config.backend != "flash_infer_hopper_mega_moe" or self.training or self.lora_rank > 0:
            return False
        from cosmos_framework.model.reasoner.qwen3_vl_moe.routed_experts.flash_infer_hopper import (
            reorder_loaded_experts,
        )

        self._hopper = reorder_loaded_experts(
            self.gate_up_proj,
            self.down_proj,
            activation=self.activation,
            top_k=self.top_k,
            expert_parallel=self.is_expert_parallel,
            use_cuda_graphs=use_cuda_graphs,
        )
        return True

    def train(self, mode: bool = True) -> "MoEExperts":
        if mode != self.training:
            self.close()
        super().train(mode)
        return self

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "MoEExperts":
        self.close()
        super()._apply(fn, recurse=recurse)
        return self

    def _current_weight_state(self) -> tuple[tuple[int, int, torch.device, torch.dtype], ...]:
        # Inference tensors do not track versions; explicit preparation is required
        # after their mutation, just as for parameters in a captured CUDA graph.
        return tuple(
            (
                id(parameter),
                -1 if torch.is_inference(parameter) else parameter._version,
                parameter.device,
                parameter.dtype,
            )
            for parameter in (self.gate_up_proj, self.down_proj)
        )

    def prepare(self, num_tokens: int) -> str:
        """Prepare an exact shape, reusing unchanged packed weights.

        Explicit preparation repacks inference tensors because their mutations
        cannot be detected. Eager shape changes reuse even those packed weights;
        callers must still prepare explicitly after editing inference tensors.
        """
        if self._hopper is not None:
            raise ValueError("Hopper-ordered experts prepare their workspace lazily inside each materialized forward")
        return self._prepare(
            num_tokens, force_repack=torch.is_inference(self.gate_up_proj) or torch.is_inference(self.down_proj)
        )

    @torch.no_grad()
    def _prepare(self, num_tokens: int, force_repack: bool = False) -> str:
        if num_tokens < 0:
            raise ValueError("num_tokens must be nonnegative")
        self.fallback_reason = None
        config = self.backend_config
        if self.is_expert_parallel:
            self.close()
            if config.backend not in {"native", "auto"}:
                raise BackendUnavailable("Expert parallelism requires the native MoE backend")
            return self.selected_backend
        state = self._current_weight_state()
        if force_repack or self._packed_config != config or self._weight_state != state:
            self.close()
        else:
            self._close_workspace()
        if self.training or config.backend == "native" or num_tokens == 0:
            self.close()
            return self.selected_backend
        if config.backend == "flash_infer_hopper_mega_moe":
            # Hopper MegaMoE has no packed copy: it runs only on rows reconfigure_moe_backend reordered in place.
            self.close()
            raise BackendUnavailable("Hopper MegaMoE runs only on experts the inference loader reordered")
        if hasattr(self.gate_up_proj, "placements"):
            self.close()
            self._requires_native = True
            self.fallback_reason = "Accelerated experts require local materialized weights, not DTensors"
            if config.backend != "auto":
                raise BackendUnavailable(self.fallback_reason)
            return self.selected_backend
        candidates = backend_candidates(config)
        reasons: list[str] = []
        for backend in candidates:
            try:
                validate_accelerated_weights(self.gate_up_proj, self.activation)
                with torch.cuda.device(self.gate_up_proj.device):
                    if self._packed is None or self._packed.name != backend:
                        # Output-first storage: gate_up_proj [E,2I,D], down_proj [E,D,I].
                        self._packed = pack_weights(
                            backend, self.gate_up_proj, self.down_proj, self.top_k, config.precision
                        )
                    self._prepared = self._packed.prepare(num_tokens)
            except (ImportError, BackendUnavailable) as error:
                if self._packed is not None and self._packed.name == backend:
                    self._packed = None
                reasons.append(f"{backend}: {error}")
                continue
            self._prepared_tokens = num_tokens
            self._packed_config = config
            self._weight_state = state
            self.selected_backend = self._prepared.name
            return self.selected_backend
        self.fallback_reason = "; ".join(reasons)
        if config.backend != "auto":
            raise BackendUnavailable(self.fallback_reason)
        self._prepared_tokens = num_tokens
        self._packed_config = config
        self._weight_state = state
        return self.selected_backend

    def forward(
        self,
        hidden_states: torch.Tensor,  # [T,D]
        topk_scores: torch.Tensor,  # [T,K]
        expert_indices: torch.Tensor,  # [T,K]
        num_tokens_per_expert: torch.Tensor,  # [E]
        token_mask: torch.Tensor | None = None,  # [T]
    ) -> torch.Tensor:  # [T,D]
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden_size:
            raise ValueError("hidden_states must have shape [tokens, hidden_size]")
        if topk_scores.shape != expert_indices.shape or expert_indices.shape != (hidden_states.shape[0], self.top_k):
            raise ValueError("Routing IDs and scores must both have shape [tokens, top_k]")
        if num_tokens_per_expert.shape != (self.num_experts,):
            raise ValueError("num_tokens_per_expert must have shape [num_experts]")
        if expert_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expert IDs must be int32 or int64")
        if topk_scores.dtype != torch.float32:
            # The routers produce fp32 scores and every backend weights with them unrounded.
            raise ValueError(f"Routing scores must be fp32, as the routers produce them, got {topk_scores.dtype}")
        if token_mask is not None:
            if token_mask.shape != (hidden_states.shape[0],) or token_mask.dtype != torch.bool:
                raise ValueError("token_mask must be boolean with shape [tokens]")
        # Every EP rank must enter dispatch/combine, including empty inputs.
        # Select this path before local fallbacks or accelerated preparation.
        if self.is_expert_parallel:
            if self.backend_config.backend not in {"native", "auto"}:
                raise BackendUnavailable("Expert parallelism requires the native MoE backend")
            # The router's fp32 scores reach the EP transport unrounded, as they reach the local experts.
            return super().forward(
                hidden_states, topk_scores, expert_indices, num_tokens_per_expert, token_mask
            )  # [T,D]
        needs_backward = torch.is_grad_enabled() and (
            hidden_states.requires_grad
            or topk_scores.requires_grad
            or self.gate_up_proj.requires_grad
            or self.down_proj.requires_grad
        )
        hopper = self._hopper
        if hopper is not None:
            if self.training or needs_backward:
                raise RuntimeError(_HOPPER_ROWS_INFERENCE_ONLY)
            if self.lora_rank > 0:
                # Adapters attached after the reordering: the native path they need would read kernel-ordered rows.
                raise RuntimeError("Hopper-ordered experts cannot run LoRA adapters; attach them before the reordering")
            if self.backend_config.backend != hopper.name or self.backend_config.precision != "bf16":
                raise RuntimeError("Hopper-ordered experts cannot change their backend or precision")
            if hidden_states.shape[0] == 0:
                return torch.empty_like(hidden_states)  # [0,D]; kernel-ordered rows must never reach native
        use_native = (
            self.training
            or needs_backward
            or self._requires_native
            or self.backend_config.backend == "native"
            or hidden_states.shape[0] == 0
            # The accelerated backends pack the expert weights alone; attached LoRA adapters need native.
            or self.lora_rank > 0
        )
        backend = None if use_native else hopper
        if not use_native and backend is None:
            if not torch.compiler.is_compiling():
                if (
                    self._prepared_tokens != hidden_states.shape[0]
                    or self._weight_state != self._current_weight_state()
                    or self._packed_config != self.backend_config
                ):
                    self._prepare(hidden_states.shape[0])
            if self._prepared is not None:
                if hidden_states.shape[0] != self._prepared_tokens:
                    raise ValueError("Prepare this token count before compiling or capturing accelerated MoE")
            elif self.backend_config.backend != "auto":
                raise RuntimeError("Call prepare_moe(model, num_tokens) before compiling accelerated MoE")
        prepared = None if use_native else self._prepared
        if backend is None and prepared is None:
            # The native path chooses grouped MM or the portable reference itself (native.experts_forward).
            return super().forward(hidden_states, topk_scores, expert_indices, num_tokens_per_expert, token_mask)
        if token_mask is not None:
            # The accelerated kernels see every token: zero the padding and give it distinct top-k IDs, which the
            # mega kernels require, with zero weight.
            hidden_states = torch.where(token_mask[:, None], hidden_states, 0)  # [T,D]
            topk_scores = torch.where(token_mask[:, None], topk_scores, 0)  # [T,K]
            padding_ids = torch.arange(self.top_k, device=expert_indices.device, dtype=expert_indices.dtype)  # [K]
            expert_indices = torch.where(token_mask[:, None], expert_indices, padding_ids)  # [T,K]
        if backend is not None:
            output = backend.forward(
                self.gate_up_proj, self.down_proj, hidden_states, topk_scores, expert_indices
            )  # [T,D]
            self.selected_backend = backend.name
            return output  # [T,D]
        # The accelerated inference kernels take the router's fp32 scores.
        return prepared.forward(hidden_states, topk_scores, expert_indices)  # [T,D]


def _invalidate_loaded_weights(module: nn.Module, incompatible_keys: Any) -> None:
    if isinstance(module, MoEExperts):
        module.close()


def configure_moe(model: nn.Module, config: MoEBackendConfig) -> None:
    """Configure existing experts without replacing parameters or changing their paths."""
    for module in model.modules():
        if isinstance(module, MoEExperts):
            module.close()
            module.backend_config = config


def _quack_unavailable() -> str | None:
    """Why ``"quack_dynamic"`` cannot run in this process (no CUDA, not SM100, quack missing); ``None`` if it can."""
    if not torch.cuda.is_available():
        return "quack_grouped_mm needs a CUDA device, and none is available"
    try:
        require_sm100(torch.device("cuda"))  # the current CUDA device
    except RuntimeError as error:
        return str(error)
    if importlib.util.find_spec("quack") is None:
        return "quack_grouped_mm needs quack-kernels, which is not installed. Use moe.grouped_gemm='torch'."
    return None


def configure_moe_grouped_gemm(model: nn.Module, grouped_gemm: str) -> int:
    """Select the grouped GEMM (``MoEBackendConfig.grouped_gemm``) the native routed experts of ``model`` run.

    Training and inference both call it, before ``torch.compile`` so the compiled forward sees the final choice.
    Unlike :func:`configure_moe`, it changes only ``grouped_gemm`` and keeps each expert's inference backend and
    precision. It reaches the native experts (``MoEExperts`` included) and the HF Qwen3-VL-MoE experts that
    ``patch_qwen3_vl_moe_grouped_mm_experts`` binds to the native methods, which carry ``native.ROUTED_EXPERTS_MARK``.
    Other models in the process keep their own choice.

    A model without routed experts is left as it is, with an info line: ``"quack_dynamic"`` is the reasoner default,
    dense models included. Where quack cannot run (no CUDA, not SM100, quack-kernels missing), training and inference
    alike log a warning and keep ``torch._grouped_mm``, so a config that selects quack still runs on other hardware
    (for example, a quack-trained checkpoint on Hopper).
    Returns the number of experts modules updated.
    """
    config = MoEBackendConfig(grouped_gemm=grouped_gemm)  # validates the name before anything changes
    experts = [
        module
        for module in model.modules()
        if isinstance(module, native.NativeMoEExperts) or getattr(module, native.ROUTED_EXPERTS_MARK, False) is True
    ]
    if not experts:  # a dense model: nothing to configure (quack_dynamic is the reasoner default)
        log.info(f"MoE grouped_gemm={grouped_gemm!r}: model has no routed experts; grouped_gemm setting unused")
        return 0
    if config.grouped_gemm == "quack_dynamic" and (reason := _quack_unavailable()) is not None:
        log.warning(f"MoE grouped_gemm='quack_dynamic' cannot run here ({reason}); using torch._grouped_mm instead.")
        config = MoEBackendConfig(grouped_gemm="torch")
    for module in experts:
        module.backend_config = dataclasses.replace(module.backend_config, grouped_gemm=config.grouped_gemm)
    if config.grouped_gemm != "torch":
        log.info(f"{len(experts)} routed MoE experts modules use the {config.grouped_gemm} grouped GEMM")
    return len(experts)


def prepare_moe(model: nn.Module, num_tokens: int | Mapping[str, int]) -> dict[str, str]:
    """Prepare inference shapes, optionally mapping each module name to its tower's token count."""
    experts = {name: module for name, module in model.named_modules() if isinstance(module, MoEExperts)}
    if not isinstance(num_tokens, int) and set(num_tokens) != set(experts):
        raise ValueError("Token-count mapping must contain exactly the MoE module names")
    return {
        name: module.prepare(num_tokens if isinstance(num_tokens, int) else num_tokens[name])
        for name, module in experts.items()
    }
