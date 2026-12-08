# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Transformer Engine fused Adam/AdamW for the framework's optimizers.

The capturable TE kernels (``multi_tensor_adam_capturable[_master]``) read the learning rate and the per-group step
from device tensors and update every parameter of a dtype in one launch. Low-precision parameters (BF16/FP16) need
``master_weights=True``: the FP32 master is the accumulator and the parameter only its rounded view. By default the
masters live in a side list the state dict does not see and are rebuilt from the parameters on the first step after
a load; ``masters_in_state=True`` keeps each master in ``state[p]["master_param"]`` next to the moments, so DCP
checkpoints it (sharded like them for a DTensor parameter), the load template hook
(:meth:`FusedAdam.prepare_state_dict_for_checkpoint_load`) accepts checkpoints written without it, and a BF16 run
resumes bit-for-bit. ``load_state_dict`` restores the moments and master as the FP32 tensors that were saved in
either mode (torch's base loader would cast them to the parameter dtype).
"""

from collections.abc import Collection
from typing import Any

import torch
import transformer_engine as te
import transformer_engine_torch as tex

from cosmos_framework.parallelism import context as distributed
from cosmos_framework.parallelism.context import get_local_tensor_if_DTensor
from cosmos_framework.runtime.logging import log
from cosmos_framework.trainer.optimization.optimizer_factory import require_fp32_param_group

#: Per-parameter state key of the FP32 master weight when ``masters_in_state`` is on (Megatron's name for the same
#: Transformer Engine FusedAdam state).
MASTER_KEY = "master_param"


class FusedAdam(torch.optim.Optimizer):
    """Implements Adam algorithm.


    This version of fused Adam implements 2 fusions.

      * Fusion of the Adam update's elementwise operations
      * A multi-tensor apply launch that batches the elementwise updates applied to all the model's parameters
        into one or a few kernel launches.

    :class:`FusedAdam` may be used as a drop-in replacement for ``torch.optim.AdamW``,
    or ``torch.optim.Adam`` with ``adam_w_mode=False``::

        opt = FusedAdam(model.parameters(), lr = ....)
        ...
        opt.step()


    .. warning::
        A previous version of :class:`FusedAdam` allowed a number of additional arguments to ``step``.
        These additional arguments are now deprecated and unnecessary.

    Adam was been proposed in `Adam: A Method for Stochastic Optimization`_.

    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups.
        lr (float, optional): learning rate. (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square. (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability. (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        amsgrad (boolean, optional): whether to use the AMSGrad variant of this
            algorithm from the paper `On the Convergence of Adam and Beyond`_
            (default: False) NOT SUPPORTED in FusedAdam!
        adam_w_mode (boolean, optional): Apply L2 regularization or weight decay
            True for decoupled weight decay(also known as AdamW) (default: True)
        capturable (bool, optional): must be ``True`` (the default); passing ``False``
            raises. Only the CUDA-graph-capturable update is implemented: ``lr`` and the
            per-group ``step`` are kept as device tensors and dispatched to Transformer
            Engine's ``multi_tensor_adam_capturable`` (or its master-weight variant). The
            keyword is retained because the factory in ``utils/optimizer.py`` passes it
            explicitly. (default: True)
        master_weights (bool, optional): whether to maintain FP32 master weights
           in the optimizer with FP16 mixed precision training. (default: False)
           When left disabled, every parameter must be FP32; :meth:`add_param_group`
           rejects anything lower, since without a master weight there would be nothing
           left holding the weights at full precision.
        masters_in_state (bool, optional): keep each FP32 master weight in the optimizer
           state (``state[p]["master_param"]``, placed like the moments) instead of in a
           side list that ``state_dict()`` does not see. (default: False)
           Off, a master is (re)built from the parameter on the first step after a load,
           so a resume with low-precision parameters loses whatever the master had
           accumulated below the parameter's resolution since the last step. On, the
           master is checkpointed and restored exactly (DCP shards it with the moments;
           state-dict extraction and host offload carry it), so a BF16-parameter run
           resumes bit-for-bit. Requires ``master_weights``. A checkpoint written without
           masters is still loadable: they are rebuilt from the loaded parameters, with a
           warning that the resume is not exact (through the framework checkpointer the
           load template is prepared by :meth:`prepare_state_dict_for_checkpoint_load`).
           Cost: the optimizer checkpoint and the async writer's pinned host copy grow by
           4 bytes per parameter (+50% over the two moments). ``param_groups_master`` then
           aliases the state masters (same tensors), so readers of the side list
           (``LowPrecisionCallback``, the DMD critic sync) see the real masters.
           ``load_state_dict`` makes a transient parameter-dtype copy of the moments
           (torch's base loader) before the saved FP32 tensors replace it.

    .. _Adam - A Method for Stochastic Optimization:
        https://arxiv.org/abs/1412.6980
    .. _On the Convergence of Adam and Beyond:
        https://openreview.net/forum?id=ryQu7f-RZ
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        bias_correction=True,
        betas=(0.9, 0.999),
        eps=1e-8,
        adam_w_mode=True,
        weight_decay=0.0,
        amsgrad=False,
        capturable=True,
        master_weights=False,
        masters_in_state=False,
    ):
        if amsgrad:
            raise RuntimeError("FusedAdam does not support the AMSGrad variant.")
        if masters_in_state and not master_weights:
            raise ValueError("FusedAdam: masters_in_state requires master_weights=True")
        # Only the capturable update is implemented: lr and the per-group step are held as
        # device tensors and dispatched to TE's multi_tensor_adam_capturable[_master]. The
        # factory in utils/optimizer.py always passes True, so the non-capturable branches
        # were dead and have been removed.
        if not capturable:
            raise ValueError("FusedAdam only supports capturable=True.")

        log.info(
            f"FusedAdam master_weights: {master_weights} masters_in_state: {masters_in_state} capturable: {capturable}"
        )

        # The capturable kernels read the LR from device memory, so it is a tensor rather
        # than a float (an LR scheduler then updates it in place instead of rebinding it).
        lr = torch.tensor(lr, dtype=torch.float32)
        defaults = dict(lr=lr, bias_correction=bias_correction, betas=betas, eps=eps, weight_decay=weight_decay)
        # Assigned before super().__init__ because that funnels the initial param groups
        # through add_param_group, which reads the flag to decide whether a low precision
        # parameter is acceptable.
        self.master_weights = master_weights
        self.masters_in_state = masters_in_state
        super(FusedAdam, self).__init__(params, defaults)
        self.adam_w_mode = 1 if adam_w_mode else 0

        # ``capturable`` is always True (enforced above) and is kept as an attribute because
        # external code duck-types on it to detect the group-level step convention (see
        # ``DistillationTrainer._uses_group_step``).
        self.capturable = capturable

        self.param_groups_master = None

        # Move each group's LR onto its params' device, where the capturable kernels read it.
        for idx, group in enumerate(self.param_groups):
            if len(group["params"]) == 0:
                continue
            device = group["params"][0].device
            if isinstance(group["lr"], float):
                group["lr"] = torch.tensor(group["lr"], dtype=torch.float32)
            self.param_groups[idx]["lr"] = group["lr"].to(device=device)

        self._step_supports_amp_scaling = True

        self._dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device="cuda")
        self.multi_tensor_adam_capturable = tex.multi_tensor_adam_capturable
        self.multi_tensor_adam_capturable_master = tex.multi_tensor_adam_capturable_master

    def add_param_group(self, param_group: dict) -> None:
        """Register a param group, rejecting non-FP32 params when there is no master weight.

        ``torch.optim.Optimizer.__init__`` funnels every group through here, so this doubles
        as the construction-time check.

        With ``master_weights`` the FP32 master is the accumulator and the parameter is only
        a rounded copy of it, so the parameter's dtype is free. Without one, the parameter
        *is* the accumulator: every step rounds the update into it, and for a BF16 parameter
        (~3 decimal digits) any update finer than its own resolution rounds away to nothing
        -- the underflow gets worse as the weights grow and the LR decays, and it is
        invisible in the loss curve until the model has stopped learning.

        Validates before calling ``super()`` so a rejected group is never registered in
        ``self.param_groups`` -- see :func:`require_fp32_param_group`.
        """
        require_fp32_param_group(
            param_group,
            "FusedAdam",
            "without master weights it applies the update to the parameter itself",
            master_weights=self.master_weights,
        )
        super().add_param_group(param_group)

    @torch.no_grad()
    def step(self, closure=None, grads=None, output_params=None, scale=None, grad_norms=None, grad_scaler=None):
        """Performs a single optimization step.

        The update runs without autograd tracking, like ``torch.optim`` optimizers; ``closure`` re-enables it.
        Without it, ``DTensor.to_local()`` in every ``get_local_tensor_if_DTensor`` call below runs an autograd function
        and a ``view_as`` (about 5 us each, roughly 10k calls per step for a large sharded model): a CPU-bound step.

        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.

        The remaining arguments are deprecated, and are only retained (for the moment) for error-checking purposes.
        """
        if any(p is not None for p in [grads, output_params, scale, grad_norms]):
            raise RuntimeError(
                "FusedAdam has been updated. "
                "Simply initialize it identically to torch.optim.Adam, and call step() with no arguments."
            )
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.ensure_master_weights()

        for group, group_master in zip(self.param_groups, self.param_groups_master):
            if len(group["params"]) == 0:
                continue
            device = group["params"][0].device
            bias_correction = 1 if "bias_correction" in group and group["bias_correction"] else 0
            beta1, beta2 = group["betas"]

            # assume same step across group now to simplify things
            # per parameter step can be easily support by making it tensor, or pass list into kernel
            if "step" in group:
                group["step"] = (
                    group["step"].to(device=device)
                    if isinstance(group["step"], torch.Tensor)
                    else torch.tensor(group["step"], dtype=torch.int32, device=device)
                )
                group["step"] += (self._dummy_overflow_buf != 1).to(torch.int)
            else:
                group["step"] = torch.tensor([1], dtype=torch.int, device=device)

            group["lr"] = (
                group["lr"].to(device=device)
                if isinstance(group["lr"], torch.Tensor)
                else torch.tensor(group["lr"], dtype=torch.float32, device=device)
            )

            # create lists for multi-tensor apply
            g_16, p_16, m_16, v_16 = [], [], [], []
            g_bf, p_bf, m_bf, v_bf = [], [], [], []
            g_32, p_32, m_32, v_32 = [], [], [], []
            p_16_master = []
            p_32_master = []
            bf16_master = []

            for index, (p, p_master) in enumerate(zip(group["params"], group_master["params"])):
                if p.grad is None:
                    continue
                # Unwrap DTensor grads to their local shard before checking
                # sparsity. Touching ``p.grad.data`` directly on a DTensor
                # dispatches ``aten.detach`` through ``__torch_dispatch__``,
                # which operates on a partially-built DTensor shell and raises
                # ``'DTensor' object has no attribute '_local_tensor'``.
                if get_local_tensor_if_DTensor(p.grad).is_sparse:
                    raise RuntimeError(
                        "FusedAdam does not support sparse gradients, please consider SparseAdam instead"
                    )

                state = self.state[p]
                # State initialization (a state pre-initialized elsewhere may hold the master already, or only the
                # moments; each piece is created when absent, never assumed from the other)
                if "exp_avg" not in state:
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(p).float()
                    # Exponential moving average of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(p).float()
                if self.masters_in_state:
                    if MASTER_KEY not in state:
                        # Created by `ensure_master_weights` above for every parameter; here only for a state whose
                        # master was dropped since (the load template hook): the parameter is the best master then.
                        state[MASTER_KEY] = p.detach().clone().float()
                    p_master = state[MASTER_KEY]
                    group_master["params"][index] = p_master  # alias, never a second copy

                # Keep empty local shards in optimizer state for checkpoint resharding,
                # but omit them from TE's kernel lists. Mixing empty and nonempty
                # tensors in the fused kernel can cause a CUDA memory access error.
                if get_local_tensor_if_DTensor(p).numel() == 0:
                    continue

                if p.dtype == torch.float16:
                    if self.master_weights:
                        p_16_master.append(get_local_tensor_if_DTensor(p_master))
                    g_16.append(get_local_tensor_if_DTensor(p.grad))
                    p_16.append(get_local_tensor_if_DTensor(p))
                    m_16.append(get_local_tensor_if_DTensor(state["exp_avg"]))
                    v_16.append(get_local_tensor_if_DTensor(state["exp_avg_sq"]))
                elif p.dtype == torch.bfloat16:
                    if self.master_weights:
                        bf16_master.append(get_local_tensor_if_DTensor(p_master))
                    g_bf.append(get_local_tensor_if_DTensor(p.grad))
                    p_bf.append(get_local_tensor_if_DTensor(p))
                    m_bf.append(get_local_tensor_if_DTensor(state["exp_avg"]))
                    v_bf.append(get_local_tensor_if_DTensor(state["exp_avg_sq"]))
                elif p.dtype == torch.float32:
                    if self.master_weights:
                        p_32_master.append(get_local_tensor_if_DTensor(p_master))
                    g_32.append(get_local_tensor_if_DTensor(p.grad))
                    p_32.append(get_local_tensor_if_DTensor(p))
                    m_32.append(get_local_tensor_if_DTensor(state["exp_avg"]))
                    v_32.append(get_local_tensor_if_DTensor(state["exp_avg_sq"]))
                else:
                    raise RuntimeError("FusedAdam only support fp16, bf16 and fp32.")

            # A grad scaler, when there is one, works on the GPU: both the overflow flag and
            # the inverse scale are device tensors the capturable kernel consumes.

            # overflow check of gradients
            found_inf = (
                grad_scaler._check_inf_per_device(self)[device]
                if grad_scaler is not None
                else torch.zeros((1,), device=device)
            )
            self._dummy_overflow_buf.copy_(found_inf)

            # get unscale scale factor
            scale, inv_scale = None, None
            if grad_scaler:
                scale = grad_scaler._get_scale_async()
                inv_scale = scale.double().reciprocal().float()
            else:
                scale = torch.ones((1,), device=device, dtype=torch.float32)
                inv_scale = torch.ones((1,), device=device, dtype=torch.float32)

            if len(g_16) > 0:
                te.pytorch.optimizers.multi_tensor_applier(
                    (
                        self.multi_tensor_adam_capturable_master
                        if self.master_weights
                        else self.multi_tensor_adam_capturable
                    ),
                    self._dummy_overflow_buf,
                    [g_16, p_16, m_16, v_16, p_16_master] if self.master_weights else [g_16, p_16, m_16, v_16],
                    group["lr"],
                    beta1,
                    beta2,
                    group["eps"],
                    group["step"],
                    self.adam_w_mode,
                    bias_correction,
                    group["weight_decay"],
                    inv_scale,
                )

            if len(g_bf) > 0:
                te.pytorch.optimizers.multi_tensor_applier(
                    (
                        self.multi_tensor_adam_capturable_master
                        if self.master_weights
                        else self.multi_tensor_adam_capturable
                    ),
                    self._dummy_overflow_buf,
                    [g_bf, p_bf, m_bf, v_bf, bf16_master] if self.master_weights else [g_bf, p_bf, m_bf, v_bf],
                    group["lr"],
                    beta1,
                    beta2,
                    group["eps"],
                    group["step"],
                    self.adam_w_mode,
                    bias_correction,
                    group["weight_decay"],
                    inv_scale,
                )

            if len(g_32) > 0:
                te.pytorch.optimizers.multi_tensor_applier(
                    (
                        self.multi_tensor_adam_capturable_master
                        if self.master_weights
                        else self.multi_tensor_adam_capturable
                    ),
                    self._dummy_overflow_buf,
                    [g_32, p_32, m_32, v_32, p_32_master] if self.master_weights else [g_32, p_32, m_32, v_32],
                    group["lr"],
                    beta1,
                    beta2,
                    group["eps"],
                    group["step"],
                    self.adam_w_mode,
                    bias_correction,
                    group["weight_decay"],
                    inv_scale,
                )

        return loss

    def ensure_master_weights(self) -> None:
        """Materialize the FP32 masters once, idempotently; ``step`` calls it, and so may an eager initializer.

        Without ``masters_in_state`` each master is a side-list copy of its parameter (``None`` placeholders when
        there are no master weights). With it the master lives in ``state[p]["master_param"]``, placed like the
        moments (a DTensor for a DTensor parameter) so DCP shards and reshards it with them, created for every
        parameter here -- before the first update, so it is exact -- and the side list aliases those tensors: a
        reader of ``param_groups_master`` sees the live master either way, and nothing holds a second copy.
        """
        if self.param_groups_master is None:
            self.param_groups_master = [{"params": [None] * len(group["params"])} for group in self.param_groups]
        if not self.master_weights:
            return
        for group, group_master in zip(self.param_groups, self.param_groups_master):
            for index, p in enumerate(group["params"]):
                if self.masters_in_state:
                    state = self.state[p]
                    if MASTER_KEY not in state:
                        state[MASTER_KEY] = p.detach().clone().float()
                    group_master["params"][index] = state[MASTER_KEY]
                elif group_master["params"][index] is None:
                    group_master["params"][index] = p.detach().clone().float()

    def prepare_state_dict_for_checkpoint_load(
        self, state_dict: dict[str, Any], checkpoint_keys: Collection[str]
    ) -> None:
        """Remove ``master_param`` leaves from the DCP load template when the checkpoint has none.

        DCP validates the flattened destination template against the checkpoint before :meth:`load_state_dict`
        runs, so a ``masters_in_state`` optimizer could not load a checkpoint written without masters (the side-list
        mode, or an older run): its template asks for ``state.<parameter>.master_param`` leaves the checkpoint does
        not hold. When the checkpoint carries none of them, drop them from the template and from the live state
        (PyTorch 2.7 rebuilds the flattened state by indexing every live key), and :meth:`load_state_dict` rebuilds
        the masters from the loaded parameters with its not-exact warning. A checkpoint with some masters is left
        alone and fails strict loading rather than being mistaken for one without.

        The decision is taken from the CHECKPOINT, not from what is left in the template: the framework
        checkpointer calls this hook once per inner optimizer of an ``OptimizersContainer`` with the same merged
        template, so the second FusedAdam of a container sees a template the first one already stripped and must
        still clear its own live masters.
        """

        def is_master_leaf(key: str) -> bool:
            return key.startswith("state.") and key.endswith(f".{MASTER_KEY}")

        if any(is_master_leaf(key) for key in checkpoint_keys):
            return
        dropped = [key for key in state_dict if is_master_leaf(key)]
        for key in dropped:
            state_dict.pop(key)
        cleared = 0
        for group in self.param_groups:
            for p in group["params"]:
                if p in self.state and MASTER_KEY in self.state[p]:
                    del self.state[p][MASTER_KEY]
                    cleared += 1
        if cleared:
            self.param_groups_master = None  # the side list aliased the masters just dropped; rebuilt on the next step
        if dropped or cleared:
            log.warning(
                f"FusedAdam: the checkpoint holds no FP32 master weights ({len(dropped)} template leaves dropped, "
                f"{cleared} live masters cleared); they will be rebuilt from the loaded parameters, so this resume is "
                "not exact."
            )

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # torch's base ``load_state_dict`` casts floating state tensors to the PARAMETER dtype: on a BF16 parameter
        # that would silently round the FP32 moments and master (the loss this optimizer exists to prevent).
        # Restore the ORIGINAL FP32 tensors from the incoming state dict, mapped the way the base class maps them
        # (flat parameter order across groups against the saved index keys).
        saved_state = state_dict.get("state", {})
        saved_ids = [index for group in state_dict.get("param_groups", []) for index in group["params"]]
        live = [p for group in self.param_groups for p in group["params"]]
        for saved_id, p in zip(saved_ids, live):
            source = saved_state.get(saved_id, {})
            for key in ("exp_avg", "exp_avg_sq", MASTER_KEY):
                value = source.get(key)
                if torch.is_tensor(value) and value.is_floating_point():
                    self.state[p][key] = value.to(device=p.device, dtype=torch.float32)
        if self.masters_in_state:
            # The parameters are loaded before the optimizer, so a master missing from the checkpoint (written with
            # ``masters_in_state`` off) is rebuilt from the loaded parameter; what it had accumulated below the
            # parameter's precision is gone. A non-tensor master counts as missing too: DCP's ``set_optimizer_state_dict``
            # fills a leaf the template kept but the checkpoint lacks with ``{}`` (torch >= 2.8), which the kernel
            # cannot consume.
            rebuilt = [p for p in live if self.state.get(p) and not torch.is_tensor(self.state[p].get(MASTER_KEY))]
            for p in rebuilt:
                self.state[p][MASTER_KEY] = p.detach().clone().float()
            if rebuilt:
                log.warning(
                    f"FusedAdam: the loaded optimizer state has no FP32 master weights for {len(rebuilt)} parameters "
                    "(written without masters_in_state); rebuilt them from the loaded parameters. This is NOT an "
                    "exact resume: updates accumulated below the parameter precision since the last step are lost."
                )
        else:
            # Off keeps masters outside the state (rebuilt lazily on the next step), whatever the checkpoint holds.
            for state in self.state.values():
                state.pop(MASTER_KEY, None)
        # Side-list masters are stale relative to the loaded parameters: rebuild them lazily on the next step.
        self.param_groups_master = None
        for group in self.param_groups:
            # load_state_dict copies param_groups from the checkpoint verbatim, so restore
            # the device tensors the capturable kernels require. Target the params' own
            # device rather than ``.cuda()``, which resolves to the *current* device and so
            # can land the LR/step on a different GPU than the params the kernel reads.
            device = group["params"][0].device if group["params"] else "cuda"
            group["lr"] = (
                group["lr"].to(device=device)
                if isinstance(group["lr"], torch.Tensor)
                else torch.tensor(group["lr"], dtype=torch.float32, device=device)
            )

            if "step" in group:
                if distributed.get_rank() == 0:
                    step = (
                        group["step"].to(device=device)
                        if isinstance(group["step"], torch.Tensor)
                        else torch.tensor([group["step"]], dtype=torch.int32, device=device)
                    )
                else:
                    step = torch.zeros(1, dtype=torch.int32, device=device)
                # make it compatible with FSDP optimizer
                distributed.broadcast(step, 0)
                group["step"] = step
            for p in group["params"]:
                state = self.state[p]
                if "exp_avg" in state:
                    state["exp_avg"] = state["exp_avg"].float()
                    state["exp_avg_sq"] = state["exp_avg_sq"].float()
