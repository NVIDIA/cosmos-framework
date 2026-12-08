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

"""Meta-device ModelOpt FP8 construction and its TorchAO/FSDP prerequisites."""

import gc
import re
from collections.abc import Callable

import torch
from torch import nn

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.model.common.modelopt_float8_linear import _ModelOptFloat8Linear
from cosmos_framework.runtime.logging import log


# module top level. These two helpers are the only torchao consumers, but this
# module is imported transitively by the model package (e.g. during tests that
# never quantize). Keeping the imports lazy means importing this module does not
# require torchao to be installed; the imports only run — and only fail — when
# quantization is actually requested.

_torchao_fsdp_support_installed = False


def _rewrap_float8(source, qdata: torch.Tensor):
    """Rebuild a static-FP8 tensor around new ``qdata``, carrying the scales over.

    Valid only because ModelOpt exports PerTensor granularity: one scalar scale
    covers the whole weight, so reshaping or slicing the data never redistributes
    it. ``block_size`` is therefore always "one block spanning everything".
    """
    return source.__class__(
        qdata,
        source.scale,
        act_quant_scale=source.act_quant_scale,
        output_act_quant_scale=source.output_act_quant_scale,
        block_size=list(qdata.shape),
        mm_config=source.mm_config,
        act_quant_kwargs=source.act_quant_kwargs,
        kernel_preference=source.kernel_preference,
        dtype=source.dtype,
        output_act_quant_kwargs=source.output_act_quant_kwargs,
    )


def install_torchao_float8_fsdp_support() -> None:
    """Teach TorchAO's static-FP8 tensor the ops and hooks FSDP2 needs.

    TorchAO 0.16 ships this tensor for single-device inference: it implements no
    ``fsdp_pre_all_gather`` / ``fsdp_post_all_gather``, and its shape-changing ops
    derive a scale layout from ``block_size`` assuming a fixed rank, so FSDP2's
    reshape/split/allocate path fails on a 2D linear weight. Sharding it is
    nonetheless well defined for a PerTensor scale — the scalar is identical on
    every shard, so only the FP8 bytes ever need to move.

    Registered once, globally, since the dispatch table is keyed by class.
    """
    global _torchao_fsdp_support_installed
    if _torchao_fsdp_support_installed:
        return
    from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import (
        PrototypeFloat8Tensor,
    )
    from torchao.utils import return_and_correct_aliasing

    aten = torch.ops.aten
    implements = PrototypeFloat8Tensor.implements

    @implements([aten.view.default, aten._unsafe_view.default, aten.reshape.default])
    def _(func, types, args, kwargs):
        self, size = args[0], args[1]
        return return_and_correct_aliasing(func, args, kwargs, _rewrap_float8(self, self.qdata.reshape(*size)))

    @implements(aten.split.Tensor)
    def _(func, types, args, kwargs):
        self, size = args[0], args[1]
        dim = args[2] if len(args) > 2 else 0
        return [_rewrap_float8(self, part) for part in self.qdata.split(size, dim)]

    @implements(aten.slice.Tensor)
    def _(func, types, args, kwargs):
        self = args[0]
        return return_and_correct_aliasing(
            func, args, kwargs, _rewrap_float8(self, aten.slice.Tensor(self.qdata, *args[1:]))
        )

    @implements(aten.as_strided.default)
    def _(func, types, args, kwargs):
        self, size, stride = args[0], args[1], args[2]
        offset = args[3] if len(args) > 3 else 0
        return return_and_correct_aliasing(
            func, args, kwargs, _rewrap_float8(self, self.qdata.as_strided(size, stride, offset))
        )

    @implements(aten.new_zeros.default)
    def _(func, types, args, kwargs):
        self, size = args[0], args[1]
        return _rewrap_float8(self, self.qdata.new_zeros(size))

    @implements([aten.empty_like.default, aten.zeros_like.default])
    def _(func, types, args, kwargs):
        self = args[0]
        device = kwargs.get("device")
        qdata = func(self.qdata, **{key: value for key, value in kwargs.items() if key != "dtype"})
        # `to_empty` moves storage without data, so the scales are allocated empty
        # on the target device as well: `.to(device)` would try to copy out of a
        # meta tensor. Real scale values arrive with the checkpoint weights.
        scale = torch.empty_like(self.scale, device=device) if device is not None else self.scale
        act_quant_scale = (
            torch.empty_like(self.act_quant_scale, device=device) if device is not None else self.act_quant_scale
        )
        return self.__class__(
            qdata,
            scale,
            act_quant_scale=act_quant_scale,
            output_act_quant_scale=self.output_act_quant_scale,
            block_size=list(qdata.shape),
            mm_config=self.mm_config,
            act_quant_kwargs=self.act_quant_kwargs,
            kernel_preference=self.kernel_preference,
            dtype=self.dtype,
            output_act_quant_kwargs=self.output_act_quant_kwargs,
        )

    @implements([aten.detach.default, aten.clone.default])
    def _(func, types, args, kwargs):
        self = args[0]
        return return_and_correct_aliasing(func, args, kwargs, _rewrap_float8(self, func(self.qdata)))

    @implements(aten._to_copy.default)
    def _(func, types, args, kwargs):
        # Device moves must go through, but a dtype request must not: casting the
        # E4M3 payload to the compute dtype would silently undo the quantization.
        self = args[0]
        forwarded = {key: value for key, value in kwargs.items() if key != "dtype"}
        return return_and_correct_aliasing(func, args, kwargs, _rewrap_float8(self, func(self.qdata, **forwarded)))

    @implements(aten.copy_.default)
    def _(func, types, args, kwargs):
        destination, source = args[0], args[1]
        if isinstance(source, PrototypeFloat8Tensor):
            destination.qdata.copy_(source.qdata)
            destination.scale.copy_(source.scale)
            destination.act_quant_scale.copy_(source.act_quant_scale)
        else:
            destination.qdata.copy_(source)
        return destination

    def fsdp_pre_all_gather(self, mesh):
        # Only the FP8 bytes travel. The static scales are already identical on
        # every rank, so keeping them out of the collective saves the traffic.
        return (self.qdata,), (self.scale, self.act_quant_scale, self.dtype)

    def fsdp_post_all_gather(self, all_gather_outputs, metadata, param_dtype, *, out=None):
        (qdata,) = all_gather_outputs
        scale, act_quant_scale, dtype = metadata
        if out is not None:
            return None
        gathered = self.__class__(
            qdata,
            scale,
            act_quant_scale=act_quant_scale,
            output_act_quant_scale=self.output_act_quant_scale,
            block_size=list(qdata.shape),
            mm_config=self.mm_config,
            act_quant_kwargs=self.act_quant_kwargs,
            kernel_preference=self.kernel_preference,
            dtype=param_dtype or dtype,
            output_act_quant_kwargs=self.output_act_quant_kwargs,
        )
        return gathered, (qdata,)

    PrototypeFloat8Tensor.fsdp_pre_all_gather = fsdp_pre_all_gather
    PrototypeFloat8Tensor.fsdp_post_all_gather = fsdp_post_all_gather
    _torchao_fsdp_support_installed = True
    log.info("Installed TorchAO static-FP8 FSDP support (8 aten ops + all-gather hooks)")


def swap_modelopt_fp8_linears_on_meta(model: nn.Module, target_fqns: list[str]) -> list[str]:
    """Swap the given linears to FP8 modules while the network is still on meta.

    This must run *before* the network is parallelized and materialized. FSDP2
    wraps the whole network into a single parameter group, so a linear replaced
    after ``fully_shard`` would leave the group holding a stale parameter; and
    ``to_empty`` on the original bf16 shapes is what sets peak memory, which for
    a Super-class model exceeds a single 80 GB device. Swapping here means FSDP
    shards — and ``to_empty`` materializes — one byte per element instead of two.

    The weight is created as a real (meta) TorchAO static-FP8 tensor rather than a
    plain E4M3 placeholder, because FSDP decides at wrap time whether a parameter
    carries the ``fsdp_pre_all_gather`` extension. A plain tensor swapped to a
    subclass afterwards is already registered as an ordinary parameter and fails
    on the first all-gather. Actual weight bytes and scales arrive later, in
    :func:`apply_modelopt_fp8_checkpoint_inplace`.

    Args:
        model: Meta-device VFM network.
        target_fqns: Module FQNs to convert, as planned from the checkpoint.

    Returns:
        Sorted FQNs actually swapped; targets absent from this model variant are
        skipped, matching the loader's tolerance for task-specialized exports.
    """
    install_torchao_float8_fsdp_support()
    from torchao.float8.inference import Float8MMConfig
    from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import (
        PrototypeFloat8Tensor,
    )
    from torchao.quantization import PerTensor
    from torchao.quantization.quantize_.workflows import QuantizeTensorToFloat8Kwargs

    mm_config = Float8MMConfig(use_fast_accum=True)
    activation_quant_kwargs = QuantizeTensorToFloat8Kwargs(
        float8_dtype=torch.float8_e4m3fn,
        granularity=PerTensor(),
        mm_config=mm_config,
    )
    swapped_fqns: list[str] = []
    for target_module_fqn in sorted(target_fqns):
        try:
            module = model.get_submodule(target_module_fqn)
        except AttributeError:
            continue
        if not isinstance(module, nn.Linear):
            raise KeyError(f"ModelOpt FP8 target {target_module_fqn!r} is not an nn.Linear module")

        replacement = _ModelOptFloat8Linear(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
            device="meta",
            dtype=module.weight.dtype,
        )
        replacement._modelopt_high_precision_dtype = module.weight.dtype
        quantized_shape = tuple(module.weight.shape)
        replacement.weight = nn.Parameter(
            PrototypeFloat8Tensor(
                torch.empty(quantized_shape, dtype=torch.float8_e4m3fn, device="meta"),
                torch.empty(1, 1, dtype=torch.float32, device="meta"),
                act_quant_scale=torch.empty(1, 1, dtype=torch.float32, device="meta"),
                block_size=list(quantized_shape),
                mm_config=mm_config,
                act_quant_kwargs=activation_quant_kwargs,
                dtype=module.weight.dtype,
            ),
            requires_grad=False,
        )
        if module.bias is not None:
            replacement.bias = module.bias
        replacement.train(module.training)

        parent_fqn, _, child_name = target_module_fqn.rpartition(".")
        parent = model.get_submodule(parent_fqn) if parent_fqn else model
        setattr(parent, child_name, replacement)
        swapped_fqns.append(target_module_fqn)

    log.info(f"Swapped {len(swapped_fqns)} linears to meta-device ModelOpt FP8 modules")
    return swapped_fqns


def _get_filter_fn(quantization_config: QuantizationConfig) -> Callable[[nn.Module, str], bool]:
    """Build a module-selection predicate from the quantization config.

    The returned closure captures ``include_regex`` / ``exclude_regex`` and
    implements the selection policy documented on :class:`QuantizationConfig`.
    Each key is treated as a regular expression and matched against a module's
    FQN with :func:`re.search` (a plain substring remains a valid pattern, so
    existing substring-style keys keep working). It is passed to torchao as
    ``filter_fn`` (for ``quantize_``), which expects a
    ``(module, fqn) -> bool`` signature.

    Args:
        quantization_config: Config carrying the include/exclude key lists.

    Returns:
        A predicate suitable for torchao's ``filter_fn`` / ``module_filter_fn``.
    """

    include_patterns: list[re.Pattern[str]] = []
    for pattern in quantization_config.include_regex:
        try:
            include_patterns.append(re.compile(pattern))
        except re.error as error:
            raise ValueError(f"Invalid include_regex pattern {pattern!r}: {error}") from error

    exclude_patterns: list[re.Pattern[str]] = []
    for pattern in quantization_config.exclude_regex:
        try:
            exclude_patterns.append(re.compile(pattern))
        except re.error as error:
            raise ValueError(f"Invalid exclude_regex pattern {pattern!r}: {error}") from error

    def _filter_fn(mod: nn.Module, name: str) -> bool:
        """Decide whether a single module should be quantized.

        Used by preflight and torchao as each walks the model recursively. A
        module is selected only when ALL of the following hold:

        1. It is an ``nn.Linear`` (the only layer type these recipes support).
        2. ``include_regex`` is empty (include everything) OR the module's FQN
           matches at least one include pattern.
        3. The module's FQN matches none of the ``exclude_regex`` patterns.

        Each include/exclude key is treated as a regular expression and matched
        against the FQN with :func:`re.search`, so the pattern can match anywhere
        in the name (a plain substring is still a valid regex, preserving the
        previous substring-match behavior, while enabling anchors like ``^``/``$``,
        alternation, character classes, etc.).

        Note the parenthesization around the include check: ``and`` binds tighter
        than ``or`` in Python, so without it the ``nn.Linear`` and exclude
        checks would not apply across both include branches.

        Args:
            mod (torch.nn.Module): The module that is being processed.
            name (str): A fully qualified name of the module that is being processed.

        Return:
            True if the module should be quantized, False otherwise.
        """
        # torch.compile inserts `_orig_mod` into FQNs; hide it from user-facing regex matching.
        canonical_name = ".".join(part for part in name.split(".") if part != "_orig_mod")
        return (
            isinstance(mod, nn.Linear)
            and (not include_patterns or any(pattern.search(canonical_name) for pattern in include_patterns))
            and not any(pattern.search(canonical_name) for pattern in exclude_patterns)
        )

    return _filter_fn


def _get_validated_quantization_fqns(model: nn.Module, filter_fn: Callable[[nn.Module, str], bool]) -> list[str]:
    """Validate the selected modules and return their sorted FQNs."""
    matched_modules = sorted(
        ((name, module) for name, module in model.named_modules() if filter_fn(module, name)),
        key=lambda item: item[0],
    )
    if not matched_modules:
        raise ValueError("No nn.Linear modules matched the quantization selection")
    matched_fqns = [name for name, _ in matched_modules]
    already_quantized_fqns = [name for name, module in matched_modules if type(module.weight) is not nn.Parameter]
    if already_quantized_fqns:
        raise ValueError(f"Quantization targets are already quantized: {', '.join(already_quantized_fqns)}")
    return matched_fqns


def apply_quantization_inplace(model: nn.Module, quantization_config: QuantizationConfig) -> list[str]:
    """Apply quantization in place via ``quantize_`` (replaces weights with quantized tensors).

    This is the replication path. ``quantize_`` replaces each weight with a
    quantized tensor subclass as the live parameter, which only works when the
    parameters are plain tensors. It therefore cannot be applied to an already
    FSDP-sharded model (the params are ``DTensor`` shards), so it is restricted
    to replicated inference (``data_parallel_shard_degree == 1``).

    These configs (``MXDynamicActivationMXWeightConfig`` /
    ``NVFP4DynamicActivationNVFP4WeightConfig`` /
    ``Float8DynamicActivationFloat8WeightConfig``) are inference-only (PTQ) and
    have no backward support. For the sharded case use ``apply_quantization``
    (the module-swap path) instead; both functions are currently inference
    paths, selected by whether FSDP is sharding the model.

    Returns:
        Sorted fully qualified names of the matched modules.
    """
    # No-op when quantization is disabled.
    if quantization_config.method is None:
        return []

    filter_fn = _get_filter_fn(quantization_config)
    matched_fqns = _get_validated_quantization_fqns(model, filter_fn)

    from torchao.prototype.mx_formats import (
        MXDynamicActivationMXWeightConfig,
        NVFP4DynamicActivationNVFP4WeightConfig,
    )
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        PerRow,
        PerTensor,
        quantize_,
    )

    def _reclaim_and_log_gpu_memory(tag: str) -> None:
        # synchronize() + gc.collect() + empty_cache() are load-bearing, not passive
        # observability: torch.mem_get_info reports memory free at the CUDA-driver level.
        # synchronize() first drains any in-flight device work (e.g. async copies from the
        # checkpoint load path) so their allocations retire before we measure; otherwise the
        # baseline could over-report free memory. PyTorch's caching allocator then holds
        # freed blocks in its own pool without returning them to the driver, so empty_cache()
        # flushes that pool back to the driver.
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(torch.device("cuda", torch.cuda.current_device()))
        log.info(f"GPU memory ({tag}): {free / 2**30:.2f} GiB free / {total / 2**30:.2f} GiB total")

    _reclaim_and_log_gpu_memory("before quantization")

    if quantization_config.method == "mxfp8":
        quantize_(
            model,
            config=MXDynamicActivationMXWeightConfig(),
            filter_fn=filter_fn,
        )

    elif quantization_config.method == "nvfp4":
        # use_triton_kernel=False avoids torchao's fused NVFP4 Triton kernel, which
        # requires the external `mslk` package. Prebuilt mslk wheels are linked
        # against upstream torch and fail to load against NVIDIA's NGC custom torch
        # builds (ABI mismatch on `torch::Library::_def`), so we use torchao's
        # built-in NVFP4 path instead.
        quantize_(
            model,
            config=NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False),
            filter_fn=filter_fn,
        )

    elif quantization_config.method == "fp8":
        # Hopper-compatible FP8. Unlike mxfp8 / nvfp4 (block-scaled MX / NVFP4
        # formats whose accelerated kernels require Blackwell sm_100 tensor
        # cores), this is plain e4m3 dynamic-activation + fp8-weight quantization
        # executed via torch._scaled_mm, which is supported on Hopper (sm_90) and
        # Ada (sm_89). Scaling granularity is user-selectable: PerRow (rowwise,
        # better accuracy) or PerTensor (single scale, slightly faster); both are
        # supported on Hopper.
        granularity = PerRow() if quantization_config.fp8_granularity == "per_row" else PerTensor()
        quantize_(
            model,
            config=Float8DynamicActivationFloat8WeightConfig(granularity=granularity),
            filter_fn=filter_fn,
        )

    else:
        raise ValueError(f"Unsupported quantization method: {quantization_config.method}")

    _reclaim_and_log_gpu_memory("after quantization")
    log.info(f"Applied runtime PTQ method={quantization_config.method}, matched_count={len(matched_fqns)}")
    log.debug(f"Runtime PTQ matched_fqns={matched_fqns}")
    return matched_fqns
