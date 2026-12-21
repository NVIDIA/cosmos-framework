# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


from __future__ import annotations

import math
from collections import defaultdict

import torch
import torch.distributed as dist

try:
    import wandb
except ImportError:
    wandb = None  # type: ignore[assignment]
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.input_probe import maybe_dump_post_clip


def _fused_nan_to_num(grads: list[torch.Tensor]) -> None:
    """Replace NaN/Inf entries with 0.0 in every floating-point grad in-place.

    Runs eager, NOT ``@torch.compile``. Compiling this generates a GPU-only Triton
    ``nan_to_num`` kernel, which crashes whenever any grad in the list is a CPU tensor.
    Eager ``torch.nan_to_num`` handles CPU and CUDA grads alike; the fusion win
    from compiling a handful of per-tensor ops once per step is negligible next
    to that fragility.
    """
    grads = [g for g in grads if torch.is_floating_point(g)]
    for g in grads:
        torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0, out=g)


class _MagnitudeRecord:
    def __init__(self) -> None:
        self.state: torch.Tensor | None = None
        self.iter_count: int = 0

    def reset(self) -> None:
        self.state = None
        self.iter_count = 0

    def update(self, cur_state: torch.Tensor) -> None:
        if self.state is None:
            self.state = cur_state.detach().clone()
        else:
            self.state.add_(cur_state)
        self.iter_count += 1

    def get_stat(self) -> float:
        if self.state is not None and self.iter_count > 0:
            avg_state = (self.state / self.iter_count).item()
        else:
            avg_state = 0.0
        self.reset()
        return avg_state


def _mesh_key(param: torch.Tensor) -> str:
    """Mesh-group key for ``param``: its mesh-dim names joined, else ``"default"``.

    If one parameter belongs to multiple meshes, use a flattened mesh name
    by concatenating all the mesh-dim names together.  ``mesh_dim_names``
    is ``tuple[str, ...] | None`` on DeviceMesh — fall back to ``default``
    when names weren't assigned.  Plain (non-DTensor) params also map to
    ``"default"``.
    """
    if hasattr(param, "device_mesh"):
        names = param.device_mesh.mesh_dim_names
        return "-".join(names) if names else "default"
    return "default"


def _group_params_by_mesh(parameters: list[torch.Tensor]) -> dict[str, list[torch.Tensor]]:
    """Group the parameters by their device meshes.

    A parameter's mesh assignment is fixed once the model is built, so hot-path
    callers are expected to build this mapping once and reuse it rather than
    re-deriving mesh keys every optimizer step.
    """
    parameters_by_mesh: dict[str, list[torch.Tensor]] = defaultdict(list)
    for param in parameters:
        parameters_by_mesh[_mesh_key(param)].append(param)
    return parameters_by_mesh


@torch.no_grad()
def _mesh_group_norm(grads: list[torch.Tensor], norm_type: float, foreach: bool | None) -> torch.Tensor:
    """Norm of one mesh group's gradients, reduced over the mesh dimensions they are sharded across.

    Each rank takes the norm of its local shards and the per-rank values are combined with one all-reduce per
    sharded mesh dimension: summed ``norm ** p`` for a finite ``norm_type``, the maximum for ``inf``. A mesh
    dimension a gradient is replicated along holds the same values on every rank, so it is not reduced, which is
    what ``DTensor.full_tensor()`` on the norm of ``torch.nn.utils.get_total_norm`` does as well. Reducing the
    local shards directly skips that path's per-gradient DTensor dispatch and its ``.item()`` check, which cost
    tens of milliseconds of host time per step for a model with a few thousand gradients.

    Every rank of a sharded mesh dimension must pass gradients for the same parameters, in the same order (as
    FSDP2's gradient reduce-scatter already requires): each (mesh, sharded dims, device, dtype) key issues its own
    all-reduces, so ranks with different keys would issue different collectives.

    Returns:
        A 0-dim fp32 tensor, the same on every rank of the group's mesh.
    """
    # Local shards keyed by (mesh, sharded mesh dims, device, dtype): ``_foreach_norm`` takes one device and dtype
    # per call, and the shards of one key are reduced over the same process groups.
    shards: dict[tuple[DeviceMesh | None, tuple[int, ...], torch.device, torch.dtype], list[torch.Tensor]] = (
        defaultdict(list)
    )
    for grad in grads:
        if isinstance(grad, DTensor):
            sharded_dims = []
            for dim, placement in enumerate(grad.placements):
                if placement.is_shard():
                    sharded_dims.append(dim)
                elif placement.is_partial():
                    raise ValueError(
                        f"gradient with placements {grad.placements} is partial; its local shards do not add up "
                        "to its norm, so it has to be reduced before clipping."
                    )
            local = grad.to_local()  # under no_grad, a view of the local shard without autograd bookkeeping
            shards[(grad.device_mesh, tuple(sharded_dims), local.device, local.dtype)].append(local)
        else:
            shards[(None, (), grad.device, grad.dtype)].append(grad)

    is_inf = math.isinf(norm_type)
    group_value: torch.Tensor | None = None  # [] fp32: max of norms (inf) or sum of norm ** p
    for (device_mesh, sharded_dims, device, _), local_grads in shards.items():
        # FSDP2 leaves empty local shards on some ranks; they add nothing to the norm, and the inf-norm of an empty
        # tensor is undefined. A rank whose shards of this key are all empty still joins the all-reduces below with
        # a zero, so every rank issues the same collectives.
        local_grads = [g for g in local_grads if g.numel() > 0]
        if not local_grads:
            value = torch.zeros((), device=device, dtype=torch.float32)
        else:
            if foreach is False:
                norms = [torch.linalg.vector_norm(g, norm_type) for g in local_grads]
            else:
                norms = list(torch._foreach_norm(local_grads, norm_type))
            value = torch.linalg.vector_norm(torch.stack(norms).float(), norm_type)  # [] fp32 local norm
        if not is_inf:
            value = value.pow(norm_type)
        for dim in sharded_dims:
            assert device_mesh is not None, "only DTensor shards have sharded mesh dimensions"
            dist.all_reduce(
                value,
                op=dist.ReduceOp.MAX if is_inf else dist.ReduceOp.SUM,
                group=device_mesh.get_group(dim),
            )
        if group_value is None:
            group_value = value
        else:
            group_value = torch.maximum(group_value, value) if is_inf else group_value + value
    assert group_value is not None, "a mesh group holds at least one gradient"
    return group_value if is_inf else group_value.pow(1.0 / norm_type)


@torch.no_grad()
def _total_norm_by_mesh(
    parameters_by_mesh: dict[str, list[torch.Tensor]],
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
    foreach: bool | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute one global grad norm across pre-grouped mesh buckets.

    Gradient norm clipping requires computing the gradient norm over the entire model.
    `torch.nn.utils.clip_grad_norm_` only computes gradient norm along DP/FSDP/TP dimensions.
    We need to manually reduce the gradient norm across PP stages.
    See https://github.com/pytorch/torchtitan/issues/596 for details.

    A scalar norm is computed per mesh group from the local gradient shards, reduced over the mesh
    dimensions the gradients are sharded across (see ``_mesh_group_norm``), and the per-mesh scalars are
    combined into one global norm.

    Every parameter in every group must have a gradient; callers are expected to
    pre-filter, as :meth:`GradClip.on_before_optimizer_step` does when it builds
    the groups.

    ``parameters_by_mesh`` must be non-empty. Zero parameters have no meaningful
    norm, and the caller that can hit that (a no-grad / all-frozen step) wants to
    skip clipping entirely rather than rescale by some placeholder, so it is
    rejected here instead of being given one.

    Returns:
        ``(total_norm, per_mesh_norms)`` where ``total_norm`` is the global
        scalar fp32 norm, and ``per_mesh_norms`` maps each mesh-dim-names key
        (or ``"default"`` for plain params) to its per-mesh norm.
    """
    if not parameters_by_mesh:
        raise ValueError(
            "_total_norm_by_mesh received no mesh groups; a step with no gradients has no global "
            "norm to compute, and the caller should skip clipping instead."
        )

    # Compute the norm for each mesh group
    per_mesh_norms: dict[str, torch.Tensor] = {}
    per_mesh_norm_list = []
    for mesh, params in parameters_by_mesh.items():
        grads = [p.grad for p in params if p.grad is not None]
        if len(grads) != len(params):
            raise ValueError(
                f"mesh group {mesh!r} has parameters without a gradient; filter them out before computing the norm."
            )
        mesh_norm = _mesh_group_norm(grads, norm_type, foreach)

        # Expose the (rank-replicated) per-mesh scalar for diagnostic logging.
        per_mesh_norms[mesh] = mesh_norm
        per_mesh_norm_list.append(mesh_norm)

    # Compute the total norm among all meshes. ``_mesh_group_norm`` always reduces
    # to 0-dim, so stack (rather than cat) turns the per-mesh scalars into the 1-D
    # tensor to reduce over without reshaping any of them first.
    if len(per_mesh_norm_list) > 1:
        per_mesh_norm_tensor = torch.stack(per_mesh_norm_list)
        if math.isinf(norm_type):
            total_norm = torch.max(per_mesh_norm_tensor)
        else:
            # In place on the freshly stacked copy, so per_mesh_norms is unaffected.
            per_mesh_norm_tensor **= norm_type
            total_norm = torch.sum(per_mesh_norm_tensor)
            total_norm **= 1.0 / norm_type
    else:
        # A single mesh group's scalar — ``_mesh_group_norm`` always returns 0-dim — IS the
        # global norm; skip the pow/sum/pow round trip. This is VFM's current
        # FSDP-only path.
        total_norm = per_mesh_norm_list[0]

    if error_if_nonfinite and not torch.isfinite(total_norm):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, "
            "so it cannot be clipped. To disable this error and scale the gradients by the "
            "non-finite norm anyway, set `error_if_nonfinite=False`"
        )

    return total_norm, per_mesh_norms


@torch.no_grad()
def _clip_grads_with_global_norm(
    parameters_by_mesh: dict[str, list[torch.Tensor]],
    max_norm: float,
    total_norm: torch.Tensor,
    foreach: bool | None = None,
) -> None:
    """Do the clipping: scale every gradient in place by ``min(1, max_norm / total_norm)``.

    This is where gradients are actually modified. ``total_norm`` is the norm the
    caller already measured, not one recomputed here, and the clip is conditional
    in the usual way — torch clamps the coefficient at 1.0, so a step whose norm
    is already within ``max_norm`` comes out untouched.
    """
    for params in parameters_by_mesh.values():
        torch.nn.utils.clip_grads_with_norm_(params, max_norm, total_norm, foreach)


class GradClip(Callback):
    """Unified gradient-clipping callback for both VFM (diffusion) and VLM training.

    Params are grouped by their ``device_mesh`` (using mesh-dim-names as the
    key) once and cached; each step ``_total_norm_by_mesh`` computes a scalar
    L2 norm per mesh group (from the local shards of DTensor gradients, all-reduced
    over the mesh dims they are sharded along) and combines the per-mesh scalars into ONE global norm via
    ``sqrt(sum(per_mesh_norm**2))``, then ``_clip_grads_with_global_norm``
    scales the gradients by ``min(1, clip_norm / global_norm)``, passing every
    mesh group that same global scalar — a SINGLE GLOBAL rescale across every
    parameter.

    This is necessary for correctness when parameters live on multiple device
    meshes (e.g. dense FSDP-shard + EP-shard MoE experts): clipping each
    mesh independently with stock ``torch.nn.utils.clip_grad_norm_`` would
    assign a different rescale factor per mesh and distort the relative
    magnitudes of dense vs MoE updates. Under VFM's current FSDP-only
    setup the math reduces to a single mesh group and is identical to
    stock ``clip_grad_norm_``; this implementation is forward-correct
    once EP is enabled.

    For diagnostics, the callback ALSO records pre-clip per-mesh sub-norms
    alongside the actual global norm. When ``track_per_modality=True`` (VFM),
    samples are bucketed by image/video via ``model.is_image_batch(data_batch)``,
    producing wandb keys ``clip_grad_norm/{image|video}/{mesh_key}`` plus a
    ``.../global`` synthetic key carrying the actual rescale norm. When False
    (VLM), keys are ``clip_grad_norm/{mesh_key}`` plus ``clip_grad_norm/global``.

    Param-source semantics:
      * ``track_per_modality=True`` (VFM): caller passes the ``PipelineBase``;
        only ``model.net.parameters()`` is iterated, matching legacy VFM
        behavior (the optimizer is built from ``self.net``).
      * ``track_per_modality=False`` (VLM): caller passes a single
        ``PipelineBase`` or a list of model parts; ``parameters()`` is
        iterated and filtered by grad-presence.

    Args:
      clip_norm: max norm to clip to.
      force_finite: if True, NaN/Inf in any grad is zeroed in-place and the
        norm re-measured, on the steps where the computed norm comes back
        non-finite (which is exactly the steps where some grad entry is).
      error_if_nonfinite: if True, raise before clipping or optimizer update
        whenever the global gradient norm is NaN/Inf. Takes precedence over
        ``force_finite``.
      release_cuda_cache_before_first_step: release unused allocator blocks once after the first backward,
        before NCCL may lazily allocate the clipping communicator. Live tensors and clipping math are unchanged.
      track_per_modality: if True, route stats into image/video buckets via
        ``model.is_image_batch(data_batch)``. If False, accumulate into a
        single un-bucketed log group.
    """

    def __init__(
        self,
        clip_norm: float = 1.0,
        force_finite: bool = True,
        error_if_nonfinite: bool = False,
        track_per_modality: bool = False,
        release_cuda_cache_before_first_step: bool = False,
    ) -> None:
        self.clip_norm = clip_norm
        self.force_finite = force_finite
        self.error_if_nonfinite = error_if_nonfinite
        self.track_per_modality = track_per_modality
        self.release_cuda_cache_before_first_step: bool = release_cuda_cache_before_first_step
        self._first_step_cache_released: bool = False

        # Outer key: modality bucket name. For VLM we use a single bucket "" so
        # wandb keys are short (`clip_grad_norm/{mesh}`); for VFM the bucket is
        # "image" or "video" (`clip_grad_norm/image/{mesh}`).
        # Inner key: mesh string, plus the synthetic "global" key for the
        # actual global norm used for the rescale.
        self._states: dict[str, dict[str, _MagnitudeRecord]] = defaultdict(lambda: defaultdict(_MagnitudeRecord))
        self._state_key: str = ""

        # The model parts the cache was built from, paired with the mesh grouping
        # of every one of their parameters; filled on the first optimizer step and
        # reused afterwards (see ``_mesh_groups``). Both the module tree walk and
        # the mesh-key derivation are pure-Python and O(#params); rebuilding them
        # every step put a few thousand Python frames on the critical path.
        self._cached_mesh_groups: tuple[list[torch.nn.Module], dict[str, list[torch.Tensor]]] | None = None

    def _mesh_groups(self, model_parts: list[torch.nn.Module]) -> dict[str, list[torch.Tensor]]:
        """Mesh-grouped parameters for ``model_parts``, walking the tree only once.

        ``Module.parameters()`` is a recursive generator over the whole module
        tree, so calling it per step is expensive for a large model — and most of
        that tree is frozen here anyway (``_build_params_with_metadata`` clears
        ``requires_grad`` for everything outside ``keys_to_select``). Parameter
        identity and mesh membership are both fixed once the model is built, so
        the walk and the grouping are cached; only the per-step
        ``grad is not None`` filter in ``on_before_optimizer_step`` stays dynamic,
        because which params receive a gradient can vary by batch (e.g. image vs
        video, audio vs no audio).

        One callback instance is expected to serve one model for the life of a
        run. Silently re-serving a cache built from some other model would clip
        the wrong parameter set, so the parts are held and identity-checked
        rather than compared by ``id()``, which is only unique among live
        objects. Note that this cannot catch parameters being replaced *inside*
        an unchanged module (progressive unfreezing, a LoRA merge, any
        reparametrization); such a caller has to invalidate the cache itself.
        """
        if self._cached_mesh_groups is None:
            params = [p for part in model_parts for p in part.parameters()]
            self._cached_mesh_groups = (model_parts, _group_params_by_mesh(params))

        cached_parts, mesh_groups = self._cached_mesh_groups
        if len(cached_parts) != len(model_parts) or any(
            cached is not part for cached, part in zip(cached_parts, model_parts, strict=True)
        ):
            raise RuntimeError(
                f"{type(self).__name__} was called with different model parts than the ones its parameter "
                "cache was built from; one callback instance must serve one model."
            )
        return mesh_groups

    def on_training_step_start(
        self,
        model: torch.nn.Module,
        data_batch: dict[str, torch.Tensor],
        iteration: int = 0,
    ) -> None:
        if not self.track_per_modality:
            return
        self._state_key = "image" if model.is_image_batch(data_batch) else "video"

    def on_before_optimizer_step(
        self,
        model: torch.nn.Module | list[torch.nn.Module],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        grad_scaler: torch.amp.GradScaler,
        iteration: int = 0,
    ) -> None:
        del optimizer, scheduler, grad_scaler

        # 1. Resolve which parameters to clip.
        if self.track_per_modality:
            # VFM: only clip `.net` params, matching legacy semantics + the
            # optimizer's actual param set.
            assert not isinstance(model, list), "track_per_modality=True expects a single PipelineBase, not a list"
            model_parts = [model.net]
        else:
            # VLM: frozen vlm/trainer/sft_trainer_cosmos_rl.py types
            # model_parts as list[PipelineBase] (FSDP + PP, no DDP).
            model_parts = model if isinstance(model, list) else [model]

        # 2. Collect params with grads, per mesh group. The grouping itself is
        #    cached; only the grad-presence filter is redone each step.
        grouped_params: dict[str, list[torch.Tensor]] = {}
        for mesh, params in self._mesh_groups(model_parts).items():
            with_grad = [p for p in params if p.grad is not None]
            if with_grad:
                grouped_params[mesh] = with_grad

        # 3. No-grad / all-frozen step → skip. There is nothing to clip, and
        #    ``_total_norm_by_mesh`` rejects an empty grouping rather than
        #    inventing a norm.
        if not grouped_params:
            return

        if self.release_cuda_cache_before_first_step and not self._first_step_cache_released:
            # NCCL allocates outside PyTorch's caching allocator. The first long-context backward can leave
            # almost all free device memory in that cache before clipping initializes its communicator.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._first_step_cache_released = True

        # 4. Compute per-mesh L2 norms (from the local DTensor shards, all-reduced
        #    over their sharded mesh dims) and combine them into the single global norm that will
        #    rescale every mesh group.
        global_norm, per_mesh_norms = _total_norm_by_mesh(
            grouped_params,
            error_if_nonfinite=self.error_if_nonfinite,
            foreach=True,
        )

        # 5. Optionally zero NaN/Inf in grads, but only when the norm says
        #    there is something to zero: any non-finite grad entry makes the
        #    global norm non-finite, so this is exact, and it keeps the common
        #    (finite) step from issuing one eager ``nan_to_num`` per gradient
        #    tensor. The finiteness test syncs on a scalar; that is affordable
        #    here because SkipNaNStep already all-reduces and ``.item()``s a
        #    flag immediately before this callback, so the device is drained
        #    either way. Drop SkipNaNStep and this becomes the step's first
        #    sync point.
        if self.force_finite and not bool(torch.isfinite(global_norm)):
            _fused_nan_to_num([p.grad for params in grouped_params.values() for p in params])
            # Re-measure so both the rescale and the logged diagnostics reflect
            # the sanitized grads, matching the pre-sanitize-always behavior.
            global_norm, per_mesh_norms = _total_norm_by_mesh(
                grouped_params,
                error_if_nonfinite=False,
                foreach=True,
            )

        # 6. Clip: scale every grad by min(1, clip_norm / global_norm), one factor
        #    for the whole model.
        _clip_grads_with_global_norm(grouped_params, self.clip_norm, global_norm, foreach=True)

        if not isinstance(model, list):
            raw_model = getattr(getattr(model, "model", None), "model", model)
            maybe_dump_post_clip(raw_model, global_norm, self.clip_norm, iteration, tag="native")

        # 7. Record diagnostic stats: pre-clip per-mesh sub-norms plus the
        #    actual global rescale norm.
        cur_state = self._states[self._state_key]
        for mesh_str, mesh_norm in per_mesh_norms.items():
            cur_state[mesh_str].update(mesh_norm)
        cur_state["global"].update(global_norm)

        # 8. Log after the optimizer-step counter advances, in
        #    ``on_training_step_end``.

    def on_training_step_end(
        self,
        model: torch.nn.Module | list[torch.nn.Module],
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        """Log the stats accumulated by ``on_before_optimizer_step`` every logging_iter."""
        del model, data_batch, output_batch, loss

        if iteration % self.config.trainer.logging_iter != 0:
            return
        # The reset is intentionally *outside* the ``wandb.run`` gate:
        # ``_MagnitudeRecord.get_stat`` is the consumer that flushes the
        # windowed accumulator, so coupling it to wandb being live would let
        # stats accumulate unboundedly whenever wandb is disabled (smoke tests,
        # ``job.wandb_mode=disabled``, wandb init failure) and would back-fill
        # any later wandb enablement with the entire pre-enable history.
        log_dict: dict[str, float | int] = {"iteration": iteration}
        for modality, state in self._states.items():
            for mesh_str, record in state.items():
                avg = record.get_stat()
                if self.track_per_modality:
                    key = f"clip_grad_norm/{modality}/{mesh_str}"
                else:
                    key = f"clip_grad_norm/{mesh_str}"
                log_dict[key] = avg
                if mesh_str == "global":
                    log.info(f"{key}: {avg:.5f} (iteration {iteration})")
        if wandb is not None and wandb.run:
            wandb.log(log_dict, step=iteration)
