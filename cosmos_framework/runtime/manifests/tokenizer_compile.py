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

import functools  # noqa: I001 - preserve source import order and exact release-fence boundaries
import os
import time
from collections.abc import Callable, Mapping, Sequence
from typing import (
    Any,
    Literal,
)

import torch
import torch._inductor
import torch.distributed as dist
from cosmos_framework.data.generator.processors.data_utils import (
    IMAGE_RES_SIZE_INFO,
    VIDEO_RES_SIZE_INFO,
)
from cosmos_framework.data.generator.processors.image_resize import get_vision_data_resolution

from cosmos_framework.model.tokenizer.visual.dc_ae.dc_ae_v import (
    _restore_static_cache_slots,
    _select_temporal_tile_size,
)

from cosmos_framework.model.tokenizer.visual.wan_vae.aot import _ChunkEncodeForAOT
from cosmos_framework.model.tokenizer.visual.wan_vae.wan2pt2 import (
    WanVAE_,
    _AOTChunkKey,
    _random_encode_input,
)
from cosmos_framework.runtime.logging import log
from cosmos_framework.runtime.profiling.chunk_timing import median_cuda_seconds, time_across_ranks

# ---------------------------------------------------------------------------
# AOT compilation helpers
# ---------------------------------------------------------------------------

_ShapeInfo = tuple[int, int, int]  # (chunk_frames, H_patch, W_patch)


def _encode_temporal_window(wanvae_model: WanVAE_, height: int, width: int) -> int:
    """The post-prime chunk length ``WanVAE_.encode`` uses for a pixel ``height x width`` clip."""
    if isinstance(wanvae_model.temporal_window, Mapping):
        return wanvae_model.temporal_window[get_vision_data_resolution((height, width))]
    return wanvae_model.temporal_window


def _encode_chunk_variants(
    shapes: Sequence[_ShapeInfo],
    encode_exact_durations: Sequence[int] | None,
    *,
    image_only: bool = False,
) -> list[tuple[_AOTChunkKey, _ShapeInfo]]:
    """Every distinct chunk ``WanVAE_.encode`` can run for these shapes, with the shape it came from.

    Per shape: the 1-frame prime (``cache_t=0``), the first post-prime full chunk
    (``cache_t=1``), the steady-state full chunk (``cache_t=2``), and the remainder chunk of every
    duration in ``encode_exact_durations`` that does not divide evenly (every other duration pads
    to full chunks). Image-only warmup needs only the 1-frame prime.
    """
    variants: list[tuple[_AOTChunkKey, _ShapeInfo]] = []
    seen_keys: set[_AOTChunkKey] = set()
    for chunk_frames, H_patch, W_patch in shapes:
        for cache_t in (0,) if image_only else (0, 1, 2):
            t_chunk = 1 if cache_t == 0 else chunk_frames
            aot_key: _AOTChunkKey = (t_chunk, H_patch, W_patch, cache_t)

            # Different chunk windows can share prime, full, or remainder keys.
            if aot_key in seen_keys:
                continue
            seen_keys.add(aot_key)
            variants.append((aot_key, (chunk_frames, H_patch, W_patch)))

        for T in [] if image_only else sorted(encode_exact_durations or []):
            remaining = T - 1
            if remaining <= 0:
                continue
            remainder = remaining % chunk_frames
            if remainder == 0:
                continue
            n_full = remaining // chunk_frames
            cache_t = 1 if n_full == 0 else 2
            aot_key = (remainder, H_patch, W_patch, cache_t)

            if aot_key not in seen_keys:
                seen_keys.add(aot_key)
                variants.append((aot_key, (chunk_frames, H_patch, W_patch)))
    return variants


def _collect_warmup_shapes(
    tokenizer: "Wan2pt2Compile",
    warmup_resolutions: Sequence[str],
    aspect_ratio: str | None = None,
    warmup_shapes_hw: Sequence[tuple[int, int]] | None = None,
) -> list[_ShapeInfo]:
    """Return ``[(chunk_frames, H_patch, W_patch), ...]`` for all warmup shapes.

    Expands *warmup_resolutions* into concrete spatial shapes using
    ``VIDEO_RES_SIZE_INFO``, falling back to ``IMAGE_RES_SIZE_INFO`` for image-only
    tiers such as ``"1024_shortside"``.  Each resolution may have multiple aspect
    ratios (e.g. ``"16,9"``, ``"9,16"``, ``"1,1"``); optionally filtered
    to a single ratio via *aspect_ratio*.  ``chunk_frames`` is looked up
    from the tokenizer (scalar or per-resolution dict).  Spatial
    dimensions are halved to account for patchify (``patch_size=2``).
    Explicit pixel-space ``(height, width)`` shapes supplement the buckets
    independently of *aspect_ratio*, using the runtime resolution classifier
    to select their chunk size. Repeated shapes are compiled only once.
    A shape listed by several resolutions (``"768"`` and ``"1024_shortside"``
    both have 1024 x 1024) is returned once when its chunk window also matches.
    """
    all_shapes: list[_ShapeInfo] = []
    for res_key in warmup_resolutions:
        if res_key not in VIDEO_RES_SIZE_INFO and res_key not in IMAGE_RES_SIZE_INFO:
            raise ValueError(f"Resolution {res_key} not found in VIDEO_RES_SIZE_INFO or IMAGE_RES_SIZE_INFO")

        if isinstance(tokenizer.encode_chunk_frames, Mapping):
            if res_key not in tokenizer.encode_chunk_frames:
                raise ValueError(f"Resolution {res_key} not found in tokenizer.encode_chunk_frames")

        res_dict = VIDEO_RES_SIZE_INFO[res_key] if res_key in VIDEO_RES_SIZE_INFO else IMAGE_RES_SIZE_INFO[res_key]
        if aspect_ratio is not None:
            if aspect_ratio not in res_dict:
                raise ValueError(f"Aspect ratio {aspect_ratio} not found in resolution {res_key}")
            res_dict = {aspect_ratio: res_dict[aspect_ratio]}

        # ``VIDEO_RES_SIZE_INFO`` stores each bucket as ``(W, H)`` (e.g. the
        # landscape ``"4,3": (736, 544)``), so unpack width-first to match the
        # runtime encode key, which is derived from the actual ``(H, W)`` tensor.
        for W, H in res_dict.values():
            if isinstance(tokenizer.encode_chunk_frames, Mapping):
                chunk_frames = tokenizer.encode_chunk_frames[res_key]
            else:
                chunk_frames = tokenizer.encode_chunk_frames

            H_patch, W_patch = H // 2, W // 2
            all_shapes.append((chunk_frames, H_patch, W_patch))

    for height, width in warmup_shapes_hw or ():
        if any(not isinstance(dim, int) or dim <= 0 or dim % 16 != 0 for dim in (height, width)):
            raise ValueError(
                f"warmup_shapes_hw entry {(height, width)} must have positive integer dimensions divisible by 16"
            )
        if isinstance(tokenizer.encode_chunk_frames, Mapping):
            # Custom camera canvases use the same tier as the actual encode and
            # predicted_encode_seconds paths, even when absent from the bucket table.
            res_key = get_vision_data_resolution((height, width))
            if res_key not in tokenizer.encode_chunk_frames:
                raise ValueError(f"Resolution {res_key} not found in tokenizer.encode_chunk_frames")
            chunk_frames = tokenizer.encode_chunk_frames[res_key]
        else:
            chunk_frames = tokenizer.encode_chunk_frames
        all_shapes.append((chunk_frames, height // 2, width // 2))
    # Deduplicate matching windows and dimensions; variant generation deduplicates shared AOT keys.
    return list(dict.fromkeys(all_shapes))


def _synchronized_reset_dir(path: str, *, is_distributed: bool, rank: int, mode: Literal["delete", "recreate"]) -> None:
    """Delete (and optionally recreate) a directory in a distributed-safe way: barrier, rank-0 reset, barrier.

    The leading barrier ensures every rank has finished using ``path`` before rank 0
    removes it; the trailing barrier ensures no rank proceeds (e.g. recreates or writes
    into ``path``) until the deletion has completed. ``ignore_errors=True`` guarantees the
    delete never raises, so rank 0 always reaches the trailing barrier and cannot strand
    the other ranks.

    Args:
        mode: ``"delete"`` removes ``path``; ``"recreate"`` removes ``path`` and then
            recreates it as a fresh empty directory (before the trailing barrier), so every
            rank observes the empty directory once the call returns.
    """
    import shutil

    import torch.distributed as dist

    if is_distributed:
        dist.barrier()
    if rank == 0:
        shutil.rmtree(path, ignore_errors=True)
        if mode == "recreate":
            os.makedirs(path, exist_ok=True)
        log.info(f"{'Reset' if mode == 'recreate' else 'Removed'} directory: {path}")
    if is_distributed:
        dist.barrier()


class Wan2pt2Compile:
    @torch.no_grad()
    def compile_encode(
        self,
        warmup_resolutions: Sequence[str],
        output_dir: str,
        aspect_ratio: str | None = None,
        warmup_shapes_hw: Sequence[tuple[int, int]] | None = None,
        image_only: bool = False,
        # ignores torch compile args
        **kwargs: object,
    ) -> None:
        """AOT-compile the tokenizer's chunk-level encode for every resolution.

        Compiles ``WanVAE_._encode_chunk_impl`` for each
        ``(resolution, aspect_ratio, cache_t)`` variant, producing ``.pt2``
        packages that are loaded on all ranks for zero-overhead dispatch
        during training.

        **Variant enumeration** — for each resolution, three standard
        ``cache_t`` variants (prime, post-prime, steady-state) are compiled.
        When ``encode_exact_durations`` is configured, additional remainder
        variants are appended.

        **Distribution** — individual variants are assigned round-robin
        across ranks.  Reference caches are built lazily.

        **Shared weights** — packages are compiled with
        ``package_constants_in_so=False``.  After loading, each runner
        receives the same encoder weights via
        ``load_constants(user_managed=True)``.

        Compiled functions are installed as ``self.model.model._aot_chunk_fns``
        for dispatch by ``_run_chunk`` inside ``WanVAE_.encode``.

        **Benchmarking** — once every rank has loaded and validated every variant, each
        variant is timed by :meth:`_benchmark_encode_shapes`, which runs a chunk
        exactly as ``_run_encode_chunk`` dispatches it at training time -- here, through the
        loaded package -- so the measured time is the real per-chunk cost, not a proxy for it.
        The per-key MAX across ranks is kept as the canonical table (mirrors
        ``cost_model.benchmark``'s own MAX-across-ranks convention for step time: the slowest
        rank's number is the one a load-balancing decision has to respect). The result is
        installed as ``self.model.model._encode_chunk_times`` and consumed by
        :meth:`predicted_encode_seconds`.

        Args:
            warmup_resolutions: Resolution keys (e.g. ``["256", "480", "720"]``).
            output_dir: Root directory under which compiled ``.pt2`` packages
                are written (an ``aot_tokenizer/`` subdirectory will be
                created).  Typically the job's local output path
                (``config.job.path_local``).
            aspect_ratio: If given, only compile this single aspect ratio per
                resolution instead of all available ratios.
            warmup_shapes_hw: Additional pixel-space ``(height, width)`` shapes,
                such as custom camera canvases outside the standard resolution buckets.
            image_only: Compile and benchmark only cache_t=0, one-frame variants.
        """
        log.info(f"AOT chunk-level warmup for resolutions: {warmup_resolutions}", rank0_only=False)
        if warmup_shapes_hw:
            log.info(f"Additional AOT warmup pixel shapes (H, W): {warmup_shapes_hw}", rank0_only=False)
        start_time = time.time()

        save_dir = os.path.abspath(os.path.join(output_dir, "aot_tokenizer"))

        all_shapes = _collect_warmup_shapes(self, warmup_resolutions, aspect_ratio, warmup_shapes_hw)

        is_distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if is_distributed else 0
        world_size = dist.get_world_size() if is_distributed else 1

        wanvae = self.model  # WanVAE (plain class)
        wanvae_model = wanvae.model  # WanVAE_ (nn.Module)
        scale = wanvae.scale  # (mean, 1/std)

        # Clear any packages left behind by a previous (possibly failed/interrupted) run and
        # recreate a fresh directory, so every call starts clean and every variant is rebuilt:
        # a package built for a different model, tokenizer config, or torch/AOTInductor
        # version can fail on load or dispatch, or -- if it happens to match this run's
        # export shape while differing underneath -- pass the correctness gate below by
        # chance for its probed shape and still miscompile at another.
        _synchronized_reset_dir(save_dir, is_distributed=is_distributed, rank=rank, mode="recreate")
        if rank == 0:
            log.info(f"Saving AOT compiled packages to {save_dir}")

        # -- Helper functions --------------------------------------------------

        def _rand_cache(cache: list[torch.Tensor | None]) -> list[torch.Tensor | None]:
            return [torch.rand_like(c) if c is not None else None for c in cache]

        def _compile_variant(
            wrapper: _ChunkEncodeForAOT,
            aot_key: _AOTChunkKey,
            ref_cache: list[torch.Tensor | None],
        ) -> str | None:
            """Export + compile one variant, returning the .pt2 path or None."""
            t_chunk, H_patch, W_patch, cache_t = aot_key
            pkg_name = f"chunk_ct{cache_t}_{t_chunk}f_{H_patch}x{W_patch}.pt2"
            pkg_path = os.path.join(save_dir, pkg_name)

            t0 = time.time()
            try:
                exported = torch.export.export(
                    wrapper,
                    (_random_encode_input(t_chunk, H_patch, W_patch), _rand_cache(ref_cache)),
                    strict=False,
                )
                torch._inductor.aoti_compile_and_package(
                    exported,
                    package_path=pkg_path,
                    inductor_configs={"aot_inductor.package_constants_in_so": False},
                )
                log.info(
                    f"Rank {rank}: AOT compiled cache_t={cache_t} "
                    f"{t_chunk}f {H_patch}x{W_patch} in {time.time() - t0:.1f}s",
                    rank0_only=False,
                )
                return pkg_path
            except Exception as e:
                log.warning(
                    f"Rank {rank}: AOT compile failed for cache_t={cache_t} {t_chunk}f {H_patch}x{W_patch}: {e}",
                    rank0_only=False,
                )
                return None

        # -- Enumerate all variant keys and distribute across ranks ------------

        all_variant_keys = _encode_chunk_variants(all_shapes, self.encode_exact_durations, image_only=image_only)
        my_variant_keys = [v for i, v in enumerate(all_variant_keys) if i % world_size == rank]
        log.info(
            f"Rank {rank}: assigned {len(my_variant_keys)}/{len(all_variant_keys)} variants (world_size={world_size})",
            rank0_only=False,
        )

        # -- Build probe caches up front (shared by compile + validation) ------
        # A "probe cache" is a valid eager ``feat_cache`` with a given temporal
        # extent (``cache_t``). It is needed in two places: (1) as the example
        # ``feat_cache`` fed to ``torch.export`` when compiling a variant, and
        # (2) as the eager reference cache for the post-load correctness gate.
        # Every rank validates every gathered variant, so probe caches for *all*
        # warmup shapes are needed on every rank regardless of which shapes this
        # rank compiled. We therefore build them all once here: a single source of
        # truth for the eager cache layout, and no redundant second eager pass like
        # the old ``_build_probe_cache`` did.
        #
        # The cache shape depends only on ``(H_patch, W_patch, cache_t)`` and never
        # on the chunk length used to produce it, so we key on the spatial dims and
        # always build with the cheap 1-/2-frame inputs.

        wrapper = _ChunkEncodeForAOT(wanvae_model, scale[0], scale[1])
        wrapper.eval()

        # Deduplicate to unique spatial shapes (a resolution's chunk_frames doesn't
        # affect the cache shape), preserving first-seen order for deterministic builds.
        unique_spatial_shapes = dict.fromkeys((H_patch, W_patch) for _chunk_frames, H_patch, W_patch in all_shapes)
        probe_cache_map: dict[tuple[int, int], dict[int, list[torch.Tensor | None]]] = {
            spatial_key: wanvae_model._encode_probe_caches(*spatial_key, scale, image_only=image_only)
            for spatial_key in unique_spatial_shapes
        }

        my_pkg_paths: dict[_AOTChunkKey, str] = {}
        for aot_key, shape_info in my_variant_keys:
            _chunk_frames, H_patch, W_patch = shape_info
            cache_t = aot_key[3]
            ref_cache = probe_cache_map[(H_patch, W_patch)][cache_t]
            pkg_path = _compile_variant(wrapper, aot_key, ref_cache)
            if pkg_path is not None:
                my_pkg_paths[aot_key] = pkg_path

        # -- Gather .pt2 paths from every rank so all ranks can load all variants.
        if is_distributed:
            gathered: list[dict[_AOTChunkKey, str] | None] = [None] * world_size
            dist.all_gather_object(gathered, my_pkg_paths)
            pkg_paths: dict[_AOTChunkKey, str] = {}
            for rank_paths in gathered:
                if rank_paths:
                    pkg_paths.update(rank_paths)
            dist.barrier()
        else:
            pkg_paths = my_pkg_paths

        # -- Load every .pt2 package and bind to the existing encoder weights. --
        device_index = torch.cuda.current_device()
        state_dict = wrapper.state_dict()

        def _variant_matches_eager(fn: Callable, key: _AOTChunkKey) -> bool:
            """Return whether a compiled variant reproduces eager _encode_chunk_impl.

            Some torch/AOTInductor versions silently miscompile specific shapes. This must
            check BOTH the latent output AND the returned feat_cache, because the two failure
            modes observed on the 12-frame 360x640 chunk differ by version:
              - torch 2.12 corrupts the latent outright (~80% of elements wrong).
              - torch 2.9 produces a correct latent but a wrong returned cache slot, which
                silently corrupts the *next* chunk once it is threaded back in.
            A latent-only check would keep the 2.9-miscompiled variant and still corrupt
            downstream chunks. Layout is normalized to channels-last exactly as
            ``_run_chunk`` does at dispatch time.
            """
            t_chunk, H_patch, W_patch, cache_t = key
            x_probe = _random_encode_input(t_chunk, H_patch, W_patch)  # [1,12,T,H_patch,W_patch]
            # Reuse the probe cache built up front. The comprehension copies the list
            # and re-canonicalizes layout so the channels-last normalization never
            # mutates the shared entry.
            probe_cache = [
                c.contiguous(memory_format=torch.channels_last_3d) if c is not None else None
                for c in probe_cache_map[(H_patch, W_patch)][cache_t]
            ]

            eager_out, eager_cache = wanvae_model._encode_chunk_impl(x_probe, list(probe_cache), scale)
            aot_out, aot_cache = fn(x_probe, list(probe_cache))

            # (name, aot_tensor, eager_tensor) for the latent and every non-None cache slot.
            to_check: list[tuple[str, torch.Tensor | None, torch.Tensor | None]] = [("latent", aot_out, eager_out)]
            if len(aot_cache) != len(eager_cache):
                log.warning(
                    f"Rank {rank}: AOT variant {key} returned {len(aot_cache)} cache slots, "
                    f"eager returned {len(eager_cache)}; falling back to eager for this shape.",
                    rank0_only=False,
                )
                return False
            for i, (aot_c, eager_c) in enumerate(zip(aot_cache, eager_cache)):
                if eager_c is None and aot_c is None:
                    continue
                to_check.append((f"cache[{i}]", aot_c, eager_c))

            for name, aot_t, eager_t in to_check:
                if (
                    aot_t is None
                    or eager_t is None
                    or not torch.allclose(aot_t.float(), eager_t.float(), rtol=1e-3, atol=0.2)
                ):
                    if aot_t is not None and eager_t is not None:
                        abs_diff = (aot_t.float() - eager_t.float()).abs()
                        max_abs = abs_diff.max().item()
                        # Per-element relative difference (|aot - eager| / |eager|), then the
                        # max over elements. Guard against div-by-zero on zero-valued eager
                        # elements; those elements are only compared via the abs term.
                        eager_abs = eager_t.float().abs()
                        rel_diff = torch.where(
                            eager_abs > 0,
                            abs_diff / eager_abs.clamp_min(1e-12),
                            torch.zeros_like(abs_diff),
                        )
                        max_rel = rel_diff.max().item()
                    else:
                        max_abs = float("nan")
                        max_rel = float("nan")
                    log.warning(
                        f"Rank {rank}: AOT variant {key} failed correctness check on {name} "
                        f"(max_abs_diff={max_abs:.3f}, max_rel_diff={max_rel:.3f}); "
                        f"falling back to eager for this shape.",
                        rank0_only=False,
                    )
                    return False
            return True

        loaded_fns: dict[_AOTChunkKey, Callable] = {}
        for key, pkg_path in pkg_paths.items():
            try:
                fn = torch._inductor.aoti_load_package(pkg_path, device_index=device_index)

                required_keys = set(fn.get_constant_fqns())
                constants_map = {k: v for k, v in state_dict.items() if k in required_keys}
                fn.load_constants(constants_map, check_full_update=True, user_managed=True)

                # Correctness gate: drop miscompiled variants so encode() falls back to eager
                # for those shapes rather than silently emitting garbage latents.
                if _variant_matches_eager(fn, key):
                    loaded_fns[key] = fn
            except Exception as e:
                log.warning(
                    f"Rank {rank}: failed to load {pkg_path}: {e}",
                    rank0_only=False,
                )

        wanvae_model._aot_chunk_fns = loaded_fns

        # -- Enable predicted-time benchmarking only as one coordinated group decision. ---
        # Per-rank load/correctness failures (see ``_variant_matches_eager`` above) can leave
        # ``loaded_fns`` short of ``pkg_paths`` differently on different ranks, while
        # ``_aot_chunk_fns`` (this rank's own usable set, used by the real encode path) stays
        # rank-local regardless. Reconciling that per key is unnecessary complexity: instead,
        # every rank checks the same all-or-nothing condition -- did THIS rank load and
        # validate every variant in the (already all-gathered, so identical everywhere)
        # ``pkg_paths`` -- then one cheap boolean all-gather (instead of reconciling per key)
        # is enough for every rank to agree whether ANY rank came up short, so the group
        # either keeps predicted times for every variant or none. Compiled chunks still run
        # AOT wherever loaded, even when the group ends up disabling load-balancing predictions.
        rank_complete = len(loaded_fns) == len(pkg_paths)
        if is_distributed:
            gathered_complete: list[bool] = [False] * world_size
            dist.all_gather_object(gathered_complete, rank_complete)
            all_complete = all(gathered_complete)
        else:
            all_complete = rank_complete

        # Release the memoized probe/reference caches now that both compilation and
        # validation are done; the loaded functions hold the model weights separately.
        probe_cache_map.clear()

        # Times measured before these packages were installed are eager ones.
        wanvae_model._encode_chunk_times = {}
        if all_complete:
            # Chunks now dispatch to their packages (a variant that failed to compile runs eager),
            # so this times what training will run.
            self._benchmark_encode_shapes(all_shapes, image_only=image_only)
        else:
            log.warning(
                f"Rank {rank}: not every rank loaded and validated every AOT chunk variant "
                f"({len(loaded_fns)}/{len(pkg_paths)} on this rank); disabling VAE load-balancing "
                "predictions for this tokenizer (compiled chunks still run AOT where available).",
                rank0_only=False,
            )
        if is_distributed:
            dist.barrier()

        log.info(
            f"Rank {rank}: AOT compiled {len(my_pkg_paths)}, "
            f"loaded {len(loaded_fns)}/{len(all_variant_keys)} chunk variants, "
            f"timed {len(wanvae_model._encode_chunk_times)}/{len(all_variant_keys)}, "
            f"time: {time.time() - start_time:.2f}s",
            rank0_only=False,
        )

        # Clean up .pt2 files so stale packages don't persist across restarts.
        _synchronized_reset_dir(save_dir, is_distributed=is_distributed, rank=rank, mode="delete")

        if not loaded_fns:
            raise RuntimeError("AOT compilation produced no loadable functions")

    @torch.no_grad()
    def _benchmark_encode_shapes(
        self,
        shapes: Sequence[_ShapeInfo],
        group: dist.ProcessGroup | None = None,
        *,
        image_only: bool = False,
    ) -> None:
        """Time the chunk variants of ``shapes`` missing from the table and add them to it.

        With ``image_only``, only the 1-frame prime is timed and no video probe caches are built,
        matching the variants ``compile_encode(image_only=True)`` compiles.
        """
        wanvae_model = self.model.model
        scale = self.model.scale
        pending: dict[tuple[int, int], list[_AOTChunkKey]] = {}
        for key, _shape in _encode_chunk_variants(shapes, self.encode_exact_durations, image_only=image_only):
            if key not in wanvae_model._encode_chunk_times:
                pending.setdefault(key[1:3], []).append(key)
        if not pending:
            return

        def measure() -> dict[_AOTChunkKey, float]:
            measured: dict[_AOTChunkKey, float] = {}
            # One spatial shape's probe caches at a time: at 720p they are gigabytes.
            for (H_patch, W_patch), keys in pending.items():
                probe_caches = wanvae_model._encode_probe_caches(H_patch, W_patch, scale, image_only=image_only)
                for t_chunk, _, _, cache_t in keys:
                    measured[(t_chunk, H_patch, W_patch, cache_t)] = median_cuda_seconds(
                        functools.partial(
                            wanvae_model._run_encode_chunk,
                            _random_encode_input(t_chunk, H_patch, W_patch),  # [1,12,T_chunk,H_patch,W_patch]
                            probe_caches[cache_t],
                            scale,
                        )
                    )
                del probe_caches
            return measured

        wanvae_model._encode_chunk_times.update(time_across_ranks(measure, group))

    @property
    def encode_seconds_benchmarked(self) -> bool:
        """Whether :meth:`predicted_encode_seconds` can be called without raising.

        ``compile_encode`` (see the ``CompileTokenizer`` callback) typically runs a few
        steps into training, not at step 0, so a caller that wants to use
        ``predicted_encode_seconds`` from the very first step (e.g. VAE load balancing in
        ``OmniMoTModel._offloaded_vae_encode``) needs a way to tell "not benchmarked yet"
        from "benchmarked, but this specific shape is missing" -- the latter still raises,
        deliberately, since silently guessing defeats the point of an exact predictor.
        """
        return bool(self.model.model._encode_chunk_times)

    def predicted_encode_seconds(self, num_pixel_frames: int, height: int, width: int) -> float:
        """Exact predicted VAE-encode time for one sample, from :meth:`compile_encode`'s timing table.

        Mirrors ``WanVAE_.encode``'s own chunk decomposition exactly (same padding decision,
        same remainder handling), then sums the benchmarked cost of the chunks a real
        ``encode()`` call on this shape would actually run: the 1-frame prime chunk
        (``cache_t=0``), the first post-prime full-size chunk (``cache_t=1``) if there is one,
        every subsequent full-size steady-state chunk (``cache_t=2``), and a final remainder
        chunk if the clip doesn't divide evenly and wasn't padded. This is a sum of MEASURED
        per-chunk times (see :meth:`_benchmark_encode_shapes`), not a fitted model -- there is no
        residual error to speak of, only whatever noise the underlying CUDA-event
        measurements carried.

        Args:
            num_pixel_frames: Pixel-space frame count (``1`` for an image).
            height: Padded pixel canvas height (before the 2x2-patchify this VAE applies
                internally -- the same ``height`` :class:`SampleSpec.pixel_shape` reports).
            width: Padded pixel canvas width, same convention as ``height``.

        Returns:
            Predicted wall-clock seconds for one ``encode()`` call on this shape.

        Raises:
            RuntimeError: If :meth:`compile_encode` has not populated the timing table
                (no benchmarked table), or if this shape needs a chunk variant not benchmarked --
                deliberately not a silent fallback, since the whole point of this method is
                to be exact rather than to guess.
        """
        wanvae_model = self.model.model
        chunk_times: dict[_AOTChunkKey, float] = wanvae_model._encode_chunk_times
        if not chunk_times:
            raise RuntimeError(
                "predicted_encode_seconds requires compile_encode() to have been called "
                "first (no benchmarked _encode_chunk_times table is installed)."
            )

        temporal_window = _encode_temporal_window(wanvae_model, height, width)

        assert num_pixel_frames == 1 or (num_pixel_frames - 1) % 4 == 0, (
            f"num_pixel_frames must be 1 or 4n+1, got {num_pixel_frames}"
        )
        assert height % 2 == 0 and width % 2 == 0, f"height/width must be even for patchify, got {height}x{width}"
        H_patch, W_patch = height // 2, width // 2

        def lookup(key: _AOTChunkKey) -> float:
            seconds = chunk_times.get(key)
            if seconds is None:
                raise RuntimeError(
                    f"No benchmarked time for encode chunk shape {key} -- this size was not benchmarked "
                    "(compile_encode()'s warmup_resolutions)."
                )
            return seconds

        total = lookup((1, H_patch, W_patch, 0))  # prime chunk, always present

        T = num_pixel_frames

        # How many full-size post-prime chunks, and what's left over. Same split
        # WanVAE_.encode's own chunk loop produces once padding (below) is accounted for.
        n_full, remainder = divmod(T - 1, temporal_window)

        # Same should_pad decision WanVAE_.encode makes: every length pads to a full
        # temporal_window boundary except a duration pinned via encode_exact_durations,
        # which runs unpadded at its true (possibly remainder-sized) length -- see
        # WanVAE_.encode's docstring. Padding rounds the partial chunk up to a full one,
        # so there are only two shapes to ever look up below: a full-size chunk (padded
        # case), or the exact remainder (pinned-duration case).
        if remainder > 0 and T not in (wanvae_model._encode_exact_durations or set()):
            n_full += 1
            remainder = 0

        if n_full >= 1:
            total += lookup((temporal_window, H_patch, W_patch, 1))
            if n_full >= 2:
                total += (n_full - 1) * lookup((temporal_window, H_patch, W_patch, 2))
            if remainder > 0:
                total += lookup((remainder, H_patch, W_patch, 2))
        elif remainder > 0:
            # The lone remainder chunk follows the prime directly -- post-prime cache_t=1.
            total += lookup((remainder, H_patch, W_patch, 1))

        return total


def enable_taehv_decoder_compile(self) -> None:
    """Compile the cache-explicit steady-state Super decoder graph."""
    self._compiled_decode_chunk = torch.compile(
        self._decode_chunk,
        fullgraph=True,
        dynamic=False,
    )


# ---------------------------------------------------------------------------
# DC-AE 4x32x32 CUDA-graph compilation and warmup
# ---------------------------------------------------------------------------


def _get_warmup_spatial_shapes(
    warmup_resolutions: Sequence[str],
    aspect_ratio: str | None,
    spatial_alignment: int = 32,
) -> dict[str, dict[str, tuple[int, int]]]:
    """Return spatially aligned CUDA-graph shapes as ``(height, width)``."""
    if spatial_alignment <= 0:
        raise ValueError(f"spatial_alignment must be positive, got {spatial_alignment}")

    spatial_shapes: dict[str, dict[str, tuple[int, int]]] = {}
    for resolution in warmup_resolutions:
        resolution_sizes = VIDEO_RES_SIZE_INFO[resolution]
        if aspect_ratio is not None:
            if aspect_ratio not in resolution_sizes:
                raise ValueError(f"Aspect ratio {aspect_ratio} not found for resolution {resolution}")
            resolution_sizes = {aspect_ratio: resolution_sizes[aspect_ratio]}
        spatial_shapes[resolution] = {
            ratio: (
                ((height + spatial_alignment - 1) // spatial_alignment) * spatial_alignment,
                ((width + spatial_alignment - 1) // spatial_alignment) * spatial_alignment,
            )
            for ratio, (width, height) in resolution_sizes.items()
        }
    return spatial_shapes


class DCAE4x32x32Compile:
    def compile_encode_for_cudagraphs(
        self,
        *,
        mode: str | None = "reduce-overhead",
        fullgraph: bool = False,
        dynamic: bool = False,
        backend: str = "inductor",
    ) -> None:
        """Compile the dynamic non-CUDA-graph fallback encoder."""
        del dynamic
        self.model.clear_compiled_encoders()
        fallback_encoder = torch.compile(
            self.model.encoder,
            fullgraph=fullgraph,
            mode=None,
            dynamic=True,
            backend=backend,
        )
        self.model.set_fallback_compiled_encoder(fallback_encoder)
        self.is_compiled = True

    def _image_tile_size(self, encode_resolution: str) -> int | None:
        """Tile size a single image is encoded at, or None if there is no such tile.

        An image is one frame padded to ``num_pad_frames + 1``, which always fits in one
        tile and therefore runs without a feature cache. Only this one bucket gets a
        cacheless executable: in reality, every video clip spans several tiles and keeps its feature cache,
        so compiling the cacheless variant for the other buckets would capture CUDA
        graphs that never run.
        """
        if not self.model.may_skip_feature_cache():
            return None
        num_image_frames = 1 + self.model.cfg.num_pad_frames
        tile_size = self.encode_chunk_frames[encode_resolution]
        if num_image_frames > tile_size:
            return None
        return _select_temporal_tile_size(num_image_frames, tile_size, self.tile_buckets[encode_resolution])

    def _warmup_encoder(
        self,
        encoder: torch.nn.Module,
        encoder_shape: tuple[int, int, int, int, int],
        num_warmups: int = 2,
        *,
        with_feature_cache: bool = True,
    ) -> None:
        """Warm one exact-shape encoder executable without invoking the full VAE encode path.

        Whether a feature cache is passed changes what dynamo traces, so a shape that is
        encoded both as part of a longer clip and on its own needs warming both ways.
        """
        batch_size, channels, tile_size, height, width = encoder_shape
        tile = torch.randn(
            batch_size,
            channels,
            tile_size,
            height,
            width,
            device="cuda",
            dtype=torch.bfloat16,
        )  # [B,C,T,H,W]

        for _ in range(num_warmups):
            if with_feature_cache:
                # Take the cache from the model so the buffer addresses recorded into the
                # CUDA graph here are the same ones the encode path passes at runtime.
                feature_cache, static_slots = self.model.prepare_encoder_feature_cache(
                    batch_size=batch_size,
                    height=height,
                    width=width,
                    dtype=tile.dtype,
                    device=tile.device,
                )  # Per-layer [B,C,T,H,W]
                assert feature_cache is not None, "Cached warmup needs cfg.use_feature_cache"
            else:
                feature_cache, static_slots = None, None
            feat_idx = None if feature_cache is None else [0]
            warmup_tile = tile.clone()  # [B,C,T,H,W]
            encoded, _ = encoder(
                warmup_tile,
                feature_cache=feature_cache,
                feat_idx=feat_idx,
            )  # [B,C_latent,T_latent,H_latent,W_latent]
            if static_slots is not None:
                assert feature_cache is not None
                _restore_static_cache_slots(feature_cache, static_slots)
            del encoded

    @torch.inference_mode()
    def compile_encode(
        self,
        warmup_resolutions: Sequence[str],
        output_dir: str | None = None,
        aspect_ratio: str | None = None,
        backend: str | None = "inductor",
        mode: str | None = "reduce-overhead",
        fullgraph: bool = False,
        dynamic: bool = False,
    ) -> None:
        """Compile the encode function for the given resolutions."""
        if self.is_compiled:
            log.warning("Tokenizer is already compiled, skipping compilation.")
            return

        if backend is None:
            raise ValueError("backend must be provided")

        self.compile_encode_for_cudagraphs(mode=mode, fullgraph=fullgraph, dynamic=dynamic, backend=backend)

        # Run warmup resolutions. VIDEO_RES_SIZE_INFO stores (width, height), while
        # encoder tensors and compiled shape keys use (height, width).
        warmup_spatial_shapes = _get_warmup_spatial_shapes(
            warmup_resolutions,
            aspect_ratio,
            spatial_alignment=self._spatial_compression_factor,
        )

        self.resolutions = warmup_resolutions
        self.aspect_ratios = list(
            dict.fromkeys(ratio for resolution_shapes in warmup_spatial_shapes.values() for ratio in resolution_shapes)
        )

        # Size the feature cache pool for every shape before the first capture: growing it
        # later moves the buffer addresses that the CUDA graphs were recorded against.
        self.model.reserve_encoder_feature_cache(
            [
                (1, height, width)
                for resolution_shapes in warmup_spatial_shapes.values()
                for height, width in resolution_shapes.values()
            ],
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
        )

        for resolution in warmup_resolutions:
            for aspect_ratio, (height, width) in warmup_spatial_shapes[resolution].items():
                log.info(f"Warming up {resolution} {aspect_ratio}")
                encode_resolution = get_vision_data_resolution((height, width))
                tile_sizes = sorted(
                    {
                        self.encode_chunk_frames[encode_resolution],
                        *self.tile_buckets[encode_resolution],
                    }
                )
                image_tile_size = self._image_tile_size(encode_resolution)
                for tile_size in tile_sizes:
                    encoder_shape = (1, 3, tile_size, height, width)
                    # Clips spanning several tiles run the cached variant; only the image
                    # bucket additionally needs the cacheless one.
                    variants = [self.model.cfg.use_feature_cache]
                    if tile_size == image_tile_size:
                        variants.append(False)
                    for with_feature_cache in variants:
                        cudagraph_encoder = self.model.get_cudagraph_encoder(
                            encoder_shape, with_feature_cache=with_feature_cache
                        )
                        if cudagraph_encoder is None:
                            cudagraph_encoder = torch.compile(
                                self.model.encoder,
                                fullgraph=fullgraph,
                                mode=mode,
                                dynamic=False,
                                backend=backend,
                            )
                            self.model.set_cudagraph_encoder(
                                encoder_shape, cudagraph_encoder, with_feature_cache=with_feature_cache
                            )
                        self._warmup_encoder(cudagraph_encoder, encoder_shape, with_feature_cache=with_feature_cache)

    def _validate_warmup_spatial_shape(self, state: torch.Tensor) -> None:
        if self.resolutions is not None:
            allowed_spatial_shapes = _get_warmup_spatial_shapes(
                self.resolutions,
                aspect_ratio=None,
                spatial_alignment=self._spatial_compression_factor,
            )
            state_spatial_shape = (state.shape[3], state.shape[4])
            if not any(
                state_spatial_shape in resolution_shapes.values()
                for resolution_shapes in allowed_spatial_shapes.values()
            ):
                raise ValueError(f"State shape {state.shape[2:]} is not in {self.resolutions}")


def compile_uniae_encode_for_cudagraphs(
    self: Any,
    *,
    mode: str = "reduce-overhead",
    fullgraph: bool = False,
    dynamic: bool = False,
    backend: str = "inductor",
) -> None:
    compile_kwargs = dict(mode=mode, fullgraph=fullgraph, dynamic=dynamic, backend=backend)
    if backend == "cudagraphs":
        compile_kwargs.pop("mode", None)
    if backend == "cudagraphs" or compile_kwargs.get("mode", None) == "reduce-overhead":
        self.vae.dense_runtime.cg_compiled = True

    self.vae.dense_runtime._encode_chunk_core = torch.compile(
        self.vae.dense_runtime._encode_chunk_core, **compile_kwargs
    )
    self.is_compiled = True


def compile_uniae_encode(
    self: Any,
    warmup_resolutions: Sequence[str],
    output_dir: str | None = None,
    aspect_ratio: str | None = None,
    backend: str | None = "inductor",
    mode: str | None = "reduce-overhead",
    fullgraph: bool = False,
    dynamic: bool = False,
) -> None:
    if self.is_compiled:
        log.warning("Tokenizer is already compiled, skipping compilation.")
        return

    if backend is None:
        raise ValueError("backend must be provided")

    self.compile_encode_for_cudagraphs(mode=mode, fullgraph=fullgraph, dynamic=dynamic, backend=backend)
