# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""vLLM worker weight hooks, reached through ``/collective_rpc``.

The native IPC engine owns mapping and fencing. TP slice planning records native copy sources.
Reload scatters pre-transferred slices into qualified layers and passes full tensors to native
loaders elsewhere, retaining native repacking and storage restoration. Coverage reads loaded names
and the live namespace. Sleep receipts observe native completion, never the scheduler's paused
status. A separate hook reloads a frozen speculative draft from its own checkpoint after a
level-2 wake. RPC replies are JSON strings.

vLLM imports this module in every worker process before it builds the model runner, so an engine started
with ``suffix_first.ENVIRONMENT=1`` installs the suffix-first speculator here (``suffix_first.hook``), and one
started with ``tp_ranks.ENVIRONMENT`` has its tensor-parallel ranks take a step's results from rank 0.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from typing import Any

import torch

from cosmos_framework.posttrain.comm.weight_digest import tensor_digest_metadata
from cosmos_framework.posttrain.comm.weight_transfer import WeightWitnessSpec
from cosmos_framework.posttrain.roles.rollout import vllm_quantization, vllm_weights
from cosmos_framework.posttrain.roles.rollout.serving import suffix_first, tp_ranks
from cosmos_framework.posttrain.roles.rollout.serving.weights import weight_names_digest
from cosmos_framework.posttrain.roles.rollout.vllm_native_weights import source_q_shard, source_q_witness
from cosmos_framework.posttrain.roles.rollout.vllm_weights import _vllm_live_q_witness

if os.environ.get(suffix_first.ENVIRONMENT) == "1":
    from cosmos_framework.posttrain.roles.rollout.serving.suffix_first.hook import install

    install()

# Install the configured exchange for both ordinary and speculative sampling.
tp_ranks.install_when_built()


class PosttrainWeightExtension:
    """Mixed into vLLM's GPU worker by ``--worker-extension-cls``."""

    sleep: Callable[..., Any]
    rank: int
    vllm_config: Any
    _posttrain_native_sleep: Callable[..., Any]
    _posttrain_sleep_operation: str
    _posttrain_completed_sleep: str | None
    _posttrain_witness: WeightWitnessSpec | None
    _posttrain_expected_q: dict[str, Any] | None
    # FP8 engines (``rollout.quantization``): the witness keeps this rank's BF16 q shard and predicts its FP8 rows.
    # The shard lives only until the publication's proof is computed; the proof answers every later read.
    _posttrain_fp8_witness: bool
    _posttrain_source_q: torch.Tensor | None
    _posttrain_fp8_proof: str | None
    _posttrain_sharded_bucket: bool = False
    _posttrain_shard_plan: Any = None
    _posttrain_shard_reload: Any = None

    def posttrain_tp_binding(self) -> str:
        """Report the MP worker's actual global TP rank and local CUDA device before any reload."""
        from vllm.distributed import get_tensor_model_parallel_rank

        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        return json.dumps([get_tensor_model_parallel_rank(), os.environ["VLLM_HOST_IP"], uuid])

    def posttrain_plan_weight_shards(
        self,
        plan: list,
        gpu_uuids: list[str],
        full_sources: tuple[str, ...] = (),
        digest_only: bool = False,
    ) -> str:
        """Negotiate once for this engine lifetime, only with actor/engine rank-to-GPU agreement."""
        self._posttrain_require_static_experts()
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.logger import init_logger

        from cosmos_framework.posttrain.comm.weight_shard_reload import ShardReload
        from cosmos_framework.posttrain.comm.weight_shards import (
            SHARD_PLAN_DIGEST_KEY,
            shard_plan_digest,
            trace_weight_shards,
        )

        parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        if len(gpu_uuids) != tp_size or len(set(gpu_uuids)) != len(gpu_uuids) or gpu_uuids[rank] != uuid:
            if getattr(parallel, "nnodes", 1) > 1:
                raise ValueError(f"multi-node TP rank {rank} GPU UUID differs from its rollout actor")
            init_logger(__name__).info(
                "TP rank %d uses GPU %s but rollout actor GPUs are %s; retaining full weights", rank, uuid, gpu_uuids
            )
            return json.dumps(None)

        model = self._posttrain_model()
        # Quantized/data-dependent loaders need their own qualification. These BF16 loaders
        # express TP and expert slicing through the native pure-view recorder.
        qualified = type(model).__name__ in {"Qwen3VLForConditionalGeneration", "Qwen3VLMoeForConditionalGeneration"}
        if not qualified:
            init_logger(__name__).info("Native TP slicing not qualified for %s", type(model).__name__)
            return json.dumps(None)
        if getattr(self.vllm_config, "quant_config", None) is not None:
            if getattr(parallel, "nnodes", 1) > 1:
                raise ValueError("multi-node TP-shard weight sync requires non-quantized workers")
            return json.dumps(None)
        if getattr(parallel, "enable_expert_parallel", False) or getattr(parallel, "pipeline_parallel_size", 1) != 1:
            raise ValueError("TP-shard weight sync requires non-quantized TP workers without EP or PP")
        try:
            reload = ShardReload(full_sources)
            self._posttrain_shard_plan = trace_weight_shards(model, plan, reload=reload)
            self._posttrain_shard_reload = reload
        except (ImportError, NotImplementedError) as error:
            # A multi-node engine cannot silently turn a failed trace into a successful full reload.
            if getattr(parallel, "nnodes", 1) > 1:
                raise
            init_logger(__name__).info("Native TP slicing unavailable; retaining full weights: %s", error)
            self._posttrain_shard_plan = None
            self._posttrain_shard_reload = None
        if self._posttrain_shard_plan is None:
            return json.dumps(None)
        entries = self._posttrain_shard_plan.entries
        # Followers trace in parallel with the leader. Return a compact receipt instead of resending
        # tens of MB of JSON; the proxy compares it with the leader's plan once both are available.
        if digest_only:
            return json.dumps({SHARD_PLAN_DIGEST_KEY: shard_plan_digest(entries)})
        return json.dumps(entries)

    def posttrain_load_shard_bucket(self, update_info: dict | list[dict]) -> str:
        """Use native IPC/ACK fencing, substituting only the loader's copy-source slices."""
        if self._posttrain_shard_plan is None:
            raise RuntimeError("no native TP slice plan was negotiated")
        self._posttrain_sharded_bucket = True
        try:
            self.update_weights(update_info)
        finally:
            self._posttrain_sharded_bucket = False
        return json.dumps(self.rank)

    def _posttrain_require_static_experts(self) -> None:
        parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        if getattr(parallel, "enable_eplb", False):
            raise ValueError("live weight publication does not support enable_eplb; expert placement must stay fixed")

    def _posttrain_model(self) -> Any:
        return self.model_runner.get_model()

    def posttrain_set_weight_witness(self, spec: dict[str, Any]) -> str:
        """Install this publication's mapper witness before the first bucket reaches the loader."""
        self._posttrain_witness = WeightWitnessSpec(**{**spec, "shape": tuple(spec["shape"])})
        self._posttrain_expected_q = None
        self._posttrain_source_q = None
        self._posttrain_fp8_proof = None
        self._posttrain_fp8_witness = vllm_quantization.has_fp8_weight(
            self._posttrain_model(), self._posttrain_witness.destination_name
        )
        return json.dumps(None)

    def posttrain_weight_witness(self) -> str:
        """Report only the selected live Q slice and its independently observed source digest."""
        if getattr(self, "_posttrain_fp8_witness", False):
            return self._posttrain_fp8_weight_witness()
        expected = self._posttrain_expected_q
        if expected is None or self._posttrain_witness is None:
            raise RuntimeError("native IPC stream never loaded its selected QKV witness")
        actual = _vllm_live_q_witness(
            self._posttrain_model(), self._posttrain_witness.destination_name, int(expected["shape"][0])
        )
        return json.dumps({"expected": expected, "actual": actual})

    def _posttrain_fp8_weight_witness(self) -> str:
        """Per-channel FP8: the q rows and scales the source shard predicts against the live ones, as digests.
        MXFP8, whose kernels re-lay weights and scales: the live q projection against the one the shard's own MXFP8
        weights predict (functional). The first read computes the proof and releases the shard's GPU copy."""
        proof = getattr(self, "_posttrain_fp8_proof", None)
        if proof is not None:
            return proof
        source = self._posttrain_source_q  # [Q_local,H]
        if source is None or self._posttrain_witness is None:
            raise RuntimeError("native IPC stream never loaded its selected QKV witness")
        owner = self._posttrain_witness.destination_name.rpartition(".")[0]
        layer = self._posttrain_model().get_submodule(owner)
        if not vllm_quantization.has_per_channel_scales(layer):
            from vllm.config import set_current_vllm_config

            def project(probe: torch.Tensor) -> torch.Tensor:  # [B,H] -> [B,Q_local+K_local+V_local]
                with set_current_vllm_config(self.vllm_config), torch.no_grad():
                    output = layer(probe)
                return output[0] if isinstance(output, tuple) else output

            proof = json.dumps(
                vllm_quantization.functional_q_witness(source, project, vllm_quantization.vllm_mxfp8_dequantize)
            )
        else:
            expected, actual = vllm_quantization.fp8_q_witness(
                source, layer, vllm_quantization.vllm_fp8_per_channel_quantize
            )
            proof = json.dumps({"expected": tensor_digest_metadata(expected), "actual": tensor_digest_metadata(actual)})
        self._posttrain_fp8_proof = proof
        self._posttrain_source_q = None
        return proof

    def _posttrain_rebinds_routed_experts(self) -> bool:
        """Whether a weight update must re-attach routed-experts capture: capture is on and the engine quantizes
        its weights online (``rollout.quantization``). An unquantized engine keeps its MoE kernels, and with them
        the capture hook, across updates."""
        if getattr(self.model_runner, "routed_experts_capturer", None) is None:
            return False
        return self.vllm_config.model_config.quantization is not None

    def posttrain_rebind_routed_experts(self) -> str:
        """Re-attach routed-experts capture after a weight update; replies whether capture is on.

        A monolithic MoE kernel (FlashInfer TRT-LLM) holds the capture hook and a routing-replay output buffer. An
        online-quantized MoE method builds a new kernel in ``process_weights_after_loading``, which layerwise reload
        runs on every update, so the hook is lost. Binding again restores it but allocates a fresh buffer, while the
        engine's CUDA graphs keep writing to the address bound at startup; the kernel therefore takes back the buffer
        kept at the start of the update. Router-held hooks are re-set to the same callback. ``EngineControl`` calls
        this only when ``posttrain_capture_loads`` replied true, so an unquantized engine never runs it.
        """
        capturer = getattr(self.model_runner, "routed_experts_capturer", None)
        kept = getattr(self, "_posttrain_replay_buffers", {})
        self._posttrain_replay_buffers = {}
        if capturer is None:
            return json.dumps(False)
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import bind_routed_experts_capturer

        model = self._posttrain_model()
        bind_routed_experts_capturer(model, capturer)
        vllm_quantization.restore_replay_buffers(model, kept)
        return json.dumps(True)

    def posttrain_rank_agreement(self) -> str:
        """This worker's tensor-parallel exchange counts (``tp_ranks.report``): steps, steps in which its own
        results differed from rank 0's (modes ``check`` and ``observe``), steps of another shape than rank 0's."""
        return json.dumps(tp_ranks.report())

    def posttrain_alive(self) -> str:
        """Answer from this worker: generation resumes only when every tensor-parallel worker answers."""
        return json.dumps(True)

    def posttrain_capture_sleep(self, operation: str) -> str:
        """Record successful native sleep completion independently of the scheduler's paused status."""
        if "_posttrain_native_sleep" not in vars(self):
            original = self.sleep

            def sleep(*args: Any, **kwargs: Any) -> Any:
                current = self._posttrain_sleep_operation
                result = original(*args, **kwargs)
                self._posttrain_completed_sleep = current
                return result

            self._posttrain_native_sleep = original
            self.sleep = sleep
        self._posttrain_sleep_operation = operation
        self._posttrain_completed_sleep = None
        return json.dumps(True)

    def posttrain_sleep_complete(self, operation: str) -> str:
        """A receipt exists only after native sleep returned successfully for this operation."""
        return json.dumps(getattr(self, "_posttrain_completed_sleep", None) == operation)

    def posttrain_reload_draft(self) -> str:
        """Reload this worker's speculative draft after a level-2 wake; replies the tensor count.

        The worker's first reload reads the draft's checkpoint and keeps its tensors in host memory; every later
        one copies them from there (`vllm_weights._vllm_reload_draft_weights`). Each reload logs its source, size
        and seconds. Replies 0 without a draft that carries weights. Refuses a draft that a direct load cannot
        restore (`vllm_weights._vllm_reloadable_draft_checkpoint`): one inside the target checkpoint, or a
        quantized or MLA draft.
        """
        speculative_config = self.vllm_config.speculative_config
        if vllm_weights._vllm_reloadable_draft_checkpoint(speculative_config) is None:
            return json.dumps(0)
        loaded = vllm_weights._vllm_reload_draft_weights(self)
        if not loaded:
            raise RuntimeError(
                f"speculative draft {speculative_config.draft_model_config.model!r} has no live draft module to reload"
            )
        records = getattr(self, vllm_weights._DRAFT_RELOADS, None)
        if records:
            from vllm.logger import init_logger

            # A child of vLLM's logger: only that one has a handler in the engine's processes.
            init_logger("vllm.posttrain.weight_extension").info(
                "speculative draft reloaded from %s: %d tensors, %.1f MiB, %.3f s",
                records[-1]["source"],
                records[-1]["tensors"],
                records[-1]["bytes"] / 2**20,
                records[-1]["seconds"],
            )
        return json.dumps(loaded)

    def posttrain_live_parameters(self) -> str:
        """Report independent parameters after native reload restores the inference storage."""
        model = self._posttrain_model()
        aliases = getattr(self, "_posttrain_tied_parameters", {})
        live = dict(model.named_parameters(remove_duplicate=False))
        for name, address in getattr(self, "_posttrain_kernel_addresses", {}).items():
            if name not in live or live[name].is_meta or live[name].data_ptr() != address:
                raise RuntimeError(f"weight reload replaced multi-node engine storage for {name!r}")
        for alias, source in aliases.items():
            if live[source].is_meta or live[alias].is_meta or not live[alias].is_set_to(live[source]):
                raise RuntimeError(f"weight update did not restore tied parameter {alias!r} to {source!r}")
        # Online FP8 layers compute their scales from the loaded weights; no stream names them.
        derived = vllm_quantization.vllm_derived_parameter_names(model)
        return json.dumps(sorted(set(live) - aliases.keys() - derived))

    def posttrain_parameter_digests(self) -> str:
        """Exact-byte digest of every live parameter of this worker: independent load verification."""
        from cosmos_framework.posttrain.comm.weight_digest import tensor_digest_metadata

        return json.dumps({name: tensor_digest_metadata(p) for name, p in self._posttrain_model().named_parameters()})

    def posttrain_capture_loads(self, fence: str, witness: dict | None = None) -> str:
        """Start recording ``load_weights`` results for one stream (installs the recorder once).

        Replies whether the update must end with ``posttrain_rebind_routed_experts`` (an online-quantized engine with
        routed-experts capture on); an unquantized engine replies false and keeps nothing for it.
        """
        self._posttrain_require_static_experts()
        model = self._posttrain_model()
        # Capture actual Parameter aliases before vLLM installs its transient per-layer reload buffers.
        canonical = {id(parameter): name for name, parameter in model.named_parameters()}
        self._posttrain_canonical_names: frozenset[str] = frozenset(canonical.values())
        parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        if getattr(parallel, "nnodes", 1) > 1:
            # Captured graphs retain these storage addresses. Keep only integers across reload.
            self._posttrain_kernel_addresses = {name: p.data_ptr() for name, p in model.named_parameters()}
        self._posttrain_tied_parameters: dict[str, str] = {
            name: canonical[id(parameter)]
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if name != canonical[id(parameter)]
        }
        # vLLM reports a routed-expert parameter on its checkpoint container (``...experts.w13_weight``)
        # while, from vLLM 0.24, the live parameter sits on the RoutedExperts child
        # (``...experts.routed_experts.w13_weight``). Resolve every bucket against this stream's inference
        # namespace. The independent live-parameter check runs after vLLM restores its kernel tensors.
        self._posttrain_routed_children: dict[str, str] = {
            owner.rpartition(".")[0]: owner.rpartition(".")[2]
            for owner in vllm_weights._vllm_routed_expert_owner_names(model)
        }
        # Keep monolithic MoE kernels' routing-replay buffers alive across the reload (`posttrain_rebind_routed_experts`).
        rebind = self._posttrain_rebinds_routed_experts()
        self._posttrain_replay_buffers = vllm_quantization.replay_buffers(model) if rebind else {}
        if "_posttrain_load_weights" not in vars(model):
            original = model.load_weights

            def recording_load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> set[str] | None:
                named = list(weights)  # tensors: [*wire_shape]
                witness = self._posttrain_witness
                if witness is not None and self._posttrain_fp8_witness:
                    # The IPC source is reused after this call returns; keep this rank's shard.
                    q = source_q_shard(named, witness)  # [Q_local,H] or None
                    if q is not None:
                        self._posttrain_source_q = q.clone()
                        self._posttrain_fp8_proof = None
                elif witness is not None:
                    if self._posttrain_sharded_bucket:
                        for name, tensor in named:  # tensor: [full_numel], witnessed layer stays native
                            if name == witness.wire_name:
                                entry = self._posttrain_shard_plan.entries[name]
                                if entry["parts"]:
                                    raise ValueError("the selected Q witness must use full-tensor native loading")
                                full = tensor.view(entry["shape"])  # [Q_full,H]
                                self._posttrain_expected_q = source_q_witness([(name, full)], witness)
                    else:
                        self._posttrain_expected_q = source_q_witness(named, witness) or self._posttrain_expected_q
                source = weight_names_digest(name for name, _ in named)
                if self._posttrain_sharded_bucket:
                    remaining, loaded = self._posttrain_shard_reload.load(named, self._posttrain_shard_plan)
                    if remaining:
                        other = original(remaining)
                        loaded = None if other is None else loaded | other
                else:
                    loaded = original(named)
                if loaded is None:
                    # Native IPC must still synchronize enqueued reads before the producer reuses its buffer.
                    # Finish rejects the absent proof while inference remains fenced.
                    self._posttrain_buckets.append((source, None))
                    return None
                names = {self._posttrain_live_name(name) for name in loaded}
                self._posttrain_loaded.update(names)
                self._posttrain_buckets.append((source, weight_names_digest(names)))
                return loaded

            model._posttrain_load_weights = original
            model.load_weights = recording_load_weights
        self._posttrain_witness = None
        self._posttrain_expected_q = None
        self._posttrain_fp8_witness = False
        self._posttrain_source_q = None
        self._posttrain_fp8_proof = None
        if witness is not None:
            self.posttrain_set_weight_witness(witness)
        self._posttrain_fence = fence
        self._posttrain_buckets: list[tuple[str, str | None]] = []
        self._posttrain_loaded: set[str] = set()
        return json.dumps(rebind)

    def _posttrain_live_name(self, name: str) -> str:
        live = self._posttrain_canonical_names
        container, _, parameter = name.rpartition(".")
        child = self._posttrain_routed_children.get(container)
        candidate = f"{container}.{child}.{parameter}" if child is not None else name
        resolved = name if name in live or candidate not in live else candidate
        return self._posttrain_tied_parameters.get(resolved, resolved)

    def posttrain_weight_receipt(self) -> str:
        """Report each native load in order and the independent final namespace after layerwise reload."""
        if self._posttrain_shard_reload is not None:
            self._posttrain_shard_reload.require_complete()
        live = json.loads(self.posttrain_live_parameters())
        return json.dumps(
            {
                "rank": self.rank,
                "fence": self._posttrain_fence,
                "buckets": self._posttrain_buckets,
                "live": weight_names_digest(live),
                "missing": sorted(set(live) - self._posttrain_loaded),
                "witness": json.loads(self.posttrain_weight_witness()) if self._posttrain_witness is not None else None,
            }
        )
