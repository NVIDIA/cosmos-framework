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

"""Explicit MoT/VFM construction and execution association."""

from collections.abc import Sequence
from functools import partial
from types import MethodType, SimpleNamespace
from typing import Any, Callable, List, TypeVar

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.checkpoint.formats.huggingface import (
    load_nemotron_vision_tower_weights,
    resolve_nemotron_vision_tower_artifact,
)
from cosmos_framework.configs.base.defaults.activation_checkpointing import (
    ActivationCheckpointingConfig,
)
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.joint_attention import PackingLayout
from cosmos_framework.contracts.model import SequencePackOpsPort
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import (
    SequencePackMetadata,
    prepare_sequence_pack_metadata,
)
from cosmos_framework.inference.pipelines.reasoner import (
    generate_nemotron_reasoner_text,
    generate_qwen3_vl_moe_reasoner_text,
    generate_qwen3_vl_reasoner_text,
)
from cosmos_framework.model.mot import sequence_pack
from cosmos_framework.model.mot.adapters import DenoiserAdapter
from cosmos_framework.model.mot.attention.mot_attention import (
    AttentionMaskType,
    _build_packed_attention_metadata,
    dispatch_attention,
)
from cosmos_framework.model.mot.nemotron import Nemotron3DenseVLTextForCausalLM
from cosmos_framework.model.mot.network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig
from cosmos_framework.model.mot.parallel_spec import COSMOS3_VFM_PARALLEL_SPEC
from cosmos_framework.model.mot.parallelize import apply_cp, parallelize_vfm_network
from cosmos_framework.model.mot.parallelize import (
    materialize_non_offloaded_state as materialize_non_offloaded_state,
)
from cosmos_framework.model.mot.qwen3_vl import Qwen3VLTextForCausalLM
from cosmos_framework.model.mot.qwen3_vl_moe import Qwen3VLMoeTextForCausalLM
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    _sequence_pack_from_prepared_metadata,
)
from cosmos_framework.model.mot.sequence_pack import get_padding_stats as get_padding_stats
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.parallelism.strategies.context_parallel import (
    ARReplicatedIODispatch,
    ContextParallelDispatch,
    ReplicatedAttentionIOProjection,
    apply_replicated_attention_io_cp,
    get_context_parallel_last_hidden_state,
)
from cosmos_framework.parallelism.strategies.context_parallel_inputs import ContextParallelInput
from cosmos_framework.parallelism.strategies.context_parallel_predictions import (
    ContextParallelOutput,
)
from cosmos_framework.runtime.backends.torch import configure_torch_compiler
from cosmos_framework.runtime.registry import register_model_family

ParallelDimsT = TypeVar("ParallelDimsT")


def ensure_nemotron_vision_tower(self, hf_repo: str = "nvidia/Cosmos3-Edge") -> None:
    """Lazily build the SigLIP2 vision tower on the first vision prompt.

    The tower is not in the DCP checkpoint; it ships under ``vision_encoder/``.
    Prefer the copy bundled in the local checkpoint dir (threaded here via
    ``_local_checkpoint_dir`` — loads fully offline), else download from the
    hub. Cached as ``self.visual``; also plumbs the multimodal token ids onto
    ``self.config`` for ``get_rope_index`` / ``get_placeholder_mask``.
    """
    if getattr(self, "visual", None) is not None:
        return
    # isort: off
    from types import SimpleNamespace

    from safetensors.torch import load_file
    from transformers.models.siglip2.configuration_siglip2 import Siglip2VisionConfig

    from cosmos_framework.model.reasoner.nemotron.vision_siglip2 import NemotronSiglip2VisionEncoder
    # isort: on

    weights_file, ve_cfg, top_cfg = resolve_nemotron_vision_tower_artifact(self, hf_repo)
    vdict = dict(ve_cfg["vision_config"])
    for k in ("model_type", "transformers_version", "spatial_merge_size"):
        vdict.pop(k, None)
    vcfg = Siglip2VisionConfig(**vdict)
    vcfg._attn_implementation = "eager"
    pc = ve_cfg["projector_config"]
    pcfg = SimpleNamespace(
        spatial_merge_size=pc["spatial_merge_size"],
        input_hidden_size=pc["input_hidden_size"],
        # Older standalone configs name this ``merger_intermedia``; the
        # top-level config names it ``merger_intermediate_size``.
        merger_intermedia=pc.get("merger_intermedia", pc.get("merger_intermediate_size")),
        out_hidden_size=pc["out_hidden_size"],
    )
    ref = self.model.embed_tokens.weight
    encoder = NemotronSiglip2VisionEncoder(vcfg, pcfg).to(device=ref.device, dtype=ref.dtype).eval()
    load_nemotron_vision_tower_weights(encoder, weights_file, load_file)
    self.visual = encoder
    # Plumb multimodal token ids for get_rope_index / get_placeholder_mask.
    self.config.image_token_id = top_cfg["image_token_id"]
    self.config.video_token_id = top_cfg["video_token_id"]
    self.config.vision_start_token_id = top_cfg["vision_start_token_id"]
    self.config.vision_config = SimpleNamespace(spatial_merge_size=pc["spatial_merge_size"])


def bind_reasoner_generation(model: nn.Module) -> nn.Module:
    """Bind the exact family Reasoner generation methods to the same model object."""
    if type(model) is Qwen3VLTextForCausalLM:
        model.generate_reasoner_text = MethodType(generate_qwen3_vl_reasoner_text, model)
    elif type(model) is Qwen3VLMoeTextForCausalLM:
        model.generate_reasoner_text = MethodType(generate_qwen3_vl_moe_reasoner_text, model)
    elif type(model) is Nemotron3DenseVLTextForCausalLM:
        model.generate_reasoner_text = MethodType(generate_nemotron_reasoner_text, model)
        model._ensure_vision_tower = MethodType(ensure_nemotron_vision_tower, model)
    return model


# fmt: off
def generate_reasoner_text(
    self,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    *,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    eos_token_id: int | list[int] | None = None,
    pad_token_id: int | None = None,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    seed: int | None = None,
    return_only_new_tokens: bool = False,
) -> torch.Tensor:
    """Autoregressively generate text tokens using only the reasoner tower.

        Thin pass-through to ``self.language_model.generate_reasoner_text``
        (see ``unified_mot._impl_generate_reasoner_text`` for full argument
        documentation).  Handles both text-only and image-conditioned (I2V)
        prompts through this single entry point: pass
        ``pixel_values`` + ``image_grid_thw`` (and optionally
        ``attention_mask``) for image-conditioned prefill via the Qwen3-VL
        visual encoder, or omit them for text-only prefill.  Video
        conditioning is also supported via ``pixel_values_videos`` +
        ``video_grid_thw``; the image and video pairs are mutually exclusive.
        Uses the und-pathway weights (those WITHOUT the ``_moe_gen`` suffix)
        plus ``embed_tokens`` / ``norm`` / ``lm_head``; the generation pathway
        and all VFM-level multimodal embedders / heads (``vae2llm``,
        ``llm2vae``, ``sound2llm``, etc.) are bypassed.

        ``repetition_penalty`` / ``presence_penalty`` are pass-through
        sampling controls applied inside
        :func:`unified_mot._impl_generate_reasoner_text` as logit
        transformations *before* the ``do_sample`` argmax / multinomial
        branch (so they shift the greedy argmax too).  Identity defaults
        (``1.0`` / ``0.0``) keep the un-penalized fast path
        bit-identical.

        ``seed`` is a pass-through sampling-RNG knob: when provided,
        :func:`unified_mot._impl_generate_reasoner_text` allocates a
        device-local ``torch.Generator``, seeds it once with
        ``manual_seed(seed)``, and threads it into every
        ``torch.multinomial`` draw — making the decoded sequence a
        deterministic function of the seed, the prompt, and the
        penalty masks.  ``None`` (default) consumes the device's
        default RNG and is bit-identical to the pre-seed call surface.
        Has no effect under greedy decoding (the argmax branch never
        reads the generator).
        """

    return self.language_model.generate_reasoner_text(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        seed=seed,
        return_only_new_tokens=return_only_new_tokens,
    )
# fmt: on


def build_context_parallel_dispatch(
    cp_mesh: DeviceMesh,
    wrapped_dispatch: Callable = dispatch_attention,
    *,
    pack_ops: SequencePackOpsPort[SequencePack],
) -> ContextParallelDispatch:
    return ContextParallelDispatch(cp_mesh, wrapped_dispatch, pack_ops=pack_ops)


def build_ar_replicated_io_dispatch(
    cp_mesh: DeviceMesh,
    wrapped_dispatch: Callable = dispatch_attention,
    *,
    pack_ops: SequencePackOpsPort[SequencePack],
) -> ARReplicatedIODispatch:
    return ARReplicatedIODispatch(cp_mesh, wrapped_dispatch, pack_ops=pack_ops)


def bind_context_parallel_execution(
    model: Cosmos3VFMNetwork,
    *,
    pack_ops: SequencePackOpsPort[SequencePack],
) -> None:
    replicated_attention_io_cp = (
        model.attention_io_layout == "replicated" and model.parallel_dims is not None and model.parallel_dims.cp_enabled
    )
    sequence_shard_parallel_dims = None if replicated_attention_io_cp else model.parallel_dims
    sequence_shard_world_size = (
        1 if replicated_attention_io_cp else (model.parallel_dims.cp_size if model.parallel_dims else 1)
    )
    model.sequence_execution = SimpleNamespace(
        sequence_shard_size=sequence_shard_world_size,
        prepare=partial(
            ContextParallelInput.from_packed,
            parallel_dims=sequence_shard_parallel_dims,
            pack_ops=pack_ops,
        ),
        localize=partial(
            ContextParallelOutput.from_packed,
            parallel_dims=sequence_shard_parallel_dims,
            pack_ops=pack_ops,
        ),
        restore=partial(
            get_context_parallel_last_hidden_state,
            parallel_dims=sequence_shard_parallel_dims,
            pack_ops=pack_ops,
        ),
    )


def build_sequence_pack_ops() -> SequencePackOpsPort[SequencePack]:
    """The model-owned sequence-pack operations, injected into the CP strategies and the sequence binder."""
    return SimpleNamespace(
        from_mode_splits=sequence_pack.from_mode_splits,
        from_und_gen_splits=sequence_pack.from_und_gen_splits,
        get_und_seq=sequence_pack.get_und_seq,
        get_gen_seq=sequence_pack.get_gen_seq,
        get_all_seq_unpadded=sequence_pack.get_all_seq_unpadded,
        get_causal_seq=sequence_pack.get_causal_seq,
        get_full_only_seq=sequence_pack.get_full_only_seq,
        get_und_position_ids=sequence_pack.get_und_position_ids,
        get_gen_position_ids=sequence_pack.get_gen_position_ids,
        _pad_to_size=sequence_pack._pad_to_size,
    )


def parallelize_cosmos3_vfm_network(
    model: Cosmos3VFMNetwork,
    parallel_dims: ParallelDims | None,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    attention_io_layout: str = "sequence_sharded",
    mp_policy: MixedPrecisionPolicy | None = None,
) -> Cosmos3VFMNetwork:
    pack_ops = build_sequence_pack_ops()
    return parallelize_vfm_network(
        model,
        parallel_dims=parallel_dims,
        compile_config=compile_config,
        ac_config=ac_config,
        attention_io_layout=attention_io_layout,
        mp_policy=mp_policy,
        sequence_cp_installer=partial(
            apply_cp,
            dispatch_factory=partial(build_context_parallel_dispatch, pack_ops=pack_ops),
        ),
        replicated_cp_installer=partial(
            install_replicated_attention_io_projection,
            installer=partial(
                apply_replicated_attention_io_cp,
                dispatch_factory=partial(build_ar_replicated_io_dispatch, pack_ops=pack_ops),
            ),
        ),
        sequence_execution_binder=partial(bind_context_parallel_execution, pack_ops=pack_ops),
    )


def build_cosmos3_vfm_network(
    language_model: nn.Module,
    config: Cosmos3VFMNetworkConfig,
) -> Cosmos3VFMNetwork:
    """Construct the VFM and bind its assembly-owned sequence collaborators (CP disabled until parallelize)."""
    model = Cosmos3VFMNetwork(language_model=language_model, config=config)
    model.build_packed_sequence = build_packed_sequence
    bind_context_parallel_execution(model, pack_ops=build_sequence_pack_ops())
    return model


def install_replicated_attention_io_projection(
    model: nn.Module,
    parallel_dims: ParallelDimsT,
    installer: Callable[[nn.Module, ParallelDimsT], nn.Module],
) -> nn.Module:
    """Run replicated-I/O installation, then bind projection views to the selected attention modules."""
    installed_model = installer(model, parallel_dims)
    for _, block in model.model.layers.named_children():
        attn = block.self_attn
        attn.replicated_attention_io_projection = ReplicatedAttentionIOProjection(attn)
    return installed_model


def sequence_pack_from_packed_sequence(
    packed_sequence: torch.Tensor,
    attn_modes: List[str],
    split_lens: List[int],
    sample_lens: List[int],
    packed_und_token_indexes: torch.Tensor,
    packed_gen_token_indexes: torch.Tensor,
    is_image_batch: bool = False,
    cp_world_size: int = 1,
    pad_for_cuda_graphs: bool = False,
    full_seq_alignment: int = 1,
    causal_seq_alignment: int = 1,
    prepared_metadata: SequencePackMetadata | None = None,
    text_caption_lens: list[list[int]] | None = None,
) -> SequencePack:
    """
    Create a sequence pack from a packed sequence and metadata.
    NOTE: Some arguments seem redundant because they in principle support more flexible sequence setups.
          This constructor checks that the required invariants for SequencePack are satisfied.
    NOTE: This constructor checks that there are no "und" tokens under "full" mode, and no "gen" tokens under "causal" mode,
          since this is a requirement for SequencePack.
    Args:
        packed_sequence (torch.Tensor): Tensor containing all tokens in the batch of sequences.
        attn_modes (List[str]): List of attention modes. Must be alternating ["causal", "full", ... "causal", "full"]
        split_lens (List[int]): Length of each subsequence. len(split_lens) == len(attn_modes)
        sample_lens (List[int]): Length of each sequence. len(sample_lens) == number of samples.
        packed_und_token_indexes (torch.Tensor): The indexes of the understanding tokens in the packed sequence.
        packed_gen_token_indexes (torch.Tensor): The indexes of the generating tokens in the packed sequence.
        full_seq_alignment (int): Pad the full (GEN) stream to a multiple of this. FlexAttention
            requires a block-aligned GEN length; satisfying it here means the attention path never
            has to re-pad q/k/v and metadata per layer.
        causal_seq_alignment (int): Pad the causal (UND) stream to a multiple of this. The fused
            FlexAttention path keys GEN queries against ``[UND | GEN]``, so the UND stream needs the
            same block alignment as the GEN one for the boundary between them to fall on a block
            boundary.
        text_caption_lens (list[list[int]] | None): Per-sample caption layout from
            ``PackedSequence.text_caption_lens``. It subdivides each sample's causal split one
            range per caption, which is what keeps per-view captions from attending one another;
            omitting it for a per-view pack builds metadata that silently merges them. It is also
            part of what ``prepared_metadata`` is checked against, since two packs can share every
            split length and still place their caption boundaries differently.
    """
    del packed_gen_token_indexes

    if prepared_metadata is None:
        prepared_metadata = prepare_sequence_pack_metadata(
            sample_lens=sample_lens,
            split_lens=split_lens,
            attn_modes=attn_modes,
            packed_und_token_indexes=packed_und_token_indexes,
            device=packed_sequence.device,
            text_caption_lens=text_caption_lens,
        )
    elif not prepared_metadata.matches_layout(
        sample_lens, split_lens, attn_modes, packed_sequence.device, text_caption_lens
    ):
        raise ValueError("Prepared sequence-pack metadata does not match the current packed-sequence layout")

    return _sequence_pack_from_prepared_metadata(
        packed_sequence=packed_sequence,
        sample_lens=sample_lens,
        prepared_metadata=prepared_metadata,
        is_image_batch=is_image_batch,
        cp_world_size=cp_world_size,
        pad_for_cuda_graphs=pad_for_cuda_graphs,
        full_seq_alignment=full_seq_alignment,
        causal_seq_alignment=causal_seq_alignment,
    )


def build_packed_sequence(
    packing_layout: "PackingLayout",
    *,
    packed_sequence: "torch.Tensor",
    attn_modes: "list[str]",
    split_lens: "list[int]",
    sample_lens: "list[int]",
    packed_und_token_indexes: "torch.LongTensor",
    packed_gen_token_indexes: "torch.LongTensor",
    num_heads: "int",
    head_dim: "int",
    num_layers: "int",
    token_shapes: "Sequence[tuple[int, ...]] | None" = None,
    natten_parameter_list: "list | None" = None,
    is_image_batch: "bool" = False,
    cp_world_size: "int" = 1,
    video_temporal_causal: "bool" = False,
    skip_natten_metadata: "bool" = False,
    vision_token_shapes: "list[tuple[int, int, int]] | None" = None,
    action_token_shapes: "list[tuple[int, ...]] | None" = None,
    num_action_tokens_per_supertoken: "int" = 0,
    null_action_supertokens: "bool" = False,
    pad_for_cuda_graphs: "bool" = False,
    full_seq_alignment: "int" = 1,
    causal_seq_alignment: "int" = 1,
    prepared_metadata: "SequencePackMetadata | None" = None,
    text_caption_lens: "list[list[int]] | None" = None,
) -> "tuple[SequencePack, AttentionMaskType, list | None]":
    """
    Build the model input pack and attention meta for joint attention.
    Returns a tuple: (input_pack, attention_meta, natten_metadata_list).

    ``full_seq_alignment`` and ``causal_seq_alignment`` pad the full (GEN) and causal (UND)
    streams up to a multiple of themselves; pass the matching two properties of the
    ``FlexBackend`` when the GEN tower runs FlexAttention, which keys GEN queries against
    the fused ``[UND | GEN]`` stream and so needs each half aligned to the block that
    tiles it.
    """
    device, attention_meta, natten_metadata_list = _build_packed_attention_metadata(
        packing_layout,
        packed_sequence=packed_sequence,
        attn_modes=attn_modes,
        split_lens=split_lens,
        sample_lens=sample_lens,
        head_dim=head_dim,
        num_layers=num_layers,
        token_shapes=token_shapes,
        natten_parameter_list=natten_parameter_list,
        video_temporal_causal=video_temporal_causal,
        skip_natten_metadata=skip_natten_metadata,
        vision_token_shapes=vision_token_shapes,
        action_token_shapes=action_token_shapes,
        num_action_tokens_per_supertoken=num_action_tokens_per_supertoken,
        null_action_supertokens=null_action_supertokens,
    )

    input_pack = sequence_pack_from_packed_sequence(
        packed_sequence=packed_sequence,
        attn_modes=attn_modes,
        split_lens=split_lens,
        sample_lens=sample_lens,
        packed_und_token_indexes=packed_und_token_indexes.to(device),
        packed_gen_token_indexes=packed_gen_token_indexes.to(device),
        is_image_batch=is_image_batch,
        cp_world_size=cp_world_size,
        pad_for_cuda_graphs=pad_for_cuda_graphs,
        full_seq_alignment=full_seq_alignment,
        causal_seq_alignment=causal_seq_alignment,
        prepared_metadata=prepared_metadata,
        text_caption_lens=text_caption_lens,
    )
    # Not needed anymore, can cause recompilations.
    input_pack.pop("split_lens", None)
    input_pack.pop("attn_modes", None)
    return input_pack, attention_meta, natten_metadata_list


def build_model(config: Any) -> Cosmos3VFMNetwork:
    """Construct the family without recursively consuming model subconfigs."""
    model = Cosmos3VFMNetwork.from_config(config)
    model.build_packed_sequence = build_packed_sequence
    bind_context_parallel_execution(model, pack_ops=build_sequence_pack_ops())
    return model


def parallelize_model(
    model: nn.Module,
    parallel_dims: ParallelDims | None,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    attention_io_layout: str = "sequence_sharded",
    mp_policy: MixedPrecisionPolicy | None = None,
) -> nn.Module:
    """Bind startup and the non-owning inference entry before the selected family policy."""
    configure_torch_compiler()
    bind_reasoner_generation(model.language_model)
    model.generate_reasoner_text = MethodType(generate_reasoner_text, model)
    return parallelize_cosmos3_vfm_network(
        model,
        parallel_dims=parallel_dims,
        compile_config=compile_config,
        ac_config=ac_config,
        attention_io_layout=attention_io_layout,
        mp_policy=mp_policy,
    )


MOT_MANIFEST: dict[str, Any] = {
    "model_class": Cosmos3VFMNetwork,
    "from_config": Cosmos3VFMNetwork.from_config,
    "build_model": build_model,
    "parallelize": parallelize_model,
    "parallel_spec": COSMOS3_VFM_PARALLEL_SPEC,
    "adapter": DenoiserAdapter,
}

register_model_family(MOT_MANIFEST)
