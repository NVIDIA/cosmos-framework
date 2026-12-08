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

import inspect
from collections.abc import Sequence
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch

from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.configs.core.flags import Device
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata import (
    prepare_sequence_pack_metadata,
)
from cosmos_framework.data.sequence_packing.common.sequence_pack_metadata_test import _caption_metadata
from cosmos_framework.model.mot.sequence_pack import (
    SequencePack,
    drop_pad_segment,
    get_all_seq_unpadded,
    get_gen_seq,
    get_und_seq,
    has_pad_segment,
)
from cosmos_framework.parallelism.strategies.context_parallel import ReplicatedAttentionIOProjection
from cosmos_framework.runtime.manifests.mot import (
    build_packed_sequence,
    install_replicated_attention_io_projection,
    sequence_pack_from_packed_sequence,
)
from cosmos_framework.trainer.pipelines.mot.pipeline import MoTPipeline as OmniMoTModel


class _AttentionForBinding(torch.nn.Module):
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    gen_num_key_value_heads: int
    head_dim: int
    replicated_attention_io_cp_mesh: Any | None

    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = 8
        self.num_attention_heads = 2
        self.num_key_value_heads = 1
        # The real attention's gen KV head count defaults to the und count (main acbbe3f83c2, unified_mot.py).
        self.gen_num_key_value_heads = self.num_key_value_heads
        self.head_dim = 4
        self.o_proj_moe_gen = torch.nn.Linear(8, 8)
        self.replicated_attention_io_cp_mesh = None


class _BlockForBinding(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _AttentionForBinding()


class _InnerModelForBinding(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleDict({"first": _BlockForBinding(), "second": _BlockForBinding()})


class _ModelForBinding(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _InnerModelForBinding()


@pytest.mark.L0
@pytest.mark.CPU
def test_replicated_projection_binding_runs_after_installer_on_the_same_attention_instances() -> None:
    model = _ModelForBinding()
    attentions = [block.self_attn for _, block in model.model.layers.named_children()]
    parameter_ids_before = [id(parameter) for parameter in model.parameters()]
    state_keys_before = list(model.state_dict())
    events: list[str] = []

    def installer(installed_model: torch.nn.Module, parallel_dims: str) -> torch.nn.Module:
        assert installed_model is model
        assert parallel_dims == "parallel-dims"
        events.append("installer")
        for index, attention in enumerate(attentions):
            attention.installed_index = index
        return installed_model

    result = install_replicated_attention_io_projection(model, "parallel-dims", installer)

    assert result is model
    assert events == ["installer"]
    for index, attention in enumerate(attentions):
        assert attention.installed_index == index
        projection = attention.replicated_attention_io_projection
        assert isinstance(projection, ReplicatedAttentionIOProjection)
        assert projection._model is attention
        assert "replicated_attention_io_projection" not in attention._modules
    assert [id(parameter) for parameter in model.parameters()] == parameter_ids_before
    assert list(model.state_dict()) == state_keys_before


@pytest.mark.L0
@pytest.mark.CPU
def test_replicated_projection_binding_leaves_every_attention_unbound_when_installer_raises() -> None:
    model = _ModelForBinding()

    def failing_installer(installed_model: torch.nn.Module, parallel_dims: str) -> torch.nn.Module:
        assert installed_model is model
        assert parallel_dims == "parallel-dims"
        raise RuntimeError("installer failed")

    with pytest.raises(RuntimeError, match="installer failed"):
        install_replicated_attention_io_projection(model, "parallel-dims", failing_installer)

    assert all(
        not hasattr(block.self_attn, "replicated_attention_io_projection")
        for _, block in model.model.layers.named_children()
    )


def _two_way_pack(
    x: torch.Tensor,
    und_lens: Sequence[int],
    gen_lens: Sequence[int],
    *,
    full_seq_alignment: int,
    causal_seq_alignment: int,
) -> SequencePack:
    """Pack ``x`` as one UND and one GEN split per sample, padded to the two alignments.

    The alignments are the knob, rather than a ``FlexBackend``: what the two tests below need
    is a pack whose GEN stream is longer than its real token count, and the dense path they
    exercise is the one taken when no flex mask comes along. Context parallel reaches the same
    state through ``cp_world_size``, which ``_get_padded_size`` folds into the same alignment.
    """
    split_lens: list[int] = []
    und_indexes: list[int] = []
    gen_indexes: list[int] = []
    start = 0
    for und_len, gen_len in zip(und_lens, gen_lens):
        split_lens.extend((und_len, gen_len))
        und_indexes.extend(range(start, start + und_len))
        gen_indexes.extend(range(start + und_len, start + und_len + gen_len))
        start += und_len + gen_len

    return build_packed_sequence(
        "two_way",
        packed_sequence=x,
        attn_modes=["causal", "full"] * len(und_lens),
        split_lens=split_lens,
        sample_lens=[und_len + gen_len for und_len, gen_len in zip(und_lens, gen_lens)],
        packed_und_token_indexes=cast(torch.LongTensor, torch.tensor(und_indexes, dtype=torch.long, device=x.device)),
        packed_gen_token_indexes=cast(torch.LongTensor, torch.tensor(gen_indexes, dtype=torch.long, device=x.device)),
        num_heads=x.shape[-2],
        head_dim=x.shape[-1],
        num_layers=1,
        full_seq_alignment=full_seq_alignment,
        causal_seq_alignment=causal_seq_alignment,
    )[0]


@pytest.mark.L0
def test_prepared_sequence_pack_metadata_is_reused() -> None:
    device = torch.device("cpu")
    packed_sequence = torch.randn(4, 8, device=device)  # [N,D]
    packed_und_token_indexes = torch.tensor([0, 1], device=device, dtype=torch.long)  # [N_und]
    packed_gen_token_indexes = torch.tensor([2, 3], device=device, dtype=torch.long)  # [N_gen]
    metadata = prepare_sequence_pack_metadata(
        sample_lens=[4],
        split_lens=[2, 2],
        attn_modes=["causal", "full"],
        packed_und_token_indexes=packed_und_token_indexes,
        device=device,
    )

    first_pack = sequence_pack_from_packed_sequence(
        packed_sequence=packed_sequence,
        attn_modes=["causal", "full"],
        split_lens=[2, 2],
        sample_lens=[4],
        packed_und_token_indexes=packed_und_token_indexes,
        packed_gen_token_indexes=packed_gen_token_indexes,
        prepared_metadata=metadata,
    )
    second_pack = sequence_pack_from_packed_sequence(
        packed_sequence=packed_sequence,
        attn_modes=["causal", "full"],
        split_lens=[2, 2],
        sample_lens=[4],
        packed_und_token_indexes=packed_und_token_indexes,
        packed_gen_token_indexes=packed_gen_token_indexes,
        prepared_metadata=metadata,
    )

    assert first_pack["_causal_indices"] is metadata.causal_indices
    assert second_pack["_causal_indices"] is metadata.causal_indices
    torch.testing.assert_close(get_all_seq_unpadded(first_pack), get_all_seq_unpadded(second_pack))


@pytest.mark.L0
def test_sequence_pack_padding_keeps_sample_ids_aligned() -> None:
    device = torch.device("cpu")
    packed_sequence = torch.randn(4, 8, device=device)  # [N,D]
    packed_und_token_indexes = torch.tensor([0, 2], device=device, dtype=torch.long)  # [N_und]
    packed_gen_token_indexes = torch.tensor([1, 3], device=device, dtype=torch.long)  # [N_gen]

    pack = sequence_pack_from_packed_sequence(
        packed_sequence=packed_sequence,
        attn_modes=["causal", "full", "causal", "full"],
        split_lens=[1, 1, 1, 1],
        sample_lens=[2, 2],
        packed_und_token_indexes=packed_und_token_indexes,
        packed_gen_token_indexes=packed_gen_token_indexes,
        causal_seq_alignment=4,
        full_seq_alignment=4,
    )

    assert get_und_seq(pack).shape[0] == pack["_causal_sample_ids"].shape[0] == 4
    assert get_gen_seq(pack).shape[0] == pack["_full_only_sample_ids"].shape[0] == 4
    torch.testing.assert_close(pack["_causal_sample_ids"], torch.tensor([0, 1, 2, 2]))
    torch.testing.assert_close(pack["_full_only_sample_ids"], torch.tensor([0, 1, 2, 2]))


@pytest.mark.L0
def test_prepared_sequence_pack_metadata_rejects_another_layout() -> None:
    device = torch.device("cpu")
    packed_sequence = torch.randn(4, 8, device=device)  # [N,D]
    packed_und_token_indexes = torch.tensor([0, 1], device=device, dtype=torch.long)  # [N_und]
    packed_gen_token_indexes = torch.tensor([2, 3], device=device, dtype=torch.long)  # [N_gen]
    metadata = prepare_sequence_pack_metadata(
        sample_lens=[4],
        split_lens=[2, 2],
        attn_modes=["causal", "full"],
        packed_und_token_indexes=packed_und_token_indexes,
        device=device,
    )

    with pytest.raises(ValueError, match="does not match"):
        sequence_pack_from_packed_sequence(
            packed_sequence=packed_sequence,
            attn_modes=["causal", "full"],
            split_lens=[1, 3],
            sample_lens=[4],
            packed_und_token_indexes=packed_und_token_indexes[:1],
            packed_gen_token_indexes=packed_gen_token_indexes,
            prepared_metadata=metadata,
        )


@pytest.mark.L0
def test_build_packed_sequence_rejects_flex():
    device = torch.device("cpu")
    packed_sequence = torch.randn(4, 8, device=device)  # [N,D]
    packed_und_token_indexes = torch.tensor([0, 1], device=device, dtype=torch.long)  # [N_und]
    packed_gen_token_indexes = torch.tensor([2, 3], device=device, dtype=torch.long)  # [N_gen]

    with pytest.raises(ValueError, match="Must be 'two_way' or 'three_way'"):
        build_packed_sequence(
            "flex",
            packed_sequence=packed_sequence,
            attn_modes=["causal", "full"],
            split_lens=[2, 2],
            sample_lens=[4],
            packed_und_token_indexes=packed_und_token_indexes,
            packed_gen_token_indexes=packed_gen_token_indexes,
            num_heads=1,
            head_dim=8,
            num_layers=1,
        )


@pytest.mark.L0
@pytest.mark.CPU
def test_pad_segments_are_emitted_as_a_complete_set() -> None:
    """A padded pack carries every pad segment or none, never some of them.

    The three pairs are one mechanism: the causal pass reads the causal offsets, the dense full
    pass reads the full offsets against the interleaved ones, and a pack holding only the first
    two would leave the full pass on plain offsets while the causal pass was covered. That is the
    asymmetry the interleaved segment was added to remove, and a partial set would reinstate it
    without failing anything, so the constructor asserts instead of emitting a subset.
    """
    device = torch.device("cpu")
    und_lens, gen_lens = (12, 20), (100, 140)
    x = torch.randn(sum(und_lens) + sum(gen_lens), 4, 64, device=device)
    pack = _two_way_pack(x, und_lens, gen_lens, full_seq_alignment=128, causal_seq_alignment=128)

    present = [key for key in _PAD_SEGMENT_KEYS if key in pack]
    assert present == list(_PAD_SEGMENT_KEYS), f"Padded pack carries only {present}."

    # The three offset tensors describe the same number of segments, so every pass pairs its
    # query segments one to one with its key segments, pad segment included. The two towers hold
    # theirs folded into their own offsets; only the interleaved stream keeps a separate key,
    # because ``sample_offsets`` still has to describe get_all_seq_unpadded's real-tokens-only stream.
    assert (
        pack["_causal_seq_offsets"].shape[0]
        == pack["_full_only_seq_offsets"].shape[0]
        == pack["sample_offsets"].shape[0]
    )
    # And the max lengths are ints, not the tensors they sit beside -- the pairing that a typo
    # here would silently swap, since both are just dict entries.
    for key in ("max_causal_len", "max_full_len", "max_sample_len"):
        assert isinstance(pack[key], int), f"{key} should be an int, got {type(pack[key]).__name__}."
    for key in ("_causal_seq_offsets", "_full_only_seq_offsets", "sample_offsets"):
        assert isinstance(pack[key], torch.Tensor), f"{key} should be a tensor, got {type(pack[key]).__name__}."


# Every offsets array folds its pad segment in, so no key name records the fold any more; this
# flag is what ``runtime.has_pad_segment`` reads.
_PAD_SEGMENT_KEYS = ("_has_pad_segment",)


@pytest.mark.L0
@pytest.mark.CPU
def test_paired_splits_always_reserve_a_pad_segment() -> None:
    """Whenever the pad segment applies, it is reserved up front rather than only when
    alignment happened to force padding.

    The segment's one row is folded into the padded length before rounding, so a pack whose
    real token count already sits on an alignment boundary still gets it. Reserving it only
    when rounding produced spare rows was the bug: an already-aligned pack then carried no
    segment, and the padded rows it did have went back to being unwritten by the varlen kernel.
    Alignment 1 is the sharpest case -- nothing to round up to, so the old code reserved
    nothing at all.
    """
    device = torch.device("cpu")
    und_lens, gen_lens = (12, 20), (100, 140)
    x = torch.randn(sum(und_lens) + sum(gen_lens), 4, 64, device=device)
    pack = _two_way_pack(x, und_lens, gen_lens, full_seq_alignment=1, causal_seq_alignment=1)

    missing = [key for key in _PAD_SEGMENT_KEYS if key not in pack]
    assert not missing, f"A pack with one causal and one full split per sample must reserve {missing}."

    # The reserved row is real: both streams outgrow their token counts, so the trailing
    # segment each pad offset describes is non-empty and no row sits outside every range.
    assert get_und_seq(pack).shape[0] > sum(und_lens)
    assert get_gen_seq(pack).shape[0] > sum(gen_lens)
    assert int(pack["_causal_seq_offsets"][-1]) == get_und_seq(pack).shape[0]
    assert int(pack["_full_only_seq_offsets"][-1]) == get_gen_seq(pack).shape[0]


@pytest.mark.L0
@pytest.mark.CPU
def test_pack_without_paired_splits_carries_no_pad_segments() -> None:
    """The other side of the contract: nothing to pair, so no pad segments and callers fall back.

    The pad segment pairs the two streams segment for segment, so it only applies when every
    sample contributes both a causal and a full split. An AR no-text pack carries full splits
    only (see ``test_prepare_sequence_pack_metadata_no_causal_splits``), leaving the causal side
    with nothing to pair against, so the constructor emits no pad segment at all.
    """
    device = torch.device("cpu")
    gen_len = 100
    x = torch.randn(gen_len, 4, 64, device=device)
    pack = build_packed_sequence(
        "two_way",
        packed_sequence=x,
        attn_modes=["full"],
        split_lens=[gen_len],
        sample_lens=[gen_len],
        packed_und_token_indexes=cast(torch.LongTensor, torch.empty(0, dtype=torch.long, device=device)),
        packed_gen_token_indexes=cast(torch.LongTensor, torch.arange(gen_len, dtype=torch.long, device=device)),
        num_heads=x.shape[-2],
        head_dim=x.shape[-1],
        num_layers=1,
        full_seq_alignment=1,
        causal_seq_alignment=1,
    )[0]

    for key in _PAD_SEGMENT_KEYS:
        assert key not in pack, f"A pack with no causal splits should not carry {key}."

    # And the towers keep pad-free offsets: one entry per split plus the terminator, with the last
    # entry at the real token count rather than the padded one.
    assert pack["_full_only_seq_offsets"].shape[0] == 2
    assert int(pack["_full_only_seq_offsets"][-1]) == gen_len


@pytest.mark.L0
def test_pack_construction_carries_the_caption_boundaries() -> None:
    """Building a pack without prepared metadata must still subdivide per caption.

    ``sequence_pack_from_packed_sequence`` builds its own metadata when none is supplied; a
    per-view pack that lost its caption layout there would have every caption attend the rest.
    """
    packed = torch.zeros(107, 4)  # [N_tokens,D]
    pack = sequence_pack_from_packed_sequence(
        packed_sequence=packed,
        attn_modes=["causal", "full"],
        split_lens=[100, 7],
        sample_lens=[107],
        packed_und_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
        packed_gen_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
        text_caption_lens=[[50, 50]],
    )

    assert pack["_caption_seq_offsets"] is not None
    # The caption offsets carry the trailing pad segment like every other offsets array on a
    # padded pack, so the caption boundaries are what is left once it is dropped. Asserted
    # through the accessor rather than against a literal that folds the padding in, so this
    # keeps checking the layout it is named for when the padded length changes.
    assert has_pad_segment(pack)
    assert torch.equal(
        drop_pad_segment(pack, pack["_caption_seq_offsets"]), torch.tensor([0, 50, 100], dtype=torch.int32)
    )
    assert pack["max_caption_len"] == 50


@pytest.mark.L0
def test_pack_construction_rejects_metadata_from_another_caption_layout() -> None:
    """Prepared metadata is reused across steps, so a stale caption layout has to be caught."""
    packed = torch.zeros(107, 4)  # [N_tokens,D]

    with pytest.raises(ValueError, match="does not match the current packed-sequence layout"):
        sequence_pack_from_packed_sequence(
            packed_sequence=packed,
            attn_modes=["causal", "full"],
            split_lens=[100, 7],
            sample_lens=[107],
            packed_und_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
            packed_gen_token_indexes=torch.empty(0, dtype=torch.long),  # [0]
            prepared_metadata=_caption_metadata([[50, 50]]),
            text_caption_lens=[[30, 70]],
        )


@pytest.mark.L0
def test_build_net_accepts_optional_lora_override() -> None:
    signature = inspect.signature(OmniMoTModel.build_net)

    lora_enabled = signature.parameters["lora_enabled"]
    assert lora_enabled.kind is inspect.Parameter.KEYWORD_ONLY
    assert lora_enabled.default is None


@pytest.mark.L0
@pytest.mark.parametrize(
    ("config_lora_enabled", "lora_enabled_override", "expected_lora_enabled"),
    [
        (True, None, True),
        (True, False, False),
        (False, True, True),
    ],
)
def test_build_net_lora_override_controls_injection_and_initialization(
    config_lora_enabled: bool,
    lora_enabled_override: bool | None,
    expected_lora_enabled: bool,
) -> None:
    model = MagicMock(spec=OmniMoTModel)
    model.config = MagicMock()
    # Use real defaults: unspecified MagicMock flags are truthy and would
    # accidentally enable inference offload or checkpoint quantization here.
    model.config.parallelism = ParallelismConfig()
    model.config.quantization = QuantizationConfig()
    model.config.lora_enabled = config_lora_enabled
    model.config.lora_rank = 8
    model.config.lora_alpha = 16
    model.config.lora_target_modules = "q_proj_moe_gen"
    model.vlm_config = MagicMock()
    model.tokenizer_vision_gen = MagicMock()
    model.parallel_dims = MagicMock()

    net = MagicMock()
    net.to.return_value = net
    model.add_lora.return_value = net

    module = "cosmos_framework.trainer.pipelines.mot.pipeline"
    # RF-030 913cebbed7b moved build_net's import of build_from_manifest and parallelize_model from module scope into
    # build_net (`from cosmos_framework.runtime.assembly import ...`), which reads them from cosmos_framework.runtime.assembly at call time.
    assembly = "cosmos_framework.runtime.assembly"
    with (
        patch(f"{assembly}.build_from_manifest", return_value=net),
        patch(f"{assembly}.parallelize_model", return_value=net),
        patch(f"{module}.DEVICE", Device.CUDA),
    ):
        if lora_enabled_override is None:
            result = OmniMoTModel.build_net(model, torch.float32)
        else:
            result = OmniMoTModel.build_net(model, torch.float32, lora_enabled=lora_enabled_override)

    assert result is net
    net.to_empty.assert_called_once_with(device=Device.CUDA)
    net.init_weights.assert_called_once_with(buffer_device=Device.CUDA)
    if expected_lora_enabled:
        model.add_lora.assert_called_once_with(
            net,
            lora_rank=8,
            lora_alpha=16,
            lora_target_modules="q_proj_moe_gen",
        )
        model._init_lora_weights_post_materialization.assert_called_once_with(net)
    else:
        model.add_lora.assert_not_called()
        model._init_lora_weights_post_materialization.assert_not_called()


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("fsdp_cpu_offload", [False, True])
def test_build_net_fsdp_cpu_offload_initializes_buffers_before_wrap_and_keeps_offloaded_units(
    fsdp_cpu_offload: bool,
) -> None:
    """Legacy 33b4dd2a881: offload initializes buffers pre-wrap and never recursively materializes the net."""
    model = MagicMock(spec=OmniMoTModel)
    model.config = MagicMock()
    model.config.parallelism = ParallelismConfig(fsdp_cpu_offload=fsdp_cpu_offload)
    model.config.quantization = QuantizationConfig()
    model.config.lora_enabled = False
    model.parallel_dims = MagicMock()

    events: list[str] = []
    net = MagicMock()
    net.to.return_value = net
    net.init_weights.side_effect = lambda **_: events.append("init_weights")
    net.to_empty.side_effect = lambda **_: events.append("to_empty")

    def parallelize(*_args: Any, **_kwargs: Any) -> Any:
        events.append("parallelize")
        return net

    module = "cosmos_framework.trainer.pipelines.mot.pipeline"
    assembly = "cosmos_framework.runtime.assembly"
    manifest = "cosmos_framework.runtime.manifests.mot"
    with (
        patch(f"{assembly}.build_from_manifest", return_value=net),
        patch(f"{assembly}.parallelize_model", side_effect=parallelize),
        patch(f"{manifest}.materialize_non_offloaded_state") as materialize,
        patch(f"{module}.DEVICE", Device.CUDA),
    ):
        materialize.side_effect = lambda *_args, **_kwargs: events.append("materialize_non_offloaded")
        assert OmniMoTModel.build_net(model, torch.float32) is net

    if fsdp_cpu_offload:
        assert events == ["init_weights", "parallelize", "materialize_non_offloaded"]
        materialize.assert_called_once_with(net, device=Device.CUDA)
    else:
        assert events == ["parallelize", "to_empty", "init_weights"]
        materialize.assert_not_called()
