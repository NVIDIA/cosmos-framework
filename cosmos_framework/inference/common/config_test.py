# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import importlib
from pathlib import Path
from typing import Type

import attrs
import omegaconf
import pytest
import torch

from cosmos_framework.configs.core.registry import convert_target_to_string
from cosmos_framework.inference.common.args import DEFAULT_CONFIG_FILE
from cosmos_framework.inference.common.config import (
    _is_type_cls,
    config_converter,
    deserialize_config,
    load_config,
    serialize_config,
    structure_config,
    unstructure_config,
)
from cosmos_framework.utils.flags import TRAINING
from cosmos_framework.utils.lazy_config import LazyCall as L


def test_is_type():
    assert not _is_type_cls(int)
    assert _is_type_cls(type[int])
    assert _is_type_cls(Type[int])


@attrs.define
class Config:
    tp: type[int]

    list_config: omegaconf.ListConfig

    x: int

    device: torch.device
    dtype: torch.dtype
    layout: torch.layout
    memory_format: torch.memory_format


@attrs.define
class Cls:
    x: int = 5


def test_config_converter():
    def round_trip(obj):
        return config_converter.structure(config_converter.unstructure(obj), type(obj))

    tensor = torch.Tensor([1, 2, 3])
    assert torch.equal(round_trip(tensor), tensor)

    config = Config(
        tp=int,
        list_config=omegaconf.ListConfig(
            [
                omegaconf.OmegaConf.structured(Cls(x=1)),
                L(Cls)(x=2),
            ]
        ),
        x=1,
        device=torch.device("cuda"),
        dtype=torch.float32,
        layout=torch.strided,
        memory_format=torch.preserve_format,
    )

    config_dict = unstructure_config(config)
    assert config_dict == {
        "_type": convert_target_to_string(Config),
        "tp": convert_target_to_string(int),
        "list_config": [
            {
                "_type": convert_target_to_string(Cls),
                "x": 1,
            },
            {
                "_target_": convert_target_to_string(Cls),
                "x": 2,
            },
        ],
        "x": 1,
        "device": "cuda",
        "dtype": "float32",
        "layout": "strided",
        "memory_format": "preserve_format",
    }

    structured_config = attrs.evolve(
        config,
        list_config=omegaconf.ListConfig(
            [
                dict(_type=convert_target_to_string(Cls), x=1),
                dict(_target_=convert_target_to_string(Cls), x=2),
            ]
        ),
    )
    assert structure_config(config_dict, Config) == structured_config

    # Test missing fields are populated with defaults
    for i in range(2):
        del config_dict["list_config"][i]["x"]
        structured_config.list_config[i].x = 5
    assert structure_config(config_dict, Config) == structured_config


def test_config_converter_handles_explicit_none_type() -> None:
    assert config_converter.structure(None, type(None)) is None
    with pytest.raises(TypeError, match="Expected None"):
        config_converter.structure("not-none", type(None))


if TRAINING:

    @pytest.mark.parametrize("config_file", sorted(set([DEFAULT_CONFIG_FILE])))
    def test_make_config(config_file: str):
        from cosmos_framework.configs.base import config as config_helper

        config_module = importlib.import_module(config_helper.get_config_module(config_file))
        config_module.make_config()

    def test_serialize_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        from cosmos_framework.configs.core.instantiate import instantiate
        from cosmos_framework.model.mot import sequence_pack
        from cosmos_framework.runtime.manifests.mot import get_padding_stats

        # vision_sft_nano interpolates the dataset location from ${oc.env:DATASET_PATH};
        # serialization only needs the variable defined, not a real dataset on disk.
        monkeypatch.setenv("DATASET_PATH", "/tmp/dataset")
        config = load_config(
            config_file="cosmos_framework/configs/base/config.py",
            experiment="vision_sft_nano",
        )

        callback = config.trainer.callbacks.sequence_packing_padding
        assert callback.get_padding_stats is get_padding_stats
        for suffix in [".yaml", ".json"]:
            config_file = tmp_path / f"config{suffix}"
            serialize_config(config, config_file)
            assert callback.get_padding_stats is get_padding_stats
            restored = deserialize_config(config_file, type(config))
            padding = instantiate(restored.trainer.callbacks.sequence_packing_padding)
            assert padding.every_n == callback.every_n
            assert padding._get_padding_stats is get_padding_stats
            for size in (123, 456):
                monkeypatch.setattr(sequence_pack, "MAX_CAUSAL_LEN_IMAGE_BATCH", size)
                assert padding._get_padding_stats()["MAX_CAUSAL_LEN_IMAGE_BATCH"] == size

    def test_padding_provider_is_strict_and_keeps_debug_output():
        from cosmos_framework.runtime.manifests.mot import get_padding_stats

        with pytest.raises(ValueError, match="sequence_packing_padding.get_padding_stats"):
            unstructure_config({"sequence_packing_padding": {"get_padding_stats": lambda: {}}})
        with pytest.raises(ValueError, match="unrelated.get_padding_stats"):
            unstructure_config({"unrelated": {"get_padding_stats": get_padding_stats}})

        config = {"sequence_packing_padding": {"get_padding_stats": get_padding_stats}}
        for mode in ("ignore", "warn"):
            debug = unstructure_config(config, invalid=mode)
            assert debug["sequence_packing_padding"]["get_padding_stats"] == convert_target_to_string(get_padding_stats)
