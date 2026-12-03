# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import importlib
from pathlib import Path
from typing import Type

import attrs
import omegaconf
import pytest
import torch

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.inference.common.args import DEFAULT_CONFIG_FILE
from cosmos_framework.inference.common.config import (
    _is_type_cls,
    config_converter,
    deserialize_config,
    load_config,
    serialize_config,
    serialize_config_dict,
    structure_config,
    unstructure_config,
)
from cosmos_framework.utils.flags import TRAINING
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config.registry import convert_target_to_string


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


@pytest.mark.parametrize("first,last,expected", [(None, None, (0, 0)), (1, None, (1, 0)), (None, 1, (0, 1))])
def test_deserialize_legacy_quantization_step_counts(tmp_path, first, last, expected):
    config_file = tmp_path / "config.yaml"
    serialize_config_dict(
        {"mixed_precision_first_steps": first, "mixed_precision_last_steps": last},
        config_file,
    )
    config = deserialize_config(config_file, QuantizationConfig)
    assert (config.mixed_precision_first_steps, config.mixed_precision_last_steps) == expected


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
        from cosmos_framework.utils import config_helper

        config_module = importlib.import_module(config_helper.get_config_module(config_file))
        config_module.make_config()

    def test_serialize_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # vision_sft_nano interpolates the dataset location from ${oc.env:DATASET_PATH};
        # serialization only needs the variable defined, not a real dataset on disk.
        monkeypatch.setenv("DATASET_PATH", "/tmp/dataset")
        config = load_config(
            config_file="cosmos_framework/configs/base/config.py",
            experiment="vision_sft_nano",
        )

        for suffix in [".yaml", ".json"]:
            config_file = tmp_path / f"config{suffix}"
            serialize_config(config, config_file)
            deserialize_config(config_file, type(config))
