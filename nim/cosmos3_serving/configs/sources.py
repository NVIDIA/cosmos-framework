# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: OpenMDW-1.1

"""Shared settings sources: init values, then the environment."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from ..model.profile_contract import DEFAULT_MODEL_TYPE


class Cosmos3Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="forbid",
        env_prefix="COSMOS3_",
        env_nested_delimiter="__",
        env_ignore_empty=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        return init_settings, env_settings


class ModelSelection(Cosmos3Settings):
    model_config = SettingsConfigDict(extra="ignore")
    model_type: Literal["reasoner", "generator"] = DEFAULT_MODEL_TYPE
