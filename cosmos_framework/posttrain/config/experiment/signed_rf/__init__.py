# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Signed-RF text-to-image recipe coordinates, checked by the shared online runner preflight."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Literal

from cosmos_framework.posttrain.config.experiment.nft import NFT_T2I_HPSV3_CONTRACT, NFTT2IRecipeContract


@dataclass(frozen=True)
class SignedRFT2IRecipeContract(NFTT2IRecipeContract):
    """The NFT T2I coordinates plus the Signed-RF settings a profile pins.

    The old-policy price is zero, so the profile runs without an old-policy network: the runner's
    detached-policy mode builds no second copy and runs no old-policy forward. `NFTConfig` ties
    that mode to `loss_type="velocity"`, a field Signed-RF does not read.
    """

    loss_type: Literal["adaptive", "velocity"] = "velocity"
    prediction_mode: Literal["snapshot", "detached_policy"] = "detached_policy"
    form: Literal["signed", "detached"] = "signed"
    policy_price: float = 0.0
    advantage_scale: float = 1.0


# The native HPSv3 LoRA source/model/execution profile with the Signed-RF differences: the
# 25,432-row PickScore train list, a frozen reference priced at 1e-3 (`kl_beta`), no old policy,
# and learning rate 1e-4.
SIGNED_RF_T2I_HPSV3_CONTRACT = SignedRFT2IRecipeContract(
    **{
        **{item.name: getattr(NFT_T2I_HPSV3_CONTRACT, item.name) for item in fields(NFT_T2I_HPSV3_CONTRACT)},
        "profile": "signed_rf_t2i_hpsv3_lora_720p_v1",
        "expected_rows": 25_432,
        "kl_beta": 1e-3,
        "build_ref": True,
        "old_update_every": 0,
        "optimizer_lr": 1e-4,
    }
)
SIGNED_RF_T2I_PROFILES: Mapping[str, SignedRFT2IRecipeContract] = MappingProxyType(
    {SIGNED_RF_T2I_HPSV3_CONTRACT.profile: SIGNED_RF_T2I_HPSV3_CONTRACT}
)


def signed_rf_profile_errors(rl: Any, profile_name: str) -> list[str]:
    """Preflight errors for the Signed-RF objective settings that the named T2I profile pins."""
    profile = SIGNED_RF_T2I_PROFILES[profile_name]
    if (
        getattr(rl, "form", None) == profile.form
        and getattr(rl, "policy_price", None) == profile.policy_price
        and getattr(rl, "advantage_scale", None) == profile.advantage_scale
    ):
        return []
    return [
        f"the Signed-RF T2I HPSv3 profile requires form={profile.form}, policy_price={profile.policy_price:g} "
        f"and advantage_scale={profile.advantage_scale:g}"
    ]
