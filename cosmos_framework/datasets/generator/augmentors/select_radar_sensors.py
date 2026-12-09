# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Select synchronized radar groups while retaining physical sensor identities and aligned metadata."""

from typing import Any

from cosmos_framework.data.augmentors.augmentor import Augmentor
from cosmos_framework.data.sequence_packing import SequencePlan
from cosmos_framework.data.tokenizer.radar.multi_radar import SENSORS_BY_NAME
from cosmos_framework.datasets.generator.multiview.surround_radar import (
    FRONT_SENSOR_NAME,
    RADAR_ITEM_EGO_SPEED_KEY_SURROUND,
    RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND,
    RADAR_ITEM_SENSOR_ROW_KEYS,
)


class SelectRadarSensors(Augmentor):
    def __init__(self, sensors: tuple[str, ...]) -> None:
        super().__init__([], None, None)
        if not sensors or len(set(sensors)) != len(sensors) or any(name not in SENSORS_BY_NAME for name in sensors):
            raise ValueError(f"Radar selection must contain distinct known sensor names: {sensors}")
        self.sensors: tuple[str, ...] = sensors

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        plan: SequencePlan = data["sequence_plan"]
        if not plan.has_radar:
            return data
        names = plan.radar_sensor_names or [FRONT_SENSOR_NAME]
        group_size = plan.radar_items_per_sensor or len(data["radar"])
        indices = [
            index
            for name in self.sensors
            for index in range(names.index(name) * group_size, (names.index(name) + 1) * group_size)
        ]
        for key in (
            "radar",
            "radar_doppler_ambiguity",
            *RADAR_ITEM_SENSOR_ROW_KEYS,
            RADAR_ITEM_EGO_SPEED_KEY_SURROUND,
            RADAR_ITEM_EGO_VELOCITY_KEY_SURROUND,
        ):
            if key in data and data[key]:
                data[key] = [data[key][index] for index in indices]
        plan.radar_items_per_sensor = group_size
        plan.radar_sensor_names = list(self.sensors)
        plan.radar_sensor_slots = [SENSORS_BY_NAME[name].sensor_id for name in self.sensors]
        return data
