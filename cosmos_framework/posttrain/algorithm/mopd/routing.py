# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Episode-to-teacher routing: a pure function of the episode's source row, fixed when the row was drawn.

Data-plane partitioning and every teacher lane use the same rule, so all lanes of a ranked
teacher agree on their rows whether the group receives a slice or a whole batch. An episode whose
routing value is missing or unmapped is refused; there is no default teacher.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cosmos_framework.posttrain.config.mopd import DistillationConfig

# Where the single-turn prompt source puts `rl.data.metadata_columns` (`roles/env/dataset.py`).
DATASET_ROW = "dataset_row"


@dataclass(frozen=True)
class TeacherRouter:
    """``fixed``: every episode goes to ``teacher``. ``metadata``: ``mapping[row[key]]``."""

    mode: str
    teacher: str = ""
    key: str = ""
    mapping: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_config(cls, distillation: DistillationConfig) -> TeacherRouter:
        """The router of a validated ``rl.distillation`` (see ``DistillationConfig.validate``)."""
        routing = distillation.routing
        if routing.mode == "fixed":
            return cls(mode="fixed", teacher=routing.teacher or distillation.specs[0].teacher_id)
        return cls(
            mode="metadata",
            key=routing.key,
            mapping=tuple(sorted((str(value), str(teacher)) for value, teacher in routing.mapping.items())),
        )

    def assign(self, trajectory: Any) -> str:
        """The teacher id that scores ``trajectory``; raises when its routing value is missing or unmapped."""
        if self.mode == "fixed":
            return self.teacher
        row = trajectory.transitions[0].obs.representations.get(DATASET_ROW)
        if not isinstance(row, Mapping) or self.key not in row:
            raise ValueError(
                f"trajectory {trajectory.id!r} carries no {DATASET_ROW}[{self.key!r}] routing value; "
                "add the column to rl.data.metadata_columns"
            )
        value = row[self.key]
        teacher = dict(self.mapping).get(value) if isinstance(value, str) else None
        if teacher is None:
            raise ValueError(
                f"trajectory {trajectory.id!r} routing value {self.key}={value!r} is not in "
                f"rl.distillation.routing.mapping {[name for name, _ in self.mapping]}"
            )
        return teacher

    def identity(self) -> dict[str, Any]:
        """The rule, for the objective's exact-resume identity."""
        if self.mode == "fixed":
            return {"mode": "fixed", "teacher": self.teacher}
        return {"mode": "metadata", "key": self.key, "mapping": dict(self.mapping)}
